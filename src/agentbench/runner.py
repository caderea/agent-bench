"""Expand (run × env × method) cases, run episodes in parallel worker processes, write per-episode JSON.

Layout:  <output_dir>/<exp_name>/
            run.log                  progress + errors for the whole experiment
            <method>/<env>/run_<i>/
              config.json            resolved config for this case
              episodes/<task_id>.json  one file per finished episode (resume = skip existing files)
              errors/<task_id>.json    crashed episodes (retried on the next invocation)
              calls.jsonl            one line per LLM call     (written by summarize_case)
              episodes.jsonl         one line per episode      (written by summarize_case)
              summary.json           SR / AR / tokens          (written by summarize_case)
"""
from __future__ import annotations

import copy
import json
import logging
import multiprocessing as mp
import os
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import logutil
from .envs.base import make_env
from .llm.client import LLM
from .methods.base import run_linear
from .methods.react import run_react
from .methods.vbl import run_vbl
from .report import summarize_case

METHODS = {"nothinking": run_linear, "react": run_react, "reflact": run_linear, "vbl": run_vbl}
log = logging.getLogger("agentbench.runner")


def _safe(tid: str) -> str:
    return str(tid).replace("/", "__")


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _worker(task_ids, env_cfg, method_cfg, llm_cfg, tok_cfg, out_dir, meta, log_traj, progress, lock):
    out_dir = Path(out_dir)
    tag = f"[{meta['method']}|{meta['env']}|run{meta['run']}]"
    env = make_env(env_cfg)
    llm = LLM(llm_cfg, tok_cfg)
    fn = METHODS[method_cfg["name"]]
    done = 0
    for tid in task_ids:
        ledger = llm.new_episode()
        t0 = time.time()
        ok, success, tokens, steps, stop = False, False, ledger.totals()["total_tokens"], 0, "error"
        try:
            task = env.reset(tid)
            out = fn(env, llm, env_cfg, method_cfg, task)
            res = env.result()
            ep = out["episode"]
            stop = out["extra"].get("stop_reason") or ("env_done" if ep.done else "step_budget")
            rec = {
                **meta, "task_id": tid, "task_type": task.task_type, "status": "ok",
                "success": bool(res["success"]), "reward": float(res.get("reward", 0.0)),
                "env_result": res, "steps": ep.t, "env_done": ep.done, "stop_reason": stop,
                "n_format_errors": ep.n_format_errors, "n_env_errors": ep.n_env_errors,
                "tokens": ledger.totals(), "rounds": ledger.per_round(),
                "calls": [c.to_dict() for c in ledger.calls],
                "extra": out["extra"], "wall_time_s": round(time.time() - t0, 2),
                "actions": ep.steps_log,
            }
            if log_traj:
                rec["trajectory"] = ep.history
            _write_json(out_dir / "episodes" / f"{_safe(tid)}.json", rec)
            err_file = out_dir / "errors" / f"{_safe(tid)}.json"
            if err_file.exists():
                err_file.unlink()
            ok, success, steps = True, rec["success"], ep.t
            tokens = rec["tokens"]["total_tokens"]
            done += 1
        except Exception as e:
            log.error("%s task %s crashed: %r\n%s", tag, tid, e, traceback.format_exc())
            _write_json(out_dir / "errors" / f"{_safe(tid)}.json",
                        {**meta, "task_id": tid, "status": "error", "error": repr(e),
                         "traceback": traceback.format_exc(), "tokens": ledger.totals()})
        with lock:
            progress["done"] = progress["done"] + 1
            progress["success"] = progress["success"] + int(success)
            progress["errors"] = progress["errors"] + int(not ok)
            progress["tokens"] = progress["tokens"] + tokens
            n, s, er, tok = progress["done"], progress["success"], progress["errors"], progress["tokens"]
            total, t_start, n0 = progress["total"], progress["t_start"], progress["done_at_start"]
            # counts include episodes finished in earlier launches; ETA uses only this launch's pace
            log.info("%s %d/%d task=%s %s steps=%d tokens=%s | SR=%.1f%% (%d/%d) errors=%d total_tokens=%s ETA %s",
                     tag, n, total, tid, ("success" if success else "fail") if ok else "ERROR", steps,
                     f"{tokens:,}", 100 * s / max(1, n - er), s, n - er, er, f"{tok:,}",
                     logutil.fmt_eta(time.time() - t_start, n - n0, total - n0))
    env.close()
    return done


def _shards(ids: list[str], n: int) -> list[list[str]]:
    """Contiguous shards (ALFWorld serves games sequentially, so each worker must go in ascending order)."""
    n = max(1, min(n, len(ids)))
    size, rem = divmod(len(ids), n)
    out, i = [], 0
    for k in range(n):
        j = i + size + (1 if k < rem else 0)
        out.append(ids[i:j])
        i = j
    return [s for s in out if s]


def list_task_ids(env_cfg: dict, cfg: dict) -> list[str]:
    env = make_env(env_cfg)
    ids = env.task_ids(env_cfg.get("split", "test"))
    env.close()
    if cfg.get("task_ids"):
        wanted = {str(x) for x in cfg["task_ids"]}
        ids = [i for i in ids if i in wanted]
    if cfg.get("task_limit"):
        ids = ids[: int(cfg["task_limit"])]
    return ids


def run_experiment(cfg: dict) -> list[Path]:
    root = Path(cfg.get("output_dir", "results")) / cfg["exp_name"]
    logutil.setup_main(root / "run.log")
    n_runs = int(cfg.get("n_runs", 1))
    seeds = cfg.get("seeds") or [0]
    workers = int(cfg.get("max_workers", 1))
    log.info("experiment=%s methods=%s envs=%s n_runs=%d seeds=%s workers=%d backend=%s log=%s",
             cfg["exp_name"], cfg["methods"], cfg["envs"], n_runs, seeds, workers,
             cfg["llm"].get("backend"), root / "run.log")

    mgr = mp.Manager() if workers > 1 else None
    queue = mgr.Queue() if mgr else None
    listener = logutil.start_listener(queue) if queue else None
    case_dirs = []
    try:
        for env_key in cfg["envs"]:
            env_cfg = cfg["env_configs"][env_key]
            ids = list_task_ids(env_cfg, cfg)
            log.info("env=%s split=%s n_tasks=%d step_budget=%s", env_key, env_cfg.get("split"), len(ids),
                     env_cfg.get("step_budget"))
            for run_idx in range(n_runs):
                seed = seeds[run_idx % len(seeds)]
                for m in cfg["methods"]:
                    case_dirs.append(_run_case(cfg, root, env_key, env_cfg, ids, run_idx, seed, m,
                                               workers, mgr, queue))
    finally:
        if listener:
            listener.stop()
        if mgr:
            mgr.shutdown()
    log.info("experiment finished: %d cases", len(case_dirs))
    return case_dirs


def _run_case(cfg, root, env_key, env_cfg, ids, run_idx, seed, m, workers, mgr, queue) -> Path:
    method_cfg = cfg["method_configs"][m]
    llm_cfg = copy.deepcopy(cfg["llm"])
    llm_cfg["seed"] = seed
    if cfg.get("temperature_override") is not None:
        llm_cfg["temperature"] = float(cfg["temperature_override"])
    out_dir = root / m / env_key / f"run_{run_idx}"
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    (out_dir / "errors").mkdir(parents=True, exist_ok=True)
    tag = f"[{m}|{env_key}|run{run_idx}]"
    meta = {"exp": cfg["exp_name"], "method": m, "env": env_key, "run": run_idx, "seed": seed}
    _write_json(out_dir / "config.json", {**meta, "llm": llm_cfg, "tokenizer": cfg["tokenizer"],
                                          "env_cfg": env_cfg, "method_cfg": method_cfg, "n_tasks": len(ids)})
    pending = [t for t in ids if not (out_dir / "episodes" / f"{_safe(t)}.json").exists()]
    # resume: seed the progress counters with episodes finished in earlier launches
    prev_n = prev_s = prev_tok = 0
    for t in ids:
        p = out_dir / "episodes" / f"{_safe(t)}.json"
        if p.exists():
            e = json.load(open(p))
            prev_n += 1
            prev_s += int(e["success"])
            prev_tok += e["tokens"]["total_tokens"]
    log.info("%s START seed=%s temperature=%s: %d/%d already done (SR=%.1f%%, tokens=%s), %d pending -> %s",
             tag, seed, llm_cfg.get("temperature"), prev_n, len(ids), 100 * prev_s / max(1, prev_n),
             f"{prev_tok:,}", len(pending), out_dir)
    t0 = time.time()
    if pending:
        init = {"done": prev_n, "success": prev_s, "errors": 0, "tokens": prev_tok, "total": len(ids),
                "t_start": t0, "done_at_start": prev_n}
        args = (env_cfg, method_cfg, llm_cfg, cfg["tokenizer"], str(out_dir), meta,
                cfg.get("log_trajectory", True))
        if workers <= 1:
            _worker(pending, *args, dict(init), threading.Lock())
        else:
            progress, lock = mgr.dict(init), mgr.Lock()
            with ProcessPoolExecutor(max_workers=workers, initializer=logutil.worker_init,
                                     initargs=(queue,)) as ex:
                futs = [ex.submit(_worker, shard, *args, progress, lock)
                        for shard in _shards(pending, workers)]
                for f in as_completed(futs):
                    f.result()
    s = summarize_case(out_dir, expected=len(ids))
    log.info("%s END  SR=%.2f%%  AR=%.3f  avg kTok=%.1f  total tokens=%s  episodes=%d/%d  errors=%d  "
             "wall=%.0fs", tag, s["success_rate"], s["avg_reward"], s["avg_ktok"], f"{s['total_tokens']:,}",
             s["n_episodes"], len(ids), s["n_errors"], time.time() - t0)
    if s["n_errors"]:
        log.warning("%s %d episodes crashed (see %s); rerun the same command to retry them",
                    tag, s["n_errors"], out_dir / "errors")
    return out_dir
