"""Expand (run × env × method) cases, run episodes in parallel worker processes, write per-episode JSON.

Layout:  <output_dir>/<exp_name>/<method>/<env>/run_<i>/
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
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .envs.base import make_env
from .llm.client import LLM
from .methods.base import run_linear
from .methods.vbl import run_vbl
from .report import summarize_case

METHODS = {"nothinking": run_linear, "react": run_linear, "reflact": run_linear, "vbl": run_vbl}


def _safe(tid: str) -> str:
    return str(tid).replace("/", "__")


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _worker(task_ids, env_cfg, method_cfg, llm_cfg, tok_cfg, out_dir, meta, log_traj):
    out_dir = Path(out_dir)
    env = make_env(env_cfg)
    llm = LLM(llm_cfg, tok_cfg)
    fn = METHODS[method_cfg["name"]]
    done = 0
    for tid in task_ids:
        ledger = llm.new_episode()
        t0 = time.time()
        try:
            task = env.reset(tid)
            out = fn(env, llm, env_cfg, method_cfg, task)
            res = env.result()
            ep = out["episode"]
            rec = {
                **meta, "task_id": tid, "task_type": task.task_type, "status": "ok",
                "success": bool(res["success"]), "reward": float(res.get("reward", 0.0)),
                "env_result": res, "steps": ep.t, "env_done": ep.done,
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
            done += 1
        except Exception as e:
            _write_json(out_dir / "errors" / f"{_safe(tid)}.json",
                        {**meta, "task_id": tid, "status": "error", "error": repr(e),
                         "traceback": traceback.format_exc(), "tokens": ledger.totals()})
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
        wanted = [str(x) for x in cfg["task_ids"]]
        ids = [i for i in ids if i in set(wanted)]
    if cfg.get("task_limit"):
        ids = ids[: int(cfg["task_limit"])]
    return ids


def run_experiment(cfg: dict) -> list[Path]:
    root = Path(cfg.get("output_dir", "results")) / cfg["exp_name"]
    n_runs = int(cfg.get("n_runs", 1))
    seeds = cfg.get("seeds") or [0]
    case_dirs = []
    for env_key in cfg["envs"]:
        env_cfg = cfg["env_configs"][env_key]
        ids = list_task_ids(env_cfg, cfg)
        for run_idx in range(n_runs):
            seed = seeds[run_idx % len(seeds)]
            for m in cfg["methods"]:
                method_cfg = cfg["method_configs"][m]
                llm_cfg = copy.deepcopy(cfg["llm"])
                llm_cfg["seed"] = seed
                if cfg.get("temperature_override") is not None:
                    llm_cfg["temperature"] = float(cfg["temperature_override"])
                out_dir = root / m / env_key / f"run_{run_idx}"
                (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
                (out_dir / "errors").mkdir(parents=True, exist_ok=True)
                meta = {"exp": cfg["exp_name"], "method": m, "env": env_key, "run": run_idx, "seed": seed}
                _write_json(out_dir / "config.json", {**meta, "llm": llm_cfg, "tokenizer": cfg["tokenizer"],
                                                      "env_cfg": env_cfg, "method_cfg": method_cfg,
                                                      "n_tasks": len(ids)})
                pending = [t for t in ids if not (out_dir / "episodes" / f"{_safe(t)}.json").exists()]
                print(f"[{m} | {env_key} | run {run_idx} | seed {seed}] {len(ids) - len(pending)}/{len(ids)} done, "
                      f"{len(pending)} pending", flush=True)
                if pending:
                    args = (env_cfg, method_cfg, llm_cfg, cfg["tokenizer"], str(out_dir), meta,
                            cfg.get("log_trajectory", True))
                    workers = int(cfg.get("max_workers", 1))
                    if workers <= 1:
                        _worker(pending, *args)
                    else:
                        with ProcessPoolExecutor(max_workers=workers) as ex:
                            futs = [ex.submit(_worker, shard, *args) for shard in _shards(pending, workers)]
                            for f in as_completed(futs):
                                f.result()
                s = summarize_case(out_dir, expected=len(ids))
                print(f"    SR={s['success_rate']:.2f}%  AR={s['avg_reward']:.3f}  avg kTok={s['avg_ktok']:.1f}  "
                      f"total tokens={s['total_tokens']:,}  episodes={s['n_episodes']}/{len(ids)}  "
                      f"errors={s['n_errors']}", flush=True)
                case_dirs.append(out_dir)
    return case_dirs
