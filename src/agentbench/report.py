"""Aggregate episode files into calls.jsonl / episodes.jsonl / summary.json and cross-run tables.

Metrics (VBL §4.1): SR (%), AR (avg reward), kTok = avg (prompt + completion) tokens per episode over
EVERY LLM call (executor + Verify + Diagnose + Summarize), kTok/S = 100 * kTok / SR.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

# VBL Table 2 / Table 3 (Qwen3.5-9B) for side-by-side comparison
PAPER_SR = {
    "nothinking": {"alfworld": 69.40, "sciworld": 21.80, "appworld_normal": 14.29, "appworld_challenge": 7.43},
    "react": {"alfworld": 81.34, "sciworld": 33.18, "appworld_normal": 17.26, "appworld_challenge": 8.63},
    "reflact": {"alfworld": 86.57, "sciworld": 36.97, "appworld_normal": 22.62, "appworld_challenge": 13.19},
    "vbl": {"alfworld": 87.31, "sciworld": 47.39, "appworld_normal": 35.71, "appworld_challenge": 30.70},
}
PAPER_KTOK = {
    "react": {"alfworld": 63.1, "sciworld": 66.6, "appworld_normal": 138.9, "appworld_challenge": 223.3},
    "vbl": {"alfworld": 67.1, "sciworld": 162.5, "appworld_normal": 221.5, "appworld_challenge": 448.5},
}


def _load_episodes(case_dir: Path) -> list[dict]:
    return [json.load(open(p)) for p in sorted((case_dir / "episodes").glob("*.json"))]


def summarize_case(case_dir: Path, expected: int | None = None) -> dict:
    case_dir = Path(case_dir)
    eps = _load_episodes(case_dir)
    n_err = len(list((case_dir / "errors").glob("*.json")))
    with open(case_dir / "calls.jsonl", "w") as fc, open(case_dir / "episodes.jsonl", "w") as fe:
        for e in eps:
            for c in e["calls"]:
                fc.write(json.dumps({"method": e["method"], "env": e["env"], "run": e["run"],
                                     "task_id": e["task_id"], **c}) + "\n")
            slim = {k: v for k, v in e.items() if k not in ("calls", "trajectory", "actions", "extra")}
            slim["round_total_tokens"] = [r["total_tokens"] for r in e["rounds"]]
            fe.write(json.dumps(slim, ensure_ascii=False) + "\n")
    n = len(eps)
    sr = 100.0 * sum(e["success"] for e in eps) / n if n else 0.0
    tot = sum(e["tokens"]["total_tokens"] for e in eps)
    ktok = tot / n / 1000 if n else 0.0
    n_succ = sum(1 for e in eps if e["success"])
    succ_tot = sum(e["tokens"]["total_tokens"] for e in eps if e["success"])
    by_type: dict[str, int] = {}
    for e in eps:
        for k, v in e["tokens"]["tokens_by_call_type"].items():
            by_type[k] = by_type.get(k, 0) + v
    summary = {
        "n_episodes": n, "n_expected": expected, "n_errors": n_err,
        "success_rate": sr,
        "avg_reward": (sum(e["reward"] for e in eps) / n) if n else 0.0,
        "avg_steps": (sum(e["steps"] for e in eps) / n) if n else 0.0,
        "total_steps": sum(e["steps"] for e in eps),
        "total_prompt_tokens": sum(e["tokens"]["prompt_tokens"] for e in eps),
        "total_completion_tokens": sum(e["tokens"]["completion_tokens"] for e in eps),
        "total_tokens": tot,
        "total_llm_calls": sum(e["tokens"]["n_llm_calls"] for e in eps),
        "avg_ktok": ktok,
        "ktok_per_success": (100 * ktok / sr) if sr else None,
        # tokens of the solved episodes only: success_tokens / n_success
        "n_success": n_succ,
        "success_tokens": succ_tot,
        "avg_ktok_success": (succ_tot / n_succ / 1000) if n_succ else None,
        "total_tokens_by_call_type": by_type,
        "avg_tokens_per_round": (tot / max(1, sum(len(e["rounds"]) for e in eps))),
    }
    json.dump(summary, open(case_dir / "summary.json", "w"), indent=1)
    return summary


def _ms(xs: list[float], nd: int = 2) -> str:
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:,.{nd}f}"
    return f"{st.mean(xs):,.{nd}f} ± {st.stdev(xs):,.{nd}f}"


def report(exp_dir: Path) -> str:
    """report.md: one row per (method, env). With several runs, per-episode averages are mean ± std over
    runs and totals are summed over runs."""
    exp_dir = Path(exp_dir)
    rows = {}
    for case in sorted(exp_dir.glob("*/*/run_*")):
        method, env = case.parts[-3], case.parts[-2]
        s = summarize_case(case)
        if s["n_episodes"]:
            rows.setdefault((method, env), []).append(s)
    order = ("nothinking", "react", "reflact", "vbl")
    keys = sorted(rows, key=lambda k: (k[1], order.index(k[0]) if k[0] in order else 99))
    lines = [f"# Report: {exp_dir.name}", "",
             "Accuracy = success rate. Avg = per episode (mean ± std over runs); Total = summed over all "
             "episodes and runs. Tokens = prompt + completion over every LLM call (counted as set by "
             "`tokenizer` in each run's config.json). Paper columns are the VBL paper's Qwen3.5-9B numbers.", "",
             "| Method | Env | Runs | Episodes | Accuracy (%) | Paper (%) | Avg tokens | Total tokens "
             "| Avg steps | Total steps |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m, e in keys:
        ss = rows[(m, e)]
        paper = PAPER_SR.get(m, {}).get(e)
        lines.append(
            f"| {m} | {e} | {len(ss)} | {sum(s['n_episodes'] for s in ss)} "
            f"| {_ms([s['success_rate'] for s in ss])} | {paper if paper is not None else '-'} "
            f"| {_ms([s['avg_ktok'] * 1000 for s in ss], 0)} | {sum(s['total_tokens'] for s in ss):,} "
            f"| {_ms([s['avg_steps'] for s in ss])} | {sum(s['total_steps'] for s in ss):,} |")
    grand_tok = sum(s["total_tokens"] for ss in rows.values() for s in ss)
    grand_steps = sum(s["total_steps"] for ss in rows.values() for s in ss)
    lines += ["", f"**Grand total (all cases, all runs): {grand_tok:,} tokens, {grand_steps:,} steps**"]
    out = "\n".join(lines)
    (exp_dir / "report.md").write_text(out + "\n")
    json.dump({f"{m}|{e}": ss for (m, e), ss in rows.items()}, open(exp_dir / "report.json", "w"), indent=1)
    return out
