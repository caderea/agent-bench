"""Run an experiment matrix.

  python scripts/run.py --config configs/experiments/qwen35_9b_all.yaml
  python scripts/run.py --config configs/experiments/qwen35_9b_all.yaml --set task_limit=5 --set "methods=[vbl]" --set n_runs=3
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentbench.config import load_experiment  # noqa: E402
from agentbench.report import report  # noqa: E402
from agentbench.runner import run_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="dotted override, e.g. llm.sagemaker.endpoint_name=x")
    ap.add_argument("--task_limit", type=int, default=None)
    args = ap.parse_args()
    overrides = list(args.set) + ([f"task_limit={args.task_limit}"] if args.task_limit else [])
    cfg = load_experiment(args.config, overrides)
    run_experiment(cfg)
    print()
    print(report(Path(cfg.get("output_dir", "results")) / cfg["exp_name"]))


if __name__ == "__main__":
    main()
