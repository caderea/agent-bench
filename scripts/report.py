"""Re-aggregate results:  python scripts/report.py results/qwen35_9b"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentbench.report import report  # noqa: E402

if __name__ == "__main__":
    print(report(Path(sys.argv[1])))
