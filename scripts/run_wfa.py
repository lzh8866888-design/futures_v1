import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from futures_v1.config import load_config
from futures_v1.optimization.walk_forward import run_walk_forward


def main() -> None:
    parser = argparse.ArgumentParser(description="Run walk-forward analysis for futures strategy")
    parser.add_argument("--config", default=str(ROOT / "config" / "strategy.example.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    summary = run_walk_forward(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
