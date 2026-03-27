import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from futures_v1.config import load_config
from futures_v1.optimization.backtest import run_backtest_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vectorized backtest for futures strategy")
    parser.add_argument("--config", default=str(ROOT / "config" / "strategy.example.yaml"))
    parser.add_argument("--label", default="backtest")
    args = parser.parse_args()

    config = load_config(args.config)
    result = run_backtest_from_config(config, label=args.label)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
