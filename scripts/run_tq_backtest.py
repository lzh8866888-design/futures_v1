import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from futures_v1.config import load_config
from futures_v1.execution.tq_backtest import run_tqsdk_backtest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TqSdk replay backtest")
    parser.add_argument("--config", default=str(ROOT / "config" / "strategy.example.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    result = run_tqsdk_backtest(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
