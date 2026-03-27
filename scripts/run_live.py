import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from futures_v1.config import load_config
from futures_v1.execution.live import run_live


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live futures strategy via TqSdk")
    parser.add_argument("--config", default=str(ROOT / "config" / "strategy.example.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    print(json.dumps({"symbol": config.instrument.symbol, "mode": "live"}, ensure_ascii=False))
    run_live(config)


if __name__ == "__main__":
    main()
