import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from futures_v1.config import load_config
from futures_v1.optimization.ai_optimizer import AIParameterOptimizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit AI optimizer from WFA history")
    parser.add_argument("--config", default=str(ROOT / "config" / "strategy.example.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    optimizer = AIParameterOptimizer(config.ai)
    fitted = optimizer.fit()
    print(json.dumps({"fitted": fitted, "history": config.ai.history_path, "model": config.ai.model_path}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
