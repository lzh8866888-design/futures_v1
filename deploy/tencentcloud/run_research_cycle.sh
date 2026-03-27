#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-/opt/futures_v1}"
cd "$PROJECT_DIR"
source .venv/bin/activate
export $(grep -v '^#' .env | xargs)
python scripts/run_backtest.py --config config/strategy.yaml --label nightly_backtest
python scripts/run_wfa.py --config config/strategy.yaml
python scripts/update_ai_model.py --config config/strategy.yaml
