#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-/opt/futures_v1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$PROJECT_DIR"
$PYTHON_BIN -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
mkdir -p artifacts/logs

if [ ! -f config/strategy.yaml ]; then
  cp config/strategy.example.yaml config/strategy.yaml
fi

if [ ! -f .env ]; then
  cp .env.example .env
fi

echo "Bootstrap completed in $PROJECT_DIR"
