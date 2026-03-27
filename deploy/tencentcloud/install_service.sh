#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-/opt/futures_v1}"
SERVICE_NAME="${2:-futures-v1}"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"

sed "s|__PROJECT_DIR__|${PROJECT_DIR}|g" deploy/systemd/futures_v1.service | sudo tee "$SERVICE_FILE" >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE_NAME"
sudo systemctl restart "$SERVICE_NAME"
sudo systemctl status "$SERVICE_NAME" --no-pager
