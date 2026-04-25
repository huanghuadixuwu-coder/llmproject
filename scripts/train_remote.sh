#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/train_remote.sh <config-path> [extra args...]"
  exit 1
fi

CONFIG_PATH="$1"
shift || true

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "[train_remote] config=${CONFIG_PATH}" | tee -a "${LOG_FILE}"
echo "[train_remote] started_at=$(date --iso-8601=seconds)" | tee -a "${LOG_FILE}"

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "No python interpreter found on remote server." | tee -a "${LOG_FILE}"
  exit 1
fi

"${PYTHON_BIN}" run_experiment.py --config "${CONFIG_PATH}" "$@" 2>&1 | tee -a "${LOG_FILE}"

echo "[train_remote] finished_at=$(date --iso-8601=seconds)" | tee -a "${LOG_FILE}"

