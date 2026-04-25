#!/usr/bin/env bash
set -euo pipefail

FULL_INSTALL=0
if [[ "${1:-}" == "--full" ]]; then
  FULL_INSTALL=1
fi

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "[bootstrap_free_cloud] Python is not available."
  exit 1
fi

echo "[bootstrap_free_cloud] Using interpreter: ${PYTHON_BIN}"
"${PYTHON_BIN}" -m pip install --upgrade pip
"${PYTHON_BIN}" -m pip install -r requirements.txt

if [[ "${FULL_INSTALL}" -eq 1 ]]; then
  echo "[bootstrap_free_cloud] Installing full training dependencies."
  "${PYTHON_BIN}" -m pip install -r requirements.full.txt
else
  echo "[bootstrap_free_cloud] Base dependencies installed."
  echo "[bootstrap_free_cloud] Re-run with --full for training-related dependencies."
fi

echo "[bootstrap_free_cloud] Done."

