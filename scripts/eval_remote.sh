#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/eval_remote.sh <artifact-dir>"
  exit 1
fi

ARTIFACT_DIR="$1"

if [[ ! -d "${ARTIFACT_DIR}" ]]; then
  echo "Artifact directory not found: ${ARTIFACT_DIR}"
  exit 1
fi

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "No python interpreter found on remote server."
  exit 1
fi

"${PYTHON_BIN}" summary_report.py --artifacts-dir "$(dirname "${ARTIFACT_DIR}")"

