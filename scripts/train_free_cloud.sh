#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/train_free_cloud.sh <config-path> [extra args...]"
  exit 1
fi

CONFIG_PATH="$1"
shift || true

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "[train_free_cloud] Python is not available."
  exit 1
fi

if [[ -n "${KAGGLE_KERNEL_RUN_TYPE:-}" ]] || [[ -d "/kaggle/working" ]]; then
  PLATFORM="kaggle"
  DEFAULT_ARTIFACT_ROOT="/kaggle/working/artifacts"
elif [[ -n "${COLAB_RELEASE_TAG:-}" ]] || [[ -d "/content" ]]; then
  PLATFORM="colab"
  DEFAULT_ARTIFACT_ROOT="/content/artifacts"
elif [[ -d "/home/studio-lab-user" ]]; then
  PLATFORM="studio-lab"
  DEFAULT_ARTIFACT_ROOT="/home/studio-lab-user/artifacts"
else
  PLATFORM="generic-linux"
  DEFAULT_ARTIFACT_ROOT="artifacts"
fi

ARTIFACT_ROOT="${ARTIFACT_ROOT:-${DEFAULT_ARTIFACT_ROOT}}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs"
mkdir -p "${LOG_DIR}" "${ARTIFACT_ROOT}"
LOG_FILE="${LOG_DIR}/cloud_train_${PLATFORM}_${TIMESTAMP}.log"

echo "[train_free_cloud] platform=${PLATFORM}" | tee -a "${LOG_FILE}"
echo "[train_free_cloud] config=${CONFIG_PATH}" | tee -a "${LOG_FILE}"
echo "[train_free_cloud] artifact_root=${ARTIFACT_ROOT}" | tee -a "${LOG_FILE}"
echo "[train_free_cloud] started_at=$(date --iso-8601=seconds)" | tee -a "${LOG_FILE}"

"${PYTHON_BIN}" run_experiment.py \
  --config "${CONFIG_PATH}" \
  --artifact-root "${ARTIFACT_ROOT}" \
  "$@" 2>&1 | tee -a "${LOG_FILE}"

echo "[train_free_cloud] finished_at=$(date --iso-8601=seconds)" | tee -a "${LOG_FILE}"

