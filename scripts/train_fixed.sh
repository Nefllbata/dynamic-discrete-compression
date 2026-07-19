#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

CONFIG="${REPO_ROOT}/configs/fixed_vq.yaml"
OUTPUT_DIR="${OUTPUT_ROOT}/fixed_vq"
announce_dry_run
require_file "${CONFIG}" "fixed configuration"
require_data_root "${DATA_ROOT}"
require_manifest_dir "${MANIFEST_DIR}"

OVERRIDES=(
  "data.root=${DATA_ROOT}"
  "data.manifest_dir=${MANIFEST_DIR}"
  "project.output_dir=${OUTPUT_DIR}"
)
print_config "${CONFIG}" "${OVERRIDES[@]}"

if [[ "${RESUME}" == "1" ]]; then
  CHECKPOINT="${OUTPUT_DIR}/checkpoints/last.pt"
  require_resume_checkpoint "${CHECKPOINT}"
  run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${CONFIG}" --device "${DEVICE}" --resume "${CHECKPOINT}" "${OVERRIDES[@]}"
else
  require_fresh_output "${OUTPUT_DIR}"
  run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${CONFIG}" --device "${DEVICE}" "${OVERRIDES[@]}"
fi
