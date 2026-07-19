#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

SHARED_CONFIG="${REPO_ROOT}/configs/shared_adaptive_pretrain.yaml"
SHARED_OUTPUT="${OUTPUT_ROOT}/shared_adaptive_pretrain"
SHARED_LAST="${SHARED_OUTPUT}/checkpoints/last.pt"
SHARED_PRETRAIN="${SHARED_OUTPUT}/checkpoints/shared_pretrain.pt"
BRANCH_CONFIGS=(
  "${REPO_ROOT}/configs/dynamic_cfrvq_r025.yaml"
  "${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml"
  "${REPO_ROOT}/configs/dynamic_cfrvq_r075.yaml"
  "${REPO_ROOT}/configs/static_cfrvq_192.yaml"
  "${REPO_ROOT}/configs/static_cfrvq_200.yaml"
)
BRANCH_NAMES=(dynamic_cfrvq_r025 dynamic_cfrvq_r050 dynamic_cfrvq_r075 static_cfrvq_192 static_cfrvq_200)

announce_dry_run
require_file "${SHARED_CONFIG}" "shared pretrain configuration"
require_data_root "${DATA_ROOT}"
require_manifest_dir "${MANIFEST_DIR}"

BASE_OVERRIDES=("data.root=${DATA_ROOT}" "data.manifest_dir=${MANIFEST_DIR}")
SHARED_OVERRIDES=("${BASE_OVERRIDES[@]}" "project.output_dir=${SHARED_OUTPUT}")
print_config "${SHARED_CONFIG}" "${SHARED_OVERRIDES[@]}"

if [[ "${RESUME}" == "1" ]]; then
  require_resume_checkpoint "${SHARED_LAST}"
  run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${SHARED_CONFIG}" --device "${DEVICE}" --resume "${SHARED_LAST}" "${SHARED_OVERRIDES[@]}"
else
  require_fresh_output "${SHARED_OUTPUT}"
  run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${SHARED_CONFIG}" --device "${DEVICE}" "${SHARED_OVERRIDES[@]}"
  run_command cp "${SHARED_LAST}" "${SHARED_PRETRAIN}"
fi

for index in "${!BRANCH_CONFIGS[@]}"; do
  CONFIG="${BRANCH_CONFIGS[${index}]}"
  NAME="${BRANCH_NAMES[${index}]}"
  OUTPUT_DIR="${OUTPUT_ROOT}/${NAME}"
  require_file "${CONFIG}" "branch configuration"
  OVERRIDES=("${BASE_OVERRIDES[@]}" "project.output_dir=${OUTPUT_DIR}")
  print_config "${CONFIG}" "${OVERRIDES[@]}"
  if [[ "${RESUME}" == "1" ]]; then
    CHECKPOINT="${OUTPUT_DIR}/checkpoints/last.pt"
    require_resume_checkpoint "${CHECKPOINT}"
    run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${CONFIG}" --device "${DEVICE}" --resume "${CHECKPOINT}" "${OVERRIDES[@]}"
  else
    require_fresh_output "${OUTPUT_DIR}"
    require_resume_checkpoint "${SHARED_PRETRAIN}"
    run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${CONFIG}" --device "${DEVICE}" --init-checkpoint "${SHARED_PRETRAIN}" "${OVERRIDES[@]}"
  fi
done
