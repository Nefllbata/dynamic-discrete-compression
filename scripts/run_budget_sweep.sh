#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

SHARED_PRETRAIN="${SHARED_PRETRAIN:-${OUTPUT_ROOT}/shared_adaptive_pretrain/checkpoints/shared_pretrain.pt}"
SWEEP_EPOCHS="${SWEEP_EPOCHS:-5}"
if [[ ! "${SWEEP_EPOCHS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SWEEP_EPOCHS must be a positive integer, got '${SWEEP_EPOCHS}'" >&2
  exit 2
fi
if (( SWEEP_EPOCHS < 3 )); then
  SWEEP_RAMP_EPOCHS=0
else
  # Keep at least one post-ramp epoch: dynamic best-budget selection never
  # promotes a checkpoint from inside the budget ramp.
  SWEEP_RAMP_EPOCHS="${SWEEP_RAMP_EPOCHS:-$((SWEEP_EPOCHS - 1))}"
fi
if [[ ! "${SWEEP_RAMP_EPOCHS}" =~ ^[0-9]+$ ]] || (( SWEEP_RAMP_EPOCHS >= SWEEP_EPOCHS )) || [[ "${SWEEP_RAMP_EPOCHS}" == "1" ]]; then
  echo "SWEEP_RAMP_EPOCHS must be 0 or an integer in [2, SWEEP_EPOCHS-1] so a post-ramp checkpoint exists" >&2
  exit 2
fi

CONFIGS=(
  "${REPO_ROOT}/configs/ablations/lambda_budget_2.yaml"
  "${REPO_ROOT}/configs/ablations/lambda_budget_10.yaml"
  "${REPO_ROOT}/configs/ablations/lambda_budget_50.yaml"
)
NAMES=(ablation_lambda_budget_2 ablation_lambda_budget_10 ablation_lambda_budget_50)

announce_dry_run
require_data_root "${DATA_ROOT}"
require_manifest_dir "${MANIFEST_DIR}"
require_resume_checkpoint "${SHARED_PRETRAIN}"

for index in "${!CONFIGS[@]}"; do
  CONFIG="${CONFIGS[${index}]}"
  NAME="${NAMES[${index}]}"
  OUTPUT_DIR="${OUTPUT_ROOT}/${NAME}"
  require_file "${CONFIG}" "ablation configuration"
  OVERRIDES=(
    "data.root=${DATA_ROOT}"
    "data.manifest_dir=${MANIFEST_DIR}"
    "project.output_dir=${OUTPUT_DIR}"
    "train.epochs=${SWEEP_EPOCHS}"
    "train.phases.dynamic_epochs=${SWEEP_EPOCHS}"
    "train.phases.dynamic_ramp_epochs=${SWEEP_RAMP_EPOCHS}"
  )
  print_config "${CONFIG}" "${OVERRIDES[@]}"
  if [[ "${RESUME}" == "1" ]]; then
    CHECKPOINT="${OUTPUT_DIR}/checkpoints/last.pt"
    require_resume_checkpoint "${CHECKPOINT}"
    run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${CONFIG}" --device "${DEVICE}" --resume "${CHECKPOINT}" "${OVERRIDES[@]}"
  else
    require_fresh_output "${OUTPUT_DIR}"
    run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${CONFIG}" --device "${DEVICE}" --init-checkpoint "${SHARED_PRETRAIN}" "${OVERRIDES[@]}"
  fi
done
