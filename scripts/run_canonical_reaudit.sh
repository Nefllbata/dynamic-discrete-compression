#!/usr/bin/env bash
# Re-evaluate one completed dynamic pilot without training or overwriting it.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PILOT_ROOT="${PILOT_ROOT:-/data5/lll_sh/outputs/pilot_gatefix}"
BASELINE_ROOT="${BASELINE_ROOT:-/data5/lll_sh/outputs/pilot}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PILOT_ROOT}/canonical_reaudit}"
# Set canonical pilot defaults before common.sh supplies generic repo defaults.
DATA_ROOT="${DATA_ROOT:-/data5/lll_sh/dataset/tiny-imagenet-200/train}"
MANIFEST_DIR="${MANIFEST_DIR:-/data5/lll_sh/dataset/tiny-imagenet-200/manifests/pilot}"
DEVICE="${DEVICE:-cuda}"
source "${SCRIPT_DIR}/common.sh"

CONFIG="${REPO_ROOT}/configs/pilot/dynamic_cfrvq_r050.yaml"
CHECKPOINT="${PILOT_ROOT}/dynamic_r050/checkpoints/best_budget.pt"

announce_dry_run
require_file "${CONFIG}" "canonical pilot config"
require_file "${CHECKPOINT}" "dynamic best_budget checkpoint"
require_manifest_dir "${MANIFEST_DIR}"
require_data_root "${DATA_ROOT}"
if [[ "${DEVICE}" == cuda* ]]; then
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
fi
if [[ "${DRY_RUN}" != "1" && -e "${OUTPUT_ROOT}" ]]; then
  echo "canonical re-audit output already exists; refusing to overwrite: ${OUTPUT_ROOT}" >&2
  exit 2
fi

OVERRIDES=("data.root=${DATA_ROOT}" "data.manifest_dir=${MANIFEST_DIR}" "project.output_dir=${OUTPUT_ROOT}")
print_config "${CONFIG}" "${OVERRIDES[@]}"

for RUN in canonical_run_a canonical_run_b; do
  VAL_DIR="${OUTPUT_ROOT}/${RUN}/val"
  TEST_DIR="${OUTPUT_ROOT}/${RUN}/test"
  run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" \
    --config "${CONFIG}" --checkpoint "${CHECKPOINT}" --split val --calibrate-threshold \
    --inference-profile canonical --device "${DEVICE}" --output-dir "${VAL_DIR}" "${OVERRIDES[@]}"
  run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" \
    --config "${CONFIG}" --checkpoint "${CHECKPOINT}" --split test \
    --threshold-file "${VAL_DIR}/threshold_calibration.json" --inference-profile canonical \
    --official --device "${DEVICE}" --output-dir "${TEST_DIR}" "${OVERRIDES[@]}"
done

if [[ "${DRY_RUN}" == "1" ]]; then
  THRESHOLD="0.5"
else
  THRESHOLD="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["threshold"])' "${OUTPUT_ROOT}/canonical_run_a/val/threshold_calibration.json")"
fi
MODE_DIRS=()
for MODE in current_fast_fp32 no_tf32 deterministic_backend canonical_microbatch1; do
  MODE_DIR="${OUTPUT_ROOT}/determinism_modes/${MODE}"
  MODE_DIRS+=("${MODE_DIR}")
  run_command "${PYTHON}" "${REPO_ROOT}/audit_inference_determinism.py" \
    --config "${CONFIG}" --checkpoint "${CHECKPOINT}" --split test \
    --threshold "${THRESHOLD}" --modes "${MODE}" \
    --device "${DEVICE}" --output-dir "${MODE_DIR}" "${OVERRIDES[@]}"
done
run_command "${PYTHON}" "${REPO_ROOT}/audit_inference_determinism.py" \
  --combine-dirs "${MODE_DIRS[@]}" --output-dir "${OUTPUT_ROOT}/determinism"

run_command "${PYTHON}" "${REPO_ROOT}/audit_inference_determinism.py" \
  --compare-runs "${OUTPUT_ROOT}/canonical_run_a" "${OUTPUT_ROOT}/canonical_run_b" \
  --output-dir "${OUTPUT_ROOT}/fresh_process_comparison.json"

echo "Canonical re-audit outputs: ${OUTPUT_ROOT}"
