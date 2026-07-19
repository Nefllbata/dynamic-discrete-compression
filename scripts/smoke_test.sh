#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

announce_dry_run
if [[ "${DRY_RUN}" == "1" ]]; then
  WORK_DIR="${SMOKE_WORK_DIR:-/tmp/dynamic-discrete-compression-smoke}"
else
  WORK_DIR="${SMOKE_WORK_DIR:-$(mktemp -d)}"
fi
if [[ "${DATA_ROOT}" == "${REPO_ROOT}/data/images" ]]; then
  SMOKE_DATA_ROOT="${WORK_DIR}/images"
else
  SMOKE_DATA_ROOT="${DATA_ROOT}"
fi
if [[ "${MANIFEST_DIR}" == "${REPO_ROOT}/data/manifests" ]]; then
  SMOKE_MANIFEST_DIR="${WORK_DIR}/manifests"
else
  SMOKE_MANIFEST_DIR="${MANIFEST_DIR}"
fi
if [[ "${OUTPUT_ROOT}" == "${REPO_ROOT}/outputs" ]]; then
  SMOKE_OUTPUT_ROOT="${WORK_DIR}/outputs"
else
  SMOKE_OUTPUT_ROOT="${OUTPUT_ROOT}"
fi

run_command "${PYTHON}" -m pytest -q
run_command "${PYTHON}" -m scripts.smoke_fixture --data-root "${SMOKE_DATA_ROOT}" --manifest-dir "${SMOKE_MANIFEST_DIR}"

OVERRIDES=(
  "data.root=${SMOKE_DATA_ROOT}"
  "data.manifest_dir=${SMOKE_MANIFEST_DIR}"
  "data.num_classes=3"
  "data.max_train_per_class=1"
  "data.max_val_per_class=1"
  "data.max_test_per_class=1"
  "data.batch_size=2"
  "data.num_workers=0"
  "train.epochs=1"
)

run_stage() {
  local config="$1"
  local output="$2"
  shift 2
  local stage_overrides=("${OVERRIDES[@]}" "project.output_dir=${output}" "$@")
  require_file "${config}" "smoke configuration"
  print_config "${config}" "${stage_overrides[@]}"
  require_fresh_output "${output}"
  run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${config}" --device "${DEVICE}" --smoke-test "${stage_overrides[@]}"
}

FIXED_OUTPUT="${SMOKE_OUTPUT_ROOT}/fixed"
COARSE_OUTPUT="${SMOKE_OUTPUT_ROOT}/coarse"
FULL_OUTPUT="${SMOKE_OUTPUT_ROOT}/full"
DYNAMIC_OUTPUT="${SMOKE_OUTPUT_ROOT}/dynamic"
run_stage "${REPO_ROOT}/configs/fixed_vq.yaml" "${FIXED_OUTPUT}"
run_stage "${REPO_ROOT}/configs/shared_adaptive_pretrain.yaml" "${COARSE_OUTPUT}" "train.phases.coarse_epochs=1" "train.phases.full_epochs=0" "train.phases.dynamic_epochs=0" "train.phases.dynamic_ramp_epochs=0"
if [[ "${DRY_RUN}" != "1" ]]; then
  require_resume_checkpoint "${COARSE_OUTPUT}/checkpoints/last.pt"
fi
FULL_OVERRIDES=("${OVERRIDES[@]}" "project.output_dir=${FULL_OUTPUT}" "train.phases.coarse_epochs=0" "train.phases.full_epochs=1" "train.phases.dynamic_epochs=0" "train.phases.dynamic_ramp_epochs=0")
print_config "${REPO_ROOT}/configs/shared_adaptive_pretrain.yaml" "${FULL_OVERRIDES[@]}"
require_fresh_output "${FULL_OUTPUT}"
run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${REPO_ROOT}/configs/shared_adaptive_pretrain.yaml" --device "${DEVICE}" --smoke-test --init-checkpoint "${COARSE_OUTPUT}/checkpoints/last.pt" "${FULL_OVERRIDES[@]}"
DYNAMIC_OVERRIDES=("${OVERRIDES[@]}" "project.output_dir=${DYNAMIC_OUTPUT}" "train.phases.coarse_epochs=0" "train.phases.full_epochs=0" "train.phases.dynamic_epochs=1" "train.phases.dynamic_ramp_epochs=0")
if [[ "${DRY_RUN}" != "1" ]]; then
  require_resume_checkpoint "${FULL_OUTPUT}/checkpoints/last.pt"
fi
print_config "${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml" "${DYNAMIC_OVERRIDES[@]}"
require_fresh_output "${DYNAMIC_OUTPUT}"
run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml" --device "${DEVICE}" --smoke-test --init-checkpoint "${FULL_OUTPUT}/checkpoints/last.pt" "${DYNAMIC_OVERRIDES[@]}"

SOURCE_IMAGE="${SMOKE_DATA_ROOT}/alpha/0.png"
TOKENS_DIR="${SMOKE_OUTPUT_ROOT}/tokens"
DECODE_DIR="${SMOKE_OUTPUT_ROOT}/decoded"
run_command "${PYTHON}" "${REPO_ROOT}/encode.py" --config "${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml" --checkpoint "${DYNAMIC_OUTPUT}/checkpoints/last.pt" --input "${SOURCE_IMAGE}" --output "${TOKENS_DIR}" --threshold 0.5 --device "${DEVICE}" "${DYNAMIC_OVERRIDES[@]}"
run_command "${PYTHON}" "${REPO_ROOT}/decode.py" --config "${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml" --checkpoint "${DYNAMIC_OUTPUT}/checkpoints/last.pt" --tokens "${TOKENS_DIR}" --output "${DECODE_DIR}" --device "${DEVICE}" "${DYNAMIC_OVERRIDES[@]}"

VAL_DIR="${SMOKE_OUTPUT_ROOT}/evaluation/val"
TEST_DIR="${SMOKE_OUTPUT_ROOT}/evaluation/test"
run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" --config "${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml" --checkpoint "${DYNAMIC_OUTPUT}/checkpoints/last.pt" --split val --device "${DEVICE}" --calibrate-threshold --output-dir "${VAL_DIR}" "${DYNAMIC_OVERRIDES[@]}"
run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" --config "${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml" --checkpoint "${DYNAMIC_OUTPUT}/checkpoints/last.pt" --split test --device "${DEVICE}" --threshold-file "${VAL_DIR}/threshold_calibration.json" --output-dir "${TEST_DIR}" "${DYNAMIC_OVERRIDES[@]}"
ANALYSIS_DIR="${TEST_DIR}/analysis"
FIGURES_DIR="${TEST_DIR}/figures"
run_command "${PYTHON}" "${REPO_ROOT}/analyze_tokens.py" --per-image-csv "${TEST_DIR}/per_image.csv" --manifest "${SMOKE_MANIFEST_DIR}/test.jsonl" --output-dir "${ANALYSIS_DIR}"
run_command "${PYTHON}" "${REPO_ROOT}/visualize.py" --results-dir "${TEST_DIR}" --analysis-csv "${ANALYSIS_DIR}/per_image_with_complexity.csv" --output-dir "${FIGURES_DIR}"

if [[ "${DRY_RUN}" != "1" ]]; then
  echo "Smoke artifacts were written to ${WORK_DIR}; they are retained for inspection."
fi
