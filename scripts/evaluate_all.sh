#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

announce_dry_run
require_data_root "${DATA_ROOT}"
require_manifest_dir "${MANIFEST_DIR}"

BASE_OVERRIDES=("data.root=${DATA_ROOT}" "data.manifest_dir=${MANIFEST_DIR}")
EVALUATION_ROOT="${OUTPUT_ROOT}/evaluations"

evaluate_fixed_or_static() {
  local config="$1"
  local name="$2"
  local checkpoint="$3"
  local output_dir="${EVALUATION_ROOT}/${name}/test"
  local train_output="${OUTPUT_ROOT}/${name}"
  local overrides=("${BASE_OVERRIDES[@]}" "project.output_dir=${train_output}")
  require_file "${config}" "evaluation configuration"
  require_resume_checkpoint "${checkpoint}"
  print_config "${config}" "${overrides[@]}"
  require_fresh_output "${output_dir}"
  run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" --config "${config}" --checkpoint "${checkpoint}" --split test --device "${DEVICE}" --official --output-dir "${output_dir}" "${overrides[@]}"
}

evaluate_dynamic() {
  local config="$1"
  local name="$2"
  local checkpoint="$3"
  local train_output="${OUTPUT_ROOT}/${name}"
  local selection_file="${train_output}/checkpoints/checkpoint_selection.json"
  local val_dir="${EVALUATION_ROOT}/${name}/val"
  local test_dir="${EVALUATION_ROOT}/${name}/test"
  local overrides=("${BASE_OVERRIDES[@]}" "project.output_dir=${train_output}")
  require_file "${config}" "dynamic evaluation configuration"
  require_resume_checkpoint "${checkpoint}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN=1: would require final-budget checkpoint selection ${selection_file}"
  else
    require_file "${selection_file}" "dynamic checkpoint selection"
    local constraint_satisfied
    constraint_satisfied="$("${PYTHON}" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("constraint_satisfied"))' "${selection_file}")"
    if [[ "${constraint_satisfied}" != "True" ]]; then
      if [[ "${ALLOW_BUDGET_FALLBACK:-0}" == "1" ]]; then
        echo "WARNING: ${name} did not satisfy its final soft-rate constraint; evaluating documented fallback checkpoint because ALLOW_BUDGET_FALLBACK=1." >&2
      else
        echo "Refusing formal test evaluation for ${name}: checkpoint selection is a budget fallback. Set ALLOW_BUDGET_FALLBACK=1 to override intentionally." >&2
        exit 2
      fi
    fi
  fi
  print_config "${config}" "${overrides[@]}"
  require_fresh_output "${val_dir}"
  run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" --config "${config}" --checkpoint "${checkpoint}" --split val --device "${DEVICE}" --calibrate-threshold --output-dir "${val_dir}" "${overrides[@]}"
  require_fresh_output "${test_dir}"
  run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" --config "${config}" --checkpoint "${checkpoint}" --split test --device "${DEVICE}" --threshold-file "${val_dir}/threshold_calibration.json" --official --output-dir "${test_dir}" "${overrides[@]}"
}

evaluate_endpoint() {
  local mode="$1"
  local output_dir="${EVALUATION_ROOT}/shared_pretrain_${mode}/test"
  local config="${REPO_ROOT}/configs/shared_adaptive_pretrain.yaml"
  local checkpoint="${OUTPUT_ROOT}/shared_adaptive_pretrain/checkpoints/shared_full_best.pt"
  local overrides=("${BASE_OVERRIDES[@]}" "project.output_dir=${OUTPUT_ROOT}/shared_adaptive_pretrain")
  require_file "${config}" "shared endpoint configuration"
  require_resume_checkpoint "${checkpoint}"
  print_config "${config}" "${overrides[@]}"
  require_fresh_output "${output_dir}"
  run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" --config "${config}" --checkpoint "${checkpoint}" --split test --mode "${mode}" --device "${DEVICE}" --output-dir "${output_dir}" "${overrides[@]}"
}

evaluate_fixed_or_static "${REPO_ROOT}/configs/fixed_vq.yaml" fixed_vq "${OUTPUT_ROOT}/fixed_vq/checkpoints/fixed_best.pt"
evaluate_dynamic "${REPO_ROOT}/configs/dynamic_cfrvq_r025.yaml" dynamic_cfrvq_r025 "${OUTPUT_ROOT}/dynamic_cfrvq_r025/checkpoints/dynamic_best_budget.pt"
evaluate_dynamic "${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml" dynamic_cfrvq_r050 "${OUTPUT_ROOT}/dynamic_cfrvq_r050/checkpoints/dynamic_best_budget.pt"
evaluate_dynamic "${REPO_ROOT}/configs/dynamic_cfrvq_r075.yaml" dynamic_cfrvq_r075 "${OUTPUT_ROOT}/dynamic_cfrvq_r075/checkpoints/dynamic_best_budget.pt"
evaluate_fixed_or_static "${REPO_ROOT}/configs/static_cfrvq_192.yaml" static_cfrvq_192 "${OUTPUT_ROOT}/static_cfrvq_192/checkpoints/static_best.pt"
evaluate_fixed_or_static "${REPO_ROOT}/configs/static_cfrvq_200.yaml" static_cfrvq_200 "${OUTPUT_ROOT}/static_cfrvq_200/checkpoints/static_best.pt"
evaluate_endpoint coarse
evaluate_endpoint full

compare_runs() {
  local name="$1"
  shift
  local output_dir="${EVALUATION_ROOT}/comparisons/${name}"
  require_fresh_output "${output_dir}"
  run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" --compare "$@" --output-dir "${output_dir}"
}

compare_runs fixed_vs_dynamic_r075 "${EVALUATION_ROOT}/fixed_vq/test" "${EVALUATION_ROOT}/dynamic_cfrvq_r075/test"
compare_runs payload_static192_vs_dynamic_r050 "${EVALUATION_ROOT}/static_cfrvq_192/test" "${EVALUATION_ROOT}/dynamic_cfrvq_r050/test"
compare_runs total_bits_static200_vs_dynamic_r050 "${EVALUATION_ROOT}/static_cfrvq_200/test" "${EVALUATION_ROOT}/dynamic_cfrvq_r050/test"
