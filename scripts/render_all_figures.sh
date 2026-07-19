#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

announce_dry_run
require_data_root "${DATA_ROOT}"
require_manifest_dir "${MANIFEST_DIR}"
CONFIG="${REPO_ROOT}/configs/dynamic_cfrvq_r050.yaml"
require_file "${CONFIG}" "reference visualization configuration"
print_config "${CONFIG}" "data.root=${DATA_ROOT}" "data.manifest_dir=${MANIFEST_DIR}" "project.output_dir=${OUTPUT_ROOT}/dynamic_cfrvq_r050"

EVALUATION_ROOT="${OUTPUT_ROOT}/evaluations"
RUNS=(fixed_vq dynamic_cfrvq_r025 dynamic_cfrvq_r050 dynamic_cfrvq_r075 static_cfrvq_192 static_cfrvq_200)
for name in "${RUNS[@]}"; do
  RESULTS_DIR="${EVALUATION_ROOT}/${name}/test"
  ANALYSIS_DIR="${RESULTS_DIR}/analysis"
  FIGURES_DIR="${RESULTS_DIR}/figures"
  if [[ "${DRY_RUN}" != "1" ]]; then
    require_file "${RESULTS_DIR}/per_image.csv" "evaluation per-image CSV"
  fi
  require_fresh_output "${ANALYSIS_DIR}"
  run_command "${PYTHON}" "${REPO_ROOT}/analyze_tokens.py" --per-image-csv "${RESULTS_DIR}/per_image.csv" --manifest "${MANIFEST_DIR}/test.jsonl" --output-dir "${ANALYSIS_DIR}"
  require_fresh_output "${FIGURES_DIR}"
  run_command "${PYTHON}" "${REPO_ROOT}/visualize.py" --results-dir "${RESULTS_DIR}" --analysis-csv "${ANALYSIS_DIR}/per_image_with_complexity.csv" --output-dir "${FIGURES_DIR}"
done
