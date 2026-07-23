#!/usr/bin/env bash
set -euo pipefail

for required in DATA_ROOT MANIFEST_DIR OUTPUT_ROOT DEVICE; do
  if [[ -z "${!required-}" ]]; then
    echo "${required} must be set for the real codebook pilot" >&2
    exit 2
  fi
done

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
export PYTHONDONTWRITEBYTECODE=1
if [[ "${DEVICE}" == cuda* && "${CUBLAS_WORKSPACE_CONFIG-}" != ":4096:8" ]]; then
  echo "canonical codebook initialization on CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8" >&2
  exit 2
fi
require_data_root "${DATA_ROOT}"
require_manifest_dir "${MANIFEST_DIR}"

PILOT_ROOT="${OUTPUT_ROOT%/}"
COARSE_CONFIG="${REPO_ROOT}/configs/pilot_codebook/coarse_shared.yaml"
RANDOM_CONFIG="${REPO_ROOT}/configs/pilot_codebook/full_random.yaml"
KMEANS_CONFIG="${REPO_ROOT}/configs/pilot_codebook/full_kmeans.yaml"
RECYCLE_CONFIG="${REPO_ROOT}/configs/pilot_codebook/full_kmeans_recycle.yaml"
for config in "${COARSE_CONFIG}" "${RANDOM_CONFIG}" "${KMEANS_CONFIG}" "${RECYCLE_CONFIG}"; do
  require_file "${config}" "codebook pilot configuration"
done
require_fresh_output "${PILOT_ROOT}"
announce_dry_run

BATCH_SIZE="${PILOT_BATCH_SIZE:-16}"
WORKERS="${PILOT_NUM_WORKERS:-4}"
BASE_OVERRIDES=(
  "data.root=${DATA_ROOT}"
  "data.manifest_dir=${MANIFEST_DIR}"
  "data.batch_size=${BATCH_SIZE}"
  "data.num_workers=${WORKERS}"
)

run_train() {
  local config="$1"
  local output="$2"
  shift 2
  local overrides=("${BASE_OVERRIDES[@]}" "project.output_dir=${output}")
  print_config "${config}" "${overrides[@]}"
  require_fresh_output "${output}"
  run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${config}" --device "${DEVICE}" "$@" "${overrides[@]}"
}

run_evaluate() {
  local config="$1"
  local checkpoint="$2"
  local split="$3"
  local output="$4"
  shift 4
  require_fresh_output "${output}"
  run_command "${PYTHON}" "${REPO_ROOT}/evaluate.py" --config "${config}" --checkpoint "${checkpoint}" --split "${split}" --output-dir "${output}" --device "${DEVICE}" "${BASE_OVERRIDES[@]}" "$@"
}

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY_RUN=1: the pilot command graph is validated but real manifests/checkpoints are not created."
  exit 0
fi
mkdir -p "${PILOT_ROOT}"
"${PYTHON}" - "${PILOT_ROOT}/pilot_metadata.json" "${MANIFEST_DIR}" <<'PY'
import json
import sys
from pathlib import Path
output, manifest_dir = map(Path, sys.argv[1:])
output.write_text(json.dumps({"manifest_dir": str(manifest_dir.resolve())}, indent=2) + "\n", encoding="utf-8")
PY

COMMON="${PILOT_ROOT}/common_coarse"
run_train "${COARSE_CONFIG}" "${COMMON}"
COARSE_CHECKPOINT="${COMMON}/checkpoints/coarse_end.pt"
require_file "${COARSE_CHECKPOINT}" "common coarse checkpoint"
COARSE_SHA="$(${PYTHON} - "${COARSE_CHECKPOINT}" <<'PY'
import hashlib, sys
path = sys.argv[1]
h = hashlib.sha256()
with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
        h.update(chunk)
print(h.hexdigest())
PY
)"
printf '%s\n' "${COARSE_SHA}" > "${PILOT_ROOT}/common_coarse_sha256.txt"

RANDOM_BASELINE="${PILOT_ROOT}/random_baseline"
KMEANS="${PILOT_ROOT}/kmeans_only"
RECYCLE="${PILOT_ROOT}/kmeans_recycle"
run_train "${RANDOM_CONFIG}" "${RANDOM_BASELINE}" --init-checkpoint "${COARSE_CHECKPOINT}"
run_train "${KMEANS_CONFIG}" "${KMEANS}" --init-checkpoint "${COARSE_CHECKPOINT}"
CENTERS="${KMEANS}/logs/initial_centers.pt"
require_file "${CENTERS}" "k-means initial centers artifact"
run_train "${RECYCLE_CONFIG}" "${RECYCLE}" --init-checkpoint "${COARSE_CHECKPOINT}" "quantizer.fine.initialization.centers_path=${CENTERS}"

run_evaluate "${COARSE_CONFIG}" "${COARSE_CHECKPOINT}" val "${COMMON}/evaluations/val_full" --mode coarse
for pair in "${RANDOM_CONFIG}:${RANDOM_BASELINE}" "${KMEANS_CONFIG}:${KMEANS}" "${RECYCLE_CONFIG}:${RECYCLE}"; do
  config="${pair%%:*}"
  output="${pair#*:}"
  run_evaluate "${config}" "${output}/checkpoints/last.pt" val "${output}/evaluations/val_full" --mode full
done

run_command "${PYTHON}" "${REPO_ROOT}/audit_codebook_variants.py" --root "${PILOT_ROOT}" --device "${DEVICE}"
SELECTED="$(${PYTHON} - "${PILOT_ROOT}/codebook_selection.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding='utf-8'))
if value.get('selection_status') != 'pass' or not isinstance(value.get('selected_variant'), str):
    raise SystemExit(3)
print(value['selected_variant'])
PY
)" || {
  echo "Validation did not select a repair variant; test and dynamic/static stages are intentionally skipped." >&2
  exit 3
}
case "${SELECTED}" in
  random_baseline) SELECTED_CONFIG="${RANDOM_CONFIG}" ;;
  kmeans_only) SELECTED_CONFIG="${KMEANS_CONFIG}" ;;
  kmeans_recycle) SELECTED_CONFIG="${RECYCLE_CONFIG}" ;;
  *) echo "invalid selected variant '${SELECTED}'" >&2; exit 4 ;;
esac
run_evaluate "${SELECTED_CONFIG}" "${PILOT_ROOT}/${SELECTED}/checkpoints/last.pt" test "${PILOT_ROOT}/selected_test" --mode full
run_command "${PYTHON}" "${REPO_ROOT}/audit_codebook_variants.py" --root "${PILOT_ROOT}" --device "${DEVICE}" --selected-test
