#!/usr/bin/env bash
# Controlled Tiny-ImageNet dynamic fine-codebook policy pilot.

set -euo pipefail

for required in DATA_ROOT MANIFEST_DIR SHARED_CHECKPOINT OUTPUT_ROOT DEVICE; do
  if [[ -z "${!required-}" ]]; then
    echo "${required} must be set for the dynamic codebook pilot" >&2
    exit 2
  fi
done

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
export PYTHONDONTWRITEBYTECODE=1
if [[ "${DEVICE}" == cuda* && "${CUBLAS_WORKSPACE_CONFIG-}" != ":4096:8" ]]; then
  echo "canonical CUDA pilot evaluation requires CUBLAS_WORKSPACE_CONFIG=:4096:8" >&2
  exit 2
fi
require_data_root "${DATA_ROOT}"
require_manifest_dir "${MANIFEST_DIR}"
require_file "${SHARED_CHECKPOINT}" "selected kmeans-only shared checkpoint"

PILOT_ROOT="${OUTPUT_ROOT%/}"
SELECTED_CONFIG="${REPO_ROOT}/configs/pilot_dynamic_codebook/selected_ema.yaml"
ALL_CONFIG="${REPO_ROOT}/configs/pilot_dynamic_codebook/all_candidate_ema.yaml"
FROZEN_CONFIG="${REPO_ROOT}/configs/pilot_dynamic_codebook/frozen_fine.yaml"
STATIC_192_CONFIG="${REPO_ROOT}/configs/pilot_dynamic_codebook/static_192.yaml"
STATIC_200_CONFIG="${REPO_ROOT}/configs/pilot_dynamic_codebook/static_200.yaml"
for config in "${SELECTED_CONFIG}" "${ALL_CONFIG}" "${FROZEN_CONFIG}" "${STATIC_192_CONFIG}" "${STATIC_200_CONFIG}"; do
  require_file "${config}" "dynamic codebook pilot configuration"
done
if [[ "${RESUME}" == "1" ]]; then
  if [[ -e "${PILOT_ROOT}" && ! -d "${PILOT_ROOT}" ]]; then
    echo "pilot output path exists and is not a directory: ${PILOT_ROOT}" >&2
    exit 2
  fi
else
  require_fresh_output "${PILOT_ROOT}"
fi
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
  local resume_checkpoint="${output}/checkpoints/last.pt"
  local checkpoint_args=()
  if [[ "${RESUME}" == "1" && -f "${resume_checkpoint}" ]]; then
    checkpoint_args=(--resume "${resume_checkpoint}")
  else
    require_fresh_output "${output}"
    checkpoint_args=(--init-checkpoint "${SHARED_CHECKPOINT}")
  fi
  print_config "${config}" "${BASE_OVERRIDES[@]}" "project.output_dir=${output}" "$@"
  run_command "${PYTHON}" "${REPO_ROOT}/train.py" --config "${config}" --device "${DEVICE}" \
    "${checkpoint_args[@]}" "${BASE_OVERRIDES[@]}" "project.output_dir=${output}" "$@"
}

if [[ "${DRY_RUN}" == "1" ]]; then
  for pair in "selected_ema:${SELECTED_CONFIG}" "all_candidate_ema:${ALL_CONFIG}" "frozen_fine:${FROZEN_CONFIG}"; do
    label="${pair%%:*}"
    config="${pair#*:}"
    run_train "${config}" "${PILOT_ROOT}/${label}"
  done
  echo "DRY_RUN=1: validation selection, static branches, and test audit would follow dynamic training."
  exit 0
fi

run_command "${PYTHON}" "${REPO_ROOT}/audit_dynamic_codebook_pilot.py" \
  --root "${PILOT_ROOT}" --device "${DEVICE}" --verify-shared-checkpoint "${SHARED_CHECKPOINT}"

mkdir -p "${PILOT_ROOT}"
if [[ ! -f "${PILOT_ROOT}/pilot_metadata.json" ]]; then
run_command "${PYTHON}" -c \
  "import json,sys; from pathlib import Path; out=Path(sys.argv[1]); out.write_text(json.dumps({'manifest_dir': str(Path(sys.argv[2]).resolve()), 'shared_checkpoint': str(Path(sys.argv[3]).resolve()), 'shared_checkpoint_sha256': sys.argv[4]}, indent=2)+'\\n', encoding='utf-8')" \
  "${PILOT_ROOT}/pilot_metadata.json" "${MANIFEST_DIR}" "${SHARED_CHECKPOINT}" \
  "$("${PYTHON}" -c "import hashlib,sys; p=sys.argv[1]; h=hashlib.sha256(); f=open(p,'rb'); [h.update(b) for b in iter(lambda:f.read(1048576),b'')]; print(h.hexdigest())" "${SHARED_CHECKPOINT}")"
fi

for pair in "selected_ema:${SELECTED_CONFIG}" "all_candidate_ema:${ALL_CONFIG}" "frozen_fine:${FROZEN_CONFIG}"; do
  label="${pair%%:*}"
  config="${pair#*:}"
  run_train "${config}" "${PILOT_ROOT}/${label}"
done

run_command "${PYTHON}" "${REPO_ROOT}/audit_dynamic_codebook_pilot.py" \
  --root "${PILOT_ROOT}" --device "${DEVICE}" --stage validate

SELECTED_POLICY="$("${PYTHON}" -c "import json,sys; p=json.load(open(sys.argv[1], encoding='utf-8')); assert p.get('selection_status') == 'pass' and p.get('selected_policy'); print(p['selected_policy'])" "${PILOT_ROOT}/dynamic_policy_selection.json")" || {
  echo "Validation rejected every dynamic policy; static training and test are intentionally skipped." >&2
  exit 3
}
case "${SELECTED_POLICY}" in
  selected_ema|all_candidate_ema|frozen_fine) ;;
  *) echo "Invalid selected dynamic policy '${SELECTED_POLICY}'" >&2; exit 4 ;;
esac

run_train "${STATIC_192_CONFIG}" "${PILOT_ROOT}/static_192" \
  "quantizer.fine.dynamic_update_policy=${SELECTED_POLICY}"
run_train "${STATIC_200_CONFIG}" "${PILOT_ROOT}/static_200" \
  "quantizer.fine.dynamic_update_policy=${SELECTED_POLICY}"

run_command "${PYTHON}" "${REPO_ROOT}/audit_dynamic_codebook_pilot.py" \
  --root "${PILOT_ROOT}" --device "${DEVICE}" --stage final
