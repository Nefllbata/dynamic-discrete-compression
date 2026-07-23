#!/usr/bin/env bash
# Run the immutable post-pilot decision audit; it never starts training.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

PILOT_ROOT="${PILOT_ROOT:-/data5/lll_sh/outputs/pilot_gatefix}"
BASELINE_ROOT="${BASELINE_ROOT:-/data5/lll_sh/outputs/pilot}"
AUDIT_DIR="${PILOT_ROOT}/decision_audit"

announce_dry_run
if [[ ! -d "${PILOT_ROOT}" ]]; then
  echo "PILOT_ROOT does not exist: ${PILOT_ROOT}" >&2
  exit 2
fi
if [[ ! -d "${BASELINE_ROOT}" ]]; then
  echo "BASELINE_ROOT does not exist: ${BASELINE_ROOT}" >&2
  exit 2
fi
if [[ "${DRY_RUN}" != "1" && -e "${AUDIT_DIR}" ]]; then
  echo "decision audit directory already exists; refusing to overwrite: ${AUDIT_DIR}" >&2
  exit 2
fi

echo "Pilot root: ${PILOT_ROOT}"
echo "Baseline root: ${BASELINE_ROOT}"
echo "Device: ${DEVICE}"
echo "Output: ${AUDIT_DIR}"
if [[ "${DEVICE}" == cuda* ]]; then
  # The formal gate-stability collector is canonical FP32; set the workspace
  # before Python starts rather than accepting a nondeterministic warning.
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
fi
run_command "${PYTHON}" audit_pilot.py \
  --pilot-root "${PILOT_ROOT}" \
  --baseline-root "${BASELINE_ROOT}" \
  --device "${DEVICE}"
