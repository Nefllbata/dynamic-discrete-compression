#!/usr/bin/env bash
# Shared safety and portability helpers for reproducible experiment entry points.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/images}"
MANIFEST_DIR="${MANIFEST_DIR:-${REPO_ROOT}/data/manifests}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs}"
DEVICE="${DEVICE:-cpu}"
DRY_RUN="${DRY_RUN:-0}"
RESUME="${RESUME:-0}"

# Every public entry point may be invoked from outside the repository.  Python
# module helpers and relative user overrides must therefore start from this
# stable project root rather than the caller's current directory.
cd "${REPO_ROOT}"

if [[ "${DRY_RUN}" != "0" && "${DRY_RUN}" != "1" ]]; then
  echo "DRY_RUN must be 0 or 1, got '${DRY_RUN}'" >&2
  exit 2
fi
if [[ "${RESUME}" != "0" && "${RESUME}" != "1" ]]; then
  echo "RESUME must be 0 or 1, got '${RESUME}'" >&2
  exit 2
fi
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "Python executable is not available: ${PYTHON}" >&2
  exit 2
fi

announce_dry_run() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN=1: commands will be printed and not executed."
  fi
}

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "${path}" ]]; then
    echo "${label} does not exist: ${path}" >&2
    exit 2
  fi
}

require_manifest_dir() {
  local manifest_dir="$1"
  if [[ ! -d "${manifest_dir}" ]]; then
    echo "manifest directory does not exist: ${manifest_dir}" >&2
    exit 2
  fi
  local split
  for split in train val test; do
    require_file "${manifest_dir}/${split}.jsonl" "${split} manifest"
  done
}

require_data_root() {
  local root="$1"
  if [[ ! -d "${root}" ]]; then
    echo "data root does not exist: ${root}" >&2
    exit 2
  fi
}

require_fresh_output() {
  local output_dir="$1"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return
  fi
  if [[ -e "${output_dir}" && ! -d "${output_dir}" ]]; then
    echo "output path exists and is not a directory: ${output_dir}" >&2
    exit 2
  fi
  if [[ -d "${output_dir}" && -n "$(find "${output_dir}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "output directory is already nonempty; refusing to overwrite: ${output_dir}" >&2
    exit 2
  fi
}

require_resume_checkpoint() {
  local checkpoint="$1"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return
  fi
  require_file "${checkpoint}" "resume checkpoint"
}

run_command() {
  printf '+ '
  printf '%q ' "$@"
  printf '\n'
  if [[ "${DRY_RUN}" != "1" ]]; then
    "$@"
  fi
}

print_config() {
  local config="$1"
  shift
  require_file "${config}" "configuration"
  run_command "${PYTHON}" -m scripts.print_config --config "${config}" "$@"
}

data_overrides() {
  printf '%s\n' "data.root=${DATA_ROOT}" "data.manifest_dir=${MANIFEST_DIR}"
}
