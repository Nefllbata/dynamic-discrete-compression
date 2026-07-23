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
  run_command "${PYTHON}" "${REPO_ROOT}/scripts/check_submission.py" --root "${REPO_ROOT}"
  "${PYTHON}" -c '
import csv
import json
import math
from pathlib import Path
import sys

import torch

fixed, coarse, full, dynamic, tokens, decoded, val_dir, test_dir, analysis, figures, audit_path = map(Path, sys.argv[1:])

def load_json(path):
    if not path.is_file():
        raise AssertionError(f"missing JSON artifact: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError(f"JSON artifact must be an object: {path}")
    return value

def load_csv(path, required):
    if not path.is_file():
        raise AssertionError(f"missing CSV artifact: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise AssertionError(f"CSV artifact is empty: {path}")
    missing = set(required).difference(rows[0])
    if missing:
        raise AssertionError(f"CSV artifact lacks fields {sorted(missing)}: {path}")
    if any(not row.get("id", "") for row in rows if "id" in required):
        raise AssertionError(f"CSV artifact has empty id: {path}")
    return rows

for directory in (fixed, coarse, full, dynamic):
    last = directory / "checkpoints" / "last.pt"
    if not last.is_file():
        raise AssertionError(f"missing training checkpoint: {last}")
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    if int(checkpoint["global_step"]) < 2:
        raise AssertionError(f"smoke stage did not consume two optimization batches: {last}")

if not (fixed / "checkpoints" / "best.pt").is_file():
    raise AssertionError("fixed smoke stage did not create best.pt")
for path in (dynamic / "checkpoints" / "best_budget.pt", dynamic / "checkpoints" / "best.pt"):
    if not path.is_file():
        raise AssertionError(f"dynamic smoke stage did not create budget-aware checkpoint: {path}")
selection = load_json(dynamic / "checkpoints" / "checkpoint_selection.json")
for field in ("selected_epoch", "rate_error", "reconstruction_loss", "fallback_used"):
    if field not in selection:
        raise AssertionError(f"checkpoint selection lacks {field}")

train_log = dynamic / "logs" / "train.jsonl"
records = [json.loads(line) for line in train_log.read_text(encoding="utf-8").splitlines() if line.strip()]
if not records or not math.isfinite(float(records[-1]["budget_loss"])):
    raise AssertionError("dynamic smoke did not complete a finite budget backward step")

if not any(tokens.glob("*.npz")):
    raise AssertionError("smoke encode did not save a TokenPacket NPZ")
load_csv(tokens / "encode_summary.csv", ("id", "token_count", "core_bits"))
if not any((decoded / "reconstructions").glob("*.png")):
    raise AssertionError("smoke independent decode did not save a PNG")
load_csv(decoded / "decode_summary.csv", ("id", "token_count", "core_bits"))

for directory in (val_dir, test_dir):
    metrics = load_json(directory / "metrics.json")
    if int(metrics.get("image_count", 0)) <= 0:
        raise AssertionError(f"evaluation has no images: {directory}")
    load_csv(directory / "per_image.csv", ("id", "mse", "psnr", "ssim", "token_count"))
calibration = load_json(val_dir / "threshold_calibration.json")
if not math.isfinite(float(calibration["threshold"])):
    raise AssertionError("threshold calibration is not finite")

load_json(analysis / "analysis_summary.json")
load_csv(analysis / "per_image_with_complexity.csv", ("id", "complexity", "token_count"))
for filename in ("token_histogram.png", "complexity_token_scatter.png", "quality_vs_tokens.png"):
    if not (analysis / filename).is_file():
        raise AssertionError(f"missing analysis figure: {filename}")
if not any(figures.glob("*.png")):
    raise AssertionError("visualization produced no report figure")

audit = load_json(audit_path)
if audit.get("blocking_errors"):
    raise AssertionError(f"submission audit found packaging blockers: {audit['"'"'blocking_errors'"'"']}")
if audit.get("submission_ready") is not False:
    raise AssertionError("smoke outputs must not be presented as formal submission results")
' "${FIXED_OUTPUT}" "${COARSE_OUTPUT}" "${FULL_OUTPUT}" "${DYNAMIC_OUTPUT}" "${TOKENS_DIR}" "${DECODE_DIR}" "${VAL_DIR}" "${TEST_DIR}" "${ANALYSIS_DIR}" "${FIGURES_DIR}" "${REPO_ROOT}/audit/submission_audit.json"
  echo "Smoke artifacts were written to ${WORK_DIR}; they are retained for inspection."
fi
