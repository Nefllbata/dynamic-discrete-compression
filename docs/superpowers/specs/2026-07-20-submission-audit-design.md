# Submission Audit Design

## Scope

This change adds reproducible evidence for the existing implementation without
changing any compression model, training algorithm, TokenPacket field, or formal
experiment result.  The repository contains no formal results, so the audit must
distinguish a healthy code package from an experiment that is not yet ready for
submission.

## Components

`scripts/capture_environment.py` writes a privacy-safe JSON snapshot.  It records
versions and optional CUDA facts, but stores no user name, home directory, or
absolute local path.

`scripts/preflight_audit.py` runs the requested compile, test, CPU smoke, and
dry-run commands through `subprocess`.  Each command has a durable stdout and
stderr log plus timestamps, argv, working-directory representation, return code,
and status in `audit/preflight.json`.  Test child processes receive cache-safe
environment controls so preflight does not create repository bytecode or pytest
caches.

`scripts/check_submission.py` performs static packaging checks and writes
`audit/submission_audit.json`.  It reports two independent categories:

- blocking errors: malformed package contents, prohibited local artifacts, or a
  manifest entry falsely marked completed without its required outputs;
- readiness notices: experiments still marked `not_run` and missing formal
  results.  These set `submission_ready` false but do not claim that tests or
  implementation failed.

The shell smoke flow calls the checker in non-strict mode after it has exercised
training, codec, evaluation, calibration, analysis, and visualization.  It then
validates all expected temporary artifacts structurally, without treating random
smoke metrics as results.

## Test Strategy

`tests/test_submission_audit.py` creates a miniature copied project layout in
`tmp_path`, so tests verify real checker behavior without mutating the repository
or depending on data.  It covers a healthy `not_run` manifest, a false
`completed` manifest, missing result fields, and privacy-safe environment output.
The existing smoke and full pytest paths remain the end-to-end verification.

## CI

The workflow is a CPU-only Python 3.10/3.11 matrix.  It installs exactly
`requirements.txt`, caches pip downloads, and runs `python -m pytest -q`; it does
not generate data, upload checkpoints, or perform formal training.

## Design Decisions

- JSON paths are repository-relative where a path is needed, preventing audit
  records from leaking local absolute paths.
- `audit/` is a tracked documentation/output location, but generated JSON/logs
  are ignored so an actual preflight run does not dirty a submission.
- Large checkpoint and image checks scan only repository content and allow source
  assets needed by the project itself; test/runtime outputs outside the repository
  are never considered formal results.
