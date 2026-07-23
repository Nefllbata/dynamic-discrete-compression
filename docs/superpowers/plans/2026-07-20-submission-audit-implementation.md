# Submission Audit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add deterministic environment, preflight, and submission-audit evidence for the existing compression project.

**Architecture:** Three standard-library scripts separate environment capture, subprocess evidence capture, and repository-policy checks.  Smoke invokes the non-strict policy checker and verifies its own temporary artifacts.  Tests use temporary repository fixtures rather than formal data or results.

**Tech Stack:** Python 3.10+, standard library, PyYAML, pytest, Bash, GitHub Actions.

---

### Task 1: Submission-audit tests and checker

**Files:**
- Create: `tests/test_submission_audit.py`
- Create: `scripts/check_submission.py`
- Create: `audit/README.md`

- [ ] Write tests for a healthy `not_run` manifest, a false `completed` entry,
  missing result fields, required source checks, and JSON output.
- [ ] Run the new test and verify it fails because the checker module is absent.
- [ ] Implement a root-contained, machine-readable checker with separate
  `blocking_errors` and `readiness_notices` lists.
- [ ] Run `python -m pytest tests/test_submission_audit.py -q` and verify pass.

### Task 2: Environment and preflight evidence

**Files:**
- Create: `scripts/capture_environment.py`
- Create: `scripts/preflight_audit.py`
- Modify: `.gitignore`

- [ ] Add failing tests for privacy-safe environment JSON and preflight record
  schema.
- [ ] Implement version/device collection and a command runner that preserves
  stdout/stderr files, return codes, timestamps, argv, and relative working
  directory.
- [ ] Run targeted tests and verify pass.

### Task 3: Smoke, CI, and checklist

**Files:**
- Modify: `scripts/smoke_test.sh`
- Create: `.github/workflows/ci.yml`
- Create: `SUBMISSION_CHECKLIST.md`
- Modify: `experiments/manifest.yaml`

- [ ] Extend the smoke script with non-strict submission checking and structural
  assertions for checkpoint-selection, codec, evaluation, analysis, and figure
  files.
- [ ] Add CPU-only Python 3.10/3.11 CI and a manual submission checklist.
- [ ] Correct dynamic required outputs to include `best_budget.pt`.
- [ ] Run full pytest, CPU smoke, preflight, and strict submission audit.

### Task 4: Final evidence review

**Files:**
- Modify: `audit/README.md`

- [ ] Read generated audit JSON and confirm every preflight command has a zero
  return code.
- [ ] Confirm no generated audit log, cache, data, or checkpoint is staged for
  submission.
- [ ] Report the non-blocking absence of formal results separately from code
  health.
