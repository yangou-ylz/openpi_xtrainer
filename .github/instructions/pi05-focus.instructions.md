---
applyTo: "src/openpi/training/**,src/openpi/policies/**,src/openpi/robots/**,scripts/**,examples/**,docs/**"
description: "Use when implementing pi0.5 training/deployment and robot configuration adaptation in openpi. Enforce strict scope, validation, and response phrase requirements."
---

# File-scoped instructions for pi0.5 feature work

## Feature focus
This instruction applies only to Feature X:
- pi0.5 model training and deployment
- adaptation to the user's robot configuration

When editing files matched by `applyTo`, prioritize these tasks only.

## Change filtering
For each proposed change, verify all conditions:
- Directly supports Feature X.
- Does not introduce UI work.
- Does not refactor unrelated modules.
- Does not alter core training strategy.

If any condition fails, do not implement and ask the user.

## Required implementation notes in replies
Every reply must include this exact phrase:
- 本次改动与功能X的直接关系

Then provide a short mapping between modified files and Feature X impact.

## Validation checklist
After each edit in matched paths, run:
1. `uv run ruff check <changed_paths>`
2. `uv run python -m compileall <changed_paths>`
3. One relevant check command:
   - `uv run pytest -q <related_test_or_dir>`
   - or `uv run <relevant_script>` with minimal safe arguments

Report pass/fail and command output summary.

## Conflict policy
If user request and these constraints conflict, ask first and wait for confirmation.
