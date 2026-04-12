# openpi agent focused instructions (pi0.5)

## Primary goal
Only implement this feature (Feature X): pi0.5 model training and deployment, adapted to the user's own robot configuration.

## Non-goals (must not do)
- Do not implement UI features.
- Do not refactor unrelated modules.
- Do not change the training strategy itself.

## Scope boundaries
- Allowed modification scope: files under this repository only (`/home/chaijin/openpi`).
- Forbidden modification scope: any path outside `/home/chaijin/openpi`.
- If a requested solution requires changes outside this repository, ask for confirmation first and stop before making those changes.

## Required response format
Every response must include the exact phrase:
- 本次改动与功能X的直接关系

The response should explicitly explain how the current change supports Feature X.

## Validation requirements after each code change
After each code edit, run validation commands in this order (narrow to changed files/paths when possible):
1. Static check:
   - `uv run ruff check <changed_paths>`
2. Syntax/import sanity check:
   - `uv run python -m compileall <changed_paths>`
3. Relevant test or script check:
   - Prefer targeted command (for example: `uv run pytest -q <related_test_or_dir>`)
   - If no targeted tests exist, run the most relevant script in dry-run or minimal mode and report the command used.

If validation cannot run, explain why and provide the exact next command for the user.

## Deviation handling
If requirements conflict, are ambiguous, or would force scope expansion:
- Ask clarifying questions first.
- Do not extend scope on your own.
- Do not silently change non-goal items.
