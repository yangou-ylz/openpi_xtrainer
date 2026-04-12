---
description: "Execute a scoped pi0.5 implementation task in openpi only, with strict validation and no scope drift."
mode: "agent"
tools: ["codebase", "editFiles", "runCommands"]
---

Implement the following task under strict scope control:

Task: ${input:task}

Hard constraints:
- Goal is only Feature X: pi0.5 model training/deployment and adaptation to my robot configuration.
- Non-goals: no UI work, no unrelated refactor, no training-strategy change.
- Allowed scope: `/home/chaijin/openpi` only.
- Forbidden scope: any other directory.
- If conflict/ambiguity appears, ask first; do not expand scope yourself.

Execution requirements:
1. Propose minimal edit set.
2. Apply edits only inside allowed scope.
3. Run validation after edits:
   - `uv run ruff check <changed_paths>`
   - `uv run python -m compileall <changed_paths>`
   - one relevant test/script command
4. Summarize results and residual risks.

Response format requirement:
- Must include the exact phrase: 本次改动与功能X的直接关系
- Then list changed files and direct contribution to Feature X.
