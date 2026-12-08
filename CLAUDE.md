@AGENTS.md

## Claude Code notes

- Claude Code's built-in session worktrees live under `.claude/worktrees/<name>` (instead of `.worktrees/<name>`); all branch, rebase, and `PYTHONPATH` rules in `AGENTS.md` apply identically.
- Project skills in `.claude/skills/` are thin wrappers around the canonical definitions in `.agents/skills/`: edit `.agents/skills/` when updating a skill so all agents stay in sync.
