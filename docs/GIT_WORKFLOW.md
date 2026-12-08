# Git workflow

Source of truth for how coding agents use git in this repository (referenced by [AGENTS.md](../AGENTS.md)).

## Branches

- `main` is off limits: never commit, merge, rebase, reset, or check it out unless explicitly instructed in the current session.
- `dev` is the integration branch. All work funnels through `dev` before reaching `main`.
- Each session/agent works on its own branch (a worktree under `.worktrees/<branch>` when supported), never directly on `dev` or `main`.

## Flow

`worktree branch -> dev -> origin/dev -> main (via PR)`. Every transition requires an explicit user request; never advance to the next step automatically.

1. **Work on the session branch** with small, standalone atomic commits as you go.
2. **Rebase onto local `dev`** to pick up upstream changes, never onto `main`.
3. **Merge into local `dev` only when asked** (e.g. when a feature or analysis concludes), using `--no-ff` to preserve branch boundaries in history.
4. **Push to `origin/dev` only when asked**, and only after merging into `dev`. Never push a worktree/feature branch directly, and never push to `origin/main`.
5. **Rebase the session branch onto the updated `dev`** after merging so it stays current.

## Testing cadence

- **Per commit:** run only the tests covering what changed.
- **Before merging into `dev`:** run the full suite (`python -m unittest discover -s tests`) and `ruff check peyes tests "docs/User Guide"`, reporting any failure plainly.

## Backup tags

Tag `backup/<description>` at major milestones (before large rebases or after completing a body of work), not on routine commits or merges.

## `dev` -> `main` (PR workflow)

Only when explicitly requested (see [`.agents/skills/promote-to-main/SKILL.md`](../.agents/skills/promote-to-main/SKILL.md) for the automated procedure):

1. Open a PR from `dev` into `main` (`gh pr create --base main --head dev ...`).
2. Merge with a merge commit (`--merge`), never squash or rebase.
3. Fetch `origin`, then fast-forward local `main` to `origin/main`.
4. Fast-forward local `dev` to `main` and push `origin/dev` so `dev` does not lag behind `main`.
5. Tag the merged commit only after `main` and `dev` (local and remote) match; ask the user for the tag name.
6. Return to the session branch and rebase onto `dev`.

**Worktree pitfall:** Do not assume which branch the persistent main checkout has checked out. A bare `git merge --ff-only origin/main` updates whichever branch is active in that directory. Always check `git worktree list` and `git branch --show-current` first: use `git -C <path> merge --ff-only ...` where a branch is checked out, or `git branch -f <branch> <target>` only when it is not checked out in any worktree.
