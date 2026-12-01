---
name: promote-to-main
description: >
  Automates this repo's dev -> main promotion flow (docs/GIT_WORKFLOW.md): merge the session branch
  into dev with --no-ff, push dev, open a PR into main, and sync local main, dev, and the session
  branch after merge. Optionally promotes origin/main to the upstream fork parent and tags the
  release when explicitly requested. Use when the user asks to "promote", "ship", "merge to main",
  "open a PR to main", "put this in dev", "push upstream", "tag a release", or "finish up" / "sync
  main and dev" after merging a PR. Supports manual-review mode (default) and auto mode; ask if
  unspecified.
---

# Promote to main

Automates the `dev -> main` workflow in [docs/GIT_WORKFLOW.md](../../../docs/GIT_WORKFLOW.md) (the source of truth if anything conflicts).

Determine which phase applies from the user's request and current repo state:
- **Open:** Merge session branch into `dev` (`--no-ff`), push `dev`, open PR to `main`. Stops for manual review (default) or continues into **Sync** if auto mode was requested. (Ask manual vs. auto if unclear.)
- **Sync:** After the PR is merged, fast-forward local `main` and `dev`, push `dev`, and rebase the session branch onto `dev`.
- **Upstream** *(only when explicitly requested, e.g. "push upstream" or "tag it")*: Open/merge a PR from `origin/main` to the upstream fork parent, sync to the parent's merge SHA, and tag both repos at that identical SHA.

## Orient first

Never assume branch or worktree layout:

```sh
git status --porcelain          # must be empty; abort and ask user to commit/stash otherwise
git branch --show-current       # record session branch; stop and ask if currently on main or dev
git worktree list --porcelain   # map where main and dev (if any) are checked out
```

- Branch **not checked out anywhere**: update via `git branch -f <branch> <target>` or temporary checkout.
- Branch **checked out in `<path>`**: verify `git -C <path> status --porcelain` is clean first, then update via `git -C <path> ...` (git refuses ref updates on checked-out branches, and bare merges in the wrong directory move the wrong branch).

## Pre-promotion checklist (before opening a release PR to `main`)

Verify all of the following on the candidate commit before merging into `main`:
1. `pyproject.toml` `version` and `peyes/__init__.py` `__version__` match and do **not** end in `.dev*` (when cutting a release).
2. `CHANGELOG.md` has the release date (`YYYY-MM-DD`) in place of `not yet released`.
3. `python -m unittest discover -s tests` and `ruff check peyes tests "docs/User Guide"` pass cleanly.
4. `python -m build` and `twine check --strict dist/*` succeed when packaging tools are available.
5. Target worktrees (`dev` and `main`, if checked out) have clean `git -C <path> status --porcelain`.

## Phase: Open

1. **Merge into `dev` with `--no-ff`:** If `dev` is checked out at `<dev-path>`, run `git -C <dev-path> merge --no-ff <session-branch> -m "<descriptive message>"`; otherwise check out `dev`, merge `--no-ff`, and switch back.
2. **Push `dev`:** `git push origin dev`.
3. **Open the PR:**
   - First check `git log main..dev --oneline` and `git diff main...dev --stat`; warn the user in one line if earlier unmerged commits on `dev` will ride along.
   - Run `gh pr create --base main --head dev --title "<title>" --body "<body>"` and record the PR number/URL.
4. **Mode:**
   - **Manual (default):** Stop, share the PR URL, and tell the user to ask for **Sync** after merging.
   - **Auto:** Run `gh pr merge <number> --merge` (always `--merge`, never `--squash` or `--rebase`) and continue to **Sync**.

## Phase: Sync

1. **Confirm the PR is merged:** `gh pr list --base main --head dev --state merged --limit 1` (or `gh pr view <number> --json state,mergeCommit`). Stop if unmerged.
2. `git fetch origin`.
3. **Fast-forward local `main` to `origin/main`:** `git -C <main-path> merge --ff-only origin/main` if checked out, else `git branch -f main origin/main` (verify `git merge-base --is-ancestor main origin/main` first; stop if not fast-forwardable).
4. **Fast-forward local `dev` to `main`:** same checked-out vs. `git branch -f dev main` logic.
5. **Push `dev`:** `git push origin dev` (keeps `origin/dev` aligned with `origin/main`).
6. **Rebase session branch:** if on a session branch (not `main`/`dev`), run `git rebase dev`.
7. Confirm `main`, `dev`, and the session branch match expectations (`git log --oneline --graph -5`).

## Phase: Upstream (explicit request only)

Find the fork parent via `gh repo view --json owner,name,parent` (do not assume a local `upstream` remote exists).

1. **Open upstream PR** (matching recent release PR style via `gh pr list --repo <parent> --state all --limit 5`):
   ```sh
   gh pr create --repo <parent-owner>/<parent-repo> --base main --head <origin-owner>:main --title "<version>: <summary>" --body "<body>"
   ```
2. **If asked to merge:** `gh pr merge <number> --repo <parent-owner>/<parent-repo> --merge`, then verify `state` and `mergeCommit` via `gh pr view`.
3. **Sync to parent's post-merge SHA (critical):** Merging on the parent creates a new merge commit SHA. Fetch it and fast-forward `origin`'s `main` and `dev` to that exact SHA before tagging:
   ```sh
   git fetch https://github.com/<parent-owner>/<parent-repo>.git main
   git merge-base --is-ancestor <origin-main-sha> FETCH_HEAD   # must succeed
   ```
   Fast-forward local `main` and `dev` to `FETCH_HEAD`, push both to `origin`, and rebase the session branch onto `dev`.
4. **Tag the shared SHA on both repos** (check `git for-each-ref refs/tags/<prior-version>`; match lightweight tag convention unless told otherwise):
   ```sh
   git tag <version> <shared-sha>
   git push origin <version>
   gh api repos/<parent-owner>/<parent-repo>/git/refs -f ref="refs/tags/<version>" -f sha="<shared-sha>"
   ```
   **Never** tag `origin` and the parent at different SHAs.
5. Verify all four refs (`origin/main`, parent `main`, `origin` tag, parent tag) resolve to `<shared-sha>`.

## Guardrails

- Never push directly to `origin/main`, **except** in Upstream step 3 (`git push origin FETCH_HEAD:main`) when fast-forwarding `origin/main` to the fork parent's post-merge `main` SHA (`FETCH_HEAD`) immediately after merging an upstream release PR.
- Never delete/recreate another worktree to work around a checked-out branch lock; report it to the user.
- Never assume a PR merged or a ref fast-forwarded without checking; stop and report any failed precondition.
