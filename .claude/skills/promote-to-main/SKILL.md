---
name: promote-to-main
description: >
  Automates this repo's dev -> main promotion flow (documented in docs/GIT_WORKFLOW.md): merge the
  current session branch into dev with --no-ff, push dev, and open a PR from dev into main. Also
  handles finishing up afterward - fast-forwarding local main and dev once the PR is merged, pushing
  dev back to origin, and rebasing the session branch onto the refreshed dev. Optionally continues into
  promoting origin's main to this repo's upstream fork parent (opening/merging a PR there too) and
  tagging the release - only when the user explicitly asks for that, e.g. "push this upstream and tag
  it" / "open the upstream PR" / "accept it and tag it". Use this whenever the user wants to "promote",
  "ship", "merge to main", "open a PR to main", "put this in dev", "push upstream", "tag a release", or
  "finish up" / "sync main and dev" / "rebase onto dev" after a PR they merged manually on GitHub.
  Covers both a manual-review mode (default: stop after opening the PR so the user can review it
  themselves) and an auto mode (merge the PR immediately and finish the sync in one go) - ask which one
  they want if it isn't clear from their phrasing.
---

# Promote to main

Read and follow the canonical skill definition in [.agents/skills/promote-to-main/SKILL.md](../../../.agents/skills/promote-to-main/SKILL.md) at the repository root.
