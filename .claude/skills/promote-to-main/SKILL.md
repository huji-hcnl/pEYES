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

Read and follow the canonical skill definition in [.agents/skills/promote-to-main/SKILL.md](../../../.agents/skills/promote-to-main/SKILL.md) at the repository root.
