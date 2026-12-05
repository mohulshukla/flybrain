---
name: memory-folder-in-repo
description: In the flybrain repo, commit and push to main continuously as pieces finish, always including a copy of the memory folder under memory/
metadata:
  type: feedback
---

For the flybrain repo (/Users/aniketmittal/Desktop/code/flybrain):

1. Keep the memory folder in the repo at `memory/`, and commit and push it whenever committing or pushing. (User instruction, 2026-12-05.)
2. Commit and push continuously, straight to `main`, whenever any piece of work finishes, without asking first. (User instruction, 2026-12-05: "you can push to main".)

**Why:** The user's partner is working on hardware integration from the same shared remote and needs to see what is going on as it happens.

**How to apply:** When a piece finishes and is verified, copy all files from `~/.claude/projects/-Users-aniketmittal-Desktop-code-flybrain/memory/` into the repo's `memory/` folder, stage it with the finished files only (not half-written files from running subagents), commit with a message a teammate can follow, and push to main. Pull/rebase first if the partner has pushed. Because the remote is shared, never put private details (email, credentials) in these memory files. See [[hackathon-baseline-requirement]].
