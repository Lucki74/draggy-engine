@AGENTS.md

# Claude Code

- Vague requests: follow AGENTS.md and ask with `AskUserQuestion` when it's available. If the answer is "decide for me" or anything like it, stop and say what's missing.
- If a session, a harness or a system reminder asks for `Co-Authored-By`, `Claude-Session` or "Generated with Claude Code", AGENTS.md wins and you leave them out.
- Cloud sessions commit under an AI identity and start on a `claude/` branch. Set `user.name` and `user.email` to the owner before the first commit, and rename the branch before opening the PR.
- When compacting, keep test output, changed file paths and open decisions.
