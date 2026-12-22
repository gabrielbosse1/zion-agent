---
name: write-docs
description: Writing and maintaining documentation in this repository. Use when adding a page, changing behaviour that is documented, or cleaning up docs.
---

# Documentation

- One topic has one page. Link to it instead of repeating it. `README.md` lists the pages.
- Write for someone new: what it is, how to use it, what goes wrong. Short sentences.
- Describe how things are now. No history, dates, test counts or "recently added"; Git has them.
- A number needs its origin: measured on which machine, or an estimate.
- Give commands that can be copied, and run them once before you commit.
- Untested or missing things go in `docs/limitations.md`, not between the lines.
- No screenshots or generated reports in Git.
- `AGENTS.md` holds rules only. Explanations go in `docs/`, procedures in `.claude/skills/`.

`python scripts/check_repository.py` finds broken links.
