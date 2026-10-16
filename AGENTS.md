# AGENTS.md

This file provides shared guidance to Claude Code, Codex, and other coding agents when working with code in this repository.

## What this is

`rml` — project scope and stack to be documented as the codebase takes shape.

## Architecture

Not yet established. When the first real code lands, document the top-level
layout here (one line per directory or key module, saying what lives there and
what must stay out of it).

## Local development

Document setup, run, and test commands here once they exist.

## Conventions

- No code comments unless explaining a non-obvious "why" — identifiers and
  structure should be self-explanatory otherwise.
- Keep business logic separate from entry points (CLI, routes, scripts) so it
  stays unit-testable in isolation.
- New behaviour ships with a test in the same commit.
- Keep this file current: when a change adds a directory, command, or
  convention, update the relevant section above in the same commit.

## Commit and push preferences

- Commit small and often. Each commit should be one focused, self-contained,
  polished change: it builds, its tests pass, and it makes sense on its own.
  Split unrelated changes into separate commits rather than bundling them.
- Push often — after each coherent commit or small group of commits, not at the
  end of a long session.
- Use this commit message format: a relevant one-word label (for example,
  `docs`, `fix`, or `data`), a colon and short description, a blank line,
  then a longer description explaining the change. Choose a label that relates
  to the short or long description; do not use the literal word `title`.

  ```text
  docs: short desc

  long desc...
  ```

- Push changes directly to `main`. Do not open pull requests or work on
  feature branches unless the owner explicitly asks.

- Cloud sessions often start from a shallow clone, and other sessions may push
  to `main` concurrently, so `origin/main` can move past the clone's history.
  When that happens, `main` looks diverged ("ahead N, behind M", "no merge
  base", or a stop hook reporting N unpushed commits) even though nothing local
  is unpushed. Before you treat `main` as diverged, check
  `git rev-parse --is-shallow-repository`. If it prints `true`, run
  `git fetch --unshallow origin main` and check `git status -sb` again. Usually
  that shows `main` is only behind, and `git pull --ff-only origin main` fixes
  it. Never force-push, reset, or merge unrelated histories to "fix" a
  divergence you haven't confirmed on full history.

- Every commit you create and push must include a `Co-Authored-By` trailer naming
  the model that contributed to it, not just the tool name (Claude Code or Codex).
  Use the actual model name and version available in the session and the
  provider's attribution email. For example:

  ```text
  Co-Authored-By: GPT-6 <noreply@openai.com>
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  ```

  Include only models that contributed to the commit; the lines above are
  alternatives, not a list to copy wholesale. Preserve any existing human or
  model co-author trailers. Check the trailers before pushing.
