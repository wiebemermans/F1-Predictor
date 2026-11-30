# LLM instructions

## Way of working

- Read the relevant implementation, callers, tests and project documentation before changing code. Follow existing project patterns; leave unrelated problems alone.
- Make the smallest change that fully solves the request. Avoid speculative abstractions, new dependencies and scope creep.
- If requirements are unclear or a change substantially affects the architecture or visible behaviour, ask for clarification first. State assumptions if you can safely proceed with reasonable defaults.
- Keep names and functions clear and focused. Add comments only for non-obvious choices; update outdated documentation when behaviour changes.

## Language

- Documentation, docstrings, comments, error messages and log messages are in English. Identifiers (functions, variables, columns, file names) and test names are also English.

## Python, tests and errors

- Respect the Python version and tooling in `pyproject.toml`; run tests and Ruff with `uv run`.
- Add or change tests for new behaviour and bug fixes. Tests should be deterministic and offline where possible; replace network, clock or external services at the boundary.
- Validate input at the edge of the application. Only catch errors if the code can respond to them meaningfully; log or show errors explicitly and do not hide them behind silent defaults.
- Run targeted tests during the work and the full relevant suite before finishing. Report honestly which checks were and were not run.

## F1 data and evaluation

- Prevent data leakage: a prediction for race N may only use data that is available at the chosen prediction moment. Results, points and retirement status of race N are labels, not features for that race.
- Keep qualifying position and final starting grid apart: `quali_position` is available after qualifying; `grid` can contain later grid penalties.
- Preserve the raw Jolpica data. Do not silently adjust special cases such as pit-lane starts, non-starters, retirements and missing qualifying; document explicitly how a feature or metric handles them.
- Compare models and baselines on the same races, with chronological splits and reproducible metrics.

## Git branches and commits

- Before changes, commits or pushes, check the current branch, remote and working tree status; preserve existing changes of the user.
- Check that the active branch fits the full scope. Work on a feature branch with one of the prefixes `feat/`, `docs/`, `chore/` or `fix/` and a descriptive name, for example `feat/position-score` or `docs/automation`, and merge into `main` via a pull request; do not automatically commit on an existing branch with an unsuitable name.
- Never silently rename or leave an existing branch. If switching could move or overwrite changes, stop and ask for confirmation.
- Commit only files that belong to the agreed change, with a concise, descriptive message. Push only to the verified remote and branch; do not push to `main` unless the user explicitly asks for it.
- Put the co-author line of the tool that made the change under every commit, literally:
  - Copilot: `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`
  - Claude: `Co-Authored-By: Claude <noreply@anthropic.com>`; the model name after `Claude` (for example `Claude Sonnet 5.5`) is optional
- Never commit secrets, credentials, caches or generated files unless the project deliberately versions that output (such as `output/`).
- The automation bot (`github-actions[bot]`) pushes `output/` and the two automatic blocks in `README.md` directly to `main`. That is a deliberate choice of the user and does not apply to agents. Run `git pull` first before working locally on `output/` or `README.md`: the bot commits there on race weekends.
