# Roadmap: F1 prediction model in Python

Personal project to predict the outcome of F1 races. Check off the tasks (`- [x]`) as you progress.

**Three principles**

1. **Measure before you optimize:** baselines and backtest come before the clever model.
2. **No leakage:** every feature and every split respects the time order.
3. **Small and working, then extend:** after each phase the project must still run.

**Reference:** this project is inspired by [F1-Prediction-Model](https://github.com/ArtuurHeidbuchel/F1-Prediction-Model) and the [accompanying demo](https://artuurheidbuchel.github.io/F1-prediction.html). The core is a prediction after qualifying, using only information from earlier races and the qualifying of the current race. Each race is evaluated walk-forward against the starting order and the championship standings. This project builds that approach further on its own, on Jolpica data; differences in data source and available fields are tracked explicitly.

---

## Overview and planning

| Phase | Content | Time | Status |
|---|---|---|---|
| 0-2 | Setup, repo, quality tooling | 1 weekend | done |
| 3 | Fetching data | 1-2 weekends | done |
| 4 | Exploring data | 1 weekend | done |
| 5 | Baselines + backtest | 1 weekend | done |
| 6 | Feature engineering | 2 weekends | done |
| 7 | The model | 1-2 weekends | done |
| 8-9 | Config, CLI, tests | 1-2 weekends | done |
| 10 | Automation | 1 weekend | done |
| 11 | Cleanup and reorganization | 1 weekend (in two parts) | done |
| 12 | Model quality | 1-2 weekends | done |
| 13 | Extensions: odds and Elo | 2-3 weekends | done |
| 16 | Retirement-aware odds | 1 weekend | done |
| 14 | Website (portable F1 page) | 1-2 weekends | open |
| 15 | Polish and release | 1 weekend | open |
| – | Backlog (optional ideas) | – | partly |

**Why this order:** the website comes deliberately late, when there is enough content and the output paths are fixed. Phase 16 was done before phase 14 because the website was postponed; it keeps its number and sits in the table after phase 13.

## Finished phases

Full checklists, dated notes and measured figures are in
[docs/history/roadmap-done.md](docs/history/roadmap-done.md).

- **Phase 0:** Python 3.13, Git, uv and an editor set up.
- **Phase 1:** GitHub repo and package skeleton, feature branches with pull requests.
- **Phase 2:** Ruff, pre-commit, pytest and CI on every push and pull request.
- **Phase 3:** cached Jolpica client and season parquet files (`f1 fetch`).
- **Phase 4:** data exploration and its report ([docs/exploration.md](docs/exploration.md)).
- **Phase 5:** metrics, the two baselines and the walk-forward backtest ([docs/evaluation.md](docs/evaluation.md)).
- **Phase 6:** leakage-safe feature groups, leakage tests and the experiment log ([docs/features.md](docs/features.md)).
- **Phase 7:** Ridge and XGBoost models (regression, rankers), tuned on validation seasons ([docs/model.md](docs/model.md)).
- **Phase 8:** `config/config.yaml`, the Typer CLI and the JSON output contract ([docs/usage.md](docs/usage.md)).
- **Phase 9:** unit, leakage and end-to-end tests, coverage floor 90% ([docs/testing.md](docs/testing.md)).
- **Phase 10:** `predict.yml` and `post-race.yml` on GitHub Actions ([docs/automation.md](docs/automation.md)).
- **Phase 11:** repo cleanup, `output/` reorganized, docs per topic, release `v0.1.0`.
- **Phase 12:** team lineage in `team_form`, training on classified finishers, tuning on Linux (`tune.yml`).

---

## Phase 13: Extensions: odds and Elo (±2-3 weekends)

**Goal:** make the project richer with results worth showing, before the website
is built. Each extension follows the same rules as phases 5-7: no leakage, choices made on the validation seasons (≤ 2021), the holdout (≥ 2022) only for reporting.


Odds (Monte Carlo), position score per race and the README Result column: done (see the
[archive](docs/history/roadmap-done.md#phase-13-finished-parts-odds-position-score-readme-result-column)).

**Elo rating for drivers and teams**

- [x] Elo ratings updated after every race (pairwise within the field), with strictly the rating from before the race as a feature. One combined rating, driver + team lineage, from duels between the classified drivers ([features.md](docs/features.md#elo))
- [x] Choose the K-factor and the reversion to the mean between seasons on the validation seasons: `f1 tune --elo-only` chose `k_driver` 16, `k_team` 64 and reversions 0.25 / 0.5
- [x] As a feature group (switchable via `FeatureConfig`, covered by the leakage tests) and as a separate `RacePredictor` that passes the contract test (the third baseline `elo`)
- [x] Measure with `run_backtest` and the feature backtest; conclusion in the experiment log, also if it yields nothing. The rule was fixed in advance; not adopted, because the re-tuned final model was 0.038 worse in validation MAE ([archive](docs/history/feature-experiments.md#elo-ratings-elo-2026-12-15))
- [x] Automation: `post-race.yml` runs `f1 elo`, which writes `output/elo_ratings.json` for the website

**Prediction history**

- [x] Check whether `output/prediction_history.json` contains enough after the last races of 2026 to show (number of races, average scores vs. the qualifying baseline); if needed add fields the website needs
  - Checked on 2026-12-15. The history has only 2 genuine pre-race predictions, 2026 rounds 22 and 23
    (model `xgb_ranker_d2_n50_all`). Over those 2 races the model averages a position score of 80.0
    against 75.8 for the qualifying order, and an MAE of 2.27 against 2.45. That is too few races
    to mean anything (ΔMAE −0.18, SE 0.18). The structure is enough for a website: per-race
    scores for the prediction and the qualifying reference, and the result per driver.
  - Added: the odds of a prediction are now copied into the history rows. The 2027 season fills
    the history.
  - Left for phase 14 (website side):
    - a list of the saved predictions (a static page cannot list a folder);
    - a flag for whether `latest.json` is still upcoming;
    - display names for drivers and teams;
    - optionally a per-race backtest series in JSON for charts (now only in
      `backtest_models.csv`).

**Documentation**

- [x] **Documentation updated** for Elo (the odds docs are done): definition, parameters and results of Elo in [`docs/model.md`](docs/model.md) and [`docs/features.md`](docs/features.md); new JSON fields in [`docs/usage.md`](docs/usage.md); new tests in [`docs/testing.md`](docs/testing.md).

**Done when:** the prediction for the next race contains calibrated odds, Elo has been fairly
compared with the existing model, and the automation delivers both without manual work.

---

## Phase 16: Retirement-aware odds (±1 weekend)

**Goal:** the odds of phase 13 gave every driver the same chance of not being classified. Give each driver a chance based on the qualifying band, and score the live odds in the prediction history, so the 2027 season can judge them. The rules of phase 13 apply: the choice is made on the validation seasons (≤ 2021), the holdout (≥ 2022) is only for reporting.

- [x] A `position` retirement option: the chance per driver is the recent 40-race level times the relative risk of the driver's qualifying band (P1–3, P4–10, P11+, or no qualifying position), estimated from all earlier races with shrinkage (20 pseudo-rows). `recent` and `none` stay as options ([model.md](docs/model.md#odds-monte-carlo))
- [x] Chosen in the odds stage with the unchanged rule (lowest mean Brier score on the validation races, 63 candidates: 21 temperatures × 3 options). Linux run `tune.yml` 50500902067 chose `position` with temperature 0.1691 (mean Brier 0.084528 against 0.084566 for `recent`, a gain at noise level); `config/config.yaml` is set to it
- [x] Holdout reported, not used to choose ([model.md](docs/model.md#odds-monte-carlo))
- [x] Live odds scored in `output/prediction_history.json` next to the `qualifying_lookup` (`odds_scores` per race, `odds_summary` overall); the first prediction with odds is that of the 2027 season opener
- [x] **Documentation updated** for the `position` option, the odds tuning and the history fields: [`docs/model.md`](docs/model.md), [`docs/evaluation.md`](docs/evaluation.md), [`docs/usage.md`](docs/usage.md) and [`docs/testing.md`](docs/testing.md)

**Done when:** the odds use a per-driver retirement chance chosen by the validation rule, and the live odds are scored in the history, so the first 2027 races can be checked against the lookup.

---

## Phase 14: Website: portable F1 page (±1-2 weekends)

**Goal:** a static page that explains the F1 predictor and shows the results, independent of where
it ultimately runs.

**Where the page can run:** the page is a self-contained component that works under a subpath.
Possible places, without the page itself changing:

- GitHub Pages of this repo: `<username>.github.io/F1-Predictor/`. A later personal GitHub Pages
  site (`<username>.github.io`) can simply link from its home page to this subpath, and with a
  custom domain it automatically gets the same subpath.
- An own website on a home server, e.g. `firstnamelastname.be/projects/f1`: copy the folder or
  periodically fetch the JSON; the server does not need to run Python.

**Building**

- [ ] Static page (HTML, CSS, a little JavaScript) in its own folder, e.g. `site/`, without a build step or framework
- [ ] Portable: only relative paths, the data URL in one variable, nothing that only works on GitHub Pages; the page works under any subpath
- [ ] Reads only the JSON from `output/` (contract in [`docs/usage.md`](docs/usage.md)), never Python code or CSVs
- [ ] Show: prediction of the next race (with odds from phase 13), model vs. baselines from the backtest, history of predictions vs. result, Elo ranking
- [ ] Explanation in plain language: what the model does, the prediction moment, how the backtest works, and what the model does not know
- [ ] Shows when the data was last updated (`generated_at`) and clearly reports when there is no prediction yet
- [ ] Charts only if they add something (e.g. Chart.js); no Streamlit or other server app

**Publishing**

- [ ] Choose how the JSON gets to the page (e.g. a workflow that deploys `site/` and the JSON together to Pages, or fetching via a raw URL) and record that choice. Note: a commit by the bot with the default `GITHUB_TOKEN` does not start other workflows via `on: push`; so let a deploy run as a step in `predict.yml` and `post-race.yml`, via `workflow_run`, or on a schedule
- [ ] Publish via GitHub Pages of this repo as a first, working version
- [ ] Describe local testing (e.g. `uv run python -m http.server` from the right folder)
- [ ] **Documentation updated:** which JSON the site reads, local testing, publishing via Pages, moving to another host, and the meaning and currency of what is shown (e.g. in `docs/website.md`).

**Done when:** the page is online, works from another folder or host without
changes, and is automatically up to date after every race.

---

## Phase 15: Polish and release (±1 weekend)

- [ ] README: what it does, link and screenshot of the site, the backtest results (a short summary with a link to `docs/model.md`, which remains the only place with the figures), installation and usage, project structure (link to `docs/development.md`), methodology, limitations
  - Done except the link and screenshot of the site, which wait until the site is public. The README also shows a few holdout figures in a table, copied from `docs/model.md`.
- [x] Badges: the CI status is already there; still add Python version and license
- [ ] Description, website link and topics on GitHub (`formula1`, `machine-learning`, `xgboost`)
- [x] Section "ideas for extension" (refers to the backlog) or `CONTRIBUTING.md`
- [x] Honestly state what the model does not know (weather, retirements, strategy, grid penalties after qualifying)
- [ ] Release/tag `v1.0.0`
- [ ] **Finish documentation:** check README and docs for correct installation and usage instructions, current backtest results, methodology, data sources, limitations and links. Remove outdated or duplicate instructions.
  - Checked for v1.0.0: the README and `usage`, `development`, `automation`, `testing` and `evaluation`. Still open: a full pass over `model.md`, `features.md` and `data_schema.md`, the site, and the duration of `f1 tune --elo-only` (about 10 minutes in `usage.md` and the CLI help, about 4 in `model.md`).

---

## Backlog (optional, no fixed order)

Ideas for later. Whatever of this is picked up gets its own phase with the same rules. Finished
items (quali pace, recency weights, history before 2014, platform choice, thread cap, parallel
tuning) are in the [archive](docs/history/roadmap-done.md#backlog-finished-items).

- [ ] Predict qualifying with practice data (FP1-FP3). Blocked by the same data problem as the FP2 long runs below.
- [ ] A separate winner prediction (e.g. a classifier on "wins this race"), if the odds from phase 13 do not improve the winner enough; the model currently gets fewer winners than the pole sitter. The odds from phase 13 do not change the predicted winner (the favourite is the predicted P1, up to the Monte Carlo noise), and neither does the `position` retirement chance of phase 16 (the favourite is still the predicted P1), so this item stays open ([model.md](docs/model.md#limitations-of-the-odds)). Candidate features: the pole margin (gap P1–P2) or the gap to the car ahead; the gap to pole gave the rankers only 2–3 extra podium places per 140 validation races and no extra winners ([features.md](docs/history/feature-experiments.md#gap-to-pole-quali_pace-2026-12-08))
- [ ] Run the heavy commands (`f1 tune` and the backtests after it) on another machine, so the laptop stays free. The GitHub Actions part is done (manual workflow `tune.yml`, [automation.md](docs/automation.md#tuning-on-linux-tuneyml)); still ideas:
  - Low priority on the laptop: `cmd /c start "" /low /b /wait uv run f1 tune --power high`; Windows passes the priority on to the worker processes (check "Base priority" in Task Manager).
  - Home server: same CLI, `uv run f1 tune --workers <physical cores> --threads 1 --resume` inside `tmux`; commit the two tuning CSVs on a branch and `git push`. Only needed for jobs longer than GitHub's 6 hours.
  - Self-hosted runner for `tune.yml`: GitHub advises against it for public repositories (a fork pull request could run code on the server); if used, trigger only via `workflow_dispatch` and require approval for outside contributors.
- [ ] Weather data (e.g. Open-Meteo, free) and rain chance as a feature
- [ ] Tire strategy and lap times from practice (FP2 long runs), e.g. via FastF1. **Blocked (checked 2026-12-19).** Since about 15 October 2026 the F1 live-timing archive (`livetiming.formula1.com/static`), which FastF1 reads, returns HTTP 401 without an F1 TV login, and FastF1's mirror has no data ([FastF1 #978](https://github.com/theOehrly/Fast-F1/issues/978)). A pilot on the validation races 2018–2021 therefore stopped before any data came in, so there is no result, positive or negative. Alternatives that do not fit the rules:
  - OpenF1 has laps only from 2023, which is all holdout.
  - An F1 TV login token would make the live predictions depend on a personal account.
  - Recording FP2 from the live feed starts at zero and needs several seasons before a validation test.

  Pick this up only when a public source for 2018–2021 is back.
- [ ] Model comparison: LightGBM, CatBoost
- [ ] Docker for a reproducible environment
- [ ] **Update documentation (with each extension picked up):** data sources, configuration, usage, validation and new limitations; update README and relevant docs.

---

## Pitfalls to remember

- **Data leakage:** never use information you did not have before the race; always split by time, never randomly.
- **Little data:** ~24 races per season, so keep the model simple and watch for overfitting.
- **Rule changes:** regulation changes (e.g. 2022, 2026) make old seasons less relevant; consider weighting recent seasons more heavily (see the backlog).
- **Noise:** safety cars, rain, retirements and grid penalties are unpredictable. A model that only slightly beats the starting grid is already a good result.
