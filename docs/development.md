# Ontwikkelen

## Omgeving installeren

Het project vereist Python 3.13 of nieuwer, zoals aangegeven in `pyproject.toml`.
Met [uv](https://docs.astral.sh/uv/) installeer je de vastgelegde runtime- en
ontwikkelafhankelijkheden vanuit de repository-root:

```powershell
uv sync --locked
```

Controleer de beschikbare tools en configureer Git indien dat nog niet gebeurd is:

```powershell
python --version
git --version
uv --version
git config --global user.name "Jouw Naam"
git config --global user.email "jij@voorbeeld.com"
```

De importnaam is `f1_predictor`; de installeerbare CLI heet `f1`.

## Projectindeling

Dit is de enige volledige indeling van het project, per map en module. Wat een commando doet en
welke bestanden het schrijft, staat in [usage.md](usage.md); hier staat waar de code zit.

### Bovenaan de repository

- `config/config.yaml`: projectconfiguratie (seizoenen, features, gekozen modellen, backtest);
  velden en defaults staan in [usage.md](usage.md). Alleen de CLI leest dit bestand.
- `data/`: lokale data, niet in Git (alleen `.gitkeep`). `raw/` bevat de seizoensbestanden van
  `f1 fetch`, `processed/` de featuretabel van `f1 features` en `cache/` de HTTP-cache van de
  Jolpica-client.
- `output/`: reproduceerbare rapporten, backtestresultaten, voorspellingen en de historiek. Die
  CSV's en JSON-bestanden staan bewust wel in Git en worden door de automatisering bijgewerkt
  ([usage.md](usage.md#uitvoerbestanden)); `output/models/` (getrainde modellen) staat niet in Git.
- `docs/`: de documentatie per onderwerp; het overzicht staat in de [README](../README.md).
- `tests/`: offline tests met synthetische data, één bestand per modulegebied;
  `tests/fixtures/` bevat de mini-dataset in Jolpica-formaat voor de integratietest. Het
  overzicht en de regels voor nieuwe tests staan in [testing.md](testing.md).
- `.github/workflows/`: CI (`ci.yml`, zie [testing.md](testing.md#ci)) en de twee geplande
  workflows `predict.yml` en `post-race.yml` ([automation.md](automation.md)).
- `.github/agent-instructions.md` en `CLAUDE.md`: werkafspraken voor LLM's die aan de code werken.
- `F1-voorspelmodel-stappenplan.md`: het stappenplan met de voortgang per fase.

### `src/f1_predictor/`

- `cli.py`: de Typer-commando's `f1 fetch`, `features`, `backtest`, `tune`, `train`, `predict`,
  `evaluate` en `readme`. Alleen de CLI leest de configuratie; bibliotheekfuncties krijgen
  expliciete argumenten.
- `config.py`: `load_config` leest en valideert `config/config.yaml` tot een `ProjectConfig`
  (data, features als `FeatureConfig`, model met `tuned` per familie en `final`, backtest).
  Onbekende sleutels worden geweigerd.
- `paths.py`: alle paden (`CONFIG_PATH`, `README_PATH`, `RAW_DIR`, `CACHE_DIR`, `PROCESSED_DIR`,
  `OUTPUT_DIR`, `PREDICTIONS_DIR`, `HISTORY_PATH`). Gebruik deze constanten in plaats van
  relatieve paden. Standaardwaarden zoals `data_dir=RAW_DIR` liggen bij het importeren vast,
  dus tests geven expliciete paden mee.
- `runinfo.py`: de herkomst van een run (git-commit en `dirty`-vlag, pakketversies en
  configuratie) voor het `run`-blok in elke JSON en voor de modelmetadata.
- `output.py`: atomisch wegschrijven van CSV en JSON. `write_json` maakt van NaN een `null`;
  `write_json_if_changed` negeert `generated_at` en `run`, zodat een geplande run zonder nieuwe
  data niets wijzigt en dus niets commit. Verhoog `schema_version` als een JSON-veld wordt
  verwijderd of hernoemd (het contract staat in
  [usage.md](usage.md#json-formaat-contract-voor-een-website)).
- `readme.py`: `update_readme` (`f1 readme`) werkt de twee automatische blokken in `README.md`
  bij, tussen `<!-- voorspelling:start -->` en `<!-- voorspelling:end -->` (top 3 van de laatste
  voorspelling vooraf) en tussen `<!-- score:start -->` en `<!-- score:end -->` (positiescore van
  de laatst gescoorde race en het gemiddelde). Een blok zonder bron blijft zoals het is, het
  bestand wordt alleen herschreven als een blok verandert en regeleinden blijven behouden
  ([usage.md](usage.md#readme-blokken-f1-readme)).

#### `data/`

- `jolpica.py`: dunne client voor de Jolpica-API: gepageerd, met cache, pauze en retries.
- `parse.py`: zet API-JSON om naar platte rijen.
- `fetch.py`: de tabel per seizoen (`build_season_table`) en het atomisch wegschrijven naar
  parquet (`fetch_seasons`). `fetch_race_entry` haalt de kwalificatielijst van één race op
  (zonder cache, voor `f1 predict`) en `fetch_schedule` de kalender van een seizoen met de start
  van race en kwalificatie in UTC (ook zonder cache).
- `load.py`: `load_all_results` laadt alle `results_*.parquet` als één tabel, gesorteerd op
  seizoen, ronde en finishpositie. Alle code die de ruwe data nodig heeft, gebruikt deze functie.
- `calendar.py`: `next_race` en `race_to_predict` bepalen met de kalender welke race
  `f1 predict --next` nu moet voorspellen; `now` is injecteerbaar, zodat tests een vaste klok
  gebruiken.

#### `features/`

- `groups.py`: één functie per featuregroep, plus de gedeelde `retirement_mask`.
- `build.py`: `FeatureConfig`, `build_features`, `feature_columns` en `write_feature_table`.
  Modellen lezen alleen de kolommen uit `feature_columns(config)`; de leakage-tests in
  `tests/test_features.py` draaien met alle groepen aan, dus nieuwe groepen vallen er
  automatisch onder.

#### `models/`

- `baselines.py`: het `RacePredictor`-protocol en de twee baselines. `fit(train_df)` geeft de
  voorspeller terug en `predict(race_df)` een `pd.Series` met unieke rangen 1..n en dezelfde
  index als `race_df`. Elk model volgt dit protocol; de contracttest in `tests/test_models.py`
  draait voor beide baselines en elke familie in `MODEL_FAMILIES`.
- `linear.py`: `RidgeFeaturePredictor`, het meetinstrument voor featuregroepen en een
  lineair model.
- `boosting.py`: `XGBRegressorPredictor`, `XGBRankerPredictor` (`rank:pairwise`, één groep per
  race), `XGBNDCGRankerPredictor` (`rank:ndcg`) en `DEFAULT_XGB_PARAMS`.
- `common.py`: gedeelde invoercontroles voor voorspellers die op featurekolommen trainen.
- `train.py`: `ModelSpec` (familie, featureset en parameters; weigert onbekende parameters en
  `subsample`) en `train_final_model` (joblib en een metadata-JSON met de git-commit in
  `output/models/`).
- `predict.py`: `predict_race` traint het eindmodel (`model.final`) opnieuw op alle races vóór de
  doelrace, dus de voorspelling is gelijk aan de backtestfold van die race; een race die nog moet
  komen krijgt zijn deelnemers uit de live kwalificatie. `write_prediction` schrijft de JSON en
  `latest.json`, herschrijft alleen bij een inhoudelijke wijziging en vervangt een voorspelling
  vooraf nooit door een retrospectieve; `saved_predictions` somt de bewaarde voorspellingen op.

#### `evaluation/`

- `metrics.py`: `score_race`, `METRIC_COLUMNS` en de positiescore (`classified_mask`,
  `classified_ranks`, `position_score`).
- `backtest.py`: `run_backtest` (walk-forward over `(season, round)`), `run_baseline_backtest` en
  `run_feature_backtest` (cumulatieve featuregroepen).
- `model_selection.py`: `summarize_backtest` (met gepaarde ΔMAE), het tuningrooster,
  `run_model_tuning` (alleen op validatieseizoenen), `run_model_backtest` en
  `write_comparison_json`.
- `history.py`: `f1 evaluate`. Scoort de bewaarde voorspellingen vooraf tegen de uitslag, op de
  coureurs die in beide lijsten staan, met de kwalificatievolgorde als referentie; `format_history`
  en `format_race` maken de tabellen voor de terminal en `average_position_score` het gemiddelde.
- `explore.py`: de dataverkenning (`uv run python -m f1_predictor.evaluation.explore`): de analyses
  en het rapport in [exploration.md](exploration.md).

## Kwaliteitscontroles

Voer vóór je wijzigingen commit de tests en Ruff uit:

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

`uv run pytest --cov` meet daarbij de coverage en faalt onder 90%. Wat elke test afdekt, de
integratietest en richtlijnen voor nieuwe tests staan in [testing.md](testing.md).

Installeer desgewenst de Git-hooks; die controleren Ruff en algemene
bestandsconventies vóór een commit:

```powershell
uv run pre-commit install
uv run pre-commit run --all-files
```

GitHub Actions voert dezelfde controles uit bij elke pull request en elke push naar `main`; zie
[testing.md](testing.md#ci).
