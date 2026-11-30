# F1 Predictor

Een machine-learningmodel dat de uitslag van Formule 1-races voorspelt, getest met een walk-forward backtest tegen eenvoudige baselines (kwalificatievolgorde en kampioenschapsstand).

![CI](https://github.com/wiebemermans/F1-Predictor/actions/workflows/ci.yml/badge.svg)

Data: [Jolpica-F1](https://github.com/jolpica/jolpica-f1) API.

## Laatste voorspelling

<!-- voorspelling:start -->
**Qatar Grand Prix 2026** (ronde 22, race op 2026-11-29), voorspeld na de kwalificatie met model `xgb_ranker_d2_n50_all`:

| Pos | Coureur | Team | Kwalificatie |
|---:|---|---|---:|
| 1 | ANT | mercedes | P2 |
| 2 | RUS | mercedes | P1 |
| 3 | NOR | mclaren | P3 |

[Volledige voorspelling](output/predictions/2026-22.json)
<!-- voorspelling:end -->

Dit blok wordt automatisch bijgewerkt na elke kwalificatie ([docs/automation.md](docs/automation.md)).

## Score van de voorspellingen

<!-- score:start -->
| Positiescore | Voorspelling | Kwalificatievolgorde |
|---|---:|---:|
| Vorige race: Qatar Grand Prix 2026 (ronde 22) | 85 | 78 |
| Gemiddelde (1 race) | 85 | 78 |

[Alle scores per race](output/prediction_history.json)
<!-- score:end -->

De positiescore vergelijkt de voorspelde volgorde met de uitslag: 100 is perfect, 0 is even goed als een willekeurige volgorde, en elke plaats ernaast kost punten. Alleen geklasseerde coureurs tellen (ook wie laat uitviel maar toch geklasseerd werd); niet-geklasseerde uitvallers, niet-starters en diskwalificaties niet. De kwalificatievolgorde op dezelfde coureurs is de referentie. Uitleg: [docs/evaluation.md](docs/evaluation.md#positiescore); de scores van de backtest staan in [docs/model.md](docs/model.md). Dit blok wordt na elke race automatisch bijgewerkt.

## Transparantie

Dit project is grotendeels ontwikkeld met hulp van een large language model (LLM). De code en resultaten worden waar mogelijk gecontroleerd met tests, linting en reproduceerbare analyses; LLM-gebruik vervangt die controles of menselijke beoordeling niet.

## Documentatie

- [Ontwikkelomgeving, projectindeling en kwaliteitscontroles](docs/development.md)
- [Datapipeline en data ophalen](docs/data_pipeline.md)
- [Dataschema en leakagegrenzen](docs/data_schema.md)
- [Data verkennen](docs/exploration.md)
- [Baselines, metrics en backtestmethode](docs/evaluation.md)
- [Features, leakage-tests en experimentenlogboek](docs/features.md)
- [Model, tuning en vergelijking met de baselines](docs/model.md)
- [Gebruik: configuratie, CLI-commando's en JSON-uitvoer](docs/usage.md)
- [Tests, coverage, integratietest en CI](docs/testing.md)
- [Automatisering met GitHub Actions](docs/automation.md)
- [Volledig stappenplan](F1-voorspelmodel-stappenplan.md)

## Snel starten

Met Git en [uv](https://docs.astral.sh/uv/) geïnstalleerd zijn vier commando's genoeg voor een
voorspelling. Die kan pas na de kwalificatie:

```powershell
git clone https://github.com/wiebemermans/F1-Predictor.git; cd F1-Predictor
uv sync --locked
uv run f1 fetch                                # seizoenen 2014 t/m nu -> data/raw/
uv run f1 predict --season 2026 --round 22     # na de kwalificatie, vóór de race
```

De uitvoer, alle commando's, de configuratie in [`config/config.yaml`](config/config.yaml) en het
JSON-formaat staan in [docs/usage.md](docs/usage.md). De voorspelling en de score hierboven
werkt het project elk raceweekend zelf bij: [docs/automation.md](docs/automation.md).

## Backtests en model

De backtest is walk-forward: elke race wordt voorspeld met alleen eerdere races als training, de
eerste 20 races zijn alleen trainingshistorie. Op de holdout (2022 en later) verslaan de modellen
de kwalificatiebaseline bescheiden op MAE en Spearman, maar voorspellen ze de winnaar niet vaker
juist dan de regel "de polesitter wint". De commando's staan in
[docs/usage.md](docs/usage.md#commandos), de scores van de modellen tegen de baselines in
[docs/model.md](docs/model.md#vergelijking-met-de-baselines) en de featurekeuze in het
[experimentenlogboek](docs/features.md#experimentenlogboek).

> 🚧 Work in progress
