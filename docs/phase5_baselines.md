# Fase 5: Baselines en walk-forward-backtest

## Voorspelmoment en input

De voorspelling is bedoeld voor na de kwalificatie en vóór de race. De eerste
baseline gebruikt `quali_position`, omdat de huidige parquet-data geen
kwalificatietijden bevat. `grid` is de feitelijke startpositie en kan
gridstraffen bevatten; die baseline hoort bij een ander voorspelmoment en
wordt niet met de kwalificatiebaseline vermengd.

De uitslag van de test race wordt alleen gebruikt als evaluatielabel
(`finish_position`). De kampioenschapsbaseline gebruikt uitsluitend
`points` en `sprint_points` uit eerdere races van hetzelfde seizoen. De stand
wordt aan het begin van elk seizoen opnieuw opgebouwd. Punten worden niet
teruggewogen met de officiële countbackregels.

## Baselines en tie-breaks

- `QualifyingPositionBaseline`: lagere kwalificatiepositie voorspelt een
  hogere eindrang. Ontbrekende posities komen achteraan. Gelijke posities
  worden op `driver_id` alfabetisch gesorteerd.
- `ChampionshipPointsBaseline`: meer eerdere race- plus sprintpunten voorspelt
  een hogere eindrang. Een coureur zonder punten in dat seizoen krijgt nul;
  gelijke punten worden op `driver_id` alfabetisch gesorteerd.

Beide predictors bieden `fit(train).predict(race)` en geven per inputrij een
unieke voorspelde rang van 1 tot en met het aantal deelnemers terug.

## Metrics

`score_race` rapporteert per race:

- `mae_positions`: gemiddelde absolute afwijking van voorspelde rang versus
  officiële `finish_position`; lager is beter.
- `spearman`: Spearman-correlatie tussen voorspelde rang en finishpositie;
  hoger is beter. Gelijke officiële posities krijgen de standaard gemiddelde
  rang. Bij één deelnemer is de correlatie niet gedefinieerd en wordt deze
  leeg (`None`) gerapporteerd.
- `winner_hit`: 1 als de voorspelde en officiële winnaar overeenkomen,
  anders 0. Bij gelijke winnaarspositie bepaalt `driver_id` de volgorde.
- `podium_overlap`: aantal gedeelde coureurs in voorspeld en officieel
  podium (0–3).
- `top10_overlap`: aantal gedeelde coureurs in voorspelde en officiële top 10;
  bij minder dan tien deelnemers is de overlap maximaal het deelnemersaantal.
- `position_score`: de positiescore van 0 tot 100 (hoger is beter), alleen over
  de geklasseerde coureurs; zie [Positiescore](#positiescore).

Behalve voor `position_score` wordt de officiële finishpositie ook voor
uitvallers gebruikt. De evaluatie vereist een unieke, eindige voorspelde
rangschikking, een geldige finishpositie voor iedere coureur en de kolommen
`position_text` en `status` (voor de positiescore).

## Positiescore

Eén getal per race dat zegt hoe goed de voorspelde volgorde was, ook als een
coureur niet op de juiste plaats staat: hoe verder ernaast, hoe meer punten
het kost.

```text
position_score  = 100 × (1 − MAE / MAE_willekeurig)
MAE_willekeurig = (k² − 1) / (3k)
```

- **MAE** is de gemiddelde afstand tussen de voorspelde en de echte plaats,
  over de k geklasseerde coureurs. Een exacte plaats telt 0, twee plaatsen
  ernaast telt 2.
- **MAE_willekeurig** is de verwachte MAE van een volledig willekeurige
  volgorde van k coureurs, bijvoorbeeld 7.3 bij 22 en 6.0 bij 18 coureurs.
  Doordat de score hierdoor deelt, blijft hij vergelijkbaar tussen races met
  meer of minder uitvallers.
- **Schaal:** 100 is een perfecte voorspelling, 0 is even goed als gokken,
  negatief is slechter dan gokken. De omgekeerde volgorde geeft ongeveer −50
  (−100 bij twee coureurs). Bij minder dan twee geklasseerde coureurs is er
  niets te ordenen en blijft de score leeg (`None`); dat kwam in de data nog
  niet voor (minstens 11 geklasseerde coureurs per race).
- **Voorbeeld:** een MAE van 3.0 bij 18 geklasseerde coureurs geeft
  `100 × (1 − 3.0 / 5.98) ≈ 50`.

| k (geklasseerd) | 10 | 15 | 18 | 20 | 22 |
|---|---:|---:|---:|---:|---:|
| MAE_willekeurig | 3.30 | 4.98 | 5.98 | 6.65 | 7.32 |

### Wie telt: alleen geklasseerde coureurs

Een coureur is geklasseerd als `position_text` een getal is en zijn `status`
geen diskwalificatie is (`Disqualified` of `Excluded`):

- Niet geklasseerd zijn uitvallers (`R`), niet-starters (`W`) en
  diskwalificaties (`D`). Drie diskwalificaties hebben in de bron toch een
  getal als `position_text` (2023 ronde 18: Hamilton "19" en Leclerc "20";
  2024 ronde 14: Russell "20"); de status sluit ze uit.
- Wie laat uitviel maar toch geklasseerd werd (meestal na 90% van de
  raceafstand), heeft een getal en telt mee op die plaats.
- Alleen `position_text` en twee diskwalificatiestatussen worden gebruikt; de
  regel werkt dus voor beide statusvocabulaires (zie
  [data_schema.md](data_schema.md)).

Binnen de geklasseerde coureurs worden de voorspelde en de officiële volgorde
allebei hernummerd tot 1..k, met `driver_id` als tie-break (zoals in de andere
metrics). Valt de voorspelde winnaar uit, dan is de coureur die als tweede
voorspeld was en wint dus een exacte treffer. De kwalificatiebaseline krijgt
exact dezelfde coureurs, zodat model en baseline op hetzelfde worden
vergeleken.

**Waarom zonder uitvallers.** Het model voorspelt een volgorde in de
veronderstelling dat iedereen finisht; motorpech of een crash in de eerste
ronde kan het niet zien aankomen. Als een coureur die P2 voorspeld had
uitvalt en als P20 geklasseerd wordt, kost dat bij 22 coureurs ongeveer 11
punten. Een score per race zou dan vooral pech meten. De volgorde ván de
uitvallers (op afgelegde ronden) valt bovendien niet te voorspellen. Het
nadeel: het model krijgt geen punten voor het lager inschatten van een
onbetrouwbare coureur. `mae_positions` en de andere metrics tellen uitvallers
wel, op hun officiële positie; daar verandert niets aan.

De score staat in elke backtest-CSV, in `model_comparison.csv/.json`, in
`output/prediction_history.json` (per race en gemiddeld), in de uitvoer van
`f1 evaluate` en in het scoreblok van de README; zie [usage.md](usage.md).
Een gemiddelde over races telt alleen races mét een score.

## Walk-forward en output

`run_backtest` sorteert op seizoen en ronde. Met de standaard
`min_train_races=20` zijn de eerste twintig historische races alleen
trainingshistorie; vanaf de volgende race wordt iedere race afzonderlijk
gescoord. Elke predictor krijgt alleen races die strikt eerder zijn
verreden. Beide baselines gebruiken identieke test-races.

Genereer de CSV vanuit de beschikbare parquet-bestanden:

```powershell
uv run f1 backtest --suite baselines
```

De output is `output/backtest_baselines.csv`, met één rij per baseline en
test-race. De data wordt atomisch weggeschreven. Om de testfolds op een kleine
synthetische dataset te inspecteren, kan `run_backtest` rechtstreeks worden
aangeroepen met een DataFrame en predictor factories.

## Resultaten van de huidige run

Op de aanwezige 13 seizoenen (2014 tot en met ronde 21 van 2026, run van
2026-11-24) staan 273 races. Na de eerste twintig trainingsraces zijn 253 races
gescoord voor elk van de twee baselines (506 rijen totaal); alle scorevelden
zijn gevuld.

| Baseline | MAE (lager beter) | Spearman (hoger beter) | Winnaar juist | Podiumoverlap | Top-10-overlap | Positiescore (hoger beter) |
|---|---:|---:|---:|---:|---:|---:|
| Kwalificatiepositie | 3.517 | 0.637 | 56.1% | 2.024 | 7.648 | 59.7 |
| Kampioenschapspunten | 4.006 | 0.561 | 41.1% | 1.763 | 7.265 | 51.2 |

De positiescore is later toegevoegd (november 2026), op dezelfde 253 races; de andere kolommen
kwamen bij die run exact terug. Op de holdout (2022 en later) haalt de kwalificatievolgorde
58.3; de modellen staan in [model.md](model.md#vergelijking-met-de-baselines).

Dit zijn geaggregeerde historische scores, geen garantie voor toekomstige
races of onafhankelijk gehouden testdata. Ze vormen de reproduceerbare
referentie voor het eerste model. De implementatiedetails staan in
[`metrics.py`](../src/f1_predictor/evaluation/metrics.py),
[`baselines.py`](../src/f1_predictor/models/baselines.py) en
[`backtest.py`](../src/f1_predictor/evaluation/backtest.py).
