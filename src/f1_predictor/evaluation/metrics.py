"""Metrics voor voorspelde raceklasseringen."""

from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_COLUMNS = [
    "mae_positions",
    "spearman",
    "winner_hit",
    "podium_overlap",
    "top10_overlap",
    "position_score",
]
# Een diskwalificatie kan in de bron toch een getal als `position_text` hebben (bv. 2023
# ronde 18: hamilton "19", leclerc "20"); zo'n coureur is niet geklasseerd.
NOT_CLASSIFIED_STATUSES = frozenset({"Disqualified", "Excluded"})


def classified_mask(race: pd.DataFrame) -> pd.Series:
    """True voor geklasseerde coureurs: `position_text` is een getal en geen diskwalificatie.

    Niet geklasseerd zijn uitvallers ("R"), niet-starters ("W"), diskwalificaties ("D", of
    status "Disqualified"/"Excluded") en andere niet-numerieke codes. Wie laat uitviel maar
    toch geklasseerd werd, heeft een getal en telt mee. Werkt voor beide statusvocabulaires,
    want alleen de diskwalificatiestatussen worden gebruikt en die bestaan in beide.
    """
    numeric = race["position_text"].astype("string").str.fullmatch(r"\d+", na=False)
    disqualified = race["status"].isin(NOT_CLASSIFIED_STATUSES)
    return (numeric & ~disqualified).astype(bool)


def classified_ranks(race: pd.DataFrame, predicted_rank: pd.Series) -> pd.DataFrame:
    """Voorspelde en officiële rang binnen de geklasseerde coureurs, allebei hernummerd tot 1..k.

    Index: de geklasseerde rijen van `race`. Gelijke waarden worden op `driver_id` gesorteerd,
    zoals in `score_race`.
    """
    classified = race.loc[classified_mask(race), ["driver_id", "finish_position"]].assign(
        _predicted=pd.to_numeric(predicted_rank, errors="raise").reindex(race.index)
    )

    def _rank(column: str) -> pd.Series:
        order = classified.sort_values([column, "driver_id"], kind="stable")
        return pd.Series(range(1, len(order) + 1), index=order.index, dtype="int64")

    return pd.DataFrame(
        {"predicted_rank": _rank("_predicted"), "finish_rank": _rank("finish_position")},
        index=classified.index,
    )


def position_score(mae: float, k: int) -> float | None:
    """Positiescore `100 × (1 − MAE / MAE_willekeurig)`; 100 is perfect, 0 is zo goed als gokken.

    `MAE_willekeurig = (k² − 1) / (3k)` is de verwachte MAE van een willekeurige volgorde van k
    coureurs. Een score onder 0 is slechter dan gokken. Bij minder dan twee coureurs is er
    niets te ordenen: `None`.
    """
    if k < 2:
        return None
    return 100 * (1 - mae / ((k * k - 1) / (3 * k)))


def score_race(race: pd.DataFrame, predicted_rank: pd.Series) -> dict[str, float | int | None]:
    """Score één race; `predicted_rank` bevat de unieke voorspelde plaatsen 1..n.

    `position_score` telt alleen de geklasseerde coureurs (`classified_mask`), binnen die groep
    hernummerd tot 1..k; alle andere metrics gebruiken de officiële positie van iedereen, ook
    van uitvallers.
    """
    required = {"driver_id", "finish_position", "position_text", "status"}
    missing = required.difference(race.columns)
    if missing:
        raise ValueError(f"Race mist vereiste kolommen: {sorted(missing)}")
    if race.empty:
        raise ValueError("Kan geen lege race scoren")
    if race["driver_id"].isna().any() or race["driver_id"].duplicated().any():
        raise ValueError("driver_id moet per race uniek en niet-leeg zijn")
    if not predicted_rank.index.equals(race.index):
        raise ValueError("Voorspelde rangen moeten dezelfde index hebben als de race")

    actual_rank = pd.to_numeric(race["finish_position"], errors="raise")
    prediction = pd.to_numeric(predicted_rank, errors="raise")
    if actual_rank.isna().any() or not np.isfinite(actual_rank.to_numpy(dtype=float)).all():
        raise ValueError("finish_position moet voor elke coureur een eindige waarde hebben")
    if (actual_rank <= 0).any():
        raise ValueError("finish_position moet positief zijn")
    if prediction.isna().any() or not np.isfinite(prediction.to_numpy(dtype=float)).all():
        raise ValueError("Voorspelde rangen moeten eindige waarden zijn")
    actual_values = actual_rank.to_numpy(dtype=float)
    prediction_values = prediction.to_numpy(dtype=float)
    expected_ranks = np.arange(1, len(race) + 1, dtype=float)
    if not np.array_equal(np.sort(prediction_values), expected_ranks):
        raise ValueError("Voorspelde rangen moeten exact de unieke plaatsen 1..n bevatten")

    predicted_order = (
        pd.DataFrame({"driver_id": race["driver_id"].to_numpy(), "rank": prediction_values})
        .sort_values(["rank", "driver_id"], kind="stable")["driver_id"]
        .tolist()
    )
    actual_order = (
        pd.DataFrame({"driver_id": race["driver_id"].to_numpy(), "rank": actual_values})
        .sort_values(["rank", "driver_id"], kind="stable")["driver_id"]
        .tolist()
    )
    spearman = pd.Series(prediction_values).corr(pd.Series(actual_values), method="spearman")
    ranks = classified_ranks(race, prediction)
    classified_errors = (ranks["finish_rank"] - ranks["predicted_rank"]).abs()

    return {
        "mae_positions": float(np.abs(prediction_values - actual_values).mean()),
        "spearman": None if pd.isna(spearman) else float(spearman),
        "winner_hit": int(predicted_order[0] == actual_order[0]),
        "podium_overlap": len(set(predicted_order[:3]) & set(actual_order[:3])),
        "top10_overlap": len(set(predicted_order[:10]) & set(actual_order[:10])),
        "position_score": position_score(float(classified_errors.mean()), len(ranks)),
    }
