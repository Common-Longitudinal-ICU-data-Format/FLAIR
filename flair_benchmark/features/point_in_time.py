"""The prediction-time cut, enforced by the benchmark for every model.

THE RULE (tasks/_finalize.py): prediction_dttm is the prediction time and the
only data boundary. Data timestamped at or before it may be used; nothing after
it may be read.

The event tables (features/extractors.py) are cut per ENCOUNTER, at its last
prediction time, so they can be built once and shared across a daily task's
rows. That is a loading bound, not a guard: a day-2 row would still see day-5
events. These two functions are the guard, and every featurizer must pass the
event table through them before a model sees it:

  point_in_time(events, cohort)  events joined to each prediction row, keeping
                                 time <= that row's prediction_dttm
  model_inputs(cohort)           the cohort minus every column that encodes the
                                 outcome or is evaluation-only

tests/test_point_in_time.py proves the cut with a future-scramble test.

WHAT THIS DOES NOT DO: nothing in this repo stops a team from reading the
encounter-level event table (`flair fe-meds`) directly. The guard holds only for
code that calls it. Until model inputs are produced by the benchmark itself,
review each submission's featurizer for a call to `point_in_time`.
Both accept a polars DataFrame or LazyFrame (lazy keeps large daily cohorts
streamable).

Depends on: polars only.
Used by: model input builders and baselines.
"""

from __future__ import annotations

import polars as pl

JOIN_ID = "hospitalization_join_id"

# Columns a model must never see. The label columns (label_*) are banned too.
BANNED_COLUMNS = frozenset({
    "split",                 # the arm itself
    "discharge_dttm", "discharge_category", "death_dttm",   # the encounter's end
    "window_end_dttm",       # end of the prediction window (future of every row)
    "hours_to_event",        # time to the outcome
    "extubation_dttm",       # evaluation anchor; the model sees the 5-min-earlier cut
    # Identifiers a model could memorise. At a temporal site a patient can be in
    # training and later in test; an encounter is only ever in one arm, so
    # prediction_id and hospitalization_join_id stay, as KEYS, never as features.
    "patient_id", "hospitalization_id",
})


def _is_banned(column: str) -> bool:
    return column in BANNED_COLUMNS or column.startswith("label_")


def model_inputs(cohort: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """The cohort with outcome and evaluation-only columns removed."""
    names = cohort.collect_schema().names()
    return cohort.select([c for c in names if not _is_banned(c)])


def point_in_time(events: pl.DataFrame | pl.LazyFrame,
                  cohort: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Each prediction row's events: same encounter, time <= its prediction_dttm.

    events  needs hospitalization_join_id and time (any other columns pass
            through, except banned ones).
    cohort  needs prediction_id, hospitalization_join_id and prediction_dttm.
    Returns one row per (prediction row, visible event), keyed by prediction_id,
    lazy when `events` is lazy.
    """
    rows = cohort.select(["prediction_id", JOIN_ID, "prediction_dttm"])
    # prediction_id is the key every later group-by uses: a repeated or blank
    # one would merge two rows and hand the earlier row the later row's events.
    ids = rows.lazy().select(
        pl.len().alias("n"), pl.col("prediction_id").n_unique().alias("unique"),
        (pl.col("prediction_id").cast(pl.Utf8).str.strip_chars().fill_null("") == "")
        .sum().alias("blank")).collect().row(0, named=True)
    if ids["blank"] or ids["unique"] != ids["n"]:
        raise ValueError(
            f"point_in_time needs one non-null prediction_id per row: {ids['n']} rows, "
            f"{ids['unique']} distinct, {ids['blank']} blank.")
    # The result follows the events: a lazy scan stays lazy. The cohort rows
    # are converted to match, so the two tables may be of different kinds.
    rows = rows.lazy() if isinstance(events, pl.LazyFrame) else rows.lazy().collect()
    out = (
        events.join(rows, on=JOIN_ID, how="inner")
        .filter(pl.col("time") <= pl.col("prediction_dttm"))
    )
    names = out.collect_schema().names()
    return out.select([c for c in names if not _is_banned(c)])
