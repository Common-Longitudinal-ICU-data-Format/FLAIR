"""The benchmark, not the submitted model, enforces the prediction-time cut.

point_in_time(events, cohort) is the ONLY way model inputs are built: each
prediction row sees events at or before its own prediction_dttm, and nothing
that encodes the outcome. The future-scramble test is the proof: rewriting or
adding any event after a row's prediction time must not change that row's input.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from flair_benchmark.features.point_in_time import (
    BANNED_COLUMNS,
    model_inputs,
    point_in_time,
)

T0 = datetime(2020, 1, 1, 7)


def _cohort() -> pl.DataFrame:
    # Two encounters; "a" is a daily task with three 07:00 prediction rows.
    return pl.DataFrame({
        "prediction_id": ["a-1", "a-2", "a-3", "b-1"],
        "hospitalization_join_id": ["a", "a", "a", "b"],
        "prediction_dttm": [T0, T0 + timedelta(days=1), T0 + timedelta(days=2),
                            T0 + timedelta(hours=5)],
        "label_icu_daily_mortality": [1, 1, 1, 0],
        "split": ["train"] * 3 + ["test"],
        "discharge_dttm": [T0 + timedelta(days=3)] * 3 + [T0 + timedelta(days=1)],
        "window_end_dttm": [T0 + timedelta(days=3)] * 3 + [T0 + timedelta(days=1)],
        "age_at_admission": [70, 70, 70, 55],
    })


def _events() -> pl.DataFrame:
    rows = []
    for enc in ("a", "b"):
        for h in range(-6, 72, 3):
            rows.append({"hospitalization_join_id": enc,
                         "time": T0 + timedelta(hours=h),
                         "code": "LAB//lactate", "numeric_value": float(h)})
    return pl.DataFrame(rows)


def _features(events: pl.DataFrame, cohort: pl.DataFrame) -> pl.DataFrame:
    """A stand-in for any team's featurizer: count, last and max value per row."""
    return (point_in_time(events, cohort)
            .group_by("prediction_id")
            .agg(pl.len().alias("n"),
                 pl.col("numeric_value").sort_by("time").last().alias("last"),
                 pl.col("numeric_value").max().alias("max"))
            .sort("prediction_id"))


@pytest.mark.parametrize("row", range(4))
def test_scrambling_the_future_never_changes_a_rows_input(row):
    cohort, events = _cohort(), _events()
    target = cohort.row(row, named=True)
    before = _features(events, cohort).filter(pl.col("prediction_id") == target["prediction_id"])

    future = ((pl.col("hospitalization_join_id") == target["hospitalization_join_id"])
              & (pl.col("time") > target["prediction_dttm"]))
    scrambled = pl.concat([
        events.with_columns(pl.when(future).then(pl.lit(9999.0))
                            .otherwise(pl.col("numeric_value")).alias("numeric_value")),
        pl.DataFrame({"hospitalization_join_id": [target["hospitalization_join_id"]],
                      "time": [target["prediction_dttm"] + timedelta(minutes=1)],
                      "code": ["LAB//lactate"], "numeric_value": [-1.0]}),
    ])
    after = _features(scrambled, cohort).filter(pl.col("prediction_id") == target["prediction_id"])
    assert after.equals(before)


def test_an_event_at_the_prediction_time_is_visible():
    cohort = _cohort().filter(pl.col("prediction_id") == "b-1")
    events = pl.DataFrame({"hospitalization_join_id": ["b"], "time": [T0 + timedelta(hours=5)],
                           "code": ["X"], "numeric_value": [1.0]})
    assert point_in_time(events, cohort).height == 1


def test_model_inputs_never_carry_outcome_or_evaluation_columns():
    shown = set(model_inputs(_cohort()).columns)
    assert not shown & BANNED_COLUMNS
    assert not any(c.startswith("label_") for c in shown)
    assert {"prediction_id", "prediction_dttm", "age_at_admission"} <= shown
    assert not set(point_in_time(_events(), _cohort()).columns) & BANNED_COLUMNS


def test_model_inputs_drop_patient_and_hospitalization_identifiers():
    """At a temporal site a patient can be in training and, later, in test.
    An identifier used as a feature would let a model recognise them."""
    cohort = _cohort().with_columns(pl.lit("p1").alias("patient_id"),
                                    pl.lit("h1").alias("hospitalization_id"))
    shown = set(model_inputs(cohort).columns)
    assert not {"patient_id", "hospitalization_id"} & shown
    assert {"prediction_id", "hospitalization_join_id"} <= shown   # keys, not features


@pytest.mark.parametrize("bad_ids", [["a-1", "a-1", "a-3", "b-1"], ["a-1", None, "a-3", "b-1"],
                                     ["a-1", "", "a-3", "b-1"], ["a-1", "  ", "a-3", "b-1"]])
def test_point_in_time_refuses_a_repeated_or_blank_prediction_id(bad_ids):
    """Two rows sharing a prediction_id would be merged by any group-by on it,
    and the earlier row would inherit the later row's events."""
    cohort = _cohort().with_columns(pl.Series("prediction_id", bad_ids))
    with pytest.raises(ValueError, match="prediction_id"):
        point_in_time(_events(), cohort)


def test_a_row_with_no_prediction_time_sees_nothing():
    cohort = _cohort().with_columns(
        pl.when(pl.col("prediction_id") == "b-1").then(None)
        .otherwise(pl.col("prediction_dttm")).alias("prediction_dttm"))
    seen = point_in_time(_events(), cohort)
    assert "b-1" not in seen["prediction_id"].to_list()


def test_a_lazy_event_table_works_with_an_eager_cohort_and_the_reverse():
    """The cohort is a small table in memory and the events are usually a lazy
    scan. Mixing the two must give the same rows as two tables of one kind."""
    expected = point_in_time(_events(), _cohort()).sort(["prediction_id", "time"])

    lazy_events = point_in_time(_events().lazy(), _cohort())
    lazy_cohort = point_in_time(_events(), _cohort().lazy())

    assert isinstance(lazy_events, pl.LazyFrame)            # follows the events
    assert lazy_events.collect().sort(["prediction_id", "time"]).equals(expected)
    assert isinstance(lazy_cohort, pl.DataFrame)
    assert lazy_cohort.sort(["prediction_id", "time"]).equals(expected)
