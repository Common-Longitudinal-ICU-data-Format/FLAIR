"""Code status in effect at a moment (cohort/code_status.py)."""

from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

from flair_benchmark.cohort import code_status as cs
from flair_benchmark.cohort import strobe

T = datetime(2020, 1, 2, 12)


def _rows():
    return pl.DataFrame({"patient_id": ["p1"], "admission_dttm": [datetime(2020, 1, 1)],
                         "at": [T]})


def _status(entries):
    return pl.DataFrame([{"patient_id": "p1", "start_dttm": t, "code_status_category": c}
                         for t, c in entries],
                        schema_overrides={"start_dttm": pl.Datetime("us")})


@pytest.mark.parametrize("order", [("AND", "Full"), ("Full", "AND")])
def test_two_orders_at_the_same_minute_resolve_to_comfort_care_in_any_row_order(order):
    status = _status([(datetime(2020, 1, 2, 9), c) for c in order])
    out = cs.flag_comfort_care(_rows(), status, at="at", since="admission_dttm")
    assert out["comfort_care"].to_list() == [True]


def test_a_later_full_code_order_reverses_comfort_care():
    status = _status([(datetime(2020, 1, 2, 8), "AND"), (datetime(2020, 1, 2, 9), "Full")])
    out = cs.flag_comfort_care(_rows(), status, at="at", since="admission_dttm")
    assert out["comfort_care"].to_list() == [False]


def test_an_order_from_an_earlier_admission_or_after_the_moment_is_ignored():
    status = _status([(datetime(2019, 12, 1), "AND"), (datetime(2020, 1, 2, 13), "AND")])
    out = cs.flag_comfort_care(_rows(), status, at="at", since="admission_dttm")
    assert out["comfort_care"].to_list() == [False]
    assert out["code_status_recorded"].to_list() == [False]


def test_a_site_without_the_table_counts_everyone_as_full_code(monkeypatch):
    def missing(*_a, **_k):
        raise FileNotFoundError("clif_code_status.parquet")
    monkeypatch.setattr("flair_benchmark.cohort.clif._load", missing)
    with pytest.warns(UserWarning, match="no code_status table"):
        assert cs.load_code_status({}, ["p1"]).height == 0


def test_a_table_that_exists_but_cannot_be_read_stops_the_build(monkeypatch):
    """Silently treating an unreadable table as 'everyone is full code' would
    put comfort-care patients back into the cohort without anyone noticing."""
    def broken(*_a, **_k):
        raise ValueError("schema mismatch")
    monkeypatch.setattr("flair_benchmark.cohort.clif._load", broken)
    with pytest.raises(ValueError, match="schema mismatch"):
        cs.load_code_status({}, ["p1"])


def test_the_flow_notes_how_many_encounters_had_a_recorded_code_status():
    strobe.reset()
    df = pl.DataFrame({"hospitalization_join_id": [f"e{i}" for i in range(40)],
                       "code_status_recorded": [True] * 30 + [False] * 10})
    cs.note_code_status_coverage(df, table_present=True)
    assert strobe.flow()["notes"] == [
        "Code status was recorded for 30 of 40 encounters at the prediction time. "
        "Encounters without a recorded code status were treated as full code."]

    strobe.reset()
    cs.note_code_status_coverage(df, table_present=False)
    assert strobe.flow()["notes"] == [
        "This site has no code status records, so the comfort-care exclusion was not "
        "applied."]


def test_the_coverage_note_never_reveals_a_small_count():
    strobe.reset()
    df = pl.DataFrame({"hospitalization_join_id": [f"e{i}" for i in range(40)],
                       "code_status_recorded": [True] * 37 + [False] * 3})
    cs.note_code_status_coverage(df, table_present=True)
    assert strobe.flow()["notes"] == [
        "Code status was recorded for all but <10 of 40 encounters at the prediction "
        "time. Encounters without a recorded code status were treated as full code."]


def test_the_coverage_note_never_reveals_a_small_cohort_size():
    """The last main box of the diagram masks a cohort below 10; the footnote
    must not print the same number."""
    strobe.reset()
    df = pl.DataFrame({"hospitalization_join_id": [f"e{i}" for i in range(5)],
                       "code_status_recorded": [True, True, False, False, False]})
    cs.note_code_status_coverage(df, table_present=True)
    (note,) = strobe.flow()["notes"]
    assert "5" not in note and "2" not in note and "3" not in note
    assert "fewer than 10 encounters" in note


def test_an_empty_code_status_table_in_the_wrong_shape_stops_the_build(monkeypatch):
    """Only a missing file means "no table at this site". An empty table without
    the CLIF columns is a broken extract, not an absent one."""
    wrong = pl.DataFrame(schema={"hospitalization_id": pl.Utf8, "recorded_dttm": pl.Datetime})
    monkeypatch.setattr("flair_benchmark.cohort.clif._load", lambda *_a, **_k: wrong)
    with pytest.raises(ValueError, match="CLIF 2.1"):
        cs.load_code_status({}, ["p1"])


def test_a_word_that_only_contains_comfort_is_not_reported(monkeypatch):
    import warnings
    raw = pl.DataFrame({"patient_id": ["p1"], "start_dttm": [datetime(2020, 1, 1)],
                        "code_status_name": ["Discomfort management"],
                        "code_status_category": ["Other"]})
    monkeypatch.setattr("flair_benchmark.cohort.clif._load", lambda *_a, **_k: raw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cs.load_code_status({}, ["p1"])

