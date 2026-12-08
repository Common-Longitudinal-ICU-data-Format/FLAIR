"""Every CLIF category value and column the cohort code relies on is a CLIF 2.1
mCIDE value, read from the schema files that ship with clifpy.

If CLIF renames a value, or the code starts matching a value CLIF does not
define, these fail. That is the point: a site whose data follows CLIF 2.1 must
get the cohort the paper describes.
"""

from __future__ import annotations

from pathlib import Path

import clifpy
import polars as pl
import pytest
import yaml

from flair_benchmark.cohort import code_status as cs
from flair_benchmark.cohort.events import LOCATION_MAPPING
from flair_benchmark.tasks import icu_daily_ltach as t2
from flair_benchmark.tasks import icu_daily_mortality as t1

SCHEMAS = Path(clifpy.__file__).parent / "schemas" / "2.1"


def _schema(table: str) -> dict:
    return yaml.safe_load((SCHEMAS / f"{table}_schema.yaml").read_text())


def _values(table: str, column: str) -> set[str]:
    col = next(c for c in _schema(table)["columns"] if c["name"] == column)
    return set(col["permissible_values"])


def _columns(table: str) -> set[str]:
    return {c["name"] for c in _schema(table)["columns"]}


def test_comfort_care_is_exactly_the_clif_category_AND():
    assert cs.COMFORT_CARE_CATEGORY == "AND"
    assert cs.COMFORT_CARE_CATEGORY in _values("code_status", "code_status_category")


def test_every_other_clif_code_status_keeps_the_patient_in_the_cohort():
    from datetime import datetime
    others = sorted(_values("code_status", "code_status_category") - {"AND"})
    rows = pl.DataFrame({"patient_id": others,
                         "admission_dttm": [datetime(2020, 1, 1)] * len(others),
                         "at": [datetime(2020, 1, 3)] * len(others)})
    status = pl.DataFrame({"patient_id": others,
                           "start_dttm": [datetime(2020, 1, 2)] * len(others),
                           "code_status_category": others})
    out = cs.flag_comfort_care(rows, status, at="at", since="admission_dttm")
    assert out["comfort_care"].to_list() == [False] * len(others)
    assert out["code_status_recorded"].to_list() == [True] * len(others)


def test_code_status_is_read_in_the_clif_shape_only(monkeypatch):
    """CLIF 2.1 code_status is keyed on patient_id with start_dttm. A table in
    another shape is a non-conforming extract and stops the build."""
    assert {"patient_id", "start_dttm", "code_status_category"} <= _columns("code_status")
    from datetime import datetime
    wrong = pl.DataFrame({"hospitalization_id": ["h1"], "recorded_dttm": [datetime(2020, 1, 1)],
                          "code_status_category": ["AND"]})
    monkeypatch.setattr("flair_benchmark.cohort.clif._load", lambda *_a, **_k: wrong)
    with pytest.raises(ValueError, match="CLIF 2.1"):
        cs.load_code_status({}, ["p1"])


def test_every_clif_location_category_is_mapped_and_nothing_else():
    assert set(LOCATION_MAPPING) == _values("adt", "location_category")


def test_outcome_labels_use_clif_discharge_categories():
    allowed = _values("hospitalization", "discharge_category")
    assert set(t1.DEATH_OR_HOSPICE) == {"Expired", "Hospice"}
    assert set(t1.DEATH_OR_HOSPICE) <= allowed
    assert t2.LTAC_DISCHARGE == "Long Term Care Hospital (LTACH)"
    assert t2.LTAC_DISCHARGE in allowed


def test_lab_events_are_timed_by_the_result_not_the_collection():
    """A lab value is known when it results. Timing it by collection would let
    a prediction use a value up to hours before anyone could see it."""
    import flair_benchmark.meds_etl as etl
    lab = yaml.safe_load((Path(etl.__file__).parent / "concepts" / "LAB.yaml").read_text())
    assert lab["labs"]["lab"]["time"] == "col(lab_result_dttm)"
    assert "lab_result_dttm" in _columns("labs")


def test_a_discharge_category_outside_clif_is_reported_loudly():
    """The labels match exact CLIF values. A site whose extract says 'LTACH'
    instead of the CLIF value would get zero events without this warning."""
    from flair_benchmark.cohort.clif import warn_non_mcide

    df = pl.DataFrame({"discharge_category": ["Home", "LTACH", None, "Expired"]})
    with pytest.warns(UserWarning, match="not CLIF 2.1.*LTACH"):
        warn_non_mcide(df, "hospitalization", "discharge_category")
