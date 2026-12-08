"""Every CLIF category value and column the cohort code relies on is a CLIF 2.1
mCIDE value, and letter case or stray spaces never change a cohort.

Sources, checked 2026-12-07:
  * CLIF GitHub, tag v2.1.0 (identical at v2.1.1), folder mCIDE/: the CSV lists
    copied into GITHUB_V2_1 below.
  * clif-icu.com data dictionary 2.1.0.
  * the schema files that ship with clifpy 2.1.

CLIF 3.0.0 (tagged 2026-12-04) renames most of these values to snake_case
("ltach", "trach_collar", "l_and_d"). This benchmark targets CLIF 2.1; a CLIF 3.0
extract is refused with a clear message instead of producing an empty outcome.
"""

from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path

import clifpy
import polars as pl
import pytest
import yaml

from flair_benchmark.cohort import code_status as cs
from flair_benchmark.cohort.clif import check_mcide
from flair_benchmark.cohort.events import (
    LOCATION_MAPPING,
    compute_readmission_timing,
    detect_imv_episodes,
)
from flair_benchmark.tasks import icu_daily_ltach as t2
from flair_benchmark.tasks import icu_daily_mortality as t1

SCHEMAS = Path(clifpy.__file__).parent / "schemas" / "2.1"

# Copied from github.com/Common-Longitudinal-ICU-data-Format/CLIF, tag v2.1.0,
# mCIDE/<table>/*.csv, first column. Spelling and letter case are CLIF's.
GITHUB_V2_1 = {
    ("code_status", "code_status_category"): [
        "DNR", "DNAR", "UDNR", "DNR/DNI", "DNAR/DNI", "DNI_only", "AND", "Full",
        "Presume Full", "Other"],
    ("adt", "location_category"): [
        "ed", "ward", "stepdown", "icu", "procedural", "l&d", "hospice", "psych",
        "rehab", "radiology", "dialysis", "other"],
    ("hospitalization", "discharge_category"): [
        "Home", "Skilled Nursing Facility (SNF)", "Expired",
        "Acute Inpatient Rehab Facility", "Hospice",
        "Long Term Care Hospital (LTACH)", "Acute Care Hospital", "Group Home",
        "Chemical Dependency", "Against Medical Advice (AMA)", "Assisted Living",
        "Still Admitted", "Missing", "Other", "Psychiatric Hospital", "Shelter",
        "Jail"],
    ("respiratory_support", "device_category"): [
        "IMV", "NIPPV", "CPAP", "High Flow NC", "Face Mask", "Trach Collar",
        "Nasal Cannula", "Room Air", "Other"],
}


def _schema(table: str) -> dict:
    return yaml.safe_load((SCHEMAS / f"{table}_schema.yaml").read_text())


def _values(table: str, column: str) -> set[str]:
    col = next(c for c in _schema(table)["columns"] if c["name"] == column)
    return set(col["permissible_values"])


def _columns(table: str) -> set[str]:
    return {c["name"] for c in _schema(table)["columns"]}


def _t(day: int, hour: int = 0) -> datetime:
    return datetime(2020, 1, day, hour)


@pytest.mark.parametrize("table,column", list(GITHUB_V2_1))
def test_clifpy_lists_the_same_values_as_the_clif_github_csv(table, column):
    assert _values(table, column) == set(GITHUB_V2_1[(table, column)])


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


# ---------------------------------------------------------------------------
# Letter case and stray spaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("written", ["AND", "and", "And", "  AND  "])
def test_comfort_care_is_matched_whatever_the_letter_case(written):
    rows = pl.DataFrame({"patient_id": ["p"], "admission_dttm": [_t(1)], "at": [_t(3)]})
    status = pl.DataFrame({"patient_id": ["p"], "start_dttm": [_t(2)],
                           "code_status_category": [written]})
    out = cs.flag_comfort_care(rows, status, at="at", since="admission_dttm")
    assert out["comfort_care"].to_list() == [True]


@pytest.mark.parametrize("icu,ward", [("icu", "ward"), ("ICU", "Ward"), (" icu ", " WARD ")])
def test_locations_are_matched_whatever_the_letter_case(icu, ward):
    adt = pl.DataFrame({
        "hospitalization_id": ["h"] * 3,
        "location_category": [icu, ward, icu],
        "in_dttm": [_t(1), _t(3), _t(5)],
        "out_dttm": [_t(3), _t(5), _t(7)],
    })
    out = compute_readmission_timing(adt, require_ward_return=True)
    assert out["first_destination"].to_list() == ["Ward"]
    assert out["second_icu_start_time"].to_list() == [_t(5)]


@pytest.mark.parametrize("imv,collar", [("IMV", "Trach Collar"), ("imv", "trach collar"),
                                        (" IMV ", " TRACH COLLAR ")])
def test_ventilation_devices_are_matched_whatever_the_letter_case(imv, collar):
    resp = pl.DataFrame({
        "hospitalization_id": ["h"] * 3,
        "recorded_dttm": [_t(1), _t(1, 6), _t(2)],
        "device_category": [imv, imv, collar],
        "tracheostomy": [0, 0, 0],
    })
    out = detect_imv_episodes(resp)
    assert out["episode_start_dttm"].to_list() == [_t(1)]
    assert out["is_pre_existing_trach"].to_list() == [False]


# ---------------------------------------------------------------------------
# Values CLIF 2.1 does not define
# ---------------------------------------------------------------------------


def test_clif_values_in_any_letter_case_pass_silently():
    df = pl.DataFrame({"discharge_category": ["Home", "expired", " HOSPICE ", None,
                                              "long term care hospital (ltach)"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_mcide(df, "hospitalization", "discharge_category")


def test_a_value_outside_clif_is_named_in_a_warning():
    """Rules match exact CLIF values. A site that writes 'Deceased' for
    'Expired' would lose those deaths without this warning."""
    df = pl.DataFrame({"discharge_category": ["Home", "Deceased", None, "Expired"]})
    with pytest.warns(UserWarning, match="not CLIF 2.1.*Deceased"):
        check_mcide(df, "hospitalization", "discharge_category")


@pytest.mark.parametrize("table,column,clif3", [
    ("hospitalization", "discharge_category", "ltach"),
    ("respiratory_support", "device_category", "trach_collar"),
    ("adt", "location_category", "l_and_d"),
    ("code_status", "code_status_category", "dnr_or_dni"),
])
def test_a_clif_3_extract_is_refused(table, column, clif3):
    """CLIF 3.0 renamed these values. Matching 2.1 names against a 3.0 extract
    would give, for example, zero LTAC discharges. Stop instead."""
    with pytest.raises(ValueError, match="CLIF 3"):
        check_mcide(pl.DataFrame({column: [clif3]}), table, column)


# ---------------------------------------------------------------------------
# Comfort care filed under another category
# ---------------------------------------------------------------------------


def test_comfort_care_named_but_not_coded_AND_is_reported(monkeypatch):
    """The CLIF dictionary says comfort-measures-only orders map to AND, but the
    2.1 CSV lists 'Comfort Measures Only' as an example of 'Other'. A site that
    followed the CSV keeps those patients in the cohort; say so."""
    from flair_benchmark.cohort import strobe

    raw = pl.DataFrame({
        "patient_id": ["p1", "p2", "p3"],
        "start_dttm": [_t(1)] * 3,
        "code_status_name": ["Comfort Measures Only", "Full Code", "Allow Natural Death"],
        "code_status_category": ["Other", "Full", "AND"],
    })
    monkeypatch.setattr("flair_benchmark.cohort.clif._load", lambda *_a, **_k: raw)
    strobe.reset()
    with pytest.warns(UserWarning, match="comfort care.*not.*AND"):
        cs.load_code_status({}, ["p1", "p2", "p3"])
    assert any("comfort care" in n for n in strobe.flow()["notes"])


# ---------------------------------------------------------------------------
# T-piece filed as a tracheostomy collar
# ---------------------------------------------------------------------------


def test_a_t_piece_filed_as_trach_collar_is_reported():
    """The 2.1 CSV lists 'T-Piece' as an example of 'Trach Collar'. A T-piece on
    an endotracheal tube is a breathing trial, not a tracheostomy, but the
    extubation task reads Trach Collar as a tracheostomy. Say so."""
    from flair_benchmark.cohort import strobe
    from flair_benchmark.cohort.events import report_t_piece_as_trach_collar

    resp = pl.DataFrame({
        "hospitalization_id": ["h", "h", "h"],
        "recorded_dttm": [_t(1), _t(2), _t(3)],
        "device_name": ["Ventilator", "T-Piece", "Trach mask"],
        "device_category": ["IMV", "Trach Collar", "Trach Collar"],
        "tracheostomy": [0, 0, 1],
    })
    strobe.reset()
    with pytest.warns(UserWarning, match="T-piece.*Trach Collar"):
        report_t_piece_as_trach_collar(resp)
    assert any("T-piece" in n for n in strobe.flow()["notes"])


def test_no_t_piece_report_when_the_tracheostomy_flag_is_set():
    from flair_benchmark.cohort.events import report_t_piece_as_trach_collar

    resp = pl.DataFrame({"device_name": ["T-Piece"], "device_category": ["Trach Collar"],
                         "tracheostomy": [1]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report_t_piece_as_trach_collar(resp)

