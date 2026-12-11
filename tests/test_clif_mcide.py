"""Every CLIF category value and column the cohort code relies on is a CLIF 2.1
mCIDE value, and letter case or stray spaces never change a cohort.

Sources, checked 2026-12-07:
  * CLIF GitHub, tag v2.1.0 (identical at v2.1.1), folder mCIDE/: the CSV lists
    copied into GITHUB_V2_1 below.
  * clif-icu.com data dictionary 2.1.0.
  * the CLIF 2.1 schema files that ship with clifpy 3.0.1 (schemas/2.1).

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


@pytest.mark.parametrize("imv,cannula", [("IMV", "Nasal Cannula"), ("imv", "nasal cannula"),
                                         (" IMV ", " NASAL CANNULA ")])
def test_ventilation_devices_are_matched_whatever_the_letter_case(imv, cannula):
    resp = pl.DataFrame({
        "hospitalization_id": ["h"] * 3,
        "recorded_dttm": [_t(1), _t(1, 6), _t(2)],
        "device_category": [imv, imv, cannula],
        "tracheostomy": [0, 0, 0],
    })
    out = detect_imv_episodes(resp)
    assert out["episode_start_dttm"].to_list() == [_t(1)]
    assert out["episode_end_dttm"].to_list() == [_t(2)]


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
])
def test_a_clif_3_extract_is_refused(table, column, clif3):
    """CLIF 3.0 renamed these values. Matching 2.1 names against a 3.0 extract
    would give, for example, zero LTAC discharges. Stop instead."""
    with pytest.raises(ValueError, match="CLIF 3"):
        check_mcide(pl.DataFrame({column: [clif3]}), table, column)
