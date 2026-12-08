"""Daily tasks (mortality, LTAC discharge): who gets no 07:00 prediction, and the
outcome breakdown the cohort flow diagram shows.

Runs the real build_icu_encounter_cohort and each task's build(); only the CLIF
loaders (base cohort, encounter attributes, first-ICU timing) are stubbed.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

from flair_benchmark.cohort import encounter, strobe
from flair_benchmark.tasks import icu_daily_ltach as t2
from flair_benchmark.tasks import icu_daily_mortality as t1


def _d(day: int, hour: int = 0) -> datetime:
    return datetime(2020, 1, day, hour)


# encounter -> (icu_start, icu_end, discharge, death, discharge_category)
# Every first ICU stay starts on day 1, so the first 07:00 prediction is day 2 07:00.
CASES = {
    "survivor_home": (_d(1, 10), _d(4, 12), _d(6), None, "Home"),
    "died_day3": (_d(1, 10), _d(3, 20), _d(3, 20), _d(3, 20), "Expired"),
    "hospice": (_d(1, 10), _d(3, 12), _d(5), None, "Hospice"),
    "to_ltach": (_d(1, 10), _d(5, 12), _d(9), None, "Long Term Care Hospital (LTACH)"),
    # no prediction: died at 03:00 on day 2, before the first 07:00
    "early_death": (_d(1, 10), _d(2, 3), _d(2, 3), _d(2, 3), "Expired"),
    # no prediction: left the ICU alive at 05:00 on day 2
    "early_transfer": (_d(1, 10), _d(2, 5), _d(4), None, "Home"),
}


@pytest.fixture
def stub_clif(monkeypatch, request):
    # `written` rewrites every discharge category (letter case, spaces); the
    # default leaves CLIF's own spelling.
    written = getattr(request, "param", lambda value: value)
    ids = list(CASES)
    attrs = pl.DataFrame({
        "hospitalization_join_id": ids,
        "patient_id": [f"p_{e}" for e in ids],
        "admission_dttm": [_d(1, 8)] * len(ids),
        "discharge_dttm": [c[2] for c in CASES.values()],
        "death_dttm": [c[3] for c in CASES.values()],
        "discharge_category": [written(c[4]) for c in CASES.values()],
        "age_at_admission": [70] * len(ids),
        "sex_category": ["female"] * len(ids),
        "race_category": ["unknown"] * len(ids),
        "ethnicity_category": ["unknown"] * len(ids),
        "hospitalization_id": ids,
    }, schema_overrides={"death_dttm": pl.Datetime("us")})
    timing = pl.DataFrame({
        "hospitalization_join_id": ids,
        "hospitalization_id": ids,
        "first_icu_start_time": [c[0] for c in CASES.values()],
        "first_icu_end_time": [c[1] for c in CASES.values()],
    })
    monkeypatch.setattr(encounter, "base_icu_cohort", lambda _cfg: (attrs, None))
    monkeypatch.setattr(encounter, "encounter_attributes", lambda _cfg, _c: attrs)
    monkeypatch.setattr(encounter, "_encounter_timing", lambda _adt: timing)
    for task in (t1, t2):
        monkeypatch.setattr(task, "read_flair_config", lambda _p: {"site": "test"})


def _build(task):
    strobe.reset()
    out = task.build("unused.json")
    return out, strobe.steps(suppressed=False), strobe.outcomes(suppressed=False)


def _excluded(steps, reason):
    step = next(s for s in steps if s.get("reason") == reason)
    return step["n_excluded_encounters"]


def test_no_0700_prediction_is_split_into_died_and_left_alive(stub_clif):
    _out, steps, _ = _build(t1)
    assert _excluded(steps, encounter.FLOW["x_died_before_first"]) == 1
    assert _excluded(steps, encounter.FLOW["x_left_before_first"]) == 1


def test_analytic_box_counts_encounters_patients_and_icu_days(stub_clif):
    out, steps, _ = _build(t1)
    final = next(s for s in steps if s.get("box") == encounter.FLOW["cohort"])
    assert final["n_encounters"] == 4
    assert final["n_patients"] == 4
    # survivor_home: day 2,3,4; died_day3: day 2,3; hospice: day 2,3; to_ltach: day 2-5
    assert final["n_rows"] == 3 + 2 + 2 + 4 == out.height


def test_mortality_outcome_box_separates_death_hospice_and_other(stub_clif):
    _out, _steps, outcomes = _build(t1)
    assert outcomes[0]["categories"] == [
        {"label": "Died in hospital", "n_encounters": 1},
        {"label": "Discharged to hospice", "n_encounters": 1},
        {"label": "Discharged alive to another destination", "n_encounters": 2},
    ]


def test_ltac_outcome_box_shows_deaths_as_a_competing_outcome(stub_clif):
    _out, _steps, outcomes = _build(t2)
    assert outcomes[0]["categories"] == [
        {"label": "Discharged to a long-term acute care (LTAC) hospital", "n_encounters": 1},
        {"label": "Died in hospital or discharged to hospice", "n_encounters": 2},
        {"label": "Discharged alive to another destination", "n_encounters": 1},
    ]


@pytest.mark.parametrize("stub_clif", [str.upper, str.lower, lambda v: f"  {v} "],
                         indirect=True, ids=["UPPER", "lower", "padded"])
def test_outcome_labels_ignore_letter_case_and_spaces(stub_clif):
    """One death, one hospice, one LTAC discharge, however the site writes them."""
    died, _steps, _outcomes = _build(t1)
    ltac, _steps, _outcomes = _build(t2)
    def per_encounter(df, col):
        return df.group_by("hospitalization_join_id").agg(pl.col(col).max())[col].sum()

    assert per_encounter(died, "label_mortality") == 2      # died_day3 + hospice
    assert per_encounter(ltac, "label_ltach") == 1          # to_ltach
