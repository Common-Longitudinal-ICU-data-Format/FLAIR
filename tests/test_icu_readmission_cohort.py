"""Unplanned ICU readmission: definition, exclusions and STROBE steps.

Runs the real compute_readmission_timing on synthetic ADT histories (one stitched
encounter per pattern); only the config, base cohort and encounter attributes are
stubbed. No CLIF data is read.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from flair_benchmark.cohort import strobe
from flair_benchmark.cohort.events import compute_readmission_timing
from flair_benchmark.tasks import icu_readmission as t5

T0 = datetime(2020, 1, 1, 0)


def _h(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


# encounter -> (ADT segments [(location, start_h, end_h)], death_h or None)
CASES = {
    # label 1: ward between the two ICU stays
    "icu_ward_icu": ([("icu", 0, 48), ("ward", 48, 96), ("icu", 96, 120),
                      ("ward", 120, 150)], None),
    "icu_ward_ed_icu": ([("icu", 0, 48), ("ward", 48, 96), ("ed", 96, 98),
                         ("icu", 98, 120), ("ward", 120, 150)], None),
    "icu_stepdown_ward_icu": ([("icu", 0, 48), ("stepdown", 48, 60),
                               ("ward", 60, 96), ("icu", 96, 120)], None),
    # ends in the second ICU (formerly dropped as "direct ICU discharge")
    "icu_ward_icu_end_in_icu": ([("icu", 0, 48), ("ward", 48, 96),
                                 ("icu", 96, 120)], None),
    # readmitted, then died in the second ICU: kept, label 1
    "readmit_then_die": ([("icu", 0, 48), ("ward", 48, 96), ("icu", 96, 120)], 119),
    # label 0
    "icu_ward_home": ([("icu", 0, 48), ("ward", 48, 96)], None),
    "icu_stepdown_home": ([("icu", 0, 48), ("stepdown", 48, 96)], None),
    # ICU -> CT -> ICU is merged into one index stay (ends at 60h), then ward
    "icu_ct_icu_ward": ([("icu", 0, 20), ("radiology", 20, 22), ("icu", 22, 60),
                         ("ward", 60, 96)], None),
    # excluded
    "planned_stepdown_return": ([("icu", 0, 48), ("stepdown", 48, 60),
                                 ("icu", 60, 90), ("ward", 90, 120)], None),
    "discharged_from_icu": ([("icu", 0, 48)], None),
    "death_in_index_icu": ([("icu", 0, 48), ("ward", 48, 60)], 40),
    "death_on_ward": ([("icu", 0, 48), ("ward", 48, 96)], 90),
    "short_index_icu": ([("icu", 0, 3), ("ward", 3, 96), ("icu", 96, 120)], None),
}

EXPECTED_LABEL = {
    "icu_ward_icu": 1, "icu_ward_ed_icu": 1, "icu_stepdown_ward_icu": 1,
    "icu_ward_icu_end_in_icu": 1, "readmit_then_die": 1,
    "icu_ward_home": 0, "icu_stepdown_home": 0, "icu_ct_icu_ward": 0,
}


def _adt() -> pl.DataFrame:
    rows = [{"hospitalization_id": enc, "location_category": loc,
             "in_dttm": _h(a), "out_dttm": _h(b)}
            for enc, (segs, _d) in CASES.items() for loc, a, b in segs]
    return pl.DataFrame(rows)


def _attrs() -> pl.DataFrame:
    encs = list(CASES)
    return pl.DataFrame({
        "hospitalization_join_id": encs,
        "hospitalization_id": encs,
        "patient_id": [f"p_{e}" for e in encs],
        "death_dttm": [None if d is None else _h(d) for _s, d in CASES.values()],
        "discharge_dttm": [_h(max(b for _l, _a, b in s)) for s, _d in CASES.values()],
        "age_at_admission": [65] * len(encs),
        "sex_category": ["female"] * len(encs),
        "race_category": ["unknown"] * len(encs),
        "ethnicity_category": ["unknown"] * len(encs),
    }, schema_overrides={"death_dttm": pl.Datetime("us")})


@pytest.fixture
def built(monkeypatch):
    adt = _adt()
    cohort = pl.DataFrame({"hospitalization_id": list(CASES),
                           "hospitalization_join_id": list(CASES)})
    monkeypatch.setattr(t5, "read_flair_config", lambda _: {"site": "test"})
    monkeypatch.setattr(t5, "base_icu_cohort", lambda _: (cohort, adt))
    monkeypatch.setattr(t5, "as_encounter_keyed", lambda df, *_a: df)
    monkeypatch.setattr(t5, "encounter_attributes", lambda *_: _attrs())
    strobe.reset()
    out = t5.build("unused.yaml")
    return out, strobe.steps()


def test_labels_follow_the_unplanned_readmission_definition(built):
    out, _ = built
    labels = dict(zip(out["hospitalization_join_id"].to_list(),
                      out[t5.META["label_column"]].to_list()))
    assert labels == EXPECTED_LABEL


def test_prediction_time_is_the_end_of_the_merged_index_icu_stay(built):
    out, _ = built
    pred = dict(zip(out["hospitalization_join_id"].to_list(),
                    out["prediction_dttm"].to_list()))
    assert pred["icu_ct_icu_ward"] == _h(60)          # ICU->CT->ICU merged
    assert pred["icu_ward_icu"] == _h(48)


def test_strobe_lists_each_exclusion_step_in_order(built):
    _, steps = built
    labels = [s["step"] if isinstance(s, dict) else s[0] for s in steps]
    joined = " | ".join(map(str, labels))
    order = ["First ICU stay (", "Survived the first ICU stay",
             "Moved to another unit after ICU", "First ICU stay ≥ 24 hours",
             "No planned ICU return", "No in-hospital death after ICU",
             "Final cohort"]
    pos = [joined.find(k) for k in order]
    assert all(p >= 0 for p in pos), joined
    assert pos == sorted(pos), joined
    assert "ER" not in joined


def test_timing_flags_only_look_at_the_index_stay():
    t = compute_readmission_timing(_adt(), require_ward_return=True)
    flags = {r["hospitalization_id"]: r for r in t.to_dicts()}
    assert flags["discharged_from_icu"]["has_post_index_adt"] is False
    assert flags["icu_ward_icu_end_in_icu"]["has_post_index_adt"] is True
    assert flags["planned_stepdown_return"]["has_planned_return"] is True
    assert flags["icu_stepdown_ward_icu"]["has_planned_return"] is False
    assert flags["icu_ct_icu_ward"]["has_planned_return"] is False
    assert flags["icu_ward_ed_icu"]["second_icu_start_time"] == _h(98)
    assert flags["planned_stepdown_return"]["second_icu_start_time"] == _h(90) \
        or flags["planned_stepdown_return"]["second_icu_start_time"] is None
