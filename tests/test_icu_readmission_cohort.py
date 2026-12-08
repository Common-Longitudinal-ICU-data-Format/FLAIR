"""ICU readmission or in-hospital death after a ward transfer: definition,
eligibility and cohort-flow steps.

Definition agreed for the paper (see docs/adr/0001-cohort-definitions.md):
  * Eligible only if the patient leaves the first ICU stay for a WARD (known at
    the moment of transfer). Step-down, ED or any other first destination is not
    eligible: an ICU readmission is a ward -> ICU transfer.
  * Primary outcome: ICU readmission OR in-hospital death, any time later in the
    same hospitalization. Secondary: ICU readmission alone.
  * Comfort care (allow natural death) in effect at the transfer -> excluded.

Runs the real compute_readmission_timing on synthetic ADT histories (one stitched
encounter per pattern); only the config, base cohort and encounter attributes are
stubbed. No CLIF data is read.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from flair_benchmark.cohort import strobe
from flair_benchmark.tasks import icu_readmission as t5

T0 = datetime(2020, 1, 1, 0)


def _h(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


# encounter -> (ADT segments [(location, start_h, end_h)], death_h or None)
CASES = {
    # --- eligible, outcome = 1 ------------------------------------------------
    "icu_ward_icu": ([("icu", 0, 48), ("ward", 48, 96), ("icu", 96, 120),
                      ("ward", 120, 150)], None),
    # any ICU return after reaching the ward counts, whatever sits in between
    "icu_ward_ed_icu": ([("icu", 0, 48), ("ward", 48, 96), ("ed", 96, 98),
                         ("icu", 98, 120), ("ward", 120, 150)], None),
    "icu_ward_stepdown_icu": ([("icu", 0, 48), ("ward", 48, 96),
                               ("stepdown", 96, 100), ("icu", 100, 120)], None),
    "icu_ward_icu_end_in_icu": ([("icu", 0, 48), ("ward", 48, 96),
                                 ("icu", 96, 120)], None),
    "readmit_then_die": ([("icu", 0, 48), ("ward", 48, 96), ("icu", 96, 120)], 119),
    # a CT trip on the way out of the ICU does not change the first destination
    "icu_ct_ward_icu": ([("icu", 0, 48), ("radiology", 48, 50), ("ward", 50, 96),
                         ("icu", 96, 120)], None),
    # died on the ward without returning to the ICU: an event, not an exclusion
    "death_on_ward": ([("icu", 0, 48), ("ward", 48, 96)], 90),
    # --- eligible, outcome = 0 ------------------------------------------------
    "icu_ward_home": ([("icu", 0, 48), ("ward", 48, 96)], None),
    # ICU -> CT -> ICU is merged into one index stay (ends at 60h), then ward
    "icu_ct_icu_ward": ([("icu", 0, 20), ("radiology", 20, 22), ("icu", 22, 60),
                         ("ward", 60, 96)], None),
    # death long after discharge is not an in-hospital death
    "death_after_discharge": ([("icu", 0, 48), ("ward", 48, 96)], 500),
    # --- not eligible ---------------------------------------------------------
    "icu_stepdown_ward_icu": ([("icu", 0, 48), ("stepdown", 48, 60),
                               ("ward", 60, 96), ("icu", 96, 120)], None),
    "icu_stepdown_home": ([("icu", 0, 48), ("stepdown", 48, 96)], None),
    "icu_stepdown_icu": ([("icu", 0, 48), ("stepdown", 48, 60),
                          ("icu", 60, 90), ("ward", 90, 120)], None),
    "icu_ed_icu": ([("icu", 0, 48), ("ed", 48, 50), ("icu", 50, 90),
                    ("ward", 90, 120)], None),
    "discharged_from_icu": ([("icu", 0, 48)], None),
    "death_in_index_icu": ([("icu", 0, 48), ("ward", 48, 60)], 40),
    "short_index_icu": ([("icu", 0, 3), ("ward", 3, 96), ("icu", 96, 120)], None),
    # --- code status (see CODE_STATUS below) ----------------------------------
    "comfort_at_transfer": ([("icu", 0, 48), ("ward", 48, 96)], 90),
    "comfort_after_transfer": ([("icu", 0, 48), ("ward", 48, 96)], 90),
    "dnr_at_transfer": ([("icu", 0, 48), ("ward", 48, 96)], None),
    "comfort_in_prior_admission": ([("icu", 0, 48), ("ward", 48, 96)], None),
}

# patient -> [(hours, code_status_category)]; CLIF code_status is patient-keyed
CODE_STATUS = {
    "comfort_at_transfer": [(2, "Full"), (30, "AND")],          # excluded
    "comfort_after_transfer": [(2, "Full"), (60, "AND")],       # kept: changed later
    "dnr_at_transfer": [(10, "DNR")],                           # kept: only AND excludes
    "comfort_in_prior_admission": [(-500, "AND"), (5, "Full")],  # kept
}

# primary label: ICU readmission or in-hospital death
EXPECTED_PRIMARY = {
    "icu_ward_icu": 1, "icu_ward_ed_icu": 1, "icu_ward_stepdown_icu": 1,
    "icu_ward_icu_end_in_icu": 1, "readmit_then_die": 1, "icu_ct_ward_icu": 1,
    "death_on_ward": 1, "comfort_after_transfer": 1,
    "icu_ward_home": 0, "icu_ct_icu_ward": 0, "death_after_discharge": 0,
    "dnr_at_transfer": 0, "comfort_in_prior_admission": 0,
}
# secondary label: ICU readmission alone
EXPECTED_READMISSION_ONLY = {**EXPECTED_PRIMARY, "death_on_ward": 0,
                             "comfort_after_transfer": 0}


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
        "admission_dttm": [_h(0)] * len(encs),
        "discharge_dttm": [_h(max(b for _l, _a, b in s)) for s, _d in CASES.values()],
        "age_at_admission": [65] * len(encs),
        "sex_category": ["female"] * len(encs),
        "race_category": ["unknown"] * len(encs),
        "ethnicity_category": ["unknown"] * len(encs),
    }, schema_overrides={"death_dttm": pl.Datetime("us")})


def _code_status() -> pl.DataFrame:
    rows = [{"patient_id": f"p_{enc}", "start_dttm": _h(t), "code_status_category": c}
            for enc, entries in CODE_STATUS.items() for t, c in entries]
    return pl.DataFrame(rows)


@pytest.fixture
def built(monkeypatch):
    adt = _adt()
    cohort = pl.DataFrame({"hospitalization_id": list(CASES),
                           "hospitalization_join_id": list(CASES)})
    monkeypatch.setattr(t5, "read_flair_config", lambda _: {"site": "test"})
    monkeypatch.setattr(t5, "base_icu_cohort", lambda _: (cohort, adt))
    monkeypatch.setattr(t5, "as_encounter_keyed", lambda df, *_a: df)
    monkeypatch.setattr(t5, "encounter_attributes", lambda *_: _attrs())
    monkeypatch.setattr(t5, "load_code_status", lambda *_a, **_k: _code_status())
    strobe.reset()
    out = t5.build("unused.yaml")
    return out, strobe.steps()


def _labels(out, column):
    return dict(zip(out["hospitalization_join_id"].to_list(), out[column].to_list()))


def test_primary_outcome_is_readmission_or_in_hospital_death(built):
    out, _ = built
    assert _labels(out, t5.META["label_column"]) == EXPECTED_PRIMARY


def test_secondary_outcome_is_readmission_alone(built):
    out, _ = built
    assert _labels(out, "label_icu_readmission") == EXPECTED_READMISSION_ONLY


def test_only_patients_transferred_from_the_icu_to_a_ward_are_eligible(built):
    out, _ = built
    kept = set(out["hospitalization_join_id"].to_list())
    for not_eligible in ("icu_stepdown_ward_icu", "icu_stepdown_home",
                         "icu_stepdown_icu", "icu_ed_icu"):
        assert not_eligible not in kept


def test_prediction_time_is_the_end_of_the_merged_index_icu_stay(built):
    out, _ = built
    pred = _labels(out, "prediction_dttm")
    assert pred["icu_ct_icu_ward"] == _h(60)          # ICU->CT->ICU merged
    assert pred["icu_ward_icu"] == _h(48)
    assert pred["icu_ct_ward_icu"] == _h(48)          # CT trip is after the ICU


def test_hours_to_event_are_measured_from_the_prediction_time(built):
    out, _ = built
    hours = _labels(out, "hours_to_event")
    assert hours["icu_ward_icu"] == 48                # readmitted at 96h
    assert hours["death_on_ward"] == 42               # died at 90h
    assert hours["icu_ward_home"] is None


def test_comfort_care_at_the_transfer_is_excluded_and_only_comfort_care(built):
    out, _ = built
    kept = set(out["hospitalization_join_id"].to_list())
    assert "comfort_at_transfer" not in kept
    # a later change to comfort care is part of the outcome, not eligibility;
    # DNR alone does not exclude; an earlier admission's status does not carry over
    assert {"comfort_after_transfer", "dnr_at_transfer",
            "comfort_in_prior_admission"} <= kept


def test_outcome_box_reports_each_component(built):
    _out, _ = built
    (box,) = strobe.outcomes(suppressed=False)
    n_readmitted = sum(EXPECTED_READMISSION_ONLY.values())
    n_died = sum(EXPECTED_PRIMARY.values()) - n_readmitted
    assert box["categories"] == [
        {"label": "ICU readmission", "n_encounters": n_readmitted},
        {"label": "Died in hospital without ICU readmission", "n_encounters": n_died},
        {"label": "Discharged alive without ICU readmission",
         "n_encounters": len(EXPECTED_PRIMARY) - n_readmitted - n_died},
    ]


def test_flow_lists_every_exclusion_in_plain_language_in_order(built):
    _out, steps = built
    reasons = [s["reason"] for s in steps if "reason" in s]
    assert reasons == [t5.FLOW[k] for k in (
        "x_no_first_icu", "x_died_in_icu", "x_discharged_from_icu",
        "x_short_icu", "x_not_ward", "x_comfort")]
    boxes = [s["box"] for s in steps if "box" in s]
    assert boxes == [t5.FLOW["cohort"]]


def test_first_destination_skips_procedure_trips_and_reports_stepdown():
    from flair_benchmark.cohort.events import compute_readmission_timing

    t = compute_readmission_timing(_adt(), require_ward_return=True)
    dest = dict(zip(t["hospitalization_id"].to_list(), t["first_destination"].to_list()))
    assert dest["icu_ct_ward_icu"] == "Ward"
    assert dest["icu_stepdown_icu"] == "Stepdown"
    assert dest["icu_ed_icu"] == "ER"
    assert dest["discharged_from_icu"] is None


def test_the_drawn_diagram_matches_the_cohort_build_returned(built):
    """End to end: build() -> recorded flow -> SVG. The last main box and the
    outcome box must show the cohort that build() actually returned."""
    from flair_benchmark.report._viz import flow_svg

    out, _ = built
    svg = flow_svg({"attrition": strobe.steps(suppressed=False),
                    "flow": strobe.flow(suppressed=False),
                    "metadata": {"task": "icu_readmission"}})
    n = out.height
    events = int(out[t5.META["label_column"]].sum())
    readmitted = int(out["label_icu_readmission"].sum())
    assert f"n = {n} encounters · {out['patient_id'].n_unique()} patients" in svg
    assert f">{readmitted} ({100 * readmitted / n:.1f}%)<" in svg
    assert f">{events - readmitted} ({100 * (events - readmitted) / n:.1f}%)<" in svg
    assert "Code status was recorded for" in svg
