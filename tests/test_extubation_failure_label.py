from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from flair_benchmark.tasks import extubation_failure_24h as t3


def _dt(day: int, hour: int) -> datetime:
    return datetime(2020, 1, day, hour)


def _audited(episodes: pl.DataFrame) -> pl.DataFrame:
    """Stubbed episodes with the detector's audit columns (nothing skipped
    unless the stub says so)."""
    return episodes.with_columns(
        pl.lit(False).alias(c) for c in ("skipped_unknown_device", "skipped_trach_collar",
                                         "extubation_cancelled") if c not in episodes.columns)


def _build_cases(monkeypatch, cases: dict,
                 sentinel_only: tuple = (), skipped_unknown: tuple = (),
                 trach_ventilated: tuple = ()):
    """cases: join_id -> (death, discharge, reintubation_start | None).

    Every case has one 50 h ventilation episode ending (extubation) at _dt(1, 10).
    sentinel_only: encounters with a tracheostomy and NO ventilation episode
    (detect_imv_episodes emits episode_index 0 for them).
    """
    from flair_benchmark.cohort import strobe

    # trach_ventilated: tracheostomy flag set on the first ventilator row, so the
    # detector also emits only the episode_index 0 placeholder for them.
    sentinel_only = tuple(sentinel_only) + tuple(trach_ventilated)
    join_ids = list(cases) + list(sentinel_only)
    hosp_ids = [f"h_{j}" for j in join_ids]
    cohort = pl.DataFrame({"hospitalization_id": hosp_ids,
                           "hospitalization_join_id": join_ids})
    attrs = pl.DataFrame({
        "hospitalization_join_id": list(cases),
        "hospitalization_id": [f"h_{j}" for j in cases],
        "patient_id": [f"p_{j}" for j in cases],
        "admission_dttm": [datetime(2019, 12, 29, 0)] * len(cases),
        "death_dttm": [c[0] for c in cases.values()],
        "discharge_dttm": [c[1] for c in cases.values()],
        "age_at_admission": [65] * len(cases),
        "sex_category": ["female"] * len(cases),
        "race_category": ["unknown"] * len(cases),
        "ethnicity_category": ["unknown"] * len(cases),
    }, schema_overrides={"death_dttm": pl.Datetime("us"),
                         "admission_dttm": pl.Datetime("us"),
                         "discharge_dttm": pl.Datetime("us")})
    idx = pl.DataFrame({"hospitalization_id": hosp_ids,
                        "hospitalization_join_id": join_ids})
    resp = pl.DataFrame({"hospitalization_id": hosp_ids,
                         "hospitalization_join_id": join_ids,
                         "device_category": ["IMV" if j in trach_ventilated else "nasal cannula"
                                             for j in join_ids],
                         "tracheostomy": [int(j in trach_ventilated) for j in join_ids],
                         "recorded_dttm": [_dt(1, 10)] * len(join_ids)})
    rows = []
    for j, (_d, _dc, reint) in cases.items():
        rows.append({"hospitalization_id": j, "episode_index": 1,
                     "episode_start_dttm": datetime(2019, 12, 30, 8),
                     "episode_end_dttm": _dt(1, 10), "is_pre_existing_trach": False})
        if reint is not None:
            rows.append({"hospitalization_id": j, "episode_index": 2,
                         "episode_start_dttm": reint,
                         "episode_end_dttm": reint + timedelta(hours=3),
                         "is_pre_existing_trach": False})
    for j in sentinel_only:
        rows.append({"hospitalization_id": j, "episode_index": 0,
                     "episode_start_dttm": None, "episode_end_dttm": None,
                     "is_pre_existing_trach": True})
    episodes = pl.DataFrame(rows, schema_overrides={
        "episode_start_dttm": pl.Datetime("us"), "episode_end_dttm": pl.Datetime("us")})
    episodes = episodes.with_columns(
        pl.col("hospitalization_id").is_in(list(skipped_unknown)).alias("skipped_unknown_device"))

    monkeypatch.setattr(t3, "read_flair_config", lambda _: {"site": "test"})
    monkeypatch.setattr(t3, "base_icu_cohort", lambda _: (cohort, pl.DataFrame()))
    monkeypatch.setattr(t3, "load_or_build_encounter_index", lambda *_: idx)
    monkeypatch.setattr(t3, "load_respiratory_support", lambda *_a, **_k: resp)
    monkeypatch.setattr(t3, "detect_imv_episodes", lambda _: _audited(episodes))
    monkeypatch.setattr(t3, "encounter_attributes", lambda *_: attrs)
    strobe.reset()
    out = t3.build("unused.json")
    return out, strobe.steps(suppressed=False)


# extubation at _dt(1, 10); the 24 h window closes at _dt(2, 10)
CASES = {
    "e_reint": (None, _dt(3, 10), _dt(1, 20)),
    "e_death": (_dt(1, 20), _dt(1, 21), None),        # died, not reintubated
    "e_ok": (None, _dt(3, 10), None),
    "e_censor": (None, _dt(1, 20), None),             # left alive before 24 h
    "e_both": (_dt(1, 21), _dt(3, 10), _dt(1, 20)),   # reintubated, then died
    "e_death2": (_dt(1, 18), _dt(1, 19), None),       # died, not reintubated
}


def test_t3_failure_is_reintubation_within_24h(monkeypatch):
    out, _ = _build_cases(monkeypatch, CASES)
    labels = dict(zip(out["hospitalization_join_id"].to_list(),
                      out[t3.META["label_column"]].to_list()))
    # reintubated then died is still a failure
    assert labels == {"e_reint": 1, "e_ok": 0, "e_both": 1}


def test_t3_death_within_24h_without_reintubation_is_excluded(monkeypatch):
    """Palliative death or failed extubation cannot be told apart, so a death
    within 24 h without reintubation is neither an event nor a success."""
    out, steps = _build_cases(monkeypatch, CASES)
    kept = set(out["hospitalization_join_id"].to_list())
    assert not {"e_death", "e_death2"} & kept
    assert "e_censor" not in kept                     # outcome not observable
    excluded = {s["reason"]: s.get("n_excluded_encounters") for s in steps if "reason" in s}
    assert excluded[t3.FLOW["x_died_no_reintub"]] == 2
    assert excluded[t3.FLOW["x_unobservable"]] == 1
    assert not any("comfort" in str(s).lower() for s in steps)


def test_t3_prediction_leads_the_extubation(monkeypatch):
    out, _ = _build_cases(monkeypatch, CASES)
    assert "feature_cutoff_dttm" not in out.columns
    for row in out.to_dicts():
        assert (row["extubation_dttm"] - row["prediction_dttm"]
                == timedelta(minutes=t3.PREDICTION_LEAD_MINUTES))


def test_t3_ventilated_count_ignores_tracheostomy_patients_never_ventilated(monkeypatch):
    """detect_imv_episodes emits an episode_index 0 placeholder for a patient with
    a tracheostomy and no ventilation episode; it must not be counted as
    'received invasive mechanical ventilation'."""
    _out, steps = _build_cases(monkeypatch, CASES, sentinel_only=("e_trach_only",))
    ventilated = next(s for s in steps if s["step"].startswith("Received invasive"))
    assert ventilated["n_encounters"] == len(CASES)


def test_t3_ventilated_through_a_tracheostomy_is_shown_as_tracheostomy_not_as_unventilated(
        monkeypatch):
    """A patient ventilated through a tracheostomy from the first ventilator row
    did receive ventilation. The diagram must list them under "Tracheostomy
    before the first ventilation", not under "No invasive mechanical
    ventilation"."""
    _out, steps = _build_cases(monkeypatch, CASES, sentinel_only=("e_trach_only",),
                               trach_ventilated=("e_trach_vent",))
    by_step = {s["step"]: s for s in steps}
    ventilated = next(s for s in steps if s["step"].startswith("Received invasive"))
    assert ventilated["n_encounters"] == len(CASES) + 1
    no_prior = by_step["No tracheostomy before the first ventilation"]
    assert no_prior["n_encounters"] == len(CASES)
    assert no_prior["n_excluded_encounters"] == 1


def test_t3_label_window_is_anchored_at_the_extubation_not_the_prediction(monkeypatch):
    """The 5-min prediction lead must not shorten the outcome window.

    prediction_dttm sits PREDICTION_LEAD_MINUTES before extubation_dttm. If the
    24h horizon were measured from prediction_dttm instead, the label would
    quietly become "reintubation within 23.5h of extubation" and a reintubation
    in that last half hour would flip from positive to negative.
    """
    ext = _dt(1, 10)
    # e_edge reintubates at exactly extubation + 24h — inside the window from the
    # extubation, OUTSIDE it if the horizon were measured from prediction_dttm.
    # e_late reintubates 1 min past the extubation-anchored horizon: negative.
    join_ids = ["e_edge", "e_late"]
    hosp_ids = [f"h_{j}" for j in join_ids]
    reintub = {
        "e_edge": ext + timedelta(hours=24),
        "e_late": ext + timedelta(hours=24, minutes=1),
    }

    cohort = pl.DataFrame(
        {"hospitalization_id": hosp_ids, "hospitalization_join_id": join_ids}
    )
    attrs = pl.DataFrame(
        {
            "hospitalization_join_id": join_ids,
            "hospitalization_id": hosp_ids,
            "patient_id": [f"p_{j}" for j in join_ids],
            "death_dttm": [None, None],
            "discharge_dttm": [_dt(5, 10), _dt(5, 10)],
            "age_at_admission": [65, 66],
            "sex_category": ["female", "male"],
            "race_category": ["unknown"] * 2,
            "ethnicity_category": ["unknown"] * 2,
        },
        schema={
            "hospitalization_join_id": pl.Utf8,
            "hospitalization_id": pl.Utf8,
            "patient_id": pl.Utf8,
            "death_dttm": pl.Datetime,
            "discharge_dttm": pl.Datetime,
            "age_at_admission": pl.Int64,
            "sex_category": pl.Utf8,
            "race_category": pl.Utf8,
            "ethnicity_category": pl.Utf8,
        },
    )
    idx = pl.DataFrame(
        {"hospitalization_id": hosp_ids, "hospitalization_join_id": join_ids}
    )
    resp = pl.DataFrame(
        {
            "hospitalization_id": hosp_ids,
            "hospitalization_join_id": join_ids,
            "device_category": ["nasal cannula"] * 2,
            "tracheostomy": [0] * 2,
            "recorded_dttm": [ext] * 2,
        }
    )
    episodes = pl.DataFrame(
        [
            {
                "hospitalization_id": j,
                "episode_index": 1,
                "episode_start_dttm": datetime(2019, 12, 30, 8),
                "episode_end_dttm": ext,
                "is_pre_existing_trach": False,
            }
            for j in join_ids
        ]
        + [
            {
                "hospitalization_id": j,
                "episode_index": 2,
                "episode_start_dttm": reintub[j],
                "episode_end_dttm": reintub[j] + timedelta(hours=3),
                "is_pre_existing_trach": False,
            }
            for j in join_ids
        ]
    )

    monkeypatch.setattr(t3, "read_flair_config", lambda _: {"site": "test"})
    monkeypatch.setattr(t3, "base_icu_cohort", lambda _: (cohort, pl.DataFrame()))
    monkeypatch.setattr(t3, "load_or_build_encounter_index", lambda *_: idx)
    monkeypatch.setattr(t3, "load_respiratory_support", lambda *_a, **_k: resp)
    monkeypatch.setattr(t3, "detect_imv_episodes", lambda _: _audited(episodes))
    monkeypatch.setattr(t3, "encounter_attributes", lambda *_: attrs)

    out = t3.build("unused.json")
    labels = {
        row["hospitalization_join_id"]: row[t3.META["label_column"]]
        for row in out.to_dicts()
    }

    assert labels == {"e_edge": 1, "e_late": 0}


def test_t3_post_discharge_death_does_not_defeat_censoring(monkeypatch):
    """A registry death months AFTER discharge must not mark an early-discharge
    stay as fully observed.

    death_dttm is patient-level and can post-date discharge. With
    coalesce(death, discharge) as the observation end, a stay discharged alive
    6h post-extubation with a death two months later slipped past the
    ambiguous-censoring exclusion and was kept as a NEGATIVE, even though
    reintubation was unobservable after discharge. min_horizontal fixes it.
    """
    join_ids = ["e_latedeath", "e_observed"]
    hosp_ids = [f"h_{j}" for j in join_ids]

    cohort = pl.DataFrame(
        {"hospitalization_id": hosp_ids, "hospitalization_join_id": join_ids}
    )
    attrs = pl.DataFrame(
        {
            "hospitalization_join_id": join_ids,
            "hospitalization_id": hosp_ids,
            "patient_id": [f"p_{j}" for j in join_ids],
            # e_latedeath: discharged alive 6h post-extubation, dies 2 months on.
            # e_observed: same late death, but discharged well after the window.
            "death_dttm": [_dt(28, 0), _dt(28, 0)],
            "discharge_dttm": [_dt(1, 16), _dt(5, 10)],
            "age_at_admission": [65, 66],
            "sex_category": ["female", "male"],
            "race_category": ["unknown"] * 2,
            "ethnicity_category": ["unknown"] * 2,
        },
        schema={
            "hospitalization_join_id": pl.Utf8,
            "hospitalization_id": pl.Utf8,
            "patient_id": pl.Utf8,
            "death_dttm": pl.Datetime,
            "discharge_dttm": pl.Datetime,
            "age_at_admission": pl.Int64,
            "sex_category": pl.Utf8,
            "race_category": pl.Utf8,
            "ethnicity_category": pl.Utf8,
        },
    )
    idx = pl.DataFrame(
        {"hospitalization_id": hosp_ids, "hospitalization_join_id": join_ids}
    )
    resp = pl.DataFrame(
        {
            "hospitalization_id": hosp_ids,
            "hospitalization_join_id": join_ids,
            "device_category": ["nasal cannula"] * 2,
            "tracheostomy": [0] * 2,
            "recorded_dttm": [_dt(1, 10)] * 2,
        }
    )
    episodes = pl.DataFrame(
        [
            {
                "hospitalization_id": j,
                "episode_index": 1,
                # 50h of IMV — clears MIN_IMV_HOURS (see note in the test above).
                "episode_start_dttm": datetime(2019, 12, 30, 8),
                "episode_end_dttm": _dt(1, 10),
                "is_pre_existing_trach": False,
            }
            for j in join_ids
        ]
    )

    monkeypatch.setattr(t3, "read_flair_config", lambda _: {"site": "test"})
    monkeypatch.setattr(t3, "base_icu_cohort", lambda _: (cohort, pl.DataFrame()))
    monkeypatch.setattr(t3, "load_or_build_encounter_index", lambda *_: idx)
    monkeypatch.setattr(t3, "load_respiratory_support", lambda *_a, **_k: resp)
    monkeypatch.setattr(t3, "detect_imv_episodes", lambda _: _audited(episodes))
    monkeypatch.setattr(t3, "encounter_attributes", lambda *_: attrs)

    out = t3.build("unused.json")
    kept = set(out["hospitalization_join_id"].to_list())

    assert "e_latedeath" not in kept, (
        "stay discharged alive <24h post-extubation must be dropped even when a "
        "post-discharge death_dttm exists"
    )
    assert "e_observed" in kept


def test_t3_drops_imv_episodes_shorter_than_min_imv_hours(monkeypatch):
    """A brief peri-procedural intubation is not the weaning decision modelled.

    The 15/30-min consensus windows in detect_imv_episodes are artifact filters,
    not a cohort criterion — without MIN_IMV_HOURS a 2h post-op intubation would
    qualify as an extubation-failure prediction.
    """
    join_ids = ["e_short", "e_long"]
    hosp_ids = [f"h_{j}" for j in join_ids]

    cohort = pl.DataFrame(
        {"hospitalization_id": hosp_ids, "hospitalization_join_id": join_ids}
    )
    attrs = pl.DataFrame(
        {
            "hospitalization_join_id": join_ids,
            "hospitalization_id": hosp_ids,
            "patient_id": [f"p_{j}" for j in join_ids],
            "death_dttm": [None, None],
            "discharge_dttm": [_dt(5, 10), _dt(5, 10)],
            "age_at_admission": [65, 66],
            "sex_category": ["female", "male"],
            "race_category": ["unknown"] * 2,
            "ethnicity_category": ["unknown"] * 2,
        },
        schema={
            "hospitalization_join_id": pl.Utf8,
            "hospitalization_id": pl.Utf8,
            "patient_id": pl.Utf8,
            "death_dttm": pl.Datetime,
            "discharge_dttm": pl.Datetime,
            "age_at_admission": pl.Int64,
            "sex_category": pl.Utf8,
            "race_category": pl.Utf8,
            "ethnicity_category": pl.Utf8,
        },
    )
    idx = pl.DataFrame(
        {"hospitalization_id": hosp_ids, "hospitalization_join_id": join_ids}
    )
    resp = pl.DataFrame(
        {
            "hospitalization_id": hosp_ids,
            "hospitalization_join_id": join_ids,
            "device_category": ["nasal cannula"] * 2,
            "tracheostomy": [0] * 2,
            "recorded_dttm": [_dt(1, 10)] * 2,
        }
    )
    # Identical in every respect except episode-1 duration, both ending at the
    # same instant: e_short ventilated 2h, e_long ventilated 50h.
    episodes = pl.DataFrame(
        [
            {
                "hospitalization_id": "e_short",
                "episode_index": 1,
                "episode_start_dttm": _dt(1, 8),
                "episode_end_dttm": _dt(1, 10),
                "is_pre_existing_trach": False,
            },
            {
                "hospitalization_id": "e_long",
                "episode_index": 1,
                "episode_start_dttm": datetime(2019, 12, 30, 8),
                "episode_end_dttm": _dt(1, 10),
                "is_pre_existing_trach": False,
            },
        ]
    )

    monkeypatch.setattr(t3, "read_flair_config", lambda _: {"site": "test"})
    monkeypatch.setattr(t3, "base_icu_cohort", lambda _: (cohort, pl.DataFrame()))
    monkeypatch.setattr(t3, "load_or_build_encounter_index", lambda *_: idx)
    monkeypatch.setattr(t3, "load_respiratory_support", lambda *_a, **_k: resp)
    monkeypatch.setattr(t3, "detect_imv_episodes", lambda _: _audited(episodes))
    monkeypatch.setattr(t3, "encounter_attributes", lambda *_: attrs)

    out = t3.build("unused.json")
    kept = set(out["hospitalization_join_id"].to_list())

    assert kept == {"e_long"}, (
        f"only the >= {t3.MIN_IMV_HOURS}h ventilation course belongs in the "
        f"cohort, got {kept}"
    )


def test_t3_outcome_box_separates_reintubated_and_not(monkeypatch):
    from flair_benchmark.cohort import strobe
    _build_cases(monkeypatch, CASES)
    (box,) = strobe.outcomes(suppressed=False)
    assert box["categories"] == [
        {"label": "Reintubated", "n_encounters": 2},       # e_reint, e_both
        {"label": "Not reintubated", "n_encounters": 1},   # e_ok
    ]


def test_t3_death_charted_at_the_extubation_time_is_a_death_within_24h(monkeypatch):
    """A death stamped exactly at extubation_dttm is inside the window, so it
    is excluded as a death within 24 h, not as 'outcome not observable'."""
    out, steps = _build_cases(monkeypatch, {
        "e_same_minute": (_dt(1, 10), _dt(1, 10), None),
        "e_alive": (None, _dt(5, 0), None),
    })
    excluded = {s["reason"]: s.get("n_excluded_encounters") for s in steps if "reason" in s}
    assert excluded[t3.FLOW["x_died_no_reintub"]] == 1
    assert out["hospitalization_join_id"].to_list() == ["e_alive"]


def test_t3_reports_how_many_encounters_had_skipped_device_rows(monkeypatch):
    """Skipping unknown-device rows changes who is in the cohort. Its size is
    stated on the diagram and in table1.json, masked below 10."""
    from flair_benchmark.cohort import strobe

    _build_cases(monkeypatch, CASES, skipped_unknown=("e_ok", "e_reint"))
    flow = strobe.flow()
    by_label = {c["label"]: c["n_encounters"] for c in flow["counts"]}
    assert by_label["First ventilation: a row with an unknown device (Other) was skipped"] == "<10"
    assert by_label["First ventilation: a Trach Collar row without the tracheostomy flag "
                    "was skipped"] == 0
    assert strobe.flow(suppressed=False)["counts"][0]["n_encounters"] == 2
    (line,) = [n for n in flow["notes"] if n.startswith("During the first ventilation")]
    assert "were skipped in <10 encounters" in line
    assert ";" not in line



def test_t3_a_death_recorded_before_the_extubation_is_not_called_discharged_alive(monkeypatch):
    """A death time earlier than the extubation row (a terminal extubation
    charted late, or a date-only death time) is excluded under its own reason.
    It used to sit under 'Discharged alive within 24 h without reintubation'."""
    out, steps = _build_cases(monkeypatch, {
        "e_dead_first": (_dt(1, 9), _dt(1, 9), None),      # died 1 h before the row
        "e_alive": (None, _dt(5, 0), None),
        "e_home_early": (None, _dt(1, 20), None),          # truly discharged alive < 24 h
    })
    excluded = {s["reason"]: s.get("n_excluded_encounters") for s in steps if "reason" in s}

    assert excluded[t3.FLOW["x_died_before"]] == 1
    assert excluded[t3.FLOW["x_unobservable"]] == 1        # e_home_early only
    assert out["hospitalization_join_id"].to_list() == ["e_alive"]
