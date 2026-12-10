"""Feature extraction must load all raw hospitalizations in a stitched encounter."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from flair_benchmark.cohort.stitch import JOIN_ID


def _dt(hour: int) -> datetime:
    return datetime(2020, 1, 1, hour)


def _idx() -> pl.DataFrame:
    return pl.DataFrame({
        "hospitalization_id": ["h1", "h2", "h3"],
        JOIN_ID: ["e1", "e1", "e2"],
    })


def _task_df(pred: datetime | None = None) -> pl.DataFrame:
    """A finalized cohort row. prediction_dttm is the prediction time and the
    only data boundary (tasks/_finalize.py); pass ``pred`` to move it."""
    return pl.DataFrame({
        "hospitalization_id": ["h1"],
        JOIN_ID: ["e1"],
        "prediction_dttm": [pred if pred is not None else _dt(10)],
    })


def _patch_scope_index(monkeypatch):
    import flair_benchmark.features._scope as scope_mod

    monkeypatch.setattr(
        scope_mod,
        "load_or_build_encounter_index",
        lambda cfg: _idx(),
    )


def test_feature_scope_expands_join_id_to_all_member_hospitalizations(monkeypatch):
    from flair_benchmark.features._scope import HORIZON_COL, feature_scope

    _patch_scope_index(monkeypatch)
    scope = feature_scope(_task_df(), {})

    assert scope.hospitalization_ids == ["h1", "h2"]
    assert scope.horizons.to_dicts() == [{JOIN_ID: "e1", HORIZON_COL: _dt(10)}]


def test_meds_stream_includes_sibling_hospitalization_events(monkeypatch):
    import flair_benchmark.features.extractors as meds_mod

    _patch_scope_index(monkeypatch)
    seen_hosp_ids: list[str] = []

    def fake_loader(cfg, hospitalization_ids, med_categories=None, med_groups=None):
        seen_hosp_ids.extend(hospitalization_ids)
        return pl.DataFrame({
            "hospitalization_id": ["h1", "h2", "h2", "h3"],
            "admin_dttm": [_dt(9), _dt(9), _dt(11), _dt(9)],
            "med_category": ["norepinephrine"] * 4,
            "med_dose": [1.0, 2.0, 3.0, 4.0],
            "med_dose_unit": ["mg"] * 4,
        })

    def fake_attach_subject_id(df, cfg):
        return df.with_columns(pl.lit("p1").alias("subject_id"))

    monkeypatch.setattr(meds_mod, "load_medication_admin_continuous", fake_loader)
    monkeypatch.setitem(
        meds_mod._TABLES,
        "medication_admin_continuous",
        ("MED_CON", fake_loader),
    )
    monkeypatch.setattr(meds_mod, "attach_subject_id", fake_attach_subject_id)

    out = meds_mod.get_meds_stream(
        _task_df(),
        {"meds_stream": {"medication_admin_continuous": {"categories": ["norepinephrine"]}}},
        {},
    )

    assert seen_hosp_ids == ["h1", "h2"]
    assert set(out["hospitalization_id"].to_list()) == {"h1", "h2"}
    assert set(out[JOIN_ID].to_list()) == {"e1"}
    assert out["time"].max() <= _dt(10)


def test_direct_meds_builder_expands_sibling_hospitalizations(monkeypatch, tmp_path):
    import flair_benchmark.features.extractors as fe_meds_mod

    _patch_scope_index(monkeypatch)
    seen_hosp_ids: list[str] = []

    def fake_build_meds_events(clif_cfg, elf_cfg, hosp_ids):
        seen_hosp_ids.extend(hosp_ids)
        return (
            pl.DataFrame({
                "subject_id": ["p1", "p1"],
                "time": [_dt(9), _dt(9)],
                "code": ["MED_CON//norepinephrine", "MED_CON//norepinephrine"],
                "numeric_value": [1.0, 2.0],
                "text_value": [None, None],
                "hospitalization_id": ["h1", "h2"],
            }),
            {"MED_CON": "test"},
        )

    monkeypatch.setattr(fe_meds_mod, "build_meds_events", fake_build_meds_events)
    monkeypatch.setattr(
        fe_meds_mod,
        "build_codes_table",
        lambda events, versions: pl.DataFrame({"code": ["MED_CON//norepinephrine"]}),
    )

    elf_config = tmp_path / "elf.yaml"
    elf_config.write_text("domains: {}\n")

    out = fe_meds_mod.build_meds_tables(
        _task_df(),
        {},
        str(elf_config),
        str(tmp_path / "meds"),
    )

    assert seen_hosp_ids == ["h1", "h2"]
    assert set(out["hospitalization_id"].to_list()) == {"h1", "h2"}
    assert set(out[JOIN_ID].to_list()) == {"e1"}


# ================================================ THE PREDICTION-TIME BOUNDARY
#
# The fixtures above put events at hours 9 and 11 against a horizon of 10, so
# nothing lands ON the boundary. These tests pin both directions: an event at
# the prediction time is included, one after it is not. A task that needs an
# earlier boundary moves prediction_dttm itself (extubation: 5 min before the
# extubation), never the comparison, so both directions stay under test.

_STRICT = _dt(10) - timedelta(microseconds=1)


def _fake_meds(monkeypatch):
    """Monkeypatch the meds loader with an event exactly ON the horizon."""
    import flair_benchmark.features.extractors as meds_mod

    def fake_loader(cfg, hospitalization_ids, med_categories=None, med_groups=None):
        return pl.DataFrame({
            "hospitalization_id": ["h1", "h1", "h1"],
            "admin_dttm": [_dt(9), _dt(10), _dt(11)],       # before / ON / after
            "med_category": ["norepinephrine"] * 3,
            "med_dose": [1.0, 2.0, 3.0],
            "med_dose_unit": ["mg"] * 3,
        })

    monkeypatch.setattr(meds_mod, "load_medication_admin_continuous", fake_loader)
    monkeypatch.setitem(meds_mod._TABLES, "medication_admin_continuous",
                        ("MED_CON", fake_loader))
    monkeypatch.setattr(meds_mod, "attach_subject_id",
                        lambda df, cfg: df.with_columns(pl.lit("p1").alias("subject_id")))
    return meds_mod


def test_prediction_time_keeps_the_boundary_sample(monkeypatch):
    """The prediction-time boundary is inclusive: an event AT prediction_dttm is kept."""
    _patch_scope_index(monkeypatch)
    meds_mod = _fake_meds(monkeypatch)
    out = meds_mod.get_meds_stream(
        _task_df(),
        {"meds_stream": {"medication_admin_continuous": {"categories": ["norepinephrine"]}}},
        {})
    assert _dt(10) in out["time"].to_list()


def test_earlier_prediction_time_drops_the_boundary_sample(monkeypatch):
    """A prediction time 1us earlier excludes the anchor row itself.

    The extractor compares `time <= end_time`; only the value moved. That is how
    a task that needs an earlier boundary works: it moves prediction_dttm.
    """
    _patch_scope_index(monkeypatch)
    meds_mod = _fake_meds(monkeypatch)
    out = meds_mod.get_meds_stream(
        _task_df(_STRICT),
        {"meds_stream": {"medication_admin_continuous": {"categories": ["norepinephrine"]}}},
        {})
    assert out["time"].to_list() == [_dt(9)]


def test_feature_scope_requires_prediction_time(monkeypatch):
    """Without prediction_dttm there is no data boundary, so a bounded pull fails."""
    from flair_benchmark.features._scope import feature_scope

    _patch_scope_index(monkeypatch)
    no_time = _task_df().drop("prediction_dttm")
    with pytest.raises(ValueError, match="prediction_dttm"):
        feature_scope(no_time, {})

    # ...an unbounded pull (require_horizon=False) stays legal
    scope = feature_scope(no_time, {}, require_horizon=False)
    assert scope.hospitalization_ids == ["h1", "h2"]


def test_feature_scope_horizon_is_the_latest_prediction_time(monkeypatch):
    """The loading bound for an encounter is its LATEST row's prediction time."""
    from flair_benchmark.features._scope import HORIZON_COL, feature_scope

    _patch_scope_index(monkeypatch)
    df = pl.DataFrame({
        "hospitalization_id": ["h1", "h2"],
        JOIN_ID: ["e1", "e1"],
        "prediction_dttm": [_dt(10), _dt(12)],
    })
    scope = feature_scope(df, {})
    assert scope.horizons.to_dicts() == [{JOIN_ID: "e1", HORIZON_COL: _dt(12)}]
