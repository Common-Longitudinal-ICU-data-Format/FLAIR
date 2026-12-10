"""SOFA and the site cohort in Table 1: the real clifpy path, on a tiny CLIF corpus.

Regression for the 2026-12 site run, where `sofa_max` came back null for every
patient at every site: clifpy's SOFA code calls `Expr.replace(..., default=)`,
which the pinned polars 2.0 removed, and the score step swallowed the error.
These tests call clifpy for real (no mocks of clifpy), so they go red on that bug.

Fixture: ONE stitched encounter E made of two hospitalizations.
  H0  ward only, 00:00-06:00 day 1. Platelets 15 at 03:00 (coagulation SOFA 4).
  H1  ICU from 07:00 day 1. Platelets 200 at 08:00, inside the first 24 h of ICU.
The encounter's admission SOFA is 0 (first ICU is in H1, platelets normal) and its
maximum SOFA is 4 (H0's platelets). Scored per hospitalization instead, H0 would
have no admission SOFA and H1 a maximum of 0, so the two grains disagree by design.
"""

from __future__ import annotations

import polars as pl
import pytest

from flair_benchmark.cohort import strobe
from flair_benchmark.cohort import table1 as t1
from flair_benchmark.cohort.stitch import JOIN_ID

E, H0, H1 = "E", "H0", "H1"


def _ts(col: str) -> pl.Expr:
    return pl.col(col).str.to_datetime(time_zone="UTC")


@pytest.fixture
def clif_cfg(tmp_path):
    d = tmp_path / "clif"
    d.mkdir()
    snap = tmp_path / "snap"
    snap.mkdir()
    pl.DataFrame({
        "patient_id": ["P1", "P1"], "hospitalization_id": [H0, H1],
        "admission_dttm": ["2024-01-01T00:00:00Z", "2024-01-01T07:00:00Z"],
        "discharge_dttm": ["2024-01-01T06:00:00Z", "2024-01-10T00:00:00Z"],
        "age_at_admission": [60, 60], "discharge_category": ["Acute Care Hospital", "Home"],
        "admission_type_category": ["ed", "inpatient"],
    }).with_columns(_ts("admission_dttm"), _ts("discharge_dttm")).write_parquet(
        d / "clif_hospitalization.parquet")
    pl.DataFrame({
        "patient_id": ["P1"], "sex_category": ["Female"], "race_category": ["White"],
        "ethnicity_category": ["Non-Hispanic"], "death_dttm": [None],
    }, schema_overrides={"death_dttm": pl.Datetime("us", "UTC")}).write_parquet(
        d / "clif_patient.parquet")
    pl.DataFrame({
        "patient_id": ["P1", "P1"], "hospitalization_id": [H0, H1],
        "hospital_id": ["A", "A"],
        "in_dttm": ["2024-01-01T00:00:00Z", "2024-01-01T07:00:00Z"],
        "out_dttm": ["2024-01-01T06:00:00Z", "2024-01-06T00:00:00Z"],
        "location_name": ["Ward 1", "MICU"], "location_category": ["ward", "icu"],
    }).with_columns(_ts("in_dttm"), _ts("out_dttm")).write_parquet(d / "clif_adt.parquet")
    # Every other SOFA input is present and normal (scores 0), so only platelets move.
    day1 = "2024-01-01T08:00:00Z"
    labs = [("platelet_count", 200.0), ("creatinine", 0.8),
            ("bilirubin_total", 0.5), ("po2_arterial", 95.0)]
    pl.DataFrame({
        "hospitalization_id": [H1] * len(labs) + [H0],
        "lab_result_dttm": [day1] * len(labs) + ["2024-01-01T03:00:00Z"],
        "lab_category": [c for c, _ in labs] + ["platelet_count"],
        "lab_value": [str(v) for _, v in labs] + ["15"],
        "lab_value_numeric": [v for _, v in labs] + [15.0],
    }).with_columns(_ts("lab_result_dttm")).write_parquet(d / "clif_labs.parquet")
    vitals = [("weight_kg", 70.0), ("map", 85.0), ("spo2", 98.0)]
    pl.DataFrame({
        "hospitalization_id": [H1] * len(vitals), "recorded_dttm": [day1] * len(vitals),
        "vital_category": [c for c, _ in vitals], "vital_value": [v for _, v in vitals],
    }).with_columns(_ts("recorded_dttm")).write_parquet(d / "clif_vitals.parquet")
    pl.DataFrame({
        "hospitalization_id": [H1], "recorded_dttm": [day1],
        "assessment_category": ["gcs_total"], "numerical_value": [15.0],
        "categorical_value": [None],
    }, schema_overrides={"categorical_value": pl.Utf8}).with_columns(
        _ts("recorded_dttm")).write_parquet(d / "clif_patient_assessments.parquet")
    pl.DataFrame({
        "hospitalization_id": [H1], "recorded_dttm": [day1],
        "device_category": ["Room Air"], "mode_category": [None],
        "fio2_set": [None], "lpm_set": [None],
        "tidal_volume_set": [None], "resp_rate_set": [None],
    }, schema_overrides={"mode_category": pl.Utf8, "fio2_set": pl.Float64,
                         "lpm_set": pl.Float64, "tidal_volume_set": pl.Float64,
                         "resp_rate_set": pl.Float64}).with_columns(
        _ts("recorded_dttm")).write_parquet(d / "clif_respiratory_support.parquet")
    pl.DataFrame(schema={
        "hospitalization_id": pl.Utf8, "admin_dttm": pl.Datetime("us", "UTC"),
        "med_category": pl.Utf8, "med_dose": pl.Float64, "med_dose_unit": pl.Utf8,
    }).write_parquet(d / "clif_medication_admin_continuous.parquet")
    pl.DataFrame(schema={   # no ICD codes: Charlson is null, not an error
        "hospitalization_id": pl.Utf8, "diagnosis_code": pl.Utf8,
        "diagnosis_code_format": pl.Utf8, "diagnosis_primary": pl.Int64,
        "poa_present": pl.Int64,
    }).write_parquet(d / "clif_hospital_diagnosis.parquet")
    # The frozen stitch index: H0 and H1 are one encounter.
    pl.DataFrame({"hospitalization_id": [H0, H1], JOIN_ID: [E, E],
                  "patient_id": ["P1", "P1"]}).write_parquet(snap / "encounter_index.parquet")
    return {"data_directory": str(d), "filetype": "parquet", "timezone": "UTC",
            "site": "test", "snapshot_path": str(snap)}


# --- 1. the polars 2 shim ---------------------------------------------------

def _col(expr: pl.Expr, values=("IMV", "Room Air", "Unknown")) -> list:
    return pl.DataFrame({"x": list(values)}).select(expr).to_series().to_list()


def test_shim_translates_clifpy_default_call():
    """clifpy's exact call pattern: unmatched values take the default."""
    with t1._polars_replace_default_compat():
        out = _col(pl.col("x").replace({"IMV": 1, "Room Air": 9}, default=8))
    assert out == [1, 9, 8]


def test_shim_leaves_plain_replace_working():
    """Calls without default= keep polars 2 behaviour while the shim is active."""
    with t1._polars_replace_default_compat():
        mapped = _col(pl.col("x").replace({"IMV": "imv"}))
        paired = _col(pl.col("x").replace(["IMV", "Room Air"], ["a", "b"]))
    assert mapped == ["imv", "Room Air", "Unknown"]
    assert paired == ["a", "b", "Unknown"]


def test_shim_default_none_means_null():
    """default=None is a real default in polars 1.x: unmatched values become null."""
    with t1._polars_replace_default_compat():
        out = _col(pl.col("x").replace({"IMV": "imv"}, default=None))
    assert out == ["imv", None, None]


def test_shim_is_scoped_and_reentrant():
    with t1._polars_replace_default_compat():
        with t1._polars_replace_default_compat():
            pass
        assert pl.Expr.replace is not t1._ORIGINAL_EXPR_REPLACE   # outer still active
    assert pl.Expr.replace is t1._ORIGINAL_EXPR_REPLACE


# --- 2. SOFA at stitched-encounter grain -----------------------------------

@pytest.mark.parametrize("member", [H0, H1])
def test_sofa_is_scored_per_stitched_encounter(clif_cfg, member):
    """Every member of an encounter carries the encounter's SOFA, whichever is asked."""
    scores, warnings = t1.load_or_build_cohort_scores(clif_cfg, [member])
    row = scores.row(0, named=True)
    assert warnings == []
    assert row["hospitalization_id"] == member
    assert row["sofa_admission"] == 0.0   # first ICU (in H1), platelets 200
    assert row["sofa_max"] == 4.0         # whole encounter, H0's platelets 15


# --- 3. failures are reported every time and never cached -------------------

def test_failed_sofa_is_reported_and_not_cached(clif_cfg, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("clifpy said no")
    monkeypatch.setattr(t1, "_sofa_over_windows", boom)
    for _ in range(2):   # a second task in the same run must still see the failure
        scores, warnings = t1.load_or_build_cohort_scores(clif_cfg, [H1])
        assert scores.row(0, named=True)["sofa_max"] is None
        assert warnings == ["SOFA unavailable: RuntimeError"]   # type only, no message
    assert not t1._sofa_path(clif_cfg).exists()

    monkeypatch.undo()   # backend fixed: the next run computes instead of reusing nulls
    scores, warnings = t1.load_or_build_cohort_scores(clif_cfg, [H1])
    assert warnings == [] and scores.row(0, named=True)["sofa_max"] == 4.0
    assert t1._sofa_path(clif_cfg).exists()


def test_stale_cache_from_the_broken_run_is_ignored(clif_cfg):
    """The 2026-12 run left cohort_scores.parquet with null SOFA in every snapshot."""
    pl.DataFrame({"hospitalization_id": [H1], "sofa_max": [None],
                  "charlson_score": [None], "elix_score": [None]},
                 schema={"hospitalization_id": pl.Utf8, "sofa_max": pl.Float64,
                         "charlson_score": pl.Float64, "elix_score": pl.Float64},
                 ).write_parquet(t1._sofa_path(clif_cfg).parent / "cohort_scores.parquet")
    scores, _ = t1.load_or_build_cohort_scores(clif_cfg, [H1])
    assert scores.row(0, named=True)["sofa_max"] == 4.0


# --- 5. the site cohort block (Table 2) -------------------------------------

def _site_base(n: int = 12) -> pl.DataFrame:
    """n encounters; encounter e0 has two members so it must count once."""
    rows = [(f"h{i}", f"e{i}", f"2024-01-{i + 1:02d}", 50 + i,
             "Female" if i % 3 == 0 else "Male", float(i % 5), float(i % 7))
            for i in range(n)]
    rows.append(("h0b", "e0", "2024-01-01", 99, "Female", 0.0, 0.0))   # later member
    return pl.DataFrame(rows, orient="row", schema=[
        "hospitalization_id", JOIN_ID, "admission_dttm", "age_at_admission",
        "sex_category", "sofa_admission", "sofa_max"]).with_columns(
        pl.col("admission_dttm").str.to_date(), pl.lit("White").alias("race_category"),
        pl.lit("Non-Hispanic").alias("ethnicity_category"))


def test_site_cohort_counts_encounters_and_summarises_table2_fields():
    base = _site_base()
    block = t1.build_site_cohort(base.with_columns(
        pl.when(pl.col("hospitalization_id") == "h0b").then(pl.col("admission_dttm")
        .dt.offset_by("1d")).otherwise(pl.col("admission_dttm")).alias("admission_dttm")))
    assert block["n_icu_encounters"] == 12
    assert block["categorical"]["sex_category"] == {"Female": "<10", "Male": "<10"}
    age = block["continuous"]["age_at_admission"]
    assert age["median"] == 55.5            # admitting member's age, not h0b's 99
    # sofa_admission per encounter = i % 5 for i in 0..11 -> sorted 0,0,0,1,1,1,2,2,...
    assert block["continuous"]["sofa_admission"]["median"] == 1.5
    for stats in block["continuous"].values():
        assert "min" not in stats and "max" not in stats


def test_site_cohort_does_not_touch_the_task_flow_diagram(clif_cfg):
    strobe.reset()
    strobe.record(pl.DataFrame({"hospitalization_id": ["x"]}), "task step")
    before = strobe.steps(suppressed=False)
    block, warnings = t1.site_cohort_summary(clif_cfg)
    assert strobe.steps(suppressed=False) == before
    assert warnings == []
    assert block["n_icu_encounters"] == "<10"   # one encounter, suppressed
    assert block["definition"]["sofa_admission"].startswith("worst value")
