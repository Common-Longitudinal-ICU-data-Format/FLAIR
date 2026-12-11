"""SOFA and the site cohort in Table 1: the real clifpy path, on a tiny CLIF corpus.

Regression for the 2026-12 site run, where `sofa_max` came back null for every
patient at every site: clifpy's SOFA code calls `Expr.replace(..., default=)`,
which the pinned polars 2.0 removed, and the score step swallowed the error.
These tests call clifpy for real (no mocks of clifpy), so they go red on that bug.

Corpus (write_corpus): ONE stitched encounter E made of two hospitalizations.
  H0  ward only, 00:00-06:00 day 1. Platelets 15 at 03:00 (coagulation SOFA 4).
  H1  ICU from 07:00 day 1. Platelets 200 at 08:00, inside the first 24 h of ICU.
The encounter's admission SOFA is 0 (first ICU is in H1, platelets normal) and its
maximum SOFA is 4 (H0's platelets). Scored per hospitalization instead, H0 would
have no admission SOFA and H1 a maximum of 0, so the two grains disagree by design.
"""

from __future__ import annotations

import pathlib

import polars as pl
import pytest

from flair_benchmark.cohort import strobe
from flair_benchmark.cohort import table1 as t1
from flair_benchmark.cohort.stitch import JOIN_ID

E, H0, H1 = "E", "H0", "H1"


def _ts(col: str) -> pl.Expr:
    return pl.col(col).str.to_datetime(time_zone="UTC")


def write_corpus(root, *, day="2024-01-01", icu_in="07:00", tz="UTC", dx=None):
    """Write the two-member encounter E under root; return its FLAIR config.

    day     calendar date (UTC) of the admission; everything else is relative.
    icu_in  UTC clock time H1 (and its ICU segment) starts; events at +1 h.
    dx      optional hospital_diagnosis rows (hospitalization_id, code).
    """
    from datetime import datetime, timedelta
    d = root / "clif"
    d.mkdir()
    snap = root / "snap"
    snap.mkdir()
    t0 = datetime.fromisoformat(f"{day}T00:00:00+00:00")
    t_icu = datetime.fromisoformat(f"{day}T{icu_in}:00+00:00")

    def iso(t):
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")

    h0_end, h0_lab = t0 + timedelta(hours=6), t0 + timedelta(hours=3)
    day1 = iso(t_icu + timedelta(hours=1))      # inside the first 24 h of ICU
    pl.DataFrame({
        "patient_id": ["P1", "P1"], "hospitalization_id": [H0, H1],
        "admission_dttm": [iso(t0), iso(t_icu)],
        "discharge_dttm": [iso(h0_end), iso(t_icu + timedelta(days=9))],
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
        "in_dttm": [iso(t0), iso(t_icu)],
        "out_dttm": [iso(h0_end), iso(t_icu + timedelta(days=5))],
        "location_name": ["Ward 1", "MICU"], "location_category": ["ward", "icu"],
    }).with_columns(_ts("in_dttm"), _ts("out_dttm")).write_parquet(d / "clif_adt.parquet")
    # Every other SOFA input is present and normal (scores 0), so only platelets move.
    labs = [("platelet_count", 200.0), ("creatinine", 0.8),
            ("bilirubin_total", 0.5), ("po2_arterial", 95.0)]
    pl.DataFrame({
        "hospitalization_id": [H1] * len(labs) + [H0],
        "lab_result_dttm": [day1] * len(labs) + [iso(h0_lab)],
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
    dx = dx or []
    pl.DataFrame({   # no rows by default: Charlson is null, not an error
        "hospitalization_id": [h for h, _ in dx], "diagnosis_code": [c for _, c in dx],
        "diagnosis_code_format": ["ICD10CM"] * len(dx), "diagnosis_primary": [1] * len(dx),
        "poa_present": [1] * len(dx),
    }, schema={"hospitalization_id": pl.Utf8, "diagnosis_code": pl.Utf8,
               "diagnosis_code_format": pl.Utf8, "diagnosis_primary": pl.Int64,
               "poa_present": pl.Int64}).write_parquet(d / "clif_hospital_diagnosis.parquet")
    # The frozen stitch index: H0 and H1 are one encounter.
    pl.DataFrame({"hospitalization_id": [H0, H1], JOIN_ID: [E, E],
                  "patient_id": ["P1", "P1"]}).write_parquet(snap / "encounter_index.parquet")
    return {"data_directory": str(d), "filetype": "parquet", "timezone": tz,
            "site": "test", "snapshot_path": str(snap)}


@pytest.fixture
def clif_cfg(tmp_path):
    return write_corpus(tmp_path)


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


def test_sofa_survives_a_specimen_column_stored_as_null_type(clif_cfg):
    """An all-empty lab_specimen_category can be stored with parquet type null
    (the synthetic MIMIC demo is). clifpy lowercases it uncast; FLAIR casts it to
    text first, so SOFA is still scored."""
    path = pathlib.Path(clif_cfg["data_directory"]) / "clif_labs.parquet"
    labs = pl.read_parquet(path)
    labs.with_columns(pl.lit(None).alias("lab_specimen_category")).write_parquet(path)
    assert pl.read_parquet_schema(path)["lab_specimen_category"] == pl.Null
    scores, warnings = t1.load_or_build_cohort_scores(clif_cfg, [H1])
    assert warnings == []
    assert scores.row(0, named=True)["sofa_max"] == 4.0


def test_specimen_compat_is_scoped():
    from clifpy.utils import sofa_polars
    before = sofa_polars.normalize_bilirubin_polars
    with t1._specimen_as_text_compat():
        assert sofa_polars.normalize_bilirubin_polars is not before
    assert sofa_polars.normalize_bilirubin_polars is before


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

def _site_base(n_female: int, n_male: int) -> pl.DataFrame:
    """One member per encounter, plus a later second member on encounter e0."""
    n = n_female + n_male
    rows = [(f"h{i}", f"e{i}", f"2024-01-{i % 28 + 1:02d}", 50 + i % 20,
             "Female" if i < n_female else "Male", float(i % 5), float(i % 7), float(i % 3))
            for i in range(n)]
    rows.append(("h0b", "e0", "2024-03-01", 99, "Female", 0.0, 0.0, 0.0))
    return pl.DataFrame(rows, orient="row", schema=[
        "hospitalization_id", JOIN_ID, "admission_dttm", "age_at_admission",
        "sex_category", "sofa_admission", "sofa_max", "charlson_score"]).with_columns(
        pl.col("admission_dttm").str.to_date(), pl.lit("Asian").alias("race_category"),
        pl.lit("Non-Hispanic").alias("ethnicity_category"))


# F1: the site block carries Table 2 / S6 fields only, so it cannot be differenced
# against the task tables to recover a suppressed category.
def test_site_cohort_publishes_only_table2_fields():
    block = t1.build_site_cohort(_site_base(n_female=12, n_male=18))
    assert set(block) == {"n_icu_encounters", "continuous", "female_pct", "definition"}
    assert block["n_icu_encounters"] == 30            # e0's second member counted once
    assert set(block["continuous"]) == {"age_at_admission", "sofa_admission",
                                        "sofa_max", "charlson_score"}
    for stats in block["continuous"].values():
        assert set(stats) == {"median", "q25", "q75", "n_missing"}   # no mean/sd/min/max
    assert block["female_pct"] == 40.0
    assert block["continuous"]["age_at_admission"]["median"] < 99   # admitting member


def test_site_cohort_withholds_female_pct_when_either_sex_is_small():
    assert t1.build_site_cohort(_site_base(n_female=5, n_male=40))["female_pct"] is None
    assert t1.build_site_cohort(_site_base(n_female=40, n_male=5))["female_pct"] is None


# F6: labels written in another case still count as the mCIDE category.
def test_female_pct_ignores_case_and_spaces():
    base = _site_base(n_female=12, n_male=18).with_columns(
        pl.when(pl.col("sex_category") == "Female").then(pl.lit(" FEMALE "))
        .otherwise(pl.lit("male")).alias("sex_category"))
    assert t1.build_site_cohort(base)["female_pct"] == 40.0


def test_categorical_counts_merge_case_variants_under_the_mcide_name():
    df = pl.DataFrame({"sex_category": ["Female"] * 6 + ["female"] * 6 + ["MALE"] * 12})
    assert t1._categorical_stats(df, "sex_category") == {"Female": 12, "Male": 12}


# F7: a true zero is not a small cell.
def test_site_cohort_true_zero_is_zero():
    empty = _site_base(n_female=1, n_male=0).clear()
    assert t1.build_site_cohort(empty)["n_icu_encounters"] == 0


# F2: when the statistics are withheld, n_missing must not give the count away.
def test_n_missing_is_withheld_when_few_values_are_present():
    few = t1._continuous_stats(pl.DataFrame({"v": [1.0] * 5 + [None] * 495}), "v")
    assert few["median"] is None and few["n_missing"] is None
    none = t1._continuous_stats(pl.DataFrame({"v": [None] * 50}, schema={"v": pl.Float64}), "v")
    assert none["n_missing"] == 50                    # nothing present: nothing to hide
    many = t1._continuous_stats(pl.DataFrame({"v": [1.0] * 20 + [None] * 3}), "v")
    assert many["n_missing"] == "<10" and many["median"] == 1.0


# F3: Charlson pools diagnoses across the stitched encounter, like SOFA.
def test_charlson_is_scored_per_stitched_encounter(tmp_path):
    cfg = write_corpus(tmp_path, dx=[(H1, "I50.9"), (H1, "E11.9")])   # codes only on H1
    scores, warnings = t1.load_or_build_cohort_scores(cfg, [H0, H1])
    assert warnings == []
    by_id = {r["hospitalization_id"]: r for r in scores.iter_rows(named=True)}
    assert by_id[H1]["charlson_score"] > 0
    assert by_id[H0]["charlson_score"] == by_id[H1]["charlson_score"]


# F4: a 24 h window ending inside the spring-forward hour must not lose the score.
def test_admission_sofa_survives_spring_forward(tmp_path):
    # ICU in 02:30 CST 9 Mar 2024; +24 h = 02:30 10 Mar, which does not exist in Chicago.
    cfg = write_corpus(tmp_path, day="2024-03-09", icu_in="08:30", tz="America/Chicago")
    scores, warnings = t1.load_or_build_cohort_scores(cfg, [H1])
    assert warnings == []
    assert scores.row(0, named=True)["sofa_admission"] == 0.0


# F5: the preflight names every missing SOFA input, before a site runs.
def test_sofa_preflight_passes_on_a_complete_corpus(clif_cfg):
    assert t1.sofa_preflight(clif_cfg) == {"ok": True, "missing_tables": [],
                                           "missing_categories": []}


def test_sofa_preflight_names_missing_tables_and_categories(clif_cfg):
    d = pathlib.Path(clif_cfg["data_directory"])
    (d / "clif_patient_assessments.parquet").unlink()
    v = pl.read_parquet(d / "clif_vitals.parquet")
    v.filter(pl.col("vital_category") != "spo2").write_parquet(d / "clif_vitals.parquet")
    got = t1.sofa_preflight(clif_cfg)
    assert got["ok"] is False
    assert got["missing_tables"] == ["patient_assessments"]
    assert "vitals.spo2" in got["missing_categories"]


def test_site_cohort_does_not_touch_the_task_flow_diagram(clif_cfg):
    strobe.reset()
    strobe.record(pl.DataFrame({"hospitalization_id": ["x"]}), "task step")
    before = strobe.steps(suppressed=False)
    block, warnings = t1.site_cohort_summary(clif_cfg)
    assert strobe.steps(suppressed=False) == before
    assert warnings == []
    assert block["n_icu_encounters"] == "<10"   # one encounter, suppressed
    assert block["definition"]["sofa_admission"].startswith("worst value")


def test_check_sofa_cli_exit_code(clif_cfg, tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from flair_benchmark import cli

    monkeypatch.setattr("flair_benchmark.cohort.clif.read_flair_config", lambda _p: clif_cfg)
    ok = CliRunner().invoke(cli.app, ["check-sofa", "--flair-config", "x.yaml"])
    assert ok.exit_code == 0 and "all present" in ok.output
    (pathlib.Path(clif_cfg["data_directory"]) / "clif_labs.parquet").unlink()
    bad = CliRunner().invoke(cli.app, ["check-sofa", "--flair-config", "x.yaml"])
    assert bad.exit_code == 1 and "clif_labs" in bad.output


# Q6: one suppressed category is recoverable from the published total by
# subtraction, so the next-smallest is masked with it (as suppress_confusion does).
def _cat(counts: dict) -> pl.DataFrame:
    return pl.DataFrame({"race_category": [k for k, n in counts.items() for _ in range(n)]})


def test_a_lone_suppressed_category_takes_the_next_smallest_with_it():
    got = t1._categorical_stats(_cat({"White": 80, "Black": 25, "Asian": 12, "Other": 6}),
                                "race_category")
    assert got == {"White": 80, "Black": 25, "Asian": "<10", "Other": "<10"}


def test_two_suppressed_categories_need_no_second_step():
    got = t1._categorical_stats(_cat({"White": 80, "Asian": 4, "Other": 6}), "race_category")
    assert got == {"White": 80, "Asian": "<10", "Other": "<10"}


def test_nothing_suppressed_publishes_every_count():
    got = t1._categorical_stats(_cat({"White": 80, "Black": 25}), "race_category")
    assert got == {"White": 80, "Black": 25}


def test_a_single_category_that_is_small_stays_suppressed_alone():
    assert t1._categorical_stats(_cat({"Other": 6}), "race_category") == {"Other": "<10"}


# Q1 / Q2: the release the paper reports.
def test_mortality_threshold_is_the_one_sites_have_run():
    from flair_benchmark.tasks import icu_daily_mortality
    assert icu_daily_mortality.META["clinical_threshold"] == 0.50


def test_release_version_is_0_0_1():
    from flair_benchmark import __version__
    assert __version__ == "0.0.1"
