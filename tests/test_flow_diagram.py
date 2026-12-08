"""Cohort flow diagram: recorded steps -> table1 -> figure (SVG/PNG/PDF).

The diagram is drawn only from what build() recorded, so it can never disagree
with the code. These tests build a small cohort through the public strobe API,
assemble table1 the way `flair load-task` does, and read the SVG text.
"""

from __future__ import annotations

import polars as pl
import pytest

from flair_benchmark.cohort import strobe
from flair_benchmark.report._viz import flow_svg, render_strobe_pngs


def _encounters(n: int, *, prefix: str = "e", patients: int | None = None) -> pl.DataFrame:
    patients = patients or n
    return pl.DataFrame({
        "hospitalization_join_id": [f"{prefix}{i}" for i in range(n)],
        "patient_id": [f"p{i % patients}" for i in range(n)],
    })


@pytest.fixture
def table1():
    strobe.reset()
    hosp = pl.DataFrame({"hospitalization_id": [f"h{i}" for i in range(400)],
                         "patient_id": [f"p{i % 300}" for i in range(400)]})
    strobe.record(hosp, "All hospital admissions", box="All hospitalizations")
    strobe.record(hosp.head(200), "Admitted to an ICU", reason="No ICU stay",
                  box="Hospitalizations with an ICU stay")
    strobe.record(hosp.head(200), "Adults", reason="Age < 18")            # 0 excluded
    strobe.record(hosp.head(180), "Length of stay over 0 days",
                  reason="Length of stay ≤ 0 days")
    enc = _encounters(170, patients=150)
    strobe.record(enc, "Admissions < 6 h apart combined", box="ICU encounters")
    strobe.record(enc.head(120), "Survived", reason="Died during the first ICU stay")
    strobe.record(enc.head(100), "Ward", reason="Transferred to step-down",
                  box="ICU survivors transferred to a ward")
    final = enc.head(100).with_columns(
        pl.Series("label", [1] * 20 + [0] * 80),
        pl.Series("split", ["train"] * 75 + ["test"] * 25),
    )
    strobe.outcome(final, "Outcome during the same hospitalization", [
        ("ICU readmission", pl.col("label") == 1),
        ("No event", pl.lit(True)),
    ])
    strobe.split_summary(final, "label", rule="patient")
    return {
        "attrition": strobe.steps(),
        "flow": strobe.flow(),
        "metadata": {"task": "icu_readmission"},
    }


def test_main_boxes_show_the_population_and_its_unit(table1):
    svg = flow_svg(table1)
    assert "All hospitalizations" in svg and "n = 400 hospitalizations" in svg
    assert "ICU encounters" in svg and "n = 170 encounters · 150 patients" in svg
    assert "ICU survivors transferred to a ward" in svg


def test_joining_admissions_is_shown_as_a_merge_not_an_exclusion(table1):
    svg = flow_svg(table1)
    assert "180 hospitalizations; 10 joined (&lt; 6 h apart)" in svg


def test_exclusions_between_two_boxes_share_one_box_with_a_total(table1):
    svg = flow_svg(table1)
    assert "Excluded (n = 70)" in svg
    assert "Died during the first ICU stay" in svg and ">50<" in svg
    assert "Transferred to step-down" in svg and ">20<" in svg


def test_criteria_that_excluded_nobody_become_a_footnote(table1):
    svg = flow_svg(table1)
    assert "Also checked, none excluded: Age &lt; 18" in svg


def test_outcome_and_split_boxes_report_events_and_patient_overlap(table1):
    svg = flow_svg(table1)
    assert "ICU readmission" in svg and "No event" in svg
    assert "Training (75%)" in svg and "Test (25%)" in svg
    assert "Split by patient: 0 patients in both arms" in svg


def test_split_summary_counts_events_and_patients_seen_in_training():
    strobe.reset()
    df = pl.DataFrame({
        "hospitalization_join_id": ["a", "b", "c", "d"],
        "patient_id": ["p1", "p2", "p1", "p3"],          # p1 in both arms
        "label": [1, 0, 0, 1],
        "split": ["train", "train", "test", "test"],
    })
    strobe.split_summary(df, "label", rule="date")
    split = strobe.flow(suppressed=False)["split"]
    assert split["rule"] == "date"
    assert split["test"] == {"n_encounters": 2, "n_patients": 2, "n_rows": 2,
                             "n_events": 1, "n_patients_also_in_train": 1}


def test_render_writes_png_svg_and_pdf(table1, tmp_path):
    names = [p.name for p in render_strobe_pngs(table1, tmp_path)]
    assert names == ["strobe.png", "strobe.svg", "strobe.pdf", "strobe_attrition.png"]


def test_title_uses_the_readable_task_name_and_site(table1):
    table1["flow"]["title"] = "ICU readmission or death after ward transfer"
    table1["flow"]["site"] = "mimic"
    svg = flow_svg(table1)
    assert "ICU readmission or death after ward transfer · mimic" in svg
    assert "icu_readmission" not in svg


def test_a_check_that_excluded_nobody_is_footnoted_above_the_box_it_defines():
    """The benchmark-window step defines the 'in the benchmark window' box. When
    it excludes nobody, the two boxes merge and the footnote belongs to the
    exclusion box ABOVE the merged box, not to the task's exclusions below it."""
    strobe.reset()
    hosp = pl.DataFrame({"hospitalization_id": [f"h{i}" for i in range(300)],
                         "patient_id": [f"p{i}" for i in range(300)]})
    strobe.record(hosp, "All hospital admissions", box="All hospitalizations")
    strobe.record(hosp.head(200), "Adults", reason="Age < 18")
    enc = _encounters(200)
    strobe.record(enc, "Combined", box="ICU encounters")
    strobe.record(enc, "Window", reason="Outside the benchmark window",
                  box="ICU encounters in the benchmark window")
    strobe.record(enc.head(150), "Survived", reason="Died during the first ICU stay",
                  box="ICU survivors")
    svg = flow_svg({"attrition": strobe.steps(), "flow": strobe.flow(),
                    "metadata": {"task": "toy"}})

    assert ">ICU encounters<" not in svg                      # merged, drawn once
    assert "ICU encounters in the benchmark window" in svg
    footnote = svg.index("Also checked, none excluded: Outside the benchmark window")
    assert svg.index("Age &lt; 18") < footnote < svg.index("ICU encounters in the benchmark")


def _labelled(n_event: int, n_total: int, n_test_events: int = 0) -> pl.DataFrame:
    n_test = n_total // 4
    label = [1] * n_event + [0] * (n_total - n_event)
    split = ["test"] * n_test + ["train"] * (n_total - n_test)
    # put n_test_events of the events in the test arm
    order = list(range(n_event - n_test_events, n_total)) + list(range(n_event - n_test_events))
    return _encounters(n_total).with_columns(
        pl.Series("label", [label[i] for i in order]), pl.Series("split", split))


def test_a_small_outcome_count_cannot_be_recovered_by_subtraction():
    """The outcome categories add up to the cohort size, which the box above
    shows. Masking one small category alone hides nothing (total minus the
    rest), so the smallest remaining category is withheld as well."""
    strobe.reset()
    df = _labelled(n_event=4, n_total=100).with_columns(
        pl.Series("died", [1] * 20 + [0] * 80))
    strobe.outcome(df, "Outcome", [
        ("Readmitted", pl.col("label") == 1),
        ("Died", pl.col("died") == 1),
        ("Neither", pl.lit(True)),
    ])
    cats = {c["label"]: c["n_encounters"] for c in strobe.outcomes()[0]["categories"]}
    assert cats == {"Readmitted": "<10", "Died": "not shown", "Neither": 76}


def test_a_small_event_count_in_one_arm_masks_the_other_arm_too():
    """Training events + test events = total events (the outcome box)."""
    strobe.reset()
    df = _labelled(n_event=40, n_total=200, n_test_events=3)
    strobe.split_summary(df, "label", rule="date")
    split = strobe.flow()["split"]
    assert split["test"]["n_events"] == "<10"
    assert split["train"]["n_events"] == "not shown"
    assert split["train"]["n_encounters"] == 150       # other counts unaffected
