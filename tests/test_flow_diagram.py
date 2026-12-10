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


def _box(table1, kind, first_label):
    """The rows (count, label, level) of the box whose first row has this label."""
    from flair_benchmark.report._viz import _flow_blocks
    for b in _flow_blocks(table1):
        rows = b["rows"] if "rows" in b else None
        if b["kind"] == kind and rows and rows[0][1].startswith(first_label):
            return rows
    raise AssertionError(f"no {kind} box starting {first_label!r}")


def test_main_boxes_put_the_count_first_then_the_patients(table1):
    """Journal style: "170 ICU encounters", with patients as a sub-count."""
    assert _box(table1, "main", "All hospitalizations") == [
        (400, "All hospitalizations", 0), (300, "Patients", 1)]
    rows = _box(table1, "main", "ICU encounters")
    assert rows[0] == (170, "ICU encounters", 0)
    assert (150, "Patients", 1) in rows
    svg = flow_svg(table1)
    assert ">170<" in svg and ">ICU encounters<" in svg
    assert "n = " not in svg


def test_joining_admissions_is_a_sub_count_of_the_encounter_box_not_an_exclusion(table1):
    rows = _box(table1, "main", "ICU encounters")
    assert (180, "Hospitalizations, combined if under 6 h apart", 1) in rows


def test_exclusions_between_two_boxes_share_one_box_with_a_total(table1):
    from flair_benchmark.report._viz import _flow_blocks
    third = [b for b in _flow_blocks(table1) if b["kind"] == "exclude"][2]
    assert third["rows"] == [
        (70, "Excluded", 0),
        (50, "Died during the first ICU stay", 1),
        (20, "Transferred to step-down", 1)]


def test_a_single_reason_is_printed_on_one_row(table1):
    from flair_benchmark.report._viz import _flow_blocks
    first = next(b for b in _flow_blocks(table1) if b["kind"] == "exclude")
    assert first["rows"] == [(200, "Excluded (no ICU stay)", 0)]


def test_criteria_that_excluded_nobody_are_listed_with_a_zero(table1):
    from flair_benchmark.report._viz import _flow_blocks
    second = [b for b in _flow_blocks(table1) if b["kind"] == "exclude"][1]
    assert second["rows"] == [(20, "Excluded", 0), (0, "Age < 18", 1),
                              (20, "Length of stay ≤ 0 days", 1)]


def test_outcome_and_split_boxes_report_events_and_patient_overlap(table1):
    from flair_benchmark.report._viz import _flow_blocks
    blocks = _flow_blocks(table1)
    outcome = next(b for b in blocks if b["kind"] == "outcome")
    assert outcome["rows"] == [(None, "Outcome during the same hospitalization", 0),
                               (20, "ICU readmission (20.0%)", 1),
                               (80, "No event (80.0%)", 1)]
    train, test = next(b for b in blocks if b["kind"] == "split")["arms"]
    assert train[0] == (75, "Training set (75% of patients, at random)", 0)
    assert test[0] == (25, "Test set (25% of patients)", 0)
    assert test[-1] == (0, "Patients also in the training set", 1)


def test_a_date_split_says_so_on_the_training_and_test_boxes(table1):
    """The split rule differs by site, and the boxes must say which one was
    used: 75% of patients at random (MIMIC) or the earliest 75% of encounters."""
    from flair_benchmark.report._viz import _flow_blocks
    table1["flow"]["split"]["rule"] = "date"
    train, test = next(b for b in _flow_blocks(table1) if b["kind"] == "split")["arms"]
    assert train[0] == (75, "Training set (earliest 75% of encounters)", 0)
    assert test[0] == (25, "Test set (latest 25% of encounters)", 0)


def test_the_drawing_has_no_semicolons_bullets_or_colour(table1):
    """House rule for the diagram text, and the journal look: grey boxes only."""
    import html
    import re
    table1["flow"]["notes"] = ["Code status was recorded for 10 of 20 encounters."]
    svg = flow_svg(table1)
    words = html.unescape(" ".join(re.findall(r">([^<>]+)</text>", svg)))
    assert words and ";" not in words and "•" not in words and "·" not in words
    assert "#c8001f" not in svg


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
    assert "ICU readmission or death after ward transfer, MIMIC" in svg
    assert "icu_readmission" not in svg


@pytest.mark.parametrize("site, shown", [
    ("mimic", "MIMIC"), ("ucmc", "UCMC"),          # short site codes are acronyms
    ("synthetic", "Synthetic"),                     # a word, not a code
    ("Rush University", "Rush University"),         # written out: left as it is
])
def test_title_writes_the_site_name_as_a_reader_expects(table1, site, shown):
    table1["flow"]["title"] = "ICU readmission or death after ward transfer"
    table1["flow"]["site"] = site
    assert f"ICU readmission or death after ward transfer, {shown}<" in flow_svg(table1)


def test_a_check_that_excluded_nobody_is_listed_above_the_box_it_defines():
    """The benchmark-window step defines the 'in the benchmark window' box. When
    it excludes nobody, the two boxes merge and its zero row belongs to the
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
    zero_row = svg.index("Outside the benchmark window")
    assert svg.index("Age &lt; 18") < zero_row < svg.index("ICU encounters in the benchmark")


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
