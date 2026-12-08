"""
ICU Daily LTACH Discharge (binary, one-per-window at 07:00 local).

Clinical question:
  Given everything we know about this ICU patient up to today's 07:00 rounds,
  will the eventual disposition of this encounter be transfer to a
  Long-Term Acute Care Hospital (LTACH)?

Cohort (unconditional all-comers ICU, stitched-encounter grain):
  All adult stitched encounters with at least one ICU ADT record. NO filter
  on discharge_category. The cohort is identical to Task 1.

Label (label_ltach):
  1 iff the encounter's FINAL discharge_category is the CLIF 2.1 mCIDE value
    "Long Term Care Hospital (LTACH)" (compared lowercased and stripped)
  0 otherwise — including Expired, Hospice, Home, SNF, Rehab, AMA, Other,
  Still Admitted, and null. Null and Still Admitted are intentionally
  retained as negatives. T1 and T2 are NOT a partition: a Home discharge
  is 0 in both; an Expired discharge is 1 in T1 and 0 in T2.

Row shape (one-per-window):
  prediction_dttm = 07:00 on day-of-admission + 1, +2, +3, ... while the
  timestamp is < min(coalesce(first_icu_end_time, discharge_dttm),
  discharge_dttm, death_dttm). Predictions occur only during the encounter's
  first ICU stay. The label is the eventual encounter outcome and is constant
  across all rows for a given hospitalization_join_id.

Pipeline (see flair_benchmark/cohort/encounter.py):
  1. build_icu_encounter_cohort() — one row per 07:00 day of each stitched
     encounter's first ICU stay, carrying the encounter's final
     discharge_category. First ICU stay comes from compute_readmission_timing,
     which merges consecutive ICU rows and returns through only Procedural,
     Radiology, or Dialysis locations; pred_stop is a true earliest-of with a
     discharge fallback for a null/terminal ICU end.
  2. Broadcast label from the encounter's final discharge_category
     (null-safe — null and Still Admitted become 0)
  3. assign_split() per encounter block by prediction_dttm
     (prediction_dttm is the prediction time: data at or before it is usable, nothing after)

Timezone note:
  clifpy returns tz-aware datetimes typed to cfg["timezone"]; flair_benchmark.cohort.clif
  strips tz info via pd_to_pl, leaving naive datetimes whose wall-clock values are
  already local to the site. The literal "07:00" anchor IS local hospital time.
"""

from __future__ import annotations

import polars as pl

from flair_benchmark.cohort.clif import read_flair_config
from flair_benchmark.cohort.encounter import FLOW as ENCOUNTER_FLOW
from flair_benchmark.cohort.encounter import build_icu_encounter_cohort
from flair_benchmark.cohort.stitch import assign_split, split_rule
from flair_benchmark.cohort.strobe import outcome, split_summary
from flair_benchmark.tasks._finalize import finalize_cohort
from flair_benchmark.tasks.icu_daily_mortality import DEATH_OR_HOSPICE

META = {
    "name": "icu_daily_ltach",
    "flow_title": "Daily prediction of discharge to long-term acute care (LTAC)",   # title of the cohort flow diagram
    "display_name": "ICU Daily LTACH Discharge (7AM, binary)",
    "task_class": "outcome",
    "temporal_pattern": "continuous",
    "prediction_unit": "one-per-window",
    "task_type": "binary",
    # Clinical policy — this task owns it; value-validated in tasks/__init__.py.
    "clinical_threshold": 0.5,
    "clinical_action": "LTAC transfer planning",
    "clinical_direction": "above",
    "report_mode": "continuous",
    "landmark_horizon": 30,
    "dca_axis": {"event": "LTACH discharge",
                 "action": "LTAC transfer planning"},
    "label_column": "label_ltach",
    "positive_class": "ltach_discharge",
    "input_window_hours": None,
    "prediction_window": None,
    "window_unit": "day",  # window_number increments one row per local-07:00 day
    "cohort_description": (
        "All adult ICU stitched encounters (age >= 18, valid admission/discharge "
        "times, >= 1 ICU ADT record). NO discharge_category filter — every "
        "retained encounter contributes rows. One row per local-07:00 timestamp "
        "during the encounter's first ICU stay, starting the calendar day after "
        "first ICU admission. The encounter's final discharge_category null or "
        "'Still Admitted' is kept and yields label-0."
    ),
    "inclusion_criteria": [
        "age_at_admission >= 18",
        "valid admission_dttm and discharge_dttm",
        "at least one ICU ADT record (first_icu_start_time present)",
        "first ICU stay long enough to contain >= one 07:00 grid point after admission day",
    ],
    "exclusion_criteria": [
        "age_at_admission < 18",
        "missing admission_dttm or discharge_dttm",
        "no ICU ADT record",
        "first ICU stay too short for any 07:00 grid point",
    ],
    "evaluation_metrics": [
        "auroc", "auprc", "accuracy", "precision",
        "recall", "f1", "specificity", "npv",
    ],
}

# The CLIF 2.1 mCIDE hospitalization.discharge_category value that is the outcome.
# (CLIF spells it LTACH; prose in the paper and diagrams says LTAC.)
LTAC_DISCHARGE = "Long Term Care Hospital (LTACH)"

OUTPUT_COLS = [
    "hospitalization_id", "hospitalization_join_id", "prediction_dttm",
    # End of the stay's prediction window (first ICU stay end / discharge /
    # death). EVALUATION ONLY — it is future information relative to every
    # row's prediction_dttm and must never be used as a feature. The report uses
    # it for the peak-score lead time (report/hospitalization_level.py).
    "window_end_dttm",
    META["label_column"], "split",
    "age_at_admission", "sex_category", "race_category", "ethnicity_category",
]


def build(flair_config: str) -> pl.DataFrame:
    cfg = read_flair_config(flair_config)

    df = build_icu_encounter_cohort(cfg)

    disp = pl.col("discharge_category").str.to_lowercase().str.strip_chars()
    df = df.with_columns(
        (disp == LTAC_DISCHARGE.lower())
            .fill_null(False)
            .cast(pl.Int32)
            .alias(META["label_column"])
    )

    outcome(df, ENCOUNTER_FLOW["outcomes"], [
        ("Discharged to a long-term acute care (LTAC) hospital",
         pl.col(META["label_column"]) == 1),
        ("Died in hospital or discharged to hospice",
         disp.is_in([v.lower() for v in DEATH_OR_HOSPICE])),
        ("Discharged alive, other destination", pl.lit(True)),
    ])

    df = assign_split(df, cfg["site"], admission_col="prediction_dttm").pipe(
        split_summary, META["label_column"], rule=split_rule(cfg["site"]))
    return finalize_cohort(df, OUTPUT_COLS, META)
