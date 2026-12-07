"""
Unplanned ICU Readmission (binary, one-per-stay).

Clinical question:
  At the end of a patient's first ICU stay, will this patient have an UNPLANNED
  ICU readmission later in the SAME stitched encounter?

Definition (unplanned ICU readmission):
  Working only from the CLIF ADT location history, locations are collapsed to
  coarse buckets (cohort/events.py). ICU -> Procedural/Radiology/Dialysis -> ICU
  trips are merged into one ICU stay. The first merged ICU group is the index
  stay, and prediction_dttm is its end. The label is 1 when, after the index
  stay, the patient reaches a Ward and later returns to an ICU — any other ADT
  locations may sit between the Ward and that ICU.

Cohort exclusions (each recorded as a STROBE step):
  1. No ICU stay — dropped by the inner join.
  2. Death during the index ICU stay.
  3. No ADT data after the index ICU stay (discharged or no data after the
     index ICU discharge).
  4. Short index ICU stay (< MIN_ICU_STAY_HOURS).
  5. Planned ICU return: the next ICU stay comes before any Ward
     (ICU -> stepdown/ER/other non-Ward -> ICU).
  6. In-hospital death after the index ICU stay without a readmission before it.

Row shape (one-per-stay):
  Exactly one row per surviving stitched encounter. prediction_dttm is the
  prediction time and the data boundary: data at or before it may be used,
  nothing after it may be read.

Pipeline:
  1. base_icu_cohort()             — adult ICU cohort + ADT (see cohort/clif.py)
  2. compute_readmission_timing()  — index ICU stay, readmission, flags
  3. apply the six exclusions
  4. label = 1 iff second_icu_start_time is not null
  5. prediction_dttm = first_icu_end_time
  6. assign_split() keyed on prediction_dttm
"""

from __future__ import annotations

import polars as pl

from flair_benchmark.cohort.clif import base_icu_cohort, read_flair_config
from flair_benchmark.cohort.encounter import as_encounter_keyed, encounter_attributes
from flair_benchmark.cohort.events import compute_readmission_timing
from flair_benchmark.cohort.stitch import assign_split
from flair_benchmark.cohort.strobe import record
from flair_benchmark.tasks._finalize import finalize_cohort

MIN_ICU_STAY_HOURS = 24

META = {
    "name": "icu_readmission",
    "display_name": "Unplanned ICU Readmission (one-per-stay, binary)",
    "task_class": "outcome",
    "temporal_pattern": "episode",
    "prediction_unit": "one-per-stay",
    "task_type": "binary",
    # Clinical policy — this task owns it; value-validated in tasks/__init__.py.
    "clinical_threshold": 0.2,
    "clinical_action": "keep in ICU",
    "clinical_direction": "above",
    "report_mode": "episodic",
    "dca_axis": {"event": "unplanned ICU readmission",
                 "action": "keep in ICU"},
    "label_column": "label_icu_readmission",
    "positive_class": "readmitted",
    "input_window_hours": None,
    "prediction_window": None,
    "cohort_description": (
        "Adults (age >= 18) with a first ICU stay, predicted at the end of the "
        "first ICU stay. Unplanned ICU readmission = a later ICU stay with at "
        "least one Ward location in between. ICU->procedure/radiology/dialysis->ICU "
        "trips are merged into one stay. Excludes death during the first ICU stay, "
        "no ADT data after the first ICU stay, first ICU stay < 24h, planned ICU "
        "returns (ICU->non-ward->ICU), and in-hospital death after the first ICU "
        "stay without a readmission."
    ),
    "inclusion_criteria": [
        "age_at_admission >= 18",
        "valid admission_dttm and discharge_dttm",
        "at least one ICU ADT record (first ICU stay defined)",
        "first ICU stay >= 24 hours",
    ],
    "exclusion_criteria": [
        "no ICU ADT record",
        "death during the first ICU stay",
        "no ADT data after the first ICU stay (discharged from the first ICU stay)",
        "first ICU stay < 24 hours",
        "planned ICU return (next ICU stay before any Ward)",
        "in-hospital death after the first ICU stay without a prior readmission",
    ],
    "evaluation_metrics": ["auroc", "auprc", "accuracy", "precision", "recall",
                           "f1", "specificity", "npv"],
}

OUTPUT_COLS = [
    "hospitalization_id", "hospitalization_join_id", "prediction_dttm",
    META["label_column"], "split",
    "age_at_admission", "sex_category", "race_category", "ethnicity_category",
]


def build(flair_config: str) -> pl.DataFrame:
    cfg = read_flair_config(flair_config)
    cohort, adt = base_icu_cohort(cfg)

    # Encounter grain: run the readmission timing across the WHOLE stitched
    # encounter (a 2nd ICU stay in a later member hospitalization is a
    # readmission of the same encounter, not a separate stay).
    timing = (
        compute_readmission_timing(as_encounter_keyed(adt), require_ward_return=True)
        .rename({"hospitalization_id": "hospitalization_join_id"})
    )

    # Exclusion 1: no ICU stay (inner join drops encounters without one).
    # encounter_attributes supplies patient-level death + final discharge.
    cohort = encounter_attributes(cfg, cohort).join(
        timing, on="hospitalization_join_id", how="inner"
    ).pipe(record, "First ICU stay (procedure/radiology/dialysis trips merged)")

    died = pl.col("death_dttm").is_not_null()

    # Exclusion 2: death during the index ICU stay.
    cohort = cohort.filter(
        ~(died
          & (pl.col("death_dttm") >= pl.col("first_icu_start_time"))
          & (pl.col("death_dttm") <= pl.col("first_icu_end_time")))
    ).pipe(record, "Survived the first ICU stay")

    # Exclusion 3: nothing after the index ICU stay (no chance to readmit).
    cohort = cohort.filter(pl.col("has_post_index_adt")).pipe(
        record, "Moved to another unit after ICU (not discharged from ICU)")

    # Exclusion 4: short index ICU stay.
    cohort = cohort.filter(
        (pl.col("first_icu_end_time") - pl.col("first_icu_start_time"))
        >= pl.duration(hours=MIN_ICU_STAY_HOURS)
    ).pipe(record, f"First ICU stay ≥ {MIN_ICU_STAY_HOURS} hours")

    # Exclusion 5: planned ICU return (next ICU before any Ward).
    cohort = cohort.filter(~pl.col("has_planned_return")).pipe(
        record, "No planned ICU return (back to ICU with no ward stay)")

    # Exclusion 6: in-hospital death after the index ICU stay, before any
    # readmission. A readmitted patient who dies later is kept (label 1).
    cohort = cohort.filter(
        ~(died
          & (pl.col("death_dttm") > pl.col("first_icu_end_time"))
          & (pl.col("discharge_dttm").is_null()
             | (pl.col("death_dttm") <= pl.col("discharge_dttm")))
          & (pl.col("second_icu_start_time").is_null()
             | (pl.col("death_dttm") < pl.col("second_icu_start_time"))))
    ).pipe(record, "No in-hospital death after ICU before any readmission")

    df = cohort.with_columns([
        pl.col("second_icu_start_time").is_not_null().cast(pl.Int32)
            .alias(META["label_column"]),
        pl.col("first_icu_end_time").alias("prediction_dttm"),
    ])

    df = assign_split(df, cfg["site"], admission_col="prediction_dttm").pipe(
        record, "Final cohort (75% train / 25% test)")
    return finalize_cohort(df, OUTPUT_COLS, META)
