"""
ICU Readmission or In-Hospital Death after a Ward Transfer (binary, one-per-stay).

Clinical question:
  At the moment a patient leaves their first ICU stay for a ward, will this
  transfer fail — will the patient be readmitted to an ICU or die in hospital
  later in the SAME stitched encounter?

Why a composite: for the "keep in ICU" decision, a ward death is as much a
  failed transfer as a readmission. Counting ward deaths as events (instead of
  excluding them, which needs information from after the prediction) is the
  most common choice in the ICU-discharge literature (Ruppert 2023 review:
  13 of 33 studies). Readmission alone is kept as a secondary label.

Eligibility (every criterion is known at the prediction time):
  1. A first ICU stay exists. Trips to procedural, radiology or dialysis areas
     between ICU rows are merged into it.
  2. Survived the first ICU stay.
  3. Left the ICU to another hospital unit (not discharged straight home, to
     hospice or to another facility — they cannot be readmitted).
  4. First ICU stay >= MIN_ICU_STAY_HOURS (24 h).
  5. First destination after the ICU is a WARD. Step-down, ED and other units
     are not eligible: an ICU readmission is defined as a ward -> ICU transfer.
  6. Not on comfort care (allow natural death) at the transfer
     (cohort/code_status.py).

Outcome (any time after the transfer, same hospitalization):
  label_icu_readmission_or_death  1 = ICU readmission (an ICU stay after the
                                  ward, whatever sits in between) or death
                                  before hospital discharge.          PRIMARY
  label_icu_readmission           1 = ICU readmission only.           SECONDARY
  hours_to_event                  hours from prediction_dttm to the first
                                  event (null when no event), so 48 h and
                                  7-day versions can be reported.

Row shape (one-per-stay):
  One row per eligible stitched encounter. prediction_dttm = end of the first
  ICU stay (the transfer) and is the data boundary: data at or before it may be
  used, nothing after it may be read.
"""

from __future__ import annotations

import polars as pl

from flair_benchmark.cohort.clif import base_icu_cohort, read_flair_config
from flair_benchmark.cohort.code_status import (
    flag_comfort_care,
    load_code_status,
    note_code_status_coverage,
)
from flair_benchmark.cohort.encounter import as_encounter_keyed, encounter_attributes
from flair_benchmark.cohort.events import compute_readmission_timing
from flair_benchmark.cohort.stitch import assign_split, split_rule
from flair_benchmark.cohort.strobe import outcome, record, split_summary
from flair_benchmark.tasks._finalize import finalize_cohort

MIN_ICU_STAY_HOURS = 24

# Plain-language wording for the cohort flow diagram. One place, used by build().
FLOW = {
    "first_icu": "First ICU stay identified",
    "x_no_first_icu": "No first ICU stay identified",
    "x_died_in_icu": "Died during the first ICU stay",
    "x_discharged_from_icu": "Discharged from the hospital directly from the ICU",
    "x_short_icu": f"First ICU stay < {MIN_ICU_STAY_HOURS} h",
    "x_not_ward": ("Transferred to step-down or another non-ward unit "
                   "(not eligible: readmission is a ward-to-ICU transfer)"),
    "x_comfort": "Comfort care (allow natural death) at ICU discharge",
    "cohort": "ICU survivors transferred to a ward",
    "outcomes": "Outcome during the same hospitalization",
}

META = {
    "name": "icu_readmission",
    "flow_title": "ICU readmission or death after ward transfer",   # title of the cohort flow diagram
    "display_name": "ICU readmission or in-hospital death after ward transfer "
                    "(one-per-stay, binary)",
    "task_class": "outcome",
    "temporal_pattern": "episode",
    "prediction_unit": "one-per-stay",
    "task_type": "binary",
    # Clinical policy — this task owns it; value-validated in tasks/__init__.py.
    "clinical_threshold": 0.2,
    "clinical_action": "keep in ICU",
    "clinical_direction": "above",
    "report_mode": "episodic",
    "dca_axis": {"event": "ICU readmission or in-hospital death",
                 "action": "keep in ICU"},
    "label_column": "label_icu_readmission_or_death",
    "secondary_label_columns": ["label_icu_readmission"],
    "positive_class": "readmitted_or_died",
    "input_window_hours": None,
    "prediction_window": None,
    "cohort_description": (
        "Adults (age >= 18) who survived a first ICU stay of >= 24 h and were "
        "transferred from the ICU to a ward, not on comfort care at the "
        "transfer; predicted at the transfer. Outcome: ICU readmission (an ICU "
        "stay after the ward) or in-hospital death, any time later in the same "
        "hospitalization. ICU->procedure/radiology/dialysis->ICU trips are "
        "merged into one stay."
    ),
    "inclusion_criteria": [
        "age_at_admission >= 18",
        "valid admission_dttm and discharge_dttm",
        "first ICU stay >= 24 hours, survived",
        "first destination after the ICU is a ward",
    ],
    "exclusion_criteria": [
        "no ICU ADT record",
        "death during the first ICU stay",
        "discharged from the hospital directly from the ICU",
        "first ICU stay < 24 hours",
        "first destination after the ICU is step-down, ED or another non-ward unit",
        "comfort care (allow natural death) at ICU discharge",
    ],
    "evaluation_metrics": ["auroc", "auprc", "accuracy", "precision", "recall",
                           "f1", "specificity", "npv"],
}

OUTPUT_COLS = [
    "hospitalization_id", "hospitalization_join_id", "prediction_dttm",
    META["label_column"], "label_icu_readmission", "hours_to_event", "split",
    "age_at_admission", "sex_category", "race_category", "ethnicity_category",
]


def build(flair_config: str) -> pl.DataFrame:
    cfg = read_flair_config(flair_config)
    cohort, adt = base_icu_cohort(cfg)

    # Encounter grain: the whole stitched encounter's ADT history, so an ICU
    # stay in a later member hospitalization is a readmission of the same stay.
    timing = (
        compute_readmission_timing(as_encounter_keyed(adt), require_ward_return=True)
        .rename({"hospitalization_id": "hospitalization_join_id"})
    )

    cohort = encounter_attributes(cfg, cohort).join(
        timing, on="hospitalization_join_id", how="inner"
    ).pipe(record, FLOW["first_icu"], reason=FLOW["x_no_first_icu"])

    death = pl.col("death_dttm")
    icu_end = pl.col("first_icu_end_time")

    cohort = (
        cohort.filter(~(death.is_not_null()
                        & (death >= pl.col("first_icu_start_time"))
                        & (death <= icu_end)))
        .pipe(record, "Survived the first ICU stay", reason=FLOW["x_died_in_icu"])
        .filter(pl.col("has_post_index_adt"))
        .pipe(record, "Left the ICU for another hospital unit",
              reason=FLOW["x_discharged_from_icu"])
        .filter((icu_end - pl.col("first_icu_start_time"))
                >= pl.duration(hours=MIN_ICU_STAY_HOURS))
        .pipe(record, f"First ICU stay ≥ {MIN_ICU_STAY_HOURS} h",
              reason=FLOW["x_short_icu"])
        .filter(pl.col("first_destination") == "Ward")
        .pipe(record, "Transferred from the ICU to a ward", reason=FLOW["x_not_ward"])
    )

    # Comfort care in effect at the transfer (status recorded during this
    # encounter, at or before the end of the first ICU stay).
    status = load_code_status(cfg, cohort["patient_id"].cast(pl.Utf8).unique().to_list())
    cohort = (
        flag_comfort_care(cohort, status, at="first_icu_end_time", since="admission_dttm")
        .pipe(note_code_status_coverage, table_present=status.height > 0)
        .filter(~pl.col("comfort_care"))
        .pipe(record, "Not on comfort care at the transfer", reason=FLOW["x_comfort"],
              box=FLOW["cohort"])
    )

    # Outcome. In-hospital death = death after the transfer and no later than
    # the encounter's discharge (a registry death months later does not count).
    died_in_hospital = (death.is_not_null() & (death > icu_end)
                        & (death <= pl.col("discharge_dttm")))
    readmitted = pl.col("second_icu_start_time").is_not_null()
    first_event = pl.min_horizontal(
        pl.col("second_icu_start_time"),
        pl.when(died_in_hospital).then(death),
    )
    df = cohort.with_columns([
        (readmitted | died_in_hospital).cast(pl.Int32).alias(META["label_column"]),
        readmitted.cast(pl.Int32).alias("label_icu_readmission"),
        ((first_event - icu_end).dt.total_seconds() / 3600).alias("hours_to_event"),
        icu_end.alias("prediction_dttm"),
    ])

    outcome(df, FLOW["outcomes"], [
        ("ICU readmission", pl.col("label_icu_readmission") == 1),
        ("Died in hospital without ICU readmission", pl.col(META["label_column"]) == 1),
        ("Discharged alive without ICU readmission", pl.lit(True)),
    ])

    df = assign_split(df, cfg["site"], admission_col="prediction_dttm").pipe(
        split_summary, META["label_column"], rule=split_rule(cfg["site"]))
    return finalize_cohort(df, OUTPUT_COLS, META)
