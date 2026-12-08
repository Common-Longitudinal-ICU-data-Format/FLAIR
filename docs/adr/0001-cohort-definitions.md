# ADR 0001: Cohort, outcome and split definitions for the four FLAIR tasks

Status: accepted (2026-12-07). One decision still open, listed at the end.
Terms are defined in [GLOSSARY.md](../../GLOSSARY.md).

## The rule every decision follows

A cohort or outcome rule may use only what a clinician knows **at the prediction
time**, or else it must be part of the outcome. A rule that removes patients
because of something that happens *after* the prediction is leakage: the model
is then evaluated on a population that cannot be identified when it would run.

## 1. ICU readmission (`icu_readmission`)

| | Decision | Why |
|---|---|---|
| Who is eligible | ICU survivors whose **first destination after the ICU is a regular ward** (procedure or imaging trips are skipped). Step-down, ED and other units are excluded. | The task supports one decision: is this patient safe to move to a ward? Step-down is a different level of care with its own monitoring. |
| Minimum ICU stay | ≥ 24 h | Unchanged. |
| Primary outcome | **ICU readmission or in-hospital death**, any time later in the same hospitalization (`label_icu_readmission_or_death`) | Window follows Rojas 2018 (Ann Am Thorac Soc). A ward death is the same failure, deterioration on the ward, in a patient who was not brought back. Excluding ward deaths needs post-prediction information. |
| Secondary outcome | ICU readmission alone (`label_icu_readmission`) | Comparability with prior work. |
| What counts as a readmission | Any ICU return after reaching the ward, including ward → step-down → ICU and ward → ED → ICU. | The patient deteriorated after the ward transfer. |
| Comfort care | Excluded if the latest code status **in this encounter, at or before ICU discharge**, is comfort care / allow natural death (AND). DNR and DNI stay in. Missing code status counts as full code. Two orders at the same timestamp: comfort care wins. | Known at the prediction time. A comfort-care ward death is an expected death, not a failure. |
| Prediction time | First ICU discharge. | Unchanged. |

The old "planned ICU return" and "died after ICU without readmission" exclusions
are gone. The first was replaced by ward-only eligibility. The second was leakage.

## 2. Extubation failure (`extubation_failure_24h`)

| | Decision | Why |
|---|---|---|
| Window | **24 h** primary; 48 h and 72 h only as secondary analyses. | 24 h failures are mostly airway and readiness failures, the ones the extubation decision can prevent. In Tanaka 2023 (Crit Care), 56% of reintubations happened in the first 24 h and 23% at 24–48 h. The paper reports that rescue NIV and high-flow use can delay reintubation past 24 h. |
| Outcome | **Reintubation or death within 24 h.** | A death without reintubation is usually a DNI patient who failed. The old rule dropped these deaths, which used post-prediction information. |
| Comfort care | A comfort-care extubation is excluded: AND in effect at the **prediction time** (5 min before the extubation). An order charted in the last 5 minutes does not exclude. DNR/DNI stay in. Missing = full code. | Only what is known when the model is asked may decide eligibility. |
| Window edges | A death stamped at the extubation minute is inside the window (a failure). | Otherwise it would be dropped as "not observable". |
| Fukuchi-style palliative proxy | Sensitivity analysis only. | Proxies guess intent from later events. |
| Lead / minimum IMV | 5 min before extubation; first IMV ≥ 6 h. | Unchanged. |
| Unobservable outcomes | Discharged alive < 24 h after extubation and not reintubated: excluded. | The outcome is unknown, not negative. |

## 3. Daily tasks (`icu_daily_mortality`, `icu_daily_ltach`)

Prediction rows are every 07:00 during the first ICU stay (unchanged). The
diagram now splits encounters that never reach a 07:00 prediction into **died
before the first prediction** and **left the ICU alive before it**: readers need
both numbers to judge who the model never scores. The outcome box shows died /
hospice / other for mortality, and LTAC / died or hospice / other for LTAC.

## 4. Train / test split

| Site | Split | Why |
|---|---|---|
| MIMIC | **Random, by patient** (sha256 of `patient_id`). No patient is in both arms. A cohort with a missing or blank `patient_id` stops the build; there is no fallback to the encounter. | MIMIC dates are shifted, so the split is random, and a random split by encounter lets the model train on a patient's later admission and be tested on an earlier one (Saeb 2017, GigaScience). |
| Other sites | Temporal 75/25, by encounter. | A returning patient's training encounter is in the past, as in deployment. The diagram reports how many test patients also appear in training; a sensitivity analysis drops them. |

**MIMIC results produced before this change must be re-run.**

## 5. The point-in-time guard

`flair_benchmark/features/point_in_time.py` is the one function every
featurizer must use. `point_in_time(events, cohort)` gives each prediction row the
events at or before its own `prediction_dttm`, and refuses a repeated or blank
`prediction_id`. `model_inputs(cohort)` removes every column that encodes the
outcome (`label_*`, `split`, discharge and death fields, `window_end_dttm`,
`hours_to_event`, `extubation_dttm`) and the identifiers a model could memorise
(`patient_id`, `hospitalization_id`). The future-scramble test in
`tests/test_point_in_time.py` proves that rewriting the future never changes a
row's input.

**Known gap.** The guard holds only for code that calls it. `flair fe-meds` still
writes an encounter-level event table (cut at the encounter's last prediction
time), and nothing in this repo stops a team from reading it directly. Closing
this needs the benchmark to produce the model inputs itself; until then, each
submission's featurizer is reviewed for a call to `point_in_time`.

## 6. The cohort flow diagram is generated by code

Each `strobe.record(...)` call carries its diagram wording (`reason` for an
exclusion line, `box` for a main box), kept in each task's `FLOW` dict.
`strobe.outcome(...)` and `strobe.split_summary(...)` record the outcome and
training/test boxes. `flair load-task` writes them to `table1.json` and renders
`strobe.png`, `strobe.svg` and `strobe.pdf`. Layout rules:

- Main boxes: encounters and patients; the last box adds prediction rows (ICU-days).
- Exclusion lines: encounters only (patients are not additive across boxes).
- A criterion that excluded nobody becomes a footnote, never an empty box.
- Joining admissions < 6 h apart is shown as a merge, not an exclusion.
- Counts below 10 print as `<10`. In the outcome and training/test boxes, whose
  counts add up to a published total, a second count is withheld ("not shown")
  whenever exactly one is masked, so the masked one cannot be recovered by
  subtraction.
- A footnote says how many encounters had a recorded code status, or that the
  site has no code status records (then the comfort-care exclusion was not applied).
- One diagram per site; the paper pools them in a table (TRIPOD-Cluster 10a).

## 7. CLIF 2.1 mCIDE conformance

Every category value and column the cohort code matches is a CLIF 2.1 mCIDE
value. Audited on 2026-12-07 against three sources, which agree on every list:

- the CSV files under `mCIDE/` in the CLIF GitHub repository at tag `v2.1.0`
  (identical at `v2.1.1`);
- the CLIF data dictionary 2.1.0 on clif-icu.com;
- the schema files shipped with `clifpy` 2.1.

`tests/test_clif_mcide.py` holds a copy of the GitHub lists and fails if
`clifpy`, the copy and the code disagree.

| Rule | CLIF 2.1 table.column | Value(s) matched |
|---|---|---|
| Comfort care | `code_status.code_status_category` | `AND` only. No synonyms: mapping local wording to `AND` is the site ETL's job. |
| Code status shape | `code_status` | `patient_id`, `start_dttm`, `code_status_category`. Any other shape stops the build. |
| Locations | `adt.location_category` | All 12 values mapped; `ward` is the only eligible readmission destination. |
| Death or hospice | `hospitalization.discharge_category` | `Expired`, `Hospice` |
| LTAC discharge | `hospitalization.discharge_category` | `Long Term Care Hospital (LTACH)` (exact value; the old regex is gone) |
| Ventilation | `respiratory_support.device_category`, `.tracheostomy` | `IMV`, `Trach Collar`, tracheostomy = 1 |
| Lab timing | `labs.lab_result_dttm` | Lab events are timed by the result ("when the lab results are available"), never the collection. |

**Letter case and spaces never change a cohort.** CLIF 2.1 mixes capitals
(`AND`, `IMV`), title case (`Expired`) and lower case (`icu`), and sites do not
always keep that case. Every rule compares through one function,
`norm_category()` in `cohort/clif.py` (trim, then lowercase), so `Expired`,
`expired` and ` EXPIRED ` are the same value.

**Values CLIF 2.1 does not define.** The loaders run `check_mcide()` on
`discharge_category`, `location_category`, `device_category` and
`code_status_category`:

- an unknown value (say `Deceased`) raises a warning that names it; it counts as
  "other" in every rule;
- a CLIF 3.0 name stops the build. CLIF 3.0.0 (tagged 2026-12-04) renamed most
  values to snake_case (`ltach`, `trach_collar`, `l_and_d`). Matching 2.1 names
  against a 3.0 extract would give zero LTAC discharges and no tracheostomy
  detection. This benchmark reads CLIF 2.1 until it is moved to 3.0 on purpose.

**Two places where CLIF 2.1 is not consistent with itself.** The rules stay
exact; each case is reported by a warning and a footnote on the flow diagram,
and nothing is excluded on a free-text name.

1. *Comfort measures only.* The data dictionary says a comfort-measures-only
   order maps to allow natural death (`AND`), and CLIF-MIMIC does that. The 2.1
   CSV lists "Comfort Measures Only" as an example of `Other` (CLIF 3.0 moved it
   to `and`). A site that followed the CSV keeps those patients in the cohort.
   Reported when `code_status_name` reads as comfort care and the category is
   not `AND`.
2. *T-piece.* The 2.1 CSV lists "T-Piece" as an example of `Trach Collar`. The
   extubation task reads `Trach Collar` as a tracheostomy, but a T-piece on an
   endotracheal tube is a breathing trial. CLIF-MIMIC files T-piece under
   `Other`; CLIF 3.0 gives it its own category. Reported when a `Trach Collar`
   row is named T-piece and `tracheostomy` = 0. Whether to stop reading those
   rows as a tracheostomy is an open decision.

## 8. Decisions taken on 2026-12-07 after review

- **LTAC clinical action:** "LTAC transfer planning" (`META["clinical_action"]`).
  The public website still says "perform early tracheostomy" and must be updated.
- **Patients admitted with a tracheostomy stay in the LTAC task.** No exclusion.
  They are part of the population the model is used on. Reporting them as a
  subgroup is a possible follow-up, not built here.
- **Lab features use the result time** (`lab_result_dttm`); a test pins it.
- **Stepwise counts in `table1.json` stay as they are.** The `attrition` list
  publishes the exact count after every step, so a masked `<10` exclusion can be
  recovered by subtraction. This is accepted.

## Open

- **T-piece rows filed as `Trach Collar`** (section 7): keep reading them as a
  tracheostomy, or rely on the `tracheostomy` flag for those rows.

- **The prediction-time cut is not forced on submissions** (see section 5,
  "Known gap").
