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
| Window | **24 h** primary. 48 h and 72 h only as secondary analyses. | 24 h failures are mostly airway and readiness failures, the ones the extubation decision can prevent. In Tanaka 2023 (Crit Care), 56% of reintubations happened in the first 24 h and 23% at 24–48 h. The paper reports that rescue NIV and high-flow use can delay reintubation past 24 h. |
| Outcome | **Reintubation or death within 24 h.** | A death without reintubation is usually a DNI patient who failed. The old rule dropped these deaths, which used post-prediction information. |
| Comfort care | A comfort-care extubation is excluded: AND in effect at the **prediction time** (5 min before the extubation). An order charted in the last 5 minutes does not exclude. DNR/DNI stay in. Missing = full code. | Only what is known when the model is asked may decide eligibility. |
| Window edges | A death stamped at the extubation minute is inside the window (a failure). | Otherwise it would be dropped as "not observable". |
| Death recorded before the extubation | Excluded under its own reason. Fewer than 10 of 21,311 first extubations in MIMIC. | The row is a terminal extubation charted after the death, or the death time is date-only. The patient was not extubated alive. Before this rule these encounters sat under "Discharged alive within 24 h without reintubation". |
| Fukuchi-style palliative proxy | Sensitivity analysis only. | Proxies guess intent from later events. |
| Lead / minimum IMV | 5 min before extubation. First IMV ≥ 6 h. | Unchanged. |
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
| MIMIC | **Random, by patient** (sha256 of `patient_id`). No patient is in both arms. A cohort with a missing or blank `patient_id` stops the build. There is no fallback to the encounter. | MIMIC dates are shifted, so the split is random, and a random split by encounter lets the model train on a patient's later admission and be tested on an earlier one (Saeb 2017, GigaScience). |
| Other sites | Temporal 75/25, by encounter. | A returning patient's training encounter is in the past, as in deployment. The diagram reports how many test patients also appear in training, and a sensitivity analysis drops them. |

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
this needs the benchmark to produce the model inputs itself. Until then, each
submission's featurizer is reviewed for a call to `point_in_time`.

## 6. The cohort flow diagram is generated by code

Each `strobe.record(...)` call carries its diagram wording (`reason` for an
exclusion row, `box` for a main box), kept in each task's `FLOW` dict.
`strobe.outcome(...)` and `strobe.split_summary(...)` record the outcome and
training/test boxes. `flair load-task` writes them to `table1.json` and renders
`strobe.png`, `strobe.svg` and `strobe.pdf`. Layout rules:

- Style: the flow diagrams printed by medical journals (JAMA Network house
  style). The count comes first in bold, then a plain label. Grey boxes, no
  colour, no bullets, no "n =", and no semicolons in the wording (decided
  2026-12-07).
- Main boxes: encounters and patients. The last box adds ICU-days.
- Exclusion rows: encounters only (patients are not additive across boxes).
- A criterion that excluded nobody is listed with a count of 0.
- Joining admissions < 6 h apart is a sub-count of the encounter box, not an
  exclusion.
- Counts below 10 print as `<10`. In the outcome and training/test boxes, whose
  counts add up to a published total, a second count is withheld ("not shown")
  whenever exactly one is masked, so the masked one cannot be recovered by
  subtraction.
- A footnote says how many encounters had a recorded code status, or that the
  site has no code status records (then the comfort-care exclusion was not applied).
- One diagram per site. The paper pools them in a table (TRIPOD-Cluster 10a).

## 7. CLIF 2.1 mCIDE conformance

Every category value and column the cohort code matches is a CLIF 2.1 mCIDE
value. Audited on 2026-12-07 against three sources, which agree on every list:

- the CSV files under `mCIDE/` in the CLIF GitHub repository at tag `v2.1.0`
  (identical at `v2.1.1`)
- the CLIF data dictionary 2.1.0 on clif-icu.com
- the schema files shipped with `clifpy` 2.1.

`tests/test_clif_mcide.py` holds a copy of the GitHub lists and fails if
`clifpy`, the copy and the code disagree.

| Rule | CLIF 2.1 table.column | Value(s) matched |
|---|---|---|
| Comfort care | `code_status.code_status_category` | `AND` only. No synonyms: mapping local wording to `AND` is the site ETL's job. |
| Code status shape | `code_status` | `patient_id`, `start_dttm`, `code_status_category`. Any other shape stops the build. |
| Locations | `adt.location_category` | All 12 values mapped. `ward` is the only eligible readmission destination. |
| Death or hospice | `hospitalization.discharge_category` | `Expired`, `Hospice` |
| LTAC discharge | `hospitalization.discharge_category` | `Long Term Care Hospital (LTACH)` (exact value, the old regex is gone) |
| On the ventilator | `respiratory_support.device_category` | `IMV` |
| Tube is out | `respiratory_support.device_category` | `NIPPV`, `CPAP`, `High Flow NC`, `Face Mask`, `Nasal Cannula`, `Room Air`. `Other` and `Trach Collar` rows are skipped (section 9). |
| Tracheostomy | `respiratory_support.tracheostomy` | `1` only. No device category and no device name is read. A table without the column stops the build. |
| Lab timing | `labs.lab_result_dttm` | Lab events are timed by the result ("when the lab results are available"), never the collection. |

**Letter case and spaces never change a cohort.** CLIF 2.1 mixes capitals
(`AND`, `IMV`), title case (`Expired`) and lower case (`icu`), and sites do not
always keep that case. Every rule compares through one function,
`norm_category()` in `cohort/clif.py` (trim, then lowercase), so `Expired`,
`expired` and ` EXPIRED ` are the same value.

**Values CLIF 2.1 does not define.** The loaders run `check_mcide()` on
`discharge_category`, `location_category`, `device_category` and
`code_status_category`:

- an unknown value (say `Deceased`) raises a warning that names it, and it counts as
  "other" in every rule
- a CLIF 3.0 name stops the build. CLIF 3.0.0 (tagged 2026-12-04) renamed most
  values to snake_case (`ltach`, `trach_collar`, `l_and_d`). Matching 2.1 names
  against a 3.0 extract would give zero LTAC discharges and no tracheostomy
  detection. This benchmark reads CLIF 2.1 until it is moved to 3.0 on purpose.

**Two places where CLIF 2.1 is not consistent with itself.** The rules read
CLIF categories and flags only. Nothing is decided on a free-text name.

1. *Comfort measures only.* The data dictionary says a comfort-measures-only
   order maps to allow natural death (`AND`), and CLIF-MIMIC does that. The 2.1
   CSV lists "Comfort Measures Only" as an example of `Other` (CLIF 3.0 moved it
   to `and`). A site that followed the CSV keeps those patients in the cohort.
   When `code_status_name` reads as comfort care and the category is not `AND`,
   the run continues, raises a warning and prints a footnote on the diagram.
   Nobody is excluded on the name.
2. *T-piece.* The 2.1 CSV lists "T-Piece" as an example of `Trach Collar`.
   CLIF-MIMIC files T-piece under `Other`. CLIF 3.0 gives it its own category.
   A T-piece on an endotracheal tube is a breathing trial: the tube is still in.
   Section 9 settles it without reading the device name: neither `Other` nor
   `Trach Collar` ends a ventilation, and a tracheostomy is the flag alone.

## 8. Decisions taken on 2026-12-07 after review

- **LTAC clinical action:** "LTAC transfer planning" (`META["clinical_action"]`).
  The public website still says "perform early tracheostomy" and must be updated.
- **Patients admitted with a tracheostomy stay in the LTAC task.** No exclusion.
  They are part of the population the model is used on. Reporting them as a
  subgroup is a possible follow-up, not built here.
- **Lab features use the result time** (`lab_result_dttm`). A test pins it.
- **Stepwise counts in `table1.json` stay as they are.** The `attrition` list
  publishes the exact count after every step, so a masked `<10` exclusion can be
  recovered by subtraction. This is accepted. The final audit (2026-12-07)
  found the same thing in three more places, all covered by this decision: an
  exclusion row between two main boxes, the total in the code status footnote,
  and the hospitalizations sub-count of the encounter box.
- **One count is closed, because no published step gives it away.** The
  training and test boxes withhold one arm's patient count ("not shown") when
  the count of test patients also in training is masked. Otherwise training
  patients + test patients - cohort patients gives it back.

## 9. Finding the extubation (decided 2026-12-07)

`detect_imv_episodes()` in `cohort/events.py` reads each respiratory row as one
of four things:

| Row | Read as |
|---|---|
| `device_category` = `IMV` | On the ventilator |
| `device_category` in `NIPPV`, `CPAP`, `High Flow NC`, `Face Mask`, `Nasal Cannula`, `Room Air` | The tube is out |
| `device_category` = `Other`, or `Trach Collar` with `tracheostomy` not 1 | Skipped: not evidence either way |
| `tracheostomy` = 1 (any device) | Tracheostomy: closes the episode and stops counting |

- **Only a named off-ventilator device ends a ventilation.** `Other` means the
  device is unknown, and an unknown device is not evidence that the tube came
  out. In CLIF-MIMIC, `Other` holds T-piece breathing trials. Before this rule a
  trial was read as an extubation and the return to the ventilator as a
  reintubation. Cost: where a site files a real post-extubation device under
  `Other`, the extubation is timed at the next named device row.
- **A tracheostomy is the CLIF `tracheostomy` flag = 1, and nothing else.**
  `Trach Collar` without the flag is skipped, which also covers sites that filed
  T-piece under `Trach Collar`. The flag is a required CLIF 2.1 column: a table
  without it stops the build. `Trach Collar` rows with the flag never set raise
  a warning and a footnote, because tracheostomy patients cannot then be
  identified.
- **The 30-minute confirmation window stays.** An off-ventilator row is the
  extubation only if no `IMV` row follows within 30 minutes
  (`EXTUB_WINDOW_MIN_DEFAULT`). It removes charting blips and brief
  disconnections. **Limitation: a real reintubation within 30 minutes of tube
  removal is not captured**. The episode continues and a later extubation is
  taken as the first. The window reads rows after the prediction time to decide
  cohort membership, as the label does. No feature reads them.
- **Each run reports the size of these choices.** Three encounter counts for the
  first ventilation go to `table1.json` (`flow.counts`) and to one footnote on
  the extubation diagram, masked below 10: unknown-device rows skipped,
  `Trach Collar` rows skipped, and off-ventilator rows cancelled by the window.
  If the cancelled count is large at a site, review a sample and revisit the
  window length.

## Open

- **The ward destination is read from the location after the transfer.** For
  ICU → imaging → ward, the imaging trip is skipped and the destination is the
  ward. The destination is named in the transfer order, so it is known when the
  patient leaves the ICU, but the ADT row that records it is later than the
  prediction time. No feature reads it.
- **Date-only death times.** In MIMIC, 4,194 of 7,003 death times among first
  extubations fall exactly at midnight, which is a date without a time. Most are
  deaths after discharge and do not touch the 24 h window. A death on the day of
  the extubation with a date-only time cannot be placed before or after it.
- **The prediction-time cut is not forced on submissions** (see section 5,
  "Known gap").
