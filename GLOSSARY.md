# Glossary

Words used in the code, the cohort flow diagrams and the paper. Use these, not synonyms.

| Term | Meaning |
|---|---|
| **Hospitalization** | One CLIF `hospitalization_id`: an admission as the source system records it. |
| **Encounter** (ICU encounter) | One stitched stay, `hospitalization_join_id`: hospitalizations less than 6 h apart joined into one. The unit of every task. |
| **Patient** | One `patient_id`. A patient can have several encounters. |
| **Prediction row** | One row the model scores, keyed by `prediction_id`. One per encounter for readmission and extubation, and one per ICU-day (07:00) for the daily tasks. |
| **Prediction time** (`prediction_dttm`) | When the model is asked. Also the data boundary: data at or before it may be used, nothing after. |
| **Point-in-time cut** | Giving each prediction row only the events at or before its own prediction time (`features/point_in_time.py`). |
| **Leakage** | Any use of information from after the prediction time, in a feature, a cohort rule or the split. |
| **First ICU stay** | The first contiguous ICU period of the encounter. Procedure, imaging and dialysis trips do not end it. |
| **Ward** | A regular floor bed (CLIF `location_category` = ward). Step-down is not a ward. |
| **First destination** | The first non-procedure location after the first ICU stay. |
| **Comfort care** | CLIF 2.1 `code_status_category` = `AND` (allow natural death), exactly. A site's own wording ("comfort measures only", "CMO") is mapped to `AND` by its ETL. DNR and DNI are **not** comfort care. |
| **Extubation** | The first row with a named off-ventilator device (`NIPPV`, `CPAP`, `High Flow NC`, `Face Mask`, `Nasal Cannula`, `Room Air`) after ventilation, with no `IMV` row in the next 30 minutes. `Other` and `Trach Collar` rows are skipped. A reintubation within those 30 minutes is not captured. |
| **Tracheostomy** | CLIF `respiratory_support.tracheostomy` = 1, and nothing else. No device category or device name is read. |
| **mCIDE** | CLIF's minimum Common ICU Data Elements: the fixed list of category values each column may hold. The cohort code matches only these values, ignoring letter case and surrounding spaces (`norm_category`). |
| **Code status in effect** | The latest code status recorded in this hospitalization at or before the prediction time. Missing means full code. |
| **LTAC** | Long-term acute care hospital. (CLIF's category value is spelled "LTACH". Prose uses LTAC.) |
| **Exclusion** (`reason`) | A recorded step that removes encounters. One row in an exclusion box of the flow diagram. |
| **Box** (`box`) | A recorded step that starts a main box in the flow diagram. |
| **Outcome box** | Encounters in the analytic cohort, by final outcome. The categories add up to the cohort. |
| **Split by patient / by date** | MIMIC is split at random by patient. Other sites are split by date (oldest 75% train). |
