# Cohort flow (CONSORT) diagrams

One command builds a task's cohort and draws its flow diagram from the same
recorded steps, so the diagram cannot disagree with the cohort.

## What a diagram looks like

These four examples were drawn from a 10,000-admission synthetic dataset. The
counts show the layout only. Counts below 10 print as `<10`.

| Task | Example |
|---|---|
| ICU readmission or death | [`examples/icu_readmission.png`](examples/icu_readmission.png) |
| Extubation failure within 24 h | [`examples/extubation_failure_24h.png`](examples/extubation_failure_24h.png) |
| Daily in-hospital mortality | [`examples/icu_daily_mortality.png`](examples/icu_daily_mortality.png) |
| Daily discharge to LTAC | [`examples/icu_daily_ltach.png`](examples/icu_daily_ltach.png) |

![Example flow diagram for extubation failure within 24 h, synthetic data](examples/extubation_failure_24h.png)

## Make the four diagrams

```bash
flair load-task --all --flair-config flair_config.yaml
```

or one task at a time:

```bash
flair load-task icu_daily_mortality    --flair-config flair_config.yaml
flair load-task icu_daily_ltach        --flair-config flair_config.yaml
flair load-task icu_readmission        --flair-config flair_config.yaml
flair load-task extubation_failure_24h --flair-config flair_config.yaml
```

Each task writes to `<output_directory>/<site>_flair_non_phi_for_upload/<task>/`:

| File | Use |
|---|---|
| `strobe.pdf` | The flow diagram for the paper supplement (vector). |
| `strobe.svg` | The same diagram for the website. |
| `strobe.png` | The same diagram as an image. |
| `strobe_attrition.png` | Bar chart of the count after each step. |
| `table1.json` | The numbers behind the diagram, under `flow` and `attrition`. |

These files hold aggregate counts only. Counts below 10 are shown as `<10`, and
a second count is withheld ("not shown") when one masked count could otherwise
be recovered by subtraction. The cohort itself (`cohort.parquet`) is written to
`<site>_flair_phi/` and stays at the site.

## Check before sending a diagram

1. The last main box equals the number of encounters in `cohort.parquet`.
2. The outcome box adds up to the last main box.
3. Training plus test encounters add up to the last main box.
4. The test box ends with "Patients also in the training set". For MIMIC it is
   0 (split by patient). Other sites are split by date and report the number.
5. Read the footnotes and the console warnings (next section).
6. Extubation task only: read the "During the first ventilation" footnote. It gives
   three encounter counts for the first ventilation, also in `table1.json`
   under `flow.counts`:
   - rows with an unknown device (`Other`) that were skipped
   - `Trach Collar` rows without the `tracheostomy` flag that were skipped
   - an off-ventilator row followed by the ventilator within 30 minutes, which
     was not counted as an extubation.

   A large count means that rule changes that site's cohort a lot. Report it
   before the results are used (see section 9 of the cohort definitions).

## Warnings and what to do

| Message | Meaning | Action |
|---|---|---|
| `... has values that are not CLIF 2.1 mCIDE ...` | A category value is not in the CLIF 2.1 list. It counts as "other" in every rule. | Fix the mapping in the site ETL, then re-run. |
| `ValueError: ... uses CLIF 3 names ...` | The extract uses CLIF 3.0 category names. The run stops. | Build from a CLIF 2.1 extract. |
| `no code_status table at this site` | The comfort-care exclusion was not applied. The diagram says so in a footnote. | Add the CLIF `code_status` table if the site has it. |
| `code_status is not CLIF 2.1: missing ...` | The table lacks `patient_id`, `start_dttm` or `code_status_category`. The run stops. | Reshape the table to CLIF 2.1. |
| `code_status has records named as comfort care that are not coded AND` | Comfort-measures-only orders are filed under another category, so those patients are not excluded. | Map them to `AND` in the site ETL. |
| `ValueError: respiratory_support has no tracheostomy column` | The CLIF `tracheostomy` flag is the only way a tracheostomy is identified. The run stops. | Add the column (CLIF 2.1 requires it). |
| `respiratory_support has Trach Collar rows but the tracheostomy flag is never 1` | Tracheostomy patients cannot be identified and may be counted as extubations. The diagram says so in a footnote. | Fill the `tracheostomy` flag in the site ETL. |
| `ValueError: assign_split(site='mimic') splits by patient and needs a non-null patient_id ...` | MIMIC is split by patient, and a row has no `patient_id`. The run stops. | Fix the missing `patient_id` in the extract. |
| `ValueError: assign_split left N rows without a train/test arm` | A row has no encounter id, so it would vanish from the training and test counts. The run stops. | Report it. This points to a bug upstream of the split. |
| `ValueError: assign_split orders encounters by ... and N encounters have none` | A date-split site has encounters with no date to order them by. The run stops. | Report it. This points to a bug upstream of the split. |

Letter case and surrounding spaces in category values do not matter
(`expired`, `ICU` and ` AND ` are read as the CLIF values).

## Where the rules are written down

- Definitions and the reason for each: `docs/adr/0001-cohort-definitions.md`
- Words used in the code and the diagrams: `GLOSSARY.md`
- Review page with example diagrams from synthetic data: `docs/consort/index.html`
- Tests that pin the rules: `tests/test_icu_readmission_cohort.py`,
  `tests/test_extubation_failure_label.py`, `tests/test_daily_cohort_flow.py`,
  `tests/test_flow_diagram.py`, `tests/test_point_in_time.py`,
  `tests/test_code_status.py`, `tests/test_clif_mcide.py`

## Features must be cut at the prediction time

`flair fe-meds` writes one event table per encounter. Before training, pass it
through `flair_benchmark.features.point_in_time(events, cohort)`, which keeps
only events at or before each row's `prediction_dttm`, and build the model
matrix from `model_inputs(cohort)`. Nothing forces a submission to do this yet.
It is the known open gap in the ADR.

## How the diagram is drawn

The style follows the flow diagrams printed by medical journals (JAMA Network
house style): the count first in bold, then a plain label, sub-counts indented
under their parent, grey boxes, no colour, no bullets, no "n =". A criterion
that excluded nobody is listed with a count of 0. The wording has no
semicolons. The drawing code is `_flow_fig` in `flair_benchmark/report/_viz.py`.
The words come from the `FLOW` dictionaries in each task file.
