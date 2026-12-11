# Tasks: the four benchmarks & authoring your own

[← back to FLAIR 101](../101.md)

## The four v1 tasks

List them at any time:

```bash
flair list-tasks
```

| task | class | temporal pattern | prediction unit | type | threshold (dir) | clinical action |
|---|---|---|---|---|---|---|
| `icu_daily_mortality` | outcome | continuous | one-per-window (daily 07:00) | binary | 0.95 (above) | order a palliative care consult |
| `icu_daily_ltach` | outcome | continuous | one-per-window (daily 07:00) | binary | 0.50 (above) | LTAC transfer planning |
| `extubation_failure_24h` | intervention | episode | one-per-stay | binary | 0.10 (**below**) | extubate; otherwise keep the patient intubated |
| `icu_readmission` | outcome | episode | one-per-stay | binary | 0.20 (above) | keep in ICU |

The **report mode** follows from the temporal pattern: episode tasks → `episodic`;
continuous tasks (T1, T2) → `continuous`, which emits `landmark.json` (pooled
discrimination and calibration numbers over `META['landmark_horizon']` forward landmarks — 30 days for T1/T2) and
`hospitalization_level.json`. See [reports.md](reports.md).

> The threshold, direction, and report mode for every task are declared inline in that
> task's `META` in `flair_benchmark/tasks/<name>.py` — value-validated in `tasks/__init__.py`
> and folded into the audit hash. Change them in the task file.

## Loading a task → cohort

```bash
flair load-task icu_daily_mortality --flair-config flair_config.yaml
flair load-task icu_daily_mortality icu_readmission --flair-config flair_config.yaml
flair load-task --all --flair-config flair_config.yaml
```

This runs each task's `build()` and writes two site-prefixed folders under the config's
`output_directory`
(the same convention as flair_baseline; only the non-PHI one leaves the site):
- `<site>_flair_phi/<task>/cohort.parquet` — the cohort (one row per `prediction_id`)
- `<site>_flair_non_phi_for_upload/<task>/table1.json` — cohort characteristics (`age_at_admission` statistics are computed on ages capped at 89, and age publishes no min/max); its `attrition` key is the STROBE flow (counts after each inclusion/exclusion step, cells < 10 suppressed), and `metadata` carries `cohort_sha256`, `train_cohort_sha256`, `test_cohort_sha256` — SHA-256 over `hospitalization_join_id, prediction_dttm, label, split`, rows sorted by `(hospitalization_join_id, prediction_dttm)`, values as strings — plus `clifpy_version` / `polars_version` and `task_script_sha256` (task source + META policy + all of `constants.py`: benchmark window, stitch gap, ...)
- `<site>_flair_non_phi_for_upload/<task>/strobe.pdf`, `strobe.svg`, `strobe.png`, `strobe_attrition.png` — flow diagram (from Table 1's `flow`) and attrition chart (from its `attrition`)
- `snapshot_path` (template default `<site>_flair_v0.0.1/`) — the site **snapshot** (frozen encounter IDs + `hashes.json` reference hashes). Created by a run with `use_snapshot: no` (the run stops if a snapshot already exists there; FLAIR never deletes one); set `use_snapshot: yes` on every later run so all models are tested on the same cohort, and keep it (as PHI). Several tasks in one call build the snapshot once and record every task's reference hashes. Table 1's `metadata.snapshot` records the audit. See [snapshot.md](snapshot.md).

### The train/test split

Made in `cohort/stitch.py::assign_split`: always **75% train / 25% test**, and one
stitched encounter (`hospitalization_join_id`) is never torn across the two arms.
There are no split options. The site picks the rule:

| site | rule |
|---|---|
| `mimic` | at random **by patient** (sha256 of `patient_id`). No patient is in both arms. MIMIC's dates are shifted, so calendar order means nothing. Identical wherever it runs. A blank `patient_id` stops the run. |
| anything else | **by date**: encounters ordered by their earliest timestamp, oldest 75% train, newest 25% test. A patient can be in both arms, and the flow diagram reports how many. |

At every site except `mimic` the global benchmark window (`BENCHMARK_WINDOW_START` /
`BENCHMARK_WINDOW_END` in `constants.py`, 2017-12-31 – 2025-12-31) is applied first,
in `base_icu_cohort`: a stitched encounter is kept only if every member admission and
discharge falls inside it, so no encounter straddles either edge and partially-ETL'd
current-year data never enters the cohort. It is skipped for `mimic`, whose shifted
dates would make a real-date window empty the cohort.

An encounter spans days to weeks, so the temporal arms are separated in calendar
time. A patient with several encounters can appear in both arms; that is the
accepted cost of a test set that is genuinely later than training.

Expect a small overlap even on a correct split: a stay open across the split boundary
belongs wholly to one arm, so its later rows land past the start of test legitimately.
Days to a few weeks is normal; **months means the split was wrong**.
`table1.json` publishes `temporal_overlap` (`overlap_days`,
`train_rows_after_test_start`, `train_frac_after_test_start`) so this is checkable
without touching PHI, and `flair build-report` warns past 60 days.

> A stitched encounter (`hospitalization_join_id`) always lands whole in one arm.
> `assign_split` raises on a cohort without the join id, on a MIMIC row without a
> `patient_id`, and on any row it could not place in an arm.

### The cohort contract

Every cohort carries a fixed set of columns (`flair_benchmark/tasks/_finalize.py`):

| column | role |
|---|---|
| `hospitalization_id` | raw hospitalization key |
| `hospitalization_join_id` | **stitched-encounter (stay) key** |
| `prediction_dttm` | the prediction time **and** the only data boundary: data at or before it may be used, nothing after it. A task whose natural event time would leak the outcome moves `prediction_dttm` itself earlier |
| `<label_column>` | the task label (e.g. `label_mortality`) |
| `split` | `train` / `test` |
| `age_at_admission`, `sex_category`, `race_category`, `ethnicity_category` | demographics (drive fairness) |
| `window_number` | 1-based k-th prediction per stay (always `1` for one-per-stay) |
| `prediction_id` | auditable per-row key |

The daily tasks also carry `window_end_dttm`, an **evaluation-only** column: when the
stay's prediction window ends. The continuous report uses it for the peak-score lead rule
(see [reports.md](reports.md)); it is not a feature.

`prediction_id = {hospitalization_join_id}-{hospitalization_id}-{patient_id}-{window_number}` —
all four segments always present, so any prediction row traces back to its stitched stay,
the specific hospitalization, the patient, and the window.

> **Leakage rule.** A row may use **all** data with `time ≤ prediction_dttm` and
> **nothing** after it. Every `build()` respects this, `fe-meds` enforces it, and any
> direct extraction you write must enforce it too.

The boundary travels as a *timestamp* on every row, not a flag, and that is deliberate:
`flair fe-meds --task` takes a **cohort parquet path** and never imports the task module,
so a per-task rule expressed any other way would silently fall back to a default.
Carrying a value instead means `features/extractors.py` keeps a single comparison
(`time <= end_time`) and is correct without knowing any per-task rule — and it means the
rule is legible to code FLAIR never wrote. A cohort without `prediction_dttm` is rejected
loudly by `features/_scope.py`.

There is no separate cutoff column. A task whose natural event time would leak the
outcome moves the prediction time itself:
`extubation_failure_24h` anchors on the first respiratory-support row with a named
off-ventilator device (not `Other`, not `Trach Collar`) —
the row that *announces* the extubation — and sets `prediction_dttm = extubation_dttm − 5 min`,
so the data boundary sits 5 min before it. The 5-min lead is the leakage guard and also makes the row a
real decision (the tube is still in when the model is asked). The label window is
still measured from `extubation_dttm`, which the cohort carries alongside it, so
"failure within 24h" keeps its usual meaning.

---

## Authoring a new task (the "task maker")

A task is **a single Python file** dropped into `flair_benchmark/tasks/<name>.py` that
exposes two things — a `META` dict and a `build()` function. The catalog auto-discovers it
(`flair_benchmark/tasks/__init__.py`); no registry edits.

### `META` — required fields

The **taxonomy triple** (validated; reviewers read this before any code):

| field | allowed values |
|---|---|
| `task_class` | `outcome`, `deterioration`, `intervention`, `operational` |
| `temporal_pattern` | `episode`, `fixed_horizon`, `continuous` |
| `prediction_unit` | `one-per-stay`, `one-per-window` |

For **binary** tasks, also required:
- `clinical_threshold` — float in `(0, 1)`, the operating point. It must be a
  **multiple of `0.01`** so it lands on the 99-point operating-point sweep grid;
  off-grid values are rejected, because the shipped policy is one flagged row of
  that grid rather than a separate analysis.
- `clinical_direction` — `"above"` or `"below"` (act on high vs. low risk)

Also validated:
- `report_mode` — `"episodic"` or `"continuous"`. Validated and covered by the
  audit hash, but the report builder does not read it: with `--mode` omitted, the
  mode is inferred from `temporal_pattern` (`continuous` → continuous, anything
  else → episodic, with a warning for `episode`).
- `landmark_horizon` — **required when `report_mode` is `"continuous"`**: a
  positive int, the number of forward landmarks in the task's `window_unit`.
  Omitting it raises at task load.

Carried by convention, not validated: `dca_axis` — `{event, action[, inaction]}`,
the decision-curve framing in words, with a `"below"` task naming its `inaction`
arm too. All four shipped tasks set it, but nothing reads it; the decision basis
is derived from `clinical_direction` alone (`report/_basis.py`). It is there for
the clinical reviewer, not for the code.

Plus the descriptive fields: `name` (must equal the module filename),
`display_name`, `task_type` (`binary`/`multiclass`/`regression`), `label_column`,
`positive_class`, `clinical_action`, `input_window_hours`, `prediction_window`,
`window_unit` (continuous / one-per-window tasks only), `cohort_description`, `inclusion_criteria`, `exclusion_criteria`,
`evaluation_metrics`.

Two optional fields feed the cohort flow diagram and the leakage guard:

- `flow_title`: the title printed on the task's flow diagram. Without it the
  diagram uses `display_name`.
- `secondary_label_columns`: names the other outcome columns the cohort carries,
  such as `label_icu_readmission`. It is there for the reader. `model_inputs()`
  removes every `label_*` column whether or not it is listed here.

The diagram's box and exclusion wording lives in each task's `FLOW` dict, and each
step is recorded with `strobe.record(df, step, reason=..., box=...)`. See
[docs/consort/README.md](../consort/README.md).

### `build()` — signature & contract

```python
def build(flair_config: str) -> pl.DataFrame:   # path to flair_config.yaml
    ...
    return finalize_cohort(df, OUTPUT_COLS, META)
```

It must **end with `finalize_cohort(df, OUTPUT_COLS, META)`** (`tasks/_finalize.py`), which
selects your `OUTPUT_COLS` and stamps on `window_number` + `prediction_id`. Typical body:
read config (`read_flair_config(flair_config)`) → build base cohort (helpers in `flair_benchmark/cohort/encounter.py`) → engineer the
label → `assign_split(df, cfg["site"], admission_col="prediction_dttm")` →
`finalize_cohort(...)`. Every row gets `train` or `test`.

### Author decision checklist

1. **Cohort scope** — all-comers ICU? hospital-wide? specific inclusion/exclusion?
2. **Label anchor** — what clinical event defines the positive label?
3. **Prediction timing** — one-per-stay (episode) or one-per-window (continuous)?
4. **Threshold + direction** — at what risk do you act, and above or below? The
   threshold is not a boundary; it is the exchange rate between the harm of acting
   unnecessarily and the harm of the event (`t/(1-t)`). Name the action first — get
   that wrong and the threshold encodes the wrong trade.
5. **`prediction_dttm`** — when the prediction is made. It is also the data boundary,
   so ask: does a row at this time *itself* leak the outcome? If the anchor is the
   event (an extubation, a transfer, a procedure), move `prediction_dttm` strictly
   earlier.

### Templates to copy

- `tasks/icu_daily_mortality.py` — simplest **continuous** (one-per-window) task.
- `tasks/icu_readmission.py` — simplest **episode** (one-per-stay) task.

### Acceptance

A new task enters the federated suite after: reproducibility against MIMIC-CLIF, a
clinician-led face-validity review, and site-governance acceptance at a minimum of two
consortium sites.
