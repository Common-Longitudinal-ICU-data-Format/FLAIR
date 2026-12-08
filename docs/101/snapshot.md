# Snapshots — the same cohort for every model you test

A benchmark only compares models fairly if every model is scored on the **same cohort**:
the same stitched encounters, rows, labels and train/test split. A **snapshot** freezes that
at a site and lets every later run prove it rebuilt the same data.

## What a snapshot is

One folder per site per FLAIR version, created by `flair load-task` at the
`snapshot_path` set in `flair_config.yaml` (template default `./<site>_flair_v0.0.1`). It
can live anywhere at the site; keeping it is the site's responsibility.

```
<snapshot_path>/                  e.g. mimic_flair_v0.0.1/
  encounter_index.parquet         frozen encounter IDs: hospitalization_id → hospitalization_join_id, patient_id
  cohort_scores.parquet           SOFA / Charlson / Elixhauser per hospitalization (reused by Table 1)
  hashes.json                     reference hashes — the audit record
```

`hashes.json` holds, for every task built on the snapshot, four reference hashes (running
several tasks in one `flair load-task` call builds the snapshot once and records every
task's reference hashes here):

| hash | what it covers |
|---|---|
| `task_script_sha256` | the task's code, its META policy, and all of `constants.py` (benchmark window, stitch gap, …) |
| `cohort_sha256` | every cohort row: `hospitalization_join_id, prediction_dttm, label, split` |
| `train_cohort_sha256` | the same, train arm only |
| `test_cohort_sha256` | the same, test arm only |

plus `encounter_index_sha256`, the hash of the frozen IDs themselves.

**The task cohorts are not stored in the snapshot.** Each run rebuilds them from your CLIF
data on the frozen IDs, writes them to `<output_directory>/<site>_flair_phi/<task>/cohort.parquet` as
usual, and the hashes prove they're the same as before.

## Content, not machine

Every hash is computed from data values: rows sorted, values cast to strings, code with line
endings normalised. Nothing depends on file modification times, paths, operating system or
the machine. A snapshot copied to a new server, or restored from a backup, audits exactly
as it did where it was made.

## The process

The snapshot rule is driven by two keys in `flair_config.yaml`: `use_snapshot` (`yes` /
`no`) and `snapshot_path`. There is no command-line flag.

**First run — `use_snapshot: no`.** Everything is regenerated from CLIF:

```yaml
use_snapshot: no
snapshot_path: ./mimic_flair_v0.0.1
```

```bash
flair load-task icu_readmission icu_daily_mortality --flair-config flair_config.yaml
# Creating snapshot mimic_flair_v0.0.1
# ...
# Recorded reference hashes → mimic_flair_v0.0.1/hashes.json
# Snapshot → mimic_flair_v0.0.1  (keep it; set use_snapshot: yes to reuse it)
```

This stitches encounters, writes `encounter_index.parquet`, builds each cohort and records
its four hashes as the reference. Several tasks in one call (or `--all`) share the snapshot:
the first build writes the IDs and every later task in the call reuses them frozen.

If `snapshot_path` already holds a snapshot (`encounter_index.parquet` or `hashes.json`),
a `use_snapshot: no` run **stops** with a message. FLAIR never deletes a snapshot: set
`use_snapshot: yes` to reuse it, or change `snapshot_path`.

**Every later run — `use_snapshot: yes`.**

```yaml
use_snapshot: yes
snapshot_path: ./mimic_flair_v0.0.1
```

```bash
flair load-task icu_readmission --flair-config flair_config.yaml
# Using snapshot mimic_flair_v0.0.1 (frozen encounter IDs)
#   match     task_script_sha256
#   match     cohort_sha256
#   match     train_cohort_sha256
#   match     test_cohort_sha256
```

- The stored IDs are used as they are. A `use_snapshot: yes` run never re-stitches; if
  `snapshot_path` has no `encounter_index.parquet` the run stops.
- The IDs file is re-hashed and checked against `encounter_index_sha256`. A warning is
  printed if it was altered.
- The cohort is rebuilt and its four hashes are compared to the reference. A task that has
  no reference yet (its first build on this snapshot) records one.
- The reference is **never overwritten**. It is the record of the original cohort.
- `flair fe-meds` uses the `snapshot_path` of the `flair_config.yaml` its feature config
  points to, so a feature pull expands each encounter to the same member hospitalizations.

The audit result is stamped into the uploaded `table1.json` under `metadata.snapshot`:

```json
"snapshot": {
  "name": "mimic_flair_v0.0.1",
  "encounter_index_sha256": "...",
  "reference": {"task_script_sha256": "...", "cohort_sha256": "...", ...},
  "match": {"task_script_sha256": true, "cohort_sha256": true, ...}
}
```

`match` is `null` on the run that recorded the reference. `build-report --cohort` also
stamps the scored cohort's `cohort_sha256` / `test_cohort_sha256` into the report audit, so
each report can be tied back to the snapshot.

## Reading a mismatch

Nothing is blocked locally. A mismatch is printed and recorded, and **flagged at the
leaderboard**, which compares hashes across a site's submissions.

| mismatch | usual cause |
|---|---|
| `task_script_sha256` | different FLAIR code or constants than when the snapshot was made (edited task, other checkout) |
| all four hashes, every task | the cohort rules changed in FLAIR itself after the snapshot was made. The old reference hashes no longer apply. Point `snapshot_path` at a new folder and run once with `use_snapshot: no`. |
| `cohort_sha256` / train / test, task hash matches | the CLIF data changed (re-ETL, new rows, corrected values) |
| encounter IDs warning | `encounter_index.parquet` was edited or replaced |

## Storing the snapshot

> [!IMPORTANT]
> **Data stewards must keep the snapshot folder** (`snapshot_path`) for as long as models
> are being tested against that FLAIR version, and set `use_snapshot: yes` on every later
> run. Losing it means the next run creates new IDs and new reference hashes, and results
> stop being comparable with earlier models.

- The snapshot contains patient-level identifiers (`encounter_index.parquet`). Store and
  back it up **as PHI**, and never upload it. It can live anywhere at the site; keeping it
  is the site's responsibility. `hashes.json` alone contains no PHI.
- A new FLAIR version gets a new snapshot folder: point `snapshot_path` at a new folder
  (e.g. `..._flair_v<new version>/`) with `use_snapshot: no`.

## Who uses it

- **Data steward** creates the snapshot (the one run with `use_snapshot: no`), stores it,
  and sets `use_snapshot: yes` on every later run.
- **Model developer, collaborative project.** When the developer is authorized to train on
  the site's CLIF data, they use the **same** snapshot inside the site's environment. Their
  `flair_config.yaml` sets `use_snapshot: yes` and `snapshot_path` to the steward's snapshot:

  ```bash
  flair load-task icu_readmission --flair-config flair_config.yaml
  flair fe-meds --feature-config feature_config.yaml \
    --task output/<site>_flair_phi/icu_readmission/cohort.parquet \
    --out output/meds.parquet
  ```

  The model is then trained on exactly the cohort and IDs the benchmark scores, and the
  four-hash audit confirms it on every run. The developer never runs with
  `use_snapshot: no`: creating new IDs is the steward's job. The snapshot never leaves the site.
- **Model developer, federated project** (no site data access) doesn't need the snapshot.
  They develop on MIMIC-CLIF and hand reviewed code to the steward, who runs it on the site snapshot (`use_snapshot: yes`).
