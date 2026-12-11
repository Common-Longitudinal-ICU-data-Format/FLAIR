"""flair CLI — the only supported public API.

Commands:
  flair init-config  [--out DIR] [--force]       writes flair_config.yaml + feature_config.yaml
  flair load-task    <task> [<task> ...] | --all  --flair-config flair_config.yaml
                     (always a 75/25 encounter split; OUT = output_directory)
                     writes OUT/<site>_flair_phi/<task>/cohort.parquet           (stays at site)
                        and OUT/<site>_flair_non_phi_for_upload/<task>/table1.json (+ STROBE PNGs)
                     use_snapshot: no   creates a new snapshot at snapshot_path (stops if one
                                        already exists there; nothing is ever deleted)
                     use_snapshot: yes  rebuilds on that snapshot's frozen IDs and audits the
                                        4 hashes against it (docs/101/snapshot.md)
  flair build-report <preds.pq>   --task <task_name>  --out ./report/
  flair fe-meds      --feature-config feature_config.yaml --task cohort.parquet --out meds.parquet
                     (reads the snapshot_path of the flair_config it points to)
  flair list-tasks

The predictions parquet for `build-report` MUST contain (strict schema, enforced
by report._validate_preds_schema):
  - hospitalization_join_id, prediction_id, split, <label_column>
  - binary tasks:      y_prob (REQUIRED; y_pred derived at 0.5 when absent)
  - multiclass tasks:  y_pred (+ class_probs_<class> for per-class curves)
  - regression tasks:  y_pred_value
hospitalization_id may be carried for audit traceability but is NOT the
report/evaluation unit.

Cohorts from `load-task` carry hospitalization_join_id (the stitched-encounter
key — one block can span several hospitalizations, see flair_benchmark.cohort.stitch)
and prediction_id, the auditable per-row key
  prediction_id = {hospitalization_join_id}-{hospitalization_id}-{patient_id}-{window_number}
(always 4 parts; window_number = 1 when the task has no window). hospitalization_join_id
is the stay-level key; prediction_id is the prediction-level key. Carry both
through your predictions parquet so the report groups by the same logical
encounter; they flow in from --cohort when present.

Demographic columns flow through from `load-task` (age_at_admission,
sex_category, race_category, ethnicity_category) and are required for
fairness analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="FLAIR: CLIF-based federated ICU benchmark CLI")


@app.command("init-config")
def init_config_cmd(
    out: str = typer.Option(".", "--out", help="Directory to write config templates into"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing files"),
) -> None:
    """Scaffold flair_config.yaml + feature_config.yaml templates.

    Lets a fresh `pip install flair-benchmark` user start entirely from the CLI.
    Edit flair_config.yaml (site, data_directory, timezone, snapshot), then run
    load-task / fe-*.
    """
    from importlib.resources import files

    from flair_benchmark.constants import TEMPLATE_FILES

    templates = files("flair_benchmark") / "templates"
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in TEMPLATE_FILES:
        content = (templates / name).read_text()
        path = out_dir / name
        if path.exists() and not force:
            typer.echo(f"  skip (exists): {path}  — pass --force to overwrite")
            continue
        path.write_text(content)
        typer.echo(f"  wrote {path}")
    typer.echo("Edit flair_config.yaml (every key is required), then: flair load-task ...")


@app.command("load-task")
def load_task(
    tasks: Optional[list[str]] = typer.Argument(
        None, help="One or more task names, e.g. icu_daily_mortality"),
    all_tasks: bool = typer.Option(False, "--all", help="Run every task"),
    flair_config: str = typer.Option(..., "--flair-config",
                                     help="Path to flair_config.yaml"),
) -> None:
    """Build task cohorts on one snapshot; write each cohort (PHI folder) + Table 1 and STROBE plots (non-PHI folder)."""
    import polars as pl

    from flair_benchmark.cohort import snapshot as snap_hashes
    from flair_benchmark.cohort.clif import read_flair_config
    from flair_benchmark.cohort.stitch import (
        SnapshotError,
        encounter_index_sha256,
        open_snapshot,
        use_snapshot,
    )
    from flair_benchmark.tasks import get_task, list_tasks

    names = list_tasks() if all_tasks else list(tasks or [])
    if not names:
        raise typer.BadParameter("name at least one task, or pass --all",
                                 param_hint="TASKS")
    modules = [get_task(t) for t in names]   # fail on a bad name before any work
    cfg = read_flair_config(flair_config)
    try:
        snap = open_snapshot(cfg)
    except SnapshotError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1)
    if cfg["use_snapshot"]:
        index = snap / "encounter_index.parquet"
        stored = snap_hashes.read_hashes(snap).get("encounter_index_sha256")
        if stored and stored != encounter_index_sha256(pl.read_parquet(index)):
            typer.echo(f"WARNING: {index} no longer matches its recorded "
                       f"encounter_index_sha256 — the frozen IDs were altered.", err=True)
        typer.echo(f"Using snapshot {snap} (frozen encounter IDs)")
    else:
        typer.echo(f"Creating snapshot {snap}")

    for i, (name, module) in enumerate(zip(names, modules)):
        typer.echo(f"━━ load-task {name} ({i + 1}/{len(names)}) ━━")
        _load_one_task(name, module, flair_config, cfg, snap)
        if i == 0 and not cfg["use_snapshot"]:
            # The first build wrote the index; every later task reuses it frozen.
            use_snapshot(snap, frozen=True)
    if not cfg["use_snapshot"]:
        typer.echo(f"Snapshot → {snap}  (keep it; set use_snapshot: yes to reuse it)")


def _load_one_task(task: str, task_module, flair_config: str, cfg: dict,
                   snap: Path) -> None:
    """One task's build(): cohort parquet, Table 1 + STROBE, snapshot hash audit."""
    import json

    from flair_benchmark import __version__
    from flair_benchmark.cohort import snapshot as snap_hashes
    from flair_benchmark.cohort import strobe
    from flair_benchmark.cohort.clif import site_slug
    from flair_benchmark.cohort.table1 import generate_table1
    from flair_benchmark.report._viz import render_strobe_pngs

    # Same folder convention as flair_baseline: site-prefixed, split by sensitivity.
    # Only the non-PHI folder is meant to leave the site.
    site = site_slug(cfg["site"])
    out = Path(cfg["output_directory"])
    phi = out / f"{site}_flair_phi" / task
    nonphi = out / f"{site}_flair_non_phi_for_upload" / task
    phi.mkdir(parents=True, exist_ok=True)
    nonphi.mkdir(parents=True, exist_ok=True)

    strobe.reset()
    df = task_module.build(flair_config=flair_config)
    out_path = phi / "cohort.parquet"
    df.write_parquet(out_path)
    typer.echo(f"Wrote {df.height:,} rows → {out_path}")

    # Table 1 (cohort characteristics, overall + by positive/negative label, plus
    # cohort hashes) is generated alongside every cohort for the website.
    table1 = generate_table1(cfg, df, task_module)
    # STROBE attrition: counts after every inclusion/exclusion step build() recorded.
    table1["attrition"] = strobe.steps()
    # Outcome and training/test boxes for the cohort flow diagram.
    table1["flow"] = {
        "title": task_module.META.get("flow_title", task_module.META["display_name"]),
        "site": cfg["site"],
        **strobe.flow(),
    }

    # Snapshot audit: the first build on a snapshot becomes its reference; every
    # later build is compared to it. Reported, never blocking — the leaderboard flags.
    md = table1["metadata"]
    reference = snap_hashes.read_hashes(snap).get("tasks", {}).get(task)
    match = snap_hashes.audit(reference, md)
    if reference is None:
        snap_hashes.write_task_hashes(snap, site=site, flair_version=__version__,
                                      index_sha256=md.get("encounter_index_sha256"),
                                      task=task, metadata=md)
        reference = snap_hashes.read_hashes(snap)["tasks"][task]
        typer.echo(f"Recorded reference hashes → {snap / 'hashes.json'}")
    else:
        for k, ok in match.items():
            typer.echo(f"  {'match   ' if ok else 'MISMATCH'}  {k}")
    md["snapshot"] = {
        "name": snap.name,
        "encounter_index_sha256": snap_hashes.read_hashes(snap).get("encounter_index_sha256"),
        "reference": {k: reference.get(k) for k in snap_hashes.HASH_KEYS},
        "match": match,
    }

    t1_path = nonphi / "table1.json"
    t1_path.write_text(json.dumps(table1, indent=2, default=str))
    typer.echo(f"Wrote Table 1 → {t1_path}")
    for png in render_strobe_pngs(table1, nonphi):
        typer.echo(f"Wrote STROBE plot → {png}")


@app.command("check-sofa")
def check_sofa_cmd(
    flair_config: str = typer.Option(..., "--flair-config",
                                     help="Path to flair_config.yaml"),
) -> None:
    """Check the CLIF tables and categories clifpy needs for SOFA, before a run.

    Prints only table and category names (no patient data); exits 1 if any are
    missing, since SOFA in Table 1 would then be empty.
    """
    from flair_benchmark.cohort.clif import read_flair_config
    from flair_benchmark.cohort.table1 import sofa_preflight

    result = sofa_preflight(read_flair_config(flair_config))
    for name in result["missing_tables"]:
        typer.echo(f"MISSING table    clif_{name}")
    for name in result["missing_categories"]:
        typer.echo(f"MISSING category {name}")
    if result["ok"]:
        typer.echo("SOFA inputs: all present")
    else:
        typer.echo("SOFA inputs incomplete: Table 1 SOFA will be empty until fixed.", err=True)
        raise typer.Exit(1)


@app.command("build-report")
def build_report_cmd(
    preds: str = typer.Argument(..., help="Predictions parquet path"),
    task: str = typer.Option(..., "--task", help="Task name"),
    out: str = typer.Option(..., "--out",
                            help="Output directory for the report JSONs"),
    mode: Optional[str] = typer.Option(
        None, "--mode",
        help="How to score the task: 'episodic' (one-per-stay) -> overall.json "
             "+ hospitalization_level.json, or 'continuous' "
             "(multi-row-per-stay) -> landmark.json + "
             "hospitalization_level.json. Inferred from META when omitted."),
    cohort: Optional[str] = typer.Option(
        None, "--cohort",
        help="Task cohort parquet (from load-task). Joins demographics for "
             "fairness when they don't flow through the preds."),
) -> None:
    """Generate the report bundle (--mode episodic | continuous) + local PNGs."""
    from flair_benchmark.report import build_report
    from flair_benchmark.tasks import get_task

    task_module = get_task(task)
    paths = build_report(preds, task_module, out,
                         mode=mode, cohort_path=cohort)
    for kind, path in paths.items():
        typer.echo(f"  {kind:24s} → {path}")


def _run_fe(extractor, feature_config: str, task: str, out: str) -> None:
    """Body for fe-meds: load config + task, extract, write."""
    import polars as pl

    from flair_benchmark.cohort.stitch import use_snapshot
    from flair_benchmark.features._config import load_feature_config

    feature_cfg, clif_cfg = load_feature_config(feature_config)
    # Same frozen IDs as the cohort, so sibling hospitalizations expand identically.
    snap = Path(clif_cfg["snapshot_path"])
    if not (snap / "encounter_index.parquet").exists():
        raise typer.BadParameter(
            f"no encounter_index.parquet in {snap}; set snapshot_path in the "
            f"flair_config to the snapshot the cohort was built on.",
            param_hint="--feature-config")
    use_snapshot(snap, frozen=True)
    task_df = pl.read_parquet(task)
    df = extractor(task_df, feature_cfg, clif_cfg)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    typer.echo(f"Wrote {df.height:,} ELF events → {out_path}")


@app.command("fe-meds")
def fe_meds_cmd(
    feature_config: str = typer.Option(..., "--feature-config",
                                       help="Path to feature_config.yaml"),
    task: str = typer.Option(..., "--task", help="Task cohort parquet (from load-task)"),
    out: str = typer.Option(..., "--out", help="Output ELF parquet path"),
) -> None:
    """Lightweight med event stream (raw dose + raw unit) → MEDS/ELF long."""
    from flair_benchmark.features import get_meds_stream
    _run_fe(get_meds_stream, feature_config, task, out)


@app.command("list-tasks")
def list_tasks_cmd() -> None:
    """List discovered task names with taxonomy columns."""
    from flair_benchmark.tasks import get_task, list_tasks

    header = (f"{'name':32s}  {'task_class':14s}  "
              f"{'temporal_pattern':16s}  {'prediction_unit':24s}  task_type")
    typer.echo(header)
    typer.echo("-" * len(header))
    for name in list_tasks():
        m = get_task(name).META
        typer.echo(
            f"{name:32s}  {m['task_class']:14s}  "
            f"{m['temporal_pattern']:16s}  {m['prediction_unit']:24s}  "
            f"{m['task_type']}"
        )


def main() -> None:
    """Entry point for `flair` script (see pyproject [project.scripts])."""
    app()


if __name__ == "__main__":
    main()
