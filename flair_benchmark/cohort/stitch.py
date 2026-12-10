"""The encounter key every task is built on, and the train/test split over it.

Two halves of one idea, which is why they share a file:

  1. STITCHING builds `hospitalization_join_id` — the canonical encounter key.
  2. SPLITTING assigns train/test *at that key's grain*.

A single CLIF `hospitalization_id` is one admission-to-discharge record. When a
patient is discharged and re-admitted within a few hours (an ED-to-inpatient
transfer, a facility switch), that one continuous encounter is split across *two*
hospitalization_ids. clifpy's `stitch_encounters` links such records into one
`encounter_block`; we rename it `hospitalization_join_id` and thread it through
every FLAIR stage.

The split is then decided once per stitched ENCOUNTER and broadcast to every row
of it, so no encounter's prediction windows can span train and test. That is what
prevents the within-stay leakage count-feature and time-series models are exposed
to, and it keeps the two arms separated in calendar time — the property an
external-validity read of the test set depends on. See `assign_split` for why the
grain is the encounter and not the patient.

The index is built ONCE (gap fixed at constants.STITCH_TIME_INTERVAL_HOURS) and
frozen in the site's SNAPSHOT folder (`snapshot_dir`, the config's
snapshot_path), so the same stitched mapping is reused by every task, feature and
metadata run — and by every later run with `use_snapshot: yes`
(see docs/101/snapshot.md).

Depends on: cohort/clif.py (loaders), clifpy.
Used by: every task, features/_scope.py, cohort/table1.py, cohort/encounter.py.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import polars as pl

from flair_benchmark.cohort.clif import load_adt, load_hospitalization, site_slug
from flair_benchmark.constants import STITCH_TIME_INTERVAL_HOURS, __version__

JOIN_ID = "hospitalization_join_id"


# ===========================================================================
# Part 1 — Encounter stitching
#
# Public API:
#   build_encounter_index(cfg)                        -> always rebuilds
#   load_or_build_encounter_index(cfg)                -> read from / saved to the snapshot
#   attach_join_id(df, idx)                           -> left-join + self-fallback
#   members_of_joins(idx, join_ids)                   -> join_id -> all member hosp_ids
#
# The mapping frame has columns:
#   hospitalization_id, hospitalization_join_id, patient_id
# ===========================================================================


def snapshot_name(site: str) -> str:
    """Snapshot folder name: one per site per FLAIR version, e.g. mimic_flair_v0.0.1."""
    return f"{site_slug(site)}_flair_v{__version__}"


# Module-global, one CLI run per process (same as cohort/strobe.py); the CLI sets
# it (open_snapshot) so it reaches the index loader inside every task
# build(flair_config) without threading a path through every signature. When it
# is unset, snapshot_dir falls back to the config's snapshot_path.
_SNAPSHOT: Optional[Path] = None
_FROZEN = False


def use_snapshot(path: Optional[str | Path], *, frozen: bool = False) -> None:
    """Point this process at a snapshot folder (None resets to the default).

    frozen=True is a `use_snapshot: yes` run: the encounter index must already be in the
    folder, so the run reuses the stored IDs and never silently re-stitches.
    """
    global _SNAPSHOT, _FROZEN
    _SNAPSHOT = Path(path) if path is not None else None
    _FROZEN = frozen and path is not None
    _INDEX_MEMO.clear()


def snapshot_dir(cfg: dict) -> Path:
    """The snapshot folder: the one set by `use_snapshot`, else the config's
    ``snapshot_path``, else output/<snapshot_name>.

    FLAIR never writes into the CLIF data directory, which may be shared or read-only.
    """
    if _SNAPSHOT is not None:
        return _SNAPSHOT
    if cfg.get("snapshot_path"):
        return Path(cfg["snapshot_path"])
    return Path("output") / snapshot_name(cfg["site"])


class SnapshotError(RuntimeError):
    """The config's use_snapshot / snapshot_path do not match what is on disk."""


def open_snapshot(cfg: dict) -> Path:
    """Apply the config's snapshot rule and point this process at the folder.

      use_snapshot: yes  snapshot_path must already hold encounter_index.parquet;
                         the run reuses the frozen IDs and never re-stitches.
      use_snapshot: no   snapshot_path must NOT already hold a snapshot; a new
                         one is created there by the first cohort build.

    Nothing is ever deleted: an existing snapshot under `no` stops the run so
    the site either switches to `yes` or picks another path.
    """
    snap = Path(cfg["snapshot_path"])
    index = snap / "encounter_index.parquet"
    if cfg["use_snapshot"]:
        if not index.exists():
            raise SnapshotError(
                f"use_snapshot is yes but {snap} has no encounter_index.parquet. "
                f"Point snapshot_path at the snapshot an earlier run created, or set "
                f"use_snapshot: no to create a new one.")
        use_snapshot(snap, frozen=True)
    else:
        if index.exists() or (snap / "hashes.json").exists():
            raise SnapshotError(
                f"Snapshot exists at {snap}. Set use_snapshot: yes to reuse it, or "
                f"change snapshot_path. FLAIR does not delete snapshots.")
        use_snapshot(snap)
    return snap


def _index_path(cfg: dict) -> Path:
    return snapshot_dir(cfg) / "encounter_index.parquet"


def encounter_index_sha256(idx: pl.DataFrame) -> str:
    """Content digest of the frozen IDs — same rows, same hash, on any machine.

    Rows sorted by hospitalization_id, every value cast to its string form, so the
    digest ignores row order, dtype and when/where the parquet was written.
    """
    cols = ["hospitalization_id", JOIN_ID, "patient_id"]
    df = (idx.select(cols).with_columns(pl.all().cast(pl.Utf8))
          .sort(["hospitalization_id", JOIN_ID]))
    return hashlib.sha256(df.write_csv().encode()).hexdigest()


def build_encounter_index(cfg: dict) -> pl.DataFrame:
    """Run clifpy `stitch_encounters` on the FULL hospitalization + ADT set.

    Stitching shifts within `patient_id`, so it must see every hospitalization for
    the relevant patients — not just the ICU subset a task ends up using. Passing
    a pre-filtered frame here would break encounters apart.

    Returns one row per hospitalization_id:
        hospitalization_id, hospitalization_join_id (Utf8), patient_id
    """
    from clifpy.utils.stitching_encounters import stitch_encounters

    # stitch_encounters requires admission_type_category (absent from base_icu_cohort).
    hosp = load_hospitalization(
        cfg,
        columns=["hospitalization_id", "patient_id", "admission_dttm",
                 "discharge_dttm", "age_at_admission",
                 "admission_type_category", "discharge_category"],
    )
    adt = load_adt(cfg)

    # stitch_encounters is pandas-based. clifpy hands us pandas upstream but our
    # loaders convert to polars, so convert back just for this call.
    _, _, mapping = stitch_encounters(
        hospitalization=hosp.to_pandas(),
        adt=adt.to_pandas(),
        time_interval=STITCH_TIME_INTERVAL_HOURS,
    )

    idx = (
        pl.from_pandas(mapping)
        .with_columns([
            pl.col("hospitalization_id").cast(pl.Utf8),
            pl.col("encounter_block").cast(pl.Utf8).alias(JOIN_ID),
        ])
        .select(["hospitalization_id", JOIN_ID])
        .unique(subset=["hospitalization_id"])
    )

    # Carry patient_id for downstream block-level analysis / traceability.
    pat = hosp.select([
        pl.col("hospitalization_id").cast(pl.Utf8),
        pl.col("patient_id").cast(pl.Utf8),
    ]).unique(subset=["hospitalization_id"])

    return idx.join(pat, on="hospitalization_id", how="left")


# Process-level memo for the snapshot index. One task build calls
# load_or_build_encounter_index several times (base cohort, encounter attributes,
# per-table attach) and the parquet can be large, so we read it once per
# (path, mtime) rather than once per call.
_INDEX_MEMO: dict[tuple[str, int], pl.DataFrame] = {}


def load_or_build_encounter_index(cfg: dict) -> pl.DataFrame:
    """Read the snapshot's encounter index, building (and saving) it on first use.

    The first cohort build of a snapshot writes the parquet; every later call and
    every `use_snapshot: yes` run reads it, so the IDs stay frozen even if the CLIF files
    are copied, touched or re-ETL'd. In a frozen (`use_snapshot: yes`) run a missing index
    is an error rather than a fresh stitch.
    """
    path = _index_path(cfg)
    if path.exists():
        key = (str(path), path.stat().st_mtime_ns)
        idx = _INDEX_MEMO.get(key)
        if idx is None:
            idx = pl.read_parquet(path)
            _INDEX_MEMO.clear()          # one live index per process is plenty
            _INDEX_MEMO[key] = idx
        return idx

    if _FROZEN:
        raise FileNotFoundError(
            f"snapshot {path.parent} has no encounter_index.parquet; set snapshot_path "
            f"to the folder a previous `flair load-task` created, or use_snapshot: no.")
    idx = build_encounter_index(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    idx.write_parquet(path)
    return idx


def attach_join_id(df: pl.DataFrame, idx: pl.DataFrame) -> pl.DataFrame:
    """Left-join hospitalization_join_id onto any frame keyed on hospitalization_id.

    A hospitalization_id absent from the index (never stitched) maps to *itself*,
    so the join key is always non-null and a non-stitched stay is its own block.
    """
    mapping = idx.select(["hospitalization_id", JOIN_ID]).unique(subset=["hospitalization_id"])
    out = df.with_columns(pl.col("hospitalization_id").cast(pl.Utf8)).join(
        mapping.with_columns(pl.col("hospitalization_id").cast(pl.Utf8)),
        on="hospitalization_id", how="left",
    )
    return out.with_columns(
        pl.col(JOIN_ID).fill_null(pl.col("hospitalization_id"))
    )


def members_of_joins(idx: pl.DataFrame, join_ids: list[str]) -> list[str]:
    """All member hospitalization_ids of the given stitched encounters.

    A cohort knows its own hospitalization_ids, but one `hospitalization_join_id`
    can stitch several admissions together — and a sibling member may be absent
    from the cohort (e.g. a non-ICU transfer). Pulling data by cohort ids alone
    would silently drop that sibling's events. This resolves each join_id back to
    its FULL member set via the stitch index, so extraction sees the whole
    encounter.

    join_ids absent from the index (never stitched) map to themselves, so the
    returned list always covers the input even for self-blocks. Matched as Utf8.
    """
    wanted = {str(j) for j in join_ids}
    sidx = idx.with_columns(
        pl.col("hospitalization_id").cast(pl.Utf8),
        pl.col(JOIN_ID).cast(pl.Utf8),
    )
    matched = sidx.filter(pl.col(JOIN_ID).is_in(list(wanted)))
    members = set(matched["hospitalization_id"].to_list())
    # Self-fallback: a never-stitched join_id (== its own hospitalization_id) may be
    # absent from the index's join column; add those raw ids so none are lost. Only
    # the unmatched ones, so synthetic block ids never leak into the hosp_id list.
    present = set(matched[JOIN_ID].to_list())
    members |= (wanted - present)
    return sorted(members)


# ===========================================================================
# Part 2 — Train/test split assignment
#
# Every cohort always carries BOTH 'train' and 'test', whether or not the site
# will fit a model, so the cohort and Table 1 schemas are identical across sites.
#
# One rule at every site: 75% of stitched encounters train, 25% test.
#   site == 'mimic'  -> PATIENTS ordered by sha256 of patient_id (dates are
#                       shifted, so the split is random; it is dealt per patient
#                       so no patient is in both arms); the same split wherever
#                       it runs.
#   other site       -> encounters ordered by earliest admission_col: oldest 75%
#                       train, newest 25% test. The benchmark window has already
#                       dropped whole encounters upstream (cohort/clif.py).
# ===========================================================================


def _split_boundary(n: int, train_ratio: float) -> int:
    """Index of the first test group: how many of `n` ordered groups go to train.

    Clamped to [1, n-1] so both arms are non-empty whenever that is possible at
    all. A bare `int(n * train_ratio)` is 0 for n == 1 and for any n below
    1/train_ratio, which hands a small cohort ZERO training rows — the exact
    opposite of this module's "always carries BOTH" contract, and it fails
    silently. n == 1 cannot honour the contract; that lone group goes to train.
    """
    if n <= 1:
        return n
    return min(max(1, int(n * train_ratio)), n - 1)


def _stable_digest(group_id: str) -> str:
    """Version-stable shuffle key: sha256 of the group id string.

    Not `pl.Expr.hash`: polars documents its hash as unstable across releases.
    sha256 of the id string is identical on every machine and every library
    version, so the MIMIC split is the same wherever it runs.
    """
    return hashlib.sha256(str(group_id).encode("utf-8")).hexdigest()


def split_rule(site: str) -> str:
    """How assign_split cuts this site: "patient" (MIMIC, random) or "date"."""
    return "patient" if bool(site) and site.lower() == "mimic" else "date"


def assign_split(cohort: pl.DataFrame, site: str, *,
                 admission_col: str = "admission_dttm",
                 train_ratio: float = 0.75) -> pl.DataFrame:
    """Add a 'split' column: 75% 'train', 25% 'test', at every site.

    Every row of a stitched encounter (`hospitalization_join_id`) lands in the
    same arm, and a cohort without the join id raises. How the cut is made
    depends on the site:

      site == "mimic"  RANDOM, dealt per PATIENT: patients ordered by sha256 of
                       patient_id, first 75% train. Dates are de-identified and
                       shifted, so a random split is the only option — and in a
                       random split a patient in both arms is leakage (a later
                       admission in training, an earlier one in test). A cohort
                       without patient_id, or with a blank one, raises.
      any other site   TEMPORAL, dealt per encounter: earliest `admission_col`
                       per encounter, oldest 75% train, newest 25% test.

    In the temporal split a patient can appear in both arms. That is not
    leakage: their training encounter is in the past, exactly as when the model
    is deployed. The cohort flow reports how many test patients were seen in
    training, and a sensitivity analysis drops them.
    """
    if JOIN_ID not in cohort.columns:
        raise ValueError("assign_split needs hospitalization_join_id: the split is always "
                         "dealt per stitched encounter (attach_join_id first).")
    if bool(site) and site.lower() == "mimic":
        # No fallback to the encounter: that would silently restore the leak.
        # A null, empty or all-space id is not a patient.
        if "patient_id" not in cohort.columns or cohort.select(
                (pl.col("patient_id").cast(pl.Utf8).str.strip_chars().fill_null("") == "")
                .any()).item():
            raise ValueError(
                "assign_split(site='mimic') splits by patient and needs a non-null "
                "patient_id on every row; this cohort has none or has blanks.")
        return _every_row_split(
            _random_split_by_group(cohort, train_ratio, group="patient_id"))
    # Sorting puts a null date first, which would send that encounter to
    # training by accident.
    undated = (cohort.group_by(JOIN_ID).agg(pl.col(admission_col).min().alias("_first"))
               .filter(pl.col("_first").is_null()).height)
    if undated:
        raise ValueError(f"assign_split orders encounters by {admission_col}, and "
                         f"{undated} encounters have none.")
    return _every_row_split(_ratio_split_by_group(cohort, admission_col, train_ratio))


def _every_row_split(out: pl.DataFrame) -> pl.DataFrame:
    """A row with no arm would vanish from every count without an error."""
    # A null split makes is_in() null, and a filter drops null rows without a
    # word, so nulls are counted explicitly.
    lost = out.filter(pl.col("split").is_null()
                      | ~pl.col("split").is_in(["train", "test"])).height
    if lost:
        raise ValueError(f"assign_split left {lost} rows without a train/test arm "
                         "(blank key or blank date?)")
    return out


def _random_split_by_group(cohort: pl.DataFrame, train_ratio: float, *,
                           group: str = JOIN_ID) -> pl.DataFrame:
    """Assign 'train'/'test' once per `group` (patient, or encounter) at RANDOM.

    Used for MIMIC, whose admission dates are de-identified/shifted so temporal
    order carries no meaning. Order is the sha256 digest of the group id (see
    `_stable_digest`), so the split is random-looking yet reproducible across
    runs, machines AND library versions; the first `train_ratio` of the
    digest-ordered groups are 'train'. Never `pl.Expr.hash`, which is not stable
    across polars versions.
    """
    groups = (
        cohort.select(pl.col(group).unique())
        .with_columns(
            pl.col(group).cast(pl.Utf8)
            .map_elements(_stable_digest, return_dtype=pl.Utf8).alias("_h"))
        .sort(["_h", group])
        .with_row_index("_gi")
    )
    boundary = _split_boundary(groups.height, train_ratio)
    groups = groups.with_columns(
        pl.when(pl.col("_gi") < boundary).then(pl.lit("train"))
        .otherwise(pl.lit("test"))
        .alias("split")
    ).select([group, "split"])
    return cohort.join(groups, on=group, how="left")


def _ratio_split_by_group(cohort: pl.DataFrame, order_col: str,
                          train_ratio: float) -> pl.DataFrame:
    """Assign 'train'/'test' once per encounter; broadcast to all its rows.

    Groups are ordered by their earliest `order_col` (then group id) so the split
    is deterministic; the first `train_ratio` of groups are 'train'.
    """

    groups = (
        cohort.group_by(JOIN_ID)
        .agg(pl.col(order_col).min().alias("_g_order"))
        .sort(["_g_order", JOIN_ID])
        .with_row_index("_gi")
    )
    boundary = _split_boundary(groups.height, train_ratio)
    groups = groups.with_columns(
        pl.when(pl.col("_gi") < boundary).then(pl.lit("train"))
        .otherwise(pl.lit("test"))
        .alias("split")
    ).select([JOIN_ID, "split"])
    return cohort.join(groups, on=JOIN_ID, how="left")
