"""Load CLIF tables through clifpy, as polars frames.

The single door between FLAIR and the raw data. Everything downstream —
stitching, tasks, features, Table 1 — reads CLIF through these functions rather
than touching clifpy directly, so cohort filtering, id typing, and the
pandas-to-polars conversion happen in exactly one place.

Each task script imports the small subset it needs:

    from flair_benchmark.cohort.clif import (
        read_flair_config, base_icu_cohort,
        load_hospitalization, load_adt, load_patient,
        load_respiratory_support, load_vitals, load_labs,
        load_medication_admin_intermittent,
        load_medication_admin_continuous,
        pd_to_pl,
    )

Note that clifpy returns tz-aware datetimes typed to cfg["timezone"]; `pd_to_pl`
strips the timezone so every downstream comparison is on naive local wall-clock
time. Mixing a tz-aware timestamp into a cohort built here will raise.

Depends on: clifpy, polars, constants.py (benchmark window).
Used by: cohort/stitch.py, cohort/encounter.py, cohort/table1.py, every task,
         features/_config.py.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import polars as pl

from flair_benchmark.constants import (
    BENCHMARK_WINDOW_END,
    BENCHMARK_WINDOW_START,
    STITCH_TIME_INTERVAL_HOURS,
)


def in_benchmark_window(members: pl.DataFrame) -> list:
    """Join ids whose every member admission_dttm / discharge_dttm lies inside
    [BENCHMARK_WINDOW_START, BENCHMARK_WINDOW_END] (inclusive dates).

    `members`: one row per hospitalization with hospitalization_join_id,
    admission_dttm, discharge_dttm. A null date can't be proven inside, so it
    disqualifies its encounter.
    """
    adm, dis = pl.col("admission_dttm"), pl.col("discharge_dttm")
    return (
        members.group_by("hospitalization_join_id")
        .agg(adm.is_null().any().alias("_null_adm"), dis.is_null().any().alias("_null_dis"),
             adm.min().dt.date().alias("_first"), dis.max().dt.date().alias("_last"))
        .filter(~pl.col("_null_adm") & ~pl.col("_null_dis")
                & (pl.col("_first") >= BENCHMARK_WINDOW_START)
                & (pl.col("_last") <= BENCHMARK_WINDOW_END))
        ["hospitalization_join_id"].to_list()
    )


def site_slug(site: str) -> str:
    """Filesystem-safe site name: lowercase, runs of non-alphanumerics -> '_'."""
    return re.sub(r"[^a-z0-9]+", "_", site.strip().lower()).strip("_")


CONFIG_KEYS = ("site", "data_directory", "filetype", "timezone",
               "output_directory", "use_snapshot", "snapshot_path")


def read_flair_config(path: str) -> dict:
    """Parse a flair_config.yaml file (create one with `flair init-config`).

    Required keys (all of them, no defaults):
      site              site name; 'mimic' for MIMIC-IV
      data_directory    folder holding the CLIF table files
      filetype          parquet | csv
      timezone          site IANA timezone, e.g. US/Eastern
      output_directory  root for <site>_flair_phi/ and <site>_flair_non_phi_for_upload/
      use_snapshot      yes = reuse the snapshot at snapshot_path (must exist);
                        no  = create a new one there (stops if one already exists)
      snapshot_path     snapshot folder (frozen encounter IDs + reference hashes);
                        may live anywhere at the site, not only inside the project
    Relative paths are taken relative to the directory the command runs from.
    """
    import yaml

    if str(path).lower().endswith(".json"):
        raise ValueError(
            f"{path!r} is a JSON config. FLAIR now reads a YAML flair_config: "
            f"run `flair init-config` and copy site/data_directory/filetype/"
            f"timezone into the generated flair_config.yaml.")
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"flair config {path!r} must be a YAML mapping of key: value.")
    if "stitch_time_interval_hours" in cfg:
        # Removed key: the gap is fixed so every site stitches the same encounters.
        # Ignoring it silently would let a site believe its value was applied.
        raise ValueError(
            f"flair config {path!r} sets 'stitch_time_interval_hours', which is no "
            f"longer configurable: stitching is fixed at "
            f"{STITCH_TIME_INTERVAL_HOURS}h (constants.STITCH_TIME_INTERVAL_HOURS). "
            f"Delete the key.")
    if "cache_directory" in cfg:
        raise ValueError(
            f"flair config {path!r} sets 'cache_directory', which was removed: the "
            f"encounter IDs live in the snapshot folder set by 'snapshot_path'. "
            f"Delete the key.")
    missing = [k for k in CONFIG_KEYS if cfg.get(k) is None or cfg.get(k) == ""]
    if missing:
        # Fail loudly. 'site' matters most: the benchmark-window filter is SKIPPED
        # only for site == "mimic" and the split regime is MIMIC-keyed, so a
        # defaulted site would silently empty a MIMIC cohort. 'timezone' has no
        # default because an assumed zone shifts every timestamp (and the 07:00
        # daily prediction time) at any site outside it.
        raise ValueError(
            f"flair config {path!r} is missing required key(s): {', '.join(missing)}. "
            f"Every key in the `flair init-config` template is required.")
    if not isinstance(cfg["use_snapshot"], bool):
        raise ValueError(
            f"flair config {path!r}: 'use_snapshot' must be yes or no, got "
            f"{cfg['use_snapshot']!r}.")
    return {
        "site": str(cfg["site"]),
        "data_directory": str(cfg["data_directory"]),
        "filetype": str(cfg["filetype"]),
        "timezone": str(cfg["timezone"]),
        "output_directory": str(cfg["output_directory"]),
        "use_snapshot": cfg["use_snapshot"],
        "snapshot_path": str(cfg["snapshot_path"]),
    }


def pd_to_pl(pdf) -> pl.DataFrame:
    """Convert a clifpy frame (polars or pandas) to polars, stripping timezone info.

    clifpy attaches site tz to datetime columns; polars-native
    `dt.replace_time_zone(None)` makes all datetimes tz-naive so
    downstream comparisons cannot mix tz-aware and tz-naive values.
    """
    df = pdf if isinstance(pdf, pl.DataFrame) else pl.from_pandas(pdf)
    tz_cols = [
        name for name, dtype in df.schema.items()
        if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None
    ]
    if tz_cols:
        df = df.with_columns([pl.col(c).dt.replace_time_zone(None) for c in tz_cols])
    return df


# The CLIF version this benchmark reads. clifpy 3.x defaults to "3.0".
CLIF_VERSION = "2.1"


# An id that cannot exist in any CLIF table, used to build a filter that matches
# nothing. See `_id_filter`.
_NO_MATCH_ID = "__flair_no_such_id__"


def _id_filter(column: str, ids: Optional[list[str]]) -> Optional[dict]:
    """clifpy ``filters=`` entry for an id list, keeping None and [] distinct.

    ``None``  -> no filter at all: load the whole table.
    ``[]``    -> a filter matching nothing: load an EMPTY table.

    The distinction is the whole point. Writing ``{...} if ids else None`` treats
    an empty list as "no filter", so a caller that found zero matching stays gets
    the entire table back instead of nothing — e.g. a site charting its ICU as
    'micu' yields no icu ids in `base_icu_cohort`, and the adult ICU cohort
    silently becomes every adult inpatient.
    """
    if ids is None:
        return None
    return {column: list(ids) if ids else [_NO_MATCH_ID]}


def norm_category(column: str) -> pl.Expr:
    """A CLIF category column, trimmed and lowercased, ready to compare.

    CLIF 2.1 writes some values in capitals ("AND", "IMV"), some in title case
    ("Expired", "Trach Collar") and some in lower case ("icu"), and sites do not
    always keep that case. Every rule compares through this expression, so
    "Expired", "expired" and " EXPIRED " are one value. Compare against the
    lowercased CLIF value: `norm_category("discharge_category") == "expired"`.
    """
    return pl.col(column).cast(pl.Utf8).str.strip_chars().str.to_lowercase()


def mcide_values(table: str, column: str) -> frozenset[str]:
    """Permissible values of a CLIF 2.1 category column, from clifpy's schema.

    The same lists as the CSV files under mCIDE/ in the CLIF GitHub repository
    at tag v2.1.0; tests/test_clif_mcide.py holds a copy and compares.
    """
    import clifpy
    import yaml

    path = Path(clifpy.__file__).parent / "schemas" / "2.1" / f"{table}_schema.yaml"
    col = next(c for c in yaml.safe_load(path.read_text())["columns"] if c["name"] == column)
    return frozenset(col["permissible_values"])


# Values CLIF 3.0.0 (tagged 2026-12-04) introduced or renamed, for the columns the
# cohort rules read. Only used to recognise a CLIF 3.0 extract and refuse it.
_CLIF_3_NAMES = {
    ("hospitalization", "discharge_category"): {
        "snf", "acute_ip_rehab", "ltach", "acute_care_hosp", "group_home",
        "chemical_dependency", "ama", "assisted_living", "still_admitted",
        "mental_health_hosp"},
    ("adt", "location_category"): {"l_and_d"},
    ("respiratory_support", "device_category"): {
        "hfnc", "face_mask", "trach_collar", "t_piece", "nasal_cannula", "blow_by",
        "room_air"},
}


def check_mcide(df: pl.DataFrame, table: str, column: str) -> pl.DataFrame:
    """Check a category column against the CLIF 2.1 mCIDE list; return df.

    Letter case and surrounding spaces are ignored, as in every rule
    (`norm_category`). Three outcomes:

      * every value is a CLIF 2.1 value: silent;
      * a value is a CLIF 3.0 name ("ltach", "trach_collar"): ValueError. The
        rules match CLIF 2.1 names, so a 3.0 extract would silently lose
        outcomes (no LTAC discharge, no tracheostomy);
      * any other unknown value: a warning that names it. It counts as "other"
        in every rule. Category names are not PHI.
    """
    import warnings

    if column not in df.columns:
        return df
    written = df[column].cast(pl.Utf8).drop_nulls().unique().to_list()
    allowed = {v.strip().lower() for v in mcide_values(table, column)}
    # keyed by the normalised value; reported as the site wrote it
    unknown = {w.strip().lower(): w.strip() for w in written}
    unknown = {k: w for k, w in unknown.items() if k not in allowed}
    clif3 = sorted(set(unknown) & _CLIF_3_NAMES.get((table, column), set()))
    if clif3:
        raise ValueError(
            f"{table}.{column} uses CLIF 3 names {clif3}. This benchmark reads "
            f"CLIF 2.1; build the cohort from a CLIF 2.1 extract.")
    if unknown:
        warnings.warn(f"{table}.{column} has values that are not CLIF 2.1 mCIDE and "
                      f"will not match any label or rule: {sorted(unknown.values())}",
                      stacklevel=2)
    return df


def _load(table_cls, cfg: dict, filters: Optional[dict] = None,
          columns: Optional[list[str]] = None) -> pl.DataFrame:
    """Internal: instantiate a clifpy table class and return a polars DataFrame.

    clifpy 3.x defaults to the CLIF 3.0 schemas; this benchmark reads CLIF 2.1,
    so the version is passed explicitly. `table.data` is clifpy's stored polars
    frame (`table.df` would build a pandas copy).
    """
    table = table_cls.from_file(
        data_directory=cfg["data_directory"],
        filetype=cfg["filetype"],
        timezone=cfg["timezone"],
        filters=filters,
        clif_version=CLIF_VERSION,
    )
    df = pd_to_pl(table.data)
    if columns:
        df = df.select([c for c in columns if c in df.columns])
    return df


def load_hospitalization(cfg: dict, hospitalization_ids: Optional[list[str]] = None,
                         columns: Optional[list[str]] = None) -> pl.DataFrame:
    """clifpy Hospitalization → polars."""
    from clifpy.tables import Hospitalization
    df = _load(Hospitalization, cfg,
               filters=_id_filter("hospitalization_id", hospitalization_ids),
               columns=columns)
    return check_mcide(df, "hospitalization", "discharge_category")


def load_patient(cfg: dict, patient_ids: Optional[list[str]] = None,
                 columns: Optional[list[str]] = None) -> pl.DataFrame:
    """clifpy Patient → polars."""
    from clifpy.tables import Patient
    return _load(Patient, cfg, filters=_id_filter("patient_id", patient_ids),
                 columns=columns)


def load_adt(cfg: dict, hospitalization_ids: Optional[list[str]] = None) -> pl.DataFrame:
    """clifpy Adt → polars."""
    from clifpy.tables import Adt
    df = _load(Adt, cfg, filters=_id_filter("hospitalization_id", hospitalization_ids))
    return check_mcide(df, "adt", "location_category")


def load_respiratory_support(cfg: dict, hospitalization_ids: list[str],
                             device_categories: Optional[list[str]] = None) -> pl.DataFrame:
    """clifpy RespiratorySupport → polars. Long table — always filter by hospitalization_id."""
    from clifpy.tables import RespiratorySupport
    filters: dict = _id_filter("hospitalization_id", hospitalization_ids)
    if device_categories:
        filters["device_category"] = device_categories
    df = _load(RespiratorySupport, cfg, filters=filters)
    return check_mcide(df, "respiratory_support", "device_category")


def load_vitals(cfg: dict, hospitalization_ids: list[str],
                vital_categories: Optional[list[str]] = None) -> pl.DataFrame:
    """clifpy Vitals → polars. Long table — always filter by hospitalization_id.
    Pass vital_categories=None to load all vital categories (used when the
    first-recorded-vital timestamp matters and the category is irrelevant)."""
    from clifpy.tables import Vitals
    filters: dict = _id_filter("hospitalization_id", hospitalization_ids)
    if vital_categories is not None:
        filters["vital_category"] = vital_categories
    return _load(Vitals, cfg, filters=filters)


def load_medication_admin_intermittent(
    cfg: dict,
    hospitalization_ids: list[str],
    med_categories: Optional[list[str]] = None,
    med_groups: Optional[list[str]] = None,
) -> pl.DataFrame:
    """clifpy MedicationAdminIntermittent → polars. Long table — always filter
    by hospitalization_id. Optional med_categories / med_groups are matched
    case-insensitively on the polars side (column + input both lowercased) to
    be robust against site-level casing drift in CLIF mCIDE enum values."""
    from clifpy.tables import MedicationAdminIntermittent
    df = _load(MedicationAdminIntermittent, cfg,
               filters=_id_filter("hospitalization_id", hospitalization_ids))
    if med_categories is not None:
        wanted = [s.lower() for s in med_categories]
        df = df.filter(pl.col("med_category").str.to_lowercase().is_in(wanted))
    if med_groups is not None:
        wanted = [s.lower() for s in med_groups]
        df = df.filter(pl.col("med_group").str.to_lowercase().is_in(wanted))
    return df


def load_medication_admin_continuous(
    cfg: dict,
    hospitalization_ids: list[str],
    med_categories: Optional[list[str]] = None,
    med_groups: Optional[list[str]] = None,
) -> pl.DataFrame:
    """clifpy MedicationAdminContinuous → polars. Long table — always filter
    by hospitalization_id. Optional med_categories / med_groups are matched
    case-insensitively (see load_medication_admin_intermittent)."""
    from clifpy.tables import MedicationAdminContinuous
    df = _load(MedicationAdminContinuous, cfg,
               filters=_id_filter("hospitalization_id", hospitalization_ids))
    if med_categories is not None:
        wanted = [s.lower() for s in med_categories]
        df = df.filter(pl.col("med_category").str.to_lowercase().is_in(wanted))
    if med_groups is not None:
        wanted = [s.lower() for s in med_groups]
        df = df.filter(pl.col("med_group").str.to_lowercase().is_in(wanted))
    return df


def load_labs(cfg: dict, hospitalization_ids: list[str],
              lab_categories: list[str]) -> pl.DataFrame:
    """clifpy Labs → polars. Long table — always filter by hospitalization_id AND lab_category."""
    from clifpy.tables import Labs
    filters = {**_id_filter("hospitalization_id", hospitalization_ids),
               "lab_category": lab_categories}
    return _load(Labs, cfg, filters=filters)


def load_hospital_diagnosis(cfg: dict,
                            hospitalization_ids: Optional[list[str]] = None) -> pl.DataFrame:
    """clifpy HospitalDiagnosis → polars. Filter by hospitalization_id when provided."""
    from clifpy.tables import HospitalDiagnosis
    return _load(HospitalDiagnosis, cfg,
                 filters=_id_filter("hospitalization_id", hospitalization_ids))


def base_icu_cohort(cfg: dict, min_age: int = 18,
                    min_los_days: float = 0.0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build the standard adult ICU base cohort.

    ADT-first approach:
      1. Load ADT, filter to location_category='icu', collect hospitalization_ids.
      2. Load hospitalization filtered to those ids.
      3. Load patient filtered to those patient_ids.
      4. Apply null-date / age / LOS filters.
      5. Stitch, then keep only encounters wholly inside the benchmark window
         (constants.BENCHMARK_WINDOW_*; skipped for site == "mimic").

    Both returned frames carry hospitalization_join_id (the stitched-encounter
    key); the row grain stays one-per-hospitalization_id.

    Returns (cohort, adt) where:
      cohort columns:
        hospitalization_id, hospitalization_join_id, patient_id,
        admission_dttm, discharge_dttm, age_at_admission, sex_category,
        race_category, ethnicity_category, discharge_category, death_dttm
      adt columns: as loaded by clifpy plus hospitalization_join_id, filtered to
        every hospitalization belonging to a cohort encounter — which is a
        SUPERSET of the cohort's own hospitalization_ids.
    """
    from flair_benchmark.cohort.strobe import record

    adt = load_adt(cfg)
    record(adt, "All hospital admissions", box="Hospitalizations")
    icu_hosp_ids = (
        adt.filter(norm_category("location_category") == "icu")
        .select("hospitalization_id")
        .unique()["hospitalization_id"]
        .to_list()
    )

    hosp = load_hospitalization(
        cfg,
        hospitalization_ids=icu_hosp_ids,
        columns=["hospitalization_id", "patient_id", "admission_dttm",
                 "discharge_dttm", "age_at_admission", "discharge_category"],
    ).pipe(record, "Admitted to an ICU", reason="No ICU stay",
           box="Hospitalizations with an ICU stay")

    patient_ids = hosp.select("patient_id").unique()["patient_id"].to_list()
    patient = load_patient(
        cfg,
        patient_ids=patient_ids,
        columns=["patient_id", "sex_category", "race_category",
                 "ethnicity_category", "death_dttm"],
    )

    cohort = (
        hosp.join(patient, on="patient_id", how="inner")
        .pipe(record, "Linked to a patient", reason="No linked patient record")
        .filter(pl.col("admission_dttm").is_not_null()
                & pl.col("discharge_dttm").is_not_null())
        .pipe(record, "Admission and discharge times recorded",
              reason="Missing admission or discharge time")
        .filter(pl.col("age_at_admission") >= min_age)
        .pipe(record, f"Adults (age ≥ {min_age})", reason=f"Younger than {min_age} y")
        .filter(
            ((pl.col("discharge_dttm") - pl.col("admission_dttm")).dt.total_seconds() / 86400.0)
            > min_los_days
        )
        .pipe(record, f"Length of stay over {min_los_days:g} days",
              reason=("Discharged at or before the admission time" if min_los_days == 0
                      else f"Length of stay of {min_los_days:g} days or less"))
        .select([
            "hospitalization_id", "patient_id", "admission_dttm", "discharge_dttm",
            "age_at_admission", "sex_category", "race_category", "ethnicity_category",
            "discharge_category", "death_dttm",
        ])
    )

    # Stitch encounters once (frozen in the snapshot) and tag both frames with the block key.
    from flair_benchmark.cohort.stitch import (
        JOIN_ID,
        attach_join_id,
        load_or_build_encounter_index,
        members_of_joins,
    )
    idx = load_or_build_encounter_index(cfg)
    cohort = attach_join_id(cohort, idx).pipe(
        record, "Admissions < 6 h apart combined into one stay", box="ICU encounters")

    # Benchmark window, before any task logic or the split: drop the WHOLE encounter
    # if any member hospitalization (ICU or not) has a leg outside it.
    if cfg["site"].lower() != "mimic":
        members = load_hospitalization(
            cfg,
            hospitalization_ids=members_of_joins(
                idx, cohort[JOIN_ID].cast(pl.Utf8).unique().to_list()),
            columns=["hospitalization_id", "admission_dttm", "discharge_dttm"],
        )
        kept = in_benchmark_window(attach_join_id(members, idx))
        cohort = cohort.filter(pl.col(JOIN_ID).is_in(kept)).pipe(
            record, f"Admitted and discharged {BENCHMARK_WINDOW_START} "
                    f"to {BENCHMARK_WINDOW_END}",
            reason=f"Admitted or discharged outside {BENCHMARK_WINDOW_START} "
                   f"to {BENCHMARK_WINDOW_END}",
            box="ICU encounters in the benchmark window")

    # Keep ADT at ENCOUNTER grain, not cohort grain. Trimming it to the cohort's
    # own hospitalization_ids would drop sibling admissions that belong to the
    # same stitched encounter but have no cohort row of their own (a non-ICU
    # transfer, say) — and every ADT-based detector downstream reasons over the
    # whole encounter, so it would be reading a partial location history.
    member_ids = members_of_joins(idx, cohort[JOIN_ID].cast(pl.Utf8).unique().to_list())
    adt = attach_join_id(adt, idx).filter(
        pl.col("hospitalization_id").is_in(member_ids)
    )
    return cohort, adt
