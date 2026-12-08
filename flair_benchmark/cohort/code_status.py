"""Code status in effect at a moment — the one place FLAIR reads CLIF code_status.

Used by icu_readmission (status at the ICU -> ward transfer) and
extubation_failure_24h (status at the extubation). Both apply the same rule,
agreed for the paper (docs/adr/0001-cohort-definitions.md):

  * Only COMFORT CARE excludes: the CLIF 2.1 mCIDE code_status_category "AND"
    (allow natural death), and no other spelling. Every other CLIF category
    (DNR, DNAR, UDNR, DNR/DNI, DNAR/DNI, DNI_only, Full, Presume Full, Other)
    stays in the cohort: those patients can still be readmitted or reintubated,
    and they still benefit from the decision the model supports. Mapping a
    site's own wording ("comfort measures only", "CMO") to "AND" is the site
    ETL's job, as CLIF requires; tests/test_clif_mcide.py pins the values.
  * The status that counts is the most recent entry starting at or before the
    moment, within the current encounter. A change to comfort care AFTER the
    moment is part of the outcome, not eligibility (it is not known yet).
  * An entry from an earlier admission never carries over.
  * Two entries at the same timestamp: comfort care wins (the result must not
    depend on row order, and the more restrictive order is the safer reading).
  * No entry, or a site without the table, counts as full code. The flow
    diagram says how many encounters had a recorded status
    (`note_code_status_coverage`). A table that exists but cannot be read
    stops the build: guessing "full code" would silently change the cohort.

CLIF 2.1 code_status is patient-keyed (patient_id, start_dttm,
code_status_category) and has no end time. `load_code_status` reads exactly that
shape; a table without those columns is not CLIF 2.1 and stops the build.

Depends on: cohort/clif.py (loaders).
Used by: tasks/icu_readmission.py, tasks/extubation_failure_24h.py.
"""

from __future__ import annotations

import warnings

import polars as pl

COMFORT_CARE_CATEGORY = "AND"      # CLIF 2.1 mCIDE: allow natural death
# code_status_name wording that reads as comfort care. Never used to exclude
# anyone: only to report records a site filed under another category.
_COMFORT_NAME = r"(?i)\bcomfort|\bcmo\b|natural death"
_REQUIRED = ("patient_id", "start_dttm", "code_status_category")

_SCHEMA = {"patient_id": pl.Utf8, "start_dttm": pl.Datetime("us"),
           "code_status_category": pl.Utf8}


def empty_code_status() -> pl.DataFrame:
    return pl.DataFrame(schema=_SCHEMA)


def load_code_status(cfg: dict, patient_ids: list[str]) -> pl.DataFrame:
    """CLIF code_status for these patients, as [patient_id, start_dttm, category].

    Returns an empty frame (everyone counts as full code) when the site has no
    code_status table; a warning says so, and the flow diagram notes it. Any
    other read error is raised.
    """
    from clifpy.tables import CodeStatus

    from flair_benchmark.cohort.clif import _load, check_mcide
    try:
        raw = _load(CodeStatus, cfg)
    except FileNotFoundError:   # the site has no table; anything else is raised
        warnings.warn("no code_status table at this site; every encounter counts "
                      "as full code", stacklevel=2)
        return empty_code_status()
    # Checked before the empty return: an empty table in the wrong shape is a
    # broken extract, not an absent table.
    missing = [c for c in _REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"code_status is not CLIF 2.1: missing {missing} "
                         f"(found {raw.columns}).")
    if raw.height == 0:
        return empty_code_status()
    check_mcide(raw, "code_status", "code_status_category")
    _report_comfort_care_outside_AND(raw)
    wanted = {str(p) for p in patient_ids}
    return (
        raw.select([
            pl.col("patient_id").cast(pl.Utf8),
            pl.col("start_dttm").cast(pl.Datetime("us")),
            pl.col("code_status_category").cast(pl.Utf8),
        ])
        .filter(pl.col("patient_id").is_in(wanted) & pl.col("start_dttm").is_not_null())
    )


def _is_comfort_care() -> pl.Expr:
    """code_status_category is CLIF "AND", in any letter case."""
    from flair_benchmark.cohort.clif import norm_category
    return (norm_category("code_status_category")
            == COMFORT_CARE_CATEGORY.lower()).fill_null(False)


def _report_comfort_care_outside_AND(raw: pl.DataFrame) -> None:
    """Warn, and footnote the flow diagram, when records whose code_status_name
    reads as comfort care are filed under a category other than AND.

    CLIF 2.1 is not consistent here. The data dictionary (clif-icu.com) says a
    comfort-measures-only order maps to allow natural death; the 2.1 mCIDE CSV
    lists "Comfort Measures Only" as an example of "Other" (CLIF 3.0 moved it to
    "and"). The rule stays exact: only AND excludes. This makes the gap visible
    so the site can remap. Nothing is excluded on the name.
    """
    if "code_status_name" not in raw.columns:
        return
    filed = (
        raw.filter(pl.col("code_status_name").cast(pl.Utf8).str.contains(_COMFORT_NAME)
                   & ~_is_comfort_care())
        .select(pl.col("code_status_category").cast(pl.Utf8).str.strip_chars()
                .alias("c"))["c"].drop_nulls().unique().sort().to_list()
    )
    if not filed:
        return
    from flair_benchmark.cohort import strobe
    warnings.warn(
        "code_status has records named as comfort care that are not coded AND "
        f"(filed under {filed}). They are NOT excluded as comfort care. CLIF maps "
        "comfort-measures-only orders to AND: remap them in the site ETL.",
        stacklevel=3)
    strobe.note("Some code status records named as comfort care are not coded AND "
                "at this site. Those encounters were not excluded.")


def flag_comfort_care(df: pl.DataFrame, code_status: pl.DataFrame, *,
                      at: str, since: str) -> pl.DataFrame:
    """Add `comfort_care` (bool) and `code_status_recorded` (bool) to each row.

    df needs patient_id plus the two datetime columns named by `at` (the moment
    the status must hold, e.g. the transfer) and `since` (start of the current
    encounter; earlier entries are ignored).
    """
    if code_status.height == 0:            # no table at this site: all full code
        return df.with_columns([pl.lit(False).alias("comfort_care"),
                                pl.lit(False).alias("code_status_recorded")])
    rows = df.with_row_index("_row")
    cs = code_status.with_columns(pl.col("patient_id").cast(pl.Utf8))
    latest = (
        rows.select(["_row", pl.col("patient_id").cast(pl.Utf8), at, since])
        .join(cs, on="patient_id", how="inner")
        .filter((pl.col("start_dttm") >= pl.col(since))
                & (pl.col("start_dttm") <= pl.col(at)))
        .with_columns(_is_comfort_care().alias("_comfort"))
        # latest entry; on a timestamp tie comfort care sorts last, so it wins
        .sort(["start_dttm", "_comfort"])
        .group_by("_row")
        .agg(pl.col("_comfort").last())
    )
    return (
        rows.join(latest, on="_row", how="left")
        .with_columns([
            pl.col("_comfort").fill_null(False).alias("comfort_care"),
            pl.col("_comfort").is_not_null().alias("code_status_recorded"),
        ])
        .drop(["_row", "_comfort"])
    )


def note_code_status_coverage(df: pl.DataFrame, *, table_present: bool) -> pl.DataFrame:
    """Footnote the flow diagram with how many encounters had a code status.

    Call it on the output of `flag_comfort_care`, BEFORE filtering on
    comfort_care. Sites differ a lot in code-status charting; without this note
    a reader cannot tell "nobody was on comfort care" from "nothing was charted".
    The note itself never prints a count below 10. It does print the total
    before the comfort-care filter, and the box after the filter is exact, so
    a masked comfort-care exclusion can be found by subtraction. That is the
    accepted stepwise-count limitation (ADR section 8).
    """
    from flair_benchmark.cohort.strobe import note
    from flair_benchmark.report._stats import MIN_CELL_COUNT as SMALL_CELL

    if not table_present:
        note("This site has no code status records, so the comfort-care exclusion "
             "was not applied.")
        return df
    enc = df.unique("hospitalization_join_id")
    total, recorded = enc.height, int(enc["code_status_recorded"].sum())
    missing = total - recorded
    if total < SMALL_CELL:     # the diagram masks this cohort size; so does the note
        note("Code status coverage is not shown because the cohort has fewer than "
             f"{SMALL_CELL} encounters. Encounters without a recorded code status were "
             "treated as full code.")
        return df
    if 0 < missing < SMALL_CELL:
        covered = f"all but <{SMALL_CELL} of {total:,}"
    elif 0 < recorded < SMALL_CELL:
        covered = f"<{SMALL_CELL} of {total:,}"
    else:
        covered = f"{recorded:,} of {total:,}"
    note(f"Code status was recorded for {covered} encounters at the prediction time. "
         "Encounters without a recorded code status were treated as full code.")
    return df
