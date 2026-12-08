"""Detect clinical events per hospitalization by reading one CLIF table.

Two detectors that share a shape: each takes a raw CLIF table, works out *when
something clinically meaningful happened* to each hospitalization, and returns a
small frame keyed on hospitalization_id. Neither touches the other; they live
together because they are the same kind of thing and are used the same way.

  Part 1  compute_readmission_timing(adt)   — ADT               -> ICU readmission
  Part 2  detect_imv_episodes(resp)         — RespiratorySupport -> IMV episodes

The shared non-obvious point: a CLIF row is a *sample*, not an event. A single
ADT row is a bed assignment and a single RespiratorySupport row is a device
status, so neither can be read literally. Part 1 merges consecutive rows into
stays; Part 2 confirms transitions against a forward consensus window. Both exist
because the naive row-by-row reading produces clinically wrong answers.

Depends on: polars only — callers pass the already-loaded CLIF frame.
Used by: tasks/icu_readmission.py, tasks/extubation_failure_24h.py,
         cohort/encounter.py.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from flair_benchmark.cohort.clif import norm_category

# ===========================================================================
# Part 1 — Unplanned ICU readmission timing (from the ADT table)
#
# Per hospitalization: the first ICU stay window, WHERE the patient went when
# they left it (first_destination), and whether they return to the ICU during
# the SAME hospitalization.
#
# A trip through procedural, radiology, or dialysis locations is not a move out
# of the ICU: when it sits between two ICU groups it is dropped and the two ICU
# stays merge into one, and when it sits right after the ICU it is skipped when
# reading first_destination (ICU -> CT -> ward has destination "Ward").
# icu_readmission requires a Ward segment between the first ICU and a later
# ICU; that changes only which return supplies second_icu_start_time.
#
# Steps:
#   1. Map raw location_category to a coarse std_location via LOCATION_MAPPING.
#   2. Merge consecutive equivalent-location rows into one location group. All
#      allowed ICU-gap locations are equivalent so mixed allowed gaps form one run.
#   3. Drop allowed gap GROUPS sandwiched between two ICU groups (planned), then
#      re-merge so the ICU groups either side become one stay.
#   4. The 1st merged ICU group gives first_icu_start/end_time. By default the 2nd
#      ICU group is the readmission; Task 5 selects the first later ICU with a Ward
#      group between it and the first ICU.
#   5. Relative to the FIRST (index) ICU stay only:
#        has_post_index_adt  any location group after the index ICU stay (False
#                            = discharged / no data after the index ICU stay)
#        first_destination   std_location of the first group after the index ICU
#                            stay that is not a procedural/radiology/dialysis
#                            trip ("Ward", "Stepdown", "ER", "Other"; null when
#                            nothing follows). Known at the moment of transfer,
#                            so it is a legitimate eligibility criterion.
#
# Step order matters: merging BEFORE the allowed-gap drop is what lets a trip
# charted as several allowed categories be recognised as one interval. Dropping
# first only ever matches a single-row trip, so a multi-row excursion would read
# as an unplanned ICU readmission.
# ===========================================================================

# Canonical CLIF categories that may occur, in any contiguous combination,
# between two ICU segments without creating an ICU readmission.
ALLOWED_ICU_GAP_LOCATIONS = frozenset({"Procedural", "Radiology", "Dialysis"})

# Coarse location buckets. Anything not explicitly relevant becomes "Other".
# Step-down keeps its own bucket so the cohort flow can count it: a patient
# whose first stop after the ICU is step-down is not eligible for the
# readmission task (readmission is defined as a ward -> ICU transfer).
LOCATION_MAPPING = {
    "icu": "ICU",
    "ward": "Ward",
    "ed": "ER",
    "procedural": "Procedural",
    "stepdown": "Stepdown",
    "l&d": "Other",
    "hospice": "Other",
    "psych": "Other",
    "rehab": "Other",
    "radiology": "Radiology",
    "dialysis": "Dialysis",
    "other": "Other",
}

_READMISSION_SCHEMA = {
    "hospitalization_id": pl.Utf8,
    "first_icu_start_time": pl.Datetime,
    "first_icu_end_time": pl.Datetime,
    "second_icu_start_time": pl.Datetime,
    "has_post_index_adt": pl.Boolean,
    "first_destination": pl.Utf8,
}


def _empty_readmission_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=_READMISSION_SCHEMA)


def _merge_runs(df: pl.DataFrame) -> pl.DataFrame:
    """Collapse consecutive equivalent-location rows of a hospitalization into one.

    Returns [hospitalization_id, in_dttm, out_dttm, std_location] sorted by time,
    where in/out span the whole run. Allowed ICU-gap locations are equivalent, so
    mixed radiology/dialysis/procedural rows become one run. Runs twice in the
    readmission pipeline: once on raw ADT rows, once after allowed gaps are removed.
    """
    previous_location = pl.col("std_location").shift(1).over("hospitalization_id")
    same_run = (
        (pl.col("std_location") == previous_location)
        | (
            pl.col("std_location").is_in(ALLOWED_ICU_GAP_LOCATIONS)
            & previous_location.is_in(ALLOWED_ICU_GAP_LOCATIONS)
        )
    )
    df = df.sort(["hospitalization_id", "in_dttm"]).with_columns(
        (~same_run)
        .fill_null(True)
        .cum_sum()
        .over("hospitalization_id")
        .alias("_group")
    )
    return (
        df.group_by(["hospitalization_id", "_group"])
        .agg([
            pl.col("in_dttm").min().alias("in_dttm"),
            pl.col("out_dttm").max().alias("out_dttm"),
            pl.col("std_location").first().alias("std_location"),
        ])
        .sort(["hospitalization_id", "in_dttm"])
        .drop("_group")
    )


def compute_readmission_timing(
    adt: pl.DataFrame,
    *,
    require_ward_return: bool = False,
) -> pl.DataFrame:
    """One row per hospitalization_id with unplanned-readmission timing.

    Columns returned:
      hospitalization_id, first_icu_start_time, first_icu_end_time,
      second_icu_start_time (null if no readmission),
      has_post_index_adt (bool), first_destination (str | null)

    When require_ward_return is true, second_icu_start_time is the first later ICU
    with an intervening Ward (an unplanned ICU readmission). The first ICU timing
    and the flags do not depend on it.
    """
    if adt.height == 0:
        return _empty_readmission_frame()

    # 1. Standardize location categories. replace_STRICT with a default, not
    #    plain .replace(): the latter leaves an unmapped value UNCHANGED, so a
    #    site-local location string would survive as itself instead of becoming
    #    "Other" — and the docstring above would be a lie the day a site charts
    #    something outside the mCIDE set.
    adt = adt.with_columns(
        norm_category("location_category")
        .replace_strict(LOCATION_MAPPING, default="Other")
        .alias("std_location")
    ).sort(["hospitalization_id", "in_dttm"])

    # 2. Merge consecutive equivalent-location rows into location groups.
    merged = _merge_runs(adt)

    # 3. Drop allowed gap GROUPS sandwiched between two ICU groups (planned), then
    #    re-merge — the two ICU groups either side are now adjacent and must become
    #    one stay, or the second would read as a readmission.
    merged = merged.with_columns([
        pl.col("std_location").shift(1).over("hospitalization_id").alias("_prev"),
        pl.col("std_location").shift(-1).over("hospitalization_id").alias("_next"),
    ])
    merged = merged.filter(
        ~(
            pl.col("std_location").is_in(ALLOWED_ICU_GAP_LOCATIONS)
            & (pl.col("_prev") == "ICU")
            & (pl.col("_next") == "ICU")
        )
    ).drop(["_prev", "_next"])

    if merged.height == 0:
        return _empty_readmission_frame()

    merged = _merge_runs(merged)

    merged = merged.with_columns(
        pl.col("in_dttm").rank("ordinal").over("hospitalization_id").alias("_loc_rank")
    )

    # 4. First and second ICU groups (after merging).
    icu = merged.filter(pl.col("std_location") == "ICU").with_columns(
        pl.col("in_dttm").rank("ordinal").over("hospitalization_id").alias("_icu_rank")
    )

    first_icu = icu.filter(pl.col("_icu_rank") == 1).select([
        "hospitalization_id",
        pl.col("in_dttm").alias("first_icu_start_time"),
        pl.col("out_dttm").alias("first_icu_end_time"),
        pl.col("_loc_rank").alias("_first_icu_loc_rank"),
    ])
    ranks = first_icu.select(["hospitalization_id", "_first_icu_loc_rank"])

    # First Ward group after the index ICU stay.
    first_ward = (
        merged.filter(pl.col("std_location") == "Ward")
        .join(ranks, on="hospitalization_id", how="inner")
        .filter(pl.col("_loc_rank") > pl.col("_first_icu_loc_rank"))
        .group_by("hospitalization_id")
        .agg(pl.col("_loc_rank").min().alias("_first_ward_loc_rank"))
    )
    # Where the patient went when they left the index ICU stay: the first later
    # group that is not a procedural/radiology/dialysis trip.
    first_destination = (
        merged.join(ranks, on="hospitalization_id", how="inner")
        .filter(pl.col("_loc_rank") > pl.col("_first_icu_loc_rank"))
        .filter(~pl.col("std_location").is_in(ALLOWED_ICU_GAP_LOCATIONS))
        .group_by("hospitalization_id")
        .agg(pl.col("std_location").sort_by("_loc_rank").first()
             .alias("first_destination"))
    )
    # Next ICU group after the index stay (whatever lies between).
    next_icu = icu.filter(pl.col("_icu_rank") == 2).select([
        "hospitalization_id",
        pl.col("in_dttm").alias("_next_icu_start"),
    ])
    if require_ward_return:
        second_icu = (
            icu.filter(pl.col("_icu_rank") > 1)
            .join(first_ward, on="hospitalization_id", how="inner")
            .filter(pl.col("_loc_rank") > pl.col("_first_ward_loc_rank"))
            .group_by("hospitalization_id")
            .agg(pl.col("in_dttm").min().alias("second_icu_start_time"))
        )
    else:
        second_icu = next_icu.select([
            "hospitalization_id",
            pl.col("_next_icu_start").alias("second_icu_start_time"),
        ])

    # 5. Flags relative to the index ICU stay.
    last_rank = merged.group_by("hospitalization_id").agg(
        pl.col("_loc_rank").max().alias("_last_loc_rank"))

    result = (
        first_icu
        .join(second_icu, on="hospitalization_id", how="left")
        .join(last_rank, on="hospitalization_id", how="left")
        .join(first_destination, on="hospitalization_id", how="left")
        .with_columns(
            (pl.col("_last_loc_rank") > pl.col("_first_icu_loc_rank"))
                .fill_null(False).alias("has_post_index_adt"),
        )
        .select(list(_READMISSION_SCHEMA))
    )
    return result


# ===========================================================================
# Part 2 — Confirmed invasive-mechanical-ventilation (IMV) episodes
#
# Pattern from the CLIF SAT/SBT analysis: a RespiratorySupport row is a
# device-status sample, not a clinical event. A single misclassified row (a brief
# sensor disconnect, a vent swap, a transient downgrade) must not be counted as
# an intubation or an extubation. So every transition is confirmed against a
# FORWARD CONSENSUS WINDOW:
#
#   - an IMV start counts only if no tube-out row follows within INTUB_WINDOW_MIN
#   - an extubation closes an episode only if no IMV row follows within
#     EXTUB_WINDOW_MIN. Known cost: a real reintubation inside that window is
#     not seen as one (the episode simply continues).
#
# What each row means:
#   - device_category IMV                      on the ventilator
#   - device_category in TUBE_IS_OUT           the tube is out
#   - "Other", or Trach Collar without the     skipped: not evidence either way
#     tracheostomy flag                        (a T-piece trial keeps the tube in)
#   - tracheostomy flag = 1 (any device)       tracheostomy
#
# A tracheostomy row closes any open episode and stops further counting for that
# hospitalization. If it comes before any IMV row, the patient is flagged as a
# pre-existing trach.
# ===========================================================================

INTUB_WINDOW_MIN_DEFAULT = 15
EXTUB_WINDOW_MIN_DEFAULT = 30

# What one respiratory row says about the airway.
_OFF, _IMV, _SKIP_UNKNOWN, _SKIP_COLLAR = 0, 1, 2, 3

# CLIF 2.1 device categories (lowercased) that mean the tube is out. "other"
# is absent on purpose: an unknown device is not evidence of an extubation
# (CLIF-MIMIC files T-piece breathing trials there). "trach collar" is absent
# too: a tracheostomy is the `tracheostomy` flag, see is_tracheostomy.
TUBE_IS_OUT = frozenset({"nippv", "cpap", "high flow nc", "face mask",
                         "nasal cannula", "room air"})

_EPISODE_COLUMNS = {
    "episode_index": pl.Int32,
    "episode_start_dttm": pl.Datetime,
    "episode_end_dttm": pl.Datetime,
    "is_pre_existing_trach": pl.Boolean,
    # Audit of the FIRST ventilation, the same value on every row of the
    # hospitalization. The extubation task reports them as encounter counts.
    "skipped_unknown_device": pl.Boolean,   # an "Other" row was skipped
    "skipped_trach_collar": pl.Boolean,     # a Trach Collar row without the flag
    "extubation_cancelled": pl.Boolean,     # off the ventilator, back on within the window
}


def is_tracheostomy(resp: pl.DataFrame) -> pl.Expr:
    """True where the CLIF `tracheostomy` flag is 1. That flag alone marks a
    tracheostomy: no device category and no device name is read.

    The column is required by CLIF 2.1. Without it a tracheostomy patient
    coming off the ventilator would be counted as an extubation, so a table
    that lacks it stops the build.
    """
    if "tracheostomy" not in resp.columns:
        raise ValueError(
            "respiratory_support has no `tracheostomy` column. CLIF 2.1 requires "
            "it, and it is the only way a tracheostomy is identified.")
    return pl.col("tracheostomy").cast(pl.Int8, strict=False).fill_null(0) == 1


def report_trach_flag_unused(resp: pl.DataFrame) -> None:
    """Warn, and footnote the flow diagram, when Trach Collar rows exist but the
    tracheostomy flag is never 1.

    That pattern means the site does not fill the flag, so tracheostomy
    patients cannot be identified and may be counted as extubations.
    """
    import warnings

    flagged = resp.select(is_tracheostomy(resp).any()).item()
    collar = resp.select((norm_category("device_category") == "trach collar").any()).item()
    if flagged or not collar:
        return
    from flair_benchmark.cohort import strobe
    warnings.warn(
        "respiratory_support has Trach Collar rows but the tracheostomy flag is "
        "never 1. Tracheostomy patients cannot be identified at this site; fill "
        "the CLIF `tracheostomy` column.", stacklevel=2)
    strobe.note("Tracheostomy collar is recorded at this site but the tracheostomy "
                "flag is never set. Tracheostomy patients could not be identified.")


def _empty_episodes_frame(resp: pl.DataFrame) -> pl.DataFrame:
    hid_dtype = resp.schema.get("hospitalization_id", pl.Utf8)
    return pl.DataFrame(schema={"hospitalization_id": hid_dtype, **_EPISODE_COLUMNS})


def detect_imv_episodes(
    resp: pl.DataFrame,
    intub_window_min: int = INTUB_WINDOW_MIN_DEFAULT,
    extub_window_min: int = EXTUB_WINDOW_MIN_DEFAULT,
) -> pl.DataFrame:
    """Return one row per confirmed IMV episode per hospitalization.

    Input: a RespiratorySupport-shaped DataFrame with columns
      hospitalization_id, recorded_dttm, device_category, tracheostomy
    (the CLIF 0/1 flag; required). Other columns are ignored.

    Output columns:
      hospitalization_id      : str
      episode_index           : int  (1-based per hospitalization)
      episode_start_dttm      : datetime
      episode_end_dttm        : datetime, null only if still on IMV at the end of
                                the record (a trach closes it at the trach time)
      is_pre_existing_trach   : bool, hospitalization-level so it is the same
                                value on every episode of that hospitalization
      skipped_unknown_device, skipped_trach_collar, extubation_cancelled
                              : bool, what happened during the FIRST ventilation
                                (see _EPISODE_COLUMNS)
    """
    if resp.height == 0:
        return _empty_episodes_frame(resp)

    base = resp.select([
        "hospitalization_id",
        "recorded_dttm",
        norm_category("device_category").alias("_dev_lc"),
        is_tracheostomy(resp).alias("_is_trach"),
    ])

    # Every row is one of: on the ventilator, tube out, or skipped.
    base = base.with_columns(
        pl.when(pl.col("_dev_lc") == "imv").then(_IMV)
        .when(pl.col("_dev_lc").is_in(list(TUBE_IS_OUT))).then(_OFF)
        .when(pl.col("_dev_lc") == "trach collar").then(_SKIP_COLLAR)
        .otherwise(_SKIP_UNKNOWN)
        .cast(pl.Int8).alias("_kind")
    ).filter(
        pl.col("recorded_dttm").is_not_null()
        & (pl.col("_dev_lc").is_not_null() | pl.col("_is_trach"))
    ).sort(["hospitalization_id", "recorded_dttm"])

    intub_win = timedelta(minutes=intub_window_min)
    extub_win = timedelta(minutes=extub_window_min)

    episode_rows: list[dict] = []
    for (hosp_id,), grp in base.group_by("hospitalization_id", maintain_order=True):
        rows = grp.select(["recorded_dttm", "_kind", "_is_trach"]).rows()
        times = [r[0] for r in rows]
        kinds = [r[1] for r in rows]
        trachs = [r[2] for r in rows]
        n = len(rows)

        first_imv_idx = next((i for i, k in enumerate(kinds) if k == _IMV), None)
        first_trach_idx = next((i for i, v in enumerate(trachs) if v), None)
        # <=, not <: one row can be both IMV and trach (a trached patient
        # ventilated through the trach). The loop below breaks on the trach
        # sentinel before it can ever open an episode at that index, so a strict
        # < would call this "not pre-existing" and the hospitalization would
        # return NOTHING — no episode and no sentinel row either.
        pre_existing_trach = (
            first_trach_idx is not None
            and (first_imv_idx is None or first_trach_idx <= first_imv_idx)
        )

        episodes: list[tuple] = []  # (start_dttm, end_dttm | None)
        current_start: object = None
        audit = {"skipped_unknown_device": False, "skipped_trach_collar": False,
                 "extubation_cancelled": False}

        for i in range(n):
            if trachs[i]:
                # Trach sentinel: close any open episode at this timestamp, then
                # stop counting for this hospitalization.
                if current_start is not None:
                    episodes.append((current_start, times[i]))
                    current_start = None
                break

            t = times[i]
            kind = kinds[i]
            first_ventilation = current_start is not None and not episodes

            if kind in (_SKIP_UNKNOWN, _SKIP_COLLAR):
                # Not evidence either way: the tube may still be in.
                if first_ventilation:
                    audit["skipped_unknown_device" if kind == _SKIP_UNKNOWN
                          else "skipped_trach_collar"] = True
                continue

            if current_start is None and kind == _IMV:
                # Candidate intubation — open the episode only if no tube-out row
                # contradicts it inside the consensus window.
                deadline = t + intub_win
                contradicted = False
                j = i + 1
                while j < n and times[j] <= deadline:
                    if kinds[j] == _OFF:
                        contradicted = True
                        break
                    j += 1
                if not contradicted:
                    current_start = t

            elif current_start is not None and kind == _OFF:
                # Candidate extubation — close the episode only if no IMV row
                # contradicts it inside the consensus window.
                deadline = t + extub_win
                contradicted = False
                j = i + 1
                while j < n and times[j] <= deadline:
                    if kinds[j] == _IMV:
                        contradicted = True
                        break
                    j += 1
                if not contradicted:
                    episodes.append((current_start, t))
                    current_start = None
                elif first_ventilation:
                    audit["extubation_cancelled"] = True

        if current_start is not None:
            episodes.append((current_start, None))  # still on IMV at end of record

        for idx, (start, end) in enumerate(episodes, start=1):
            episode_rows.append({
                "hospitalization_id": hosp_id,
                "episode_index": idx,
                "episode_start_dttm": start,
                "episode_end_dttm": end,
                "is_pre_existing_trach": pre_existing_trach,
                **audit,
            })

        # Pre-existing trach with no IMV episodes: emit a sentinel row so callers
        # can still filter by hospitalization_id.
        if pre_existing_trach and not episodes:
            episode_rows.append({
                "hospitalization_id": hosp_id,
                "episode_index": 0,
                "episode_start_dttm": None,
                "episode_end_dttm": None,
                "is_pre_existing_trach": True,
                **dict.fromkeys(audit, False),
            })

    if not episode_rows:
        return _empty_episodes_frame(resp)

    return pl.DataFrame(
        episode_rows,
        schema={
            "hospitalization_id": base.schema["hospitalization_id"],
            **_EPISODE_COLUMNS,
        },
    )
