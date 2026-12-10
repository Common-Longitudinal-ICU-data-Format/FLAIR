"""Work out WHICH hospitalizations to load, and HOW FAR FORWARD to read.

Two questions every extractor must answer before touching CLIF, and getting
either wrong is a silent correctness bug rather than a crash.

WHICH: task cohorts are emitted at stitched-encounter grain. A cohort row carries
one representative raw hospitalization_id, but the encounter can include sibling
hospitalizations that have no prediction row of their own. Loading only the
cohort's own ids would silently drop those siblings' events, so the id set is
expanded back through the stitch index.

HOW FAR: the prediction-time bound is applied at hospitalization_join_id grain, not
per row — see `feature_scope` for why the widest row in a block governs. This is
a LOADING bound, not the leakage guard: a caller that stops here and feeds the
result to a model has leaked, because an early prediction row of a multi-window
encounter sees the last window's events.

Depends on: cohort/stitch.py.
Used by: features/extractors.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from flair_benchmark.cohort.stitch import (
    JOIN_ID,
    attach_join_id,
    load_or_build_encounter_index,
    members_of_joins,
)

HORIZON_COL = "end_time"


@dataclass(frozen=True)
class FeatureScope:
    index: pl.DataFrame
    horizons: pl.DataFrame
    hospitalization_ids: list[str]


def feature_scope(
    task_df: pl.DataFrame,
    clif_cfg: dict,
    *,
    require_horizon: bool = True,
) -> FeatureScope:
    """Return expanded member hospitalizations + join-level horizons.

    ``hospitalization_ids`` is the full raw hospitalization set to load from CLIF.
    ``horizons`` has one row per hospitalization_join_id and, in ``end_time``, the
    last instant whose data may be used — ``max(prediction_dttm)`` over the block.
    prediction_dttm is the prediction time and the only data boundary: data at or
    before it may be used, nothing after it (see ``tasks/_finalize.py``).

    Callers filter INCLUSIVELY against it (``time <= end_time``); a task that needs
    an earlier boundary moves prediction_dttm itself, not the comparison.
    """
    idx = load_or_build_encounter_index(clif_cfg)

    df = task_df.with_columns(pl.col("hospitalization_id").cast(pl.Utf8))
    if JOIN_ID not in df.columns:
        df = attach_join_id(df, idx)
    df = df.with_columns(pl.col(JOIN_ID).cast(pl.Utf8))

    join_ids = df.select(JOIN_ID).unique()[JOIN_ID].to_list()
    hosp_ids = members_of_joins(idx, join_ids)

    if "prediction_dttm" in df.columns:
        # max() over the join block: end_time is a LOADING bound for the whole
        # encounter (the per-prediction cut at each row's own prediction_dttm
        # happens downstream in the featurizer), so the latest row governs.
        horizons = df.group_by(JOIN_ID).agg(pl.col("prediction_dttm").max().alias(HORIZON_COL))
    elif require_horizon:
        raise ValueError("feature extraction requires prediction_dttm in task_df")
    else:
        horizons = pl.DataFrame(schema={JOIN_ID: pl.Utf8, HORIZON_COL: pl.Datetime("us")})

    return FeatureScope(index=idx, horizons=horizons, hospitalization_ids=hosp_ids)
