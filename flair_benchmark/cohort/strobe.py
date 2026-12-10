"""STROBE cohort flow — the count left after every inclusion/exclusion step.

Published as `attrition` in Table 1 (`table1.json`, non-PHI folder) at `flair load-task` time, so
each Table 1 carries its own flow record. Like the rest of Table 1 it is
publishable: every count passes through `suppress()`.

The filters themselves stay where they are (cohort/clif.py, cohort/encounter.py,
each task's build()); after each one the frame is piped through `record`, which
appends a step and hands the frame back unchanged:

    cohort = cohort.filter(...).pipe(record, "age >= 18")

Each step carries n_rows plus whichever of n_hospitalizations / n_encounters /
n_patients the frame has a key for, and n_excluded_* versus the previous step on
the same key.

Output (`steps()`, stored as table1["attrition"]):
  [ {"step": str, "n_rows": int, "n_encounters": int, ...,
     "n_excluded_encounters": int, ...}, ... ]
The final split / label counts are Table 1's own by_split / by_label.

Depends on: report/_stats.py (suppression).
Used by: cohort/clif.py, cohort/encounter.py, tasks/*, cli.py `load-task`.
"""

from __future__ import annotations

import contextlib

import polars as pl

from flair_benchmark.report._stats import suppress

# ponytail: module-global, one build() per process (the CLI); pass a list through
# build() if cohorts are ever built concurrently.
_steps: list[dict] = []

_KEYS = {"hospitalization_id": "hospitalizations",
         "hospitalization_join_id": "encounters",
         "patient_id": "patients"}


_outcomes: list[dict] = []
_split: dict = {}
_notes: list[str] = []
_counts: list[dict] = []


def reset() -> None:
    _steps.clear()
    _outcomes.clear()
    _split.clear()
    _notes.clear()
    _counts.clear()


@contextlib.contextmanager
def muted():
    """Run code that calls `record` without changing this build's flow diagram.

    Table 1's site cohort block rebuilds the shared base cohort after the task's
    build(); its steps would otherwise be appended to the task's attrition.
    """
    saved = (list(_steps), list(_outcomes), dict(_split), list(_notes), list(_counts))
    try:
        yield
    finally:
        reset()
        _steps.extend(saved[0])
        _outcomes.extend(saved[1])
        _split.update(saved[2])
        _notes.extend(saved[3])
        _counts.extend(saved[4])


def note(text: str) -> None:
    """Add a footnote to the cohort flow diagram (e.g. code-status coverage).
    The caller is responsible for small-cell suppression inside `text`."""
    _notes.append(text)


def count(label: str, n_encounters: int) -> int | str:
    """Record a side count for table1["flow"]["counts"] (not a cohort step) and
    return it in publishable form: a count below 10 comes back as "<10"."""
    _counts.append({"label": label, "n_encounters": n_encounters})
    return _pub(n_encounters)


def record(df: pl.DataFrame, step: str, *,
           encounter_keyed: bool = False,
           reason: str | None = None,
           box: str | None = None) -> pl.DataFrame:
    """Append the counts of `df` as STROBE step `step`; return `df` unchanged.

    reason  plain-language text for the encounters this step REMOVED; it
            becomes one line in the red exclusion box of the flow diagram.
    box     draw the population remaining after this step as a main box with
            this title. Reasons recorded since the previous main box are
            grouped into one exclusion box beside the arrow into it.

    encounter_keyed=True for frames from `as_encounter_keyed`, whose
    'hospitalization_id' column actually holds the stitched-encounter id.
    """
    counts = {"n_rows": df.height}
    for col, name in _KEYS.items():
        # Once a frame carries the encounter key, its hospitalization_id is a
        # representative member, not a population: count encounters from then on.
        if col == "hospitalization_id" and "hospitalization_join_id" in df.columns:
            continue
        if col in df.columns:
            if encounter_keyed and col == "hospitalization_id":
                name = "encounters"
            counts[f"n_{name}"] = df[col].n_unique()
    _steps.append({"step": step, **counts,
                   **({"reason": reason} if reason else {}),
                   **({"box": box} if box else {})})
    return df


def _pub(n: int) -> int | str:
    return 0 if n == 0 else suppress(n)   # a true zero is not PHI


WITHHELD = "not shown"


def _pub_parts(counts: list[int]) -> list[int | str]:
    """Publishable form of counts that ADD UP TO A PUBLISHED TOTAL.

    Masking one small count alone hides nothing: total minus the others gives
    it back. So when exactly one count is masked, the smallest other non-zero
    count is withheld too (shown as "not shown"), leaving two unknowns. Same
    rule as report/_stats.suppress_confusion. Zeros are never masked.
    """
    out: list[int | str] = [_pub(n) for n in counts]
    masked = [i for i, v in enumerate(out) if isinstance(v, str)]
    if len(masked) == 1:
        rest = [i for i, n in enumerate(counts) if i != masked[0] and n > 0]
        if rest:
            out[min(rest, key=lambda i: counts[i])] = WITHHELD
    return out


def steps(*, suppressed: bool = True) -> list[dict]:
    """Recorded steps with n_excluded_* added.

    suppressed=True (default, what leaves the site): every count < 10 becomes
    "<10". suppressed=False gives the exact counts, for use inside the site only.
    """
    pub = _pub if suppressed else (lambda n: n)
    out, prev = [], {}
    for s in _steps:
        row = {k: s[k] for k in ("step", "reason", "box") if k in s}
        for k, v in s.items():
            if k.startswith("n_"):
                row[k] = pub(v)
        for k, v in s.items():
            if k.startswith("n_") and k != "n_rows" and k in prev:
                row[f"n_excluded_{k[2:]}"] = pub(prev[k] - v)
        out.append(row)
        prev = s
    return out



def outcome(df: pl.DataFrame, title: str,
            categories: list[tuple[str, pl.Expr]]) -> pl.DataFrame:
    """Record the outcome box: encounters per category; return `df` unchanged.

    Each encounter is counted once, in the FIRST category whose expression is
    true for it, so the categories always add up to the analytic cohort. Daily
    tasks have many rows per encounter; the expressions must be constant within
    an encounter (they describe its final disposition).
    """
    key = "hospitalization_join_id"
    enc = df.group_by(key).agg(pl.all().first())
    remaining, counts = enc, []
    for label, expr in categories:
        hit = remaining.filter(expr.fill_null(False))
        counts.append({"label": label, "n_encounters": hit.height})
        remaining = remaining.filter(~expr.fill_null(False))
    if remaining.height:
        raise ValueError(f"outcome categories miss {remaining.height} encounters: "
                         "the last category must catch everything left")
    _outcomes.append({"title": title, "categories": counts})
    return df


def outcomes(*, suppressed: bool = True) -> list[dict]:
    """Recorded outcome boxes; counts < 10 suppressed unless suppressed=False.

    The categories add up to the analytic cohort, so suppression is applied to
    the group as a whole (see _pub_parts).
    """
    result = []
    for o in _outcomes:
        raw = [c["n_encounters"] for c in o["categories"]]
        shown = _pub_parts(raw) if suppressed else raw
        result.append({"title": o["title"],
                       "categories": [{**c, "n_encounters": n}
                                      for c, n in zip(o["categories"], shown)]})
    return result


def split_summary(df: pl.DataFrame, label: str, *, rule: str) -> pl.DataFrame:
    """Record the training / test boxes; return `df` unchanged.

    rule  "patient" (MIMIC: random, dealt per patient) or "date" (other sites:
          temporal). Per arm: encounters, patients, prediction rows, events
          (encounters whose label is 1), and for the test arm the number of
          patients who also have a training encounter — 0 by construction for
          "patient"; for "date" it is reported, not hidden (see assign_split).
    """
    key, pid = "hospitalization_join_id", "patient_id"
    train_patients = set(df.filter(pl.col("split") == "train")[pid].to_list())
    _split.clear()
    _split["rule"] = rule
    for arm in ("train", "test"):
        part = df.filter(pl.col("split") == arm)
        counts = {
            "n_encounters": part[key].n_unique(),
            "n_patients": part[pid].n_unique(),
            "n_rows": part.height,
            "n_events": part.filter(pl.col(label) == 1)[key].n_unique(),
        }
        if arm == "test":
            counts["n_patients_also_in_train"] = len(
                set(part[pid].to_list()) & train_patients)
        _split[arm] = counts
    return df


def flow(*, suppressed: bool = True) -> dict:
    """Outcome and split boxes for table1["flow"] (the attrition is steps())."""
    split = {k: (dict(arm) if isinstance(arm, dict) else arm) for k, arm in _split.items()}
    if suppressed and "train" in split:
        # train + test add up to a published total for each of these counts
        for key in ("n_encounters", "n_patients", "n_rows", "n_events"):
            split["train"][key], split["test"][key] = _pub_parts(
                [_split["train"][key], _split["test"][key]])
        overlap = _pub(_split["test"]["n_patients_also_in_train"])
        split["test"]["n_patients_also_in_train"] = overlap
        # Training patients + test patients - overlap = cohort patients, and
        # the cohort patients are published. A masked overlap is hidden only
        # if one arm's patient count is withheld too.
        arms = [a for a in ("train", "test") if isinstance(split[a]["n_patients"], int)]
        if isinstance(overlap, str) and len(arms) == 2:
            split[min(arms, key=lambda a: split[a]["n_patients"])]["n_patients"] = WITHHELD
    pub = _pub if suppressed else (lambda n: n)
    return {"outcomes": outcomes(suppressed=suppressed), "split": split,
            "notes": list(_notes),
            "counts": [{**c, "n_encounters": pub(c["n_encounters"])} for c in _counts]}
