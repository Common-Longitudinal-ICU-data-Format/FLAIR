"""Local site-validation PNGs. NEVER exported — only the JSON leaves a site.

Every plot reads the SAME dicts that were written to disk, so a figure can never
show a number the JSON does not contain. If a panel looks wrong, the JSON is
wrong.

  continuous  landmark_auroc / _auprc / _brier / _slope   each pooled number as
                  a function of hospitalization time, CI ribbon, pooled value as
                  a horizontal reference line
              threshold_sweep                             the decision figure

  episodic    roc, pr, calibration, dca, fairness
              threshold_sweep                             the same decision figure

matplotlib is an optional extra; the caller catches ImportError and skips.
"""

from __future__ import annotations

from pathlib import Path

# The decision figure: which metric moves, and how much, as the threshold moves.
# Sensitivity/specificity/PPV/NPV are the four clinical panels; NNE is the
# alarms-per-true-case number a rare-event screener lives or dies by; flag_rate
# is the workload the site has to staff. (bounded: y-axis pinned to [0, 1])
_SWEEP_PANELS = (
    ("sensitivity", "Sensitivity", True),
    ("specificity", "Specificity", True),
    ("ppv", "PPV", True),
    ("npv", "NPV", True),
    ("nne", "NNE (alarms per true case)", False),
    ("flag_rate", "Flag rate (alert workload)", True),
)

_LANDMARK_PANELS = {
    "landmark_auroc": ("auroc", "AUROC", None),
    "landmark_auprc": ("auprc", "AUPRC", None),
    "landmark_brier": ("brier", "Brier score", None),
    "landmark_slope": ("calibration_slope", "Calibration slope", 1.0),
}


def render_pngs(payloads: dict[str, dict], out_dir: Path,
                mode: str) -> list[Path]:
    """Render the mode's figure set. Returns the paths written."""
    plt = _import_plt()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    written: list[Path] = []

    def save(fig, name: str) -> None:
        path = out_dir / name
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    hosp = payloads.get("hospitalization_level", {})
    if mode == "continuous":
        lm = payloads.get("landmark", {})
        for name, (key, title, reference) in _LANDMARK_PANELS.items():
            save(_landmark_fig(lm, key, title, reference, plt), f"{name}.png")
    else:
        overall = payloads.get("overall", {})
        save(_roc_fig(overall, plt), "roc.png")
        save(_pr_fig(overall, plt), "pr.png")
        save(_calibration_fig(overall, plt), "calibration.png")
        save(_dca_fig(hosp, plt), "dca.png")
        save(_fairness_fig(hosp, plt), "fairness.png")
    save(_sweep_fig(hosp, plt), "threshold_sweep.png")
    return written


def _import_plt():
    import matplotlib
    matplotlib.use("Agg")            # headless: no display on a cluster node
    import matplotlib.pyplot as plt
    return plt


# ------------------------------------------------------------------- landmark


def _landmark_fig(lm: dict, key: str, title: str, reference: float | None, plt):
    """One pooled metric as a function of hospitalization time."""
    entries = [e for e in lm.get("by_landmark", []) if e.get(key) is not None]
    unit = (lm.get("metadata") or {}).get("window_unit") or "window"
    fig, ax = plt.subplots(figsize=(7, 4))

    if entries:
        ax.plot([e["hospitalization_time"] for e in entries],
                [e[key] for e in entries],
                marker="o", ms=3, lw=1.6, color="#1f77b4", label=title)
        band = [(e["hospitalization_time"], e[f"{key}_ci"]) for e in entries
                if e.get(f"{key}_ci")]
        if band:
            ax.fill_between([b[0] for b in band], [b[1][0] for b in band],
                            [b[1][1] for b in band], alpha=0.18,
                            color="#1f77b4", lw=0)
        pooled = (lm.get("pooled") or {}).get(key)
        if pooled is not None:
            ci = (lm.get("pooled") or {}).get(f"{key}_ci")
            label = f"pooled = {pooled:.3f}"
            if ci:
                label += f" ({ci[0]:.3f}–{ci[1]:.3f})"
            ax.axhline(pooled, ls="--", lw=1.2, color="#d62728", label=label)
    else:
        ax.text(0.5, 0.5, "no scored landmarks", ha="center", va="center",
                transform=ax.transAxes, color="grey")

    if reference is not None:
        ax.axhline(reference, ls=":", lw=1.0, color="grey",
                   label=f"perfect = {reference:g}")
    ax.set_xlabel(f"Hospitalization time ({unit})")
    ax.set_ylabel(title)
    ax.set_title(f"{title} by hospitalization time")
    ax.grid(alpha=0.25)
    if entries:
        ax.legend(fontsize=8, frameon=False)
    return fig


# ------------------------------------------------------------ episodic curves


def _grid():
    from flair_benchmark.report.overall import GRID
    return GRID


def _roc_fig(overall: dict, plt):
    d = overall.get("discrimination") or {}
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    if d.get("tpr_at_grid"):
        ax.plot(_grid(), d["tpr_at_grid"], lw=1.8, color="#1f77b4")
    ax.plot([0, 1], [0, 1], ls=":", lw=1.0, color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC — {_ci_label('AUROC', d.get('auroc'), d.get('auroc_ci'))}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    return fig


def _pr_fig(overall: dict, plt):
    d = overall.get("discrimination") or {}
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    if d.get("precision_at_grid"):
        ax.plot(_grid(), d["precision_at_grid"], lw=1.8, color="#2ca02c")
    base = d.get("auprc_baseline")
    if base is not None:
        ax.axhline(base, ls=":", lw=1.0, color="grey",
                   label=f"prevalence = {base:.3f}")
        ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR — {_ci_label('AUPRC', d.get('auprc'), d.get('auprc_ci'))}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    return fig


def _calibration_fig(overall: dict, plt):
    """Equal-COUNT reliability points — ten bins spanning the range in use."""
    cal = overall.get("calibration") or {}
    bins = cal.get("quantile_bins") or {}
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    pred = bins.get("bin_pred_prob") or []
    true = bins.get("bin_true_prob") or []
    pts = [(p, t) for p, t in zip(pred, true) if p is not None and t is not None]
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                marker="o", ms=5, lw=1.6, color="#9467bd")
        hi = max(max(p[0] for p in pts), max(p[1] for p in pts)) * 1.1
    else:
        hi = 1.0
        ax.text(0.5, 0.5, "no bin cleared the cell-count floor", ha="center",
                va="center", transform=ax.transAxes, color="grey", fontsize=8)
    ax.plot([0, hi], [0, hi], ls=":", lw=1.0, color="grey")
    bits = []
    if cal.get("slope") is not None:
        bits.append(f"slope {cal['slope']:.2f}")
    if cal.get("intercept") is not None:
        bits.append(f"intercept {cal['intercept']:+.2f}")
    if cal.get("brier") is not None:
        bits.append(f"Brier {cal['brier']:.4f}")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed rate")
    ax.set_title("Calibration — " + ", ".join(bits) if bits
                 else "Calibration")
    ax.grid(alpha=0.25)
    return fig


def _dca_fig(hosp: dict, plt):
    """The decision curve, read straight off the sweep rows."""
    rows = [r for r in hosp.get("by_threshold", [])
            if r.get("net_benefit") is not None]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    if rows:
        x = [r["threshold"] for r in rows]
        ax.plot(x, [r["net_benefit"] for r in rows], lw=1.8,
                color="#1f77b4", label="model")
        band = [(r["threshold"], r["net_benefit_ci"]) for r in rows
                if r.get("net_benefit_ci")]
        if band:
            ax.fill_between([b[0] for b in band], [b[1][0] for b in band],
                            [b[1][1] for b in band], alpha=0.18,
                            color="#1f77b4", lw=0)
        ax.plot(x, [r.get("net_benefit_treat_all") for r in rows], lw=1.2,
                ls="--", color="#d62728", label="treat all")
        ax.axhline(0.0, lw=1.2, ls=":", color="grey", label="treat none")
        # keep the y-axis on the model's scale: treat-all dives toward -inf as
        # t -> 1 and would otherwise flatten the curve that matters.
        ys = [r["net_benefit"] for r in rows]
        ax.set_ylim(min(min(ys), 0.0) - 0.02, max(max(ys), 0.0) + 0.02)
        ax.legend(fontsize=8, frameon=False)
    _mark_clinical(ax, hosp)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve")
    ax.grid(alpha=0.25)
    return fig


def _fairness_fig(hosp: dict, plt):
    """Subgroup AUROC with CIs — does the model rank every group as well?"""
    fair = hosp.get("fairness") or {}
    rows = []
    for col, levels in (fair.get("subgroups") or {}).items():
        for level, block in levels.items():
            if block.get("auroc") is not None:
                rows.append((f"{col.replace('_category', '')}: {level}",
                             block["auroc"], block.get("auroc_ci"),
                             block.get("n")))
    fig, ax = plt.subplots(figsize=(6.4, max(2.6, 0.42 * len(rows) + 1.4)))
    if not rows:
        ax.text(0.5, 0.5, "no demographics on the predictions frame",
                ha="center", va="center", transform=ax.transAxes, color="grey")
        ax.set_axis_off()
        return fig

    ys = list(range(len(rows)))
    ax.errorbar(
        [r[1] for r in rows], ys,
        xerr=[[max(0.0, r[1] - r[2][0]) if r[2] else 0.0 for r in rows],
              [max(0.0, r[2][1] - r[1]) if r[2] else 0.0 for r in rows]],
        fmt="o", ms=5, lw=1.2, color="#1f77b4", ecolor="#8fb8d8", capsize=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r[0]}  (n={r[3]})" for r in rows], fontsize=8)
    ax.axvline(0.5, ls=":", lw=1.0, color="grey")
    ax.set_xlabel("AUROC (95% CI)")
    ax.set_title(f"Subgroup discrimination at threshold "
                 f"{fair.get('at_threshold')}")
    ax.grid(alpha=0.25, axis="x")
    ax.invert_yaxis()
    return fig


# ------------------------------------------------------------ threshold sweep


def _sweep_fig(hosp: dict, plt):
    """THE decision figure: which metric moves, and how much, with threshold."""
    rows = hosp.get("by_threshold", [])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    surface = (hosp.get("metadata") or {}).get("surface", "")
    fig.suptitle(f"Metrics across the threshold sweep ({surface} surface)",
                 fontsize=12)

    for ax, (key, title, bounded) in zip(axes.ravel(), _SWEEP_PANELS):
        pts = [(r["threshold"], r[key]) for r in rows if r.get(key) is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.6,
                    color="#1f77b4")
            # Both endpoints must be numeric. A CI can legitimately be half-open
            # — NNE is 1/PPV, so a PPV bound at zero gives nne_ci = [4.8, None] —
            # and a truthiness test alone lets that through to fill_between,
            # where matplotlib's isfinite raises TypeError on the None.
            band = [(r["threshold"], r[f"{key}_ci"]) for r in rows
                    if r.get(f"{key}_ci")
                    and all(isinstance(b, (int, float)) for b in r[f"{key}_ci"])]
            if band:
                ax.fill_between([b[0] for b in band], [b[1][0] for b in band],
                                [b[1][1] for b in band], alpha=0.18,
                                color="#1f77b4", lw=0)
            if bounded:
                ax.set_ylim(0, 1.02)
            else:
                ax.set_yscale("log")     # NNE spans orders of magnitude
        else:
            ax.text(0.5, 0.5, "not estimable", ha="center", va="center",
                    transform=ax.transAxes, color="grey", fontsize=8)
        _mark_clinical(ax, hosp)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)

    for ax in axes[1]:
        ax.set_xlabel("Threshold")
    for ax in axes[:, 0]:
        ax.set_ylabel("Value")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def _mark_clinical(ax, hosp: dict) -> None:
    """Vertical markers: the shipped policy (red) and where Youden lands (green)."""
    t0 = (hosp.get("metadata") or {}).get("clinical_threshold")
    if t0 is not None:
        ax.axvline(t0, color="#d62728", lw=1.1, ls="--", alpha=0.8)
    youden = next((s for s in hosp.get("selected_thresholds", [])
                   if s.get("rule") == "youden_j"), None)
    if youden and youden.get("threshold") is not None:
        ax.axvline(youden["threshold"], color="#2ca02c", lw=1.1, ls=":",
                   alpha=0.8)


def _ci_label(name: str, value, ci) -> str:
    if value is None:
        return f"{name} n/a"
    if ci:
        return f"{name} {value:.3f} ({ci[0]:.3f}–{ci[1]:.3f})"
    return f"{name} {value:.3f}"


# --------------------------------------------------------------------- STROBE
#
# Written by `flair load-task` next to table1.json (non-PHI folder), drawn only from that
# dict: its `attrition` steps plus by_split / by_label (suppressed cells print as
# "<10" and count as 0 for geometry).

_RETAINED, _EXCLUDED = "#2a78d6", "#eb6834"      # one validated adjacent pair
_INK, _INK_2, _SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def render_strobe_pngs(table1: dict, out_dir: Path) -> list[Path]:
    """Write the cohort flow diagram (strobe.png / .svg / .pdf) and the
    per-step attrition chart (strobe_attrition.png) into out_dir.

    The SVG keeps real text (not outlines), so it can be edited for a journal
    and served on the website; the PDF is vector for the supplement.
    """
    plt = _import_plt()
    written = []
    flow = _flow_fig(table1, plt)
    for name in ("strobe.png", "strobe.svg", "strobe.pdf"):
        path = Path(out_dir) / name
        with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
            flow.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        written.append(path)
    plt.close(flow)
    attrition = _strobe_attrition_fig(table1, plt)
    path = Path(out_dir) / "strobe_attrition.png"
    attrition.savefig(path, dpi=150, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(attrition)
    written.append(path)
    return written


def flow_svg(table1: dict) -> str:
    """The cohort flow diagram as an SVG string (text kept as text)."""
    import io

    plt = _import_plt()
    fig = _flow_fig(table1, plt)
    buf = io.StringIO()
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(buf, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _fmt(v) -> str:
    return f"{v:,}" if isinstance(v, int) else str(v)


def _num(v) -> int:
    return v if isinstance(v, int) else 0


def _unit(step: dict) -> str:
    return "encounters" if "n_encounters" in step else "hospitalizations"


# --------------------------------------------------------------------------- #
# Cohort flow diagram (CONSORT/STROBE style), drawn only from table1:
#   table1["attrition"]  steps recorded by build(); a step with `reason` adds a
#                        line to the exclusion box, a step with `box` starts a
#                        new main box (cohort/strobe.py).
#   table1["flow"]       the outcome box(es) and the training / test boxes.
# Style: the flow diagrams printed by medical journals (JAMA Network house
# style). The count comes first, in bold, then a plain label. Sub-counts are
# indented under their parent. Grey boxes, one grey arrow weight, no colour, no
# bullets, no "n =". Wording has no semicolons.
# Rules, so every site's diagram reads the same:
#   * main boxes: the count in the step's unit, then unique patients, then
#     ICU-days when there is more than one prediction row per encounter;
#   * exclusion rows: encounters (or hospitalizations before stitching).
#     Patient counts are not additive across boxes, so they are not shown;
#   * a criterion that excluded nobody is listed with a count of 0;
#   * joining admissions < 6 h apart is shown as a sub-count of the encounter
#     box, never as an exclusion.
# --------------------------------------------------------------------------- #
_BOX_FILL = "#eef2f6"   # light blue-grey, as in journal flow diagrams
_BOX_EDGE = "#8a96a3"
_ARROW = "#5d6975"
_LINE = 0.19            # inches per text line at 8.6 pt
_W = 8.6                # figure width, inches
_FS = 8.6               # font size, pt
_DIGIT = 0.078          # inches per character of a bold count
_INDENT = 0.2           # inches a sub-row is indented


def _flow_font() -> tuple[str, float]:
    """(font, inches per character for wrapping). Helvetica or Arial where the
    machine has one (the journal look), else matplotlib's own wider font."""
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for f in ("Helvetica Neue", "Helvetica", "Arial", "Liberation Sans"):
        if f in have:
            return f, 0.056
    return "DejaVu Sans", 0.066


def _flow_blocks(table1: dict) -> list[dict]:
    """Turn the recorded steps into the boxes to draw, in order.

    Every box is a list of rows (count, label, level): the count is drawn in
    bold in front of its label, and level 1 rows are indented under the level 0
    row above them.
    """
    blocks, pending, prev_step, prev_unit = [], [], None, None

    def exclusion(items):
        total = (sum(n for _r, n in items)
                 if all(isinstance(n, int) for _r, n in items) else None)
        if len(items) == 1:
            # One reason: one row, as journals print it ("3 Excluded (no ICU stay)").
            r, n = items[0]
            r = r[0].lower() + r[1:] if r[1:2].islower() else r
            return {"kind": "exclude", "items": items,
                    "rows": [(n, f"Excluded ({r})", 0)]}
        return {"kind": "exclude", "items": items,
                "rows": [(total, "Excluded", 0)] + [(n, r, 1) for r, n in items]}

    for i, s in enumerate(table1.get("attrition", [])):
        unit = _unit(s)
        if "reason" in s:
            pending.append((s["reason"], s.get(f"n_excluded_{unit}")))
        if i == 0 or "box" in s:
            carried = None
            if pending and all(n == 0 for _r, n in pending) and blocks \
                    and blocks[-1]["kind"] == "main" and len(blocks) > 1:
                # Nothing excluded between the two boxes: one box, not two
                # identical ones. The criteria are listed with a count of 0 in
                # the exclusion box ABOVE the merged box (they were checked
                # before it); with no box above, they carry to the next one.
                carried = blocks.pop()["merged"]
                if blocks[-1]["kind"] == "exclude":
                    blocks[-1] = exclusion(blocks[-1]["items"] + pending)
                    pending = []
            elif pending:
                blocks.append(exclusion(pending))
                pending = []
            merged = carried
            if merged is None and prev_unit == "hospitalizations" and unit == "encounters" \
                    and prev_step:
                merged = prev_step.get("n_hospitalizations")
            rows = [(s.get(f"n_{unit}"), s.get("box", s["step"]), 0)]
            if merged is not None:
                rows.append((merged, "Hospitalizations, combined if under 6 h apart", 1))
            if "n_patients" in s:
                rows.append((s["n_patients"], "Patients", 1))
            icu_days = (s["n_rows"] if unit == "encounters"
                        and s.get("n_rows") != s.get("n_encounters") else None)
            blocks.append({"kind": "main", "rows": rows, "merged": merged,
                           "icu_days": icu_days})
            prev_unit = unit
        prev_step = s
    if pending:
        blocks.append(exclusion(pending))
    # ICU-days are a property of the analytic cohort only; earlier boxes count
    # hospitalizations, so their row counts would mislead.
    mains = [b for b in blocks if b["kind"] == "main"]
    if mains and mains[-1]["icu_days"] is not None:
        mains[-1]["rows"].append((mains[-1]["icu_days"], "ICU-days", 1))
    flow = table1.get("flow") or {}
    for o in flow.get("outcomes", []):
        cats = o["categories"]
        whole = sum(c["n_encounters"] for c in cats) \
            if all(isinstance(c["n_encounters"], int) for c in cats) else None
        blocks.append({"kind": "outcome", "rows": [(None, o["title"], 0)] + [
            (c["n_encounters"], c["label"] + _pct(c["n_encounters"], whole), 1)
            for c in cats]})
    split = flow.get("split")
    if split:
        arms = []
        # Say which rule made the arms: it differs by site (see assign_split).
        by_date = split.get("rule") == "date"
        labels = (("train", "Training set (earliest 75% of encounters)"),
                  ("test", "Test set (latest 25% of encounters)")) if by_date else (
                  ("train", "Training set (75% of patients, at random)"),
                  ("test", "Test set (25% of patients)"))
        for name, label in labels:
            a = split.get(name, {})
            rows = [(a.get("n_encounters"), label, 0),
                    (a.get("n_patients"), "Patients", 1)]
            if a.get("n_rows") != a.get("n_encounters"):
                rows.append((a.get("n_rows"), "ICU-days", 1))
            rows.append((a.get("n_events"), "Encounters with the outcome"
                         + _pct(a.get("n_events"), a.get("n_encounters")), 1))
            if name == "test":
                # 0 by construction when the split is by patient (MIMIC).
                rows.append((a.get("n_patients_also_in_train"),
                             "Patients also in the training set", 1))
            arms.append(rows)
        blocks.append({"kind": "split", "arms": arms})
    return blocks


def _pct(part, whole) -> str:
    if isinstance(part, int) and isinstance(whole, int) and whole:
        return f" ({100 * part / whole:.1f}%)"
    return ""


def _flow_fig(table1: dict, plt):
    import textwrap

    from matplotlib.patches import Rectangle

    blocks = _flow_blocks(table1)
    font, char = _flow_font()
    mx, mw = 0.25, 3.9                  # main column: left edge, width
    xx, xw = 4.6, _W - 4.6 - 0.2        # exclusion column
    pad = 0.14
    ops = []                            # deferred drawing: (kind, args, kwargs)
    y = 0.6

    def text(x, yy, t, **kw):
        ops.append(("text", (x, yy, t), kw))

    def rect(x, yy, w, h):
        ops.append(("rect", (x, yy, w, h), {}))

    def line(x1, y1, x2, y2, arrow=True):
        ops.append(("line", (x1, y1, x2, y2, arrow), {}))

    def layout(rows, x0, width):
        """Wrap the labels; return (lines to draw, box height)."""
        counts = ["" if n is None else _fmt(n) for n, _t, _l in rows]
        col = max((len(c) for c in counts), default=0) * _DIGIT
        out = []
        for (n, label, level), c in zip(rows, counts):
            edge = x0 + pad + level * _INDENT + col      # right edge of the count
            lx = edge + 0.09 if col else x0 + pad + level * _INDENT
            if n is None:                                # a heading row: no count
                lx = x0 + pad + level * _INDENT
            chars = max(12, int((x0 + width - pad - lx) / char))
            for j, part in enumerate(textwrap.wrap(label, chars) or [label]):
                out.append((edge, c if j == 0 else "", lx, part))
        return out, 0.2 + _LINE * len(out)

    def draw(rows, x0, yy, width):
        lines_, h = layout(rows, x0, width)
        rect(x0, yy, width, h)
        for j, (edge, c, lx, part) in enumerate(lines_):
            ty = yy + 0.19 + j * _LINE
            if c:
                text(edge, ty, c, ha="right", fontweight="bold")
            text(lx, ty, part)
        return h

    flow = table1.get("flow") or {}
    title = flow.get("title") or (table1.get("metadata") or {}).get("task", "")
    site = flow.get("site")
    if site:
        # The config writes site names in lower case. A short one is a site
        # code ("mimic" -> MIMIC), a longer one is a word ("synthetic").
        if site.islower():
            site = site.upper() if len(site) <= 5 else site.capitalize()
        title += f", {site}"
    text(mx, 0.27, title, fontsize=10.5, fontweight="bold")

    cx = mx + mw / 2                    # the vertical line of the main column
    last_bottom = None
    for b in blocks:
        if b["kind"] == "main":
            if last_bottom is not None:
                line(cx, last_bottom, cx, y)
            h = draw(b["rows"], mx, y, mw)
            last_bottom = y + h
            y += h + 0.38
        elif b["kind"] == "exclude":
            _lines, h = layout(b["rows"], xx, xw)
            top = y - 0.14
            line(cx, top + h / 2, xx, top + h / 2)
            draw(b["rows"], xx, top, xw)
            y = top + h + 0.32
        elif b["kind"] == "outcome":
            line(cx, last_bottom, cx, y)
            h = draw(b["rows"], mx, y, _W - mx - 0.2)
            last_bottom = y + h
            y += h + 0.38
        elif b["kind"] == "split":
            sw = (_W - mx - 0.2 - 0.25) / 2
            h = max(layout(rows, mx, sw)[1] for rows in b["arms"])
            centres = [mx + sw / 2, mx + sw * 1.5 + 0.25]
            stem = (centres[0] + centres[1]) / 2
            line(stem, last_bottom, stem, y - 0.16, arrow=False)
            line(centres[0], y - 0.16, centres[1], y - 0.16, arrow=False)
            for c in centres:
                line(c, y - 0.16, c, y)
            for j, rows in enumerate(b["arms"]):
                x0 = mx + j * (sw + 0.25)
                lines_, _h = layout(rows, x0, sw)
                rect(x0, y, sw, h)
                for i, (edge, c, lx, part) in enumerate(lines_):
                    ty = y + 0.19 + i * _LINE
                    if c:
                        text(edge, ty, c, ha="right", fontweight="bold")
                    text(lx, ty, part)
            y += h + 0.22

    # Footnotes recorded with strobe.note() (e.g. code-status coverage).
    for n in flow.get("notes") or []:
        for t in textwrap.wrap(n, int((_W - mx - 0.2) / (char * 0.9))):
            text(mx, y + 0.05, t, fontsize=7.6, color=_INK_2)
            y += _LINE * 0.9
        y += 0.07

    height = y + 0.1
    fig = plt.figure(figsize=(_W, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, _W)
    ax.set_ylim(height, 0)
    ax.axis("off")
    for kind, args, kw in ops:
        if kind == "text":
            x, yy, t = args
            kw.setdefault("fontsize", _FS)
            ax.text(x, yy, t, va="center", ha=kw.pop("ha", "left"),
                    color=kw.pop("color", _INK), fontfamily=font, **kw)
        elif kind == "rect":
            x, yy, w, h = args
            ax.add_patch(Rectangle((x, yy), w, h, fc=_BOX_FILL, ec=_BOX_EDGE, lw=0.8))
        else:
            x1, y1, x2, y2, arrow = args
            if arrow:
                ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                            arrowprops=dict(arrowstyle="-|>", color=_ARROW, lw=0.8,
                                            shrinkA=0, shrinkB=0, mutation_scale=8))
            else:
                ax.plot([x1, x2], [y1, y2], color=_ARROW, lw=0.8)
    return fig


def _strobe_attrition_fig(table1: dict, plt):
    """Retained (blue) + excluded-at-this-step (orange) per step, top-down."""
    steps = table1.get("attrition", [])
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(steps) + 1.4))
    fig.patch.set_facecolor(_SURFACE)
    ax.set_facecolor(_SURFACE)
    ys = list(range(len(steps)))
    kept = [_num(s.get(f"n_{_unit(s)}")) for s in steps]
    lost = [_num(s.get(f"n_excluded_{_unit(s)}")) for s in steps]
    ax.barh(ys, kept, height=0.6, color=_RETAINED, label="retained",
            edgecolor=_SURFACE, linewidth=2)
    ax.barh(ys, lost, left=kept, height=0.6, color=_EXCLUDED,
            label="excluded at this step", edgecolor=_SURFACE, linewidth=2)
    span = max((k + gone for k, gone in zip(kept, lost)), default=1) or 1
    for y, s, k, gone in zip(ys, steps, kept, lost):
        label = _fmt(s.get(f"n_{_unit(s)}"))
        if gone and isinstance(s.get(f"n_excluded_{_unit(s)}"), int):
            label += f"   (−{gone:,}, −{100 * gone / (k + gone):.1f}%)"
        ax.text(k + gone + span * 0.01, y, label, va="center", fontsize=8,
                color=_INK)
    switch = next((i for i, s in enumerate(steps) if "n_encounters" in s), None)
    if switch:
        ax.axhline(switch - 0.5, color=_INK_2, ls="--", lw=0.8)
        ax.text(span * 1.3, switch - 0.58, "counted as admissions ↑   counted as stays ↓",
                ha="right", va="bottom", fontsize=7.5, color=_INK_2)
    ax.set_yticks(ys, [s["step"] for s in steps], fontsize=8, color=_INK)
    ax.invert_yaxis()
    ax.set_xlim(0, span * 1.3)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(axis="x", labelsize=8, colors=_INK_2)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    task = (table1.get("metadata") or {}).get("task", "")
    ax.set_title(f"Cohort attrition by step — {task}", fontsize=11,
                 color=_INK, loc="left", fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    return fig
