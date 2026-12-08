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
# Rules, so every site's diagram reads the same:
#   * main boxes: n in the step's unit, plus unique patients, plus prediction
#     rows when there is more than one row per encounter;
#   * exclusion lines: encounters (or hospitalizations before stitching) —
#     patient counts are not additive across boxes, so they are not shown;
#   * a criterion that excluded nobody goes to a footnote under its box;
#   * joining admissions < 6 h apart is drawn as a merge, never an exclusion.
# --------------------------------------------------------------------------- #
_FLOW_RED = "#c8001f"
_LINE = 0.19            # inches per text line at 8.5 pt
_W = 8.6                # figure width, inches


def _flow_blocks(table1: dict) -> list[dict]:
    """Turn the recorded steps into the boxes to draw, in order."""
    blocks, pending, prev_step, prev_unit = [], [], None, None
    for i, s in enumerate(table1.get("attrition", [])):
        unit = _unit(s)
        if "reason" in s:
            pending.append((s["reason"], s.get(f"n_excluded_{unit}")))
        if i == 0 or "box" in s:
            note = None
            if pending and all(n == 0 for _r, n in pending) and blocks \
                    and blocks[-1]["kind"] == "main" and len(blocks) > 1:
                # Nothing excluded between the two boxes: one box, not two
                # identical ones. The criteria stay listed as a footnote of the
                # exclusion box ABOVE the merged box (they were checked before
                # it); with no box above, they carry to the next one below.
                note = blocks.pop()["note"]
                if blocks[-1]["kind"] == "exclude":
                    blocks[-1]["items"].extend(pending)
                    pending = []
            elif pending:
                blocks.append({"kind": "exclude", "items": pending})
                pending = []
            if note is None and prev_unit == "hospitalizations" and unit == "encounters" \
                    and prev_step:
                n_h, n_e = prev_step.get("n_hospitalizations"), s.get("n_encounters")
                joined = (n_h - n_e) if isinstance(n_h, int) and isinstance(n_e, int) else "<10"
                note = f"{_fmt(n_h)} hospitalizations; {_fmt(joined)} joined (< 6 h apart)"
            count = f"n = {_fmt(s.get(f'n_{unit}'))} {unit}"
            if "n_patients" in s:
                count += f" · {_fmt(s['n_patients'])} patients"
            rows = (f"{_fmt(s['n_rows'])} prediction rows (ICU-days)"
                    if unit == "encounters" and s.get("n_rows") != s.get("n_encounters")
                    else None)
            blocks.append({"kind": "main", "title": s.get("box", s["step"]),
                           "note": note, "count": count, "rows": rows})
            prev_unit = unit
        prev_step = s
    if pending:
        blocks.append({"kind": "exclude", "items": pending})
    # Prediction rows are a property of the analytic cohort only; earlier boxes
    # count hospitalizations, so their row counts would mislead.
    mains = [b for b in blocks if b["kind"] == "main"]
    for b in mains[:-1]:
        b["rows"] = None
    flow = table1.get("flow") or {}
    for o in flow.get("outcomes", []):
        blocks.append({"kind": "outcome", **o})
    if flow.get("split"):
        blocks.append({"kind": "split", **flow["split"]})
    return blocks


def _pct(part, whole) -> str:
    if isinstance(part, int) and isinstance(whole, int) and whole:
        return f" ({100 * part / whole:.1f}%)"
    return ""


def _flow_fig(table1: dict, plt):
    import textwrap

    from matplotlib.patches import Rectangle

    blocks = _flow_blocks(table1)
    mx, mw = 0.25, 3.7                  # main column: left edge, width
    xx, xw = 4.35, _W - 4.35 - 0.2      # exclusion column
    ops = []                            # deferred drawing: (fn, args)
    y = 0.55

    def text(x, yy, t, **kw):
        ops.append(("text", (x, yy, t), kw))

    def rect(x, yy, w, h, color, lw=1.2, dashed=False):
        ops.append(("rect", (x, yy, w, h, color, lw, dashed), {}))

    def line(x1, y1, x2, y2, color=_INK, arrow=True):
        ops.append(("line", (x1, y1, x2, y2, color, arrow), {}))

    flow = table1.get("flow") or {}
    title = flow.get("title") or (table1.get("metadata") or {}).get("task", "")
    if flow.get("site"):
        title += f" · {flow['site']}"
    text(mx, 0.25, title, fontsize=11, fontweight="bold")

    last_main_bottom = None
    for k, b in enumerate(blocks):
        if b["kind"] == "main":
            lines = ([b["title"]] + ([b["note"]] if b["note"] else []) + [b["count"]]
                     + ([b["rows"]] if b.get("rows") else []))
            h = 0.2 + _LINE * len(lines)
            if last_main_bottom is not None:
                line(mx + mw / 2, last_main_bottom, mx + mw / 2, y)
            rect(mx, y, mw, h, _INK)
            for j, t in enumerate(lines):
                bold = j == 0 or t == b["count"]
                text(mx + mw / 2, y + 0.18 + j * _LINE, t, ha="center",
                     fontsize=8.5, fontweight="bold" if bold else "normal",
                     color=_INK if bold else _INK_2)
            last_main_bottom = y + h
            y += h + 0.35
        elif b["kind"] == "exclude":
            shown = [(r, n) for r, n in b["items"] if n != 0]
            zero = [r for r, n in b["items"] if n == 0]
            body = []
            for r, n in shown:
                wrapped = textwrap.wrap(r, 46) or [r]
                body.append((wrapped[0], _fmt(n)))
                body += [(w, "") for w in wrapped[1:]]
            foot = textwrap.wrap("Also checked, none excluded: " + "; ".join(zero), 62) \
                if zero else []
            total = sum(n for _r, n in shown) if all(isinstance(n, int) for _r, n in shown) \
                else None
            n_lines = (1 if shown else 0) + len(body) + len(foot)
            h = 0.16 + _LINE * n_lines
            top = y - 0.1
            mid = top + h / 2
            line(mx + mw / 2, mid, xx, mid, _FLOW_RED)
            rect(xx, top, xw, h, _FLOW_RED if shown else _INK_2, lw=1.0, dashed=not shown)
            yy = top + 0.17
            if shown:
                head = "Excluded" + (f" (n = {total:,})" if total is not None else "")
                text(xx + 0.1, yy, head, fontsize=8.5, fontweight="bold", color=_FLOW_RED)
                yy += _LINE
            for t, n in body:
                text(xx + 0.18, yy, ("• " if n else "  ") + t, fontsize=8.2)
                if n:
                    text(xx + xw - 0.1, yy, n, ha="right", fontsize=8.2, fontweight="bold")
                yy += _LINE
            for t in foot:
                text(xx + 0.18, yy, t, fontsize=7.4, color=_INK_2, style="italic")
                yy += _LINE
            y = top + h + 0.3
        elif b["kind"] == "outcome":
            cats = b["categories"]
            whole = sum(c["n_encounters"] for c in cats) \
                if all(isinstance(c["n_encounters"], int) for c in cats) else None
            h = 0.2 + _LINE * (len(cats) + 1)
            line(mx + mw / 2, last_main_bottom, mx + mw / 2, y)
            rect(mx, y, _W - mx - 0.2, h, _INK)
            text(mx + 0.12, y + 0.18, b["title"], fontsize=8.5, fontweight="bold")
            for j, c in enumerate(cats):
                yy = y + 0.18 + (j + 1) * _LINE
                text(mx + 0.22, yy, "• " + c["label"], fontsize=8.2)
                text(_W - 0.32, yy, _fmt(c["n_encounters"]) + _pct(c["n_encounters"], whole),
                     ha="right", fontsize=8.2, fontweight="bold")
            last_main_bottom = y + h
            y += h + 0.35
        elif b["kind"] == "split":
            sw = (_W - mx - 0.2 - 0.25) / 2
            rule = b.get("rule")
            arms = []
            for name, label in (("train", "Training (75%)"), ("test", "Test (25%)")):
                a = b.get(name, {})
                ls = [label, f"{_fmt(a.get('n_encounters'))} encounters · "
                             f"{_fmt(a.get('n_patients'))} patients"]
                if a.get("n_rows") != a.get("n_encounters"):
                    ls.append(f"{_fmt(a.get('n_rows'))} prediction rows")
                ls.append(f"Events: {_fmt(a.get('n_events'))}"
                          + _pct(a.get("n_events"), a.get("n_encounters")))
                if name == "test":
                    seen = _fmt(a.get("n_patients_also_in_train"))
                    ls.append(f"Split by patient: {seen} patients in both arms"
                              if rule == "patient"
                              else f"Split by date: {seen} patients also in training")
                arms.append(ls)
            h = 0.2 + _LINE * max(len(ls) for ls in arms)
            cx = [mx + sw / 2, mx + sw * 1.5 + 0.25]
            stem = (cx[0] + cx[1]) / 2
            line(stem, last_main_bottom, stem, y - 0.15, arrow=False)
            line(cx[0], y - 0.15, cx[1], y - 0.15, arrow=False)
            for c in cx:
                line(c, y - 0.15, c, y)
            for j, ls in enumerate(arms):
                x0 = mx + j * (sw + 0.25)
                rect(x0, y, sw, h, _INK)
                for i, t in enumerate(ls):
                    text(x0 + 0.12, y + 0.18 + i * _LINE, t, fontsize=8.5 if i == 0 else 8.2,
                         fontweight="bold" if i == 0 else "normal",
                         color=_INK if i < 2 else _INK_2)
            y += h + 0.2

    # Footnotes recorded with strobe.note() (e.g. code-status coverage).
    for n in flow.get("notes") or []:
        for t in textwrap.wrap(n, 118):
            text(mx, y + 0.05, t, fontsize=7.4, color=_INK_2, style="italic")
            y += _LINE * 0.9
        y += 0.06

    height = y + 0.1
    fig = plt.figure(figsize=(_W, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, _W)
    ax.set_ylim(height, 0)
    ax.axis("off")
    for kind, args, kw in ops:
        if kind == "text":
            x, yy, t = args
            ax.text(x, yy, t, va="center", ha=kw.pop("ha", "left"),
                    color=kw.pop("color", _INK), **kw)
        elif kind == "rect":
            x, yy, w, h, color, lw, dashed = args
            ax.add_patch(Rectangle((x, yy), w, h, fill=False, ec=color, lw=lw,
                                   ls="--" if dashed else "-"))
        else:
            x1, y1, x2, y2, color, arrow = args
            if arrow:
                ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9,
                                            shrinkA=0, shrinkB=0, mutation_scale=9))
            else:
                ax.plot([x1, x2], [y1, y2], color=color, lw=0.9)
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
    span = max((k + l for k, l in zip(kept, lost)), default=1) or 1
    for y, s, k, l in zip(ys, steps, kept, lost):
        label = _fmt(s.get(f"n_{_unit(s)}"))
        if l and isinstance(s.get(f"n_excluded_{_unit(s)}"), int):
            label += f"   (−{l:,}, −{100 * l / (k + l):.1f}%)"
        ax.text(k + l + span * 0.01, y, label, va="center", fontsize=8,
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
