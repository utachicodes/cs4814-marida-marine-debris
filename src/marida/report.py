"""Aggregate ablation results into tables and a figure for the write-up.

The central comparison is the **generalisation gap**: how much each metric
drops from MARIDA's official test split to the held-out West African coast.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .utils import FEATURE_ORDER, get_logger

log = get_logger("marida.report")

DEBRIS = "Marine Debris"
# (column suffix, key in a metrics summary, header label)
METRICS = [
    ("debris_f1", f"f1/{DEBRIS}", "Debris F1"),
    ("debris_iou", f"iou/{DEBRIS}", "Debris IoU"),
    ("miou", "mean_iou_present", "mIoU"),
    ("mf1", "mean_f1_present", "mF1"),
    ("pa", "overall_accuracy", "PA"),
    ("far", "debris_false_alarm_rate", "Debris false-alarm rate"),
]
SPLIT_LABELS = {"test": "MARIDA test", "test_wafrica": "West Africa"}


def _model_label(model: str) -> str:
    return {"rf": "RF", "unet": "U-Net"}.get(model, model.upper())


def collect(workdir: str | Path) -> List[Dict]:
    """Load every ``*/results.json`` under an ablation directory."""
    records = []
    for path in sorted(Path(workdir).glob("*/results.json")):
        try:
            records.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            log.warning("Skipping unreadable %s", path)
    return records


def _order(rec: Dict) -> tuple:
    feats = rec.get("features", [])
    return (rec.get("model", ""), len(feats),
            [FEATURE_ORDER.index(f) if f in FEATURE_ORDER else 99 for f in feats])


def to_rows(records: Sequence[Dict], splits: Sequence[str] = ("test", "test_wafrica")) -> List[Dict]:
    """One flat row per run with ``<split>/<metric>`` columns and gap columns.

    Gaps are ``West Africa - MARIDA test`` (negative = performance lost under
    domain shift). A metric is ``None`` when the split was not evaluated or
    the class has no ground-truth support there, which is not the same as 0.
    """
    rows = []
    for rec in sorted(records, key=_order):
        row: Dict = {"model": rec["model"], "features": rec["tag"]}
        for split in splits:
            summary = rec.get("splits", {}).get(split)
            for col, key, _ in METRICS:
                value = None
                if summary is not None and key in summary:
                    support_key = key.replace("f1/", "support/").replace("iou/", "support/")
                    if support_key == key or summary.get(support_key, 1) > 0:
                        value = float(summary[key])
                row[f"{split}/{col}"] = value
        if len(splits) >= 2:
            a, b = splits[0], splits[1]
            for col, _, _ in METRICS:
                x, y = row[f"{a}/{col}"], row[f"{b}/{col}"]
                row[f"gap/{col}"] = None if x is None or y is None else y - x
        rows.append(row)
    return _add_deltas(rows)


def _add_deltas(rows: List[Dict]) -> List[Dict]:
    """Debris F1 change vs the bands-only run of the same model (feature gain)."""
    base = {r["model"]: r for r in rows if r["features"] == "bands"}
    for r in rows:
        ref = base.get(r["model"])
        for split in ("test", "test_wafrica"):
            key = f"{split}/debris_f1"
            v, b = r.get(key), ref.get(key) if ref else None
            r[f"delta_vs_bands/{split}"] = None if v is None or b is None else v - b
    return rows


def _fmt(v: Optional[float], signed: bool = False) -> str:
    if v is None:
        return "–"
    return f"{v:+.3f}" if signed else f"{v:.3f}"


def _fmt_rate(v: Optional[float]) -> str:
    """Rates are tiny (debris is rare), so show them as percentages."""
    return "–" if v is None else f"{100 * v:.2f}%"


def markdown_table(rows: Sequence[Dict]) -> str:
    """Compact report table focused on debris and the generalisation gap."""
    header = ["Model", "Features",
              "Debris F1 (test)", "Debris F1 (W. Africa)", "Gap",
              "Δ vs bands (test)", "mIoU (test)", "mIoU (W. Africa)", "Gap",
              "False alarms (test)", "False alarms (W. Africa)"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join([":--", ":--"] + ["--:"] * (len(header) - 2)) + "|"]
    for r in rows:
        cells = [_model_label(r["model"]), r["features"],
                 _fmt(r["test/debris_f1"]), _fmt(r["test_wafrica/debris_f1"]),
                 _fmt(r["gap/debris_f1"], True),
                 _fmt(r["delta_vs_bands/test"], True),
                 _fmt(r["test/miou"]), _fmt(r["test_wafrica/miou"]),
                 _fmt(r["gap/miou"], True),
                 _fmt_rate(r["test/far"]), _fmt_rate(r["test_wafrica/far"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_csv(rows: Sequence[Dict], path: str | Path) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})


# Validated categorical slots 1-2 (blue, orange) from the dataviz palette;
# orange is < 3:1 on white, so every bar carries a direct value label.
_SERIES = {"test": "#257de0", "test_wafrica": "#f47230"}


def plot_debris_f1(rows: Sequence[Dict], path: str | Path) -> Optional[Path]:
    """Grouped bars: debris F1 per feature set, MARIDA test vs West Africa,
    one panel per model (small multiples share the y-axis)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import FancyBboxPatch

    models = [m for m in ("rf", "unet") if any(r["model"] == m for r in rows)]
    if not models:
        return None
    splits = [s for s in ("test", "test_wafrica")
              if any(r.get(f"{s}/debris_f1") is not None for r in rows)]
    if not splits:
        log.warning("No debris F1 values to plot")
        return None

    text, muted, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.2),
                             sharey=True, squeeze=False)
    width = 0.36
    for ax, model in zip(axes[0], models):
        mrows = [r for r in rows if r["model"] == model]
        x = np.arange(len(mrows))
        for j, split in enumerate(splits):
            offset = (j - (len(splits) - 1) / 2) * (width + 0.03)
            for i, r in enumerate(mrows):
                v = r.get(f"{split}/debris_f1")
                if v is None:
                    continue
                # 4px-ish rounded top, square baseline: rounded box + square foot.
                left = x[i] + offset - width / 2
                if v >= 0.05:  # rounding a near-zero bar draws corner artefacts
                    ax.add_patch(FancyBboxPatch((left, 0), width, v,
                                                boxstyle="round,pad=0,rounding_size=0.025",
                                                mutation_aspect=1.0,
                                                facecolor=_SERIES[split], edgecolor="none"))
                ax.add_patch(plt.Rectangle((left, 0), width, min(v, 0.02) if v >= 0.05 else v,
                                           facecolor=_SERIES[split], edgecolor="none"))
                ax.text(x[i] + offset, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=8, color=text)
        ax.set_xticks(x)
        ax.set_xticklabels([r["features"].replace("+", "\n+") for r in mrows],
                           fontsize=8, color=muted)
        ax.set_xlim(-0.6, len(mrows) - 0.4)
        ax.set_title("Random Forest" if model == "rf" else "U-Net",
                     fontsize=11, color=text, loc="left")
        ax.yaxis.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(axis="y", colors=muted, length=0, labelsize=8)
        ax.tick_params(axis="x", length=0)
    axes[0][0].set_ylim(0, 1.05)
    axes[0][0].set_ylabel("Marine Debris F1", color=muted, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=_SERIES[s]) for s in splits]
    fig.legend(handles, [SPLIT_LABELS[s] for s in splits], loc="upper right",
               frameon=False, fontsize=9, ncol=len(splits))
    fig.suptitle("Debris F1 by input features", x=0.01, ha="left",
                 fontsize=12, color=text)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def seed_summary(workdirs: Sequence[str | Path], split: str = "test",
                 key: str = f"f1/{DEBRIS}") -> List[Dict]:
    """Mean and sample standard deviation of one metric over repeated runs.

    Each directory is one full ablation (one seed). Runs of the same
    (model, feature set) are pooled; ``sd`` is ``None`` for a single run.
    A run is skipped when the split was not evaluated or has no support for
    the metric's class, which is not the same as scoring 0.
    """
    import numpy as np

    pooled: Dict[tuple, Dict] = {}
    for wd in workdirs:
        for rec in collect(wd):
            summary = rec.get("splits", {}).get(split)
            if not summary or key not in summary:
                continue
            support = summary.get(key.replace("f1/", "support/").replace("iou/", "support/"), 1)
            if support <= 0:
                continue
            entry = pooled.setdefault((rec["model"], rec["tag"]),
                                      {"rec": rec, "values": []})
            entry["values"].append(float(summary[key]))
    rows = []
    for (model, tag), entry in sorted(pooled.items(), key=lambda kv: _order(kv[1]["rec"])):
        v = np.asarray(entry["values"])
        rows.append({"model": model, "features": tag, "n": int(v.size),
                     "mean": float(v.mean()),
                     "sd": float(v.std(ddof=1)) if v.size > 1 else None,
                     "min": float(v.min()), "max": float(v.max())})
    return rows


def seed_table(rows: Sequence[Dict], metric: str = "Debris F1") -> str:
    """Markdown table of :func:`seed_summary` rows."""
    lines = [f"| Model | Features | Runs | {metric} (mean ± sd) | Range |",
             "|:--|:--|--:|--:|--:|"]
    for r in rows:
        sd = "–" if r["sd"] is None else f"{r['sd']:.3f}"
        lines.append(f"| {_model_label(r['model'])} | {r['features']} | {r['n']} | "
                     f"{r['mean']:.3f} ± {sd} | {r['min']:.3f}–{r['max']:.3f} |")
    return "\n".join(lines)


def build_report(workdir: str | Path, out_dir: str | Path | None = None) -> Dict:
    """Collect results, write ``results.csv``, ``results.md`` and the figure."""
    workdir = Path(workdir)
    out_dir = Path(out_dir) if out_dir else workdir / "report"
    records = collect(workdir)
    if not records:
        raise FileNotFoundError(f"No */results.json found under {workdir}")
    rows = to_rows(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out_dir / "results.csv")
    md = markdown_table(rows)
    (out_dir / "results.md").write_text(
        "# Feature ablation results\n\n"
        "Gap = West Africa − MARIDA test (negative = lost under domain shift). "
        "Δ vs bands = debris F1 change from adding engineered features. "
        "– = split not evaluated or no debris pixels labelled. "
        "False alarms = share of labelled non-debris pixels predicted as Marine Debris.\n\n" + md + "\n")
    fig = plot_debris_f1(rows, out_dir / "debris_f1.png")
    log.info("Wrote report for %d runs to %s", len(rows), out_dir)
    return {"rows": rows, "markdown": md, "figure": fig}
