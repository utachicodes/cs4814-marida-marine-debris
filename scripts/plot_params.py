#!/usr/bin/env python3
"""Plot the three parameter experiments from outputs/params/*.csv into one figure.

    PYTHONPATH=src .venv/bin/python scripts/plot_params.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", default="outputs/params")
    ap.add_argument("--out", default="report/figures/params.png")
    args = ap.parse_args()
    w = Path(args.workdir)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), dpi=130)

    c = pd.read_csv(w / "classical.csv")
    fixed = c[c.threshold != "otsu"].copy()
    fixed["t"] = fixed.threshold.astype(float)
    for name, g in fixed.groupby("denoise", sort=False):
        ax[0].plot(g.t, g.test_recall, marker="o", label=name)
    ax[0].set_xlabel("FDI threshold")
    ax[0].set_ylabel("debris recall (test)")
    ax[0].set_title("a) FDI threshold: recall by pre-filter\n(precision stays below 0.004 everywhere)")
    ax[0].legend(title="pre-filter")
    ax[0].grid(alpha=0.3)

    p = pd.read_csv(w / "postprocess.csv")
    for op, g in p.groupby("opening"):
        ax[1].plot(g.min_area, g.f1, marker="o", label=f"opening {op}" if op else "no opening")
    base = p[(p.opening == 0) & (p.min_area == 1)]
    ax[1].plot(p[p.opening == 0].min_area, p[p.opening == 0].precision, "k--", lw=1,
               label="precision, no opening")
    ax[1].axhline(float(base.f1.iloc[0]), color="grey", lw=0.8)
    ax[1].set_xlabel("minimum component area (px)")
    ax[1].set_ylabel("debris score (test)")
    ax[1].set_title("b) Morphology on Random Forest output\n(all features)")
    ax[1].legend(loc="lower left")
    ax[1].grid(alpha=0.3)

    f = pd.read_csv(w / "prefilter.csv")
    bars = ax[2].bar(f.prefilter, f.test_debris_f1, color=["#2b6cb0"] + ["#a0aec0"] * (len(f) - 1))
    ax[2].bar_label(bars, fmt="%.3f")
    ax[2].plot(f.prefilter, f.test_miou, "o-", color="#c05621", label="mIoU (test)")
    ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("score (test)")
    ax[2].set_title("c) Band pre-filter before the Random Forest\n(bands + indices; bars = debris F1)")
    ax[2].legend()
    ax[2].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
