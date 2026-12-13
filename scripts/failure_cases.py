#!/usr/bin/env python3
"""Find and draw the cases where the pipeline fails.

Cases are chosen by fixed rules over the saved Random Forest predictions
(all features), not by eye, so the selection is not cherry-picked:

1. missed debris        test patch with the most labelled debris predicted as something else
2. false debris         test patch with the most non-debris pixels predicted as debris
3. classical failure    test patch where the FDI threshold fires on the most sediment-laden water
4. turbid water -> ship West Africa patch with the most water predicted as Ship
5. water -> clouds      West Africa patch with the most water predicted as Clouds (U-Net)

Writes ``<out>/failure_cases.png`` and ``<out>/failure_cases.json`` with the
numbers quoted in the report.

    PYTHONPATH=src .venv/bin/python scripts/failure_cases.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Patch as Swatch  # noqa: E402

from marida import assets, datasets, imageproc, io  # noqa: E402
from marida.evaluation import UNetPredictor  # noqa: E402
from marida.utils import write_json  # noqa: E402

WATER = {7, 12, 13, 14, 15}          # Marine Water and the classes folded into it
CMAP = ListedColormap([(0, 0, 0, 0)] + [to_rgb(assets.COLORS[i]) + (1,) for i in range(1, 16)])


def fold(lab):
    out = lab.copy()
    out[np.isin(out, list(WATER))] = 7
    return out


def read_pred(folder: Path, stem: str):
    with rasterio.open(folder / f"{stem}_pred.tif") as src:
        return src.read(1).astype(np.int64)


def describe(lab, valid, pred):
    """Counts of (true class -> predicted class) over labelled pixels."""
    pairs = Counter(zip(lab[valid].tolist(), pred[valid].tolist()))
    return {f"{assets.ID_TO_CLASS[t]} -> {assets.ID_TO_CLASS.get(p, 'none')}": n
            for (t, p), n in pairs.most_common(6)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--rf", default="outputs/ablation/rf__bands+indices+pca+sam")
    ap.add_argument("--unet", default="outputs/ablation/unet__bands+indices+pca+sam/best.pt")
    ap.add_argument("--stats", default="data/stats.json")
    ap.add_argument("--out", default="outputs/failures")
    args = ap.parse_args()

    rf_dir = Path(args.rf)
    stats = json.loads(Path(args.stats).read_text())
    groups = datasets.split_patches(io.discover_patches(args.data),
                                    io.build_split_index(args.data, ["test", "test_wafrica"]))
    unet = UNetPredictor(args.unet, stats)

    best = {k: (-1, None) for k in ("missed", "false", "classical", "ship", "clouds")}
    cache = {}
    for split in ("test", "test_wafrica"):
        for p in groups[split]:
            img, lab, conf = io.read_patch(p)
            valid = io.labelled_mask(lab, conf, 2)
            if not valid.any():
                continue
            lab = fold(lab)
            pred = read_pred(rf_dir / split, p.stem)
            if split == "test":
                score = {"missed": int((valid & (lab == 1) & (pred != 1)).sum()),
                         "false": int((valid & (lab != 1) & (pred == 1)).sum())}
                thr, _ = imageproc.threshold_debris(img, 0.015)
                score["classical"] = int((valid & (lab == 8) & thr).sum())
            else:
                water = valid & np.isin(lab, [7, 8, 10])
                score = {"ship": int((water & (pred == 5)).sum())}
                upred = unet(p)
                score["clouds"] = int((water & (upred == 6)).sum())
            for k, v in score.items():
                if v > best[k][0]:
                    best[k] = (v, p)
            cache[p.stem] = split

    titles = {
        "missed": "1  Missed debris (RF)",
        "false": "2  False debris (RF)",
        "classical": "3  FDI threshold on sediment (classical)",
        "ship": "4  Turbid water read as Ship (RF, W. Africa)",
        "clouds": "5  Water read as Clouds (U-Net, W. Africa)",
    }
    fig, axes = plt.subplots(5, 4, figsize=(15, 19.5), dpi=110)
    report = {}
    panels = []  # (title, rgb, err) for the wide slide version
    for row, key in enumerate(titles):
        count, p = best[key]
        img, lab, conf = io.read_patch(p)
        valid = io.labelled_mask(lab, conf, 2)
        lab = fold(lab)
        if key == "clouds":
            pred = unet(p)
        elif key == "classical":
            thr, t = imageproc.threshold_debris(img, 0.015)
            pred = np.where(thr, 1, 7)
        else:
            pred = read_pred(rf_dir / cache[p.stem], p.stem)
        rgb = imageproc.true_colour(img)
        fdi = full_fdi = imageproc.fdi_map(img)
        wrong = valid & (pred != lab)
        right = valid & (pred == lab)
        err = np.zeros((*lab.shape, 4))
        err[right] = (0.15, 0.65, 0.3, 1)
        err[wrong] = (0.85, 0.1, 0.1, 1)
        shown_lab = np.where(valid, lab, 0)
        zoom = key in ("missed", "false")
        if zoom:  # a few pixels: show a 64x64 window around the errors
            rr, cc = np.nonzero(wrong)
            r0 = int(np.clip(np.median(rr) - 32, 0, lab.shape[0] - 64))
            c0 = int(np.clip(np.median(cc) - 32, 0, lab.shape[1] - 64))
            win = (slice(r0, r0 + 64), slice(c0, c0 + 64))
            rgb, fdi, err, shown_lab = rgb[win], fdi[win], err[win], shown_lab[win]

        panels.append((titles[key], p.stem, zoom, rgb, err))
        axes[row, 0].imshow(rgb, interpolation="nearest")
        axes[row, 0].set_ylabel(titles[key], fontsize=12)
        axes[row, 0].set_title(p.stem + ("  (64x64 zoom)" if zoom else ""), fontsize=10)
        im = axes[row, 1].imshow(fdi, cmap="magma", interpolation="nearest", vmin=0, vmax=max(np.percentile(fdi, 99.5), 1e-3))
        fig.colorbar(im, ax=axes[row, 1], fraction=0.046, pad=0.02)
        axes[row, 1].set_title("FDI", fontsize=10)
        axes[row, 2].imshow(rgb * 0.5)
        axes[row, 2].imshow(np.ma.masked_equal(shown_lab, 0), cmap=CMAP,
                            vmin=0, vmax=15, interpolation="nearest")
        axes[row, 2].set_title("Labels", fontsize=10)
        axes[row, 3].imshow(rgb * 0.5)
        axes[row, 3].imshow(err, interpolation="nearest")
        axes[row, 3].set_title("Prediction on labelled pixels\n(green right, red wrong)", fontsize=10)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

        rgb_mean = {c: imageproc.band(img, b)[valid & (lab == c)].mean()
                    for c in np.unique(lab[valid]) for b in ["nm665"]}
        report[key] = {
            "patch": p.stem, "split": cache[p.stem], "rule_count": count,
            "labelled_pixels": int(valid.sum()), "wrong_pixels": int(wrong.sum()),
            "confusions": describe(lab, valid, pred),
            "median_fdi_by_class": {assets.ID_TO_CLASS[int(c)]: round(float(np.median(full_fdi[valid & (lab == c)])), 4)
                                    for c in np.unique(lab[valid])},
            "mean_red_reflectance_by_class": {assets.ID_TO_CLASS[int(c)]: round(float(v), 4)
                                              for c, v in rgb_mean.items()},
        }
    ids = sorted({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11})
    fig.legend(handles=[Swatch(facecolor=assets.COLORS[i], label=assets.ID_TO_CLASS[i]) for i in ids],
               loc="lower center", ncol=6, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "failure_cases.png")
    write_json(report, out / "failure_cases.json")

    # Wide version for slides: one column per case, image on top, right/wrong below.
    fig, axes = plt.subplots(2, 5, figsize=(20, 9.2), dpi=110)
    for col, (title, stem, zoom, rgb, err) in enumerate(panels):
        num, text = title.split("  ", 1)
        axes[0, col].imshow(rgb, interpolation="nearest")
        axes[0, col].set_title(f"{num}. {text}".replace(" (", "\n("), fontsize=13)
        axes[1, col].imshow(rgb * 0.5)
        axes[1, col].imshow(err, interpolation="nearest")
        axes[1, col].set_xlabel(stem + ("\n64x64 zoom" if zoom else ""), fontsize=10)
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("True colour", fontsize=13)
    axes[1, 0].set_ylabel("Labelled pixels\ngreen right, red wrong", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "failure_cases_wide.png")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
