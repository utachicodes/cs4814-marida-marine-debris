#!/usr/bin/env python3
"""Render the deck's figures from real data (no mock-ups).

Writes WebP to presentation/web/img/ (PNG copies go to report/figures/):
  spectra.png          mean training spectra of debris and its look-alikes
  test_examples.png    MARIDA test patches: RGB, labels, RF and U-Net predictions
  wafrica_examples.png West African patches: RGB, hand labels, predictions
  wafrica_confusion.png row-normalised confusion matrix on the West African labels

Run from the project root with the project venv:
    PYTHONPATH=src .venv/bin/python presentation/src/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Patch as Swatch  # noqa: E402

from marida import assets, datasets, io, models, spectral  # noqa: E402
from marida.utils import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "presentation" / "web" / "img"
ABL = ROOT / "outputs" / "ablation"
ALL = "bands+indices+pca+sam"
INK, MUTED, GRID = "#111d2c", "#5a6676", "#e3e1da"
BG = "#f6f4ef"

plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 15, "text.color": INK,
                     "axes.edgecolor": GRID, "figure.facecolor": BG, "savefig.facecolor": BG})


def band(img, name):
    return img[assets.BANDS.index(name)]


def rgb_of(img):
    rgb = np.stack([band(img, b) for b in ("nm665", "nm560", "nm490")], -1)
    valid = rgb[rgb > 0]
    lo, hi = np.percentile(valid, [2, 98]) if valid.size else (0, 1)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def cmap_for():
    colours = [(0, 0, 0, 0)] + [to_rgb(assets.COLORS[i]) + (1,) for i in range(1, 16)]
    return ListedColormap(colours)


CMAP = cmap_for()


def show_mask(ax, mask, bg=None):
    if bg is not None:
        ax.imshow(bg)
    ax.imshow(np.ma.masked_equal(mask, 0), cmap=CMAP, vmin=0, vmax=15, interpolation="nearest")


def clean(ax, title=None):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=15, color=INK, pad=6, loc="left", linespacing=1.1)


def legend(fig, ids, y=0.0, ncol=6):
    handles = [Swatch(facecolor=assets.COLORS[i], label=assets.ID_TO_CLASS[i]) for i in ids]
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, fontsize=14,
               bbox_to_anchor=(0.5, y))


# --- predictions -------------------------------------------------------------
def patches_for(split):
    data_dir = ROOT / "data"
    groups = datasets.split_patches(io.discover_patches(data_dir),
                                    io.build_split_index(data_dir, [split]))
    return {p.stem: p for p in groups[split]}


def rf_pred(tag, split, stem):
    with rasterio.open(ABL / f"rf__{tag}" / split / f"{stem}_pred.tif") as src:
        return src.read(1)


_MODEL = {}


def unet_pred(tag, patch):
    """Run the trained U-Net for one feature set on one patch (MARIDA ids)."""
    ckpt = torch.load(ABL / f"unet__{tag}" / "best.pt", map_location="cpu", weights_only=False)
    trained = ckpt["config"]
    target_ids = assets.target_ids(trained["data"].get("classes"),
                                   aggregate_water=trained["data"].get("aggregate_water", False),
                                   binary_debris=trained["data"].get("binary_debris", False))
    stats = json.loads((ROOT / "data" / "stats.json").read_text())
    ds = datasets.MARIDAPatchDataset([patch], features=trained["model"]["features"], stats=stats,
                                     target_ids=target_ids,
                                     max_confidence=trained["data"].get("max_confidence", 2))
    if tag not in _MODEL:
        m = models.UNet(in_channels=len(ds.channel_names), num_classes=len(target_ids),
                        base_channels=trained["model"].get("base_channels", 32),
                        dropout=trained["model"].get("dropout", 0.0))
        m.load_state_dict(ckpt["model_state_dict"])
        _MODEL[tag] = m.eval()
    x, _, _ = ds[0]
    with torch.no_grad():
        pred = _MODEL[tag](x.unsqueeze(0)).argmax(1)[0].numpy() + 1
    out = np.zeros_like(pred, dtype=np.uint8)
    for new, old in enumerate(target_ids, start=1):
        out[pred == new] = old
    return out


def gt_mask(patch):
    img, lab, conf = io.read_patch(patch)
    lab = np.where(io.labelled_mask(lab, conf, 2), lab, 0)
    # same water folding as training, so ground truth and predictions share classes
    ids = assets.target_ids(None, aggregate_water=True)
    back = np.zeros(256, dtype=np.uint8)
    for new, old in enumerate(ids, start=1):
        back[new] = old
    return img, back[assets.remap_labels(lab, ids)]


# --- figures -----------------------------------------------------------------
def fig_spectra():
    stats = json.loads((ROOT / "data" / "stats.json").read_text())
    refs = np.asarray(stats["reference_spectra"])  # class x band, training split only
    ids = stats["target_ids"]
    want = ["Marine Debris", "Dense Sargassum", "Foam", "Ship", "Marine Water"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    for name in want:
        i = ids.index(assets.CLASS_TO_ID[name])
        ax.plot(assets.BAND_WAVELENGTHS, refs[i], marker="o", ms=4, lw=2.6 if name == "Marine Debris" else 1.8,
                color=assets.COLORS[assets.CLASS_TO_ID[name]], label=name,
                zorder=5 if name == "Marine Debris" else 3)
    ax.set_xlabel("Wavelength (nm)", color=MUTED, fontsize=15)
    ax.set_ylabel("Mean reflectance (training pixels)", color=MUTED, fontsize=15)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "spectra.png", dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def crop_box(mask, size=72):
    ys, xs = np.nonzero(mask == 1)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0 = int(np.clip(cy - size // 2, 0, 256 - size))
    x0 = int(np.clip(cx - size // 2, 0, 256 - size))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def fig_test_examples():
    test = patches_for("test")
    support = []
    for stem, p in test.items():
        _, gt = gt_mask(p)
        support.append(((gt == 1).sum(), stem))
    top = [s for n, s in sorted(support, reverse=True)[:2]]
    cols = [("RGB", None), ("Ground\ntruth", "gt"), ("RF\nbands", ("rf", "bands")),
            ("RF\nall features", ("rf", ALL)), ("U-Net\nbands", ("unet", "bands")),
            ("U-Net\nall features", ("unet", ALL))]
    fig, axes = plt.subplots(len(top), len(cols), figsize=(11.5, 1.95 * len(top) + 1.6))
    seen = {1}
    for r, stem in enumerate(top):
        p = test[stem]
        img, gt = gt_mask(p)
        sl = crop_box(gt)
        rgb = rgb_of(img)[sl]
        for c, (title, kind) in enumerate(cols):
            ax = axes[r, c]
            if kind is None:
                ax.imshow(rgb, interpolation="nearest")
            else:
                m = gt if kind == "gt" else (rf_pred(kind[1], "test", stem) if kind[0] == "rf"
                                             else unet_pred(kind[1], p))
                seen |= set(np.unique(m[sl]).tolist()) - {0}
                show_mask(ax, m[sl], bg=rgb)
            clean(ax, title if r == 0 else None)
        axes[r, 0].set_ylabel(stem, fontsize=12, color=MUTED)
    ids = sorted(seen)
    legend(fig, ids, y=0.0, ncol=4)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(OUT / "test_examples.png", dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return top


def fig_wafrica():
    wa = patches_for("test_wafrica")
    scored = []
    for stem, p in wa.items():
        _, gt = gt_mask(p)
        classes = set(np.unique(gt).tolist()) - {0}
        scored.append((int((gt > 0).sum()), len(classes), stem))
    top = [s for _, _, s in sorted(scored, reverse=True)[:2]]  # most labelled pixels
    cols = [("RGB", None), ("FDI", "fdi"), ("Hand\nlabels", "gt"),
            ("RF\nall features", ("rf", ALL)), ("U-Net\nall features", ("unet", ALL))]
    fig, axes = plt.subplots(len(top), len(cols), figsize=(10.5, 2.1 * len(top) + 1.6))
    seen = set()
    for r, stem in enumerate(top):
        p = wa[stem]
        img, gt = gt_mask(p)
        rgb = rgb_of(img)
        for c, (title, kind) in enumerate(cols):
            ax = axes[r, c]
            if kind is None:
                ax.imshow(rgb)
            elif kind == "fdi":
                f = spectral.fdi(band(img, "nm740"), band(img, "nm842"), band(img, "nm1600"))
                ax.imshow(f, cmap="viridis", vmin=np.percentile(f, 2), vmax=np.percentile(f, 98))
            else:
                m = gt if kind == "gt" else (rf_pred(kind[1], "test_wafrica", stem) if kind[0] == "rf"
                                             else unet_pred(kind[1], p))
                m = np.where(gt > 0, m, 0)  # show predictions only where labelled (= scored)
                seen |= set(np.unique(m).tolist()) - {0}
                show_mask(ax, m, bg=rgb)
            clean(ax, title if r == 0 else None)
        axes[r, 0].set_ylabel(stem, fontsize=12, color=MUTED)
    ids = sorted(seen)
    legend(fig, ids, y=0.0, ncol=5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "wafrica_examples.png", dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return top


def fig_confusion():
    res = {}
    for model in ("rf", "unet"):
        s = json.loads((ABL / f"{model}__{ALL}" / "results.json").read_text())["splits"]["test_wafrica"]
        res[model] = np.asarray(s["confusion_matrix"], dtype=float)
    ids = assets.target_ids(None, aggregate_water=True)
    names = [assets.ID_TO_CLASS[i] for i in ids]
    rows = [i for i, n in enumerate(names) if res["rf"][i].sum() > 0]
    nz = res["rf"][rows] / res["rf"][rows].sum(1, keepdims=True)
    nu = res["unet"][rows] / res["unet"][rows].sum(1, keepdims=True)
    cols = [j for j in range(len(names)) if max(nz[:, j].max(), nu[:, j].max()) >= 0.03]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    summary = {}
    for ax, (model, label) in zip(axes, (("rf", "Random Forest · all features"), ("unet", "U-Net · all features"))):
        cm = res[model][rows]
        norm = (cm / cm.sum(1, keepdims=True))[:, cols]
        summary[model] = {names[i]: {names[cols[j]]: round(norm[k, j], 3) for j in range(len(cols)) if norm[k, j] >= 0.1}
                          for k, i in enumerate(rows)}
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for k in range(norm.shape[0]):
            for j in range(norm.shape[1]):
                if norm[k, j] >= 0.05:
                    ax.text(j, k, f"{100 * norm[k, j]:.0f}", ha="center", va="center", fontsize=15,
                            color="white" if norm[k, j] > 0.55 else INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([names[j] for j in cols], rotation=35, ha="right", fontsize=15)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{names[i]}  (n={int(res[model][i].sum()):,})" for i in rows], fontsize=14)
        ax.set_title(label, loc="left", fontsize=17)
        ax.set_xlabel("Predicted class (% of true pixels)", color=MUTED, fontsize=14)
    axes[0].set_ylabel("Labelled class (West Africa)", color=MUTED, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "wafrica_confusion.png", dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(json.dumps(summary, indent=1))


def publish():
    """Deck gets small WebP files; the report keeps the lossless PNGs."""
    from PIL import Image

    png_dir = ROOT / "report" / "figures"
    png_dir.mkdir(parents=True, exist_ok=True)
    for png in sorted(OUT.glob("*.png")):
        Image.open(png).convert("RGB").save(png.with_suffix(".webp"), "WEBP", quality=82, method=6)
        png.replace(png_dir / png.name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_spectra()
    print("test examples:", fig_test_examples())
    print("west africa examples:", fig_wafrica())
    fig_confusion()
    publish()


if __name__ == "__main__":
    main()
