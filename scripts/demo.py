#!/usr/bin/env python3
"""Live demo: run the whole pipeline on one Sentinel-2 image, step by step.

The input can be any 11-band GeoTIFF in MARIDA band order, a MARIDA patch
by name, or a fresh Sentinel-2 L2A patch downloaded for a coordinate:

    # a MARIDA test patch (by stem) or any GeoTIFF
    python scripts/demo.py --stem S2_14-9-18_16PCC_9
    python scripts/demo.py --image path/to/patch.tif

    # a new scene: 256x256 patch around a point, least cloudy in the window
    python scripts/demo.py --lat 14.68 --lon -17.44 --start 2025-01-01 --end 2025-03-31

Every image-processing parameter can be changed on the command line:

    --stretch 2 98 --gamma 0.8          display contrast (percentiles, gamma)
    --clahe                             adaptive histogram equalisation for display
    --denoise median --size 3           smoothing before the classical branch
    --ndwi 0.0 --erode 1                water mask threshold and shoreline erosion
    --fdi-threshold otsu | 0.02         FDI threshold (fixed or Otsu per image)
    --opening 0 --min-area 1            morphology on the masks
    --model rf | unet | none            learned model on top

Writes a 2x4 figure (one panel per step) to ``--out`` and prints what each
step did. If the patch has labels, debris scores are printed as well.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Patch as Swatch  # noqa: E402

from marida import assets, imageproc, io  # noqa: E402

CMAP = ListedColormap([(0, 0, 0, 0)] + [to_rgb(assets.COLORS[i]) + (1,) for i in range(1, 16)])


def fetch(args) -> Path:
    """Download a fresh 256x256 Sentinel-2 L2A patch around (lat, lon)."""
    from marida import testset
    from marida.utils import load_config

    cfg = load_config(args.config)
    stac = cfg["west_africa"]["stac"]
    site = {"name": "demo", "lat": args.lat, "lon": args.lon}
    items = testset.query_scenes(site, stac, args.start, args.end, args.max_cloud, limit=4)
    if not items:
        raise SystemExit("No Sentinel-2 scene with low cloud cover in that window")
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100))
    out_dir = Path(args.out).parent / "fetched"
    for item in items:
        try:
            centre = testset.coastal_centre(item, site) if args.snap_to_coast else site
            if centre.get("lat") is None:
                centre = site
            path = testset.download_patch(item, centre, out_dir)
            print(f"Downloaded {item.id} (cloud {item.properties.get('eo:cloud_cover')}%) -> {path}")
            return path
        except Exception as exc:  # try the next scene
            print(f"Skipping {item.id}: {exc}")
    raise SystemExit("Could not download any scene for that point")


def resolve_patch(args) -> io.Patch:
    if args.lat is not None and args.lon is not None:
        path = fetch(args)
    elif args.stem:
        found = {p.stem: p for p in io.discover_patches(args.data)}
        if args.stem not in found:
            raise SystemExit(f"No patch named {args.stem!r} under {args.data}")
        return found[args.stem]
    elif args.image:
        path = Path(args.image)
    else:
        raise SystemExit("Give --image, --stem or --lat/--lon")
    labels = path.with_name(path.stem + "_cl.tif")
    conf = path.with_name(path.stem + "_conf.tif")
    return io.Patch(stem=path.stem, image=path,
                    labels=labels if labels.exists() else None,
                    confidence=conf if conf.exists() else None)


def run_model(args, patch, stats):
    if args.model == "none":
        return None
    if args.model == "rf":
        from marida import rf

        model, builder = rf.load_model(args.rf_model, stats)
        marida, _ = rf.predict_patch(model, builder, patch)
        return marida
    from marida.evaluation import UNetPredictor

    return UNetPredictor(args.checkpoint, stats)(patch)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("input")
    src.add_argument("--image", help="11-band GeoTIFF in MARIDA band order")
    src.add_argument("--stem", help="MARIDA patch name, e.g. S2_14-9-18_16PCC_9")
    src.add_argument("--lat", type=float)
    src.add_argument("--lon", type=float)
    src.add_argument("--start", default="2025-01-01")
    src.add_argument("--end", default="2025-12-31")
    src.add_argument("--max-cloud", type=float, default=10)
    src.add_argument("--snap-to-coast", action="store_true",
                     help="move the point to nearby coastal water before cutting the patch")
    ip = ap.add_argument_group("image processing")
    ip.add_argument("--stretch", type=float, nargs=2, default=[2, 98], metavar=("LOW", "HIGH"))
    ip.add_argument("--gamma", type=float, default=1.0)
    ip.add_argument("--clahe", action="store_true")
    ip.add_argument("--denoise", choices=["none", "median", "gaussian"], default="none")
    ip.add_argument("--size", type=float, default=3, help="median window or Gaussian sigma")
    ip.add_argument("--ndwi", type=float, default=0.0)
    ip.add_argument("--erode", type=int, default=1)
    ip.add_argument("--fdi-threshold", default="otsu")
    ip.add_argument("--otsu-floor", type=float, default=0.005)
    ip.add_argument("--opening", type=int, default=0)
    ip.add_argument("--min-area", type=int, default=1)
    md = ap.add_argument_group("model")
    md.add_argument("--model", choices=["rf", "unet", "none"], default="rf")
    md.add_argument("--rf-model", default="outputs/rf_final/rf_model.joblib")
    md.add_argument("--checkpoint", default="outputs/ablation/unet__bands+indices+pca+sam/best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--stats", default="data/stats.json")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/demo/demo.png")
    args = ap.parse_args()

    t0 = time.time()
    patch = resolve_patch(args)
    image, labels, conf = io.read_patch(patch)
    print(f"\nImage {patch.stem}: {image.shape[0]} bands, {image.shape[1]}x{image.shape[2]} px, "
          f"reflectance {np.percentile(image, 1):.3f}..{np.percentile(image, 99):.3f}")

    # 1. point operations: raw vs stretched display
    raw_rgb = np.clip(np.stack([imageproc.band(image, b) for b in ("nm665", "nm560", "nm490")], -1)
                      / max(image.max(), 1e-6), 0, 1)
    # 2. neighbourhood filter
    filtered = imageproc.denoise(image, args.denoise, args.size)
    rgb = imageproc.true_colour(filtered, *args.stretch, gamma=args.gamma)
    if args.clahe:
        rgb = imageproc.clahe(rgb)
    print(f"[1] stretch {args.stretch[0]:g}-{args.stretch[1]:g} percentile, gamma {args.gamma:g}"
          f"{', CLAHE' if args.clahe else ''}")
    print(f"[2] denoise: {args.denoise}" + (f" (size {args.size:g})" if args.denoise != "none" else ""))

    # 3. water mask (NDWI threshold + hole filling + erosion)
    water = imageproc.water_mask(filtered, args.ndwi, args.erode)
    print(f"[3] water mask NDWI > {args.ndwi:g}, {args.erode} erosion(s): "
          f"{water.mean():.0%} of the image is water")

    # 4. FDI + threshold + morphology
    fdi = imageproc.fdi_map(filtered)
    thr = args.fdi_threshold if args.fdi_threshold == "otsu" else float(args.fdi_threshold)
    mask, t = imageproc.threshold_debris(filtered, thr, args.ndwi, args.erode,
                                         min_threshold=args.otsu_floor)
    cleaned = imageproc.clean_mask(mask, args.opening, args.min_area)
    print(f"[4] FDI threshold {'Otsu ' if thr == 'otsu' else ''}{t:.4f}: {int(mask.sum())} px, "
          f"after opening={args.opening} min_area={args.min_area}: {int(cleaned.sum())} px")

    # 5. learned model + same post-processing
    stats = json.loads(Path(args.stats).read_text())
    pred = run_model(args, patch, stats)
    if pred is not None:
        pred = imageproc.postprocess_prediction(pred, opening=args.opening, min_area=args.min_area)
        counts = {assets.ID_TO_CLASS[int(c)]: int(n) for c, n in zip(*np.unique(pred, return_counts=True))}
        top = ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:4])
        print(f"[5] {args.model.upper()}: {int((pred == 1).sum())} debris px | most common: {top}")

    valid = io.labelled_mask(labels, conf, 2)
    if valid.any():
        print("\nAgainst the labels (debris vs everything else, labelled pixels only):")
        for name, m in [("FDI threshold", cleaned)] + ([(args.model.upper(), pred == 1)] if pred is not None else []):
            s = imageproc.binary_scores(labels == 1, m, valid)
            print(f"  {name:14s} precision {s['precision']:.3f} recall {s['recall']:.3f} "
                  f"F1 {s['f1']:.3f}  (TP {s['tp']}, FP {s['fp']}, FN {s['fn']})")

    fig, ax = plt.subplots(2, 4, figsize=(20, 11.5), dpi=100)
    ax[0, 0].imshow(raw_rgb)
    ax[0, 0].set_title("1  Raw RGB (linear, /max)")
    ax[0, 1].imshow(rgb)
    ax[0, 1].set_title(f"2  Stretched {args.stretch[0]:g}-{args.stretch[1]:g}%, gamma {args.gamma:g}"
                       + (f"\n+ {args.denoise} {args.size:g}" if args.denoise != "none" else ""))
    ax[0, 2].imshow(water, cmap="Blues")
    ax[0, 2].set_title(f"3  Water mask (NDWI > {args.ndwi:g}, erode {args.erode})")
    vals = fdi[water] if water.any() else fdi.ravel()
    lo = float(np.percentile(vals, 0.1))
    hi = max(float(vals.max()), t * 1.2)
    ax[0, 3].hist(vals, bins=150, range=(lo, hi), color="#445")
    ax[0, 3].axvline(t, color="crimson", lw=2, label=f"threshold {t:.4f}")
    ax[0, 3].set_yscale("log")
    ax[0, 3].legend()
    ax[0, 3].set_title("4  FDI histogram over water")
    vmax = max(float(np.percentile(vals, 99.5)), 1e-3)
    im = ax[1, 0].imshow(np.where(water, fdi, np.nan), cmap="magma", vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax[1, 0], fraction=0.046, pad=0.02)
    ax[1, 0].set_title("5  FDI over water")
    ax[1, 1].imshow(rgb * 0.6)
    overlay = np.zeros((*cleaned.shape, 4))
    overlay[cleaned] = (1, 0.1, 0.1, 1)
    ax[1, 1].imshow(overlay, interpolation="nearest")
    ax[1, 1].set_title(f"6  FDI > {t:.4f} + morphology\n({int(cleaned.sum())} px)")
    if pred is not None:
        ax[1, 2].imshow(rgb * 0.5)
        ax[1, 2].imshow(np.ma.masked_equal(pred, 0), cmap=CMAP, vmin=0, vmax=15,
                        interpolation="nearest", alpha=0.85)
        ax[1, 2].set_title(f"7  {args.model.upper()} classes")
        ax[1, 3].imshow(rgb)
        dov = np.zeros((*pred.shape, 4))
        dov[pred == 1] = (1, 0.1, 0.1, 1)
        ax[1, 3].imshow(dov, interpolation="nearest")
        ax[1, 3].set_title(f"8  {args.model.upper()} debris ({int((pred == 1).sum())} px)")
        present = [int(c) for c in np.unique(pred) if c > 0]
        fig.legend(handles=[Swatch(facecolor=assets.COLORS[i], label=assets.ID_TO_CLASS[i]) for i in present],
                   loc="lower center", ncol=min(len(present), 7), frameon=False, fontsize=11)
    for a in ax.ravel():
        if a is not ax[0, 3]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle(patch.stem, fontsize=15)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=2.5)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"\nFigure: {out}   ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
