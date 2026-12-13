#!/usr/bin/env python3
"""Parameter experiments for the image-processing steps of the pipeline.

Three experiments, each written to ``<workdir>/<name>.csv`` and ``.md``:

classical    FDI thresholding inside an NDWI water mask, for several fixed
             thresholds and Otsu, with and without median / Gaussian
             denoising. The threshold is picked on ``val`` and reported on
             ``test`` so the test split is not used for tuning.
postprocess  Morphological clean-up (opening, minimum component area) of the
             saved Random Forest predictions on the test split.
prefilter    Retrain the Random Forest with the bands smoothed before feature
             extraction (none / median 3 / median 5 / Gaussian 1).

Scores are binary debris precision / recall / F1 / IoU over labelled pixels
(confidence <= 2), the same pixels the ablation is scored on.

    PYTHONPATH=src .venv/bin/python scripts/param_experiments.py classical
    PYTHONPATH=src .venv/bin/python scripts/param_experiments.py postprocess
    PYTHONPATH=src .venv/bin/python scripts/param_experiments.py prefilter
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio

from marida import assets, datasets, imageproc, io, rf
from marida.utils import apply_overrides, get_logger, load_config

log = get_logger("params")

DENOISE = [("none", None, 0), ("median 3", "median", 3), ("median 5", "median", 5),
           ("gaussian 1", "gaussian", 1.0)]
THRESHOLDS = ["otsu", 0.005, 0.01, 0.015, 0.02, 0.03, 0.05]


def load_split(data_dir: str, split: str):
    groups = datasets.split_patches(io.discover_patches(data_dir),
                                    io.build_split_index(data_dir, [split]))
    out = []
    for p in groups[split]:
        img, lab, conf = io.read_patch(p)
        valid = io.labelled_mask(lab, conf, 2)
        if valid.any():
            out.append((p, img, lab, valid))
    return out


def pooled(rows):
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0}


def write(rows, path: Path, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in columns) + " |" for r in rows]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def classical(args, config):
    data = config["data"]["root"]
    splits = {s: load_split(data, s) for s in ("val", "test")}
    rows = []
    for name, method, size in DENOISE:
        cache = {s: [(imageproc.denoise(img, method, size), lab, valid)
                     for _, img, lab, valid in items] for s, items in splits.items()}
        for t in THRESHOLDS:
            row = {"denoise": name, "threshold": str(t)}
            for s, items in cache.items():
                scores = []
                for img, lab, valid in items:
                    mask, _ = imageproc.threshold_debris(img, t, erode=1,
                                                         min_threshold=args.otsu_floor)
                    mask = imageproc.clean_mask(mask, min_area=args.min_area)
                    scores.append(imageproc.binary_scores(lab == 1, mask, valid))
                for k, v in pooled(scores).items():
                    row[f"{s}_{k}"] = v
            rows.append(row)
            log.info("%-10s t=%-6s val F1=%.3f test F1=%.3f", name, t,
                     row["val_f1"], row["test_f1"])
    best = max(rows, key=lambda r: r["val_f1"])
    for r in rows:
        r["chosen_on_val"] = "yes" if r is best else ""
    write(rows, Path(args.workdir) / "classical",
          ["denoise", "threshold", "val_f1", "test_precision", "test_recall", "test_f1",
           "test_iou", "test_fp", "chosen_on_val"])


def postprocess(args, config):
    data = config["data"]["root"]
    pred_dir = Path(args.predictions)
    items = load_split(data, "test")
    rows = []
    for opening in (0, 2, 3):
        for min_area in (1, 2, 3, 5, 9):
            scores = []
            for p, _, lab, valid in items:
                with rasterio.open(pred_dir / f"{p.stem}_pred.tif") as src:
                    pred = src.read(1)
                clean = imageproc.postprocess_prediction(pred, opening=opening, min_area=min_area)
                scores.append(imageproc.binary_scores(lab == 1, clean == 1, valid))
            s = pooled(scores)
            rows.append({"opening": opening, "min_area": min_area, **s})
            log.info("opening=%d min_area=%d F1=%.3f", opening, min_area, s["f1"])
    write(rows, Path(args.workdir) / "postprocess",
          ["opening", "min_area", "precision", "recall", "f1", "iou", "tp", "fp", "fn"])


def prefilter(args, config):
    rows = []
    features = args.features.split(",")
    for name, method, size in DENOISE:
        tag = name.replace(" ", "")
        cfg = apply_overrides(config, [f"model.features=[{','.join(features)}]",
                                       "rf.save_model=false"])
        cfg["data"]["prefilter"] = {"method": method, "size": size} if method else None
        out = Path(args.workdir) / f"prefilter_{tag}"
        metrics_file = out / "rf_metrics.json"
        if metrics_file.exists():
            res = json.loads(metrics_file.read_text())
        else:
            res = rf.run(cfg, out, splits=("test",))
        t = res["test"]
        rows.append({"prefilter": name, "features": "+".join(features),
                     "val_miou": res["val"]["mean_iou_present"],
                     "test_miou": t["mean_iou_present"],
                     "test_debris_f1": t["f1/Marine Debris"],
                     "test_debris_iou": t["iou/Marine Debris"],
                     "test_false_alarm": t.get("debris_false_alarm_rate", float("nan"))})
        log.info("%s: debris F1 %.3f", name, rows[-1]["test_debris_f1"])
    write(rows, Path(args.workdir) / "prefilter",
          ["prefilter", "features", "val_miou", "test_miou", "test_debris_f1",
           "test_debris_iou", "test_false_alarm"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["classical", "postprocess", "prefilter"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workdir", default="outputs/params")
    ap.add_argument("--min-area", type=int, default=1,
                    help="classical: drop threshold blobs smaller than this")
    ap.add_argument("--otsu-floor", type=float, default=0.0,
                    help="classical: lowest threshold Otsu may return")
    ap.add_argument("--predictions",
                    default="outputs/ablation/rf__bands+indices+pca+sam/test",
                    help="postprocess: folder of *_pred.tif from the Random Forest")
    ap.add_argument("--features", default="bands,indices",
                    help="prefilter: feature families for the retrained forest")
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    args = ap.parse_args()
    config = apply_overrides(load_config(args.config), args.overrides)
    {"classical": classical, "postprocess": postprocess, "prefilter": prefilter}[args.experiment](args, config)


if __name__ == "__main__":
    main()
