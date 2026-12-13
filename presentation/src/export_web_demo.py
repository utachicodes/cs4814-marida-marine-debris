#!/usr/bin/env python3
"""Export everything the in-browser demo (presentation/web/demo/) needs.

Writes, under presentation/web/demo/:
  model/unet.onnx     the all-features U-Net, exported from its checkpoint
  model/meta.json     classes, colours, channel order, normalisation, PCA, SAM spectra
  samples/<stem>.bin  11-band reflectance x 10000 as little-endian uint16 (256x256)
  samples/<stem>_labels.bin  uint8 MARIDA class per pixel (0 = unlabelled / low confidence)
  samples/<stem>_rf.bin      uint8 Random Forest (all features) prediction
  samples/manifest.json

and, for the parity test (not deployed), outputs/webdemo_ref/<stem>_unet.bin: the
PyTorch U-Net prediction on exactly the uint16 input the browser sees.

    PYTHONPATH=src .venv/bin/python presentation/src/export_web_demo.py
"""
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from matplotlib.colors import to_hex

from marida import assets, imageproc, io, rf, spectral
from marida.evaluation import UNetPredictor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "presentation" / "web" / "demo"
REF = ROOT / "outputs" / "webdemo_ref"
CKPT = ROOT / "outputs" / "ablation" / "unet__bands+indices+pca+sam" / "best.pt"
RF_DIR = ROOT / "outputs" / "ablation" / "rf__bands+indices+pca+sam"
RF_MODEL = ROOT / "outputs" / "rf_final" / "rf_model.joblib"
WATER = [12, 13, 14, 15]

SAMPLES = [
    ("S2_17-7-16_51PTS_0", "Debris filament, open sea", "MARIDA test · the classical threshold and the U-Net both find the filament"),
    ("S2_14-9-18_16PCC_9", "Sediment plume", "MARIDA test · failure case 3: the FDI threshold flags the plume as debris"),
    ("S2_14-9-18_16PCC_18", "River mouth", "MARIDA test · failure case 2: false debris along the plume edge"),
    ("S2_22-12-20_18QYF_0", "Debris lines", "MARIDA test · the patch with the most labelled debris (27 px)"),
    ("S2_28-01-24_30NZM_01", "Accra, Ghana", "West Africa · failure case 4: turbid water read as Ship"),
    ("S2_16-12-23_31NEH_01", "Lagos, Nigeria", "West Africa · failure case 5: hazy water read as Clouds"),
    ("S2_27-12-25_27PZS_00", "Dakar, Senegal", "West Africa · clean coastal water"),
    ("S2_09-11-26_27PZS", "Dakar, 9 Nov 2026", "New scene downloaded by the demo script · no labels"),
]


def find_patch(stem):
    for root in (ROOT / "data", ROOT / "outputs" / "demo" / "fetched"):
        for p in io.discover_patches(root):
            if p.stem == stem:
                return p
    raise SystemExit(f"patch {stem} not found")


def export_model(stats):
    pred = UNetPredictor(CKPT, stats)
    net = pred.model.eval()
    probe_channels = len(pred.features)  # noqa: F841 (documentation only)
    from marida import datasets
    ds = datasets.MARIDAPatchDataset([], features=pred.features, stats=stats, target_ids=pred.target_ids)
    c = len(ds.channel_names)
    dummy = torch.zeros(1, c, 256, 256)
    (OUT / "model").mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, dummy, OUT / "model" / "unet.onnx", input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}}, opset_version=17,
                      do_constant_folding=True)
    meta = {
        "bands": assets.BANDS,
        "wavelengths": assets.BAND_WAVELENGTHS,
        "index_names": spectral.INDEX_NAMES,
        "features": pred.features,
        "channel_names": ds.channel_names,
        "mean": ds.mean.tolist(), "std": ds.std.tolist(),
        "pca_mean": ds.pca.mean_.tolist(), "pca_components": ds.pca.components_.tolist(),
        "pca_std": ds.pca.std_.tolist(),
        "reference_spectra": ds.refs.tolist(),
        "target_ids": pred.target_ids,
        "classes": {str(i): assets.ID_TO_CLASS[i] for i in range(1, 16)},
        "colors": {str(i): to_hex(assets.COLORS[i]) for i in range(1, 16)},
        "clip": 8.0,
    }
    (OUT / "model" / "meta.json").write_text(json.dumps(meta))
    return pred, ds


def main():
    stats = json.loads((ROOT / "data" / "stats.json").read_text())
    pred, _ = export_model(stats)
    forest, builder = rf.load_model(RF_MODEL, stats)
    sdir = OUT / "samples"
    sdir.mkdir(parents=True, exist_ok=True)
    REF.mkdir(parents=True, exist_ok=True)
    manifest = []
    for stem, title, note in SAMPLES:
        patch = find_patch(stem)
        image, labels, conf = io.read_patch(patch)
        q = np.clip(np.round(image * 10000), 0, 65535).astype("<u2")
        q.tofile(sdir / f"{stem}.bin")
        deq = q.astype(np.float32) / 10000
        valid = io.labelled_mask(labels, conf, 2)
        lab = np.where(np.isin(labels, WATER), 7, labels)
        lab = np.where(valid, lab, 0).astype(np.uint8)
        lab.tofile(sdir / f"{stem}_labels.bin")
        rf_path = RF_DIR / ("test" if "west" not in str(patch.image) else "test_wafrica") / f"{stem}_pred.tif"
        if rf_path.exists():
            with rasterio.open(rf_path) as src:
                rfp = src.read(1).astype(np.uint8)
        else:
            rfp, _ = rf.predict_patch(forest, builder, patch)
            rfp = rfp.astype(np.uint8)
        rfp.tofile(sdir / f"{stem}_rf.bin")
        # parity reference: U-Net and classical steps on the dequantised input
        tmp = REF / f"{stem}.tif"
        with rasterio.open(patch.image) as src:
            prof = src.profile.copy()
        prof.update(count=11, dtype="float32")
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(deq)
        upred = pred(io.Patch(stem=stem, image=tmp))
        upred.astype(np.uint8).tofile(REF / f"{stem}_unet.bin")
        mask, t = imageproc.threshold_debris(deq, "otsu", min_threshold=0.005)
        ref = {"otsu": t, "otsu_pixels": int(mask.sum()),
               "water_pixels": int(imageproc.water_mask(deq).sum())}
        for name, method, size in [("median3", "median", 3), ("median4", "median", 4), ("gauss1", "gaussian", 1.0)]:
            m, _ = imageproc.threshold_debris(imageproc.denoise(deq, method, size), 0.015)
            ref[name] = int(m.sum())
        base, _ = imageproc.threshold_debris(deq, 0.015)
        for op, area in [(2, 1), (3, 1), (0, 3), (2, 3)]:
            ref[f"clean_{op}_{area}"] = int(imageproc.clean_mask(base, op, area).sum())
        (REF / f"{stem}_classical.json").write_text(json.dumps(ref))
        manifest.append({"stem": stem, "title": title, "note": note, "height": int(image.shape[1]),
                         "width": int(image.shape[2]), "labelled": bool(valid.any()),
                         "max_quantisation_error": float(np.abs(deq - image).max())})
        print(stem, "labelled px", int(valid.sum()), "quant err", manifest[-1]["max_quantisation_error"])
    (sdir / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
