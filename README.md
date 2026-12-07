# Spectral-Index-Guided Segmentation of Floating Marine Debris

**CS 4814 — Final Project** · Abdoulah Ndao · [MARIDA dataset](https://doi.org/10.5281/zenodo.5151941)

Detect and pixel-wise segment floating marine debris in Sentinel-2 imagery by
combining classical spectral analysis with a deep segmentation model, and test
whether the result generalises to a **geographically held-out West African
coast** rather than a random patch split.

## Research question

> Do hand-engineered spectral features (band indices, PCA, spectral-angle maps)
> improve semantic segmentation of floating debris, and do those gains survive
> the domain shift from MARIDA's regions to the West African coast?

## Repository layout

```
configs/default.yaml          All experiment settings
scripts/
  download_marida.py          Zenodo download (resume + md5 verification)
  prepare.py                  Dataset statistics: normalisation, PCA, SAM refs, class support
  run_rf.py                   Per-pixel Random Forest baseline
  run_unet.py                 U-Net training
  evaluate.py                 Checkpoint evaluation on any split + quick-look figures
  build_wafrica.py            Sentinel-2 STAC download over West African coastal sites
  label_patches.py            Rasterise GeoJSON polygons into MARIDA masks
src/marida/
  assets.py                   15 MARIDA classes, 11 bands, colours, split parsing
  io.py                       Patch discovery and GeoTIFF reading
  spectral.py                 8 indices, PCA, Spectral Angle Mapper, class spectra
  datasets.py                 Sparse-label PyTorch dataset with feature channels
  models.py                   4-level U-Net
  metrics.py                  Per-class F1 / IoU with unlabelled pixels ignored
  training.py                 Weighted Cross-Entropy training loop
  evaluation.py               Inference, confusion matrices, prediction rasters
  rf.py                       Random Forest baseline
  testset.py                  West Africa test-set construction + labelling helper
  utils.py                    Config, seeds, safe division, logging
tests/                        Synthetic-data unit tests (no download required)
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PYTHONPATH=src          # or: pip install -e .
```

## Data

MARIDA contains 1,381 Sentinel-2 patches of 256×256 px with sparse pixel labels
in 15 classes (1 = Marine Debris, 7 = Marine Water, …). Each patch has an
`_cl.tif` class mask and a `_conf.tif` confidence mask (1 = High, 2 = Moderate,
3 = Low). Only labelled pixels with confidence ≤ 2 are used for supervision;
all other pixels are ignored by the loss and the metrics.

```bash
python scripts/download_marida.py          # ~1.2 GB zip, 4.38 GB extracted
python scripts/prepare.py                  # writes data/stats.json
```

`prepare.py` fits the PCA basis, per-class reference spectra for SAM, channel
normalisation statistics and class frequencies on the **training split only**.

## Methods

1. **Band math** — eight indices on the 11 MARIDA bands: NDVI, FAI, FDI, SI,
   NDWI, NRD, NDMI, BSI (formulas in `src/marida/spectral.py`, following the
   official MARIDA baseline).
2. **PCA** — first *k* components of the centred band cube, fitted on training
   pixels and appended as extra channels.
3. **Spectral-angle mapping** — arccos distance between each pixel spectrum and
   each class reference spectrum, appended as extra channels.
4. **Random Forest** — per-pixel classifier on bands + indices (+ PCA/SAM),
   with balanced class weights; a transparent baseline for the U-Net.
5. **U-Net** — 4-level encoder/decoder; input = bands + indices (+ PCA/SAM).
   Weighted cross-entropy with `ignore_index=0` handles the sparse labels.

## Experiments

```bash
# 1. Baselines on the official splits
python scripts/run_rf.py --workdir outputs/rf
python scripts/run_unet.py --workdir outputs/unet        # set device/crop/epochs in configs/default.yaml

# 2. Report per-class F1 and IoU, with prediction masks and quick-looks
python scripts/evaluate.py --checkpoint outputs/unet/best.pt --split test --workdir outputs/eval
```

Feature ablations: set `model.features` to `[bands]`, `[bands, indices]`,
`[bands, indices, pca]`, or `[bands, indices, pca, sam]` (re-run `prepare.py`
after enabling PCA/SAM so the statistics contain the fitted transforms).

## West African coast test set

MARIDA has no West African patches, so a new held-out test set is built from
Sentinel-2 L2A scenes through the Element84 STAC API:

```bash
python scripts/build_wafrica.py --workdir outputs/testset
```

This downloads 256×256 patches (11 MARIDA-equivalent bands resampled to 10 m)
around six coastal sites — Dakar, Saloum Delta, Gambia, Abidjan, Accra and
Lagos — and writes empty `_cl`/`_conf` masks plus
`data/splits/test_wafrica.txt`, which guarantees these patches never enter
training. Low-cloud scenes (< 10%) are preferred.

**Labelling:** draw polygons in QGIS/geojson.io, give each feature
`properties.class` (`"Marine Debris"` or `1`) and optional
`properties.confidence` (`1`/`2`/`3`), then:

```bash
python scripts/label_patches.py --geojson annotations.geojson --data data
python scripts/evaluate.py --checkpoint outputs/unet/best.pt --split test_wafrica \
  --workdir outputs/eval_wafrica
python scripts/run_rf.py --workdir outputs/rf   # evaluates test_wafrica if present
```

The comparison between official-test and West-Africa metrics quantifies the
geographical generalisation gap.

## Metrics

Per-class **F1** and **IoU** are computed from a confusion matrix over labelled
pixels only. `mean_iou_present` averages over classes actually present in the
test set; `frequency_weighted_iou` is also reported. A debris-only
precision/recall/F1/IoU helper is available in `metrics.binary_debris_scores`.

## Quick verification

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests -q
```

The unit tests build tiny synthetic GeoTIFF patches, so they need neither the
MARIDA download nor a GPU.

## Citation and licence

Kikaki K, Kakogeorgiou I, Mikeli P, Raitsos DE, Karantzalos K (2022) *MARIDA:
A benchmark for Marine Debris detection from Sentinel-2 remote sensing data.*
PLoS ONE 17(1): e0262247. Dataset: CC BY 4.0. Official baseline formulas
follow the [MARIDA quick-start repository](https://github.com/marine-debris/marine-debris.github.io) (MIT).
