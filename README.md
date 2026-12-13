# Spectral-Index-Guided Segmentation of Floating Marine Debris

**CS 4814 — Final Project** · Abdoullah Ndao · [MARIDA dataset](https://doi.org/10.5281/zenodo.5151941)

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
  run_ablation.py             Feature ablation grid (RF + U-Net x feature sets), resumable
  summarize.py                Rebuild ablation tables + debris-F1 figure
  param_experiments.py        Threshold / denoising / morphology parameter sweeps
  plot_params.py              Figure of the three parameter sweeps
  failure_cases.py            Rule-based selection and figure of 5 failure cases
  demo.py                     Live demo: every pipeline step on one image, all parameters on the CLI
  build_wafrica.py            Sentinel-2 STAC download over West African coastal sites
  quicklook.py                RGB + FDI quick-looks of patches to guide labelling
  label_patches.py            Rasterise GeoJSON polygons into MARIDA masks
  annotations_from_pixels.py  Convert hand-drawn pixel polygons (annotations/) to GeoJSON
src/marida/
  assets.py                   15 MARIDA classes, 11 bands, colours, split parsing
  io.py                       Patch discovery and GeoTIFF reading
  imageproc.py                Classical image processing: stretch, CLAHE, median/Gaussian, Sobel,
                              NDWI water mask, Otsu (hand-written), FDI threshold, morphology
  spectral.py                 8 indices, PCA, Spectral Angle Mapper, class spectra
  datasets.py                 Sparse-label PyTorch dataset with feature channels
  models.py                   4-level U-Net
  metrics.py                  Per-class F1 / IoU with unlabelled pixels ignored
  training.py                 Weighted Cross-Entropy training loop
  evaluation.py               Inference, confusion matrices, prediction rasters
  rf.py                       Random Forest baseline
  experiments.py              Ablation grid runner (one results.json per cell)
  report.py                   Results aggregation, generalisation gap, figure
  testset.py                  West Africa test-set construction + labelling helper
  utils.py                    Config, seeds, safe division, logging
tests/                        Synthetic-data unit tests (no download required)
presentation/
  src/make_figures.py         Figures from real data (spectra, predictions, confusion matrices)
  src/build_deck.py           Slide content -> PDF (reads outputs/ablation*/results.json)
  src/build_web.py            Animated web deck in presentation/web/ (static, deployable)
report/Final_Report.md        Final report (opens in Google Docs: File > Open > Upload)
report/Report.md              Earlier draft of the ablation sections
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

0. **Classical image processing** (`src/marida/imageproc.py`), shown before any
   learning: percentile contrast stretch, gamma and CLAHE for display; median and
   Gaussian filtering of the band stack; an NDWI water mask (threshold, hole
   filling, erosion); the Floating Debris Index thresholded with a fixed value or
   Otsu's method (implemented by hand and tested against scikit-image); binary
   opening and small-component removal on masks and predictions.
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

Every CLI accepts `--set key.sub=value` overrides (parsed as YAML), so the
YAML file never needs editing for a one-off run:

```bash
python scripts/run_unet.py --workdir outputs/unet_pca --set model.features=[bands,indices,pca] --set device=mps
```

### Feature ablation (the research question)

```bash
python scripts/prepare.py          # fits stats for the union of all ablation feature sets
python scripts/run_ablation.py --set device=mps
```

This trains the RF and U-Net on each feature set in `ablation.feature_sets`
(`bands` → `+indices` → `+pca` → `+sam`) and evaluates each on the MARIDA test
split and `test_wafrica`. Each cell writes `outputs/ablation/<model>__<features>/results.json`;
re-running skips finished cells, so an interrupted run resumes. `--force` re-evaluates finished cells (refitting the RF, reusing trained U-Net checkpoints; add `--retrain` to retrain them).
Use `--models rf` for a fast first pass.

`outputs/ablation/report/` then holds:

- `results.md`: debris F1 / mIoU per split, the **generalisation gap**
  (West Africa − MARIDA test), and the debris-F1 gain over bands-only;
- false-alarm rates: the share of labelled non-debris pixels predicted as Marine Debris;
- `results.csv`: every metric, for plotting or further analysis;
- `debris_f1.png`: grouped bars, MARIDA test vs West Africa, one panel per model.

`–` in the table means the split was not evaluated or has no labelled debris yet,
which is different from a score of 0. Regenerate with `python scripts/summarize.py`.

Normalisation statistics are looked up by channel name, so one `stats.json`
serves every feature subset. A missing channel raises an error rather than
falling back to unnormalised inputs.

### Image-processing parameter experiments

```bash
python scripts/param_experiments.py classical    # FDI threshold x pre-filter, threshold picked on val
python scripts/param_experiments.py postprocess  # opening / min-area on the RF predictions
python scripts/param_experiments.py prefilter    # retrain the RF on median/Gaussian-filtered bands
python scripts/plot_params.py                    # report/figures/params.png
```

Tables land in `outputs/params/` (copies in `report/params/`).

### Failure analysis

```bash
python scripts/failure_cases.py   # outputs/failures/failure_cases.{png,json}
```

The five cases are chosen by fixed rules (most missed debris, most false debris,
most sediment flagged by the FDI threshold, most West African water read as Ship,
most read as Clouds), not by eye.

### Live demo

```bash
python scripts/run_rf.py --workdir outputs/rf_final --set "model.features=[bands,indices,pca,sam]"  # once: saves rf_model.joblib
python scripts/demo.py --stem S2_17-7-16_51PTS_0                        # debris filament
python scripts/demo.py --stem S2_14-9-18_16PCC_9 --fdi-threshold 0.05   # sediment plume
python scripts/demo.py --image any_11_band_patch.tif --model unet
python scripts/demo.py --lat 14.66 --lon -17.42 --start 2025-11-01 --end 2026-12-10 --snap-to-coast
```

Every step is a command-line flag: `--stretch LOW HIGH`, `--gamma`, `--clahe`,
`--denoise median|gaussian --size N`, `--ndwi`, `--erode`, `--fdi-threshold otsu|VALUE`,
`--opening`, `--min-area`, `--model rf|unet|none`. The figure goes to
`outputs/demo/demo.png` (or `--out`). Downloading a new scene takes 1–2 minutes,
so fetch it before a presentation.

## West African coast test set

MARIDA has no West African patches, so a new held-out test set is built from
Sentinel-2 L2A scenes through the Element84 STAC API:

```bash
python scripts/build_wafrica.py --workdir outputs/testset
```

This downloads 256×256 patches (11 MARIDA-equivalent bands resampled to 10 m)
around six coastal sites — Dakar, Saloum Delta, Gambia, Abidjan, Accra and
Lagos — and writes empty `_cl`/`_conf` masks plus
`data/splits/test_wafrica.txt`. Patches are only used for a split that lists
them explicitly, so these never enter training, statistics or the official test
split (covered by `tests/test_dataset_io.py::test_held_out_split_never_leaks`). Low-cloud scenes (< 10%) are preferred.

**Labelling:** `python scripts/quicklook.py` writes RGB and FDI views of each
patch to `outputs/testset/quicklooks/` (bright FDI offshore, away from the surf
zone, marks candidate floating material). Draw polygons in QGIS/geojson.io, give each feature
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
PLoS ONE 17(1): e0262247. https://doi.org/10.1371/journal.pone.0262247. Dataset: CC BY 4.0. Official baseline formulas
follow the [MARIDA quick-start repository](https://github.com/marine-debris/marine-debris.github.io) (MIT).
