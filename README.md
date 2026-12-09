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
  run_ablation.py             Feature ablation grid (RF + U-Net x feature sets), resumable
  summarize.py                Rebuild ablation tables + debris-F1 figure
  build_wafrica.py            Sentinel-2 STAC download over West African coastal sites
  quicklook.py                RGB + FDI quick-looks of patches to guide labelling
  label_patches.py            Rasterise GeoJSON polygons into MARIDA masks
  annotations_from_pixels.py  Convert hand-drawn pixel polygons (annotations/) to GeoJSON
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
  experiments.py              Ablation grid runner (one results.json per cell)
  report.py                   Results aggregation, generalisation gap, figure
  testset.py                  West Africa test-set construction + labelling helper
  utils.py                    Config, seeds, safe division, logging
tests/                        Synthetic-data unit tests (no download required)
presentation/
  src/make_figures.py         Figures from real data (spectra, predictions, confusion matrices)
  src/build_deck.py           Slide content -> PDF (reads outputs/ablation*/results.json)
  src/build_web.py            Animated web deck in presentation/web/ (static, deployable)
report/Report.md              Final write-up, with figures/ and ablation_results.md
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
PLoS ONE 17(1): e0262247. Dataset: CC BY 4.0. Official baseline formulas
follow the [MARIDA quick-start repository](https://github.com/marine-debris/marine-debris.github.io) (MIT).
