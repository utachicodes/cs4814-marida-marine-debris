# CS 4814 Final Project Report

## Spectral-Index-Guided Segmentation of Floating Marine Debris

**Author:** Abdoulah Ndao · **Course:** CS 4814 Digital Image Processing ·
**Dataset:** [MARIDA](https://doi.org/10.5281/zenodo.5151941)

---

### 1. Abstract

*(Fill after experiments: one paragraph with the problem, method, main result on
the official test split, and the West African generalisation gap.)*

### 2. Introduction

Plastic and other floating debris harm marine ecosystems, and Sentinel-2 imagery
offers a cheap way to monitor them at scale. The difficulty is that debris is
small, rare, and spectrally similar to foam, sargassum and sediment-laden water.
This project studies whether explicit spectral knowledge — band indices, PCA and
spectral-angle maps — improves per-pixel segmentation, and whether improvements
hold up on a new coastal region absent from the benchmark.

### 3. Dataset

- 1,381 Sentinel-2 patches, 256×256 px, 11 reflectance bands (440–2200 nm).
- Sparse pixel labels in 15 classes; `Marine Debris` = 1, `Marine Water` = 7.
- Confidence masks: 1 High, 2 Moderate, 3 Low. Supervision and evaluation use
  labels with confidence ≤ 2 only; all other pixels are ignored.
- Official train/val/test split files are used unchanged.

### 4. Methodology

1. **Spectral indices:** NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI.
2. **PCA:** components fitted on training pixels, appended as channels.
3. **Spectral Angle Mapper:** angle to each class's mean training spectrum.
4. **Random Forest baseline:** per-pixel classifier on bands + engineered
   channels, balanced class weights.
5. **U-Net:** 4-level encoder/decoder, input = bands + indices (+ PCA/SAM),
   class-weighted cross-entropy. Labels 1..K are shifted to logits 0..K-1 and
   unlabelled pixels (0 → -1) are skipped with `ignore_index=-1`; predictions
   are `argmax + 1`.
6. **Evaluation:** per-class F1 and IoU, `mean_iou_present`, frequency-weighted
   IoU; debris-only precision/recall/F1/IoU.

### 5. Experiments

| # | Model | Input channels | mIoU (val) | mF1 (val) | Debris IoU (val) | Epochs |
|---|-------|----------------|-----------:|----------:|-----------------:|-------:|
| 1 | Random Forest | bands | – | – | – | – |
| 2 | Random Forest | bands + indices | – | – | – | – |
| 3 | U-Net | bands | – | – | – | – |
| 4 | U-Net | bands + indices | – | – | – | – |
| 5 | U-Net | bands + indices + PCA + SAM | – | – | – | – |

Regenerate rows with `python scripts/run_rf.py` and `python scripts/run_unet.py`.
Per-class tables are printed by `python scripts/evaluate.py`.

### 6. West African coast test set

New Sentinel-2 L2A patches are downloaded from the Element84 STAC catalogue
around Dakar, Saloum Delta, the Gambia estuary, Abidjan, Accra and Lagos. All
11 MARIDA-equivalent bands are resampled to 10 m and cropped to 256×256. Empty
`_cl`/`_conf` rasters are filled from polygons labelled in QGIS/geojson.io and
rasterised with `scripts/label_patches.py`. `splits/test_wafrica.txt` keeps the
sites out of training.

| Model | Official test mIoU | West Africa mIoU | Δ mIoU | Debris F1 (WA) |
|-------|-------------------:|-----------------:|-------:|---------------:|
| Random Forest | – | – | – | – |
| U-Net | – | – | – | – |

### 7. Results and discussion

*(Interpret the tables: which features helped, which classes were confused,
how large the geographical gap is, and whether cloud/sunglint explains it.)*

### 8. Limitations and ethics

Sparse annotations and inter-annotator confidence are noisy; debris pixels are
extremely rare; West African masks must be manually checked before metrics are
trusted. A model that misses debris can create a false sense of safety, so any
deployment should keep a human in the loop.

### 9. Conclusion

*(One short paragraph answering the research question.)*

### References

- Kikaki et al. (2022), *MARIDA: A benchmark for Marine Debris detection from
  Sentinel-2 remote sensing data*, PLoS ONE 17(1): e0262247.
- MARIDA quick-start repository: github.com/marine-debris/marine-debris.github.io
- Ronneberger et al. (2015), *U-Net: Convolutional Networks for Biomedical Image
  Segmentation*, MICCAI.
