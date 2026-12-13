# CS 4814 Final Project Report

> The submitted version of this report, with the image-processing stage, the
> parameter experiments, the failure analysis and the live demo, is the online
> report linked in the course submission. This Markdown file is the earlier draft of the ablation sections
> and agrees with it on every shared number.

## Spectral-Index-Guided Segmentation of Floating Marine Debris

**Author:** Abdoullah Ndao · **Course:** CS 4814 Digital Image Processing ·
**Dataset:** [MARIDA](https://doi.org/10.5281/zenodo.5151941)

---

### 1. Abstract

Floating marine debris is rare and spectrally close to foam, sargassum and
turbid water. We ask whether hand-engineered spectral features (eight band
indices, PCA, spectral-angle maps) improve pixel-wise debris segmentation on
MARIDA Sentinel-2 patches, and whether any gain survives a move to the West
African coast. A per-pixel Random Forest and a 4-level U-Net were trained on
four nested feature sets. On the official test split, adding features raised
debris F1 for both models: Random Forest from 0.701 (bands) to 0.803 (all
features; 0.810 ± 0.016 over four seeds), and the U-Net from 0.353 to 0.735.
The Random Forest was the stronger model. The geographic test is limited: we
found no convincingly visible floating debris in the 12 West African patches
we built, so that set measures false alarms and water/ship classification
rather than debris recall. Debris false alarms there are near zero (0–14 of
158,468 labelled pixels), but overall mIoU drops by 0.19–0.38 relative to the
MARIDA test split, mostly because labelled water is classified as Ship or Clouds. The debris
gain from spectral features is therefore confirmed in-domain and untested out
of domain.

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

Figure 1 shows the mean training spectra of debris and its look-alikes: debris is
dim (below 0.065 reflectance in the visible) while foam and ships are 2–4×
brighter and sargassum rises sharply across the red edge.

![Mean class spectra](figures/spectra.png)

### 5. Experiments

All models use the official train/val/test split. Every U-Net uses the same
settings (30 epochs, batch 4, 128×128 crops, AdamW lr 1e-3 with a cosine schedule, inverse-sqrt class
weights, seed 42, best epoch chosen by validation mIoU); the Random Forest has
150 trees on up to 200,000 sampled training pixels. Metrics use labelled
pixels with confidence ≤ 2 only; the test split has 288 debris pixels.

| # | Model | Input channels | mIoU (val) | mIoU (test) | mF1 (test) | Debris F1 (test) | Debris IoU (test) | Epochs |
|---|-------|----------------|-----------:|------------:|-----------:|-----------------:|------------------:|-------:|
| 1 | Random Forest | bands | 0.615 | 0.581 | 0.696 | 0.701 | 0.540 | – |
| 2 | Random Forest | bands + indices | 0.628 | 0.604 | 0.719 | 0.791 | 0.654 | – |
| 3 | Random Forest | bands + indices + PCA | 0.633 | 0.596 | 0.709 | 0.784 | 0.645 | – |
| 4 | Random Forest | bands + indices + PCA + SAM | 0.642 | 0.592 | 0.703 | 0.803 | 0.670 | – |
| 5 | U-Net | bands | 0.451 | 0.446 | 0.547 | 0.353 | 0.214 | 30 |
| 6 | U-Net | bands + indices | 0.533 | 0.512 | 0.618 | 0.615 | 0.444 | 30 |
| 7 | U-Net | bands + indices + PCA | 0.484 | 0.457 | 0.566 | 0.584 | 0.412 | 30 |
| 8 | U-Net | bands + indices + PCA + SAM | 0.511 | 0.539 | 0.638 | 0.735 | 0.581 | 30 |

Repeating the Random Forest ablation with four seeds (including the one above)
gives debris F1 of 0.703 ± 0.004 (bands), 0.782 ± 0.021 (+ indices),
0.786 ± 0.003 (+ PCA) and 0.810 ± 0.016 (+ SAM). The U-Net was trained once
per feature set, so its differences carry no variance estimate.

![Debris F1 by input features](figures/debris_f1.png)

The full table, including false-alarm rates, is in `ablation_results.md`.
Predictions on the two test patches with the most labelled debris pixels
(selected by debris count, not by model success) are below. "All features" is
bands + indices + PCA + SAM; the bands-only U-Net recovers only fragments of
the filament in the second patch.

![MARIDA test predictions](figures/test_examples.png)

### 6. West African coast test set

New Sentinel-2 L2A patches were downloaded from the Element84 STAC catalogue
around Dakar, Saloum Delta, the Gambia estuary, Abidjan, Accra and Lagos. All
11 MARIDA-equivalent bands are resampled to 10 m and cropped to 256×256,
giving 12 patches kept out of training by `splits/test_wafrica.txt`. Labels
were drawn by a single annotator as pixel polygons on RGB and FDI quick-looks,
without looking at model output, and are not field-validated. **No floating
debris was convincingly visible in any of the 12 scenes, so none is labelled.**
The labelled pixels (158,468) are Marine Water, Sediment-Laden Water, Turbid
Water and Ship; surf zones, boat clusters, the Saloum patches and ambiguous
water are left unlabelled. Debris F1 cannot be computed on this set, so the
table reports mIoU over the classes present, pixel accuracy, and debris false
alarms (labelled non-debris pixels predicted as Marine Debris).

| Model | Features | Test mIoU | W. Africa mIoU | Δ mIoU | W. Africa pixel acc. | Debris false alarms (W. Africa) |
|-------|----------|----------:|---------------:|-------:|---------------------:|--------------------------------:|
| Random Forest | bands | 0.581 | 0.234 | -0.347 | 0.449 | 0 / 158,468 |
| Random Forest | bands + indices | 0.604 | 0.223 | -0.382 | 0.420 | 4 / 158,468 |
| Random Forest | bands + indices + PCA | 0.596 | 0.238 | -0.357 | 0.462 | 4 / 158,468 |
| Random Forest | bands + indices + PCA + SAM | 0.592 | 0.247 | -0.346 | 0.485 | 4 / 158,468 |
| U-Net | bands | 0.446 | 0.237 | -0.209 | 0.179 | 14 / 158,468 |
| U-Net | bands + indices | 0.512 | 0.280 | -0.232 | 0.340 | 1 / 158,468 |
| U-Net | bands + indices + PCA | 0.457 | 0.271 | -0.187 | 0.411 | 3 / 158,468 |
| U-Net | bands + indices + PCA + SAM | 0.539 | 0.296 | -0.242 | 0.418 | 0 / 158,468 |

The two Accra patches with the most labelled pixels, below, show the typical
failure: on clean water the models are mostly right, while on brown turbid water
the Random Forest predicts Ship throughout. Predictions are shown on labelled
pixels only; land and the surf zone are not scored.

![West African patches: labels and predictions](figures/wafrica_examples.png)

### 7. Results and discussion

**Spectral features help debris detection in-domain.** Every feature set beat
bands alone for both models. For the Random Forest the largest step is adding
the indices (+0.09 debris F1; 0.703 → 0.782 over four seeds); PCA adds nothing
measurable (0.786, within seed noise), and SAM adds a further ~0.025, only
about 1.5 standard deviations of the seed spread. The U-Net gains more in
relative terms (0.353 → 0.735 with all features), because it has to learn
index-like ratios from only 694 training patches with very few debris pixels.
Its trajectory is not monotonic (PCA lowers it below indices alone), and with a
single seed and 288 test debris pixels we do not claim that ordering is real.
Validation mIoU for the U-Net also fluctuated strongly between epochs, so
checkpoint selection adds noise.

**The simpler model won, like for like.** With the same input features, the
Random Forest beat the U-Net on both debris F1 and mIoU at every feature set
(for example 0.803 vs 0.735 debris F1 with all features). Across feature sets
the picture is less clean: the all-features U-Net (0.735) is better than the
bands-only Random Forest (0.701). A plausible reason for the U-Net's deficit is
that sparse point-like labels, 30 epochs and 128-px crops give it little to
learn from; we did not tune it or test this.

**False alarms are low.** On the MARIDA test split, debris false alarms are
0.05–0.14% of labelled non-debris pixels for every model except the bands-only
U-Net (0.41%). On the West African patches they are 0–14
pixels out of 158,468 for every model, so none of the models invents debris on
clean coastal water and ships.

**The geographic gap is real but is not a debris result.** mIoU falls by
0.19–0.38 from the MARIDA test split to West Africa, and pixel accuracy is only
0.18–0.49. The confusion matrices (figure below) show where it goes: labelled
water is mostly read as **Ship or Clouds**, not as another water type. With all
features, the Random Forest assigns 100% of the Turbid Water pixels
(n = 36,000) and 18% of the Marine Water pixels to Ship; the U-Net assigns 87%
of Turbid Water to Ship and 13% to Clouds, and 18% of Marine Water to Clouds.
The one water-to-water confusion of note is the Random Forest reading 69% of
Sediment-Laden Water as Turbid Water. No labelled class is sent to Marine
Debris in any appreciable amount. A caveat limits how far this generalises: all
36,000 Turbid Water pixels come from one polygon in one Accra scene, so that
row reflects a single scene. The U-Net's gap is smaller than the Random
Forest's, but that is because its absolute WA mIoU is similar while its
in-domain mIoU is lower; it is not better out of domain. Feature sets do not
separate on this set: differences of 0.01–0.07 mIoU are smaller than what we
can resolve with 12 patches and one annotator. We did not test why the models
misread this water (brown, turbid, sun-lit harbour water is rare in MARIDA's
training patches), so that explanation is a hypothesis.

![West African confusion matrices](figures/wafrica_confusion.png)

**What the research question gets.** Do spectral features improve debris
segmentation? Yes on the MARIDA test split, mainly through the band indices.
Do those gains survive the shift to West Africa? We cannot say: the West
African set contains no labelled debris, so only specificity could be measured.

### 8. Limitations and ethics

Sparse annotations and inter-annotator confidence are noisy; debris pixels are
extremely rare (288 in the test split). The West African set is small (12
patches), single-annotator, not field-validated and contains no labelled
debris, so it supports only false-alarm and water-class conclusions. The U-Net
results come from one seed per feature set and the Random Forest from four. A model that misses debris can create a false sense of safety, so any
deployment should keep a human in the loop.

### 9. Conclusion

Spectral indices clearly improve floating-debris segmentation on MARIDA, for
a Random Forest (debris F1 0.70 → 0.78–0.81) and even more for a U-Net
(0.35 → 0.58–0.74); PCA gives no reliable gain and SAM a small one. The
Random Forest was the better model overall. On a new West African coast set the
models raise almost no false debris alarms, but because that set contains no
identifiable debris we cannot confirm that the recall gains transfer. Labelling
real debris events in new regions is the next step.

### References

- Kikaki K, Kakogeorgiou I, Mikeli P, Raitsos DE, Karantzalos K (2022). MARIDA: A benchmark for Marine Debris detection from Sentinel-2 remote sensing data. PLoS ONE 17(1): e0262247. https://doi.org/10.1371/journal.pone.0262247
- MARIDA dataset, Zenodo (2021). https://doi.org/10.5281/zenodo.5151941
- Biermann L, Clewley D, Martinez-Vicente V, Topouzelis K (2020). Finding Plastic Patches in Coastal Waters using Optical Satellite Data. Scientific Reports 10: 5364. https://doi.org/10.1038/s41598-020-62298-z
- Otsu N (1979). A Threshold Selection Method from Gray-Level Histograms. IEEE Trans. SMC 9(1): 62-66. https://doi.org/10.1109/TSMC.1979.4310076
- Breiman L (2001). Random Forests. Machine Learning 45: 5-32. https://doi.org/10.1023/A:1010933404324
- Ronneberger O, Fischer P, Brox T (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, LNCS 9351: 234-241. https://doi.org/10.1007/978-3-319-24574-4_28
- MARIDA quick-start repository: https://github.com/marine-debris/marine-debris.github.io

The full, verified reference list (22 entries) is in the submitted report.
