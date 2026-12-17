# Spectral-Index-Guided Segmentation of Floating Marine Debris

13 December 2026

*Image processing first, learning second: Sentinel-2 debris detection on MARIDA and on a new West African test set*

**Abdoullah Ndao** · CS 4814 · Digital Image Processing · Final project report

## Abstract

Floating plastic is one of those problems everybody agrees is bad and almost nobody can measure. Satellites look like the obvious answer: Sentinel-2 photographs every coastline on Earth every few days, and the images are free. The catch is that a piece of floating debris is usually smaller than one 10 m pixel, so what you actually see is a pixel of water that is a little brighter in the near infrared than its neighbours. Foam, sargassum, ships and muddy river water do the same thing. In this project I wanted to find out how far careful image processing gets you on this problem before anything is learned, and whether the spectral knowledge built into that processing still helps once a model is trained on top of it.

I worked on MARIDA, a public benchmark of 1,381 labelled Sentinel-2 patches, and I built my own test set of 12 patches on the West African coast, where MARIDA has no data at all. The classical pipeline (contrast stretch, filtering, an NDWI water mask, a Floating Debris Index threshold chosen with Otsu's method, then morphology) works very well on a clean open-ocean scene (F1 0.96 on one debris filament) and falls apart on the full test split (F1 0.006), because sediment-laden river water has a higher FDI than the debris itself. Giving the same indices to a Random Forest raised debris F1 from 0.70 to 0.80, and to a U-Net from 0.35 to 0.74.

Two things surprised me. Every smoothing filter I tried made things worse (a 3×3 median filter cut the Random Forest's debris F1 from 0.79 to 0.39), because debris is one or two pixels wide and smoothing erases it. And on the West African coast the models raise almost no false debris alarms, but they read hazy, dusty water as Ship and Clouds. So I can say the spectral features help on MARIDA. I cannot yet say they help in West Africa, because I found no visible debris in my 12 patches to test them on.

## 1  Why I Picked This Problem

When the project was announced I wanted something where the image processing actually mattered, and was not just a resize step before a neural network. Remote sensing turned out to be a good fit. A Sentinel-2 image is not a photo: it is 13 measurements of reflected light per pixel, from blue to short-wave infrared, and most of what people know about finding things on the sea surface is written as image processing (band ratios, spectral indices, thresholds, masks). That meant I could build a pipeline where every step has a physical reason and can be shown on screen.

Marine debris is the hard version of that problem. Debris pixels are rare (288 labelled debris pixels in the whole MARIDA test split, against more than 190,000 labelled pixels of other classes), they are mostly sub-pixel, and several other things floating on the water look almost the same. I picked the West African coast as the out-of-domain test because MARIDA does not have a single patch from there, and it is the coastline I actually care about. A model that only works where it was trained is not much use to anyone here.

The questions I set out to answer are:

- **RQ1.** How far does classical image processing alone get: an FDI threshold inside a water mask, with Otsu's method and morphological clean-up?
- **RQ2.** Do hand-engineered spectral features (eight indices, PCA, spectral angles) improve a per-pixel Random Forest and a U-Net?
- **RQ3.** How sensitive are the results to the image-processing parameters: the denoising filter, the threshold and the morphology?
- **RQ4.** Do the gains survive a move to a coast the models have never seen?

**What I did.** (1) A classical image-processing module that I can explain line by line, including my own implementation of Otsu's threshold. (2) A feature ablation: two models × four feature sets, with the Random Forest repeated over four seeds. (3) Three parameter experiments on thresholding, denoising and morphology. (4) A new 12-patch West African test set, downloaded from raw Sentinel-2 L2A data and labelled by hand. (5) A failure analysis of five cases chosen by fixed rules rather than by eye. (6) A live demo, in the terminal and on the project website, that runs every step on any image with every parameter adjustable.

## 2  What I Read

**MARIDA** ([Kikaki et al. \[1\]](https://doi.org/10.1371/journal.pone.0262247), [dataset \[2\]](https://doi.org/10.5281/zenodo.5151941)). The benchmark I use. 1,381 Sentinel-2 patches from several coastal regions, with sparse pixel annotations in 15 classes and a confidence level for every label. The authors also released baseline code and the index formulas \[21\], which I follow so my indices match theirs.

**The Floating Debris Index** ([Biermann et al. \[4\]](https://doi.org/10.1038/s41598-020-62298-z)). FDI measures how far the near-infrared reflectance sits above a baseline drawn between the red-edge and short-wave infrared bands. Water absorbs strongly in the NIR, so anything floating on it shows up as a positive bump. The authors combined FDI with NDVI to separate plastics from seaweed and other material, and one of their study sites was Accra, Ghana, which is one of my West African sites too. FDI is a refinement of [Hu's Floating Algae Index \[5\]](https://doi.org/10.1016/j.rse.2009.05.012), originally designed to detect floating algae.

**Plastic Litter Project** ([Topouzelis et al. \[6\]](https://doi.org/10.1016/j.jag.2019.03.011)). Deployed artificial floating plastic targets of known size off Lesvos and imaged them with Sentinel-2 and drones. It is one of the few places where the true size of the floating object is known, and it showed how small a target can be before it disappears into the water signal.

**Learned spatial features** ([Mifdal et al. \[7\]](https://doi.org/10.5194/isprs-annals-V-3-2021-285-2021)) and **large-scale coastal detection** ([Rußwurm et al. \[8\]](https://doi.org/10.1016/j.isci.2023.108402)). Both train convolutional networks on Sentinel-2 to detect floating objects or marine debris, so the model can use the shape and context of a filament and not only the spectrum of one pixel. They are the reason I included a U-Net next to the per-pixel Random Forest.

**The classical tools.** NDWI ([McFeeters \[9\]](https://doi.org/10.1080/01431169608948714)) for water, NDVI ([Tucker \[10\]](<https://doi.org/10.1016/0034-4257(79)90013-0>)) for vegetation, [Otsu's threshold \[11\]](https://doi.org/10.1109/TSMC.1979.4310076), CLAHE ([Zuiderveld \[12\]](https://doi.org/10.1016/B978-0-12-336156-1.50061-6)), the Spectral Angle Mapper ([Kruse et al. \[13\]](<https://doi.org/10.1016/0034-4257(93)90013-N>)), PCA ([Jolliffe and Cadima \[14\]](https://doi.org/10.1098/rsta.2015.0202)), Random Forests ([Breiman \[15\]](https://doi.org/10.1023/A:1010933404324)) and U-Net ([Ronneberger et al. \[16\]](https://doi.org/10.1007/978-3-319-24574-4_28)). For filtering and morphology I relied on Gonzalez and Woods \[22\] and the [scikit-image documentation \[17\]](https://doi.org/10.7717/peerj.453).

Table 1 sums up where this project sits relative to that work.

| Aspect | Prior work | This project |
| --- | --- | --- |
| Role of image processing | Indices as inputs, or a threshold as the whole method | Each step measured separately, before and after learning |
| Parameter sensitivity | Usually fixed settings | Threshold, filter and morphology swept; threshold picked on validation only |
| Test region | Same regions as training, or random patch splits | MARIDA test plus a new West African set with no MARIDA patches |
| Failure cases | Mostly qualitative examples | Five cases picked by fixed rules, with spectra to explain each |

*Table 1. How this project relates to the work above.*

## 3  Data

MARIDA patches are 256×256 pixels with 11 bands from 440 nm to 2200 nm, all resampled to 10 m. Each patch comes with a class mask and a confidence mask (1 high, 2 moderate, 3 low). Most pixels are unlabelled. I only train and score on labelled pixels with confidence 1 or 2; everything else is ignored by the loss and by the metrics. Like the MARIDA baselines, I fold Mixed Water, Wakes, Cloud Shadows and Waves into Marine Water, which leaves 11 classes. I use the official train, validation and test split without changes.

For the West African set I wrote a downloader that queries the public [Element 84 Earth Search catalogue \[20\]](https://earth-search.aws.element84.com/v1) for Sentinel-2 L2A scenes under 10% cloud around six coastal sites, moves each point onto nearby coastal water using an NDWI overview, and cuts a 256×256 patch with the same 11 bands at 10 m. I labelled the patches myself, as pixel polygons drawn on true-colour and FDI quick-looks, without looking at any model output. The patches are listed in their own split file, and a unit test checks that they can never leak into training, normalisation statistics or the official test split.

| Set | Patches | Labelled px (conf ≤ 2) | Debris px | Notes |
| --- | --- | --- | --- | --- |
| MARIDA train | 694 | – | 1,635 | statistics, PCA and SAM spectra fitted here only |
| MARIDA validation | 328 | – | – | model selection and threshold choice |
| MARIDA test | 359 | 193,887 | 288 | reported once |
| West Africa (mine) | 12 | 158,468 | 0 | 6 sites, Dec 2023 – Dec 2025 |

*Table 2. The data. West African sites: Dakar, Saloum Delta, Gambia estuary, Abidjan, Accra and Lagos, two patches each.*

I should say this clearly up front: I did not find any convincingly visible floating debris in my 12 West African patches. I looked hard, with FDI quick-looks, and the bright things I found were boats, surf and river plumes. Labelling a guess as debris would have been worse than labelling nothing, so the West African set has water, sediment-laden water, turbid water and ships, and no debris. That limits what it can test (Section 8).

## 4  Image Processing Before Anything Learns

All of this lives in one module, src/marida/imageproc.py, written so that each step is a short function I can show and explain. Figure 1 shows every step on one MARIDA test patch with a long debris filament.

![Every pipeline step on the open-sea debris filament](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/demo_filament.png)

*Figure 1. The pipeline on test patch S2\_17-7-16\_51PTS\_0, straight out of the demo script. (1) raw reflectance; (2) after the percentile stretch; (3) NDWI water mask; (4) FDI histogram over water with the Otsu threshold; (5) FDI map; (6) threshold + morphology; (7) U-Net classes; (8) U-Net debris.*

**Contrast stretch and gamma (point operations).** Water reflectance sits around 0.02 to 0.08, so if you just divide by the maximum, the image is almost black (panel 1). I map the 2nd to 98th percentile of the valid pixels to 0..1 and clip the rest, with an optional gamma below 1 to brighten dark water further. CLAHE \[12\] is available as an option for display. None of this changes the data the models see; it is how I, and the person labelling, can see anything at all.

**Denoising (neighbourhood filters).** A median filter replaces each pixel by the median of its k×k window, which removes isolated speckle but keeps edges. A Gaussian filter averages with weights that fall off with distance, which is smoother but blurs thin features. Both are applied to every band separately. Section 7 shows what they do to debris (spoiler: nothing good).

**Water mask (thresholding and morphology).** NDWI = (Green − NIR) / (Green + NIR) \[9\] is positive over water. I threshold it at 0. My first version had a bug that the unit tests caught: a floating object reflects strongly in the NIR, so its own NDWI is negative, and the mask cut out exactly the pixels I was trying to find. The fix is a classic morphology step: floating objects are holes surrounded by water, so I fill the holes in the mask (land touching the image border is not a hole and stays out). Then one binary erosion pulls the mask back from the shoreline, where mixed land and water pixels have a high FDI.

**Floating Debris Index.** Following Biermann et al. \[4\], FDI is the NIR reflectance minus a baseline drawn between the red-edge band (740 nm) and the SWIR band (1614 nm), evaluated at the NIR wavelength (833 nm):

> **FDI = R(NIR) − ( R(RE2) + 10 · (R(SWIR1) − R(RE2)) · (λ(NIR) − λ(RE2)) / (λ(SWIR1) − λ(RE2)) )**

Clean water has an FDI close to zero; floating material pushes it up.

**Otsu's threshold.** To pick the FDI cut automatically for each image, I use Otsu's method \[11\]. For every candidate cut t on a 256-bin histogram it splits the pixels into a low class and a high class, and computes the between-class variance:

> **σ_B²(t) = w₀(t) · w₁(t) · ( μ₀(t) − μ₁(t) )²**

where w are the class weights and μ the class means. The cut with the largest value separates the two modes best. I wrote it myself with cumulative sums instead of calling scikit-image, so I can explain every line; a unit test checks that it agrees with skimage.filters.threshold\_otsu to within 0.1 on bimodal data. Otsu always finds some cut, even in a clean scene with one mode, so I put a small floor under it.

**Morphology on the result.** A binary opening (erosion then dilation with a square structuring element) removes objects thinner than the element. Connected-component labelling with 8-connectivity, so diagonal filaments stay in one piece, lets me drop components smaller than a minimum area. The same function cleans the threshold mask and the debris class of the models' predictions.

**Spectral transforms used as features.** Eight indices computed per pixel: NDVI, FAI, FDI, SI, NDWI, NRD, NDMI and BSI, with the formulas of the MARIDA baseline \[21\]. PCA \[14\] fitted on training pixels only; the first three components explain 86.6%, 11.1% and 1.1% of the variance. The Spectral Angle Mapper \[13\] gives, for each pixel, the angle between its spectrum and the mean training spectrum of each class, which ignores overall brightness and keeps only the shape of the spectrum.

## 5  The Learned Models

**Random Forest** \[15\]. A per-pixel classifier: 150 trees, balanced class weights, trained on up to 200,000 labelled pixels sampled with at most 256 per class per patch, so the huge water classes do not drown out debris. It sees one pixel's features at a time and nothing about its neighbours.

**U-Net** \[16\]. Four levels, 32 base channels, about 7.77 million parameters. Class-weighted cross-entropy (inverse square root of class frequency) with unlabelled pixels ignored, 30 epochs, batch size 4, random 128×128 crops with rotations and flips, AdamW at a learning rate of 10⁻³ with a cosine schedule, keeping the epoch with the best validation mIoU. One U-Net took about an hour to train on my laptop.

Both models get the same input channels for a given feature set. Inputs are normalised with per-channel statistics fitted on the training split and looked up by channel name, so a model trained on fewer channels picks exactly the statistics for its own channels.

**Metrics.** Per-class F1 and IoU from a confusion matrix over labelled pixels with confidence ≤ 2; mIoU averages the classes present. My headline number is debris F1. I also report the debris false-alarm rate: the share of labelled non-debris pixels predicted as Marine Debris, because a model that cries debris on every river plume is useless in practice.

## 6  Results: Do Spectral Features Help?

| # | Model | Input channels | mIoU val | mIoU test | Debris F1 | Debris IoU | False alarms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Random Forest | bands | 0.615 | 0.581 | 0.701 | 0.540 | 0.08% |
| 2 | Random Forest | + indices | 0.628 | 0.604 | 0.791 | 0.654 | 0.05% |
| 3 | Random Forest | + indices + PCA | 0.633 | 0.596 | 0.784 | 0.645 | 0.05% |
| 4 | Random Forest | + indices + PCA + SAM | 0.642 | 0.592 | **0.803** | 0.670 | 0.05% |
| 5 | U-Net | bands | 0.451 | 0.446 | 0.353 | 0.214 | 0.41% |
| 6 | U-Net | + indices | 0.533 | 0.512 | 0.615 | 0.444 | 0.12% |
| 7 | U-Net | + indices + PCA | 0.484 | 0.457 | 0.584 | 0.412 | 0.14% |
| 8 | U-Net | + indices + PCA + SAM | 0.511 | 0.539 | 0.735 | 0.581 | 0.05% |

*Table 3. Feature ablation on the MARIDA test split (288 debris pixels). False alarms = labelled non-debris pixels predicted as debris. One seed (42) per row.*

Repeating the Random Forest ablation with four seeds gives debris F1 of 0.703 ± 0.004 (bands), 0.782 ± 0.021 (+ indices), 0.786 ± 0.003 (+ PCA) and 0.810 ± 0.016 (+ SAM). I only had time to train the U-Net once per feature set, so its differences have no variance estimate.

![Debris F1 by input features](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/debris_f1.png)

*Figure 2. Debris F1 by input features, MARIDA test split. The West African set has no labelled debris, so it has no debris F1.*

**RQ2: yes, mostly through the indices.** Every feature set beats bands alone, for both models. For the Random Forest the big step is adding the indices (+0.08 averaged over seeds). PCA adds nothing I can measure: 0.786 against 0.782 is inside the seed noise, which makes sense because PCA is a rotation of the same bands and a tree ensemble can already combine bands. SAM adds about 0.025 more, which is only around 1.5 standard deviations of the seed spread, so I would not bet much on it.

The U-Net gains a lot more in relative terms (0.353 to 0.735), probably because it has to learn ratios like FDI from only 1,635 training debris pixels, and handing them to it for free saves it the trouble. Its curve is not monotonic (PCA makes it worse than indices alone), and with one seed and 288 test pixels I do not claim that ordering means anything.

**The simpler model won.** With the same inputs, the Random Forest beat the U-Net on debris F1 and mIoU at every feature set. I did not tune the U-Net, and sparse point-like labels, 30 epochs and 128-pixel crops give it little to learn spatial context from, so this is a statement about my setup, not about U-Nets in general.

![Predictions on the two test patches with the most debris](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/test_examples.png)

*Figure 3. The two test patches with the most labelled debris pixels (chosen by count, not by how well the models did). "All features" = bands + indices + PCA + SAM.*

## 7  Parameter Experiments

### 7.1  The classical pipeline on its own (RQ1)

I swept the FDI threshold (Otsu, or fixed values from 0.005 to 0.05) and the pre-filter (none, median 3×3, median 5×5, Gaussian σ = 1). The threshold was chosen on the validation split and only then scored on test. All rows use the water mask with one erosion.

| Pre-filter | Threshold | F1 val | Precision | Recall | F1 test | False positives |
| --- | --- | --- | --- | --- | --- | --- |
| none | Otsu | 0.021 | 0.003 | 0.910 | 0.005 | 97,696 |
| none | 0.010 | 0.022 | 0.003 | 0.976 | 0.006 | 90,831 |
| none | **0.015 (chosen on val)** | 0.028 | 0.003 | 0.823 | 0.006 | 79,343 |
| none | 0.030 | 0.016 | 0.001 | 0.326 | 0.003 | 69,546 |
| median 3 | 0.015 | 0.015 | 0.001 | 0.316 | 0.002 | 78,813 |
| median 5 | 0.015 | 0.006 | 0.000 | 0.083 | 0.001 | 78,211 |
| gaussian 1 | 0.015 | 0.016 | 0.001 | 0.396 | 0.003 | 78,882 |

*Table 4. FDI thresholding on the MARIDA test split (selected rows; all 28 settings are in report/params/classical.md).*

The numbers look like a bug, so I checked them before believing them. They are not. At the chosen threshold of 0.015, the classical method finds 82% of the debris, but it also flags 79,343 non-debris pixels, and 69,812 of those are sediment-laden water. On the test split the median FDI of sediment-laden water is 0.056, more than twice the 0.025 of debris. Muddy river water scatters a lot of NIR light, and FDI cannot tell that apart from something floating. Clouds add another 6,945 false positives.

On the other hand, on the clean open-ocean patch of Figure 1, Otsu picks a threshold of 0.0257 and the result is F1 0.963 (26 true positives, 2 false positives, no misses), exactly the same as the U-Net on that patch. So the answer to RQ1 is that classical processing works where its assumption holds, a dark, uniform sea with bright things on it, and fails badly where it does not. Figure 4 shows the failure next to the Random Forest, which correctly calls the plume sediment-laden water and predicts no debris at all.

![Every pipeline step on a sediment plume](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/demo_sediment.png)

*Figure 4. A sediment plume (test patch S2\_14-9-18\_16PCC\_9). Otsu sets the FDI threshold at 0.038 and 12,485 pixels pass it (panel 6). The Random Forest with all features labels the same area sediment-laden water and predicts no debris (panels 7 and 8).*

### 7.2  Pre-filtering the bands before the Random Forest (RQ3)

Denoising before classification is textbook advice, so I retrained the Random Forest (bands + indices) with every band smoothed first.

| Pre-filter | mIoU val | mIoU test | Debris F1 | Debris IoU | False alarms |
| --- | --- | --- | --- | --- | --- |
| **none** | 0.628 | 0.604 | **0.791** | 0.654 | 0.05% |
| median 3×3 | 0.609 | 0.536 | 0.388 | 0.241 | 0.21% |
| median 5×5 | 0.562 | 0.484 | 0.220 | 0.124 | 0.24% |
| Gaussian σ = 1 | 0.635 | 0.568 | 0.504 | 0.337 | 0.15% |

*Table 5. Random Forest (bands + indices) retrained on filtered bands. The "none" row reproduces row 2 of Table 3 exactly.*

Every filter hurts, and the median filter hurts most. That made sense once I looked at the data: a debris filament at 10 m is one or two pixels wide, so inside a 3×3 window it is the minority, and the median replaces it with water. In this problem the "noise" that the filter removes is the signal. The Gaussian filter is gentler (it averages instead of voting) and loses less, but it still spreads the debris signal into neighbouring water and triples the false alarms.

How much a filter costs depends on how thin the debris is, and the demo makes this easy to see. On the test patch with the most labelled debris (27 pixels in a few narrow lines), a fixed FDI threshold of 0.015 finds all of it without filtering (F1 1.0). After a 3×3 median the F1 drops to 0.65, and after a 5×5 median every one of the 27 pixels is gone. On the wide open-sea filament of Figure 1, the same median filter costs almost nothing, because the filament is wider than the window. The filter is not wrong in general; it is wrong for objects narrower than its window, and most floating debris at 10 m is exactly that.

### 7.3  Morphology on the Random Forest output (RQ3)

| Opening | Min. area (px) | Precision | Recall | Debris F1 |
| --- | --- | --- | --- | --- |
| none | 1 (no clean-up) | 0.741 | 0.875 | **0.803** |
| none | 2 | 0.807 | 0.767 | 0.786 |
| none | 3 | 0.824 | 0.632 | 0.715 |
| none | 5 | 0.838 | 0.378 | 0.522 |
| 2×2 | 1 | 0.869 | 0.299 | 0.444 |
| 3×3 | 1 | 1.000 | 0.024 | 0.047 |

*Table 6. Removing small debris components and opening the debris mask of the all-features Random Forest. Full grid in report/params/postprocess.md.*

Morphology does exactly what it promises, which is the problem: precision goes up (0.74 to 0.87 with a 2×2 opening, and to 1.00 with 3×3), and recall collapses, because the objects it removes are the debris. A 3×3 opening keeps only 7 of 288 debris pixels. I ran this sweep on the test split to understand the trade-off, not to choose a setting, and the best setting is no clean-up at all.

![The three parameter experiments](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/params.png)

*Figure 5. The three parameter experiments. (a) recall of the FDI threshold for each pre-filter; (b) debris F1 and precision against morphology settings; (c) debris F1 (bars) and mIoU (line) for each band pre-filter.*

**RQ3 in one sentence:** for this data, the image-processing steps that help are the ones that add spectral information (indices, contrast for viewing, the water mask), and the ones that smooth or simplify the image spatially all make debris detection worse. I did not expect that when I started, and I think it is the most useful thing I learned in the project.

## 8  The West African Coast (RQ4)

| Model | Features | mIoU test | mIoU W. Africa | Δ mIoU | Pixel acc. W. Africa | Debris false alarms |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | bands | 0.581 | 0.234 | −0.347 | 0.449 | 0 / 158,468 |
| Random Forest | + indices | 0.604 | 0.223 | −0.382 | 0.420 | 4 / 158,468 |
| Random Forest | + indices + PCA | 0.596 | 0.238 | −0.357 | 0.462 | 4 / 158,468 |
| Random Forest | + indices + PCA + SAM | 0.592 | 0.247 | −0.346 | 0.485 | 4 / 158,468 |
| U-Net | bands | 0.446 | 0.237 | −0.209 | 0.179 | 14 / 158,468 |
| U-Net | + indices | 0.512 | 0.280 | −0.232 | 0.340 | 1 / 158,468 |
| U-Net | + indices + PCA | 0.457 | 0.271 | −0.187 | 0.411 | 3 / 158,468 |
| U-Net | + indices + PCA + SAM | 0.539 | 0.296 | −0.242 | 0.418 | 0 / 158,468 |

*Table 7. MARIDA test against my West African set.*

The good news first: none of the eight models invents debris on clean West African water. The worst case is 14 pixels out of 158,468. The bad news: mIoU drops by 0.19 to 0.38 and pixel accuracy is between 0.18 and 0.49. Figure 7 shows where it goes. Labelled water is mostly read as Ship or Clouds, not as another type of water. With all features, the Random Forest sends all 36,000 Turbid Water pixels and 18% of the Marine Water pixels to Ship; the U-Net sends 87% of Turbid Water to Ship and 18% of Marine Water to Clouds. Section 9 looks at why.

Two caveats keep me from reading too much into this. All 36,000 Turbid Water pixels come from one polygon in one Accra scene, so that row of the confusion matrix is really one scene. And differences between feature sets of 0.01 to 0.07 mIoU are smaller than I can resolve with 12 patches and one annotator. So for RQ4 the honest answer is: the false-alarm behaviour transfers, the water classification does not, and whether the debris gains transfer is untested.

![Two Accra patches with labels and predictions](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/wafrica_examples.png)

*Figure 6. The two Accra patches with the most labelled pixels. Predictions are shown on labelled pixels only; land and surf are not scored.*

![Confusion matrices on the West African labels](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/wafrica_confusion.png)

*Figure 7. Row-normalised confusion matrices on the West African labels, all-features models.*

## 9  Failure Analysis

I wanted the failure cases to be honest, so I did not pick them by scrolling through images. The script scripts/failure\_cases.py applies five fixed rules to the saved predictions of the all-features models and takes the worst patch for each: most labelled debris missed, most non-debris predicted as debris, most sediment flagged by the FDI threshold, most West African water predicted as Ship, and most predicted as Clouds. Figure 8 shows them, and the numbers below come from the JSON file the same script writes.

![Five failure cases](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/failure_cases.png)

*Figure 8. Five failure cases. Columns: stretched true colour, FDI, labels, and the prediction on labelled pixels (green right, red wrong). Rows 1 and 2 are 64×64 zooms around the errors.*

**Case 1: debris read as natural organic material (S2\_17-7-16\_51PTS\_0, Random Forest).** This is the patch where the forest misses the most debris, and even here it gets 20 of 26 debris pixels right. The 6 it misses are labelled Natural Organic Material. Both classes are dim floating matter with a small NIR bump, the median FDI of debris in this patch is 0.052, and at 10 m both are mixed with water inside the pixel, so the spectra that reach the sensor are very close. Natural Organic Material also has only 653 training pixels, so the forest has little to separate the two. A per-pixel model has no way to use the fact that these pixels sit in the middle of a long debris filament.

**Case 2: false debris at the edge of a sediment plume (S2\_14-9-18\_16PCC\_18, Random Forest).** 15 of 21,776 sediment-laden pixels become debris, and they are not random: they sit along the boundary between the plume and the shore, next to the river mouth. Those pixels mix bright sediment, darker water and sometimes beach, and a mixture of bright and dark can land in the same part of feature space as a dim floating object. It is a small error, but it is the kind that would show up as a believable "debris line" on a map.

**Case 3: the classical threshold on sediment (S2\_14-9-18\_16PCC\_9).** The FDI threshold of 0.015 flags 16,986 of 17,216 labelled sediment-laden pixels as debris. Sediment raises reflectance in the red and NIR (the mean red reflectance of the labelled sediment here is 0.126, against about 0.016 for clear marine water in training), and FDI measures exactly an NIR excess. A single index with a single threshold has no way to know that this excess comes from particles in the water rather than objects on it. The learned models solve this case because they also see the visible bands and the other indices.

**Case 4: turbid water read as Ship (S2\_28-01-24\_30NZM\_01, Accra, Random Forest).** All 36,000 labelled turbid-water pixels are predicted as Ship. I compared the spectra. MARIDA's training turbid water has a mean NIR reflectance of 0.014 and SWIR of 0.007; the Accra water has 0.073 and 0.060, five to nine times higher, and its spectrum is almost flat from red to SWIR. Water should be nearly black in the SWIR, so that much SWIR suggests haze or another atmospheric effect, not the water itself. A flat, moderately bright spectrum is what ships look like in MARIDA (training ships: red 0.116, NIR 0.109, SWIR 0.078), and the forest has never seen water like this, so it picks the closest thing it knows.

**Case 5: hazy water read as Clouds (S2\_16-12-23\_31NEH\_01, Lagos, U-Net).** All 14,700 labelled marine-water pixels become Clouds. The scene is from 16 December, in the Harmattan season, when dust from the Sahara hangs over the Gulf of Guinea, and the catalogue reports only 0.03% cloud. The water spectrum is flat at about 0.05 to 0.07 from blue to SWIR (SWIR 0.050, against 0.009 for training marine water). Haze adds a roughly constant brightness to every band, and "flat and brighter than water" is a description of a thin cloud. The Accra scene in case 4 is from late January, also Harmattan season. I think dust haze explains both cases, but I have not tested it (for example with an aerosol product), so I am calling it a hypothesis.

**What the failures have in common.** Cases 1 and 2 are about pixel size: debris is smaller than a pixel, so the model only ever sees mixtures. Case 3 is a single index asked to do too much. Cases 4 and 5 are about the domain: West African water in the dry season is brighter and flatter than anything in MARIDA, and a classifier can only map it to the nearest class it was trained on. Adding a few labelled hazy-water patches to training, or normalising each scene with a water reference before classification, are the first things I would try.

## 10  Reproducibility

Everything is driven by one configuration file, configs/default.yaml, and every script accepts overrides on the command line, so no experiment needs a hand-edited file. Seeds are fixed (42 by default). The tables in this report are generated from the results.json files the experiments write (scripts/summarize.py and scripts/param\_experiments.py), not typed by hand.

To check that the numbers really come out of the code, I retrained the all-features Random Forest from scratch while writing this report. Its debris F1 on the test split is 0.80254777, identical to the 8th decimal to the run in Table 3. The "none" row of the pre-filter experiment, which also retrains a forest from scratch, reproduces the 0.791 of Table 3 row 2.

The repository has unit tests that build tiny synthetic GeoTIFF patches, so they run in about ten seconds without the dataset or a GPU. They cover the indices, PCA, SAM, the metrics, the split guarantees, the West African labelling, and the image-processing functions including Otsu.

| Step | Command (from the project root, PYTHONPATH=src) |
| --- | --- |
| Download and prepare | python scripts/download\_marida.py; python scripts/prepare.py |
| Feature ablation | python scripts/run\_ablation.py --set device=mps |
| Parameter experiments | python scripts/param\_experiments.py classical \| postprocess \| prefilter |
| Failure cases | python scripts/failure\_cases.py |
| West African set | python scripts/build\_wafrica.py; python scripts/label\_patches.py ... |
| Demo (terminal) | python scripts/demo.py --stem S2\_17-7-16\_51PTS\_0 |
| Tests | python -m pytest tests -q |

*Table 8. How to regenerate every result in this report.*

## 11  The Live Demo

The defence means running the code on an image I have not prepared, so I built the demo twice: once in the terminal, where it uses exactly the same functions as the experiments, and once on the project website, where nothing has to be installed.

**In the terminal.** scripts/demo.py runs the six steps of Section 4 and then a model on one image, prints what each step did (the Otsu threshold it picked, how much of the image is water, how many pixels survive the morphology) and saves the eight panels you see in Figures 1, 4 and 9. The image can be a MARIDA patch (--stem), any 11-band GeoTIFF (--image), or just a latitude and longitude. In the last case it searches the public Sentinel-2 L2A archive through the same STAC catalogue I used for the West African set, takes the clearest scene in the date range and cuts a 256×256 patch out of it, so a new image is one command away. Every parameter is a flag: --stretch, --gamma, --clahe, --denoise and --size, --ndwi and --erode, --fdi-threshold (a number or otsu), --otsu-floor, --opening, --min-area and --model.

**On the website.** The site is no longer online; the demo lives in the repository at `presentation/web/demo/` - open `index.html` in a browser and it does the same thing. I ported the image-processing steps to JavaScript and exported the U-Net to ONNX, so it runs on the visitor's own machine, with no server behind it. You can pick one of eight sample patches (the filament, the sediment plume, the Accra and Lagos failure cases, the Dakar scene below, and so on) or upload your own GeoTIFF, and every slider re-runs the whole chain in a fraction of a second. A table underneath scores both the FDI threshold and the model against the labels and updates as you move things, which is the easiest way I found to show why a median filter is a bad idea here. The current settings can be copied as a link, so I can prepare a view and open it straight away during the presentation.

I did not want the website to be a second implementation that quietly disagrees with the first. The exported U-Net gives the same class as PyTorch on 100% of pixels (largest logit difference 4×10⁻⁶), and a small script, presentation/src/webdemo\_parity.mjs, runs the JavaScript pipeline under Node on all eight samples and checks the Otsu threshold, the water mask, every filter, the morphology and the U-Net output against the Python code. They all match. The one place they can differ by a few pixels is an uploaded image, because the website stores reflectance as integers (×10,000) the way Sentinel-2 delivers it: on the sediment plume that changes the threshold mask from 12,485 to 12,473 pixels.

The Random Forest is the one thing I could not put in the browser: 150 full-depth trees are hundreds of megabytes. For the sample patches the website shows its predictions computed in Python; for an uploaded image it offers the U-Net only.

**A scene I had never seen.** Figure 9 is a Sentinel-2 scene of the Dakar coast from 9 November 2026, downloaded with the coordinates command while I was writing this section. The classical pipeline does what Section 4 predicts: Otsu picks a threshold of 0.055 and keeps 80 pixels, and every one of them is the ship in the top right, because a ship is also bright in the near infrared. The Random Forest calls the ship a ship and marks no debris at all. It also shows the West African problem from Section 8 again: the town is read as Ship and part of the open water as Clouds, since MARIDA has no land class and no water that looks like this.

![The demo on an unseen Dakar scene](https://raw.githubusercontent.com/utachicodes/cs4814-marida-marine-debris/main/report/figures/demo_dakar.png)

*Figure 9. The terminal demo on an unseen scene, Dakar, 9 November 2026 (python scripts/demo.py --lat 14.66 --lon -17.42 --start 2026-11-01 --end 2026-12-10 --snap-to-coast).*

## 12  Limitations

- **Very few debris pixels.** 1,635 for training and 288 for testing, at confidence ≤ 2. A handful of pixels changes debris F1 by a few hundredths, which is why I report seeds for the Random Forest and avoid strong claims about small differences.
- **One seed for the U-Net.** Each U-Net took about an hour; I did not have time to repeat them.
- **The West African set has no debris.** It is small (12 patches), labelled by one person (me), not checked in the field, and it can only measure false alarms and water classification. One scene supplies all the turbid-water pixels.
- **No land class.** MARIDA only labels sea-surface classes, so both models assign land to whatever class is closest. Any real use needs a land mask first; my NDWI water mask would do.
- **Parameter sweeps on test.** The morphology sweep and the pre-filter sweep are reported on the test split to understand the trade-offs. I did not pick a setting from them; the only tuned value, the FDI threshold, was chosen on validation.
- **Ethics.** A detector that misses debris can give a false sense that a coast is clean, and one that flags river plumes can send clean-up boats to the wrong place. These outputs should guide a human, not replace one.

## 13  Conclusion

Image processing got me a long way and then hit a wall. A water mask, a Floating Debris Index and Otsu's threshold find debris almost perfectly on a clean sea, and fail on the full benchmark because muddy water looks like floating material in the NIR. The same spectral knowledge, given to a Random Forest as features, lifts debris F1 from 0.70 to 0.80, and gives a U-Net more than twice its bands-only score.

The spatial steps I expected to help (median and Gaussian filtering, opening, small-object removal) all hurt, because the objects are as small as the pixels. On a coast the models have never seen, they stay quiet about debris but misread dusty water as ships and clouds. The next step is clear, if not easy: find and label real debris events on the West African coast, and teach the models what dry-season water looks like.

## References

1. Kikaki K, Kakogeorgiou I, Mikeli P, Raitsos DE, Karantzalos K. MARIDA: A benchmark for Marine Debris detection from Sentinel-2 remote sensing data. PLoS ONE 17(1): e0262247, 2022. <https://doi.org/10.1371/journal.pone.0262247>
2. Kikaki K, Kakogeorgiou I, Mikeli P, Raitsos DE, Karantzalos K. MARIDA: Marine Debris Archive (dataset). Zenodo, 2021. <https://doi.org/10.5281/zenodo.5151941>
3. Drusch M, et al. Sentinel-2: ESA's Optical High-Resolution Mission for GMES Operational Services. Remote Sensing of Environment 120: 25–36, 2012. <https://doi.org/10.1016/j.rse.2011.11.026>
4. Biermann L, Clewley D, Martinez-Vicente V, Topouzelis K. Finding Plastic Patches in Coastal Waters using Optical Satellite Data. Scientific Reports 10: 5364, 2020. <https://doi.org/10.1038/s41598-020-62298-z>
5. Hu C. A novel ocean color index to detect floating algae in the global oceans. Remote Sensing of Environment 113(10): 2118–2129, 2009. <https://doi.org/10.1016/j.rse.2009.05.012>
6. Topouzelis K, et al. Detection of floating plastics from satellite and unmanned aerial systems (Plastic Litter Project 2018). International Journal of Applied Earth Observation and Geoinformation 79: 175–183, 2019. <https://doi.org/10.1016/j.jag.2019.03.011>
7. Mifdal J, et al. Towards Detecting Floating Objects on a Global Scale with Learned Spatial Features Using Sentinel 2. ISPRS Annals V-3-2021: 285–293, 2021. <https://doi.org/10.5194/isprs-annals-V-3-2021-285-2021>
8. Rußwurm M, et al. Large-scale detection of marine debris in coastal areas with Sentinel-2. iScience 26(12): 108402, 2023. <https://doi.org/10.1016/j.isci.2023.108402>
9. McFeeters SK. The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features. International Journal of Remote Sensing 17(7): 1425–1432, 1996. <https://doi.org/10.1080/01431169608948714>
10. Tucker CJ. Red and photographic infrared linear combinations for monitoring vegetation. Remote Sensing of Environment 8(2): 127–150, 1979. <https://doi.org/10.1016/0034-4257(79)90013-0>
11. Otsu N. A Threshold Selection Method from Gray-Level Histograms. IEEE Transactions on Systems, Man, and Cybernetics 9(1): 62–66, 1979. <https://doi.org/10.1109/TSMC.1979.4310076>
12. Zuiderveld K. Contrast Limited Adaptive Histogram Equalization. In Graphics Gems IV, Academic Press, 474–485, 1994. <https://doi.org/10.1016/B978-0-12-336156-1.50061-6>
13. Kruse FA, et al. The spectral image processing system (SIPS): interactive visualization and analysis of imaging spectrometer data. Remote Sensing of Environment 44(2–3): 145–163, 1993. <https://doi.org/10.1016/0034-4257(93)90013-N>
14. Jolliffe IT, Cadima J. Principal component analysis: a review and recent developments. Philosophical Transactions of the Royal Society A 374: 20150202, 2016. <https://doi.org/10.1098/rsta.2015.0202>
15. Breiman L. Random Forests. Machine Learning 45: 5–32, 2001. <https://doi.org/10.1023/A:1010933404324>
16. Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, LNCS 9351: 234–241. <https://doi.org/10.1007/978-3-319-24574-4_28>
17. van der Walt S, et al. scikit-image: image processing in Python. PeerJ 2: e453, 2014. <https://doi.org/10.7717/peerj.453>
18. Pedregosa F, et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research 12: 2825–2830, 2011. <https://jmlr.org/papers/v12/pedregosa11a.html>
19. Paszke A, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019. <https://arxiv.org/abs/1912.01703>
20. Element 84. Earth Search STAC API, Sentinel-2 L2A collection (contains modified Copernicus Sentinel data). <https://earth-search.aws.element84.com/v1>
21. MARIDA quick-start code and baseline formulas. <https://github.com/marine-debris/marine-debris.github.io>
22. Gonzalez RC, Woods RE. Digital Image Processing, 4th edition. Pearson, 2018. ISBN 978-0-13-335672-4.
