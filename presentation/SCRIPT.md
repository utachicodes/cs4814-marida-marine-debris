# Presenter script

There are **13 slides**. This script matches them slide by slide.
The words in quotes are simple on purpose: you can read them as they are.
Each slide also has a short **Concept** (the idea, if you are asked) and
**Q&A** (likely questions, with short answers).

On the web deck, dotted terms show a definition when you hover them.
Appendix C lists every one, in the same plain words.

All numbers come from the same result files the slides are built from.

---

## Part 0 · The 30-second version (if someone asks before you start)

> I used Sentinel-2 satellite images of the sea. I asked two things.
> How far does plain image processing get at finding floating debris?
> And does adding spectral features help a learned model?
> Then I tested the result on the West African coast, which the model never saw.
> Short answer: indices clearly help on the benchmark. Smoothing filters always hurt.
> On the new coast, models do not invent debris, but they misread the water.

---

## Part 1 · The setup (slides 1–6)

### Slide 1 – Title

> Hello, I am Abdoullah. This project is about finding floating marine debris
> in Sentinel-2 satellite images. Can hand-made spectral features help a model
> find debris? And do they still help on a coast the model has never seen?

**Concept.** "Segmentation" means giving every pixel a class, not just saying
"debris is somewhere in this image". "Spectral-index-guided" means the model
gets hand-made band mixes, not only raw bands.

### Slide 2 – The problem (with spectra)

> Floating debris is tiny, rare, and easy to confuse.
> First, size: the sharpest images have 10-metre pixels, and debris often
> fills only part of a pixel. So it mixes with the water around it.
> Second, rarity: only 288 test pixels are labelled debris, against 190,000
> labelled pixels of other classes. A lazy model can just predict water
> everywhere, and win.
> Third, look-alikes: foam, seaweed, ships and muddy water also look bright.
> This picture is the average spectrum of each class. Debris is dim: below
> 0.065 in visible light, with a small bump near 842 nm. Seaweed jumps at the
> red edge; water never does that. Foam and ships are 2 to 4 times brighter.
> So brightness alone is not enough.
> A spectral index is a simple recipe: mix a few bands into one number, so
> one kind of surface stands out. NDVI compares near-infrared with red.
> Plants score high. Water does not.
> So this project is image processing first, learning second.

**Concept.** Each pixel is a mix: water plus a bit of object. The object does
not change the colour much; it shifts it a little. That is why contrasts
between bands matter more than brightness. Reflectance is how much light
comes back at each wavelength — like a fingerprint. The red edge (the steep
rise between red and near-infrared, around 700–750 nm) belongs to plants and
floating organic matter, not to water. One more detail from the picture:
debris and water overlap in the shortwave infrared, so *ratios* between
bands help more than raw values there — that is exactly what spectral
indices do.

**Q&A.** *Why is 288 pixels a problem?* A few mistakes move the score a lot.
That is why I repeat the forest four times, and why I do not over-claim from
the U-Net, which was run once.
*Why not just use brightness?* Foam, ships and muddy water are all brighter
than debris. The shape of the spectrum separates them.

### Slide 3 – Four questions, two datasets

> Four questions. RQ1: how far do hand-built steps get, before any learning?
> RQ2: do spectral features — indices, PCA, SAM — improve the models?
> RQ3: how much do filter, threshold and shape settings matter?
> RQ4: do the gains survive on a coast the models have never seen?
> Two datasets. MARIDA, the public benchmark: 1,381 patches, 11 bands, only
> labelled pixels count, and 288 debris pixels in its test split.
> West Africa, which I built: 12 patches from Dakar to Lagos, labelled by
> hand — 158,468 labelled pixels, but no debris labelled.
> Before I ran anything, I expected indices to help, and the gain to shrink
> in West Africa. I also thought smoothing would help. It did not.
> West Africa can test false alarms, not debris finding.

**Concept.** Each question has its own test: RQ1 a hand-built method, RQ2 a
controlled comparison, RQ3 one change at a time, RQ4 new data from a new
region. West Africa is a *geographic* hold-out: the whole region is unseen,
so no near-duplicate patches can leak between train and test.
Dataset details, in case you are asked: MARIDA patches are 256×256 pixels at
10 m, 11 bands from 440 to 2200 nm, 15 classes originally. I keep only High
and Moderate confidence labels, and merge Mixed Water, Wakes, Cloud Shadows
and Waves into Marine Water, leaving 11 classes. I use the official train,
validation and test splits exactly as published, so my numbers are
comparable. For West Africa: 12 patches from December 2023 to December
2025, under 10% cloud, from Dakar and the Saloum Delta (Senegal), the
Gambia coast, Abidjan (Côte d'Ivoire), Accra (Ghana) and Lagos (Nigeria).
I drew the labels myself as polygons on RGB and FDI preview images
(quick-looks), without looking at any model output, so the labels cannot
be biased by the predictions.

**Q&A.** *Why merge MARIDA classes?* Four rare water classes behave the same
here; merging them makes the scores less noisy. *Why no debris in West
Africa?* I could not label any with confidence, and labelling unseen things
would corrupt the test — so the set tests false alarms and water classes.

### Slide 4 – Classical steps, and where they break

> Before any model, six hand-built steps: make the image clear, clean a
> little, find the water with NDWI, score each pixel with FDI, pick a cut-off
> automatically with Otsu using water pixels only, then clean the shape and
> remove tiny specks.
> This picture is one clean debris line at sea. Each image shows the same
> patch after one more step. Otsu chooses 0.0257 and keeps 115 pixels.
> The U-Net finds 142.
> But on muddy river water the same cut fails: muddy water's median FDI is
> above most debris. On the full test set, the best fixed cut reaches F1
> 0.006 with about 79,000 false positives. The Random Forest marks 0 of
> those plume pixels as debris. That is why we move on to learning models.

**Concept.** Each step has one job: stretch, clean, mask, score, cut, tidy.
The full step names, if asked: (1) point operations — a 2–98 percentile
stretch, gamma, optional histogram equalisation; (2) denoise — a median or
Gaussian neighbourhood filter; (3) water mask — NDWI above 0, holes filled,
edges eroded once (the floating object itself is a hole in the mask, which
is why the erosion keeps it); (4) FDI — near-infrared brightness minus a
red-edge baseline, because floating material lifts the near-infrared above
what the red edge predicts; (5) Otsu threshold, implemented by hand and
computed over water pixels only — it picks the cut that best splits the
histogram into two groups; (6) morphology — an opening, then specks smaller
than N pixels are removed, counting diagonal neighbours (8-connectivity).
An index is a guess — "floating things have a near-infrared bump". Muddy
water fits the same guess, so one number cannot separate the two. A model
with many inputs can learn the difference. Numbers for the picture: the
clean filament is patch S2_17-7-16_51PTS_0; Otsu picks t = 0.0257 and keeps
115 pixels; the U-Net finds 142. On the sediment plume the median FDI of
the muddy water is about 0.038 — above most debris — which is why the same
cut fails there. On the full test split the best fixed cut (chosen on
validation, not test) reaches recall 0.823 but F1 only 0.006, with 79,343
false positives.

**Q&A.** *Why is the object a hole in the water mask?* NDWI marks water; a
floating object is not water, so after filling holes the objects are the
holes. *Why Otsu?* It picks the cut that best splits the histogram, per
image.

### Slide 5 – Features and models

> Four feature families, added one at a time. An index mixes bands into one
> number so one surface stands out. NDVI mixes near-infrared and red;
> dividing by the sum removes sun-angle and haze effects. FDI compares
> near-infrared with a red-edge baseline.
> Bands: the 11 raw bands. Indices: 8 recipes. PCA: 3 summary channels.
> SAM: 11 channels, one per class.
> Two models get the same inputs. The Random Forest labels each pixel on
> its own: 150 trees, rare classes count more, up to 200,000 training
> pixels. The U-Net also sees the area around each pixel: about 7.8 million
> parameters, 30 training rounds.
> All statistics come from training data only.

**Concept.** NDVI = (B08 − B04)/(B08 + B04): high for plants, low for water;
dividing by the sum cancels sun angle and haze that scale all bands
together. FDI = B08 minus a red-edge baseline: high for floating material.
PCA finds the main directions of spectral variation across training pixels
(a rotation of the bands — it adds no new information, which is why it does
not help later). SAM, the spectral angle mapper, compares the *shape* of a
pixel's spectrum with each class's average spectrum, ignoring brightness —
think angle between two lists of 11 numbers. Implementation detail worth
mentioning: normalisation, the PCA basis and the SAM reference spectra are
all fitted on the training split only, and are looked up by channel name,
so every feature subset gets exactly its own training-only statistics —
nothing from validation, test or West Africa can leak in.
The forest has no surroundings but little to learn: 150 trees, balanced
class weights, up to 200,000 sampled training pixels with at most 256 per
class per patch. The U-Net is a four-level encoder–decoder (32 base
channels, about 7.77 million parameters) with skip connections, trained
with class-weighted cross-entropy that ignores unlabelled pixels, AdamW
with a cosine learning-rate schedule, for 30 epochs on 128-pixel crops.
Comparing the two asks whether spatial context buys more than it costs
when debris examples are scarce.

**Q&A.** *Why not just the 11 bands?* We do — that is the baseline set. The
question is whether hand-made mixes add anything. That is RQ2. *Why weight
rare classes?* Debris is ~0.1% of pixels; without weighting, the model wins
by ignoring it.

### Slide 6 – Scores and rigour

> Four numbers. Debris F1 is our main score, on labelled pixels only. Mean
> IoU averages, per class, how much prediction overlaps truth. False alarms
> count non-debris wrongly called debris. Gain over bands is how much the
> debris score rises with engineered features.
> And staying honest: statistics come from training data only, and each
> patch stays in its split. An early bug could leak West African patches
> into training — a test now catches that. One script runs the whole
> pipeline: download, prepare, train, evaluate, report. All 40 tests pass,
> using tiny fake images, in seconds.

**Concept.** Accuracy is the wrong number here because water is almost
everything. F1 is the harmonic mean of precision and recall — high only if
both are high. IoU instead is TP/(TP+FP+FN): the overlap of prediction and
truth divided by their union; it punishes wrong pixels a bit more, but
ranks models almost the same way. All scores use labelled pixels with
confidence ≤ 2 only; unlabelled pixels are ignored by the loss and by every
metric. Leakage means test information sneaks into training — through
statistics, duplicated patches, or tuning on the test score — and inflates
results silently. Each guard closes one path: training-only statistics,
exact split membership by patch name (a regression test fails if a held-out
patch ever reaches another split), and tuning choices made on validation,
never on test. Reproducibility means: same data, same settings, same
script, same numbers — every setting lives in one YAML config file, each
script accepts `--set key=value` overrides, an interrupted ablation resumes
where it stopped, and `scripts/run_all.sh` chains download → prepare →
train → evaluate → report. The 40 tests build tiny synthetic GeoTIFF
patches, so the suite runs in seconds without the dataset or a GPU.

**Q&A.** *Did leakage happen?* Not in the final results. The early bug was
caught before any reported number, and a test now enforces the split.

---

## Part 2 · The answers (slides 7–11)

### Slide 7 – RQ1: classical processing

> RQ1: how far do hand-built steps get?
> On a clean sea, very far: debris F1 0.96 on that one debris line.
> On the full test set, the score collapses to F1 0.006.
> At the chosen cut, it finds 82% of the debris. But it also flags 79,343
> wrong pixels. Of those, 69,812 are muddy water. Muddy water has a higher
> FDI (0.056) than debris itself (0.025).
> Verdict: answered. This works on a clean, dark sea. It fails when muddy
> water is brighter than debris.

**Concept.** The two results do not contradict each other. It is the same
method measured where its assumption holds, and where it does not. That is
the honest answer to "how far does it get". How to read the table: each row
is one filter × threshold setting; the highlighted row was chosen on the
validation split, then measured once on test — so the test number is not
tuned. On the clean filament the same classical chain gets 26 true positives,
2 false positives and 0 misses (F1 0.96). Test-wide, muddy sediment-laden
water has median FDI 0.056, more than twice the debris median 0.025, and
69,812 of the false positives are exactly that sediment class.

### Slide 8 – RQ2: features

> RQ2: do features help? Yes. The indices do the work.
> Forest: raw bands 0.701. Plus indices 0.791. Plus PCA 0.784. Plus SAM 0.803.
> Over four runs with different seeds: 0.703 to 0.810.
> U-Net: 0.353, then 0.615, 0.584, 0.735. Every feature set beats raw bands.
> PCA adds nothing: it only rearranges the same bands.
> SAM adds about 0.025 for the forest. The U-Net was run once per feature
> set, so I do not trust its order.
> The shading shows the same F1 as a bar. There are only 288 debris pixels,
> so small gaps mean little.

**Concept.** This is an ablation: add one feature family at a time, keep
everything else fixed. The ± number is the spread over four random seeds —
the forest's debris F1 is 0.703 ± 0.004 with raw bands, 0.782 ± 0.021 with
indices, and 0.810 ± 0.016 with SAM on top. A gap smaller than that spread
is not evidence: PCA's change (0.791 → 0.784 at the fixed seed) is inside
the noise, while SAM's +0.025 is about 1.5 seed standard deviations —
suggestive, not iron-clad. If you picture the old bar chart, blue was the
forest and orange the U-Net: the message was the same — the first jump
(bands → indices) dominates, and the forest sits above the U-Net at every
feature set. The U-Net curve (0.353 → 0.615 → 0.584 → 0.735) is not
monotonic and rests on one run per set, so I do not claim its ordering
means anything.

**Q&A.** *Why does PCA not help?* It rearranges the same information; trees
already try many band combinations. *Why does SAM help a little?* It adds
brightness-invariant shape information.

### Slide 9 – RQ3: sensitivity

> RQ3: how much do the settings matter? A lot. Every smoothing step costs
> debris pixels.
> Left: the FDI cut and the filter. Precision never passes 0.004. Filtering
> only lowers recall.
> Middle: shape clean-up after the forest. Keep blobs of 2+ pixels: F1 0.786.
> A 3×3 opening leaves 0.047. Debris is only 1–2 pixels wide, so it vanishes.
> Right: filter before the forest. Debris F1 is 0.791 with no filter, 0.388
> after median 3, 0.220 after median 5.
> Verdict: answered. Steps that add colour information help. Steps that
> smooth the image hurt. The debris is as small as the noise.

**Concept.** A filter replaces a pixel by the median of its neighbours.
Fine for noise — but when the object is smaller than the neighbourhood, the
object is averaged away with the water. The three panels in detail:
(a) FDI threshold × filter — precision never passes 0.004 at any setting,
and filtering only lowers recall, because the cut already fires on mud;
(b) morphology applied to the forest's output — keeping blobs of at least
2 pixels gives F1 0.786, the best of the sweep, while a 3×3 opening
(erode, then grow back) leaves F1 0.047, because debris is 1–2 pixels wide
and the opening deletes it outright; (c) pre-filtering the bands before
the forest — debris F1 goes 0.791 (no filter) → 0.388 (median 3) → 0.220
(median 5). The pattern is consistent: every step that adds spectral
information helps; every step that smooths or simplifies spatially hurts.

**Q&A.** *But denoising usually helps — why not here?* It helps when noise is
bigger than the object. Here debris is 1–2 pixels, so any 3×3-or-larger
filter removes exactly the signal. The sweep measures this.

### Slide 10 – RQ4: the unseen coast

> RQ4: do the gains survive on a coast the models have never seen?
> No model invents debris on clean West African water — the worst case is
> 14 pixels out of 158,468. But the overall score, mIoU, falls by 0.19 to
> 0.38. Water is often read as Ship or Clouds.
> This picture: each row is the truth, each column is what the model said.
> Turbid Water has 36,000 labelled pixels. The forest calls all of them
> Ship; the U-Net calls 87% Ship. On the Accra patches, clean water is
> mostly right, but brown turbid water becomes Ship in both models.
> Caveat: 12 patches, one labeller, and no debris is labelled — so debris
> finding here is untested. Verdict: partial answer.

**Concept.** This is a domain shift: new data looks different from training
data. The interesting part is *which* errors appear — water classes fail,
false-alarm behaviour stays safe. How to read the table: MARIDA mIoU is the
same model's score on familiar data; the West Africa column is the unseen
coast; the gap is their difference (−0.19 to −0.38 across all eight
model/feature combinations), and pixel accuracy on West Africa is only
0.18–0.49. mIoU averages per class present, so one class read completely
wrong drags it down even when most pixels are right. The confusion picture
adds the mechanism: rows are truth, columns are prediction; Turbid Water
(36,000 labelled pixels, all from a single scene) goes 100% to Ship in the
forest and 87% in the U-Net, and *no* row sends pixels to Marine Debris —
which is the transferable good news. The example patches behind it: on
clean water both models are mostly right (the U-Net paints part of it
turbid); on the brown turbid Accra patch both mostly say Ship. Predictions
are only scored on labelled pixels; land and surf are not scored. Caveats
to state out loud: 12 patches only, one labeller, and the Turbid Water
label comes from a single scene — so the exact size of the drop is
uncertain even though its direction appears in every combination.

**Q&A.** *Is that your pipeline's fault or the data's?* Probably both: the
set is small, single-labeller, and unlike the training data. I report it as
a limitation, not a proven failure.

### Slide 11 – Failure analysis

> Five failure cases, picked by fixed rules, not by hand.
> Missed debris: a thin filament — 6 labelled debris pixels read as
> natural organic material, because mixed pixels look like organic matter.
> False debris: the edge of a bright muddy plume — 15 sediment pixels
> called debris by the model.
> Classical cut: muddy water above the threshold — 16,986 of 17,216
> labelled sediment pixels on that plume pass the FDI cut.
> Ship: brown coastal water never seen in training — all 36,000 turbid
> pixels become Ship.
> Clouds: hazy water in the dry Harmattan season — 14,700 pixels read as
> Clouds.
> Two causes: debris thinner than one pixel, and water the model has
> never seen.

**Concept.** Error analysis is the bridge from scores to causes. Fixed rules
make the examples representative, not cherry-picked. Arrows on the slide
read: labelled pixels → what the model called them.

---

## Part 3 · The live demo (slide 12)

Open `presentation/web/demo/` in a browser (the public site is no longer
online). It is a four-chapter story; only one chapter is on screen at a time.
Press `1`–`4`, the pills, or the `‹ ›` arrows to move. The four sidebar
buttons are the research questions. Each one loads a patch, jumps to the
chapter that shows its answer, and shows a big bold verdict banner at the
top with the live numbers for that patch — read the banner out loud, then
point at the images.

> This is the same pipeline running live in your browser. The classical steps
> are a JavaScript copy of the Python code, and the U-Net runs here too.
> Nothing is pre-rendered.

**Chapter 1 · Where is the water?** (default)

> First, the water mask. NDWI separates sea from land and surf. Holes are
> filled, edges shrunk, because the objects I care about are holes in the
> water. Everything white is set aside. Nothing later looks at it again.

**Chapter 2 · What floats?** (press `2`)

> FDI is one number per pixel: is near-infrared higher than the red-edge
> baseline predicts? Left: the score over water pixels. Right: its histogram.
> Are there two humps — water and debris — or one smear? On a clean debris
> line you can almost see the debris shoulder. On muddy water there is no
> clean cut. That is the next chapter.

**Chapter 3 · Where do we cut?** (press `3`)

> Now the threshold and shape clean-up. The table scores it against the hand
> labels. Red is what it calls debris. Lower the fixed threshold in
> Fine-tune: recall rises, F1 collapses. That is RQ1 in one interaction.
> Then try opening 3: the debris disappears. That is RQ3.

**Chapter 4 · What does a model add?** (press `4`)

> Left: the model's classes. Right: the hand labels. Where the threshold
> failed on the plume, the model does not fire. It has seen foam and sediment
> before, and it sees all bands at once.

**The four presets** (sidebar, if time allows) — each shows its verdict banner:

- **RQ1 · How far does a threshold get?** — "A threshold alone cannot tell debris from muddy water."
- **RQ2 · What does a trained model add?** — "The trained model finds the line — and ignores the mud."
- **RQ3 · What does median 5 destroy?** — "Median 5 deletes the debris completely."
- **RQ4 · What happens on a new coast?** — "On a new coast, muddy water becomes Ship."

Close the demo with:

> The demo shows the ideas. The earlier slides give the numbers.
> A check script confirms the browser and Python versions agree on
> eight patches — 80 of 80 pixel checks match.

---

## Part 4 · Close (slide 13)

### Slide 13 – Scoreboard and conclusions

> Four verdicts. RQ1, answered: hand-built steps work on a clean sea
> (F1 0.96), but fail on the full test set (F1 0.006). Muddy water is
> brighter than debris.
> RQ2, answered on MARIDA: indices raise the debris score a lot — forest
> 0.70 to 0.81 over four seeds, U-Net 0.35 to 0.74 in one run. PCA adds
> nothing. SAM adds a little.
> RQ3, answered: smoothing always lowers the score. Median 3 gives 0.388
> instead of 0.791. A 3×3 opening leaves 0.047.
> RQ4, partial: almost no false debris on new water, 0–14 of 158,468
> pixels. But the overall score drops, and water is read as Ship or
> Clouds. Debris finding on new water is untested, because no debris is
> labelled there.
> What I can claim: on MARIDA, indices help; with the same inputs, the
> simpler forest beat the U-Net every time; no model invents debris on
> clean West African water.
> What I cannot claim: debris finding on a new coast; the U-Net ranking,
> from one run per feature set; and why exactly the new water is misread.
> Next: label real debris in new regions, and teach the models
> dry-season water.
> Thank you — questions welcome.

**Concept.** Separating "supported" from "not shown" is what makes a
conclusion credible: a result you can defend, a limitation you name
yourself, a next step that follows from it. "Partial" is a result, not a
failure.

---

## Appendix A · Q&A bank

Answers are 1–3 sentences. Lead with the direct answer, then the reason,
then a number if you have one.

### About the data

**"Is 288 debris pixels enough to compare features?"**
Not for small differences. That is why I repeat the forest four times and
quote mean ± sd, and why I refuse to rank the U-Net feature sets from one
run. The big jump, bands → indices, is about 0.08 for the forest (0.703 →
0.782), several times the seed spread. PCA's 0.003 is not.

**"Why MARIDA and not your own data?"**
MARIDA is public, labelled by experts, and has the 11 bands I need — anyone
can re-run my numbers. My West African set is small and labelled by one
person, so it is a stress test, not the main benchmark.

**"Why does the West African set have no debris?"**
Because I could not convincingly see any when labelling — and labelling
something you cannot see would corrupt the test. I say it on the slide.
The set still tests false alarms and water classes.

**"Is 12 patches enough?"**
Enough to show a large effect — every model loses 0.19–0.38 mIoU — but not
enough to separate small differences, and one labeller adds label noise.
So I state the limitation instead of over-interpreting.

**"Why did you divide by 10000 in the demo?"**
Sentinel-2 files store reflectance as integers (×10000). Newer products also
carry a +0.1 offset. The demo detects and removes it, so uploaded scenes
match MARIDA's scale.

### About the image processing

**"Why FDI rather than NDVI?"**
NDVI is tuned for plants. FDI compares near-infrared with a red-edge
baseline, so floating material stands out over water. Both are in the
8-index set, so this is measured, not assumed.

**"Why did median filtering hurt?"**
A median filter replaces each pixel by the median of its neighbours.
Debris is 1–2 pixels wide; a 5×5 neighbourhood is mostly water, so the
debris is voted away. That is why every smoothing variant lowers F1
(0.791 → 0.388 → 0.220).

**"Why is Otsu better than a fixed threshold?"**
Otsu picks the cut that best separates the histogram into two groups, so it
adapts per image. But it is only as good as the histogram — on muddy water
the sediment forms its own bright mode, and Otsu happily cuts there.

**"What is an opening?"**
Shrink, then grow back. Thin structures vanish; bigger blobs survive at
their original size. Debris 1–2 pixels wide does not survive — hence
F1 0.047.

**"Why a water mask at all?"**
It removes land, cloud and surf, which would otherwise dominate the
histogram and the cut. Shrinking the edges stops the shoreline from
counting as debris.

### About the features and models

**"What is PCA, in one sentence?"**
Three summary channels that capture the main patterns in the bands. It
rearranges the same information, which is exactly why it did not help.

**"What is SAM / a spectral angle?"**
Treat the 11 bands as a list. The angle between a pixel's list and a class's
average list measures shape similarity, ignoring brightness. It is a classic
remote-sensing method for that reason.

**"Why does the U-Net lose to the Random Forest?"**
The signal is mostly spectral, and the forest is a strong per-pixel model.
The U-Net must learn context from very few debris examples. I do not claim
it is a fundamental limit — just what this setup shows.

**"Why not fine-tune a pretrained network?"**
The point is the feature comparison with an identical setup across feature
sets. Pretraining would mix "features helped" with "pretraining helped".
It is the obvious next experiment, not part of this one.

**"What does the U-Net actually see?"**
The same channels as the forest for a given feature set — the 11 bands plus
the selected index/PCA/SAM channels — scaled with training statistics.
No labels, no coordinates.

### About the evaluation

**"Why F1 and not accuracy?"**
Debris is ~0.1% of labelled pixels: a model that predicts water everywhere
is ~99.9% accurate and completely useless. F1 only looks at debris, so it
cannot be gamed by ignoring it.

**"What is precision vs recall here?"**
Precision: of the pixels called debris, how many really are. Recall: of the
real debris pixels, how many were found. The classical cut has high recall,
almost no precision.

**"Why is mIoU so low on West Africa?"**
mIoU averages per class. Brown turbid water is assigned to Ship almost
completely, so that class contributes near-zero IoU even if most pixels
are fine.

**"Is the drop from 0.58 to 0.23 meaningful?"**
Yes — it is larger than any seed spread and appears in all 8
model/feature combinations. The exact size is uncertain because the set is
small, but the direction is not.

**"How do you know the gains are not just from more channels?"**
Every feature set adds channels, but both models get the same channels
within a set, and the comparison is against the same model with bands only.
The forest is repeated over 4 seeds to show the gain exceeds the noise.

### About scope and honesty

**"What is the biggest limitation?"**
Debris on the held-out coast is unlabelled, so the central transfer claim
(recall) is untested; and U-Net runs are single-seed.

**"What would you do with more time?"**
Label real debris on the West African coast, repeat the U-Net over seeds,
and try a pretrained segmentation model — in that order.

**"What surprised you?"**
That smoothing filters, which "should" help, consistently hurt — because
the objects are smaller than the filter. And that false-alarm behaviour
transfers far better than water classification.

---

## Appendix B · Ten lines to sound like you own it

1. "Every pixel is a mixture: the object doesn't change the colour, it shifts it."
2. "An index is a guess about a surface, written as a band mix."
3. "Dividing by the sum cancels sun angle and haze."
4. "Change one thing, keep the rest fixed — that is how you credit a gain."
5. "I quote mean ± sd over four seeds, so the number includes its own uncertainty."
6. "Accuracy is useless when one class is 99.9% of the data."
7. "A filter helps when noise is bigger than the object. Here the object is the size of the noise."
8. "A geographic hold-out is stricter than a random split: a random split leaks near-duplicates."
9. "Partial is a result: the set can test false alarms, not debris finding."
10. "Reproducibility is a property of the pipeline, not of my laptop: one config file, named outputs, `run_all.sh`."

---

## Appendix C · Glossary (the hover definitions on the slides)

The web deck shows these when you hover a dotted term. Learn the first eight
by heart; the rest you can read off the slide.

| Term | Plain meaning |
|---|---|
| Sentinel-2 | The European satellite pair used here: free optical images of the whole planet every few days. |
| reflectance | The fraction of sunlight a surface sends back at a given wavelength, from 0 to 1. |
| NIR | Near-infrared: wavelengths just beyond red. Water absorbs them, floating matter reflects them. |
| red edge | The steep rise in reflectance between red and near-infrared, around 700-750 nm. |
| sargassum | Floating brown seaweed, a common false look-alike for debris. |
| NDWI | Normalised Difference Water Index, (green - NIR) / (green + NIR): positive over water. |
| NDVI | Normalised Difference Vegetation Index, (NIR - red) / (NIR + red): high for plants. |
| FDI | Floating Debris Index: NIR brightness minus a red-edge baseline. High for anything floating or bright. |
| FAI | Floating Algae Index: like FDI but with a red baseline, tuned for algae. |
| SI | Index for plastic: mixes blue, green and red light in a way made for plastic. |
| NRD | Normalised Red Difference: NIR minus red, without dividing. |
| NDMI | Normalised Difference Moisture Index, (NIR - SWIR) / (NIR + SWIR). |
| BSI | Bare Soil Index: picks out bright soil and mud, against water and plants. |
| Otsu | An automatic cut-off: it finds the value that best splits the histogram into two groups. |
| PCA | Principal Component Analysis: three summary channels that capture the main patterns in the bands. |
| SAM | Spectral Angle Mapper: compares the shape of a pixel's spectrum with each class average. Brightness is ignored. |
| morphology | Shape clean-up on a mask: shrink, grow, and delete small specks. |
| opening | Shrink, then grow back. Anything thinner than the filter disappears. |
| eroded | Shrunk: the outer edge of the mask is taken away. |
| U-Net | A deep learning model for images. It sees each pixel and the area around it. |
| Random Forest | Many decision trees voting together. Each pixel is judged on its own. |
| class-weighted | Rare classes count more, so the model cannot win by ignoring them. |
| cross-entropy | The usual training loss: it punishes the model when it gives the true class a low score. |
| ablation | Add or remove one thing at a time, and see how the score changes. |
| seeds | Random starting points. Running with several seeds shows how much of a score is luck. |
| F1 | A balance of precision and recall: high only if both are high. |
| IoU | Intersection over Union: overlap of prediction and truth divided by their union. |
| mIoU | Mean IoU over the classes present in the split. |
| precision | Of the pixels called debris, the share that really are debris. |
| recall | Of the real debris pixels, the share that were found. |
| turbid | Muddy: suspended sediment makes the water brown. |
| L2A | Sentinel-2 surface-reflectance product, corrected for the atmosphere. |
| quick-looks | Small preview images used while labelling. |
| out of distribution | Unlike anything the model saw in training. |
| generalisation gap | Drop in score between MARIDA and the West African coast, which was never seen. |

---

## Numbers cheat sheet (same sources as the slides)

| Quantity | Value |
|---|---|
| MARIDA patches / bands / classes | 1,381 / 11 / 15 (11 kept) |
| Labelled debris px, test split | 288 |
| Classical, clean filament, debris F1 | 0.96 (26 TP, 2 FP, 0 FN) |
| Classical, test split (t = 0.015) | precision 0.003, recall 0.823, F1 0.006, 79,343 FP |
| Median FDI, sediment vs debris (test) | 0.056 vs 0.025 |
| RF debris F1, bands → +indices → +PCA → +SAM (4 seeds) | 0.703 → 0.782 → 0.786 → 0.810 |
| U-Net debris F1, same order (single run) | 0.353 → 0.615 → 0.584 → 0.735 |
| Test mIoU, forest | 0.581 → 0.604 → 0.596 → 0.592 |
| Test mIoU, U-Net | 0.446 → 0.512 → 0.457 → 0.539 |
| West Africa mIoU, all 8 models | 0.223 – 0.296 |
| Generalisation gap (mIoU) | −0.38 to −0.19 |
| Debris false alarms on West Africa | 0 – 14 px of 158,468 |
| Morphology: min-area 2 / opening 3×3 (F1) | 0.786 / 0.047 |
| Pre-filter: none / median 3 / median 5 (F1) | 0.791 / 0.388 / 0.220 |
| Tests | 40 passing |
