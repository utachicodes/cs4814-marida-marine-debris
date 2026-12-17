# Presenter script

A spoken script for the whole talk: the 25 slides, then the live demo, then the close.
Italics are stage directions, plain text is what you say.

Two things are added to every slide so you can **explain**, not just read:

- **Concept** - the idea behind the slide, in your own words. If the teacher asks
  "what does that mean?", this is the sentence to give.
- **Q&A** - the questions that slide invites, with short, confident answers.
  The full bank is at the end, so you can also jump straight to it.
- **Hover** - on the web deck, terms with a dotted underline show a definition when
  hovered. Appendix C lists every one of them, so this script and the slides agree.

All numbers come from `outputs/ablation*/results.json` or `report/params/*.md`, the same
files the slides are built from.

---

## Part 0 · The 30-second version (say this if someone asks before you start)

> I took Sentinel-2 satellite images of the sea and asked two things: how far does plain
> image processing get at finding floating plastic, and does adding spectral features
> actually help a learned model? Then I tested the result on the West African coast,
> which the model never saw. The short answer: indices clearly help on the benchmark,
> smoothing filters always hurt, and the held-out coast shows the models transfer their
> false-alarm behaviour but not their water classification.

---

## Part 1 · The setup (slides 1-13)

### Slide 1 - Title

> Hello, I'm Abdoullah. This is *Spectral-index-guided segmentation of floating marine
> debris*. I worked on MARIDA, a public benchmark of labelled Sentinel-2 patches, and I
> also built a small test set on the West African coast. The one-sentence question:
> do hand-engineered spectral features help a model find debris, and do those gains
> survive on a coast it has never seen?

**Concept.** "Segmentation" means assigning a class to every pixel, not just saying
"there is debris somewhere in this image". The "spectral-index-guided" part means the
model is fed hand-made band combinations, not only raw bands.

### Slide 2 - The problem

> Three things make this hard. First, size: Sentinel-2's sharpest bands are 10 metres, and
> a piece of debris is often smaller than one pixel, so its signal is mixed with water.
> Second, rarity: the whole test split has 288 labelled debris pixels against about
> 190,000 labelled pixels of other classes, so a lazy model that predicts water
> everywhere already wins on accuracy. Third, look-alikes: foam, sargassum, ships and
> muddy river water are also bright in the red edge and near-infrared.
> That is why the project is image processing first and learning second: I build each
> classical step by hand, measure it, and only then hand the same spectral knowledge to
> the models.

**Concept.** Each pixel is a *mixture* of what is in the 10 m square: water plus a bit of
object. Debris doesn't paint the pixel a new colour; it slightly shifts it. That is why
contrast indices matter more than absolute brightness.

**Q&A.** *Why is 288 pixels a problem?* Because a handful of mistakes moves the score by
several points; I handle it with four seeds for the forest and by not over-claiming for
the U-Net.

### Slide 3 - Spectra

> This is the average spectrum of each class on the training split. Debris is actually
> dim: below 0.065 reflectance in the visible, with a small bump near 842 nanometres.
> Foam and ships are two to four times brighter. Sargassum jumps at the red edge, which
> water never does. And debris and water overlap in the shortwave infrared, which is
> exactly why band ratios help more than raw bands.

**Concept.** Reflectance is the fraction of sunlight coming back from the surface at a
given wavelength - a fingerprint per material. "Red edge" is the steep rise between the
red and the near-infrared, around 700-750 nm; plants and floating organic matter have it,
water does not.

**Q&A.** *Why not just use brightness?* Because foam, ships and sediment are all brighter
than debris; brightness alone can't separate them. The *shape* of the spectrum can.

### Slide 4 - Research questions

> I split the work into four questions. RQ1: how far does classical processing get before
> anything is learned? RQ2: do spectral features - indices, PCA, spectral angles - improve
> the models? RQ3: how sensitive is it to filter, threshold and morphology settings?
> RQ4: do the gains survive on a coast the models have never seen?
> My hypotheses before running anything: indices help, and the gain shrinks in West
> Africa. I also expected smoothing filters to help a little. They did not.

**Concept.** Each RQ maps to one kind of evidence: RQ1 a hand-built baseline, RQ2 a
controlled comparison, RQ3 one-variable-at-a-time sensitivity, RQ4 a shift in the data
distribution. That is why the answers have different confidence levels.

### Slide 5 - MARIDA

> MARIDA is 1,381 patches of 256 by 256 pixels at 10 metres, 15 classes, 11 spectral
> bands from 440 to 2200 nanometres. Only annotated pixels count. I keep High and
> Moderate confidence labels, fold the water-like classes into Marine Water, and use the
> official train, validation and test splits. The test split is where the 288 debris
> pixels live.

**Concept.** A benchmark fixes the data and the scoring so different methods can be
compared. "Only annotated pixels count" means unlabelled pixels are not assumed to be
water - they're simply ignored, in the loss and in every metric.

**Q&A.** *Why fold classes together?* Mixed Water, Wakes, Cloud Shadows and Waves behave
like water for this task; keeping them separate would split the same evidence over
several classes and make IoU noisy.

### Slide 6 - West Africa

> MARIDA has no West African patches, so this is a true geographic hold-out: 12
> Sentinel-2 L2A patches from Dakar to Lagos, December 2023 to December 2025, under 10%
> cloud, sliced into 256 by 256 patches at 10 metres. I labelled them by drawing polygons
> on RGB and FDI quick-looks, without looking at model output.
> One honest limitation: I found no floating debris I could convincingly label, so the set
> has water and ships only. That limits what it can test - false alarms and water
> classification, not debris recall.

**Concept.** "Geographic hold-out" means the *region* is held out, not just random patches. A random split can put near-identical patches from the same scene in both train and test, which flatters the score; a different continent can't.

**Q&A.** *Then what is the West African set good for?* Two things: it measures false
alarms on unseen water (does the model invent debris?) and it measures whether water
classes transfer. It cannot measure debris recall - I say that on the slide.

### Slide 7 - The classical pipeline

> Here is the pipeline, and this is the "image processing first" part. Six steps: point
> operations - percentile stretch, gamma, equalisation; a denoising filter; a water mask
> from NDWI with holes filled and eroded; the floating debris index, FDI, which is an NIR
> excess over a red-edge baseline; an Otsu threshold written by hand, over water pixels
> only; and morphology - opening, then 8-connected small objects removed.
> On this clean open-sea filament the Otsu threshold picks 0.0257 and keeps 115 pixels
> along the filament. The U-Net finds 142 of them.

**Concept.** Every step is a standard image-processing operator with one job: stretch
makes the image visible, filtering removes noise, masking restricts the search, the index
creates contrast, the threshold makes a decision, morphology enforces shape. Nothing
here is learned - the thresholds are computed or chosen by me, and measured.

**Q&A.** *Why is the object a hole in the water mask?* Because NDWI marks water, and a
floating object is not water - so after filling holes, the objects are the holes, which is
exactly why eroding the mask keeps them.
*Why Otsu?* It picks the threshold that best splits the histogram into two groups, so it
adapts per image instead of one fixed number.

### Slide 8 - Where thresholding breaks

> But the same threshold calls a sediment plume debris. Silt-laden river water is bright
> in the red edge, so its FDI is high - median 0.038 on this plume, above most debris.
> A single index with a single threshold has no way to tell particles *in* the water from
> objects *on* it.
> Over the whole test split, the best fixed threshold chosen on validation reaches recall
> 0.82 but F1 0.006, with about 79,000 false positives. The Random Forest, seeing all
> bands, marks zero of these plume pixels as debris. That is why the project moves on to
> learning.

**Concept.** An index is a *hypothesis* about what a surface looks like ("floating
things have an NIR bump"). Muddy water satisfies the same hypothesis, so one number can't
separate two materials that both fit it. A model with many inputs can learn the
difference instead.

**Q&A.** *Why does recall stay high while F1 collapses?* Recall only asks "did we find
the debris?"; precision asks "was what we found actually debris?". The threshold finds
the debris but also flags 79,343 wrong pixels, and F1 is the balance of both.
*What is F1?* The harmonic mean of precision and recall, from 0 to 1.

### Slide 9 - Features

> Four feature families, added one at a time. Bands: 11 raw channels. Indices: 8 -
> NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI. PCA: 3 components. SAM: one spectral-angle
> channel per class, 11 in total.
> Everything - normalisation, PCA basis, SAM reference spectra - is fitted on the
> training split only, and looked up by channel name so each feature subset gets exactly
> its own statistics.

**Concept.** An index is a band combination chosen so one surface property stands out:
NDVI = (B08 - B04)/(B08 + B04) contrasts vegetation; dividing by the sum cancels the sun angle and haze that scale all bands together. FDI = B08 minus a red-edge baseline, because floating material lifts the NIR above what the red-edge predicts. PCA finds the directions where spectra vary most; SAM compares the *shape* of a spectrum to each class's average, ignoring brightness (it is the angle between the two vectors).

**Q&A.** *Why not just give the model all 11 bands?* We do - the "bands" set. The question is whether the hand-made combinations add anything on top. That is exactly RQ2.
*What is a spectral angle?* Treat the 11 bands as a vector; the angle between a pixel's vector and a class's mean vector measures similarity of shape, independent of brightness.

### Slide 10 - Models

> Two models. A Random Forest, a transparent per-pixel baseline: 150 trees, balanced class
> weights, up to 200,000 sampled training pixels. And a U-Net: four levels, 32 base
> channels, about 7.8 million parameters, class-weighted cross-entropy that ignores
> unlabelled pixels, AdamW with a cosine schedule, 30 epochs on 128-pixel crops.
> Both get exactly the same input channels for a given feature set, so the ablation
> compares features, not plumbing.

**Concept.** The forest is a strong per-pixel prior with no spatial context; the U-Net is a convolutional encoder-decoder that sees context but has many parameters to learn from few examples. Comparing them asks whether context buys more than it costs.

**Q&A.** *Why a U-Net?* It is the standard architecture for dense prediction - it keeps spatial detail through skip connections while building context.
*Why balanced class weights?* Debris is ~0.1% of labelled pixels; without weighting the loss is minimised by ignoring it entirely.

### Slide 11 - Metrics

> Four numbers. Debris F1 is the headline. Mean IoU averages over classes present in the
> split. Debris false alarms is the share of labelled non-debris pixels predicted as
> debris - a model that cries debris on every plume is useless in practice. And gain over
> bands: the change in debris F1 from adding features. Unlabelled pixels are ignored by
> the loss and by every metric.

**Concept.** Accuracy is the wrong number here because water dominates; F1 and IoU look at the rare class, and the false-alarm term looks at the cost of over-predicting it.

**Q&A.** *Difference between F1 and IoU for one class?* Both combine precision and recall, but IoU = TP/(TP+FP+FN): it penalises wrong predictions more; F1 = 2PR/(P+R). They always rank models the same way, roughly.
*What is mIoU?* IoU per class, averaged over classes - the standard segmentation summary.

### Slide 12 - Rigour

> Three things keep the held-out coast truly held out. Training-only statistics. Exact
> split membership: a patch is used only by a split that lists it by name - an early
> version could have slipped West African patches into training; both paths are closed
> now. And a regression test that fails if a held-out patch reaches any other split.
> The suite is 40 tests and runs in seconds on synthetic patches.

**Concept.** "Data leakage" means information from the test set influences training - through statistics, duplicated patches, or tuning on the test score. It inflates results silently. Each of these three guards closes one path.

**Q&A.** *Did leakage happen in your project?* Not in the final results: the official split is respected and a test enforces it. The early buggy path was caught before any reported number.

### Slide 13 - Pipeline

> One reproducible pipeline: download, prepare, train, evaluate, report. Each stage is a
> script, every setting lives in one YAML file, and each script accepts `--set
> key=value` overrides. The ablation resumes where it stopped, and `scripts/run_all.sh`
> chains the whole thing.

**Concept.** Reproducibility is a concrete property: same data + same config + same script = same numbers. Keeping settings in one file and outputs in named folders is what makes "which run produced this number?" answerable.

---

## Part 2 · The answers (slides 14-22)

### Slide 14 - RQ1

> RQ1: how far does classical processing get? On a clean sea, very far: debris F1 0.96 on
> that filament, with 26 true positives, 2 false positives and no misses.
> On the full test split - the threshold chosen on validation - recall is 0.82 but debris
> F1 is 0.006, with 79,343 non-debris pixels flagged. 69,812 of those are sediment-laden
> water, whose test-wide median FDI, 0.056, is more than twice the debris median, 0.025.
> Verdict: answered. Classical processing works where its assumption holds - a dark,
> uniform sea with bright objects - and fails where muddy water is brighter than the
> debris.

**Concept.** The two results are not contradictory: they are the same method measured where its assumption holds and where it doesn't. That is the honest answer to "how far does image processing get".

### Slide 15 - RQ2 table

> RQ2: do features help? Yes, and the indices do the work. Read the table row by row.
> Forest: bands 0.701, plus indices 0.791, plus PCA 0.784, plus SAM 0.803. Over four seeds
> that is 0.703 ± 0.004 → 0.782 ± 0.021 for indices, and 0.810 ± 0.016 with SAM.
> U-Net: 0.353 → 0.615 → 0.584 → 0.735. Every feature set beats bands for both models.
> PCA adds nothing measurable - it is a rotation of the same bands, and trees can already
> combine bands. SAM adds about 0.03 for the forest, roughly two seed standard deviations.
> The U-Net curve is not monotonic, and with one run per set I do not claim its ordering
> means anything.

**Concept.** This is an ablation: add one feature family at a time and keep everything else fixed. The ± is the spread over four random seeds, so a difference smaller than that spread is not evidence.

**Q&A.** *Why does PCA not help?* It re-expresses the same information - a rotation of the bands - and tree splits already explore combinations; it only discards variance.
*Why does SAM help a little?* It adds brightness-invariant shape information, which is mildly new to the forest.

### Slide 16 - RQ2 bars

> Same data as one picture. Blue is the forest, orange the U-Net, each group is a feature
> set. Two things to notice: the forest is consistently higher, and the big jump is bands
> → indices for both. Everything after that is small compared with the 288-pixel error
> bar this test set really has.

**Concept.** A table makes you compare numbers; a chart makes you compare *gaps*. The visual message is that the first jump dominates.

### Slide 17 - RQ3

> RQ3: sensitivity. Every spatial smoothing step costs debris pixels.
> a) Threshold times filter: precision never passes 0.004; filtering only lowers recall.
> b) Morphology on the forest output: keeping blobs of at least 2 pixels gives F1 0.786;
> a 3×3 opening leaves 0.047. Debris is one or two pixels wide, so an opening deletes it.
> c) Pre-filter before the forest: 0.791 unfiltered, 0.388 after median 3, 0.220 after
> median 5.
> Verdict: steps that add spectral information help - indices, water mask, display
> stretch. Every step that smooths or simplifies spatially makes it worse, because the
> objects are the size of the noise.

**Concept.** A filter replaces a pixel by its neighbourhood. That is fine for noise (random around a true value) and fatal when the *object* is smaller than the neighbourhood - the object gets averaged away with the surrounding water.

**Q&A.** *But denoising usually helps - why not here?* It helps when noise is larger than the object; here debris is 1-2 px, so any 3×3 or larger neighbourhood removes exactly the signal. The sweep measures this rather than assuming it.

### Slide 18 - RQ4 table

> RQ4: the unseen coast. Two columns matter: MARIDA mIoU versus West Africa mIoU. No model invents debris on
> clean West African water - the worst is 14 pixels out of 158,468. But mIoU drops by
> 0.19 to 0.38 depending on the model and feature set, and pixel accuracy is 0.18 to
> 0.49: labelled water is read as Ship or Clouds.
> Because the set has no labelled debris, debris F1 and the debris gap cannot be
> computed. Verdict: partial answer.

**Concept.** This is *domain shift*: the test distribution differs from training (different water, different season). A gap between in-domain and out-of-domain mIoU is the expected signature; the interesting part is *which* errors appear.

**Q&A.** *Why is mIoU so low when accuracy looks OK?* Accuracy is dominated by the largest class; mIoU averages per class, so a class the model gets completely wrong (Turbid Water → Ship) tanks it even if most pixels are right.
*Is that a failure of your pipeline or of the data?* Both factors: the set is small, single-annotator, and out of distribution - I report it as a limitation, not as a proven failure of the models.

### Slide 19 - RQ4 examples

> The two Accra patches with the most labelled pixels. Top: clean water, mostly right - the U-Net paints part of it turbid. Bottom: brown turbid water, labelled Turbid Water, read as Ship by the forest and mostly Ship by the U-Net. Predictions are shown on labelled pixels only; land and surf are not scored.

**Concept.** Qualitative examples are there to make the table believable: you can see *where* the errors come from, not just that they exist.

### Slide 20 - RQ4 confusion

> Where do the errors go? Every turbid-water pixel becomes Ship. Turbid Water has 36,000 labelled pixels - all of them go to Ship in the forest, 87% in the U-Net - and no row sends pixels to Marine Debris. That last part is the good news: the false-alarm behaviour transfers.
> Caveat: 12 patches, one annotator, and the Turbid Water label comes from a single scene.

**Concept.** A confusion matrix is per-class error analysis: rows are truth, columns are prediction. It turns "mIoU dropped" into "brown water looks like ships", which is a mechanism, not just a number.

### Slide 21 - Failure analysis

> Five failure cases, picked by fixed rules - the most errors of each kind - not by hand.
> Missed: the thin filament, where mixed pixels look like organic matter. False debris:
> the edge of a bright plume. Classical: the sediment FDI above the threshold. Ship:
> brown coastal water never seen in training. Clouds: hazy water in the Harmattan
> season, out of distribution.
> Two causes, really: debris thinner than a pixel, and water that is bright or brown in
> ways the training set never showed.

**Concept.** Error analysis is the bridge from metrics to causes. I chose the examples by rule so they are representative, not cherry-picked.

### Slide 22 - Scoreboard

> Four questions, four honest verdicts. RQ1 answered: classical processing finds debris on a clean sea, F1 0.96, but collapses on the benchmark, F1 0.006, because sediment is brighter than debris in the NIR. RQ2 answered on MARIDA: indices lift debris F1 from 0.70 to 0.80 for the forest (0.703 to 0.810 over four seeds), and 0.35 to 0.74 for the U-Net. PCA: nothing measurable, SAM: marginal. RQ3 answered: all spatial smoothing lowers debris F1. RQ4 partial: no false debris transfers, 0 to 14 pixels out of 158,000, but mIoU drops and water is read as Ship or Clouds; debris recall transfer is untested, because no debris is labelled there.

**Concept.** A scoreboard forces you to name the evidence behind each verdict - and to admit which one is not fully answered. "Partial" is a result, not a failure.

---

## Part 3 · The live demo (slide 23)

Open `presentation/web/demo/` (or `marida.utachi.website/demo`). The page is a four-chapter
story; only one chapter is on screen at a time. `1`-`4` on the keyboard, the pills, or the
`‹ ›` arrows move between chapters. The four buttons in the sidebar are the research
questions - each one loads a patch and jumps to the chapter that shows its answer.

> This is the same pipeline running live in your browser. The classical steps are a
> JavaScript port of the Python code, and the U-Net runs through ONNX here on the CPU.
> Nothing is pre-rendered.

**Chapter 1 · Where is the water?** (default)

> First, the water mask. NDWI separates sea from land and surf, then holes are filled and
> the mask is eroded, because the objects I care about are holes in the water. Everything
> white is set aside; nothing downstream ever looks at it again. This is not cosmetic -
> it is why the next steps are cheap.

**Chapter 2 · What floats?** (press `2`)

> FDI is one number per pixel: is the near-infrared higher than the red-edge baseline
> predicts? Left is the score over water pixels only. Right is its histogram - the whole
> question. Are there two humps, water and debris, or one smear? On a clean filament you
> can almost see the debris shoulder. On muddy water there is no clean cut to make, which
> is exactly what the next chapter shows.

**Chapter 3 · Where do we cut?** (press `3`)

> Now the threshold and morphology, and the table on the right scores it against the hand
> labels: precision, recall, F1, true and false positives. Red is what it calls debris.
> Push the fixed threshold down in Fine-tune and watch recall rise while F1 collapses -
> that is RQ1 in one interaction. Then try opening 3: the debris disappears - that is RQ3.

**Chapter 4 · What does a model add?** (press `4`)

> Left: the model's classes over the image. Right: the hand labels it is scored against.
> The legend names the colours. The point: where the threshold failed on the plume, the
> model - which sees context and has seen foam and sediment before - does not fire.

**The four presets** (sidebar, if time allows):

- **RQ1 · How far does a threshold get?** - sediment plume: Otsu flags the whole plume,
  the forest does not.
- **RQ2 · What does a trained model add?** - debris filament: threshold vs U-Net overlay.
- **RQ3 · What does median 5 destroy?** - debris lines: fixed 0.015 + median 5 erases all
  27 labelled debris pixels.
- **RQ4 · What happens on a new coast?** - Accra: turbid water becomes Ship.

Close the demo with:

> The demo shows the why qualitatively; the ablation slides are the quantitative answer.
> A parity script compares the browser pipeline with the Python one on eight patches.

---

## Part 4 · Close (slides 24-25)

### Slide 24 - Conclusions

> What I can claim: on MARIDA, indices lift debris F1 from 0.70 to 0.80 for the forest
> (0.703 to 0.810 over four seeds), and from 0.35 to 0.74 for the U-Net. With the same
> features, the simpler forest beat the U-Net at every feature set. No model invents
> debris on clean West African water. Classical FDI thresholding finds debris on clean
> sea but cannot separate it from sediment.
> What I cannot claim: debris recall transfer - the coastal set has no labelled debris.
> U-Net feature ordering - one seed per set, 288 test debris pixels. And I have not
> isolated *why* West African water is misread as Ship or Clouds; the set is small and
> single-annotator. Next steps: label real debris events in new regions, and teach the
> models what dry-season water looks like.

**Concept.** Separating "supported" from "not shown" is the core of a credible conclusion: a result you can defend, a limitation you name yourself, a next step that follows from it.

### Slide 25 - Thanks

> Thank you - and I'm happy to take questions about the pipeline, the ablation, or the
> West African set.

---

## Appendix A · Q&A bank

Answers are 1-3 sentences each. Lead with the direct answer, then the reason, then a number if you have one.

### About the data

**"Is 288 debris pixels enough to compare features?"**
Not for small differences. That is why I repeat the forest over four seeds and quote
mean ± sd, and why I refuse to rank the U-Net feature sets from one run. The big jump,
bands → indices, is about 0.08 for the forest (0.703 → 0.782), several times the seed
spread; PCA's 0.003 is not.

**"Why MARIDA and not your own data?"**
MARIDA is public, pixel-labelled by experts, and has the 11 Sentinel-2 bands I need - it
lets anyone re-run my numbers. My West African set is small and single-annotator, so it
is a stress test, not the main benchmark.

**"Why does the West African set have no debris?"**
Because I could not convincingly see any when labelling - and labelling something you
can't see would corrupt the test. I say it on the slide instead of hiding it; the set
still tests false alarms and water classes.

**"Is 12 patches enough?"**
Enough to show a large effect - every model loses 0.19-0.38 mIoU - but not enough to
separate small differences between models, and one annotator adds label noise. So I state
the limitation rather than over-interpret.

**"Why did you divide by 10000 / subtract 0.1 in the demo?"**
Sentinel-2 L2A files store reflectance as integers (×10000). Products from processing
baseline 04.00 on also carry a +1000 offset, i.e. +0.1 reflectance - the demo detects and
removes it, so uploaded scenes are on the same scale as MARIDA.

### About the image processing

**"Why FDI rather than NDVI?"**
NDVI contrasts red and NIR and is tuned for vegetation. FDI subtracts a red-edge baseline
from NIR so floating material's NIR excess stands out over water - and it doesn't assume
the object is vegetation. Both are in the 8-index set, so this is measured, not assumed.

**"Why did median filtering hurt?"**
A median filter replaces each pixel by the median of its neighbourhood. Debris is 1-2 px
wide; a 5×5 neighbourhood contains mostly water, so the debris is voted away. That is
why every smoothing variant lowers F1 (0.791 → 0.388 → 0.220).

**"Why is Otsu better than a fixed threshold?"**
Otsu picks the cut that best separates the histogram into two groups, adapting per image.
But it is only as good as the histogram - on muddy water the sediment forms its own bright
mode and Otsu happily cuts between water and sediment.

**"What is an opening?"**
Erosion followed by dilation: thin structures are erased and larger blobs survive at
their original size. Debris 1-2 px wide doesn't survive it - hence F1 0.047.

**"Why a water mask at all?"**
It removes land, cloud and surf, which would otherwise dominate the histogram and the threshold. Erosion afterwards prevents the shoreline from being counted as debris.

### About the features and models

**"What is PCA, in one sentence?"**
A rotation of the data to the directions of largest variance - it decorrelates the bands but adds no new information, which is exactly why it didn't help.

**"What is SAM / a spectral angle?"**
Treat the 11 bands as a vector; the angle between a pixel's vector and a class's mean vector measures similarity of spectral *shape*, ignoring brightness. It's a classic remote-sensing classifier for that reason.

**"Why does the U-Net lose to the Random Forest?"**
The forest is a strong per-pixel prior and the signal is mostly spectral; the U-Net must learn context from very few debris examples (~30 epochs on a small dataset). I don't claim it's a fundamental limit - just what this setup shows.

**"Why not fine-tune a pretrained segmentation network?"**
The point is the feature ablation with an identical backbone across feature sets. Pretraining would confound "did features help" with "did pretraining help". It's the obvious next experiment, not part of this one.

**"What does the U-Net actually see?"**
The same channels as the forest for a given feature set - 11 bands plus the selected index/PCA/SAM channels - normalised with training statistics. No labels, no coordinates.

### About the evaluation

**"Why F1 and not accuracy?"**
Debris is ~0.1% of labelled pixels: a model that predicts water everywhere is ~99.9% accurate and completely useless. F1 only looks at the debris class, so it can't be gamed by ignoring it.

**"What is the difference between precision and recall here?"**
Precision: of the pixels you called debris, how many really are. Recall: of the real debris pixels, how many you found. The classical threshold has high recall, almost no precision.

**"Why is mIoU so low on West Africa?"**
mIoU averages per class over classes present. Brown turbid water is assigned to Ship almost completely, so that class contributes near-zero IoU even if most pixels are classified fine.

**"Is the drop from 0.58 to 0.23 meaningful?"**
Yes - it is larger than any seed spread and appears in all 8 model/feature combinations. The precise size is uncertain because the set is small, but the direction is not.

**"How do you know the gains aren't from extra channels / capacity?"**
Every feature set adds channels, but both models get the same channels within a set, and the comparison is against the same model with bands only. The forest is repeated over 4 seeds to show the gain exceeds the noise.

### About scope and honesty

**"What is the biggest limitation?"**
Debris in the held-out coast is unlabelled, so the central transfer claim (recall) is untested; and U-Net runs are single-seed.

**"What would you do with more time?"**
Label real debris on the West African coast, repeat the U-Net over seeds, and try a pretrained segmentation backbone - in that order.

**"What did you learn that surprised you?"**
That smoothing filters, which "should" help in image processing, consistently hurt - because the objects are smaller than the filter. And that the model's false-alarm behaviour transfers far better than its water classification.

---

## Appendix B · Ten lines to sound like you own it

1. "Every pixel is a mixture: the object doesn't change the colour, it shifts it."
2. "An index is a hypothesis about a surface, expressed as a band combination."
3. "A normalised difference divides by the sum, which cancels illumination and haze."
4. "Ablation is the only honest way to attribute a gain: change one thing, keep the rest fixed."
5. "I quote mean ± sd over four seeds, so the number includes its own uncertainty."
6. "Accuracy is the wrong metric when one class is 99.9% of the data."
7. "A filter helps when noise is bigger than the object - here the object is the size of the noise."
8. "The geographic hold-out is stricter than a random split: a random split leaks near-duplicates."
9. "Partial is a result: the set can test false alarms, not debris recall."
10. "Reproducibility is a property of the pipeline, not of my laptop: one config file, named outputs, `run_all.sh`."

---

## Appendix C · Glossary (the hover definitions on the slides)

The web deck shows these when you hover a dotted term. Learn the first eight by heart; the rest you can read off the slide.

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
| SI | Sentinel-2 Index for plastic: a geometric mean of three visible bands, designed for plastic. |
| NRD | Normalised Red Difference: NIR minus red, without dividing. |
| NDMI | Normalised Difference Moisture Index, (NIR - SWIR) / (NIR + SWIR). |
| BSI | Bare Soil Index: bright soil and sediment against water and vegetation. |
| Otsu | Automatic threshold: the cut that best splits the histogram into two groups. |
| PCA | Principal Component Analysis: a rotation of the bands onto their main directions of variation. |
| SAM | Spectral Angle Mapper: compares the shape of a pixel spectrum to each class average, ignoring brightness. |
| morphology | Shape clean-up on a mask: erode, dilate, and delete small specks. |
| opening | Erosion then dilation: deletes anything thinner than the kernel. |
| eroded | Shrunk: the outer rim of the mask is removed. |
| U-Net | A convolutional encoder-decoder for pixel-wise prediction; it sees each pixel plus its surroundings. |
| Random Forest | An ensemble of decision trees; each pixel is classified from its own feature vector. |
| class-weighted | Rare classes get a larger loss term, so the model cannot win by ignoring them. |
| cross-entropy | The standard classification loss: it punishes low probability assigned to the true class. |
| ablation | Adding or removing one component at a time to attribute the change in score. |
| seeds | Random starting states; repeating with different seeds shows how much of a score is chance. |
| F1 | Harmonic mean of precision and recall: high only if both are high. |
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
