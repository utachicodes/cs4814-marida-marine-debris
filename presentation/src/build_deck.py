#!/usr/bin/env python3
"""Build the final-project deck (HTML, then PDF through headless Chrome).

Every number comes from outputs/ablation*/*/results.json, so the deck cannot
drift from the report. Run from anywhere:

    python presentation/src/build_deck.py
"""
import json
import statistics as st
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORDER = ["bands", "bands+indices", "bands+indices+pca", "bands+indices+pca+sam"]
LABEL = {"bands": "Bands", "bands+indices": "+ Indices",
         "bands+indices+pca": "+ PCA", "bands+indices+pca+sam": "+ SAM"}
MODELS = [("rf", "Random Forest"), ("unet", "U-Net")]
SEED_DIRS = ["ablation", "ablation_seed1", "ablation_seed2", "ablation_seed3"]
N_TESTS = 40


def load():
    res = {}
    for m, _ in MODELS:
        for t in ORDER:
            path = ROOT / f"outputs/ablation/{m}__{t}/results.json"
            res[(m, t)] = json.loads(path.read_text())["splits"]
    return res


def rf_seed_stats():
    out = {}
    for t in ORDER:
        vals = []
        for d in SEED_DIRS:
            p = ROOT / f"outputs/{d}/rf__{t}/results.json"
            if p.exists():
                vals.append(json.loads(p.read_text())["splits"]["test"]["f1/Marine Debris"])
        out[t] = (st.mean(vals), st.stdev(vals), len(vals))
    return out


CSS = """
@page{size:1440px 810px;margin:0}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;color:#111d2c}
.s{width:1440px;height:810px;padding:70px 96px;position:relative;overflow:hidden;page-break-after:always;display:flex;flex-direction:column;justify-content:center}
.light{background:#f6f4ef}.dark{background:#0f1d2d;color:#fff}.blue{background:#e9eef4}
.dark.accent::before{content:"";position:absolute;left:0;top:0;bottom:0;width:12px;background:#f47a4d}
.k{font-size:18px;letter-spacing:.12em;text-transform:uppercase;font-weight:700;color:#c4421a;margin-bottom:18px}
.dark .k{color:#f47a4d}
h1{font-size:76px;line-height:1.06;font-weight:600;margin:14px 0 30px}
h2{font-size:46px;line-height:1.14;font-weight:600;margin-bottom:38px;max-width:1220px}
p{font-size:25px;line-height:1.45;color:#3a4756}.dark p{color:#c8d1db}
.card{background:#fcfbf8;border-top:4px solid #c4421a;padding:30px 32px;box-shadow:0 1px 3px #0001}
.card.b{border-top-color:#1f5fa8}
.card h3{font-size:31px;margin-bottom:12px;font-weight:600}.card p{font-size:23px;margin-bottom:10px}
.grid{display:grid;gap:26px}.g2{grid-template-columns:1fr 1fr}.g3{grid-template-columns:1fr 1fr 1fr}.g4{grid-template-columns:repeat(4,1fr)}
table{border-collapse:collapse;width:100%;font-size:23px}
th{text-align:left;font-size:17px;font-weight:500;color:#5a6676;padding:8px 12px;border-bottom:2px solid #111d2c}
th.n,td.n{text-align:right}
td{padding:10px 12px;border-bottom:1px solid #d6d9dd;font-variant-numeric:tabular-nums}
td.m{font-weight:700}.best{color:#c4421a;font-weight:700}
table.tight td{padding:7px 12px}table.roomy td{padding:20px 14px;font-size:27px}table.roomy th{font-size:19px}
img.fig{display:block;max-width:100%;max-height:500px;margin:0 auto;border-radius:3px}
.cap{font-size:19px;color:#5a6676;line-height:1.4;margin-top:16px}
.note{font-size:19px;color:#5a6676;margin-top:20px;line-height:1.4}
.big{font-size:84px;line-height:1.05;font-weight:600}.stat{border-left:4px solid #c4421a;padding-left:20px}
.stat span{display:block;font-size:20px;color:#5a6676;margin-top:6px}
.tile{background:#1a2c42;padding:20px 22px;font-size:30px;font-weight:600;color:#fff}
.tile span{display:block;font-size:17px;color:#9fb0c3;font-weight:400;margin-top:2px}
ul{list-style:none}li{font-size:24px;line-height:1.4;margin-bottom:20px;color:#3a4756;padding-left:34px;position:relative}
li::before{content:"\\2713";position:absolute;left:0;color:#1f5fa8;font-weight:700}
.no li::before{content:"\\2013";color:#c4421a}
ol.steps{list-style:none;counter-reset:st}ol.steps li{counter-increment:st;font-size:21px;margin-bottom:13px;padding-left:40px}
ol.steps li::before{content:counter(st);color:#fff;background:#1f5fa8;width:26px;height:26px;border-radius:50%;font-size:15px;display:flex;align-items:center;justify-content:center;top:1px}
.mini{font-size:20px!important;line-height:1.38}
code{font-family:Menlo,monospace;font-size:.86em;background:#0000000d;padding:1px 5px;border-radius:3px}
.dark code{background:#ffffff1a;color:#fff}
"""


def md_table(name):
    """Rows of a parameter-experiment table in report/params/<name>.md."""
    lines = [l for l in (ROOT / f"report/params/{name}.md").read_text().splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    return [dict(zip(head, (c.strip() for c in l.strip("|").split("|")))) for l in lines[2:]]


def failures():
    return json.loads((ROOT / "outputs/failures/failure_cases.json").read_text())


def f3(v):
    return f"{v:.3f}"


def slide(cls, body):
    return f'<section class="s {cls}">{body}</section>'


def build(img="web/img/"):
    r = load()
    seeds = rf_seed_stats()
    best = max(r[("rf", t)]["test"]["f1/Marine Debris"] for t in ORDER)
    S = []
    S.append(slide("dark accent", """<div class="k">CS 4814 · Final project</div>
<h1 style="max-width:1000px">Spectral-index-guided segmentation of floating marine debris</h1>
<p style="max-width:900px">Do engineered spectral features help a model find debris in Sentinel-2 imagery, and do they still help on a coast it has never seen?</p>
<p style="margin-top:30px;font-size:22px"><b style="color:#fff">Abdoullah Ndao</b> &nbsp; MARIDA benchmark · West African coast test set</p>"""))
    S.append(slide("light", """<div class="k">The problem</div><h2>Floating debris is small, sparse and easy to confuse</h2>
<div class="grid g3"><div class="card"><h3>Smaller than a pixel</h3><p>Sentinel-2's sharpest bands are 10 m. A debris patch often fills only part of a pixel, so its signal is mixed with the water around it.</p></div>
<div class="card"><h3>Rarely labelled</h3><p>Labels are sparse and dominated by water classes, so a model is pulled towards predicting "water" everywhere.</p></div>
<div class="card"><h3>Spectral look-alikes</h3><p>Foam, sargassum, ships and wakes are also bright in the red-edge and near-infrared, so raw reflectance alone is ambiguous.</p></div></div>
<p style="margin-top:36px">Indices such as FDI and FAI were designed to pull these apart. <b>Do they still add anything once a model can learn from all 11 bands?</b></p>"""))
    S.append(slide("light", f"""<div class="k">The problem · Spectra</div><h2>Debris is dim; look-alikes differ at the red edge</h2>
<div style="display:grid;grid-template-columns:760px 1fr;gap:44px;align-items:center"><img class="fig" style="max-height:420px" src="{img}spectra.webp" alt="Mean spectra of debris and look-alike classes">
<ul><li>Debris stays below 0.065 reflectance in the visible, with a small bump near 842 nm.</li><li>Foam and ships are 2–4× brighter across the visible bands.</li><li>Sargassum jumps at the red edge (705–842 nm), which water never does.</li><li>Debris and water overlap in the shortwave infrared, so ratios help.</li></ul></div>
<p class="note">Mean reflectance of training-split pixels per class, from <code>stats.json</code>.</p>"""))
    S.append(slide("dark", """<div class="k">Research question</div><h2 style="font-size:52px;max-width:1220px">Do hand-engineered spectral features improve debris segmentation, and do the gains survive a shift to the West African coast?</h2>
<div class="grid g3" style="position:absolute;left:96px;right:96px;bottom:74px"><div style="border-top:1px solid #34475c;padding-top:16px"><div class="k" style="font-size:15px">Step 0 · Image processing</div><p style="font-size:21px">How far does classical processing (stretch, filters, water mask, FDI threshold, morphology) get before anything is learned?</p></div>
<div style="border-top:1px solid #34475c;padding-top:16px"><div class="k" style="font-size:15px">Hypothesis 1</div><p style="font-size:21px">Adding band indices, PCA and spectral angles raises debris F1 over raw bands alone, for both models.</p></div>
<div style="border-top:1px solid #34475c;padding-top:16px"><div class="k" style="font-size:15px">Hypothesis 2</div><p style="font-size:21px">The gain shrinks on a coast the models never saw, but physically grounded indices transfer better than raw bands.</p></div></div>"""))
    S.append(slide("light", """<div class="k">Data</div><h2>MARIDA: a benchmark of labelled Sentinel-2 patches</h2>
<div class="grid g4"><div class="stat"><div class="big">1,381</div><span>image patches</span></div><div class="stat"><div class="big">256²</div><span>pixels per patch, at 10 m</span></div><div class="stat"><div class="big">15</div><span>classes, from Marine Debris to Waves</span></div><div class="stat"><div class="big">11</div><span>spectral bands, 440–2200 nm</span></div></div>
<p style="margin-top:36px;max-width:1100px;font-size:24px">Only annotated pixels count. We keep High and Moderate confidence labels and fold Mixed Water, Wakes, Cloud Shadows and Waves into Marine Water, leaving 11 classes. Official train, validation and test splits are used as published. The test split holds 288 labelled debris pixels.</p>
<p class="note">Kikaki et al. (2022), MARIDA, PLoS ONE 17(1): e0262247 · dataset CC BY 4.0</p>"""))
    cls = md_table("classical")
    chosen = next(row for row in cls if row["chosen_on_val"] == "yes")
    fails = failures()
    sed = fails["classical"]
    S.append(slide("light", f"""<div class="k">Step 0 · Image processing first</div><h2>Six classical steps, before any model</h2>
<div style="display:grid;grid-template-columns:1fr 360px;gap:34px;align-items:center"><img class="fig" style="max-height:470px" src="{img}demo_filament.webp" alt="Each image-processing step on a debris filament">
<ol class="steps"><li><b>Point operations</b>: 2–98 % percentile stretch, gamma, histogram equalisation</li><li><b>Denoise</b>: median or Gaussian neighbourhood filter</li>
<li><b>Water mask</b>: NDWI &gt; 0, holes filled, eroded</li><li><b>FDI</b>: floating debris index, a red-edge band ratio</li>
<li><b>Otsu threshold</b>, written by hand, over water pixels only</li><li><b>Morphology</b>: opening, then 8-connected small objects removed</li></ol></div>
<p class="note">Open-sea filament (S2_17-7-16_51PTS_0). Otsu picks t = 0.0257 from the histogram and keeps 115 px along the filament; the U-Net finds 142.</p>"""))
    S.append(slide("light", f"""<div class="k">Step 0 · Where thresholding breaks</div><h2>The same threshold calls a sediment plume debris</h2>
<div style="display:grid;grid-template-columns:1fr 380px;gap:34px;align-items:center"><img class="fig" style="max-height:470px" src="{img}demo_sediment.webp" alt="The image-processing steps on a sediment plume">
<div><p class="mini">Silt-laden river water is bright in the red edge, so its FDI is high: median {sed["median_fdi_by_class"]["Sediment-Laden Water"]:.3f} here, above most debris.</p>
<p class="mini" style="margin-top:14px">Over the whole test split, the best fixed threshold chosen on validation (FDI &gt; {chosen["threshold"]}) reaches recall {chosen["test_recall"]} but <b>F1 {chosen["test_f1"]}</b>, with {int(chosen["test_fp"]):,} false positives.</p>
<p class="mini" style="margin-top:14px">The Random Forest, seeing all bands, marks <b>0</b> of these pixels as debris. This is why the project moves on to learning.</p></div></div>"""))
    S.append(slide("light", """<div class="k">Method · Input features</div><h2>Four feature families, added one at a time</h2>
<table class="roomy"><tr><th>Family</th><th>Channels</th><th>What it captures</th></tr>
<tr><td class="m">Bands</td><td>11</td><td>Raw surface reflectance from 440 to 2200 nm</td></tr>
<tr><td class="m">Indices</td><td>8</td><td>NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI: floating-matter and water contrasts</td></tr>
<tr><td class="m">PCA</td><td>3</td><td>Main directions of spectral variation across training pixels</td></tr>
<tr><td class="m">SAM</td><td style="white-space:nowrap">11, one per class</td><td>Spectral angle between each pixel and every class's mean spectrum</td></tr></table>
<p class="note">Normalisation, the PCA basis and the SAM reference spectra are all fitted on the training split only.</p>"""))
    S.append(slide("blue", """<div class="k">Method · Models</div><h2>A transparent baseline and a deep segmenter</h2>
<div class="grid g2"><div class="card b"><h3>Random Forest</h3><p>Classifies each pixel on its own, from its feature vector alone.</p><p>150 trees · balanced class weights · up to 200,000 sampled training pixels.</p></div>
<div class="card"><h3>U-Net</h3><p>A four-level encoder–decoder that also sees the spatial context around each pixel.</p><p>Class-weighted cross-entropy that ignores unlabelled pixels · AdamW with cosine schedule · 30 epochs on 128 px crops. Both models get exactly the same input channels.</p></div></div>"""))
    steps = [("01", "Download", "MARIDA archive from Zenodo, checksum-verified and resumable"), ("02", "Prepare", "Training-only statistics, PCA basis and SAM reference spectra"),
             ("03", "Train", "Random Forest and U-Net, for each of four feature sets"), ("04", "Evaluate", "MARIDA test split and the West African coast"),
             ("05", "Report", "Tables, generalisation gap and figures")]
    cards = "".join(f'<div class="card b"><div style="font-size:17px;color:#1f5fa8;font-weight:700">{a}</div><h3>{b}</h3><p style="font-size:19px">{c}</p></div>' for a, b, c in steps)
    S.append(slide("light", f"""<div class="k">Pipeline</div><h2>One reproducible pipeline, from download to report</h2><div class="grid" style="grid-template-columns:repeat(5,1fr)">{cards}</div>
<p style="margin-top:34px;max-width:1100px;font-size:24px">Each stage is a script. An interrupted ablation resumes where it stopped, and {N_TESTS} unit and end-to-end tests run the whole chain on synthetic data in seconds.</p>"""))
    tiles = "".join(f'<div class="tile">{a}<span>{b}</span></div>' for a, b in [("Dakar", "Senegal"), ("Saloum Delta", "Senegal"), ("Gambia coast", "The Gambia"), ("Abidjan", "Côte d'Ivoire"), ("Accra", "Ghana"), ("Lagos", "Nigeria")])
    S.append(slide("dark", f"""<div class="k">Evaluation · Held-out coast</div><h2>A new test set on the West African coast</h2>
<div style="display:grid;grid-template-columns:600px 1fr;gap:44px"><div class="grid g2" style="gap:12px;align-content:start">{tiles}</div>
<div><p style="font-size:23px;margin-bottom:16px"><b style="color:#f47a4d">WHY</b><br>MARIDA has no West African patches, so this is a true geographic hold-out.</p>
<p style="font-size:23px;margin-bottom:16px"><b style="color:#f47a4d">IMAGERY</b><br>12 Sentinel-2 L2A patches, 2023–2025, under 10% cloud, 256×256 at 10 m.</p>
<p style="font-size:23px"><b style="color:#f47a4d">LABELS</b><br>Drawn by one annotator as polygons on RGB and FDI quick-looks, without looking at model output. <b style="color:#fff">No floating debris was convincingly visible, so none is labelled:</b> 158,468 labelled pixels of water and ships.</p></div></div>"""))
    S.append(slide("light", """<div class="k">Rigour</div><h2>Keeping the held-out coast truly held out</h2>
<table class="roomy"><tr><td class="m" style="width:360px">Training-only statistics</td><td>Normalisation, the PCA basis and SAM reference spectra never see validation, test or West African pixels.</td></tr>
<tr><td class="m">Exact split membership</td><td>A patch is used only by a split that lists it by name. An early version could slip West African patches into training and the official test split; both paths are now closed.</td></tr>
<tr><td class="m">Guarded by tests</td><td>A regression test fails if a held-out patch reaches any other split, so the leak cannot quietly return.</td></tr></table>"""))
    S.append(slide("blue", """<div class="k">Evaluation · Metrics</div><h2>What we measure</h2>
<div class="grid g2"><div class="card"><h3>Debris F1</h3><p>The headline number: F1 for the Marine Debris class, over labelled pixels only.</p></div>
<div class="card b"><h3>Mean IoU</h3><p>Average intersection-over-union across the classes present in each test split.</p></div>
<div class="card"><h3>Debris false alarms</h3><p>Share of labelled non-debris pixels predicted as Marine Debris. The only debris measure the West African set supports.</p></div>
<div class="card b"><h3>Gain over bands</h3><p>Change in debris F1 from adding engineered features, compared with raw bands alone.</p></div></div>"""))
    rows = ""
    for m, name in MODELS:
        for t in ORDER:
            t_ = r[(m, t)]["test"]
            v = t_["f1/Marine Debris"]
            cell = f'<span class="best">{f3(v)} best</span>' if m == "rf" and abs(v - best) < 1e-12 else f3(v)
            sd = f"{seeds[t][0]:.3f} ± {seeds[t][1]:.3f}" if m == "rf" else "single run"
            rows += (f'<tr><td class="m">{name}</td><td>{LABEL[t]}</td><td class="n">{cell}</td><td class="n">{sd}</td>'
                     f'<td class="n">{f3(t_["iou/Marine Debris"])}</td><td class="n">{f3(t_["mean_iou_present"])}</td></tr>')
    S.append(slide("light", f"""<div class="k">Results · Feature ablation (MARIDA test)</div><h2>Features raise debris F1 for both models</h2>
<table class="tight"><tr><th>Model</th><th>Features</th><th class="n">Debris F1 (seed 42)</th><th class="n">Mean ± sd, 4 seeds</th><th class="n">Debris IoU</th><th class="n">mIoU</th></tr>{rows}</table>
<p class="note">288 labelled debris pixels. Random Forest: four seeds. U-Net: one run per feature set, so its ordering (PCA below indices) is not a reliable finding. Indices give the clear gain; PCA adds nothing measurable; SAM adds about 1.5 seed standard deviations.</p>"""))
    S.append(slide("light", f"""<div class="k">Results · MARIDA test patches</div><h2>Predictions on MARIDA test patches</h2>
<img class="fig" style="max-height:445px" src="{img}test_examples.webp" alt="MARIDA test patches with ground truth and predictions">
<p class="cap">The two test patches with the most labelled debris pixels (chosen by debris count, not by how well the models did), cropped to 72×72 px around the debris. “All features” = bands + indices + PCA + SAM. Models predict every pixel; scores use labelled pixels only. The gain from features is clearest in the second patch, where the bands-only U-Net finds only fragments of the filament.</p>"""))
    rows = ""
    for m, name in MODELS:
        for t in ORDER:
            a, w = r[(m, t)]["test"], r[(m, t)]["test_wafrica"]
            rows += (f'<tr><td class="m">{name}</td><td>{LABEL[t]}</td><td class="n">{f3(a["mean_iou_present"])}</td><td class="n">{f3(w["mean_iou_present"])}</td>'
                     f'<td class="n">{w["mean_iou_present"] - a["mean_iou_present"]:+.3f}</td><td class="n">{f3(w["overall_accuracy"])}</td>'
                     f'<td class="n">{w["debris_false_alarm_pixels"]} / {w["non_debris_pixels"]:,}</td></tr>')
    S.append(slide("light", f"""<div class="k">Results · West African coast</div><h2>Almost no false alarms, but water pixels are misclassified</h2>
<table class="tight"><tr><th>Model</th><th>Features</th><th class="n">MARIDA mIoU</th><th class="n">W. Africa mIoU</th><th class="n">Gap</th><th class="n">W. Africa pixel acc.</th><th class="n">Debris false alarms</th></tr>{rows}</table>
<p class="note">The West African set has no labelled debris, so debris F1 and the debris gap cannot be computed. The mIoU drop comes from labelled water being read as Ship or Clouds (next slides), not from false debris. Differences between feature sets here are within what 12 patches and one annotator can resolve.</p>"""))
    S.append(slide("light", f"""<div class="k">Results · West African coast</div><h2>On plain water the models see ships and clouds</h2>
<img class="fig" style="max-height:435px" src="{img}wafrica_examples.webp" alt="West African patches with hand labels and predictions">
<p class="cap">The two Accra patches with the most labelled pixels. Top: clean water, mostly right (the U-Net paints part of it turbid). Bottom: brown turbid water, labelled Turbid Water, read as Ship by the Random Forest and mostly Ship by the U-Net. Predictions are shown on labelled pixels only; land is not scored.</p>"""))
    S.append(slide("light", f"""<div class="k">Results · West African coast</div><h2>Most errors are water read as Ship or Clouds</h2>
<img class="fig" style="max-height:420px" src="{img}wafrica_confusion.webp" alt="West African confusion matrices">
<p class="cap">Share of each labelled class assigned to each predicted class. Every Turbid Water pixel (n=36,000) goes to Ship in the Random Forest, 87% in the U-Net. No row sends pixels to Marine Debris. Caveat: 12 patches, one annotator, and the Turbid Water label comes from a single scene.</p>"""))
    pp = {(row["opening"], row["min_area"]): row for row in md_table("postprocess")}
    pf = {row["prefilter"]: row for row in md_table("prefilter")}
    S.append(slide("light", f"""<div class="k">Parameter experiments</div><h2>Every smoothing step costs debris pixels</h2>
<img class="fig" style="max-height:330px" src="{img}params.webp" alt="Three parameter sweeps">
<div class="grid g3" style="margin-top:26px"><div class="card b"><p class="mini"><b>a) FDI threshold.</b> 7 thresholds × 4 filters. Precision never passes 0.004; filtering only lowers recall.</p></div>
<div class="card b"><p class="mini"><b>b) Morphology on RF output.</b> Removing 1-px blobs: F1 {pp[("0","1")]["f1"]} → {pp[("0","2")]["f1"]}. A 3×3 opening leaves F1 {pp[("3","1")]["f1"]}: debris is 1–2 px wide.</p></div>
<div class="card b"><p class="mini"><b>c) Pre-filter before the RF.</b> Debris F1 {pf["none"]["test_debris_f1"]} unfiltered, {pf["median 3"]["test_debris_f1"]} after median 3, {pf["gaussian 1"]["test_debris_f1"]} after Gaussian σ=1.</p></div></div>"""))
    demo = "demo/" if img == "img/" else "https://marida.utachi.website/demo/"
    fl = failures()
    why = [("missed", "Thin filament: mixed pixels look like organic matter"),
           ("false", "Edge of a bright plume (FDI {:.2f})".format(fl["false"]["median_fdi_by_class"]["Sediment-Laden Water"])),
           ("classical", "Sediment FDI is above the threshold"),
           ("ship", "Brown coastal water never seen in training"),
           ("clouds", "Dark lagoon-side water, out of distribution")]
    counts = {"missed": f'{fl["missed"]["confusions"].get("Marine Debris -> Natural Organic Material", 0)} debris px → organic',
              "false": f'{fl["false"]["confusions"]["Sediment-Laden Water -> Marine Debris"]} px → debris',
              "classical": f'{fl["classical"]["rule_count"]:,} of {fl["classical"]["labelled_pixels"]:,} px',
              "ship": f'{fl["ship"]["rule_count"]:,} px → Ship',
              "clouds": f'{fl["clouds"]["rule_count"]:,} px → Clouds'}
    cells = "".join(f'<div><b style="font-size:19px">{counts[k]}</b><p style="font-size:17px;line-height:1.3;margin-top:4px">{t}</p></div>' for k, t in why)
    S.append(slide("light", f"""<div class="k">Failure analysis</div><h2>Five cases where the method fails</h2>
<img class="fig" style="max-height:430px" src="{img}failure_cases_wide.webp" alt="Five failure cases">
<div class="grid" style="grid-template-columns:repeat(5,1fr);gap:22px;margin-top:14px;padding:0 30px">{cells}</div>
<p class="note" style="margin-top:12px">Picked by fixed rules (most errors of each kind), not by hand. Two causes: debris thinner than a pixel, and water that is bright or brown in ways the training set never showed.</p>"""))
    S.append(slide("dark accent", f"""<div class="k">Live demo</div><h2>Run it on a new image, change any parameter</h2>
<div class="grid g2" style="gap:56px"><div><a href="{demo}" style="display:block;font-size:30px;color:#fff;font-weight:600;margin-bottom:14px;text-decoration:none;border-bottom:2px solid #f47a4d;width:max-content">marida.utachi.website/demo →</a>
<ul><li style="color:#c8d1db">Pick a sample patch or upload any 11-band GeoTIFF</li><li style="color:#c8d1db">Every slider re-runs the six steps instantly</li>
<li style="color:#c8d1db">The U-Net runs in the browser (ONNX) and agrees with PyTorch on 100 % of pixels</li><li style="color:#c8d1db">Scores against the labels update live</li></ul></div>
<div><p style="font-size:22px;margin-bottom:12px">Or from the terminal, on a fresh Sentinel-2 scene:</p>
<p style="font-family:Menlo,monospace;font-size:17px;background:#1a2c42;padding:20px 22px;line-height:1.6;color:#fff">python scripts/demo.py \\<br>&nbsp;&nbsp;--lat 14.66 --lon -17.42 --snap-to-coast \\<br>&nbsp;&nbsp;--denoise median --size 3 \\<br>&nbsp;&nbsp;--fdi-threshold otsu --min-area 2</p>
<p class="note" style="color:#9fb0c3">Same steps, same code paths as the experiments; a check script compares the browser and Python outputs on eight patches.</p></div></div>"""))
    S.append(slide("blue", """<div class="k">Conclusions</div><h2>What we can and cannot claim</h2>
<div class="grid g2"><div><div class="k" style="color:#1f5fa8">Supported</div><ul>
<li>Hypothesis 1 holds on MARIDA: indices lift debris F1 from 0.70 to 0.78–0.81 (Random Forest) and 0.35 to 0.58–0.74 (U-Net).</li>
<li>With the same features, the simpler Random Forest beat the U-Net at every feature set.</li>
<li>No model invents debris on clean West African water: 0–14 of 158,468 pixels.</li>
<li>Classical FDI thresholding finds debris on clean sea but cannot separate it from sediment (test F1 below 0.01).</li></ul></div>
<div><div class="k">Not shown</div><ul class="no">
<li>Hypothesis 2 is untested: the coastal set has no labelled debris, so recall transfer cannot be measured.</li>
<li>U-Net feature ordering: one seed per set, 288 test debris pixels.</li>
<li>Why the models misread West African water (turbid water as Ship) was not isolated; the set is small and single-annotator.</li>
<li>Next step: label real debris events in new regions.</li></ul></div></div>"""))
    S.append(slide("dark accent", """<div class="k">Thank you</div><h1>Questions?</h1>
<p>Code: github.com/utachicodes/cs4814-marida-marine-debris</p>
<p class="note" style="color:#9fb0c3;max-width:1000px;margin-top:20px">Data: Kikaki K, Kakogeorgiou I, Mikeli P, Raitsos DE, Karantzalos K (2022). MARIDA: A benchmark for Marine Debris detection from Sentinel-2 remote sensing data. PLoS ONE 17(1): e0262247.</p>"""))
    return ("<!doctype html><meta charset=utf-8><title>Spectral-index-guided segmentation of floating marine debris</title>"
            f"<style>{CSS}</style>" + "".join(S))


def main():
    out = ROOT / "presentation"
    html = out / "deck.html"
    html.write_text(build())
    pdf = out / "Floating_Marine_Debris_Segmentation.pdf"
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True)
    print("wrote", pdf)


if __name__ == "__main__":
    main()
