#!/usr/bin/env python3
"""Build the final-project deck (HTML, then PDF through headless Chrome).

Cartoon / hand-drawn style. Every number comes from outputs/ablation*/*/results.json,
report/params/*.md or outputs/failures/failure_cases.json, so the deck cannot drift
from the report. Each research question gets an explicit answer slide and a verdict.

    python presentation/src/build_deck.py
"""
import base64
import json
import re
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

# Plain-language definitions, wrapped around the first occurrence of each term on
# every slide (<span class="tip" data-tip=...>). The web deck shows them on hover.
GLOSSARY = {
    "Sentinel-2": "The European satellite pair used here: free optical images of the whole planet every few days.",
    "reflectance": "The fraction of sunlight a surface sends back at a given wavelength, from 0 to 1.",
    "NIR": "Near-infrared: wavelengths just beyond red. Water absorbs them, floating matter reflects them.",
    "red edge": "The steep rise in reflectance between red and near-infrared, around 700-750 nm.",
    "sargassum": "Floating brown seaweed, a common false look-alike for debris.",
    "NDWI": "Normalised Difference Water Index, (green - NIR) / (green + NIR): positive over water.",
    "NDVI": "Normalised Difference Vegetation Index, (NIR - red) / (NIR + red): high for plants.",
    "FDI": "Floating Debris Index: NIR brightness minus a red-edge baseline. High for anything floating or bright.",
    "FAI": "Floating Algae Index: like FDI but with a red baseline, tuned for algae.",
    "SI": "Sentinel-2 Index for plastic: a geometric mean of three visible bands, designed for plastic.",
    "NRD": "Normalised Red Difference: NIR minus red, without dividing.",
    "NDMI": "Normalised Difference Moisture Index, (NIR - SWIR) / (NIR + SWIR).",
    "BSI": "Bare Soil Index: bright soil and sediment against water and vegetation.",
    "Otsu": "Automatic threshold: the cut that best splits the histogram into two groups.",
    "PCA": "Principal Component Analysis: a rotation of the bands onto their main directions of variation.",
    "SAM": "Spectral Angle Mapper: compares the shape of a pixel spectrum to each class average, ignoring brightness.",
    "morphology": "Shape clean-up on a mask: erode, dilate, and delete small specks.",
    "opening": "Erosion then dilation: deletes anything thinner than the kernel.",
    "eroded": "Shrunk: the outer rim of the mask is removed.",
    "U-Net": "A convolutional encoder-decoder for pixel-wise prediction; it sees each pixel plus its surroundings.",
    "Random Forest": "An ensemble of decision trees; each pixel is classified from its own feature vector.",
    "class-weighted": "Rare classes get a larger loss term, so the model cannot win by ignoring them.",
    "cross-entropy": "The standard classification loss: it punishes low probability assigned to the true class.",
    "ablation": "Adding or removing one component at a time to attribute the change in score.",
    "seeds": "Random starting states; repeating with different seeds shows how much of a score is chance.",
    "F1": "Harmonic mean of precision and recall: high only if both are high.",
    "IoU": "Intersection over Union: overlap of prediction and truth divided by their union.",
    "mIoU": "Mean IoU over the classes present in the split.",
    "precision": "Of the pixels called debris, the share that really are debris.",
    "recall": "Of the real debris pixels, the share that were found.",
    "turbid": "Muddy: suspended sediment makes the water brown.",
    "L2A": "Sentinel-2 surface-reflectance product, corrected for the atmosphere.",
    "quick-looks": "Small preview images used while labelling.",
    "out of distribution": "Unlike anything the model saw in training.",
    "generalisation gap": "Drop in score between MARIDA and the West African coast, which was never seen.",
}
TAG = re.compile(r"(<[^>]+>)")
TIP_HTML = '<span class="tip" data-tip="{}">{}</span>'


def gloss(body):
    """Wrap the first occurrence of each glossary term per slide in a tooltip span."""
    used = set()
    parts = TAG.split(body)
    for i, part in enumerate(parts):
        if part.startswith("<") or not part:
            continue
        hits = []
        for term, tip in GLOSSARY.items():
            if term in used:
                continue
            m = re.search(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", part, re.IGNORECASE)
            if m:
                hits.append((m.start(), m.end(), term, tip, m.group(0)))
        if not hits:
            continue
        hits.sort()
        out, pos = [], 0
        for start, end, term, tip, shown in hits:
            if start < pos:      # overlaps a term placed just before it
                continue
            out.append(part[pos:start])
            out.append(TIP_HTML.format(tip, shown))
            pos = end
            used.add(term)
        out.append(part[pos:])
        parts[i] = "".join(out)
    return "".join(parts)
FONT_DIR = ROOT / "presentation" / "fonts"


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


def font_css():
    faces = []
    for family, filename in [("Hand", "PatrickHand.ttf"), ("Marker", "PermanentMarker.ttf")]:
        b64 = base64.b64encode((FONT_DIR / filename).read_bytes()).decode()
        faces.append(f"@font-face{{font-family:'{family}';"
                     f"src:url(data:font/ttf;base64,{b64}) format('truetype')}}")
    return "".join(faces)


CSS = font_css() + """
:root{--ink:#26221c;--paper:#fdf7e6;--orange:#e8552b;--blue:#2f6690;--sky:#e8f1f8;--green:#2e7d4f;--red:#c0392b;--yellow:#ffe27a}
@page{size:1440px 810px;margin:0}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Hand','Comic Sans MS','Chalkboard SE','Segoe Print',cursive;color:var(--ink);background:var(--paper)}
.s{width:1440px;height:810px;padding:52px 90px;position:relative;overflow:hidden;page-break-after:always;display:flex;flex-direction:column;justify-content:center;
  background:var(--paper);background-image:radial-gradient(#eadfc4 1.3px,transparent 1.3px);background-size:30px 30px}
.dark{background:#16324c;color:var(--paper);background-image:radial-gradient(rgba(255,255,255,.09) 1.3px,transparent 1.3px)}
.blue{background:var(--sky);background-image:radial-gradient(#c6dae9 1.3px,transparent 1.3px)}
.dark.accent::before{content:"";position:absolute;left:0;top:0;bottom:0;width:14px;background:var(--orange)}
h1{font-family:'Marker';font-weight:400;font-size:56px;line-height:1.16;margin:6px 0 22px}
h2{font-size:43px;line-height:1.18;margin-bottom:26px;max-width:1240px;font-weight:400}
.dark h2{font-family:'Marker';font-size:38px}
h3{font-family:'Marker';font-weight:400}
p{font-size:24px;line-height:1.42}
.dark p{color:#d8e2ea}
.mini{font-size:19px!important;line-height:1.4}
.k{display:inline-block;align-self:flex-start;font-family:'Marker';font-size:15px;letter-spacing:.05em;text-transform:uppercase;background:#fff;border:2.5px solid var(--ink);
  border-radius:14px 5px 12px 6px/6px 12px 5px 14px;padding:3px 14px 5px;margin-bottom:14px;transform:rotate(-1.2deg);box-shadow:3px 3px 0 var(--ink);color:var(--ink)}
.dark .k{background:var(--yellow);color:#16324c;border-color:#0e2336;box-shadow:3px 3px 0 #0e2336}
.hl{background:linear-gradient(100deg,transparent 1%,var(--yellow) 2.5% 97.5%,transparent 99%);padding:0 5px;border-radius:3px}
.dark .hl{color:#16324c}
.card{background:#fffdf7;color:var(--ink);border:3px solid var(--ink);border-radius:255px 15px 225px 15px/15px 225px 15px 255px;box-shadow:6px 6px 0 var(--ink);padding:24px 30px;transform:rotate(-.6deg)}
.card:nth-child(even){transform:rotate(.6deg);border-radius:15px 255px 15px 225px/225px 15px 255px 15px}
.card h3{font-size:28px;margin-bottom:8px}
.card p{font-size:21px;margin-bottom:8px}
.grid{display:grid;gap:24px}
.g2{grid-template-columns:1fr 1fr}.g3{grid-template-columns:1fr 1fr 1fr}.g4{grid-template-columns:repeat(4,1fr)}
.tbl{background:#fffdf7;color:var(--ink);border:3px solid var(--ink);border-radius:18px 240px 18px 240px/240px 18px 240px 18px;box-shadow:6px 6px 0 var(--ink);padding:8px 20px 12px}
table{border-collapse:collapse;width:100%;font-size:21px}
th{text-align:left;font-family:'Marker';font-weight:400;font-size:15px;letter-spacing:.04em;text-transform:uppercase;padding:8px 10px;border-bottom:3px solid var(--ink);color:var(--ink)}
th.n,td.n{text-align:right}
td{padding:7px 10px;border-bottom:2px dashed #cfc2a5;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:0}
td.m{font-weight:700}
.best{color:#c2410c;font-weight:700}
tr.hit td{background:#ffe27a80}
table.tight{font-size:20px}table.tight td{padding:6px 10px}
.pol{position:relative;background:#fff;color:var(--ink);border:3px solid var(--ink);padding:10px;box-shadow:7px 7px 0 rgba(38,34,28,.9);transform:rotate(-.7deg);width:max-content;max-width:100%;margin:0 auto}
.pol::before{content:"";position:absolute;top:-15px;left:50%;width:110px;height:30px;background:rgba(255,226,122,.85);border:1.5px solid #e3c55b;transform:translateX(-50%) rotate(-2.5deg);z-index:1}
.pol img{display:block;max-width:100%}
img.fig{max-width:100%;display:block}
.cap{font-size:19px;color:#6a6152;line-height:1.35;margin-top:14px}
.note{font-size:19px;color:#6a6152;margin-top:14px;line-height:1.35}
.dark .note,.dark .cap{color:#9fb2c2}
.stat{background:#fffdf7;border:3px solid var(--ink);border-radius:16px 150px 14px 160px/160px 14px 150px 16px;box-shadow:5px 5px 0 var(--ink);padding:16px 20px;transform:rotate(-.5deg)}
.stat:nth-child(even){transform:rotate(.5deg);border-radius:150px 16px 160px 14px/14px 160px 16px 150px}
.big{font-family:'Marker';font-size:50px;line-height:1.05;color:var(--blue)}
.stat span{display:block;font-size:18px;color:#6a6152;margin-top:4px;line-height:1.3}
.dark .stat{background:#1d3d5a;border-color:#0e2336;box-shadow:5px 5px 0 #0e2336}
.dark .stat span{color:#9fb2c2}
.dark .big{color:var(--yellow)}
.tile{background:var(--yellow);color:var(--ink);border:2.5px solid var(--ink);border-radius:12px 4px 14px 5px;box-shadow:4px 4px 0 var(--ink);padding:10px 16px;font-family:'Marker';font-size:23px;transform:rotate(-1deg)}
.tile span{display:block;font-family:'Hand';font-size:16px;color:#4c4638;margin-top:1px}
.tile:nth-child(even){background:#fff;transform:rotate(1deg)}
ol.steps{list-style:none;counter-reset:st}
ol.steps li{counter-increment:st;font-size:20px;line-height:1.35;margin-bottom:12px;padding-left:42px;position:relative}
ol.steps li::before{content:counter(st);font-family:'Marker';color:#fff;background:var(--blue);border:2px solid var(--ink);width:28px;height:28px;
  border-radius:50% 45% 55% 48%/48% 55% 45% 52%;font-size:15px;display:flex;align-items:center;justify-content:center;position:absolute;left:0;top:2px}
ul{list-style:none}
li{font-size:22px;line-height:1.36;margin-bottom:14px;padding-left:34px;position:relative}
li::before{content:"\\2192";position:absolute;left:0;font-family:'Marker';color:var(--blue)}
.no li::before{content:"\\2717";color:var(--red)}
.yes li::before{content:"\\2713";color:var(--green)}
.stamp{display:inline-block;font-family:'Marker';font-size:20px;letter-spacing:.05em;text-transform:uppercase;border:4px double currentColor;border-radius:12px 4px 14px 5px;padding:2px 14px;transform:rotate(-2.5deg)}
.stamp.yes{color:var(--green)}.stamp.part{color:#8a5200}.stamp.no{color:var(--red)}
.bubble{position:relative;background:#fffdf7;color:var(--ink);border:3px solid var(--ink);border-radius:26px 22px 28px 20px/20px 28px 22px 26px;padding:16px 24px;box-shadow:5px 5px 0 var(--ink)}
.bubble::after{content:"";position:absolute;left:46px;bottom:-15px;width:24px;height:24px;background:#fffdf7;border-right:3px solid var(--ink);border-bottom:3px solid var(--ink);transform:rotate(45deg)}
.rq{position:relative;background:#fffdf7;border:3px solid var(--ink);border-radius:20px 200px 18px 220px/220px 18px 200px 20px;box-shadow:5px 5px 0 var(--ink);padding:20px 24px 18px;transform:rotate(-.5deg)}
.rq:nth-child(even){transform:rotate(.5deg);border-radius:200px 20px 220px 18px/18px 220px 20px 200px}
.rqnum{width:52px;height:52px;border:3px solid var(--ink);border-radius:52% 48% 55% 45%/45% 55% 48% 52%;display:flex;align-items:center;justify-content:center;font-family:'Marker';font-size:26px;margin-bottom:10px;transform:rotate(-4deg)}
.rq h3{font-size:25px;line-height:1.22;margin-bottom:6px}
.rq p{font-size:18px;line-height:1.35;color:#4c4638}
.c1 .rqnum{background:#f9d9cb}.c2 .rqnum{background:#cfe3f2}.c3 .rqnum{background:#d5e9d5}.c4 .rqnum{background:#f5d3cd}
.c1{border-top:10px solid #e8552b}.c2{border-top:10px solid #2f6690}.c3{border-top:10px solid #2e7d4f}.c4{border-top:10px solid #c0392b}
.bars{display:grid;gap:14px;margin-top:6px}
.brow{display:grid;grid-template-columns:370px 1fr 100px;align-items:center;gap:18px;font-size:23px}
.bl b{font-family:'Marker';font-weight:400;font-size:19px}
.bt{background:#e8e0cc;height:32px;border:2.5px solid var(--ink);border-radius:8px 3px 10px 4px;overflow:hidden}
.fill{height:100%}
.fill.rf{background:var(--blue)}
.fill.un{background:var(--orange)}
.bv{font-family:'Marker';text-align:right}
.waves{position:absolute;left:0;right:0;bottom:0;width:100%;height:56px}
code{font-family:Menlo,monospace;font-size:.88em;background:#0000000d;padding:1px 5px;border-radius:3px}
.tip{border-bottom:2px dotted currentColor;cursor:help}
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
    return f'<section class="s {cls}">{gloss(body)}</section>'


def stamp(kind, text):
    return f'<span class="stamp {kind}">{text}</span>'


def eyebrow(text):
    return f'<div class="k">{text}</div>'


def waves(color="#2f6690"):
    seg = "M0 22 Q 20 6 40 22 T 80 22 T 120 22 T 160 22 T 200 22 T 240 22 T 280 22 T 320 22 T 360 22 T 400 22 T 440 22 T 480 22 T 520 22 T 560 22 T 600 22 T 640 22 T 680 22 T 720 22 T 760 22 T 800 22 T 840 22 T 880 22 T 920 22 T 960 22 T 1000 22 T 1040 22 T 1080 22 T 1120 22 T 1160 22 T 1200 22 T 1240 22 T 1280 22 T 1320 22 T 1360 22 T 1400 22 T 1440 22"
    return (f'<svg class="waves" viewBox="0 0 1440 44" preserveAspectRatio="none" aria-hidden="true">'
            f'<path d="{seg}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" opacity=".55"/>'
            f'<path d="{seg}" transform="translate(0 12)" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" opacity=".3"/></svg>')


def spark(color="#e8552b", size=26):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" aria-hidden="true">'
            f'<path d="M12 2v20M2 12h20M4.9 4.9l14.2 14.2M19.1 4.9L4.9 19.1" stroke="{color}" stroke-width="2.6" stroke-linecap="round"/></svg>')


def build(img="web/img/"):
    r = load()
    seeds = rf_seed_stats()
    best = max(r[("rf", t)]["test"]["f1/Marine Debris"] for t in ORDER)
    demo = "demo/" if img == "img/" else "https://marida.utachi.website/demo/"
    S = []

    # 1 ---------------------------------------------------------------- title
    S.append(slide("dark accent", f"""
{eyebrow("CS 4814 · Final project")}
<h1 style="max-width:1060px">Spectral-index-guided segmentation of <span class="hl">floating marine debris</span></h1>
<p style="max-width:900px;font-size:26px">Do engineered spectral features help a model find debris in Sentinel-2 imagery, and do they still help on a coast it has never seen?</p>
<p style="margin-top:28px;font-size:22px"><b style="color:#fffdf7">Abdoullah Ndao</b> &nbsp;·&nbsp; MARIDA benchmark &nbsp;·&nbsp; West African coast test set</p>
<div style="position:absolute;right:100px;top:84px;font-size:70px;transform:rotate(10deg)">🛰️</div>
<div style="position:absolute;right:220px;top:170px">{spark("#ffe27a", 30)}</div>
{waves("#7fa8c9")}"""))

    # 2 ---------------------------------------------------------------- problem
    S.append(slide("light", f"""
{eyebrow("The problem")}
<h2>Floating debris is <span class="hl">tiny, rare and easy to confuse</span></h2>
<div class="grid g3">
<div class="card"><h3>🧴 Smaller than a pixel</h3><p>Sentinel-2's sharpest bands are 10 m. A debris patch often fills only part of a pixel, so its signal is mixed with the water around it.</p></div>
<div class="card"><h3>🎯 Rarely labelled</h3><p>288 labelled debris pixels in the whole test split, against 190,000 labelled pixels of other classes. A lazy model predicts water everywhere and wins.</p></div>
<div class="card"><h3>🌿 Spectral look-alikes</h3><p>Foam, sargassum (floating seaweed), ships, wakes and muddy river water are also bright in the red edge and near-infrared, so raw reflectance alone is ambiguous.</p></div></div>
<div class="bubble" style="margin-top:38px;max-width:1120px"><p><b>A spectral index</b> is a simple recipe: mix a few bands into one number so one kind of surface stands out. NDVI compares near-infrared with red - plants score high, water does not. The project is image processing first, learning second: I build each step by hand, measure it, then give the same clues to the models.</p></div>"""))

    # 3 ---------------------------------------------------------------- spectra
    S.append(slide("light", f"""
{eyebrow("The problem · Spectra")}
<h2>Debris is dim; the look-alikes differ at the red edge</h2>
<div style="display:grid;grid-template-columns:760px 1fr;gap:44px;align-items:center">
<div class="pol"><img class="fig" style="max-height:400px" src="{img}spectra.webp" alt="Mean spectra of debris and look-alike classes"></div>
<ul><li>Debris stays below 0.065 reflectance in the visible, with a small bump near 842 nm.</li>
<li>Foam and ships are 2–4× brighter across the visible bands.</li>
<li>Sargassum jumps at the red edge (705–842 nm, the rise between red and near-infrared), which water never does.</li>
<li>Debris and water overlap in the shortwave infrared, so ratios help.</li></ul></div>
<p class="note">Mean reflectance of training-split pixels per class, from <code>stats.json</code>.</p>"""))

    # 4 ---------------------------------------------------------------- research questions
    RQS = [
        ("1", "c1", "RQ1 · Image processing", "How far does classical processing get before anything is learned?",
         "FDI threshold inside a water mask, Otsu, morphology: measured on the full test split and on one clean filament (a thin debris line)."),
        ("2", "c2", "RQ2 · Features", "Do spectral features (indices, PCA, spectral angles) improve the models?",
         "Two models × four feature sets; the Random Forest repeated over four random seeds (to measure the spread)."),
        ("3", "c3", "RQ3 · Sensitivity", "How sensitive is it to filter, threshold and morphology settings?",
         "Three sweeps, one setting at a time: FDI threshold × pre-filter, band pre-filter, morphology on the model output."),
        ("4", "c4", "RQ4 · Transfer", "Do the gains survive on a coast the models have never seen?",
         "A new 12-patch West African test set, downloaded from raw Sentinel-2 and labelled by hand."),
    ]
    rq_cards = "".join(f'<div class="rq {c}"><div class="rqnum">{n}</div><h3><b>{tag.split(" · ")[0]}</b> · {tag.split(" · ")[1]}: {q}</h3><p>{how}</p></div>'
                       for n, c, tag, q, how in RQS)
    S.append(slide("blue", f"""
{eyebrow("Research questions")}
<h2>Four questions, four experiments, four answers</h2>
<div class="grid g2">{rq_cards}</div>
<p class="note" style="margin-top:22px">My hypotheses before running anything: indices help (H1); the gain shrinks in West Africa (H2). I also expected smoothing filters to help a little. They did not.</p>"""))

    # 5 ---------------------------------------------------------------- MARIDA data
    S.append(slide("light", f"""
{eyebrow("Data · MARIDA")}
<h2>A benchmark of labelled Sentinel-2 patches</h2>
<div class="grid g4"><div class="stat"><div class="big">1,381</div><span>image patches</span></div>
<div class="stat"><div class="big">256²</div><span>pixels per patch, at 10 m</span></div>
<div class="stat"><div class="big">15</div><span>classes, from Marine Debris to Waves</span></div>
<div class="stat"><div class="big">11</div><span>spectral bands, 440–2200 nm</span></div></div>
<p style="margin-top:32px;max-width:1120px;font-size:23px">Only annotated pixels count. I keep High and Moderate confidence labels and fold Mixed Water, Wakes, Cloud Shadows and Waves into Marine Water, leaving 11 classes. The official train, validation and test splits are used as published. The test split holds <b>288 labelled debris pixels</b>.</p>
<p class="note">Kikaki et al. (2022), MARIDA, PLoS ONE 17(1): e0262247 · dataset CC BY 4.0</p>"""))

    # 6 ---------------------------------------------------------------- West Africa data
    tiles = "".join(f'<div class="tile">{a}<span>{b}</span></div>' for a, b in [
        ("Dakar", "Senegal"), ("Saloum Delta", "Senegal"), ("Gambia coast", "The Gambia"),
        ("Abidjan", "Côte d'Ivoire"), ("Accra", "Ghana"), ("Lagos", "Nigeria")])
    S.append(slide("dark", f"""
{eyebrow("Data · Held-out coast")}
<h2>A new test set on the West African coast</h2>
<div style="display:grid;grid-template-columns:580px 1fr;gap:44px">
<div class="grid g2" style="gap:14px;align-content:start">{tiles}</div>
<div><p style="font-size:22px;margin-bottom:14px"><b style="color:#f47a4d">WHY</b><br>MARIDA has no West African patches, so this is a true geographic hold-out.</p>
<p style="font-size:22px;margin-bottom:14px"><b style="color:#f47a4d">IMAGERY</b><br>12 Sentinel-2 L2A patches (surface reflectance), Dec 2023 – Dec 2025, under 10% cloud, 256×256 at 10 m.</p>
<p style="font-size:22px"><b style="color:#f47a4d">LABELS</b><br>Drawn by one annotator as polygons on RGB and FDI quick-looks (previews), without looking at model output. <b style="color:#fff">No floating debris was convincingly visible, so none is labelled:</b> 158,468 labelled pixels of water and ships.</p></div></div>
<p class="note">That limits what this set can test: false alarms and water classification, not debris recall (RQ4 slide).</p>"""))

    # 7 ---------------------------------------------------------------- classical pipeline
    S.append(slide("light", f"""
{eyebrow("Step 0 · Image processing first")}
<h2>Six classical steps, before any model</h2>
<div style="display:grid;grid-template-columns:1fr 380px;gap:34px;align-items:center">
<div class="pol"><img class="fig" style="max-height:440px" src="{img}demo_filament.webp" alt="Each image-processing step on a debris filament"></div>
<ol class="steps"><li><b>Point operations</b>: 2–98 % percentile stretch, gamma, histogram equalisation</li>
<li><b>Denoise</b>: median or Gaussian neighbourhood filter</li>
<li><b>Water mask</b>: NDWI &gt; 0, holes filled, eroded (the object itself is a hole in the mask)</li>
<li><b>FDI</b>: floating debris index, an NIR excess over a red-edge baseline</li>
<li><b>Otsu threshold</b> (the cut that best splits the histogram), written by hand, over water pixels only</li>
<li><b>Morphology</b>: opening, then specks smaller than N px removed (diagonal neighbours count)</li></ol></div>
<p class="note">Open-sea filament (S2_17-7-16_51PTS_0): each panel is the same patch after one more pipeline step. Otsu picks t = 0.0257 from the histogram and keeps 115 px along the filament; the U-Net finds 142.</p>"""))

    # 8 ---------------------------------------------------------------- threshold breaks
    cls = md_table("classical")
    chosen = next(row for row in cls if row["chosen_on_val"] == "yes")
    fails = failures()
    sed = fails["classical"]
    S.append(slide("light", f"""
{eyebrow("Step 0 · Where thresholding breaks")}
<h2>The same threshold calls a sediment plume debris</h2>
<div style="display:grid;grid-template-columns:1fr 390px;gap:34px;align-items:center">
<div class="pol"><img class="fig" style="max-height:430px" src="{img}demo_sediment.webp" alt="The image-processing steps on a sediment plume"></div>
<div><p class="mini">Silt-laden river water is bright in the red edge, so its FDI is high: median {sed["median_fdi_by_class"]["Sediment-Laden Water"]:.3f} on this plume, above most debris. A single index with a single threshold has no way to tell particles <i>in</i> the water from objects <i>on</i> it.</p>
<p class="mini" style="margin-top:14px">Over the whole test split, the best fixed threshold chosen on validation (FDI &gt; {chosen["threshold"]}) reaches recall {chosen["test_recall"]} but <b>F1 {chosen["test_f1"]}</b> (the balance of precision and recall), with {int(chosen["test_fp"]):,} false positives.</p>
<div class="bubble" style="margin-top:26px"><p class="mini">The Random Forest, seeing all bands, marks <b>0</b> of these plume pixels as debris. This is why the project moves on to learning.</p></div></div></div>"""))

    # 9 ---------------------------------------------------------------- features
    S.append(slide("light", f"""
{eyebrow("Method · Input features")}
<h2>Four feature families, added one at a time</h2>
<p style="max-width:1240px;font-size:22px;margin-bottom:16px">An <b>index</b> combines bands so one surface property stands out. A normalised difference such as NDVI = (B08 − B04)/(B08 + B04) divides by the sum, which cancels the sun angle and haze that scale all bands together; FDI instead subtracts a red-edge baseline from B08, because floating material lifts the near-infrared above it.</p>
<div class="tbl"><table>
<tr><th>Family</th><th>Channels</th><th>What it captures</th></tr>
<tr><td class="m">Bands</td><td>11</td><td>Raw surface reflectance from 440 to 2200 nm</td></tr>
<tr><td class="m">Indices</td><td>8</td><td>NDVI, FAI, FDI, SI, NDWI, NRD, NDMI, BSI: floating-matter and water contrasts</td></tr>
<tr><td class="m">PCA</td><td>3</td><td>Main directions of spectral variation across training pixels</td></tr>
<tr><td class="m">SAM</td><td>11, one per class</td><td>Spectral angle between each pixel and every class's mean spectrum</td></tr></table></div>
<p class="note">Normalisation, the PCA basis and the SAM reference spectra are fitted on the training split only, and looked up by channel name so every feature subset gets exactly its own statistics.</p>"""))

    # 10 --------------------------------------------------------------- models
    S.append(slide("blue", f"""
{eyebrow("Method · Models")}
<h2>A transparent baseline and a deep segmenter</h2>
<div class="grid g2"><div class="card"><h3>🌳 Random Forest</h3><p>Classifies each pixel on its own, from its feature vector alone.</p><p>150 trees · balanced class weights · up to 200,000 sampled training pixels (max 256 per class per patch).</p></div>
<div class="card"><h3>🧠 U-Net</h3><p>A four-level encoder–decoder that also sees the spatial context around each pixel.</p><p>32 base channels · ~7.77 M parameters · class-weighted cross-entropy that ignores unlabelled pixels · AdamW with a cosine schedule · 30 epochs on 128 px crops.</p></div></div>
<p style="margin-top:26px" class="mini">Both models get exactly the same input channels for a given feature set, so the ablation compares the features and not the plumbing.</p>"""))

    # 11 --------------------------------------------------------------- metrics
    S.append(slide("light", f"""
{eyebrow("Method · Metrics")}
<h2>What counts as success</h2>
<div class="grid g2"><div class="card"><h3>Debris F1</h3><p>The headline number: the harmonic mean of precision and recall for the Marine Debris class, over labelled pixels only.</p></div>
<div class="card"><h3>Mean IoU</h3><p>Average intersection-over-union (how much the prediction and the labels overlap) across the classes present in each test split.</p></div>
<div class="card"><h3>Debris false alarms</h3><p>Share of labelled non-debris pixels predicted as Marine Debris: a model that cries debris on every plume is useless in practice.</p></div>
<div class="card"><h3>Gain over bands</h3><p>Change in debris F1 from adding engineered features, compared with raw bands alone.</p></div></div>
<p class="note">Scores use labelled pixels with confidence ≤ 2 only. Unlabelled pixels are ignored by the loss and by every metric.</p>"""))

    # 12 --------------------------------------------------------------- rigour
    S.append(slide("light", f"""
{eyebrow("Rigour")}
<h2>Keeping the held-out coast truly held out</h2>
<div class="tbl"><table>
<tr><td class="m" style="width:380px">Training-only statistics</td><td>Normalisation, the PCA basis and SAM reference spectra never see validation, test or West African pixels.</td></tr>
<tr><td class="m">Exact split membership</td><td>A patch is used only by a split that lists it by name. An early version could slip West African patches into training and the official test split; both paths are now closed.</td></tr>
<tr><td class="m">Guarded by tests</td><td>A regression test fails if a held-out patch reaches any other split, so the leak cannot quietly return.</td></tr></table></div>
<div style="margin-top:26px;display:flex;gap:16px;align-items:center"><span class="stamp yes">40 tests pass</span><span class="mini">The suite builds tiny synthetic GeoTIFF patches, so it runs in seconds without the dataset or a GPU.</span></div>"""))

    # 13 --------------------------------------------------------------- pipeline
    steps = [("01", "Download", "MARIDA archive from Zenodo, checksum-verified and resumable"),
             ("02", "Prepare", "Training-only statistics, PCA basis and SAM reference spectra"),
             ("03", "Train", "Random Forest and U-Net, for each of four feature sets"),
             ("04", "Evaluate", "MARIDA test split and the West African coast"),
             ("05", "Report", "Tables, generalisation gap and figures")]
    cards = "".join(f'<div class="card"><div style="font-family:Marker;font-size:17px;color:#2f6690">{a}</div><h3 style="font-size:24px">{b}</h3><p style="font-size:18px">{c}</p></div>'
                    for a, b, c in steps)
    S.append(slide("light", f"""
{eyebrow("Pipeline")}
<h2>One reproducible pipeline, from download to report</h2>
<div class="grid" style="grid-template-columns:repeat(5,1fr);gap:18px">{cards}</div>
<p style="margin-top:30px;max-width:1120px;font-size:23px">Each stage is a script, every setting lives in one YAML file, and each script accepts <code>--set key=value</code> overrides. An interrupted ablation resumes where it stopped, and the {N_TESTS} unit tests run the whole chain on synthetic data in seconds.</p>"""))

    # 14 --------------------------------------------------------------- RQ1 answer
    keep = {("none", "otsu"), ("none", "0.01"), ("none", "0.015"), ("none", "0.03"),
            ("median 3", "0.015"), ("median 5", "0.015"), ("gaussian 1", "0.015")}
    q1_rows = "".join(
        f'<tr{" class=hit" if row["chosen_on_val"] == "yes" else ""}><td class="m">{row["denoise"]}</td><td>{row["threshold"]}</td>'
        f'<td class="n">{row["test_precision"]}</td><td class="n">{row["test_recall"]}</td>'
        f'<td class="n">{row["test_f1"]}</td><td class="n">{int(row["test_fp"]):,}</td></tr>'
        for row in cls if (row["denoise"], row["threshold"]) in keep)
    S.append(slide("light", f"""
{eyebrow("RQ1 · Classical image processing")}
<h2>Works on a clean sea, collapses on the benchmark</h2>
<div style="display:grid;grid-template-columns:1.02fr .98fr;gap:34px;align-items:start">
<div class="tbl"><table class="tight"><tr><th>Filter</th><th>FDI thr.</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">Debris F1</th><th class="n">False pos.</th></tr>{q1_rows}</table></div>
<div><div class="grid g2" style="gap:16px">
<div class="stat"><div class="big">0.96</div><span>debris F1 on the clean filament (26 TP, 2 FP, 0 misses)</span></div>
<div class="stat"><div class="big">0.006</div><span>debris F1 on the full test split, threshold chosen on validation</span></div></div>
<p class="mini" style="margin-top:16px">At FDI &gt; {chosen["threshold"]} the pipeline finds {float(chosen["test_recall"]) * 100:.0f} % of debris but flags {int(chosen["test_fp"]):,} non-debris pixels. 69,812 of those are sediment-laden water, whose test-wide median FDI (0.056) is more than twice the debris median (0.025).</p>
<p style="margin-top:16px">{stamp("yes", "Answered")} <span class="mini">Classical processing works where its assumption holds, a dark uniform sea with bright objects, and fails where muddy water is brighter than the debris.</span></p></div></div>"""))

    # 15 --------------------------------------------------------------- RQ2 table
    rows = ""
    for m, name in MODELS:
        for t in ORDER:
            t_ = r[(m, t)]["test"]
            v = t_["f1/Marine Debris"]
            cell = f'<span class="best">{f3(v)} best</span>' if m == "rf" and abs(v - best) < 1e-12 else f3(v)
            sd = f"{seeds[t][0]:.3f} ± {seeds[t][1]:.3f}" if m == "rf" else "single run"
            rows += (f'<tr><td class="m">{name}</td><td>{LABEL[t]}</td><td class="n">{cell}</td><td class="n">{sd}</td>'
                     f'<td class="n">{f3(t_["iou/Marine Debris"])}</td><td class="n">{f3(t_["mean_iou_present"])}</td></tr>')
    S.append(slide("light", f"""
{eyebrow("RQ2 · Feature ablation")}
<h2>Yes: the indices do the work</h2>
<div class="tbl"><table class="tight"><tr><th>Model</th><th>Features</th><th class="n">Debris F1 (seed 42)</th><th class="n">Mean ± sd, 4 seeds</th><th class="n">Debris IoU</th><th class="n">mIoU</th></tr>{rows}</table></div>
<p class="note" style="max-width:1240px">Ablation: one feature family added at a time. 288 labelled debris pixels. Every feature set beats bands alone, for both models. PCA adds nothing measurable (a rotation of the same bands, and trees can already combine bands); SAM adds about 0.025 for the forest, ~1.5 seed standard deviations. The U-Net curve is not monotonic, and with one run per set I do not claim its ordering means anything. <b>{stamp("yes", "Answered")}</b></p>"""))

    # 16 --------------------------------------------------------------- RQ2 bars
    bars = ""
    for m, name in MODELS:
        for t in ORDER:
            v = r[(m, t)]["test"]["f1/Marine Debris"]
            bars += (f'<div class="brow"><div class="bl"><b>{name}</b> · {LABEL[t]}</div>'
                     f'<div class="bt"><div class="fill {"rf" if m == "rf" else "un"}" style="width:{v * 100:.1f}%" data-w="{v:.4f}"></div></div>'
                     f'<div class="bv" data-count="{v:.3f}">{f3(v)}</div></div>')
    S.append(slide("light", f"""
{eyebrow("RQ2 · The gain in one picture")}
<h2>Indices lift debris F1; the forest leads</h2>
<div class="bars">{bars}</div>
<p class="note">Debris F1 on the MARIDA test split. Random Forest over four seeds: bands {seeds["bands"][0]:.3f} ± {seeds["bands"][1]:.3f} → all features {seeds["bands+indices+pca+sam"][0]:.3f} ± {seeds["bands+indices+pca+sam"][1]:.3f}. U-Net: one run per feature set.</p>"""))

    # 17 --------------------------------------------------------------- RQ3
    pp = {(row["opening"], row["min_area"]): row for row in md_table("postprocess")}
    pf = {row["prefilter"]: row for row in md_table("prefilter")}
    S.append(slide("light", f"""
{eyebrow("RQ3 · Parameter sensitivity")}
<h2>Every smoothing step costs debris pixels</h2>
<div class="pol"><img class="fig" style="max-height:285px" src="{img}params.webp" alt="Three parameter sweeps"></div>
<div class="grid g3" style="margin-top:16px"><div class="card"><p class="mini"><b>a) FDI threshold × filter.</b> Precision never passes 0.004; filtering only lowers recall.</p></div>
<div class="card"><p class="mini"><b>b) Morphology on RF output.</b> Keeping blobs ≥ 2 px: F1 {pp[("0", "2")]["f1"]}; a 3×3 opening (erode, then grow) leaves {pp[("3", "1")]["f1"]}: debris is 1–2 px wide.</p></div>
<div class="card"><p class="mini"><b>c) Pre-filter before the RF.</b> Debris F1 {pf["none"]["test_debris_f1"]} unfiltered, {pf["median 3"]["test_debris_f1"]} after median 3, {pf["median 5"]["test_debris_f1"]} after median 5.</p></div></div>
<p style="margin-top:14px">{stamp("yes", "Answered")} <span class="mini">Steps that add spectral information help. Every step that smooths or simplifies spatially makes it worse: the objects are the size of the noise.</span></p>"""))

    # 18 --------------------------------------------------------------- RQ4 table
    rows = ""
    for m, name in MODELS:
        for t in ORDER:
            a, w = r[(m, t)]["test"], r[(m, t)]["test_wafrica"]
            rows += (f'<tr><td class="m">{name}</td><td>{LABEL[t]}</td><td class="n">{f3(a["mean_iou_present"])}</td><td class="n">{f3(w["mean_iou_present"])}</td>'
                     f'<td class="n">{w["mean_iou_present"] - a["mean_iou_present"]:+.3f}</td><td class="n">{f3(w["overall_accuracy"])}</td>'
                     f'<td class="n">{w["debris_false_alarm_pixels"]} / {w["non_debris_pixels"]:,}</td></tr>')
    S.append(slide("light", f"""
{eyebrow("RQ4 · The unseen coast")}
<h2>The false-alarm behaviour transfers, the water classification does not</h2>
<div class="tbl"><table class="tight"><tr><th>Model</th><th>Features</th><th class="n">MARIDA mIoU</th><th class="n">W. Africa mIoU</th><th class="n">Gap</th><th class="n">W. Africa pixel acc.</th><th class="n">Debris false alarms</th></tr>{rows}</table></div>
<p class="note" style="max-width:1240px">No model invents debris on clean West African water (worst: 14 pixels of 158,468), but mIoU drops by 0.19–0.38 and pixel accuracy is 0.18–0.49 (the share of labelled pixels classified correctly): labelled water is read as Ship or Clouds. The set has no labelled debris, so debris F1 and the debris gap cannot be computed. <b>{stamp("part", "Partial answer")}</b></p>"""))

    # 19 --------------------------------------------------------------- RQ4 examples
    S.append(slide("light", f"""
{eyebrow("RQ4 · What it looks like")}
<h2>On plain water the models see ships and clouds</h2>
<div class="pol"><img class="fig" style="max-height:430px" src="{img}wafrica_examples.webp" alt="West African patches with hand labels and predictions"></div>
<p class="cap">The two Accra patches with the most labelled pixels. Top: clean water, mostly right (the U-Net paints part of it turbid). Bottom: brown turbid (muddy) water, labelled Turbid Water, read as Ship by the Random Forest and mostly Ship by the U-Net. Predictions are shown on labelled pixels only; land and surf are not scored.</p>"""))

    # 20 --------------------------------------------------------------- RQ4 confusion
    S.append(slide("light", f"""
{eyebrow("RQ4 · Where the errors go")}
<h2>Every turbid-water pixel becomes Ship</h2>
<div class="pol"><img class="fig" style="max-height:420px" src="{img}wafrica_confusion.webp" alt="West African confusion matrices"></div>
<p class="cap">Share of each labelled class assigned to each predicted class (all-features models). Turbid Water (n = 36,000 labelled pixels) goes 100 % to Ship in the Random Forest and 87 % in the U-Net; no row sends pixels to Marine Debris. Caveat: 12 patches, one annotator, and the Turbid Water label comes from a single scene.</p>"""))

    # 21 --------------------------------------------------------------- failure analysis
    why = [("missed", "Thin filament: mixed pixels look like organic matter"),
           ("false", "Edge of a bright plume (FDI {:.2f})".format(fails["false"]["median_fdi_by_class"]["Sediment-Laden Water"])),
           ("classical", "Sediment FDI is above the threshold"),
           ("ship", "Brown coastal water never seen in training"),
           ("clouds", "Hazy water in the Harmattan season (dry, dusty months), out of distribution")]
    counts = {"missed": f'{fails["missed"]["confusions"].get("Marine Debris -> Natural Organic Material", 0)} debris px → organic',
              "false": f'{fails["false"]["confusions"]["Sediment-Laden Water -> Marine Debris"]} px → debris',
              "classical": f'{fails["classical"]["rule_count"]:,} of {fails["classical"]["labelled_pixels"]:,} px',
              "ship": f'{fails["ship"]["rule_count"]:,} px → Ship',
              "clouds": f'{fails["clouds"]["rule_count"]:,} px → Clouds'}
    cells = "".join(f'<div><b style="font-size:19px">{counts[k]}</b><p style="font-size:17px;line-height:1.3;margin-top:4px">{t}</p></div>' for k, t in why)
    S.append(slide("light", f"""
{eyebrow("Failure analysis")}
<h2>Five cases where the method fails</h2>
<div class="pol"><img class="fig" style="max-height:360px" src="{img}failure_cases_wide.webp" alt="Five failure cases"></div>
<div class="grid" style="grid-template-columns:repeat(5,1fr);gap:22px;margin-top:14px;padding:0 30px">{cells}</div>
<p class="note">Picked by fixed rules (most errors of each kind), not by hand. Arrows read: labelled pixels → what the model called them. Two causes: debris thinner than a pixel, and water that is bright or brown in ways the training set never showed.</p>"""))

    # 22 --------------------------------------------------------------- scoreboard
    rf_b, rf_a = r[("rf", "bands")]["test"]["f1/Marine Debris"], r[("rf", ORDER[-1])]["test"]["f1/Marine Debris"]
    un_b, un_a = r[("unet", "bands")]["test"]["f1/Marine Debris"], r[("unet", ORDER[-1])]["test"]["f1/Marine Debris"]
    gaps = [r[(m, t)]["test_wafrica"]["mean_iou_present"] - r[(m, t)]["test"]["mean_iou_present"]
            for m, _ in MODELS for t in ORDER]
    verdicts = [
        ("1", "c1", "RQ1", "yes", "Answered",
         f"Classical processing alone finds debris on a clean sea (F1 0.96) but collapses on the benchmark (F1 {chosen['test_f1']}): sediment is brighter than debris in the NIR."),
        ("2", "c2", "RQ2", "yes", "Answered on MARIDA",
         f"Indices lift debris F1 {rf_b:.2f} → {rf_a:.2f} (forest) and {un_b:.2f} → {un_a:.2f} (U-Net). PCA: nothing measurable. SAM: marginal (~1.5 seed sd)."),
        ("3", "c3", "RQ3", "yes", "Answered",
         f"All spatial smoothing lowers debris F1: median 3 pre-filter {pf['median 3']['test_debris_f1']} vs {pf['none']['test_debris_f1']} unfiltered; a 3×3 opening leaves {pp[('3', '1')]['f1']}."),
        ("4", "c4", "RQ4", "part", "Partial",
         f"No false debris transfers (0–14 px of 158k), but mIoU drops {min(gaps):+.2f} to {max(gaps):+.2f} and water is read as Ship/Clouds. Debris recall transfer is untested: no debris is labelled."),
    ]
    vcards = "".join(f'<div class="rq {c}"><div style="display:flex;justify-content:space-between;align-items:center"><div class="rqnum">{n}</div>{stamp(k, s)}</div><h3>{tag}</h3><p>{txt}</p></div>'
                     for n, c, tag, k, s, txt in verdicts)
    S.append(slide("blue", f"""
{eyebrow("Scoreboard")}
<h2>Four questions, four honest verdicts</h2>
<div class="grid g2">{vcards}</div>"""))

    # 23 --------------------------------------------------------------- demo
    S.append(slide("dark accent", f"""
{eyebrow("Live demo")}
<h2>Change a knob, watch an answer</h2>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:56px">
<div><a href="{demo}" style="display:block;font-size:30px;color:#fffdf7;font-weight:600;margin-bottom:16px;text-decoration:none;border-bottom:2px solid #f47a4d;width:max-content">marida.utachi.website/demo →</a>
<ul><li style="color:#d8e2ea">Pick a sample patch or upload any 11-band GeoTIFF</li>
<li style="color:#d8e2ea">Four preset buttons, one per research question</li>
<li style="color:#d8e2ea">Every slider re-runs the six classical steps instantly</li>
<li style="color:#d8e2ea">The U-Net runs in the browser (ONNX) and agrees with PyTorch on 100 % of pixels</li></ul>
<p style="font-size:20px;margin-top:10px">Or from the terminal, on a fresh Sentinel-2 scene:</p>
<p style="font-family:Menlo,monospace;font-size:16px;background:#1a2c42;padding:16px 18px;line-height:1.55;color:#fff;border-radius:4px">python scripts/demo.py \\<br>&nbsp;&nbsp;--lat 14.66 --lon -17.42 --snap-to-coast \\<br>&nbsp;&nbsp;--denoise median --size 3 \\<br>&nbsp;&nbsp;--fdi-threshold otsu --min-area 2</p></div>
<div><table class="tight" style="color:#d8e2ea"><tr><th style="color:#9fb2c2">Demo preset</th><th style="color:#9fb2c2">What to watch</th></tr>
<tr><td class="m" style="color:#ffe27a">RQ1 · Sediment plume</td><td>Otsu flags the whole plume as debris; the Random Forest does not.</td></tr>
<tr><td class="m" style="color:#ffe27a">RQ2 · Debris filament</td><td>The U-Net recovers more of the filament than the FDI threshold on the same patch.</td></tr>
<tr><td class="m" style="color:#ffe27a">RQ3 · Median 5</td><td>On the debris lines, fixed 0.015 + median 5 erases all 27 labelled debris pixels.</td></tr>
<tr><td class="m" style="color:#ffe27a">RQ4 · Accra</td><td>36,000 turbid-water pixels become Ship: the domain shift, live.</td></tr></table>
<p class="note" style="color:#9fb2c2">The demo answers the questions qualitatively; the ablation slides are the quantitative answer. A check script compares the browser and Python pipelines on eight patches.</p></div></div>"""))

    # 24 --------------------------------------------------------------- conclusions
    S.append(slide("blue", f"""
{eyebrow("Conclusions")}
<h2>What I can and cannot claim</h2>
<div class="grid g2"><div><div class="k" style="color:#2f6690">Supported</div><ul class="yes">
<li>On MARIDA, indices lift debris F1 from {rf_b:.2f} to {rf_a:.2f} (forest) and {un_b:.2f} to {un_a:.2f} (U-Net).</li>
<li>With the same features, the simpler Random Forest beat the U-Net at every feature set.</li>
<li>No model invents debris on clean West African water: 0–14 of 158,468 pixels.</li>
<li>Classical FDI thresholding finds debris on clean sea but cannot separate it from sediment (test F1 below 0.01).</li></ul></div>
<div><div class="k" style="color:#c0392b">Not shown</div><ul class="no">
<li>RQ4 for debris: the coastal set has no labelled debris, so recall transfer cannot be measured.</li>
<li>U-Net feature ordering: one seed per set, 288 test debris pixels.</li>
<li>Why West African water is misread (Ship, Clouds) is not isolated; the set is small and single-annotator.</li>
<li>Next: label real debris events in new regions, and teach the models what dry-season water looks like.</li></ul></div></div>"""))

    # 25 --------------------------------------------------------------- thanks
    S.append(slide("dark accent", f"""
{eyebrow("Thank you")}
<h1>Questions? <span style="font-size:44px">🌊</span></h1>
<p>Code: github.com/utachicodes/cs4814-marida-marine-debris</p>
<p class="note" style="color:#9fb2c2;max-width:1000px;margin-top:20px">Data: Kikaki K, Kakogeorgiou I, Mikeli P, Raitsos DE, Karantzalos K (2022). MARIDA: A benchmark for Marine Debris detection from Sentinel-2 remote sensing data. PLoS ONE 17(1): e0262247.</p>
{waves("#7fa8c9")}"""))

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
