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
    "SI": "Index for plastic: mixes blue, green and red light in a way made for plastic.",
    "NRD": "Normalised Red Difference: NIR minus red, without dividing.",
    "NDMI": "Normalised Difference Moisture Index, (NIR - SWIR) / (NIR + SWIR).",
    "BSI": "Bare Soil Index: picks out bright soil and mud, against water and plants.",
    "Otsu": "An automatic cut-off: it finds the value that best splits the histogram into two groups.",
    "PCA": "Principal Component Analysis: three summary channels that capture the main patterns in the bands.",
    "SAM": "Spectral Angle Mapper: compares the shape of a pixel's spectrum with each class average. Brightness is ignored.",
    "morphology": "Shape clean-up on a mask: shrink, grow, and delete small specks.",
    "opening": "Shrink, then grow back. Anything thinner than the filter disappears.",
    "eroded": "Shrunk: the outer edge of the mask is taken away.",
    "U-Net": "A deep learning model for images. It sees each pixel and the area around it.",
    "Random Forest": "Many decision trees voting together. Each pixel is judged on its own.",
    "class-weighted": "Rare classes count more, so the model cannot win by ignoring them.",
    "cross-entropy": "The usual training loss: it punishes the model when it gives the true class a low score.",
    "ablation": "Add or remove one thing at a time, and see how the score changes.",
    "seeds": "Random starting points. Running with several seeds shows how much of a score is luck.",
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
.minibar{display:inline-block;min-width:62px;padding:1px 6px;border-radius:3px;background:linear-gradient(90deg,#cfe0f1 var(--w),transparent var(--w))}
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
    demo = "demo/" if img == "img/" else "https://github.com/utachicodes/cs4814-marida-marine-debris/tree/main/presentation/web/demo"
    S = []

    # 1 ---------------------------------------------------------------- title
    S.append(slide("dark accent", f"""
{eyebrow("CS 4814 · Final project")}
<h1 style="max-width:1060px">Spectral-index-guided segmentation of <span class="hl">floating marine debris</span></h1>
<p style="max-width:900px;font-size:26px">Can hand-made spectral features help a model find debris in Sentinel-2 images? Do they still help on a coast the model has never seen?</p>
<p style="margin-top:28px;font-size:22px"><b style="color:#fffdf7">Abdoullah Ndao</b> &nbsp;·&nbsp; MARIDA benchmark &nbsp;·&nbsp; West African coast test set</p>
<div style="position:absolute;right:100px;top:84px;font-size:70px;transform:rotate(10deg)">🛰️</div>
<div style="position:absolute;right:220px;top:170px">{spark("#ffe27a", 30)}</div>
{waves("#7fa8c9")}"""))

    # 2 ---------------------------------------------------------------- problem + spectra
    S.append(slide("light", f"""
{eyebrow("The problem")}
<h2>Floating debris is <span class="hl">tiny, rare and easy to confuse</span></h2>
<div style="display:grid;grid-template-columns:700px 1fr;gap:40px;align-items:center">
<div><div class="pol"><img class="fig" style="max-height:360px" src="{img}spectra.webp" alt="Mean spectra of debris and look-alike classes"></div>
<p class="cap" style="margin-top:10px">Average spectrum of each class (training data). Debris is dim: below 0.065 in visible light, with a small bump near 842 nm. Seaweed jumps at the red edge; water never does.</p></div>
<ul><li><b>Smaller than a pixel.</b> The sharpest images have 10-metre pixels. Debris fills only part of one, so it mixes with water.</li>
<li><b>Rarely labelled.</b> Only 288 test pixels are debris, against 190,000 of other classes. A lazy model just predicts water.</li>
<li><b>Look-alikes.</b> Foam, ships and muddy water are also bright, and 2–4× brighter than debris. Brightness alone is not enough.</li></ul></div>
<div class="bubble" style="margin-top:26px;max-width:1180px"><p><b>A spectral index</b> is a simple recipe: mix a few bands into one number so one kind of surface stands out. NDVI compares near-infrared with red. Plants score high, water does not. So: image processing first, learning second.</p></div>"""))

    # 4 ---------------------------------------------------------------- research questions
    RQS = [
        ("1", "c1", "RQ1 · Image processing", "How far do hand-built steps get, before any learning?",
         "Water mask, FDI, cut-off — tested on the full test set and one clean debris line."),
        ("2", "c2", "RQ2 · Features", "Do spectral features (indices, PCA, SAM) improve the models?",
         "Two models, four feature sets. I repeat the forest four times with different random seeds."),
        ("3", "c3", "RQ3 · Sensitivity", "How much do filter, threshold and shape settings matter?",
         "I change one setting at a time, and check the score each time."),
        ("4", "c4", "RQ4 · Transfer", "Do the gains survive on a coast the models have never seen?",
         "A new test set: 12 West African patches, labelled by hand."),
    ]
    rq_cards = "".join(f'<div class="rq {c}"><div class="rqnum">{n}</div><h3><b>{tag.split(" · ")[0]}</b> · {tag.split(" · ")[1]}: {q}</h3><p>{how}</p></div>'
                       for n, c, tag, q, how in RQS)
    S.append(slide("blue", f"""
{eyebrow("Research questions · Data")}
<h2 style="margin-bottom:8px">Four questions, two datasets</h2>
<div class="grid g2" style="gap:16px">{rq_cards}</div>
<div style="display:flex;gap:14px;margin-top:10px">
<div class="tile" style="flex:1">MARIDA benchmark<span>1,381 patches · 256² · 11 bands · only labelled pixels count · 288 debris test pixels</span></div>
<div class="tile" style="flex:1">West Africa (new)<span>12 patches, Dakar→Lagos · 158,468 labelled pixels · no debris labelled</span></div></div>
<p class="note" style="margin-top:6px">Before I ran anything, I expected indices to help, and the gain to shrink in West Africa. I also thought smoothing would help. It did not. West Africa can test false alarms, not debris finding.</p>"""))

    # (MARIDA and West Africa data details merged into the slide above)

    # 7 ---------------------------------------------------------------- classical pipeline
    cls = md_table("classical")
    chosen = next(row for row in cls if row["chosen_on_val"] == "yes")
    fails = failures()
    sed = fails["classical"]
    S.append(slide("light", f"""
{eyebrow("Step 0 · Image processing first")}
<h2>Six classical steps, before any model</h2>
<div style="display:grid;grid-template-columns:1fr 380px;gap:34px;align-items:center">
<div class="pol"><img class="fig" style="max-height:440px" src="{img}demo_filament.webp" alt="Each image-processing step on a debris filament"></div>
<ol class="steps"><li><b>Make the image clear</b>: stretch the brightness range</li>
<li><b>Clean a little</b>: median or Gaussian filter</li>
<li><b>Find the water</b>: NDWI above 0, holes filled, edges shrunk</li>
<li><b>Score each pixel</b>: FDI, the floating debris index</li>
<li><b>Pick a cut-off</b>: Otsu, using water pixels only</li>
<li><b>Clean the shape</b>: remove tiny specks</li></ol></div>
<p class="note">This is one clean debris line at sea; each image shows the same patch after one more step. Otsu chooses 0.0257 and keeps 115 pixels; the U-Net finds 142. <b>But:</b> on muddy river water the same cut fails — median FDI {sed["median_fdi_by_class"]["Sediment-Laden Water"]:.3f} on a plume, above most debris. On the full test set the best fixed cut reaches F1 {chosen["test_f1"]} with {int(chosen["test_fp"]):,} false positives. The Random Forest marks 0 of those plume pixels as debris. That is why we move on to learning models.</p>"""))

    # 9 ---------------------------------------------------------------- features
    S.append(slide("light", f"""
{eyebrow("Method · Features and models")}
<h2>Four feature families, two models</h2>
<p style="max-width:1240px;font-size:22px;margin-bottom:16px">An <b>index</b> mixes bands into one number. That number makes one kind of surface stand out. NDVI mixes near-infrared and red. Dividing by the sum removes effects of sun angle and haze. FDI works differently: it compares near-infrared with a red-edge baseline, because floating material lifts the near-infrared.</p>
<div class="tbl"><table>
<tr><th>Family</th><th>Channels</th><th>What it captures</th></tr>
<tr><td class="m">Bands</td><td>11</td><td>The 11 raw bands, from 440 to 2200 nm</td></tr>
<tr><td class="m">Indices</td><td>8</td><td>8 recipes (NDVI, FDI, NDWI and more). They highlight floating material and water</td></tr>
<tr><td class="m">PCA</td><td>3</td><td>3 summary channels from the training data</td></tr>
<tr><td class="m">SAM</td><td>11, one per class</td><td>Each channel compares a pixel with one class</td></tr></table></div>
<div class="grid g2" style="margin-top:18px"><div class="card"><h3 style="font-size:23px">🌳 Random Forest</h3><p style="font-size:19px">Labels each pixel on its own. 150 trees. Rare classes count more. Up to 200,000 training pixels.</p></div>
<div class="card"><h3 style="font-size:23px">🧠 U-Net</h3><p style="font-size:19px">Sees each pixel and the area around it. About 7.8M parameters, 30 training rounds. Unlabelled pixels ignored.</p></div></div>
<p class="note">Both models get the same inputs, so we compare features, not setup. All statistics come from training data only.</p>"""))

    # 11 --------------------------------------------------------------- metrics + rigour
    step_tiles = "".join(f'<div class="tile" style="font-size:18px;padding:7px 12px">{s}</div>'
                        for s in ["01 · Download", "02 · Prepare", "03 · Train", "04 · Evaluate", "05 · Report"])
    S.append(slide("light", f"""
{eyebrow("Method · Scores and rigour")}
<h2>What counts as success — and staying honest</h2>
<div class="grid g2"><div class="card"><h3>Debris F1</h3><p>Our main score for debris. Only labelled pixels count.</p></div>
<div class="card"><h3>Mean IoU</h3><p>For each class: how much the prediction overlaps the truth, averaged.</p></div>
<div class="card"><h3>Debris false alarms</h3><p>Non-debris pixels wrongly called debris. Crying debris everywhere is useless.</p></div>
<div class="card"><h3>Gain over bands</h3><p>How much the debris score rises when we add engineered features.</p></div></div>
<div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:20px;align-items:center">{step_tiles}</div>
<p class="mini" style="margin-top:14px">Statistics come from training data only, and each patch stays in its split — an early bug could leak West African patches into training, and a test now catches that. One script runs the whole pipeline. {stamp("yes", f"{N_TESTS} tests pass")} <span class="mini">Tests use tiny fake images; no dataset or GPU needed.</span></p>"""))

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
<p class="mini" style="margin-top:16px">At FDI &gt; {chosen["threshold"]}, it finds {float(chosen["test_recall"]) * 100:.0f}% of the debris. But it also flags {int(chosen["test_fp"]):,} wrong pixels. Of those, 69,812 are muddy water. Muddy water has a higher FDI (0.056) than debris itself (0.025).</p>
<p style="margin-top:16px">{stamp("yes", "Answered")} <span class="mini">This works on a clean, dark sea. It fails when muddy water is brighter than debris.</span></p></div></div>"""))

    # 15 --------------------------------------------------------------- RQ2 table
    rows = ""
    for m, name in MODELS:
        for t in ORDER:
            t_ = r[(m, t)]["test"]
            v = t_["f1/Marine Debris"]
            cell = f'<span class="best">{f3(v)} best</span>' if m == "rf" and abs(v - best) < 1e-12 else f3(v)
            sd = f"{seeds[t][0]:.3f} ± {seeds[t][1]:.3f}" if m == "rf" else "single run"
            rows += (f'<tr><td class="m">{name}</td><td>{LABEL[t]}</td>'
                     f'<td class="n"><span class="minibar" style="--w:{v * 100:.1f}%">{cell}</span></td><td class="n">{sd}</td>'
                     f'<td class="n">{f3(t_["iou/Marine Debris"])}</td><td class="n">{f3(t_["mean_iou_present"])}</td></tr>')
    S.append(slide("light", f"""
{eyebrow("RQ2 · Feature ablation")}
<h2>Yes: the indices do the work</h2>
<div class="tbl"><table class="tight"><tr><th>Model</th><th>Features</th><th class="n">Debris F1 (seed 42)</th><th class="n">Mean ± sd, 4 seeds</th><th class="n">Debris IoU</th><th class="n">mIoU</th></tr>{rows}</table></div>
<p class="note" style="max-width:1240px">The shading shows the same F1 as a bar. Each row adds one feature family. There are only 288 labelled debris pixels. Every feature set beats raw bands, for both models. PCA adds nothing: it only rearranges the same bands. SAM adds about 0.025 for the forest. The U-Net was run once per feature set, so I do not trust its order. <b>{stamp("yes", "Answered")}</b></p>"""))

    # (RQ2 bars merged into the F1 column of the table above)

    # 17 --------------------------------------------------------------- RQ3
    pp = {(row["opening"], row["min_area"]): row for row in md_table("postprocess")}
    pf = {row["prefilter"]: row for row in md_table("prefilter")}
    S.append(slide("light", f"""
{eyebrow("RQ3 · Parameter sensitivity")}
<h2>Every smoothing step costs debris pixels</h2>
<div class="pol"><img class="fig" style="max-height:285px" src="{img}params.webp" alt="Three parameter sweeps"></div>
<div class="grid g3" style="margin-top:16px"><div class="card"><p class="mini"><b>a) FDI threshold × filter.</b> Precision never passes 0.004; filtering only lowers recall.</p></div>
<div class="card"><p class="mini"><b>b) Shape clean-up after the forest.</b> Keep blobs of 2+ pixels: F1 {pp[("0", "2")]["f1"]}. A 3×3 opening leaves {pp[("3", "1")]["f1"]}. Debris is only 1–2 pixels wide.</p></div>
<div class="card"><p class="mini"><b>c) Filter before the forest.</b> Debris F1: {pf["none"]["test_debris_f1"]} with no filter, {pf["median 3"]["test_debris_f1"]} after median 3, {pf["median 5"]["test_debris_f1"]} after median 5.</p></div></div>
<p style="margin-top:14px">{stamp("yes", "Answered")} <span class="mini">Steps that add colour information help. Steps that smooth the image hurt. The debris is as small as the noise.</span></p>"""))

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
<h2 style="margin-bottom:8px">False alarms transfer. Water classes do not.</h2>
<div class="tbl"><table class="tight" style="font-size:19px"><tr><th>Model</th><th>Features</th><th class="n">MARIDA mIoU</th><th class="n">W. Africa mIoU</th><th class="n">Gap</th><th class="n">W. Africa pixel acc.</th><th class="n">Debris false alarms</th></tr>{rows}</table></div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:30px;margin-top:4px;align-items:start">
<div><div class="pol"><img class="fig" style="max-height:128px" src="{img}wafrica_confusion.webp" alt="West African confusion matrices"></div>
<p class="cap" style="margin-top:6px">Rows = truth, columns = model. Turbid Water (36,000 px) → Ship: 100% forest, 87% U-Net.</p></div>
<div><p class="mini">No model invents debris on clean West African water (worst: 14 of 158,468 px). But mIoU falls 0.19–0.38, and water is read as Ship or Clouds. On Accra: clean water mostly right; brown turbid water becomes Ship. Caveat: 12 patches, one labeller, no debris labelled — debris finding untested. {stamp("part", "Partial answer")}</p></div></div>"""))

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
<p class="note">Examples were picked by fixed rules, not by hand. Arrows mean: true label → model prediction. Two causes: debris thinner than one pixel, and water the model has never seen.</p>"""))

    # 22 --------------------------------------------------------------- scoreboard
    rf_b, rf_a = r[("rf", "bands")]["test"]["f1/Marine Debris"], r[("rf", ORDER[-1])]["test"]["f1/Marine Debris"]
    un_b, un_a = r[("unet", "bands")]["test"]["f1/Marine Debris"], r[("unet", ORDER[-1])]["test"]["f1/Marine Debris"]
    gaps = [r[(m, t)]["test_wafrica"]["mean_iou_present"] - r[(m, t)]["test"]["mean_iou_present"]
            for m, _ in MODELS for t in ORDER]
    verdicts = [
        ("1", "c1", "RQ1", "yes", "Answered",
         f"Hand-built steps work on a clean sea (F1 0.96). On the full test set they fail (F1 {chosen['test_f1']}). Muddy water is brighter than debris."),
        ("2", "c2", "RQ2", "yes", "Answered on MARIDA",
         f"Indices raise the debris score a lot: forest {rf_b:.2f} → {rf_a:.2f}, U-Net {un_b:.2f} → {un_a:.2f}. PCA adds nothing. SAM adds a little."),
        ("3", "c3", "RQ3", "yes", "Answered",
         f"Smoothing always lowers the score. Median 3: {pf['median 3']['test_debris_f1']} instead of {pf['none']['test_debris_f1']}. A 3×3 opening leaves {pp[('3', '1')]['f1']}."),
        ("4", "c4", "RQ4", "part", "Partial",
         f"Almost no false debris on new water (0–14 of 158,468 pixels). But the overall score drops ({min(gaps):+.2f} to {max(gaps):+.2f}), and water is read as Ship or Clouds. Debris finding on new water is untested: no debris is labelled there."),
    ]
    vrows = "".join(f'<p class="mini" style="margin-bottom:5px">{stamp(k, s)} <b>{tag}:</b> {txt}</p>'
                    for n, c, tag, k, s, txt in verdicts)

    # 23 --------------------------------------------------------------- demo
    S.append(slide("dark accent", f"""
{eyebrow("Live demo")}
<h2>Change a knob, watch an answer</h2>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:56px">
<div><a href="{demo}" style="display:block;font-size:30px;color:#fffdf7;font-weight:600;margin-bottom:16px;text-decoration:none;border-bottom:2px solid #f47a4d;width:max-content">Live demo →</a>
<ul><li style="color:#d8e2ea">Pick a sample image, or upload your own 11-band image</li>
<li style="color:#d8e2ea">Four buttons, one for each research question</li>
<li style="color:#d8e2ea">Every slider re-runs the six steps at once</li>
<li style="color:#d8e2ea">The U-Net runs in your browser. It matches the Python version on every pixel</li></ul>
<p style="font-size:20px;margin-top:10px">Or run it in a terminal on a new Sentinel-2 scene:</p>
<p style="font-family:Menlo,monospace;font-size:16px;background:#1a2c42;padding:16px 18px;line-height:1.55;color:#fff;border-radius:4px">python scripts/demo.py \\<br>&nbsp;&nbsp;--lat 14.66 --lon -17.42 --snap-to-coast \\<br>&nbsp;&nbsp;--denoise median --size 3 \\<br>&nbsp;&nbsp;--fdi-threshold otsu --min-area 2</p></div>
<div><table class="tight" style="color:#d8e2ea"><tr><th style="color:#9fb2c2">Demo preset</th><th style="color:#9fb2c2">What to watch</th></tr>
<tr><td class="m" style="color:#ffe27a">RQ1 · Muddy plume</td><td>Otsu calls the whole plume debris. The forest does not.</td></tr>
<tr><td class="m" style="color:#ffe27a">RQ2 · Debris line</td><td>On the same image, the U-Net finds more of the debris line than the FDI cut.</td></tr>
<tr><td class="m" style="color:#ffe27a">RQ3 · Median 5</td><td>A median filter of 5 erases all 27 labelled debris pixels.</td></tr>
<tr><td class="m" style="color:#ffe27a">RQ4 · Accra</td><td>36,000 muddy-water pixels become Ship. That is the new-coast problem, live.</td></tr></table>
<p class="note" style="color:#9fb2c2">The demo shows the ideas. The earlier slides give the numbers. A check script confirms the browser and Python versions agree on eight images.</p></div></div>"""))

    # 24 --------------------------------------------------------------- conclusions
    S.append(slide("blue", f"""
{eyebrow("Scoreboard · Conclusions")}
<h2>Four verdicts — what I can and cannot claim</h2>
<div style="margin-bottom:10px">{vrows}</div>
<div class="grid g2"><div><div class="k" style="color:#2f6690">Supported</div><ul class="yes">
<li>On MARIDA, indices raise the debris score: {rf_b:.2f} to {rf_a:.2f} for the forest, {un_b:.2f} to {un_a:.2f} for the U-Net.</li>
<li>With the same inputs, the simpler forest beat the U-Net every time.</li>
<li>No model invents debris on clean West African water: 0–14 of 158,468 pixels.</li>
<li>Simple FDI cuts work on a clean sea. They cannot tell debris from muddy water.</li></ul></div>
<div><div class="k" style="color:#c0392b">Not shown</div><ul class="no">
<li>Debris on a new coast: no labelled debris, so we cannot measure it.</li>
<li>U-Net ranking: only one run per feature set, and just 288 debris pixels.</li>
<li>Why exactly the new water is misread: not proven. The set is small, and labelled by one person.</li>
<li>Next: label real debris in new regions. Teach the models dry-season water.</li></ul></div></div>
<p style="margin-top:10px;font-size:22px"><b>Thank you — questions welcome.</b> <span class="mini">Code: github.com/utachicodes/cs4814-marida-marine-debris · Data: Kikaki et al. (2022), MARIDA, PLoS ONE 17(1): e0262247.</span></p>"""))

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
