#!/usr/bin/env python3
"""Build the animated web deck (presentation/web/index.html).

Reuses the slide content of build_deck.py, so the PDF and the website always
show the same numbers (read from outputs/ablation*/results.json), and adds
transitions, staggered reveals, count-up figures and an animated results chart.

    python presentation/src/build_web.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_deck as bd  # noqa: E402

ROOT = bd.ROOT


def chart_slide(r, seeds):
    """Animated horizontal bars: debris F1 on the MARIDA test split."""
    rows = ""
    for m, name in bd.MODELS:
        for t in bd.ORDER:
            v = r[(m, t)]["test"]["f1/Marine Debris"]
            cls = "fill rf" if m == "rf" else "fill un"
            rows += (f'<div class="brow rv"><div class="bl"><b>{name}</b> {bd.LABEL[t]}</div>'
                     f'<div class="bt"><div class="{cls}" data-w="{v:.4f}"></div></div>'
                     f'<div class="bv" data-count="{v:.3f}">0.000</div></div>')
    return bd.slide("light", f"""<div class="k">Results · Debris F1 on the MARIDA test split</div>
<h2>Indices lift debris F1; the Random Forest leads</h2>
<div class="chart">{rows}</div>
<p class="note">288 labelled debris pixels. Random Forest over four seeds: bands {seeds['bands'][0]:.3f} ± {seeds['bands'][1]:.3f}, all features {seeds['bands+indices+pca+sam'][0]:.3f} ± {seeds['bands+indices+pca+sam'][1]:.3f}. U-Net: one run per feature set.</p>""")


EXTRA_CSS = """
html,body{height:100%;background:#0f1d2d;overflow:hidden;transition:background .5s}
#stage{position:absolute;left:50%;top:50%;width:1440px;height:810px;transform-origin:0 0}
.s{position:absolute;inset:0;page-break-after:auto;opacity:0;visibility:hidden;transition:opacity .55s ease,transform .55s ease;transform:translateX(60px)}
.s.on{opacity:1;visibility:visible;transform:none}
.s.past{transform:translateX(-60px)}
.rv{opacity:0;transform:translateY(22px);transition:opacity .6s ease,transform .6s ease}
.on .rv{opacity:1;transform:none}
#prog{position:fixed;left:0;top:0;height:4px;background:#f47a4d;width:0;transition:width .4s;z-index:9}
#nav{position:fixed;right:18px;bottom:14px;color:#fff;background:#0f1d2dcc;padding:5px 8px 5px 14px;border-radius:22px;font:13px "Helvetica Neue",Arial,sans-serif;z-index:9;user-select:none}
#nav button{background:#ffffff22;border:0;color:#cfd8e3;width:34px;height:34px;border-radius:50%;font-size:16px;cursor:pointer;margin-left:6px}
#nav button:hover{background:#ffffff30}
.chart{display:grid;gap:13px}
.brow{display:grid;grid-template-columns:400px 1fr 90px;align-items:center;gap:18px;font-size:25px}
.bt{background:#e3e1da;height:34px;border-radius:3px;overflow:hidden}
.fill{height:100%;width:0;transition:width 1.3s cubic-bezier(.2,.8,.2,1)}
.fill.rf{background:#1f5fa8}.fill.un{background:#c4421a}
.bv{font-variant-numeric:tabular-nums;font-weight:700;text-align:right}
@media (prefers-reduced-motion:reduce){.s,.rv,.fill{transition:none!important}}
"""

JS = """
const slides=[...document.querySelectorAll('.s')],stage=document.getElementById('stage');
const REVEAL='.k,h1,h2,p,.card,.stat,.tile,li,tr,.brow,.big,img.fig';
let cur=-1;
slides.forEach(s=>{s.querySelectorAll(REVEAL).forEach((e,i)=>{if(!e.closest('.brow')||e.classList.contains('brow')){e.classList.add('rv');e.style.transitionDelay=(0.12+i*0.07)+'s'}})});
function fit(){const k=Math.min(innerWidth/1440,innerHeight/810);stage.style.transform=`scale(${k}) translate(-50%,-50%)`;stage.style.left='50%';stage.style.top='50%';
 stage.style.transformOrigin='0 0';stage.style.marginLeft=0;
 stage.style.transform=`translate(${(innerWidth-1440*k)/2}px,${(innerHeight-810*k)/2}px) scale(${k})`;stage.style.left=0;stage.style.top=0}
function count(el){const to=parseFloat(el.dataset.count),t0=performance.now();
 (function f(t){const p=Math.min(1,(t-t0)/1300),e=1-Math.pow(1-p,3);el.textContent=(to*e).toFixed(3);if(p<1)requestAnimationFrame(f)})(t0)}
function countBig(el){const raw=el.textContent;const m=raw.replace(/,/g,'').match(/^\\d+$/);if(!m)return;
 const to=+m[0],t0=performance.now();(function f(t){const p=Math.min(1,(t-t0)/1100),e=1-Math.pow(1-p,3);
 el.textContent=Math.round(to*e).toLocaleString('en-US');if(p<1)requestAnimationFrame(f)})(t0)}
function go(n){n=Math.max(0,Math.min(slides.length-1,n));if(n===cur)return;
 slides.forEach((s,i)=>{s.classList.toggle('on',i===n);s.classList.toggle('past',i<n)});
 document.body.style.background=getComputedStyle(slides[n]).backgroundColor;cur=n;history.replaceState(null,'','#'+(n+1));
 document.getElementById('prog').style.width=((n+1)/slides.length*100)+'%';
 document.getElementById('pos').textContent=(n+1)+' / '+slides.length;
 const s=slides[n];
 s.querySelectorAll('.fill').forEach(b=>{b.style.width='0';setTimeout(()=>b.style.width=(b.dataset.w*100)+'%',350)});
 s.querySelectorAll('[data-count]').forEach(el=>{el.textContent='0.000';setTimeout(()=>count(el),350)});
 s.querySelectorAll('.big').forEach(el=>{if(!el.dataset.v)el.dataset.v=el.textContent;el.textContent=el.dataset.v;setTimeout(()=>countBig(el),350)})}
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' ','Enter'].includes(e.key)){e.preventDefault();go(cur+1)}
 else if(['ArrowLeft','PageUp','Backspace'].includes(e.key)){e.preventDefault();go(cur-1)}
 else if(e.key==='Home')go(0);else if(e.key==='End')go(slides.length-1);
 else if(e.key==='f'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}});
addEventListener('click',e=>{if(e.target.closest('#nav,a'))return;go(e.clientX>innerWidth/3?cur+1:cur-1)});
let x0=null;addEventListener('touchstart',e=>x0=e.touches[0].clientX,{passive:true});
addEventListener('touchend',e=>{if(x0===null)return;const d=e.changedTouches[0].clientX-x0;if(Math.abs(d)>50)go(cur+(d<0?1:-1));x0=null});
document.getElementById('prev').onclick=()=>go(cur-1);document.getElementById('next').onclick=()=>go(cur+1);
addEventListener('resize',fit);fit();go((parseInt(location.hash.slice(1))||1)-1);
"""


def build():
    r = bd.load()
    seeds = bd.rf_seed_stats()
    html = bd.build(img="img/")
    sections = re.findall(r'<section class="s .*?</section>', html, flags=re.S)
    # Insert the animated chart before the ablation table slide.
    idx = next(i for i, s in enumerate(sections) if "Results · Feature ablation" in s)
    sections.insert(idx, chart_slide(r, seeds))
    css = bd.CSS.replace("@page{size:1440px 810px;margin:0}", "") + EXTRA_CSS
    return ("<!doctype html><html lang=en><meta charset=utf-8>"
            '<link rel=icon href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 32 32%27%3E%3Crect width=%2732%27 height=%2732%27 rx=%276%27 fill=%27%230f1d2d%27/%3E%3Ccircle cx=%2716%27 cy=%2716%27 r=%276%27 fill=%27%23f47a4d%27/%3E%3C/svg%3E">'
            '<meta name=viewport content="width=device-width,initial-scale=1">'
            "<title>Spectral-index-guided segmentation of floating marine debris</title>"
            '<meta name=description content="CS 4814 final project: do spectral indices improve floating marine debris segmentation on MARIDA, and do they transfer to the West African coast?">'
            f"<style>{css}</style><div id=prog></div><div id=stage>{''.join(sections)}</div>"
            '<div id=nav><span id=pos></span><button id=prev aria-label=Previous>‹</button>'
            '<button id=next aria-label=Next>›</button></div>'
            f"<script>{JS}</script></html>")


def main():
    out = ROOT / "presentation" / "web"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(build())
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
