#!/usr/bin/env python3
"""Build the animated web deck (presentation/web/index.html).

Reuses the slide content of build_deck.py, so the PDF and the website always
show the same numbers (read from outputs/ablation*/results.json), and adds
transitions, staggered reveals and count-up figures.

    python presentation/src/build_web.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_deck as bd  # noqa: E402

ROOT = bd.ROOT


EXTRA_CSS = """
html,body{height:100%;background:#16324c;overflow:hidden;transition:background .5s}
#stage{position:absolute;left:50%;top:50%;width:1440px;height:810px;transform-origin:0 0}
.s{position:absolute;inset:0;page-break-after:auto;opacity:0;visibility:hidden;transition:opacity .55s ease,transform .55s ease;transform:translateX(60px)}
.s.on{opacity:1;visibility:visible;transform:none}
.s.past{transform:translateX(-60px)}
.rv{opacity:0;transform:translateY(22px);transition:opacity .6s ease,transform .6s ease}
.on .rv{opacity:1;transform:none}
.fill{width:0;transition:width 1.3s cubic-bezier(.2,.8,.2,1)}
#prog{position:fixed;left:0;top:0;height:4px;background:#f47a4d;width:0;transition:width .4s;z-index:9}
#nav{position:fixed;right:18px;bottom:14px;color:#fff;background:#16324ccc;padding:5px 8px 5px 14px;border-radius:22px;font:13px "Helvetica Neue",Arial,sans-serif;z-index:9;user-select:none}
#nav button{background:#ffffff22;border:0;color:#cfd8e3;width:34px;height:34px;border-radius:50%;font-size:16px;cursor:pointer;margin-left:6px}
#nav button:hover{background:#ffffff30}
@media (prefers-reduced-motion:reduce){.s,.rv,.fill{transition:none!important}}
#tip{position:fixed;background:#111d2c;color:#fdf7e6;font-family:'Hand',sans-serif;font-size:20px;line-height:1.45;padding:12px 16px;border-radius:10px;box-shadow:0 8px 24px #0008;display:none;pointer-events:none;z-index:99;max-width:520px}
.tip{border-bottom:2px dotted currentColor;cursor:help}
"""

JS = """
const slides=[...document.querySelectorAll('.s')],stage=document.getElementById('stage');
const REVEAL='.k,h1,h2,p,.card,.stat,.tile,.rq,.bubble,.stamp,.pol,.tbl,li,tr,.brow,.big,img.fig';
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
const tip=document.createElement('div');tip.id='tip';document.body.appendChild(tip);
document.addEventListener('mouseover',e=>{
  const t=e.target.closest('.tip');if(!t)return;
  tip.textContent=t.dataset.tip;tip.style.display='block';
  const r=t.getBoundingClientRect(),tw=tip.offsetWidth,th=tip.offsetHeight;
  let x=r.left+r.width/2-tw/2;x=Math.max(12,Math.min(x,innerWidth-tw-12));
  let y=r.top-th-10;if(y<8)y=r.bottom+10;
  tip.style.left=x+'px';tip.style.top=y+'px';
});
document.addEventListener('mouseout',e=>{if(e.target.closest('.tip'))tip.style.display='none'});
"""


def build():
    html = bd.build(img="img/")
    sections = re.findall(r'<section class="s .*?</section>', html, flags=re.S)
    css = bd.CSS.replace("@page{size:1440px 810px;margin:0}", "") + EXTRA_CSS
    return ("<!doctype html><html lang=en><meta charset=utf-8>"
            '<link rel=icon href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 32 32%27%3E%3Crect width=%2732%27 height=%2732%27 rx=%276%27 fill=%27%2316324c%27/%3E%3Ccircle cx=%2716%27 cy=%2716%27 r=%276%27 fill=%27%23f47a4d%27/%3E%3C/svg%3E">'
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
