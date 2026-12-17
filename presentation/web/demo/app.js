// Live demo UI. All computation is in pipeline.js (a port of the Python code);
// the U-Net runs with ONNX Runtime Web on the CPU (WebAssembly).
import * as P from './pipeline.js';

/* global ort, GeoTIFF */
ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
ort.env.wasm.numThreads = 1;

const $ = (id) => document.getElementById(id);
const DEFAULTS = { low: 2, high: 98, gamma: 1, equalise: false, denoise: 'none', size: 3, ndwi: 0, erode: 1,
  useOtsu: true, thr: 0.015, floor: 0.005, opening: 0, minArea: 1, model: 'unet', alpha: 0.85 };
// One preset per research question, shown as buttons in the sidebar.
// `step` is the story chapter that shows the answer.
const PRESETS = [
  { rq: 'RQ1', label: 'How far does a threshold get?', stem: 'S2_14-9-18_16PCC_9', p: { model: 'rf' }, step: 2,
    answer: {
      big: 'A threshold alone cannot tell debris from muddy water.',
      sub: (n) => n.labDeb == null
        ? 'Loading the patch…'
        : `The red pixels are everything above the FDI cut: <b>${n.cleanN.toLocaleString('en-US')}</b> pixels. `
          + `The hand labels say only <b>${n.labDeb.toLocaleString('en-US')}</b> are debris, so <b>${n.thrFP.toLocaleString('en-US')}</b> red pixels are wrong — mostly muddy water. `
          + `The Random Forest, which sees all bands, marks only <b>${n.modDeb.toLocaleString('en-US')}</b> pixels as debris.`,
    } },
  { rq: 'RQ2', label: 'What does a trained model add?', stem: 'S2_17-7-16_51PTS_0', p: { model: 'unet' }, step: 3,
    answer: {
      big: 'The trained model finds the line — and ignores the mud.',
      sub: (n) => n.labDeb == null
        ? 'Loading the patch…'
        : `The FDI cut from the previous chapter calls <b>${n.cleanN.toLocaleString('en-US')}</b> pixels debris, and <b>${n.thrFP.toLocaleString('en-US')}</b> of them are wrong. `
          + `The U-Net marks <b>${n.modDeb.toLocaleString('en-US')}</b> pixels as debris and finds <b>${n.modTP.toLocaleString('en-US')}</b> of the ${n.labDeb.toLocaleString('en-US')} labelled debris pixels. `
          + `It has seen foam and muddy water before, so it leaves them alone.`,
    } },
  { rq: 'RQ3', label: 'What does median 5 destroy?', stem: 'S2_22-12-20_18QYF_0', p: { denoise: 'median', size: 5, useOtsu: false, thr: 0.015 }, step: 2,
    answer: {
      big: 'Median 5 deletes the debris completely.',
      sub: (n) => n.labDeb == null
        ? 'Loading the patch…'
        : `This patch has <b>${n.labDeb.toLocaleString('en-US')}</b> labelled debris pixels. After a median-5 filter and the fixed cut, <b>${n.thrTP.toLocaleString('en-US')}</b> are found. `
          + `Debris is 1–2 pixels wide; a 5×5 median replaces each pixel with its neighbours — mostly water — so the line is voted away. `
          + `On the slides: F1 falls from 0.791 (no filter) to 0.220 (median 5).`,
    } },
  { rq: 'RQ4', label: 'What happens on a new coast?', stem: 'S2_28-01-24_30NZM_01', p: { model: 'rf' }, step: 3,
    answer: {
      big: 'On a new coast, muddy water becomes Ship.',
      sub: (n) => n.labDeb == null
        ? 'Loading the patch…'
        : (n.turbidLab > 0
          ? `Of the <b>${n.turbidLab.toLocaleString('en-US')}</b> labelled Turbid Water pixels, the model calls <b>${n.turbidShip.toLocaleString('en-US')}</b> of them Ship. `
            + `But on labelled pixels it invents debris only <b>${n.modFP.toLocaleString('en-US')}</b> times. `
            + `So the false-alarm behaviour transfers to the new coast; the water classes do not.`
          : `The model invents debris only <b>${n.modFP.toLocaleString('en-US')}</b> times on labelled pixels, but its water classes do not transfer to this coast.`),
    } },
];
const S = { meta: null, manifest: [], img: null, labels: null, rf: null, unet: null, stem: '', session: null, token: 0, answerRq: null };

const MAGMA = [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]];
function magma(t) {
  t = Math.max(0, Math.min(1, t)) * (MAGMA.length - 1);
  const i = Math.min(MAGMA.length - 2, Math.floor(t)), f = t - i, a = MAGMA[i], b = MAGMA[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}
const hex = (h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];

function status(text, busy = false) { const s = $('status'); s.textContent = text; s.className = busy ? 'busy' : ''; }

// Big answer banner: one verdict per research-question preset, with numbers
// filled in from the patch currently on screen (see render()).
function hideAnswer() { S.answerRq = null; $('answer').hidden = true; }
function showAnswer(i, sub) {
  const pr = PRESETS[i];
  S.answerRq = i;
  $('ansK').textContent = `${pr.rq} · ${pr.label.replace(/\?$/, '')} — the answer`;
  $('ansBig').textContent = pr.answer.big;
  $('ansSub').innerHTML = sub;
  $('answer').hidden = false;
}
function answerNumbers(cleaned, pred) {
  if (!S.labels || !S.meta) return { labDeb: null };
  const n = S.img.w * S.img.h, out = { labDeb: 0, cleanN: 0 };
  const cls = (name) => +Object.keys(S.meta.classes).find((k) => S.meta.classes[k] === name);
  const turbid = cls('Turbid Water'), ship = cls('Ship');
  out.turbidLab = 0; out.turbidShip = 0; out.modDeb = 0;
  for (let i = 0; i < n; i++) {
    if (S.labels[i] === 1) out.labDeb++;
    if (cleaned[i]) out.cleanN++;
    if (pred) {
      if (pred[i] === 1) out.modDeb++;
      if (S.labels[i] === turbid) { out.turbidLab++; if (pred[i] === ship) out.turbidShip++; }
    }
  }
  const t = P.binaryScores(S.labels, cleaned);
  out.thrTP = t.tp; out.thrFP = t.fp; out.thrFN = t.fn;
  if (pred) {
    const m = P.binaryScores(S.labels, pred.map((c) => (c === 1 ? 1 : 0)));
    out.modTP = m.tp; out.modFP = m.fp; out.modFN = m.fn;
  }
  return out;
}
function updateAnswer(cleaned, pred) {
  if (S.answerRq == null) return;
  const pr = PRESETS[S.answerRq];
  $('ansSub').innerHTML = pr.answer.sub(answerNumbers(cleaned, pred));
}

// ------------------------------------------------------------------ parameters
function params() {
  const v = (id) => parseFloat($(id).value);
  return { low: v('low'), high: v('high'), gamma: v('gamma'), equalise: $('equalise').checked,
    denoise: $('denoise').value, size: v('size'), ndwi: v('ndwi'), erode: v('erode'),
    useOtsu: $('useOtsu').checked, thr: v('thr'), floor: v('floor'), opening: v('opening'),
    minArea: v('minArea'), model: $('model').value, alpha: v('alpha') };
}
function showOutputs() {
  document.querySelectorAll('output').forEach((o) => { o.textContent = $(o.htmlFor.value || o.getAttribute('for')).value; });
  $('size').step = $('denoise').value === 'median' ? 1 : 0.5;
  $('thr').disabled = $('useOtsu').checked;
  $('floor').disabled = !$('useOtsu').checked;
}
function setParams(p) {
  for (const [k, val] of Object.entries(p)) {
    const el = $(k);
    if (!el) continue;
    if (el.type === 'checkbox') el.checked = val; else el.value = val;
  }
  showOutputs();
}

// ------------------------------------------------------------------ loading
async function loadSample(stem) {
  const m = S.manifest.find((s) => s.stem === stem);
  status('loading patch', true);
  const [raw, lab, rf] = await Promise.all(['.bin', '_labels.bin', '_rf.bin'].map((suf) =>
    fetch(`samples/${stem}${suf}`).then((r) => { if (!r.ok) throw new Error(`${r.status} ${suf}`); return r.arrayBuffer(); })));
  const u16 = new Uint16Array(raw), bands = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) bands[i] = u16[i] / 10000;
  const labels = new Uint8Array(lab);
  setImage({ bands, c: 11, h: m.height, w: m.width }, labels.some((v) => v > 0) ? labels : null, new Uint8Array(rf), stem, m.title, m.note);
  history.replaceState(null, '', `#${stem}`);
}

async function loadTiff(file) {
  status('reading GeoTIFF', true);
  const tiff = await GeoTIFF.fromArrayBuffer(await file.arrayBuffer());
  const image = await tiff.getImage();
  const nb = image.getSamplesPerPixel();
  if (nb < 11) throw new Error(`the file has ${nb} bands; the pipeline needs the 11 MARIDA bands`);
  let w = image.getWidth(), h = image.getHeight();
  const size = (n) => Math.min(512, n - (n % 16));
  const cw = size(w), ch = size(h), x0 = Math.floor((w - cw) / 2), y0 = Math.floor((h - ch) / 2);
  const rasters = await image.readRasters({ window: [x0, y0, x0 + cw, y0 + ch], samples: [...Array(11).keys()] });
  w = cw; h = ch;
  const n = w * h, bands = new Float32Array(11 * n);
  for (let c = 0; c < 11; c++) for (let i = 0; i < n; i++) { const v = rasters[c][i]; bands[c * n + i] = Number.isFinite(v) ? v : 0; }
  const notes = [];
  const sorted = Float32Array.from(bands.subarray(n, 2 * n).filter((v) => v > 0)).sort();
  const med = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
  if (med > 1.5) {                      // digital numbers -> reflectance
    for (let i = 0; i < bands.length; i++) bands[i] /= 10000;
    notes.push('divided by 10000');
    const p1 = sorted.length ? sorted[Math.floor(sorted.length * 0.01)] / 10000 : 0;
    if (p1 > 0.1) {                     // Sentinel-2 L2A from 2022 on carries a +1000 DN offset
      for (let i = 0; i < bands.length; i++) bands[i] = Math.max(0, bands[i] - 0.1);
      notes.push('removed the L2A offset of 0.1');
    }
  }
  if (nb > 11) notes.push(`used the first 11 of ${nb} bands`);
  if (cw !== image.getWidth() || ch !== image.getHeight()) notes.push(`centre crop ${cw}×${ch} of ${image.getWidth()}×${image.getHeight()}`);
  $('sample').selectedIndex = -1;
  setImage({ bands, c: 11, h, w }, null, null, file.name.replace(/\.tiff?$/i, ''), file.name, `Uploaded image${notes.length ? ' · ' + notes.join(', ') : ''}`);
  history.replaceState(null, '', location.pathname);
}

function setImage(img, labels, rf, stem, title, note) {
  S.img = img; S.labels = labels; S.rf = rf; S.unet = null; S.stem = stem; S.token++;
  $('title').textContent = title;
  $('meta').textContent = `${stem} · ${img.w}×${img.h} px · 11 bands`;
  $('sampleNote').textContent = note;
  for (let i = 1; i <= 8; i++) { const c = $(`c${i}`); if (i !== 4) { c.width = img.w; c.height = img.h; } }
  const rfOpt = $('model').querySelector('option[value="rf"]');
  rfOpt.disabled = !rf;
  if (!rf && $('model').value === 'rf') $('model').value = 'unet';
  schedule();
  if (params().model === 'unet') runUnet();
}

async function getSession() {
  if (!S.session) {
    status('loading the U-Net (30 MB, once)', true);
    S.session = ort.InferenceSession.create('model/unet.onnx', { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  }
  return S.session;
}

async function runUnet() {
  if (S.unet || !S.img) return;
  const token = S.token, img = S.img;
  try {
    const session = await getSession();
    if (token !== S.token) return;
    status('running the U-Net…', true);
    await new Promise((r) => setTimeout(r, 30));
    const t0 = performance.now();
    const x = P.modelInput(img, S.meta);
    const out = await session.run({ x: new ort.Tensor('float32', x.data, x.dims) });
    if (token !== S.token) return;
    S.unet = P.argmaxClasses(out.logits.data, out.logits.dims[1], img.h, img.w, S.meta.target_ids);
    S.unetMs = performance.now() - t0;
    schedule();
  } catch (e) {
    status(`U-Net failed: ${e.message}`);
    console.error(e);
  }
}

// ------------------------------------------------------------------ drawing
function put(canvas, fill) {
  const ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height, im = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) { const [r, g, b, a = 255] = fill(i); im.data[i * 4] = r; im.data[i * 4 + 1] = g; im.data[i * 4 + 2] = b; im.data[i * 4 + 3] = a; }
  ctx.putImageData(im, 0, 0);
}
const rgb255 = (rgb, i, k = 1) => [rgb[i * 3] * 255 * k, rgb[i * 3 + 1] * 255 * k, rgb[i * 3 + 2] * 255 * k];
function overlay(rgb, classes, alpha, dim = 0.5) {
  return (i) => {
    const base = rgb255(rgb, i, dim), c = classes ? classes[i] : 0;
    if (!c) return base;
    const col = hex(S.meta.colors[c]);
    return base.map((v, k) => v * (1 - alpha) + col[k] * alpha);
  };
}

function histogram(canvas, vals, t) {
  const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth || 260, H = W;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);
  if (!vals.length) { ctx.fillStyle = '#5a6676'; ctx.fillText('no water pixels', 12, 20); return; }
  const sorted = Float32Array.from(vals).sort();
  const lo = sorted[Math.floor(sorted.length * 0.001)], hi = Math.max(sorted[sorted.length - 1], Number.isFinite(t) ? t * 1.2 : -Infinity);
  const bins = 120, hist = new Float64Array(bins), span = hi - lo || 1;
  for (const v of vals) { if (v < lo || v > hi) continue; hist[Math.min(bins - 1, Math.floor((v - lo) / span * bins))]++; }
  const L = 34, B = 26, pw = W - L - 8, ph = H - B - 10, maxLog = Math.log10(Math.max(...hist) + 1);
  ctx.fillStyle = '#445';
  for (let k = 0; k < bins; k++) {
    if (!hist[k]) continue;
    const hgt = Math.log10(hist[k] + 1) / maxLog * ph;
    ctx.fillRect(L + k * pw / bins, 10 + ph - hgt, Math.max(1, pw / bins - 0.5), hgt);
  }
  ctx.strokeStyle = '#ccc'; ctx.beginPath(); ctx.moveTo(L, 10 + ph); ctx.lineTo(L + pw, 10 + ph); ctx.stroke();
  ctx.fillStyle = '#5a6676'; ctx.font = '10px Helvetica Neue, Arial';
  for (const f of [0, 0.5, 1]) { const v = lo + f * span; ctx.fillText(v.toFixed(3), L + f * pw - 12, H - 8); }
  ctx.save(); ctx.translate(10, 10 + ph / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('pixels (log)', -24, 0); ctx.restore();
  if (Number.isFinite(t)) {
    const x = L + (t - lo) / span * pw;
    ctx.strokeStyle = '#dc143c'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, 8); ctx.lineTo(x, 10 + ph); ctx.stroke();
    ctx.fillStyle = '#dc143c'; ctx.fillText(`t = ${t.toFixed(4)}`, Math.min(x + 4, W - 64), 20);
  }
}

// ------------------------------------------------------------------ main render
let pending = false;
function schedule() { if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; render(); }); } }

function render() {
  if (!S.img || !S.meta) return;
  const p = params(), img = S.img, n = img.w * img.h, t0 = performance.now();
  const log = [];
  log.push(`Image ${S.stem}: 11 bands, ${img.w}x${img.h} px`);

  // 1. raw
  let mx = 1e-6;
  for (let i = 0; i < img.bands.length; i++) if (img.bands[i] > mx) mx = img.bands[i];
  const r = P.band(img, 3), g = P.band(img, 2), b = P.band(img, 1);
  put($('c1'), (i) => [Math.min(1, r[i] / mx) * 255, Math.min(1, g[i] / mx) * 255, Math.min(1, b[i] / mx) * 255]);

  // 2. denoise + stretch
  const filtered = P.denoise(img, p.denoise, p.size);
  const rgb = P.trueColour(filtered, p.low, p.high, p.gamma, p.equalise);
  put($('c2'), (i) => rgb255(rgb, i));
  $('cap2').innerHTML = `<b>2</b> Stretched ${p.low}–${p.high} %, γ ${p.gamma}${p.equalise ? ', equalised' : ''}${p.denoise !== 'none' ? `<br>+ ${p.denoise} ${p.size}` : ''}`;
  log.push(`[1] stretch ${p.low}-${p.high} percentile, gamma ${p.gamma}${p.equalise ? ', histogram equalisation' : ''}`);
  log.push(`[2] denoise: ${p.denoise}${p.denoise !== 'none' ? ` (size ${p.size})` : ''}`);

  // 3-6. classical branch
  const th = P.thresholdDebris(filtered, p.useOtsu ? 'otsu' : p.thr, p.ndwi, p.erode, p.floor);
  const water = th.water;
  let nw = 0;
  for (let i = 0; i < n; i++) nw += water[i];
  put($('c3'), (i) => (water[i] ? [8, 48, 107] : [240, 246, 252]));
  $('cap3').innerHTML = `<b>3</b> Water mask (NDWI > ${p.ndwi}, ${p.erode} erosion${p.erode === 1 ? '' : 's'})<br>${(nw / n * 100).toFixed(0)} % water`;
  log.push(`[3] water mask NDWI > ${p.ndwi}, holes filled, ${p.erode} erosion(s): ${(nw / n * 100).toFixed(0)}% of the image is water`);

  const wvals = [];
  for (let i = 0; i < n; i++) if (water[i]) wvals.push(th.fdi[i]);
  histogram($('c4'), wvals, th.threshold);
  const ws = Float32Array.from(wvals).sort(), vmax = Math.max(ws.length ? ws[Math.floor(ws.length * 0.995)] : 0, 1e-3);
  put($('c5'), (i) => (water[i] ? magma(th.fdi[i] / vmax) : [255, 255, 255]));

  const cleaned = P.cleanMask(th.mask, img.h, img.w, p.opening, p.minArea);
  let nRaw = 0, nClean = 0;
  for (let i = 0; i < n; i++) { nRaw += th.mask[i]; nClean += cleaned[i]; }
  put($('c6'), (i) => (cleaned[i] ? [255, 26, 26] : rgb255(rgb, i, 0.6)));
  const tTxt = Number.isFinite(th.threshold) ? th.threshold.toFixed(4) : '∞';
  $('cap4').innerHTML = `<b>4</b> FDI histogram over water · ${p.useOtsu ? 'Otsu' : 'fixed'} t = ${tTxt}`;
  $('cap6').innerHTML = `<b>6</b> FDI > ${tTxt} + morphology<br>${nClean.toLocaleString('en-US')} px`;
  log.push(`[4] FDI threshold ${p.useOtsu ? 'Otsu ' : ''}${tTxt}: ${nRaw} px, after opening=${p.opening} min_area=${p.minArea}: ${nClean} px`);

  // 7. model
  let pred = null, name = '';
  if (p.model === 'unet') { pred = S.unet; name = 'U-Net'; if (!pred) runUnet(); }
  if (p.model === 'rf') { pred = S.rf; name = 'Random Forest'; }
  const cap7 = $('cap7');
  if (pred) {
    pred = P.postprocess(pred, img.h, img.w, p.opening, p.minArea);
    put($('c7'), overlay(rgb, pred, p.alpha));
    const counts = {};
    let deb = 0;
    for (let i = 0; i < n; i++) { counts[pred[i]] = (counts[pred[i]] || 0) + 1; if (pred[i] === 1) deb++; }
    const top = Object.entries(counts).sort((a, c) => c[1] - a[1]).slice(0, 4).map(([c, k]) => `${S.meta.classes[c]} ${k}`).join(', ');
    cap7.innerHTML = `<b>7</b> ${name} classes · ${deb.toLocaleString('en-US')} debris px`;
    log.push(`[5] ${name}${p.model === 'unet' && S.unetMs ? ` (${(S.unetMs / 1000).toFixed(1)} s in the browser)` : ''}: ${deb} debris px | most common: ${top}`);
    legend(counts);
  } else {
    put($('c7'), (i) => rgb255(rgb, i, 0.4));
    cap7.innerHTML = p.model === 'none' ? '<b>7</b> No model selected'
      : p.model === 'rf' ? '<b>7</b> Random Forest: only pre-computed for the sample patches' : '<b>7</b> U-Net running…';
    legend({});
  }

  // 8. labels
  if (S.labels) {
    put($('c8'), overlay(rgb, S.labels, 0.9, 0.45));
    let nl = 0;
    for (let i = 0; i < n; i++) if (S.labels[i]) nl++;
    $('cap8').innerHTML = `<b>8</b> Labels (confidence ≤ 2) · ${nl.toLocaleString('en-US')} labelled px`;
  } else {
    put($('c8'), pred ? overlay(rgb, pred.map((c) => (c === 1 ? 1 : 0)), 1, 1) : (i) => rgb255(rgb, i));
    $('cap8').innerHTML = `<b>8</b> ${pred ? `${name} debris only` : 'Stretched RGB'} (no labels)`;
  }
  scores(cleaned, pred, name);
  updateAnswer(cleaned, pred);
  $('log').textContent = log.join('\n');
  S.last = { filtered, th, pred, rgb };
  const ms = performance.now() - t0;
  if (!(p.model === 'unet' && !S.unet)) status(`updated in ${ms < 1000 ? ms.toFixed(0) + ' ms' : (ms / 1000).toFixed(1) + ' s'}`);
}

function scores(cleaned, pred, name) {
  if (!S.labels) { $('scores').innerHTML = '<p class="note">No labels for this image, so nothing to score against.</p>'; return; }
  const rows = [['FDI threshold', P.binaryScores(S.labels, cleaned)]];
  if (pred) rows.push([name, P.binaryScores(S.labels, pred.map((c) => (c === 1 ? 1 : 0)))]);
  const debris = S.labels.some((c) => c === 1);
  const f = (v, ok = true) => (ok ? v.toFixed(3) : '–');
  $('scores').innerHTML = '<table><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th><th>TP</th><th>FP</th><th>FN</th></tr>'
    + rows.map(([m, s]) => `<tr><td>${m}</td><td>${f(s.precision, s.tp + s.fp > 0)}</td><td>${f(s.recall, debris)}</td><td><b>${f(s.f1, debris)}</b></td><td>${s.tp}</td><td>${s.fp}</td><td>${s.fn}</td></tr>`).join('')
    + '</table>' + (debris ? '' : '<p class="note">No debris is labelled in this patch, so recall and F1 are undefined; FP counts false debris alarms on labelled pixels.</p>');
}

function legend(counts) {
  const ids = new Set(Object.keys(counts).map(Number).filter((c) => c > 0));
  if (S.labels) S.labels.forEach((c) => { if (c) ids.add(c); });
  $('legend').innerHTML = [...ids].sort((a, b) => a - b).map((c) => `<span style="--c:${S.meta.colors[c]}">${S.meta.classes[c]}</span>`).join('');
}

// ------------------------------------------------------------------ pixel probe
function probe(e) {
  const c = e.target, last = S.last;
  if (!last || !S.img || c.id === 'c4') return;
  const rect = c.getBoundingClientRect(), img = S.img;
  const x = Math.floor((e.clientX - rect.left) / rect.width * img.w), y = Math.floor((e.clientY - rect.top) / rect.height * img.h);
  if (x < 0 || y < 0 || x >= img.w || y >= img.h) return;
  const i = y * img.w + x, n = img.w * img.h, f = last.filtered.bands;
  const nd = P.ndwiMap({ ...last.filtered, bands: f.subarray(0, 11 * n) })[i];
  const lines = [`x ${x}  y ${y}`,
    `B02 ${f[n + i].toFixed(3)}  B04 ${f[3 * n + i].toFixed(3)}  B08 ${f[7 * n + i].toFixed(3)}  B11 ${f[9 * n + i].toFixed(3)}`,
    `NDWI ${nd.toFixed(3)}  FDI ${last.th.fdi[i].toFixed(4)}  water ${last.th.water[i] ? 'yes' : 'no'}`];
  if (last.pred) lines.push(`model: ${S.meta.classes[last.pred[i]]}`);
  if (S.labels && S.labels[i]) lines.push(`label: ${S.meta.classes[S.labels[i]]}`);
  const box = $('probe');
  box.textContent = lines.join('\n');
  box.style.display = 'block';
  box.style.left = `${Math.min(e.clientX + 14, innerWidth - 330)}px`;
  box.style.top = `${e.clientY + 14}px`;
}

// ------------------------------------------------------------------ start
/** Parameters from the query string, e.g. ?denoise=median&size=3&useOtsu=false&thr=0.02 */
function urlParams() {
  const out = {};
  for (const [k, v] of new URLSearchParams(location.search)) {
    if (!(k in DEFAULTS)) continue;
    const d = DEFAULTS[k];
    out[k] = typeof d === 'boolean' ? v === 'true' : typeof d === 'number' ? parseFloat(v) : v;
  }
  return out;
}
async function start() {
  try {
    const [meta, manifest] = await Promise.all([fetch('model/meta.json').then((r) => r.json()), fetch('samples/manifest.json').then((r) => r.json())]);
    S.meta = meta; S.manifest = manifest;
    $('sample').innerHTML = manifest.map((m) => `<option value="${m.stem}">${m.title}</option>`).join('');
    setParams({ ...DEFAULTS, ...urlParams() });
    document.querySelectorAll('aside input[type=range], aside input[type=checkbox], aside select:not(#sample)').forEach((el) =>
      el.addEventListener('input', () => { showOutputs(); schedule(); }));
    $('sample').addEventListener('change', () => { hideAnswer(); $('presets').querySelectorAll('button').forEach((x) => x.classList.remove('on')); loadSample($('sample').value).catch(fail); });

    // Story stepper: one chapter at a time, so each step can explain its own why.
    const steps = [...document.querySelectorAll('.stepper .step')];
    const chapters = [...document.querySelectorAll('.chapter')];
    let curStep = 0;
    function goStep(n, rerender = true) {
      n = Math.max(0, Math.min(chapters.length - 1, n));
      curStep = n;
      chapters.forEach((c, i) => c.classList.toggle('on', i === n));
      steps.forEach((b, i) => { b.classList.toggle('on', i === n); b.setAttribute('aria-pressed', String(i === n)); });
      $('prevStep').disabled = n === 0;
      $('nextStep').disabled = n === chapters.length - 1;
      if (rerender) schedule();   // the histogram is sized from its visible width
    }
    const clearPreset = () => { $('presets').querySelectorAll('button').forEach((b) => b.classList.remove('on')); hideAnswer(); };
    steps.forEach((b) => b.addEventListener('click', () => { clearPreset(); goStep(+b.dataset.step); }));
    $('prevStep').addEventListener('click', () => { clearPreset(); goStep(curStep - 1); });
    $('nextStep').addEventListener('click', () => { clearPreset(); goStep(curStep + 1); });
    addEventListener('keydown', (e) => {
      if (e.target.closest('input,select,textarea,button')) return;
      const n = +e.key;
      if (n >= 1 && n <= steps.length) goStep(n - 1);
    });
    const stepQ = parseInt(new URLSearchParams(location.search).get('step') || '1', 10);
    goStep((Number.isFinite(stepQ) && stepQ > 0 ? stepQ : 1) - 1, false);

    $('presets').innerHTML = PRESETS.map((pr, i) => `<button data-i="${i}"><b>${pr.rq}</b> · ${pr.label}</button>`).join('');
    $('presets').addEventListener('click', (e) => {
      const b = e.target.closest('button');
      if (!b) return;
      const pr = PRESETS[+b.dataset.i];
      $('presets').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
      showAnswer(+b.dataset.i, 'Loading the patch…');
      goStep(pr.step, false);
      setParams({ ...DEFAULTS, ...pr.p });
      $('sample').value = pr.stem;
      loadSample(pr.stem).catch(fail);
    });
    $('file').addEventListener('change', (e) => { if (e.target.files[0]) { hideAnswer(); $('presets').querySelectorAll('button').forEach((x) => x.classList.remove('on')); loadTiff(e.target.files[0]).catch(fail); } });
    $('reset').addEventListener('click', () => { setParams(DEFAULTS); schedule(); });
    document.querySelectorAll('figure canvas').forEach((c) => { c.addEventListener('mousemove', probe); c.addEventListener('mouseleave', () => { $('probe').style.display = 'none'; }); });
    $('share').addEventListener('click', () => {
      const q = new URLSearchParams(), cur = params();
      for (const [k, v] of Object.entries(cur)) if (v !== DEFAULTS[k]) q.set(k, v);
      const url = `${location.origin}${location.pathname}${q.toString() ? '?' + q : ''}#${S.stem}`;
      navigator.clipboard.writeText(url).then(() => status('link copied'), () => status(url));
    });
    const tiffUrl = new URLSearchParams(location.search).get('tiff');
    if (tiffUrl) {
      const blob = await fetch(tiffUrl).then((r) => { if (!r.ok) throw new Error(`${r.status} ${tiffUrl}`); return r.blob(); });
      await loadTiff(new File([blob], tiffUrl.split('/').pop()));
      getSession();
      return;
    }
    const wanted = decodeURIComponent(location.hash.slice(1));
    const first = manifest.some((m) => m.stem === wanted) ? wanted : manifest[0].stem;
    $('sample').value = first;
    await loadSample(first);
    getSession();
  } catch (e) { fail(e); }
}
function fail(e) { console.error(e); status(`error: ${e.message}`); }
start();
