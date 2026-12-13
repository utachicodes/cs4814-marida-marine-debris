// Image-processing pipeline of the live demo: a line-by-line port of
// src/marida/imageproc.py and src/marida/spectral.py, so the browser computes
// exactly what the Python code computes. Pure functions, no DOM: the same file
// runs in the browser and in the Node parity test (presentation/src/webdemo_parity.mjs).
//
// An image is {bands: Float32Array (C*H*W, band-major), c, h, w} in MARIDA band order,
// reflectance 0..1. Masks are Uint8Array (H*W) of 0/1.

export const BAND = { B01: 0, B02: 1, B03: 2, B04: 3, B05: 4, B06: 5, B07: 6, B08: 7, B8A: 8, B11: 9, B12: 10 };

export function band(img, i) {
  const n = img.h * img.w;
  return img.bands.subarray(i * n, (i + 1) * n);
}

// ---------------------------------------------------------------- point operations
function percentile(sorted, q) {               // numpy 'linear' interpolation
  const pos = (sorted.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** RGB (B04, B03, B02) stretched between two percentiles of the valid pixels, then gamma. */
export function trueColour(img, low = 2, high = 98, gamma = 1, equalise = false) {
  const n = img.h * img.w, r = band(img, BAND.B04), g = band(img, BAND.B03), b = band(img, BAND.B02);
  const vals = [];
  for (const ch of [r, g, b]) for (let i = 0; i < n; i++) if (ch[i] > 0 && Number.isFinite(ch[i])) vals.push(ch[i]);
  const out = new Float32Array(n * 3);
  if (!vals.length) return out;
  vals.sort((a, c) => a - c);
  const lo = percentile(vals, low), hi = percentile(vals, high), span = Math.max(hi - lo, 1e-6);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) {
      let v = ([r, g, b][k][i] - lo) / span;
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      out[i * 3 + k] = gamma !== 1 ? Math.pow(v, gamma) : v;
    }
  }
  return equalise ? equaliseHistogram(out) : out;
}

/** Global histogram equalisation of the brightness, applied to all three channels. */
export function equaliseHistogram(rgb) {
  const n = rgb.length / 3, bins = 256, hist = new Float64Array(bins), lum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    lum[i] = (rgb[i * 3] + rgb[i * 3 + 1] + rgb[i * 3 + 2]) / 3;
    hist[Math.min(bins - 1, Math.floor(lum[i] * bins))]++;
  }
  const cdf = new Float64Array(bins);
  let acc = 0;
  for (let k = 0; k < bins; k++) { acc += hist[k]; cdf[k] = acc / n; }
  const out = new Float32Array(rgb.length);
  for (let i = 0; i < n; i++) {
    const target = cdf[Math.min(bins - 1, Math.floor(lum[i] * bins))], gain = lum[i] > 1e-6 ? target / lum[i] : 0;
    for (let k = 0; k < 3; k++) out[i * 3 + k] = Math.min(1, rgb[i * 3 + k] * gain);
  }
  return out;
}

// ---------------------------------------------------------------- neighbourhood filters
// scipy.ndimage mode='reflect' = half-sample symmetric: d c b a | a b c d | d c b a
function reflect(i, n) {
  if (n === 1) return 0;
  const p = 2 * n;
  i = ((i % p) + p) % p;
  return i < n ? i : p - 1 - i;
}

function median2d(src, h, w, k) {
  const out = new Float32Array(h * w), r = Math.floor(k / 2), win = new Float32Array(k * k);
  const off = k % 2 === 0 ? 1 : 0; // scipy centres even windows at k//2 (one extra on the low side)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let dy = -r; dy <= r - off; dy++) {
        const yy = reflect(y + dy, h) * w;
        for (let dx = -r; dx <= r - off; dx++) win[m++] = src[yy + reflect(x + dx, w)];
      }
      const a = win.subarray(0, m).sort();
      out[y * w + x] = a[Math.floor(m / 2)];
    }
  }
  return out;
}

function gaussianKernel(sigma) {                // scipy: truncate = 4.0
  const r = Math.floor(4 * sigma + 0.5), k = new Float64Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-0.5 * (i * i) / (sigma * sigma)); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return { k, r };
}

function gaussian2d(src, h, w, sigma) {
  const { k, r } = gaussianKernel(sigma), tmp = new Float32Array(h * w), out = new Float32Array(h * w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let d = -r; d <= r; d++) s += k[d + r] * src[y * w + reflect(x + d, w)];
    tmp[y * w + x] = s;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let d = -r; d <= r; d++) s += k[d + r] * tmp[reflect(y + d, h) * w + x];
    out[y * w + x] = s;
  }
  return out;
}

/** Smooth every band: median k x k, or Gaussian of standard deviation `size` pixels. */
export function denoise(img, method = 'none', size = 3) {
  if (method === 'none' || (method === 'median' && size <= 1) || (method === 'gaussian' && size <= 0)) return img;
  const n = img.h * img.w, out = new Float32Array(img.bands.length);
  for (let c = 0; c < img.c; c++) {
    const src = img.bands.subarray(c * n, (c + 1) * n);
    out.set(method === 'median' ? median2d(src, img.h, img.w, Math.round(size)) : gaussian2d(src, img.h, img.w, size), c * n);
  }
  return { ...img, bands: out };
}

/** Gradient magnitude with 3x3 Sobel kernels (reflect border). */
export function sobel(ch, h, w) {
  const out = new Float32Array(h * w);
  const at = (y, x) => ch[reflect(y, h) * w + reflect(x, w)];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const gx = (at(y - 1, x + 1) + 2 * at(y, x + 1) + at(y + 1, x + 1)) - (at(y - 1, x - 1) + 2 * at(y, x - 1) + at(y + 1, x - 1));
    const gy = (at(y + 1, x - 1) + 2 * at(y + 1, x) + at(y + 1, x + 1)) - (at(y - 1, x - 1) + 2 * at(y - 1, x) + at(y - 1, x + 1));
    out[y * w + x] = Math.hypot(gx, gy);
  }
  return out;
}

// ---------------------------------------------------------------- spectral indices
const EPS = 1e-6;
const sdiv = (a, b) => (Math.abs(b) > EPS ? a / b : 0);
const f32 = Math.fround;

export function ndwiMap(img) {
  const g = band(img, BAND.B03), nir = band(img, BAND.B08), out = new Float32Array(g.length);
  for (let i = 0; i < g.length; i++) out[i] = sdiv(f32(g[i] - nir[i]), f32(g[i] + nir[i]));
  return out;
}

/** Floating Debris Index (Biermann et al. 2020): NIR minus a red-edge/SWIR baseline at 833 nm. */
export function fdiMap(img) {
  const re = band(img, BAND.B06), nir = band(img, BAND.B08), sw = band(img, BAND.B11), out = new Float32Array(re.length);
  const f = 10 * (833 - 740) / (1614 - 740);
  for (let i = 0; i < re.length; i++) out[i] = nir[i] - (re[i] + (sw[i] - re[i]) * f);
  return out;
}

/** The eight MARIDA indices, same order and formulas as spectral.compute_indices. */
export function indices(img) {
  const n = img.h * img.w, out = new Float32Array(8 * n);
  const b = (k) => band(img, k - 1);
  const b2 = b(2), b3 = b(3), b4 = b(4), b6 = b(6), b8 = b(8), b10 = b(10);
  const clip = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
  for (let i = 0; i < n; i++) {
    const vals = [
      sdiv(f32(b8[i] - b4[i]), f32(b8[i] + b4[i])),
      b8[i] - (b4[i] + (b10[i] - b4[i]) * (833 - 665) / (1614 - 665)),
      b8[i] - (b6[i] + 10 * (b10[i] - b6[i]) * (833 - 740) / (1614 - 740)),
      Math.cbrt((1 - clip(b2[i])) * (1 - clip(b3[i])) * (1 - clip(b4[i]))),
      sdiv(f32(b3[i] - b8[i]), f32(b3[i] + b8[i])),
      b8[i] - b4[i],
      sdiv(f32(b8[i] - b10[i]), f32(b8[i] + b10[i])),
      sdiv(f32(f32(b10[i] + b4[i]) - f32(b8[i] + b2[i])), f32(f32(b10[i] + b4[i]) + f32(b8[i] + b2[i]))),
    ];
    for (let k = 0; k < 8; k++) out[k * n + i] = Number.isFinite(vals[k]) ? vals[k] : 0;
  }
  return out;
}

// ---------------------------------------------------------------- thresholding
/** Otsu's threshold, identical to imageproc.otsu_threshold (256 bins, between-class variance). */
export function otsu(values, bins = 256) {
  let lo = Infinity, hi = -Infinity, n = 0;
  for (const v of values) if (Number.isFinite(v)) { n++; if (v < lo) lo = v; if (v > hi) hi = v; }
  if (!n) throw new Error('otsu needs at least one finite value');
  if (hi - lo < 1e-12) return lo;
  const hist = new Float64Array(bins), width = (hi - lo) / bins;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    let k = Math.floor((v - lo) / width);
    if (k >= bins) k = bins - 1;            // numpy: the last edge is inclusive
    hist[k]++;
  }
  let w0 = 0, cum = 0, total = 0, best = -1, bestK = 0;
  const centre = (k) => lo + (k + 0.5) * width;
  for (let k = 0; k < bins; k++) total += (hist[k] / n) * centre(k);
  for (let k = 0; k < bins; k++) {
    const p = hist[k] / n;
    w0 += p; cum += p * centre(k);
    const w1 = 1 - w0, m0 = cum / w0, m1 = (total - cum) / w1;
    let between = w0 * w1 * (m0 - m1) ** 2;
    if (!Number.isFinite(between)) between = -1;
    if (between > best) { best = between; bestK = k; }
  }
  return centre(bestK);
}

// ---------------------------------------------------------------- morphology
/** Fill holes: background not connected (4-connectivity) to the image border becomes foreground. */
export function fillHoles(mask, h, w) {
  const out = Uint8Array.from(mask), seen = new Uint8Array(h * w), stack = [];
  const push = (i) => { if (!out[i] && !seen[i]) { seen[i] = 1; stack.push(i); } };
  for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); }
  for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
  while (stack.length) {
    const i = stack.pop(), y = Math.floor(i / w), x = i % w;
    if (y > 0) push(i - w); if (y < h - 1) push(i + w); if (x > 0) push(i - 1); if (x < w - 1) push(i + 1);
  }
  for (let i = 0; i < h * w; i++) if (!out[i] && !seen[i]) out[i] = 1;
  return out;
}

/** Binary erosion with a k x k square (pixels outside the image count as background). */
export function erode(mask, h, w, k = 3, iterations = 1) {
  let cur = mask;
  const lo = -Math.floor(k / 2), hi = lo + k - 1;
  for (let it = 0; it < iterations; it++) {
    const out = new Uint8Array(h * w);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let ok = 1;
      for (let dy = lo; dy <= hi && ok; dy++) for (let dx = lo; dx <= hi; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy < 0 || yy >= h || xx < 0 || xx >= w || !cur[yy * w + xx]) { ok = 0; break; }
      }
      out[y * w + x] = ok;
    }
    cur = out;
  }
  return cur;
}

/** Binary dilation with a k x k square, the mirror of erode (scipy reflects the structure). */
export function dilate(mask, h, w, k = 3) {
  const out = new Uint8Array(h * w), lo = -(k - 1 - Math.floor(k / 2)), hi = lo + k - 1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let on = 0;
    for (let dy = lo; dy <= hi && !on; dy++) for (let dx = lo; dx <= hi; dx++) {
      const yy = y + dy, xx = x + dx;
      if (yy >= 0 && yy < h && xx >= 0 && xx < w && mask[yy * w + xx]) { on = 1; break; }
    }
    out[y * w + x] = on;
  }
  return out;
}

/** NDWI > t, holes filled, then `erodeN` 3x3 erosions to pull back from the shore. */
export function waterMask(img, ndwiThreshold = 0, erodeN = 1) {
  const nd = ndwiMap(img), m = new Uint8Array(nd.length);
  for (let i = 0; i < nd.length; i++) m[i] = nd[i] > ndwiThreshold ? 1 : 0;
  const filled = fillHoles(m, img.h, img.w);
  return erodeN > 0 ? erode(filled, img.h, img.w, 3, erodeN) : filled;
}

/** FDI above a threshold (number or 'otsu'), inside the water mask. Returns {mask, threshold, fdi, water}. */
export function thresholdDebris(img, threshold = 'otsu', ndwiThreshold = 0, erodeN = 1, otsuFloor = 0) {
  const fdi = fdiMap(img), water = waterMask(img, ndwiThreshold, erodeN);
  let t;
  if (threshold === 'otsu') {
    const vals = [];
    for (let i = 0; i < fdi.length; i++) if (water[i]) vals.push(fdi[i]);
    t = vals.length > 16 ? otsu(vals) : Infinity;
    t = Math.max(t, otsuFloor);
  } else t = +threshold;
  const mask = new Uint8Array(fdi.length);
  for (let i = 0; i < fdi.length; i++) mask[i] = fdi[i] > t && water[i] ? 1 : 0;
  return { mask, threshold: t, fdi, water };
}

/** Drop 8-connected components smaller than minArea pixels. */
export function removeSmall(mask, h, w, minArea = 1) {
  if (minArea <= 1) return mask;
  const out = new Uint8Array(h * w), lab = new Int32Array(h * w);
  let id = 0;
  for (let s = 0; s < h * w; s++) {
    if (!mask[s] || lab[s]) continue;
    id++;
    const comp = [s], stack = [s];
    lab[s] = id;
    while (stack.length) {
      const i = stack.pop(), y = Math.floor(i / w), x = i % w;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
        const j = yy * w + xx;
        if (mask[j] && !lab[j]) { lab[j] = id; stack.push(j); comp.push(j); }
      }
    }
    if (comp.length >= minArea) for (const j of comp) out[j] = 1;
  }
  return out;
}

/** Opening with an `opening` x `opening` square, then small-component removal. */
export function cleanMask(mask, h, w, opening = 0, minArea = 1) {
  let out = mask;
  if (opening > 1) out = dilate(erode(out, h, w, opening, 1), h, w, opening);
  return removeSmall(out, h, w, minArea);
}

/** Clean the debris class (1) of a label map; removed pixels become Marine Water (7). */
export function postprocess(pred, h, w, opening = 0, minArea = 1) {
  const deb = new Uint8Array(pred.length);
  for (let i = 0; i < pred.length; i++) deb[i] = pred[i] === 1 ? 1 : 0;
  const kept = cleanMask(deb, h, w, opening, minArea), out = Uint8Array.from(pred);
  for (let i = 0; i < pred.length; i++) if (deb[i] && !kept[i]) out[i] = 7;
  return out;
}

// ---------------------------------------------------------------- model input
/** Bands + 8 indices + PCA + SAM, normalised and clipped exactly like MARIDAPatchDataset. */
export function modelInput(img, meta) {
  const n = img.h * img.w, C = img.c, idx = indices(img);
  const K = meta.pca_components.length, R = meta.reference_spectra.length;
  const chans = C + 8 + K + R, x = new Float32Array(chans * n);
  x.set(img.bands.subarray(0, C * n), 0);
  x.set(idx, C * n);
  const refNorm = meta.reference_spectra.map((r) => Math.max(Math.hypot(...r), 1e-8));
  const pix = new Float64Array(C);
  for (let i = 0; i < n; i++) {
    let norm = 0;
    for (let c = 0; c < C; c++) { pix[c] = img.bands[c * n + i]; norm += pix[c] * pix[c]; }
    norm = Math.max(Math.sqrt(norm), 1e-8);
    for (let k = 0; k < K; k++) {
      let s = 0;
      for (let c = 0; c < C; c++) s += (pix[c] - meta.pca_mean[c]) * meta.pca_components[k][c];
      x[(C + 8 + k) * n + i] = s / meta.pca_std[k];
    }
    for (let r = 0; r < R; r++) {
      let dot = 0;
      for (let c = 0; c < C; c++) dot += pix[c] * meta.reference_spectra[r][c];
      let cos = dot / (norm * refNorm[r]);
      cos = Math.max(-1, Math.min(1, cos));
      if (cos > 1 - 1e-6) cos = 1; else if (cos < -1 + 1e-6) cos = -1;
      x[(C + 8 + K + r) * n + i] = Math.acos(cos);
    }
  }
  for (let c = 0; c < chans; c++) {
    const m = meta.mean[c], s = meta.std[c];
    for (let i = 0; i < n; i++) {
      let v = (x[c * n + i] - m) / s;
      x[c * n + i] = v < -meta.clip ? -meta.clip : v > meta.clip ? meta.clip : v;
    }
  }
  return { data: x, dims: [1, chans, img.h, img.w] };
}

/** Logits (1, K, H, W) -> MARIDA class id per pixel. */
export function argmaxClasses(logits, k, h, w, targetIds) {
  const n = h * w, out = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let best = -Infinity, bi = 0;
    for (let c = 0; c < k; c++) { const v = logits[c * n + i]; if (v > best) { best = v; bi = c; } }
    out[i] = targetIds[bi];
  }
  return out;
}

/** Precision / recall / F1 / IoU of a binary mask over labelled pixels. */
export function binaryScores(labels, predMask) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < labels.length; i++) {
    if (!labels[i]) continue;
    const t = labels[i] === 1, p = !!predMask[i];
    if (t && p) tp++; else if (!t && p) fp++; else if (t && !p) fn++;
  }
  const precision = tp + fp ? tp / (tp + fp) : 0, recall = tp + fn ? tp / (tp + fn) : 0;
  const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
  return { tp, fp, fn, precision, recall, f1, iou: tp + fp + fn ? tp / (tp + fp + fn) : 0 };
}
