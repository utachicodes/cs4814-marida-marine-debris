// Parity test: the browser pipeline (presentation/web/demo/pipeline.js) must
// reproduce the Python results written by export_web_demo.py.
//
//   cd presentation/src && npm i onnxruntime-node@1.20.1   (once, anywhere on NODE_PATH-like dir)
//   ORT_DIR=/path/containing/node_modules node presentation/src/webdemo_parity.mjs
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import * as P from '../web/demo/pipeline.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../..');
const demo = path.join(root, 'presentation/web/demo');
const ref = path.join(root, 'outputs/webdemo_ref');
const require = createRequire(path.join(process.env.ORT_DIR || here, 'x.js'));
const ort = require('onnxruntime-node');

const meta = JSON.parse(fs.readFileSync(path.join(demo, 'model/meta.json')));
const manifest = JSON.parse(fs.readFileSync(path.join(demo, 'samples/manifest.json')));
const session = await ort.InferenceSession.create(path.join(demo, 'model/unet.onnx'));

let failed = 0;
for (const s of manifest) {
  const raw = fs.readFileSync(path.join(demo, `samples/${s.stem}.bin`));
  const u16 = new Uint16Array(raw.buffer, raw.byteOffset, raw.length / 2);
  const bands = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) bands[i] = u16[i] / 10000;
  const img = { bands, c: 11, h: s.height, w: s.width };

  const cls = JSON.parse(fs.readFileSync(path.join(ref, `${s.stem}_classical.json`)));
  const water = P.waterMask(img, 0, 1).reduce((a, b) => a + b, 0);
  const t = P.thresholdDebris(img, 'otsu', 0, 1, 0.005);
  const nMask = t.mask.reduce((a, b) => a + b, 0);

  const x = P.modelInput(img, meta);
  const out = await session.run({ x: new ort.Tensor('float32', x.data, x.dims) });
  const k = out.logits.dims[1];
  const pred = P.argmaxClasses(out.logits.data, k, img.h, img.w, meta.target_ids);
  const pyPred = fs.readFileSync(path.join(ref, `${s.stem}_unet.bin`));
  let agree = 0;
  for (let i = 0; i < pred.length; i++) if (pred[i] === pyPred[i]) agree++;
  const frac = agree / pred.length;

  const sum = (m) => m.reduce((a, b) => a + b, 0);
  const extra = [];
  for (const [name, method, size] of [['median3', 'median', 3], ['median4', 'median', 4], ['gauss1', 'gaussian', 1]]) {
    const got = sum(P.thresholdDebris(P.denoise(img, method, size), 0.015).mask);
    if (Math.abs(got - cls[name]) > 2) extra.push(`${name} ${got} vs ${cls[name]}`);
  }
  const base = P.thresholdDebris(img, 0.015).mask;
  for (const [op, area] of [[2, 1], [3, 1], [0, 3], [2, 3]]) {
    const got = sum(P.cleanMask(base, img.h, img.w, op, area)), want = cls[`clean_${op}_${area}`];
    if (got !== want) extra.push(`clean ${op}/${area} ${got} vs ${want}`);
  }
  if (extra.length) console.log('     ' + extra.join(' | '));
  const ok = !extra.length && Math.abs(t.threshold - cls.otsu) < 1e-4 && Math.abs(nMask - cls.otsu_pixels) <= 2
    && water === cls.water_pixels && frac > 0.999;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${s.stem.padEnd(22)} otsu ${t.threshold.toFixed(5)} vs ${cls.otsu.toFixed(5)}`
    + ` | mask ${nMask} vs ${cls.otsu_pixels} | water ${water} vs ${cls.water_pixels}`
    + ` | U-Net agreement ${(frac * 100).toFixed(3)}%`);
}
console.log(failed ? `${failed} sample(s) differ` : 'all samples match the Python pipeline');
process.exit(failed ? 1 : 0);
