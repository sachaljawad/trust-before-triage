// Inference core shared by index.html and parity.html.
// Mirrors ttt/data.py (preprocessing) and ttt/uncertainty.py (methods) exactly.
/* global ort */

const ROOT = new URL('.', import.meta.url);

export async function loadAll(onStatus = () => {}) {
  onStatus('Loading configuration…');
  const [cfg, heads] = await Promise.all([
    fetchOk(new URL('config.json', ROOT)).then((r) => r.json()),
    fetchOk(new URL('heads.json', ROOT)).then((r) => r.json()),
  ]);
  ort.env.wasm.wasmPaths = new URL('vendor/', ROOT).href;
  ort.env.wasm.numThreads = 1; // no cross-origin isolation needed on a static host
  onStatus('Starting the image library (opencv.js)…');
  const cv = await withTimeout(getCv(), 60000, 'opencv.js did not start within 60 s');
  const base = cfg.model_base_url.startsWith('http') ? cfg.model_base_url : new URL(cfg.model_base_url, ROOT).href;
  const sessions = {};
  for (const [i, s] of cfg.seeds.entries()) {
    const label = cfg.seeds.length > 1 ? ` ${i + 1}/${cfg.seeds.length}` : '';
    const bytes = await download(base + cfg.model_files[s], (got, total) =>
      onStatus(`Downloading model${label}: ${mb(got)}${total ? ' / ' + mb(total) : ''} MB…`));
    onStatus(`Preparing model${label}…`);
    sessions[s] = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  }
  onStatus('Ready');
  return { cfg, heads, sessions, cv };
}

const mb = (b) => (b / 1048576).toFixed(0);

async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} for ${url}`);
  return r;
}

// Streams a file so the page can show progress; returns its bytes.
async function download(url, onProgress) {
  let r;
  try { r = await fetch(url); } catch (e) {
    throw new Error(`Could not download ${url} (network or CORS error: ${e.message})`);
  }
  if (!r.ok) throw new Error(`${r.status} ${r.statusText} for ${url}`);
  const total = Number(r.headers.get('content-length')) || 0;
  if (!r.body || !r.body.getReader) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader();
  const chunks = []; let got = 0; let last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    if (got - last > 2 * 1048576) { onProgress(got, total); last = got; }
  }
  onProgress(got, total);
  const out = new Uint8Array(got); let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

function withTimeout(promise, ms, message) {
  return Promise.race([promise, new Promise((_, rej) => setTimeout(() => rej(new Error(message)), ms))]);
}

// opencv.js builds differ: `cv` may be a ready module, a Promise, a thenable module factory
// result, or a module whose runtime is still initialising. Handle all of them.
export async function getCv() {
  let c = window.cv;
  for (let i = 0; !c && i < 1200; i++) { await new Promise((r) => setTimeout(r, 50)); c = window.cv; }
  if (!c) throw new Error('opencv.js did not load (check web/vendor/opencv.js)');
  if (typeof c === 'function' && !c.Mat) c = c();          // factory build
  if (c && typeof c.then === 'function' && !c.Mat) {        // Promise or thenable module
    // wrap the result: resolving with a thenable module would make the Promise wait forever
    const box = await new Promise((resolve) => c.then((m) => resolve({ m })));
    c = box.m;
  }
  if (!c.Mat) {                                              // runtime still initialising
    await new Promise((resolve) => {
      const prev = c.onRuntimeInitialized;
      c.onRuntimeInitialized = () => { if (prev) prev(); resolve(); };
      const poll = setInterval(() => { if (c.Mat) { clearInterval(poll); resolve(); } }, 100);
    });
  }
  // a ready module must not stay thenable, or awaiting/returning it never settles
  if (typeof c.then === 'function') { try { delete c.then; } catch (e) { c.then = undefined; } }
  window.cv = c;
  return c;
}

// ---------------------------------------------------------------- preprocessing (= preprocess_array)
export function preprocess(cv, imgEl, cfg, previewCanvas) {
  const canvas = document.createElement('canvas');
  canvas.width = imgEl.naturalWidth; canvas.height = imgEl.naturalHeight;
  canvas.getContext('2d').drawImage(imgEl, 0, 0);
  const mats = [];
  const keep = (m) => { mats.push(m); return m; };
  try {
    const rgba = keep(cv.imread(canvas));
    const rgb = keep(new cv.Mat()); cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
    const gray = keep(new cv.Mat()); cv.cvtColor(rgb, gray, cv.COLOR_RGB2GRAY);
    // bounding box of pixels brighter than 7 (crop_black_borders)
    const { rows, cols } = gray; const d = gray.data;
    let r0 = rows, r1 = -1, c0 = cols, c1 = -1;
    for (let r = 0; r < rows; r++) {
      const off = r * cols;
      for (let c = 0; c < cols; c++) {
        if (d[off + c] > 7) { if (r < r0) r0 = r; if (r > r1) r1 = r; if (c < c0) c0 = c; if (c > c1) c1 = c; }
      }
    }
    const cropped = r1 >= 0 ? keep(rgb.roi(new cv.Rect(c0, r0, c1 - c0 + 1, r1 - r0 + 1))) : rgb;
    const size = cfg.img_size;
    const resized = keep(new cv.Mat()); cv.resize(cropped, resized, new cv.Size(size, size), 0, 0, cv.INTER_AREA);
    const lab = keep(new cv.Mat()); cv.cvtColor(resized, lab, cv.COLOR_RGB2Lab);
    const planes = new cv.MatVector(); cv.split(lab, planes);
    const clahe = new cv.CLAHE(2.0, new cv.Size(8, 8));
    const l = keep(planes.get(0)); const lEq = keep(new cv.Mat()); clahe.apply(l, lEq);
    planes.set(0, lEq);
    const merged = keep(new cv.Mat()); cv.merge(planes, merged);
    const out = keep(new cv.Mat()); cv.cvtColor(merged, out, cv.COLOR_Lab2RGB);
    planes.delete(); clahe.delete();
    if (previewCanvas) cv.imshow(previewCanvas, out);
    // HWC uint8 -> CHW float32, ImageNet normalisation
    const px = out.data; const n = size * size; const chw = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      for (let ch = 0; ch < 3; ch++) chw[ch * n + i] = (px[i * 3 + ch] / 255 - cfg.mean[ch]) / cfg.std[ch];
    }
    return chw;
  } finally {
    mats.forEach((m) => { try { m.delete(); } catch (e) { /* already freed */ } });
  }
}

// ---------------------------------------------------------------- model pieces
export async function features(sessions, seed, chw, size) {
  const t = new ort.Tensor('float32', chw, [1, 3, size, size]);
  const out = await sessions[seed].run({ input: t });
  return out.features.data;
}

export function softmax(z, T = 1) {
  const m = Math.max(...z.map((v) => v / T));
  const e = z.map((v) => Math.exp(v / T - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

function linear(f, head, mask, scale) {
  return head.W.map((row, k) => {
    let acc = head.b[k];
    for (let j = 0; j < row.length; j++) acc += row[j] * f[j] * (mask ? mask[j] * scale : 1);
    return acc;
  });
}

function mulberry32(a) {
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

const entropy = (p) => -p.reduce((a, v) => a + v * Math.log(v + 1e-12), 0);

// ---------------------------------------------------------------- the deployed method (= Bundle.methods)
export async function predict(state, chw) {
  const { cfg, heads, sessions } = state;
  const samples = [];
  if (cfg.method === 'Deep Ensemble') {
    for (const s of cfg.seeds) samples.push(softmax(linear(await features(sessions, s, chw, cfg.img_size), heads[s])));
  } else if (cfg.method === 'MC-Dropout') {
    const s = cfg.seeds[0]; const f = await features(sessions, s, chw, cfg.img_size);
    const rand = mulberry32(12345); const scale = 1 / (1 - cfg.p_drop);
    for (let t = 0; t < cfg.mc_passes; t++) {
      const mask = Array.from(f, () => (rand() >= cfg.p_drop ? 1 : 0));
      samples.push(softmax(linear(f, heads[s], mask, scale)));
    }
  } else {
    const s = cfg.seeds[0]; const T = cfg.method === 'Temp Scaling' ? cfg.temperature : 1;
    samples.push(softmax(linear(await features(sessions, s, chw, cfg.img_size), heads[s]), T));
  }
  const p = [0, 1, 2, 3, 4].map((k) => samples.reduce((a, q) => a + q[k], 0) / samples.length);
  const total = entropy(p);
  const scores = { maxprob: 1 - Math.max(...p), entropy: total,
    mi: total - samples.reduce((a, q) => a + entropy(q), 0) / samples.length };
  const unc = scores[cfg.score];
  const pRef = p[2] + p[3] + p[4];
  const reasons = [];
  if (pRef >= cfg.t_ref) reasons.push(`probability of referable DR ${(100 * pRef).toFixed(0)}% is at or above the ${(100 * cfg.t_ref).toFixed(0)}% threshold`);
  if (unc >= cfg.t_unc) reasons.push(`model uncertainty ${unc.toFixed(3)} is at or above ${cfg.t_unc.toFixed(3)}`);
  return { p, pRef, unc, refer: reasons.length > 0, reasons };
}

// deterministic per-seed probabilities, used by the parity page
export async function perSeedProbs(state, chw) {
  const out = {};
  for (const s of state.cfg.seeds) {
    out[s] = softmax(linear(await features(state.sessions, s, chw, state.cfg.img_size), state.heads[s]));
  }
  return out;
}
