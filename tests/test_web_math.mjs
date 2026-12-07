// Checks the browser method maths in web/core.js against a NumPy reference fixture.
// Run: python tests/make_js_fixture.py && node tests/test_web_math.mjs
import fs from 'fs';
import path from 'path';
import { fileURLToPath, pathToFileURL } from 'url';
const here = path.dirname(fileURLToPath(import.meta.url));
globalThis.window = {};
globalThis.ort = { Tensor: class { constructor(t, d) { this.data = d; } }, env: { wasm: {} } };
const { predict } = await import(pathToFileURL(path.join(here, '..', 'web', 'core.js')).href);
const fx = JSON.parse(fs.readFileSync(path.join(here, 'js_fixture.json')));
let worst = 0;
for (const [method, ref] of Object.entries(fx.expected)) {
  const cfg = { ...fx.cfg, method, seeds: method === 'Deep Ensemble' ? ['42', '123', '2024'] : ['42'] };
  const sessions = Object.fromEntries(Object.keys(fx.feats).map((s) => [s, { run: async () => ({ features: { data: Float32Array.from(fx.feats[s]) } }) }]));
  const r = await predict({ cfg, heads: fx.heads, sessions }, new Float32Array(3));
  const d = Math.max(...ref.map((v, k) => Math.abs(v - r.p[k])));
  worst = Math.max(worst, d);
  console.log(`${method.padEnd(14)} max|JS-Py| = ${d.toExponential(2)}`);
}
if (worst > 1e-6) { console.error('JS/Python mismatch'); process.exit(1); }
console.log('web/core.js matches the Python methods');
