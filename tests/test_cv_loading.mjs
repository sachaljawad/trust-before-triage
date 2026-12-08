// Every way an opencv.js build can signal readiness must resolve (a thenable module used to hang the page).

globalThis.ort = { env: { wasm: {} } };
const core = await import(new URL('../web/core.js', import.meta.url).href);
const mk = () => ({ Mat: function () {} });
const variants = {
  ready: () => mk(),
  promise: () => Promise.resolve(mk()),
  thenableSelf: () => { const m = { }; m.then = (cb) => { setTimeout(() => { m.Mat = function () {}; cb(m); }, 30); return m; }; return m; },
  initialising: () => { const m = {}; setTimeout(() => { m.Mat = function () {}; m.onRuntimeInitialized && m.onRuntimeInitialized(); }, 50); return m; },
  initSilent: () => { const m = {}; setTimeout(() => { m.Mat = function () {}; }, 50); return m; },
  lateScript: null,
};
for (const [name, make] of Object.entries(variants)) {
  globalThis.window = {};
  if (make) window.cv = make(); else setTimeout(() => { window.cv = mk(); }, 120);
  const c = await Promise.race([core.getCv(), new Promise((_, r) => setTimeout(() => r(new Error('TIMEOUT')), 3000))]);
  if (typeof c.Mat !== 'function') { console.error(name, 'FAIL'); process.exit(1); } console.log(name.padEnd(14), 'ok');
}
