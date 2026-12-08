import { loadAll, preprocess, predict } from './core.js';

const $ = (id) => document.getElementById(id);
let state = null;

async function init() {
  try {
    state = await loadAll((m) => { $('status').textContent = m; });
    $('status').textContent = `Ready · ${state.cfg.backbone} · ${state.cfg.method}`;
    $('status').classList.add('ok');
    $('method').textContent = `${state.cfg.method} (${state.cfg.backbone}, score: ${state.cfg.score})`;
    loadSampleList();
  } catch (e) {
    $('status').textContent = `Could not load the model: ${e.message}`;
    $('status').classList.add('err');
    console.error(e);
  }
}

async function loadSampleList() {
  try {
    const ex = await fetch('samples/expected.json').then((r) => r.json());
    const names = Object.keys(ex.expected).slice(0, 4);
    $('samples').innerHTML = '<span>Or try a sample (IDRiD, CC BY 4.0):</span>' +
      names.map((n, i) => `<button data-src="samples/${n}">Sample ${i + 1}</button>`).join('');
    $('samples').querySelectorAll('button').forEach((b) => b.addEventListener('click', () => run(b.dataset.src)));
  } catch (e) { /* samples are optional */ }
}

function run(src) {
  if (!state) return;
  const img = $('orig');
  img.onload = async () => {
    $('status').textContent = 'Analysing…';
    await new Promise((r) => setTimeout(r, 20));
    const t0 = performance.now();
    const chw = preprocess(state.cv, img, state.cfg, $('prep'));
    const r = await predict(state, chw);
    render(r);
    $('status').textContent = `Done in ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  };
  img.src = src;
}

function render(r) {
  $('result').classList.remove('hidden');
  const d = $('decision');
  d.className = 'decision ' + (r.refer ? 'refer' : 'auto');
  d.innerHTML = r.refer
    ? `<strong>Refer to an eye specialist</strong><span>Because ${r.reasons.join(' and ')}.</span>`
    : '<strong>No referable DR detected with acceptable certainty</strong><span>Routine rescreening per local guidelines.</span>';
  $('pref').textContent = `${(100 * r.pRef).toFixed(1)}%`;
  $('unc').textContent = `${r.unc.toFixed(3)} (refer at ≥ ${state.cfg.t_unc.toFixed(3)})`;
  $('bars').innerHTML = state.cfg.grades.map((g, k) =>
    `<div class="bar"><span>${g}</span><div><i style="width:${(100 * r.p[k]).toFixed(1)}%"></i></div><b>${(100 * r.p[k]).toFixed(1)}%</b></div>`).join('');
}

const fileInput = $('file');
fileInput.addEventListener('change', () => { if (fileInput.files[0]) run(URL.createObjectURL(fileInput.files[0])); });
const drop = $('drop');
['dragover', 'dragenter'].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((e) => drop.addEventListener(e, () => drop.classList.remove('over')));
drop.addEventListener('drop', (ev) => { ev.preventDefault(); const f = ev.dataTransfer.files[0]; if (f) run(URL.createObjectURL(f)); });

init();
