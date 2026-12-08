import { loadAll, preprocess, predict } from './core.js';

const $ = (id) => document.getElementById(id);
const pct = (v, d = 0) => `${(100 * v).toFixed(d)} %`;
let state = null;
let busy = false;
let truth = {};          // specialist grades of the sample photos, if known
let currentSample = null;

// Scale for drawing an uncertainty score as a fraction of a ring / bar.
const uncMax = (score) => (score === 'entropy' || score === 'mi' ? Math.log(5) : 0.8);

async function init() {
  setControls(false);
  try {
    state = await loadAll((m) => { $('status').textContent = m; });
    const c = state.cfg;
    $('status').textContent = 'Ready. Choose a photo or try a sample.';
    document.querySelectorAll('[data-cfg="t_ref"]').forEach((el) => { el.textContent = pct(c.t_ref); });
    document.querySelectorAll('[data-cfg="t_unc"]').forEach((el) => { el.textContent = `${c.t_unc.toFixed(3)} (${scoreName(c.score)})`; });
    $('modelInfo').textContent = `Model: ${c.backbone === 'convnext_t' ? 'ConvNeXt-Tiny' : 'EfficientNet-B0'}, ${c.method}, version ${c.version}`;
    await loadSamples();
    setControls(true);
  } catch (e) {
    $('status').textContent = `The model could not load: ${e.message}. Reload the page to try again.`;
    $('status').classList.add('err');
    console.error(e);
  }
}

function scoreName(s) {
  return { maxprob: '1 minus the top-grade probability', entropy: 'entropy', mi: 'mutual information' }[s] || s;
}

function setControls(on) {
  document.querySelector('label[for="file"]').setAttribute('aria-disabled', String(!on));
  $('file').disabled = !on;
  document.querySelectorAll('#samples button').forEach((b) => { b.disabled = !on; });
}

async function loadSamples() {
  try {
    const ex = await fetch('samples/expected.json').then((r) => r.json());
    truth = ex.specialist_grade || {};
    const names = Object.keys(ex.expected);
    $('samples').innerHTML = '<span>or try a sample:</span>' +
      names.map((n, i) => `<button type="button" data-src="samples/${n}" aria-label="Sample photo ${i + 1} from IDRiD"${i >= 4 ? ' hidden' : ''}>${i + 1}</button>`).join('') +
      (names.length > 4 ? `<button type="button" class="more" id="moreSamples">Show all ${names.length}</button>` : '');
    const more = $('moreSamples');
    if (more) more.addEventListener('click', () => { $('samples').querySelectorAll('button[hidden]').forEach((b) => { b.hidden = false; }); more.remove(); });
    $('samples').querySelectorAll('button[data-src]').forEach((b) => b.addEventListener('click', () => run(b.dataset.src, b.dataset.src.split('/').pop())));
  } catch (e) { /* samples are optional */ }
}

function run(src, sampleName = null) {
  if (!state || busy) return;
  busy = true;
  currentSample = sampleName;
  const img = $('orig');
  img.onerror = () => { busy = false; $('status').textContent = 'That file could not be opened as an image. Use a JPG or PNG fundus photo.'; };
  img.onload = async () => {
    $('status').textContent = 'Analysing the photo…';
    await new Promise((r) => setTimeout(r, 30));
    try {
      const t0 = performance.now();
      const chw = preprocess(state.cv, img, state.cfg, $('prep'));
      const r = await predict(state, chw);
      showView('model');
      render(r);
      $('status').textContent = `Analysed in ${((performance.now() - t0) / 1000).toFixed(1)} s, on this device.`;
    } catch (e) {
      $('status').textContent = `The photo could not be analysed: ${e.message}`;
      console.error(e);
    } finally { busy = false; }
  };
  img.src = src;
}

function showView(which) {
  const model = which === 'model';
  $('prep').hidden = !model; $('orig').hidden = model; $('fieldEmpty').hidden = true;
  $('orig').alt = model ? '' : 'The uploaded fundus photograph';
  const t = $('viewToggle');
  t.hidden = false; t.setAttribute('aria-pressed', String(!model));
  t.textContent = model ? 'Show the original photo' : 'Show what the model sees';
}

function render(r) {
  const c = state.cfg;
  const uMax = uncMax(c.score);
  const uFrac = Math.min(r.unc / uMax, 1);
  const tUncFrac = Math.min(c.t_unc / uMax, 1);

  // ring
  const lens = $('lens');
  lens.classList.add('has-result');
  $('ringRef').classList.toggle('refer', r.pRef >= c.t_ref);
  $('ringRef').setAttribute('stroke-dasharray', `${(100 * r.pRef).toFixed(2)} 100`);
  $('ringUnc').setAttribute('stroke-dasharray', `${(100 * uFrac).toFixed(2)} 100`);
  $('tickRef').setAttribute('transform', `rotate(${360 * c.t_ref} 200 200)`);
  $('tickUnc').setAttribute('transform', `rotate(${360 * tUncFrac} 200 200)`);
  $('ringKey').hidden = false;
  lens.setAttribute('aria-label', `Result: ${pct(r.pRef)} chance of referable retinopathy. Press Enter to choose another photo.`);

  // decision
  $('decision').classList.toggle('refer', r.refer);
  $('decision-title').textContent = r.refer ? 'Refer to an eye specialist' : 'No referable retinopathy found';
  const why = [];
  if (r.pRef >= c.t_ref) why.push(`the chance of grade 2 or above (${pct(r.pRef)}) is at or above the ${pct(c.t_ref)} threshold`);
  if (r.unc >= c.t_unc) why.push(`the model is too uncertain about this photo (${r.unc.toFixed(3)}, threshold ${c.t_unc.toFixed(3)})`);
  $('decision-why').textContent = r.refer
    ? `Referred because ${why.join(', and ')}.`
    : 'The chance of referable disease is below the threshold and the model is confident. Rescreen at the usual interval.';

  // meters
  $('prefVal').textContent = pct(r.pRef);
  $('prefBar').style.width = `${(100 * r.pRef).toFixed(2)}%`;
  $('prefBar').classList.toggle('over', r.pRef >= c.t_ref);
  $('prefTick').style.left = `${(100 * c.t_ref).toFixed(2)}%`;
  $('prefNote').textContent = `Refers at ${pct(c.t_ref)} or more (the tick).`;
  $('uncVal').textContent = r.unc.toFixed(3);
  $('uncBar').style.width = `${(100 * uFrac).toFixed(2)}%`;
  $('uncTick').style.left = `${(100 * tUncFrac).toFixed(2)}%`;
  $('uncNote').textContent = `Measured as ${scoreName(c.score)}. Refers at ${c.t_unc.toFixed(3)} or more (the tick).`;

  // grades
  $('grades').innerHTML = c.grades.map((g, k) => {
    const label = g.replace(/^\d\s*/, '');
    return `<li class="${k >= 2 ? 'ref' : ''}"><span>Grade ${k}: ${label}</span><span class="g-bar"><i style="width:${(100 * r.p[k]).toFixed(1)}%"></i></span><b>${pct(r.p[k])}</b></li>`;
  }).join('');

  // ground truth, shown only for sample photos whose specialist grade is known
  const g = currentSample != null ? truth[currentSample] : undefined;
  const tEl = $('truth');
  if (g === undefined) { tEl.hidden = true; } else {
    const truthRefer = g >= 2;
    const agree = truthRefer === r.refer;
    tEl.hidden = false;
    tEl.className = 'truth ' + (agree ? 'agree' : 'disagree');
    tEl.textContent = `Specialist grade for this sample: ${g} (${truthRefer ? 'referable' : 'not referable'}). ` +
      (agree ? 'The screen\'s decision matches.' : (r.refer ? 'The screen referred a patient who did not need it (a safe error).' : 'The screen missed a referable case.'));
  }

  const res = $('result');
  res.hidden = false;
  if (res.getBoundingClientRect().top > innerHeight * 0.8) {
    res.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
  }
}

// ---------------------------------------------------------------- inputs
const fileInput = $('file');
fileInput.addEventListener('change', () => { if (fileInput.files[0]) run(URL.createObjectURL(fileInput.files[0]), null); fileInput.value = ''; });
const lensEl = $('lens');
lensEl.addEventListener('click', () => { if (state && !busy) fileInput.click(); });
lensEl.addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && state && !busy) { e.preventDefault(); fileInput.click(); } });
['dragover', 'dragenter'].forEach((ev) => lensEl.addEventListener(ev, (e) => { e.preventDefault(); lensEl.classList.add('over'); }));
['dragleave', 'drop'].forEach((ev) => lensEl.addEventListener(ev, () => lensEl.classList.remove('over')));
lensEl.addEventListener('drop', (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) run(URL.createObjectURL(f), null); });
$('viewToggle').addEventListener('click', () => showView($('prep').hidden ? 'model' : 'orig'));

init();
