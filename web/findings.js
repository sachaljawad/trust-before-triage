// Local-recalibration chart: one panel per backbone. Line = mean across the four uncertainty
// methods, band = their min-max spread; reference lines for the locked thresholds and the 95 % target.
// Data: results/recal_<backbone>_idrid.csv (Sens_frozen / Sens_recal, 50 random draws per size).

const N = [25, 50, 100, 200];
const DATA = {
  'EfficientNet-B0': {
    'Deep Ensemble': { frozen: [0.9354, 0.9360, 0.9346, 0.9364], recal: [0.9136, 0.9303, 0.9447, 0.9516] },
    'MC-Dropout': { frozen: [0.9476, 0.9472, 0.9478, 0.9484], recal: [0.9182, 0.9294, 0.9412, 0.9457] },
    'Softmax': { frozen: [0.9320, 0.9319, 0.9333, 0.9333], recal: [0.9139, 0.9276, 0.9403, 0.9474] },
    'Temperature scaling': { frozen: [0.9166, 0.9168, 0.9178, 0.9175], recal: [0.9182, 0.9368, 0.9433, 0.9507] },
  },
  'ConvNeXt-Tiny': {
    'Deep Ensemble': { frozen: [0.9264, 0.9262, 0.9259, 0.9241], recal: [0.9097, 0.9319, 0.9413, 0.9458] },
    'MC-Dropout': { frozen: [0.9079, 0.9078, 0.9062, 0.9077], recal: [0.9064, 0.9323, 0.9394, 0.9544] },
    'Softmax': { frozen: [0.9142, 0.9141, 0.9118, 0.9144], recal: [0.9065, 0.9319, 0.9389, 0.9534] },
    'Temperature scaling': { frozen: [0.9203, 0.9200, 0.9184, 0.9218], recal: [0.9193, 0.9384, 0.9439, 0.9542] },
  },
};
const TARGET = 0.95;
const pc = (v) => `${(100 * v).toFixed(1)} %`;

function panel(title, methods) {
  const W = 460, H = 260, m = { l: 46, r: 64, t: 14, b: 40 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const yMin = 0.89, yMax = 0.965;
  const x = (i) => m.l + (iw * Math.log(N[i] / N[0])) / Math.log(N[N.length - 1] / N[0]);
  const y = (v) => m.t + ih * (1 - (v - yMin) / (yMax - yMin));
  const names = Object.keys(methods);
  const mean = N.map((_, i) => names.reduce((a, k) => a + methods[k].recal[i], 0) / names.length);
  const lo = N.map((_, i) => Math.min(...names.map((k) => methods[k].recal[i])));
  const hi = N.map((_, i) => Math.max(...names.map((k) => methods[k].recal[i])));
  const frozen = names.reduce((a, k) => a + methods[k].frozen.reduce((s, v) => s + v, 0) / N.length, 0) / names.length;

  const ticks = [0.90, 0.92, 0.94, 0.96];
  const band = `M${N.map((_, i) => `${x(i)},${y(hi[i])}`).join('L')}L${N.map((_, i) => `${x(N.length - 1 - i)},${y(lo[N.length - 1 - i])}`).join('L')}Z`;
  const line = `M${N.map((_, i) => `${x(i)},${y(mean[i])}`).join('L')}`;
  const svg = `
  <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}: referable sensitivity after re-tuning on 25, 50, 100 and 200 local photos: ${mean.map(pc).join(', ')} (mean of four methods). Locked thresholds: ${pc(frozen)}.">
    <g class="grid">${ticks.map((t) => `<line x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}"/>`).join('')}</g>
    <g class="axis">
      ${ticks.map((t) => `<text x="${m.l - 8}" y="${y(t) + 4}" text-anchor="end">${Math.round(t * 100)} %</text>`).join('')}
      ${N.map((n, i) => `<text x="${x(i)}" y="${H - m.b + 18}" text-anchor="middle">${n}</text>`).join('')}
      <text x="${m.l + iw / 2}" y="${H - 4}" text-anchor="middle">Labelled local photos used to re-tune</text>
    </g>
    <line class="target" x1="${m.l}" x2="${W - m.r}" y1="${y(TARGET)}" y2="${y(TARGET)}"/>
    <text class="ref-label" x="${W - m.r + 6}" y="${y(TARGET) + 4}" fill="var(--clear)">95 % target</text>
    <line class="frozen" x1="${m.l}" x2="${W - m.r}" y1="${y(frozen)}" y2="${y(frozen)}"/>
    <text class="ref-label" x="${W - m.r + 6}" y="${y(frozen) + 4}" fill="var(--ink-2)">Locked (avg)</text>
    <path class="band-area" d="${band}"/>
    <path class="line" d="${line}"/>
    <line class="cross" id="cross-${title.replace(/\W/g, '')}" y1="${m.t}" y2="${m.t + ih}" visibility="hidden"/>
    ${N.map((_, i) => `<circle class="dot" cx="${x(i)}" cy="${y(mean[i])}" r="4.5"/>`).join('')}
    ${N.map((_, i) => `<rect class="hit" data-i="${i}" x="${x(i) - 28}" y="${m.t}" width="56" height="${ih}" tabindex="0" aria-label="${N[i]} photos: mean ${pc(mean[i])}"/>`).join('')}
  </svg>`;
  const el = document.createElement('div');
  el.className = 'chart';
  el.innerHTML = `<h4>${title}</h4>${svg}`;
  const tip = document.createElement('div');
  tip.className = 'tip'; tip.hidden = true; el.appendChild(tip);
  const cross = el.querySelector('.cross');
  const show = (i, rect) => {
    const box = el.getBoundingClientRect(); const r = rect.getBoundingClientRect();
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
    tip.innerHTML = `<b>${N[i]} local photos</b><br>${names.map((k) => `${k}: ${pc(methods[k].recal[i])}`).join('<br>')}<br>Locked thresholds: ${pc(frozen)}`;
    tip.style.left = `${r.left - box.left + r.width / 2}px`;
    tip.style.top = `${Math.max(24, (y(mean[i]) / H) * el.querySelector('svg').getBoundingClientRect().height)}px`;
    tip.hidden = false;
  };
  const hide = () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden'); };
  el.querySelectorAll('.hit').forEach((r) => {
    const i = Number(r.dataset.i);
    r.addEventListener('mouseenter', () => show(i, r)); r.addEventListener('focus', () => show(i, r));
    r.addEventListener('mouseleave', hide); r.addEventListener('blur', hide);
  });
  return el;
}

function table() {
  const rows = [];
  for (const [bb, methods] of Object.entries(DATA)) {
    for (const [k, v] of Object.entries(methods)) {
      const frozen = v.frozen.reduce((a, b) => a + b, 0) / v.frozen.length;
      rows.push(`<tr><td>${bb}</td><td>${k}</td><td>${pc(frozen)}</td>${v.recal.map((r) => `<td>${pc(r)}</td>`).join('')}</tr>`);
    }
  }
  return `<table><thead><tr><th>Model</th><th>Method</th><th>Locked</th>${N.map((n) => `<th>${n} photos</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table>`;
}

const host = document.getElementById('recalCharts');
if (host) {
  for (const [bb, methods] of Object.entries(DATA)) host.appendChild(panel(bb, methods));
  document.getElementById('recalTable').innerHTML = table();
}
