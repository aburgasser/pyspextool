// Page styles and interactive spectrum viewer for the pyspextool QA page. Needs D3 version 7.

// Page style: the buttons at the top set data-style on <html>, which qa.css uses.
// The choice is remembered in this browser; otherwise the page's own default is used.
const STYLE_KEY = 'pyspextool-qa-style', STYLES = ['bright', 'dark', 'compact'];

function setStyle(name) {
  document.documentElement.dataset.style = name;
  document.querySelectorAll('[data-set-style]').forEach(b => b.setAttribute('aria-pressed', b.dataset.setStyle === name));
}

// runs in <head>, before anything is drawn, so the page does not flash the default style
try {
  const saved = localStorage.getItem(STYLE_KEY);
  if (STYLES.includes(saved)) document.documentElement.dataset.style = saved;
} catch (err) { /* storage is blocked: use the default */ }

document.addEventListener('DOMContentLoaded', () => {
  setStyle(document.documentElement.dataset.style);
  document.querySelectorAll('[data-set-style]').forEach(b => b.addEventListener('click', () => {
    setStyle(b.dataset.setStyle);
    try { localStorage.setItem(STYLE_KEY, b.dataset.setStyle); } catch (err) { /* not remembered */ }
  }));
});


// Spectrum viewer.
// Each <div class="specview" data-src="..." data-key="..."> starts with the PNG inside it.
// When it scrolls into view its data file is loaded and the PNG is replaced by a plot.
// Data files are scripts, not CSV, because browsers block fetch() on pages opened from disk.

const SV = {
  width: 960, height: 400, margin: {top: 42, right: 16, bottom: 44, left: 64},
  bands: [['Z', 0.95, 1.12], ['J', 1.12, 1.35], ['H', 1.42, 1.80], ['K', 1.95, 2.45], ['L', 2.87, 4.15], ['M', 4.55, 5.30]],
  telluric: [[1.35, 1.42], [1.80, 1.95], [2.50, 2.87], [4.15, 4.55]]   // strongest H2O and CO2 absorption
};

function svSetup(div) {
  const key = div.dataset.key;
  const start = () => {
    try { svDraw(div, window.QA_SPECTRA[key]); }
    catch (err) { console.error('Spectrum viewer failed for ' + key + '; keeping the image', err); }
  };
  if (window.QA_SPECTRA && window.QA_SPECTRA[key]) { start(); return; }
  const s = document.createElement('script');
  s.src = div.dataset.src;
  s.onload = start;
  document.head.appendChild(s);
}

function svDraw(div, spec) {
  if (!spec || typeof d3 === 'undefined') return;   // keep the PNG
  const m = SV.margin, W = SV.width, H = SV.height, id = 'clip-' + div.dataset.key.replace(/[^\w-]/g, '_');
  const final = spec.series.filter(s => s.kind === 'final');
  const full = [d3.min(final, s => d3.min(s.x)), d3.max(final, s => d3.max(s.x))];
  const state = {mode: 'flux', unc: true, telluric: true, hlines: false, order: false, exposure: false, x: full,
    y: {flux: [null, null], snr: [null, null]}};   // fixed vertical limits; null means automatic

  const root = d3.create('div').attr('class', 'sv');

  // controls
  const bar = root.append('div').attr('class', 'sv-bar');
  const zoomTo = r => { state.x = r; draw(); };
  bar.append('button').text('Full range').on('click', () => zoomTo(full));
  SV.bands.filter(b => b[1] < full[1] && b[2] > full[0]).forEach(b =>
    bar.append('button').text(b[0]).on('click', () => zoomTo([Math.max(b[1], full[0]), Math.min(b[2], full[1])])));
  bar.append('span').attr('class', 'sv-gap');
  const modeBtn = bar.append('button').text('Show S/N').on('click', () => {
    state.mode = state.mode === 'flux' ? 'snr' : 'flux';
    modeBtn.text(state.mode === 'flux' ? 'Show S/N' : 'Show flux');
    draw();
  });
  const toggle = (name, label) => {
    const l = bar.append('label');
    l.append('input').attr('type', 'checkbox').property('checked', state[name])
      .on('change', e => { state[name] = e.target.checked; draw(); });
    l.append('span').text(' ' + label);
  };
  toggle('unc', 'Uncertainty');
  toggle('telluric', 'Telluric bands');
  if (spec.hlines.length) toggle('hlines', 'H I lines');
  if (spec.series.some(s => s.kind === 'order')) toggle('order', 'Orders');
  if (spec.series.some(s => s.kind === 'exposure')) toggle('exposure', spec.exposures || 'Individual exposures');

  // vertical limits, in the units of the axis; an empty box is automatic
  const ybar = root.append('div').attr('class', 'sv-bar');
  const yname = ybar.append('span');
  const ybox = ['minimum', 'maximum'].map((name, i) => {
    if (i) ybar.append('span').text('to');
    return ybar.append('input').attr('type', 'number').attr('step', 'any').on('change', () => {
      const r = ybox.map(b => b.node().value === '' ? null : +b.node().value);
      fixY(r);
    });
  });
  ybar.append('button').text('Auto scale').on('click', () => fixY([null, null]));
  const yerr = ybar.append('span').attr('role', 'status');
  const fixY = r => {
    const auto = limits(), lo = r[0] === null ? auto[0] : r[0], hi = r[1] === null ? auto[1] : r[1];
    if (lo >= hi) { yerr.text('The minimum must be below the maximum.'); return; }
    state.y[state.mode] = r;
    draw();
  };

  // plot
  const svg = root.append('svg').attr('viewBox', [0, 0, W, H]).attr('role', 'img').attr('aria-label', 'Spectrum ' + spec.title);
  svg.append('clipPath').attr('id', id).append('rect')
    .attr('x', m.left).attr('y', m.top).attr('width', W - m.left - m.right).attr('height', H - m.top - m.bottom);
  const x = d3.scaleLinear().range([m.left, W - m.right]);
  const y = d3.scaleLinear().range([H - m.bottom, m.top]);
  const body = svg.append('g').attr('clip-path', `url(#${id})`);
  const gTell = body.append('g'), zero = body.append('line').attr('class', 'sv-zero').attr('x1', m.left).attr('x2', W - m.right), gLines = body.append('g'), gBack = body.append('g'), gFinal = body.append('g');
  const gLabels = svg.append('g').attr('class', 'sv-olabel'), gHI = svg.append('g').attr('class', 'sv-hlabel');
  const olab = svg.append('text').attr('class', 'sv-olabel').attr('x', m.left - 8).attr('y', m.top - 26).attr('text-anchor', 'end').text('Order');
  const gx = svg.append('g').attr('class', 'sv-axis').attr('transform', `translate(0,${H - m.bottom})`);
  const gy = svg.append('g').attr('class', 'sv-axis').attr('transform', `translate(${m.left},0)`);
  svg.append('text').attr('x', (W + m.left - m.right) / 2).attr('y', H - 8).attr('text-anchor', 'middle').text('Wavelength (\u00b5m)');
  const ylab = svg.append('text').attr('transform', `translate(16,${(H - m.bottom + m.top) / 2}) rotate(-90)`).attr('text-anchor', 'middle');
  const cross = svg.append('g').style('display', 'none').attr('pointer-events', 'none');
  cross.append('line').attr('y1', m.top).attr('y2', H - m.bottom).attr('class', 'sv-cross');
  cross.append('circle').attr('r', 4).attr('class', 'sv-dot');
  const readout = root.append('div').attr('class', 'sv-readout');
  const hint = 'Drag across the plot to zoom, or along the vertical axis to set its range. Double-click either to reset. Move the pointer to read values.';
  readout.text(hint);

  const val = (s, i) => {
    if (s.f[i] === null) return null;
    if (state.mode === 'flux') return s.f[i];
    return s.u[i] > 0 ? s.f[i] / s.u[i] : null;
  };
  const line = s => d3.line().defined(i => val(s, i) !== null).x(i => x(s.x[i])).y(i => y(val(s, i)))(d3.range(s.x.length));
  const band = s => d3.area().defined(i => s.f[i] !== null && s.u[i] !== null)
    .x(i => x(s.x[i])).y0(i => y(s.f[i] - s.u[i])).y1(i => y(s.f[i] + s.u[i]))(d3.range(s.x.length));
  const inTelluric = w => SV.telluric.some(b => w > b[0] && w < b[1]);

  function limits() {
    // scale to the visible points, without the telluric bands and points far noisier than the rest;
    // in the full view also ignore the most extreme 0.5%
    let v = [], all = [];
    const inView = [];
    final.forEach(s => s.x.forEach((w, i) => { if (w >= state.x[0] && w <= state.x[1] && !inTelluric(w) && s.u[i] !== null) inView.push(s.u[i]); }));
    const maxUnc = 5 * d3.median(inView);
    final.forEach(s => s.x.forEach((w, i) => {
      if (w < state.x[0] || w > state.x[1]) return;
      const q = val(s, i);
      if (q !== null) { all.push(q); if (!inTelluric(w) && !(s.u[i] > maxUnc)) v.push(q); }
    }));
    if (v.length < 10) v = all;
    if (!v.length) return [0, 1];
    v.sort(d3.ascending);
    const q = state.x === full ? 0.005 : 0;
    let lo = d3.quantileSorted(v, q), hi = d3.quantileSorted(v, 1 - q);
    const pad = 0.12 * (hi - lo || Math.abs(hi) || 1);
    lo -= pad; hi += pad;
    if (state.x === full || state.mode === 'snr') lo = Math.min(lo, -0.04 * hi);   // keep the zero line in view
    return [lo, hi];
  }

  function drawLines() {
    // mark every H I line in view; label the strongest first and skip labels that would overlap
    const vis = state.hlines ? spec.hlines.filter(l => l.x > state.x[0] && l.x < state.x[1]) : [];
    gLines.selectAll('line').data(vis).join('line').attr('class', 'sv-hline')
      .attr('x1', l => x(l.x)).attr('x2', l => x(l.x)).attr('y1', m.top).attr('y2', H - m.bottom);
    const placed = [];
    vis.slice().sort((a, b) => a.n - b.n).forEach(l => {
      if (placed.every(p => Math.abs(x(p.x) - x(l.x)) > 34)) placed.push(l);
    });
    gHI.selectAll('text').data(placed).join('text').attr('text-anchor', 'middle')
      .attr('x', l => x(l.x)).attr('y', m.top - 7).text(l => l.name);
  }

  function draw() {
    const auto = limits(), fixed = state.y[state.mode];
    x.domain(state.x); y.domain(auto.map((v, i) => fixed[i] === null ? v : fixed[i]));
    // a limit fixed on one side only can end up beyond the automatic one after zooming; keep the axis the right way up
    if (y.domain()[0] >= y.domain()[1]) y.domain(fixed[0] === null ? [fixed[1] - 1, fixed[1]] : [fixed[0], fixed[0] + 1]);
    yname.text(state.mode === 'flux' ? spec.ylabel.split(' ')[0] + ' from' : 'S/N from');
    yerr.text('');
    ybox.forEach((b, i) => b.property('value', fixed[i] === null ? '' : fixed[i]).attr('placeholder', d3.format('.3~g')(auto[i]))
      .attr('aria-label', (i ? 'Maximum' : 'Minimum') + ' of the vertical axis'));
    zero.style('display', y.domain()[0] < 0 && y.domain()[1] > 0 ? null : 'none').attr('y1', y(0)).attr('y2', y(0));
    gx.call(d3.axisBottom(x).ticks(10)); gy.call(d3.axisLeft(y).ticks(6));
    ylab.text(state.mode === 'flux' ? spec.ylabel : 'Signal to noise per pixel');
    gTell.selectAll('rect').data(state.telluric ? SV.telluric : []).join('rect')
      .attr('x', b => x(b[0])).attr('width', b => x(b[1]) - x(b[0])).attr('y', m.top).attr('height', H - m.top - m.bottom).attr('class', 'sv-telluric');
    drawLines();
    const back = spec.series.filter(s => (s.kind === 'order' && state.order) || (s.kind === 'exposure' && state.exposure));
    gBack.selectAll('path').data(back).join('path')
      .attr('class', s => s.kind === 'order' ? 'sv-order' + s.order % 2 : 'sv-exposure').attr('d', line);
    const f = gFinal.selectAll('g').data(final).join(e => { const g = e.append('g'); g.append('path').attr('class', 'sv-unc'); g.append('path').attr('class', 'sv-final'); return g; });
    f.select('.sv-unc').attr('d', s => state.unc && state.mode === 'flux' ? band(s) : null);
    f.select('.sv-final').attr('d', line);
    // label each order at the middle of its visible part; also when the final spectrum is itself split into orders
    const lab = (state.order ? spec.series.filter(s => s.kind === 'order') : final.filter(s => s.order !== null)).map(s =>
      ({o: s.order, a: Math.max(s.x[0], state.x[0]), b: Math.min(s.x[s.x.length - 1], state.x[1])})).filter(d => d.b > d.a);
    gLabels.selectAll('text').data(lab).join('text').attr('text-anchor', 'middle')
      .attr('x', d => x((d.a + d.b) / 2)).attr('y', m.top - 26).text(d => d.o);
    gLabels.selectAll('title').data([0]).join('title').text('Order numbers');
    olab.style('display', lab.length ? null : 'none');
    cross.style('display', 'none');
  }

  // drag to zoom, double-click to reset, hover to read
  const brush = d3.brushX().extent([[m.left, m.top], [W - m.right, H - m.bottom]]).on('end', e => {
    if (!e.selection) return;
    const r = e.selection.map(x.invert);
    gBrush.call(brush.move, null);
    if (e.selection[1] - e.selection[0] > 4) zoomTo(r);
  });
  const gBrush = svg.append('g').call(brush);
  gBrush.on('dblclick', () => zoomTo(full))
    .on('pointermove', e => {
      const w = x.invert(d3.pointer(e, svg.node())[0]);
      let best = null;
      final.forEach(s => {
        const i = d3.bisectCenter(s.x, w);
        if (val(s, i) !== null && (!best || Math.abs(s.x[i] - w) < Math.abs(best.s.x[best.i] - w))) best = {s, i};
      });
      if (!best || best.s.x[best.i] < state.x[0] || best.s.x[best.i] > state.x[1]) { cross.style('display', 'none'); readout.text(hint); return; }
      const {s, i} = best, k = spec.scale;
      cross.style('display', null);
      cross.select('line').attr('x1', x(s.x[i])).attr('x2', x(s.x[i]));
      cross.select('circle').attr('cx', x(s.x[i])).attr('cy', y(val(s, i)));
      const snr = s.u[i] > 0 ? (s.f[i] / s.u[i]).toFixed(0) : 'n/a';
      readout.text(`${s.x[i].toFixed(4)} \u00b5m    ${spec.ylabel.split(" ")[0].toLowerCase()} ${(s.f[i] * k).toExponential(3)}    uncertainty ${s.u[i] === null ? 'n/a' : (s.u[i] * k).toExponential(1)}    S/N ${snr}` + (s.order !== null ? `    order ${s.order}` : ''));
    })
    .on('pointerleave', () => { cross.style('display', 'none'); readout.text(hint); });

  // drag along the vertical axis to set its range, double-click it for automatic
  const ybrush = d3.brushY().extent([[0, m.top], [m.left, H - m.bottom]]).on('end', e => {
    if (!e.selection) return;
    const r = [y.invert(e.selection[1]), y.invert(e.selection[0])], digits = 2 - Math.floor(Math.log10(r[1] - r[0]));
    gYbrush.call(ybrush.move, null);
    if (e.selection[1] - e.selection[0] > 4) fixY(r.map(v => +v.toFixed(Math.min(Math.max(digits, 0), 20))));
  });
  const gYbrush = svg.append('g').call(ybrush).on('dblclick', () => fixY([null, null]));

  draw();
  div.replaceChildren(root.node());
}

document.addEventListener('DOMContentLoaded', () => {
  const obs = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { obs.unobserve(e.target); svSetup(e.target); }
  }), {rootMargin: '300px'});
  document.querySelectorAll('.specview').forEach(d => obs.observe(d));
});
