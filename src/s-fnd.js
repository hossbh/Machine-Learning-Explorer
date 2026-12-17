/* =====================================================================
   Foundations: gradient descent and its variants on loss surfaces, the
   bias–variance trade-off, cross-validation, confusion matrices and
   threshold metrics, ROC and precision–recall curves, and
   regularisation paths
   ===================================================================== */

/* the accent for the current fit, line or threshold (orange in both themes) */
const HOT = '#e0892b';
/* penalties shared with Ridge and lasso (s-reg.js) */
const PEN_O = [['ridge', 'ridge (L2: a disc)'], ['lasso', 'lasso (L1: a diamond)'], ['enet', 'elastic net (half and half)']];
const penA = (k) => (k === 'ridge' ? 0 : k === 'lasso' ? 1 : 0.5);

/* ---------- gradient descent ---------- */
const SURF = {
  ravine: { l: 'a long, narrow ravine', f: (x, y) => { const u = 0.866 * x + 0.5 * y, v = -0.5 * x + 0.866 * y; return 0.5 * (u * u + 100 * v * v); }, d: [-3, 3, -3, 3], s: [-2.6, 1.6], m: [[0, 0]] },
  rosen: { l: 'Rosenbrock’s banana valley', f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2, d: [-2, 2, -1, 3], s: [-1.3, 1.8], m: [[1, 1]] },
  saddle: { l: 'a saddle between two valleys', f: (x, y) => 0.5 * x * x - 0.5 * y * y + 0.06 * y ** 4 + 0.6, d: [-3, 3, -3.4, 3.4], s: [2.6, 0.02], m: [[0, -Math.sqrt(1 / 0.24)], [0, Math.sqrt(1 / 0.24)]] },
  himmel: { l: 'Himmelblau: four valleys', f: (x, y) => ((x * x + y - 11) ** 2 + (x + y * y - 7) ** 2) / 20, d: [-5, 5, -5, 5], s: [-0.3, -0.6], m: [[3, 2], [-2.805, 3.131], [-3.779, -3.283], [3.584, -1.848]] },
  bumpy: { l: 'a bumpy bowl (local minima)', f: (x, y) => 0.12 * (x * x + y * y) - 1.3 * Math.exp(-((x - 1.7) ** 2 + (y - 1.3) ** 2) / 0.8) - 0.9 * Math.exp(-((x + 1.6) ** 2 + (y + 1.1) ** 2) / 0.5) + 0.35 * Math.cos(2.2 * x) * Math.cos(2.2 * y) + 1.6, d: [-3.5, 3.5, -3.5, 3.5], s: [-2.9, 2.6], m: [] },
};
const OPTS = [['gd', 'gradient descent'], ['mom', 'momentum'], ['nes', 'Nesterov'], ['adagrad', 'AdaGrad'], ['rms', 'RMSProp'], ['adam', 'Adam']];
const surfMin = (S) => { if (S.m.length) return Math.min(...S.m.map(([x, y]) => S.f(x, y))); let m = Infinity; for (let i = 0; i <= 120; i++) for (let j = 0; j <= 120; j++) m = Math.min(m, S.f(S.d[0] + ((S.d[1] - S.d[0]) * i) / 120, S.d[2] + ((S.d[3] - S.d[2]) * j) / 120)); return m; };
const sGrad = (S, x, y) => { const h = 1e-5; return [(S.f(x + h, y) - S.f(x - h, y)) / (2 * h), (S.f(x, y + h) - S.f(x, y - h)) / (2 * h)]; };
function optStep(o, S, p, r) {
  const ad = ['adagrad', 'rms', 'adam'].includes(o.k), lr = ad ? p.lrA : p.lr, look = o.k === 'nes' ? [o.x[0] + 0.9 * o.v[0], o.x[1] + 0.9 * o.v[1]] : o.x, g0 = sGrad(S, look[0], look[1]), g = g0.map((v) => v + p.noise * r.norm());
  o.t++; const old = o.x.slice();
  if (o.k === 'gd') o.x = [o.x[0] - lr * g[0], o.x[1] - lr * g[1]];
  else if (o.k === 'mom' || o.k === 'nes') { o.v = [0.9 * o.v[0] - lr * g[0], 0.9 * o.v[1] - lr * g[1]]; o.x = [o.x[0] + o.v[0], o.x[1] + o.v[1]]; }
  else if (o.k === 'adagrad') { o.s = o.s.map((s, i) => s + g[i] * g[i]); o.x = o.x.map((x, i) => x - (lr * g[i]) / (Math.sqrt(o.s[i]) + 1e-8)); }
  else if (o.k === 'rms') { o.s = o.s.map((s, i) => 0.9 * s + 0.1 * g[i] * g[i]); o.x = o.x.map((x, i) => x - (lr * g[i]) / (Math.sqrt(o.s[i]) + 1e-8)); }
  else { o.m = o.m.map((m, i) => 0.9 * m + 0.1 * g[i]); o.s = o.s.map((s, i) => 0.999 * s + 0.001 * g[i] * g[i]); const mh = o.m.map((m) => m / (1 - 0.9 ** o.t)), vh = o.s.map((s) => s / (1 - 0.999 ** o.t)); o.x = o.x.map((x, i) => x - (lr * mh[i]) / (Math.sqrt(vh[i]) + 1e-8)); o.mh = mh; o.vh = vh; }
  if (!Number.isFinite(o.x[0] + o.x[1]) || Math.abs(o.x[0]) + Math.abs(o.x[1]) > 1e6) { o.x = old; o.blown = true; }
  o.g = g; o.path.push(o.x.slice()); o.L.push([o.t, S.f(o.x[0], o.x[1])]); o.st.push([o.t, Math.hypot(o.x[0] - old[0], o.x[1] - old[1])]);
}
scene({
  id: 'gd', fam: 'fnd', name: 'Gradient descent', title: 'Gradient descent: rolling downhill, and the optimisers that roll better',
  blurb: 'Almost every model on this page is trained by walking downhill on its loss: step against the gradient, x ← x − η∇f(x) (Cauchy, 1847). The <b>learning rate</b> η is the step size: too small crawls, too large overshoots. In a narrow ravine plain gradient descent zig-zags across the walls; <b>momentum</b> (Polyak, 1964) builds speed along the floor; <b>AdaGrad</b>, <b>RMSProp</b> and <b>Adam</b> (Kingma and Ba, 2014) scale each coordinate’s step by the size of its recent gradients. Here six optimisers race from the same start, on surfaces you choose; the 3-D surface is the loss.',
  noData: 'This topic uses its own loss surfaces: choose one in the setup sheet, and click the contour map to move the start.',
  params: [
    { k: 'surf', l: 'Surface', t: 'sel', o: Object.entries(SURF).map(([k, v]) => [k, v.l]), def: 'ravine' },
    { k: 'race', l: 'Optimisers', t: 'sel', o: [['all', 'all six race'], ['three', 'gradient descent, momentum, Adam'], ...OPTS], def: 'three' },
    { k: 'lr', l: 'Learning rate (GD, momentum, Nesterov)', t: 'num', min: 0.0001, max: 1, log: true, def: 0.012 },
    { k: 'lrA', l: 'Learning rate (AdaGrad, RMSProp, Adam)', t: 'num', min: 0.001, max: 2, log: true, def: 0.1 },
    { k: 'noise', l: 'Gradient noise σ', t: 'num', min: 0, max: 5, step: 0.05, def: 0, h: 'Noise added to every gradient, as in stochastic gradient descent on mini-batches.' },
    { k: 'iters', l: 'Steps', t: 'int', min: 10, max: 3000, def: 200 },
    { k: 'x0', l: 'Start x', t: 'num', min: -5, max: 5, step: 0.01, def: NaN },
    { k: 'y0', l: 'Start y', t: 'num', min: -5, max: 5, step: 0.01, def: NaN },
    { k: 'seed', l: 'Noise seed', t: 'int', min: 1, max: 99, def: 1 },
  ],
  anim: 'step', rate: 6,
  init(p) {
    const S = SURF[p.surf] || SURF.ravine, s0 = [Number.isFinite(+p.x0) ? +p.x0 : S.s[0], Number.isFinite(+p.y0) ? +p.y0 : S.s[1]], ks = p.race === 'all' ? OPTS.map((o) => o[0]) : p.race === 'three' ? ['gd', 'mom', 'adam'] : [p.race];
    const st = { id: ++MKID, S, fmin: surfMin(S), r: makeRng(p.seed), it: 0, s0, O: ks.map((k) => ({ k, name: OPTS.find((o) => o[0] === k)[1], c: SC(OPTS.findIndex((o) => o[0] === k)), x: s0.slice(), v: [0, 0], s: [0, 0], m: [0, 0], t: 0, path: [s0.slice()], L: [[0, S.f(...s0)]], st: [] })) };
    return st;
  },
  step(st, p) { if (st.it >= p.iters) return false; for (const o of st.O) if (!o.blown) optStep(o, st.S, p, st.r); st.it++; st.k = st.it; st.id = ++MKID; if (st.it >= p.iters) return false; },
  ax3: () => [['x'], ['y'], ['f', 'loss (log scale)']], cam: () => ({ th: -0.75, ph: 0.95, r: 10, tz: 0.4 }), camKey: (p) => 'gd' + p.surf,
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'The loss surface (height = log(1 + f − f_min)) and every optimiser’s path', map: 'Contours of the loss and the paths; click to move the start, ✕ = minima' },
    map: {
      dom: (pp) => { const d = (SURF[pp.surf] || SURF.ravine).d; return { x0: d[0], x1: d[1], y0: d[2], y1: d[3] }; }, equal: true, labels: ['x', 'y'],
      click: (st, pp, x, y) => { CUR.p.x0 = +x.toFixed(2); CUR.p.y0 = +y.toFixed(2); restart(false); buildSetup(); saveHash(); },
      read: (st, pp, x, y) => `f(${f2(x)}, ${f2(y)}) = ${fmtN(st.S.f(x, y), 4)} · ‖∇f‖ = ${fmtN(Math.hypot(...sGrad(st.S, x, y)), 3)}`,
      draw(c, pl, st) {
        const T = themeCols(), S = st.S, mn = st.fmin, lv = range(14).map((i) => mn + 0.02 * 1.9 ** i * (S === SURF.rosen ? 10 : 1));
        pl.contours('gd', 'gd' + Object.keys(SURF).find((k) => SURF[k] === S), (x, y) => S.f(x, y), lv).forEach((s, i) => pl.segs(c, s.s, rgba(T.ink3, 0.25 + 0.04 * (14 - i)), 1));
        S.m.forEach(([x, y]) => pl.text(c, x, y, '✕', { col: T.ink, align: 'center', base: 'middle', font: '700 13px Archivo, sans-serif' }));
        st.O.forEach((o) => { pl.line(c, o.path, o.c, 2); pl.dot(c, o.x[0], o.x[1], 5.5, o.c, T.ink, 1.5); });
        pl.dot(c, st.s0[0], st.s0[1], 6, '#ffffff', T.ink, 1.6);
      },
    },
  }),
  d3(V, st, p) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, S = st.S, d = S.d, X = (x) => ((x - d[0]) / (d[1] - d[0]) - 0.5) * 5, Y = (y) => ((y - d[2]) / (d[3] - d[2]) - 0.5) * 5;
    let M = 0; for (let i = 0; i <= 20; i++) for (let j = 0; j <= 20; j++) M = Math.max(M, Math.log1p(S.f(d[0] + ((d[1] - d[0]) * i) / 20, d[2] + ((d[3] - d[2]) * j) / 20) - st.fmin)); const Z = (x, y) => (Math.log1p(Math.max(0, S.f(x, y) - st.fmin)) / (M || 1)) * 2.8;
    V.surface(g, (u, v) => { const x = d[0] + (d[1] - d[0]) * u, y = d[2] + (d[3] - d[2]) * v; return [X(x), Y(y), Z(x, y)]; }, { nu: PLAY ? 60 : 90, nv: PLAY ? 60 : 90, colorFn: (u, v, P) => { const c = DIVR(clamp(0.08 + P[2] / 3.1, 0, 1)); return [c[0] / 255, c[1] / 255, c[2] / 255]; }, opacity: 0.84, wire: 16, wireOpacity: 0.1 });
    st.O.forEach((o) => { const pts = o.path.filter((q) => q[0] >= d[0] && q[0] <= d[1] && q[1] >= d[2] && q[1] <= d[3]).map((q) => [X(q[0]), Y(q[1]), Z(q[0], q[1]) + 0.04]); if (pts.length > 1) V.curve(g, pts, hexN(o.c), { r: 0.016 }); if (pts.length) V.ball(g, pts[pts.length - 1], 0.085, hexN(o.c)); });
    S.m.forEach(([x, y]) => V.cyl(g, [X(x), Y(y), Z(x, y)], [X(x), Y(y), Z(x, y) + 0.5], 0.015, inkHex()));
  },
  legend: (st) => st.O.map((o) => lineSw(o.c, o.name)).join(''),
  hint: 'Press Play to race · click the contour map to move the start · drag the 3-D view to turn it',
  tiles(st, p) {
    const lead = st.O.slice().sort((a, b) => a.L[a.L.length - 1][1] - b.L[b.L.length - 1][1])[0], fx = (o) => (o ? (o.blown ? 'diverged' : fmtN(o.L[o.L.length - 1][1] - st.fmin, 3)) : '–'), find = (k) => st.O.find((o) => o.k === k);
    return [{ l: 'Step', v: `${st.it} / ${p.iters}`, s: `start (${f2(st.s0[0])}, ${f2(st.s0[1])}), f = ${fmtN(st.S.f(...st.s0) - st.fmin, 3)} above the minimum` }, { l: 'Leader', v: lead.name, s: `f − f_min = ${fx(lead)}` }, { l: 'Gradient descent', v: fx(find('gd')), s: 'f − f_min' }, { l: 'Momentum', v: fx(find('mom')), s: 'f − f_min' }, { l: 'Adam', v: fx(find('adam')), s: 'f − f_min' }];
  },
  charts(st) {
    return { c1: { title: 'Loss above the minimum', series: st.O.map((o) => ({ name: o.name, color: o.c, data: thin(o.L.map(([t, v]) => [t, Math.max(1e-12, v - st.fmin)])) })), xlab: 'step', ylab: 'f − f_min', ylog: true },
      c2: { title: 'Step length', series: st.O.map((o) => ({ name: o.name, color: o.c, data: thin(o.st.map(([t, v]) => [t, Math.max(1e-12, v)])) })), xlab: 'step', ylab: '‖x_{t+1} − x_t‖', ylog: true } };
  },
  notes(st, p) {
    const S = p.surf, gd = st.O.find((o) => o.k === 'gd');
    return `<p>${S === 'ravine' ? `The ravine curves 100 times more steeply across than along. Plain gradient descent is stable only for η < 2/100 = 0.02${p.lr >= 0.02 ? ' — <b>above that it bounces out</b>' : ''}; near that limit it zig-zags across the walls, and along the floor each step is tiny. Momentum’s velocity averages out the zig-zag and builds speed along the floor. Adam heads almost straight down, then hovers near the bottom with its fixed step size.` : S === 'rosen' ? 'Rosenbrock’s valley is easy to find and hard to follow: the floor curves and barely descends. Adaptive methods rescale the steep and shallow directions.' : S === 'saddle' ? 'Starting almost exactly on the ridge, the gradient across it is nearly zero: plain gradient descent lingers at the saddle point, momentum escapes much sooner. Saddles, not local minima, slow down the training of large networks.' : S === 'himmel' ? 'Four minima of equal depth: which one an optimiser reaches depends on its start and its dynamics.' : 'The bumps trap gradient descent in a local minimum. Gradient noise (as in stochastic gradient descent) can shake it out: raise σ.'}</p><p>${gd && gd.blown ? '<b>Gradient descent diverged: lower its learning rate.</b>' : ''}</p>`;
  },
  theory(st, p) {
    const o = st.O.find((q) => q.k === 'mom') || st.O[0], a = st.O.find((q) => q.k === 'adam'), gd = st.O.find((q) => q.k === 'gd');
    const mono = gd ? gd.L.every((q, i) => i === 0 || q[1] <= gd.L[i - 1][1] + 1e-12) : null;
    return {
      def: 'Gradient descent: x<sub>t+1</sub> = x<sub>t</sub> − η g<sub>t</sub>, g<sub>t</sub> = ∇f(x<sub>t</sub>). Momentum: v ← 0.9v − ηg, x ← x + v. Nesterov: the same, with g taken at the look-ahead point x + 0.9v. AdaGrad: s ← s + g², x ← x − ηg/√s. RMSProp: s ← 0.9s + 0.1g². Adam: m ← 0.9m + 0.1g, s ← 0.999s + 0.001g², bias-corrected m̂ = m/(1 − 0.9<sup>t</sup>), ŝ = s/(1 − 0.999<sup>t</sup>), x ← x − η m̂/(√ŝ + ε). On a quadratic with largest curvature L, gradient descent converges iff η < 2/L.',
      ax: [
        ['Downhill', 'with a small enough η and no noise, plain gradient descent never increases f', gd ? `${gd.L.length - 1} steps checked` : 'plain GD not in this race', gd ? (p.noise > 0 ? 'with noise, f may rise' : mono ? true : 'η too large for monotone descent') : '–'],
        ['Stationary', 'the minima have ∇f = 0', st.S.m.length ? `‖∇f‖ at ${st.S.m[0].map((v) => f2(v)).join(', ')}: ${fmtN(Math.hypot(...sGrad(st.S, ...st.S.m[0])), 2)}` : 'minima not listed', st.S.m.length ? Math.hypot(...sGrad(st.S, ...st.S.m[0])) < 2e-2 : '–'],
      ],
      der: [
        { h: `1 · ${o.name}, step ${o.t}`, li: [o.g ? `gradient g = (${o.g.map((v) => fmtN(v, 4)).join(', ')})` : 'no step yet', o.k === 'mom' || o.k === 'nes' ? `velocity v = (${o.v.map((v) => fmtN(v, 4)).join(', ')})` : '', `position (${o.x.map((v) => fmtN(v, 4)).join(', ')}), f = ${fmtN(st.S.f(...o.x), 5)}`].filter(Boolean) },
        a && a.mh ? { h: `2 · Adam, step ${a.t}`, li: [`m̂ = (${a.mh.map((v) => fmtN(v, 3)).join(', ')}), ŝ = (${a.vh.map((v) => fmtN(v, 3)).join(', ')})`, `step = η m̂/√ŝ = (${a.mh.map((m, i) => fmtN((p.lrA * m) / (Math.sqrt(a.vh[i]) + 1e-8), 4)).join(', ')}): each coordinate moves about η, whatever the size of its gradient`] } : { h: '2 · Adam', li: ['add Adam to the race to see its numbers'] },
      ],
      ex: [['Any differentiable loss, millions of parameters (with mini-batch gradients)', 'Adam: a robust default for neural networks', 'Momentum with a tuned schedule: often the best final accuracy'], ['Ill-conditioned problems (plain gradient descent)', 'Non-smooth losses', 'Too large a learning rate: divergence; too small: no progress']],
    };
  },
  status: (st, p) => `step ${st.it} of ${p.iters}`,
  statement: (p) => `${(SURF[p.surf] || SURF.ravine).l}, η = ${p.lr} (adaptive η = ${p.lrA})`,
});

/* ---------- bias and variance ---------- */
const BV_F = { sine: ['sin(2*pi*x)', 'a sine wave'], cubic: ['4*(x-0.5)^3 - (x - 0.5)', 'a cubic wiggle'], step: ['step(x - 0.35) + 0.6*step(x - 0.7)', 'two steps'], quad: ['2*(x - 0.5)^2 - 0.3', 'a parabola'] };
const BV_K = [1, 2, 3, 5, 7, 10, 15, 20, 25];
function knn1(P, k) { const xs = P.map((q) => q[0]); return (x) => { const d = P.map((q, i) => [Math.abs(xs[i] - x), q[1]]).sort((a, b) => a[0] - b[0]).slice(0, Math.min(k, P.length)); return mean(d.map((q) => q[1])); }; }
function bvSet(f, n, sd, r) { return range(n).map(() => { const x = r(); return [x, f(x) + sd * r.norm()]; }); }
function bvFit(P, p, c) { return p.model === 'poly' ? polyFit(P, c, 0, 0, 1).f : knn1(P, c); }
const BV_X = range(81).map((i) => i / 80);
function bvStats(fits, f) { const n = fits.length; if (!n) return null; const M = BV_X.map((_, j) => mean(fits.map((F) => F[j]))), Vx = BV_X.map((_, j) => mean(fits.map((F) => (F[j] - M[j]) ** 2))), B2 = BV_X.map((x, j) => (M[j] - f(x)) ** 2); return { M, Vx, B2, b2: mean(B2), v: mean(Vx) }; }
scene({
  id: 'biasvar', fam: 'fnd', name: 'Bias and variance', title: 'Bias and variance: why the best model is neither too simple nor too flexible',
  blurb: 'Draw many training sets from the same truth, fit the same kind of model to each, and look at all the fits together. A simple model gives nearly the same wrong answer every time (<b>bias</b>); a flexible one follows each set’s noise and the fits scatter (<b>variance</b>). The expected squared error on a new point splits exactly into bias² + variance + noise (Geman, Bienenstock and Doursat, 1992). The 3-D view stacks the fits one behind the other; the chart sweeps the complexity and shows the U-shaped total.',
  noData: 'This topic draws its own training sets from a known curve: choose the curve, the noise and the model in the setup sheet.',
  params: [
    { k: 'f', l: 'True curve', t: 'sel', o: Object.entries(BV_F).map(([k, v]) => [k, v[1]]), def: 'sine' },
    { k: 'model', l: 'Model', t: 'sel', o: [['poly', 'polynomial of degree d'], ['knn', 'k nearest neighbours (average of k)']], def: 'poly' },
    { k: 'deg', l: 'Degree d', t: 'int', min: 0, max: 12, def: 3, vis: (p) => p.model === 'poly' },
    { k: 'k', l: 'Neighbours k', t: 'int', min: 1, max: 25, def: 5, vis: (p) => p.model === 'knn' },
    { k: 'n', l: 'Points per training set', t: 'int', min: 8, max: 100, def: 25 },
    { k: 'sd', l: 'Noise σ', t: 'num', min: 0, max: 1, step: 0.01, def: 0.3 },
    { k: 'sets', l: 'Training sets', t: 'int', min: 5, max: 200, def: 60 },
    { k: 'seed', l: 'Random seed', t: 'int', min: 1, max: 99, def: 1 },
  ],
  anim: 'step', rate: 6,
  init(p) {
    const f = compileReal(BV_F[p.f][0], ['x']), r = makeRng(p.seed), c = p.model === 'poly' ? p.deg : p.k, st = { id: ++MKID, f, r, c, fits: [], sets: [] };
    const cs = p.model === 'poly' ? range(13) : BV_K, rr = makeRng(p.seed + 1000);
    st.curve = cs.map((cc) => { const F = range(40).map(() => { const P = bvSet(f, p.n, p.sd, rr), g = bvFit(P, p, cc); return BV_X.map(g); }), S = bvStats(F, f); return { c: cc, b2: S.b2, v: S.v, tot: S.b2 + S.v + p.sd * p.sd }; });
    return st;
  },
  step(st, p) { if (st.fits.length >= p.sets) return false; const P = bvSet(st.f, p.n, p.sd, st.r), g = bvFit(P, p, st.c); st.sets.push(P); st.fits.push(BV_X.map(g)); st.S = bvStats(st.fits, st.f); st.k++; st.id = ++MKID; if (st.fits.length >= p.sets) return false; },
  ax3: () => [['x'], ['set'], ['y']], cam: () => ({ th: -1.25, ph: 1.12, r: 13.5, tz: 1.0 }), camKey: () => 'bv',
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'Every training set’s fit, one behind the other (oldest at the back); in front, the truth (dashed) and the average fit (orange)', map: 'All the fits on top of each other: the average fit (orange), its ±2 standard-deviation band, the truth (dashed) and the newest training set' },
    map: {
      dom: () => ({ x0: 0, x1: 1, y0: -1.8, y1: 1.8 }), equal: false, labels: ['x', 'y'],
      read: (st, pp, x) => { if (!st.S) return ''; const j = Math.round(x * 80); return `x = ${f2(x)}: truth ${f3(st.f(x))}, average fit ${f3(st.S.M[j])}, bias² ${fmtN(st.S.B2[j], 3)}, variance ${fmtN(st.S.Vx[j], 3)}`; },
      draw(c, pl, st) {
        const T = themeCols(); st.fits.forEach((F) => pl.line(c, BV_X.map((x, j) => [x, clamp(F[j], -4, 4)]), rgba(T.blue, Math.max(0.06, 0.5 / Math.sqrt(st.fits.length))), 1));
        if (st.S) { const up = BV_X.map((x, j) => [x, st.S.M[j] + 2 * Math.sqrt(st.S.Vx[j])]), dn = BV_X.map((x, j) => [x, st.S.M[j] - 2 * Math.sqrt(st.S.Vx[j])]).reverse(); pl.poly(c, up.concat(dn), rgba(HOT, 0.13), null); pl.line(c, BV_X.map((x, j) => [x, st.S.M[j]]), HOT, 2.6); }
        fnLine(c, pl, st.f, T.ink, 1.6, [5, 4]);
        if (st.sets.length) drawPts(c, pl, st.sets[st.sets.length - 1].map((q) => [q[0], q[1], 0]), { col: () => T.blue, r: 3.6 });
      },
    },
  }),
  d3(V, st, p) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, X = (x) => (x - 0.5) * 5, Z = (y) => clamp((y + 1.8) / 3.6, -0.05, 1.05) * 2.6, n = Math.max(1, p.sets), Y = (i) => 2.2 - (i / n) * 4.4, T = themeCols(), segs = [];
    V.box(g, [0, 0, -0.02], [5.2, 4.8, 0.02], baseHex(), { opacity: 0.4 });
    const inR = (v) => v > -1.9 && v < 1.9; st.fits.forEach((F, i) => { for (let j = 0; j < 80; j++) if (inR(F[j]) && inR(F[j + 1])) segs.push([[X(BV_X[j]), Y(i), Z(F[j])], [X(BV_X[j + 1]), Y(i), Z(F[j + 1])], T.blue, i === st.fits.length - 1 ? 1 : 0.4]); });
    lines3(V, g, segs);
    const yf = Y(n + 2.5); V.curve(g, BV_X.map((x) => [X(x), yf, Z(st.f(x))]), inkHex(), { dash: 0.06 });
    if (st.S) { const pts = []; BV_X.forEach((x, j) => { if (inR(st.S.M[j])) pts.push([X(x), yf, Z(st.S.M[j])]); }); if (pts.length > 1) V.curve(g, pts, hexN(HOT), { r: 0.025 }); }
    if (st.sets.length) balls3(V, g, st.sets[st.sets.length - 1].map((q) => ({ p: [X(q[0]), Y(st.fits.length - 1), Z(q[1])], c: T.blue, r: 0.04 })));
  },
  legend: () => lineSw(themeCols().blue, 'one fit per training set') + lineSw(HOT, 'average fit') + lineSw(inkC(), 'truth', true),
  hint: 'Press Play to draw training sets one by one · change the model and its complexity in the setup sheet',
  tiles(st, p) {
    const S = st.S, n2 = p.sd * p.sd;
    return [{ l: 'Training sets drawn', v: `${st.fits.length} / ${p.sets}`, s: `${p.n} points each, noise σ = ${p.sd}` }, { l: 'Bias²', v: S ? fmtN(S.b2, 3) : '–', s: 'average fit vs the truth, averaged over x' }, { l: 'Variance', v: S ? fmtN(S.v, 3) : '–', s: 'spread of the fits around their average' }, { l: 'Noise σ²', v: fmtN(n2, 3), s: 'nothing can remove it' }, { l: 'Expected error', v: S ? fmtN(S.b2 + S.v + n2, 3) : '–', s: 'bias² + variance + noise, on new points' }];
  },
  charts(st, p) {
    const cv = st.curve, xl = p.model === 'poly' ? 'degree d (complexity →)' : 'k (← complexity)';
    return { c1: { title: 'The trade-off over complexity (40 training sets each)', series: [{ name: 'bias²', color: SC(0), data: cv.map((q) => [q.c, q.b2]), marks: true }, { name: 'variance', color: SC(3), data: cv.map((q) => [q.c, q.v]), marks: true }, { name: 'total expected error', color: SC(2), data: cv.map((q) => [q.c, q.tot]), marks: true, w: 2.6 }, { name: 'noise σ²', color: SC(7), data: [[cv[0].c, p.sd * p.sd], [cv[cv.length - 1].c, p.sd * p.sd]], dash: '4 4' }], xlab: xl, ylab: 'squared error', ylog: true, vlines: [{ x: st.c, color: HOT }] },
      c2: { title: 'Where along x the error comes from', series: st.S ? [{ name: 'bias²', color: SC(0), data: BV_X.map((x, j) => [x, st.S.B2[j]]) }, { name: 'variance', color: SC(3), data: BV_X.map((x, j) => [x, st.S.Vx[j]]) }] : [], xlab: 'x', ylab: 'squared error', y0: 0 } };
  },
  notes(st, p) { const best = st.curve.reduce((a, q) => (q.tot < a.tot ? q : a)); return `<p>The total error is lowest at ${p.model === 'poly' ? 'degree' : 'k ='} <b>${best.c}</b>. ${p.model === 'poly' ? 'Low degrees: high bias, low variance. High degrees: the fits swing apart, most of all near the edges, where few points hold them down.' : 'Small k follows every point (high variance); large k averages far away points (high bias).'}</p><p>More data lowers the variance but not the bias: raise the points per training set and watch the variance curve drop.</p>`; },
  theory(st, p) {
    const S = st.S, j = 40, x = BV_X[j];
    return {
      def: 'For a new point x with y = f(x) + ε, Var ε = σ², and a fit f̂ learned from a random training set: E[(y − f̂(x))²] = (f(x) − E f̂(x))² + E[(f̂(x) − E f̂(x))²] + σ² = bias² + variance + noise. Averaging over x gives the curves. Here E is estimated by drawing many training sets.',
      ax: [['Decomposition', 'mean squared error of the fits against the truth = bias² + variance', S ? `${fmtN(mean(BV_X.map((xx, jj) => mean(st.fits.map((F) => (F[jj] - st.f(xx)) ** 2)))), 5)} = ${fmtN(S.b2, 5)} + ${fmtN(S.v, 5)}` : 'draw a training set first', S ? Math.abs(mean(BV_X.map((xx, jj) => mean(st.fits.map((F) => (F[jj] - st.f(xx)) ** 2)))) - S.b2 - S.v) < 1e-9 : 'after the first set']],
      der: S ? [{ h: `At x = ${x}`, li: [`truth f(x) = ${fmtN(st.f(x), 4)}; average of ${st.fits.length} fits ${fmtN(S.M[j], 4)}`, `bias² = (${fmtN(st.f(x), 4)} − ${fmtN(S.M[j], 4)})² = ${fmtN(S.B2[j], 4)}`, `variance = ${fmtN(S.Vx[j], 4)}; noise ${fmtN(p.sd * p.sd, 4)}`] }] : [{ h: 'Press Step', li: ['each step draws one training set and fits the model'] }],
      ex: [['Choosing a model’s complexity', 'Understanding why averaging (bagging) helps flexible models', 'Why more data helps flexible models most'], ['It needs the truth or many data sets: in practice estimate the total by cross-validation', 'Very large networks can break the simple U shape (double descent)']],
    };
  },
  status: (st, p) => `${st.fits.length} of ${p.sets} training sets`,
  statement: (p) => `${p.model === 'poly' ? `polynomial, degree ${p.deg}` : `k nearest neighbours, k = ${p.k}`}, on ${BV_F[p.f][1]}`,
});

/* ---------- cross-validation ---------- */
scene({
  id: 'cv', fam: 'fnd', name: 'Cross-validation', title: 'Cross-validation: every point takes a turn as test data',
  blurb: 'To choose a model you need its error on data it has not seen, but setting aside a test set wastes data. <b>k-fold cross-validation</b> (Stone, 1974; Geisser, 1975) splits the data into k folds; each fold is held out once while the model is fitted on the others, and the k held-out errors are averaged. With k = n it is leave-one-out. Here it chooses the degree of a polynomial: the 3-D bars hold the held-out error of every fold (rows) for every degree (columns).',
  kind: 'xy', dex: { xy: 'sine' },
  params: [
    { k: 'k', l: 'Folds k', t: 'int', min: 2, max: 20, def: 5 },
    { k: 'dmax', l: 'Highest degree tried', t: 'int', min: 1, max: 12, def: 10 },
    { k: 'seed', l: 'Random fold split', t: 'int', min: 1, max: 99, def: 1 },
    { k: 'deg', l: 'Degree drawn', t: 'int', min: 0, max: 12, def: 3, live: true, g: 'disp' },
  ],
  anim: 'step', rate: 1.5,
  init(p) {
    const D = pb('xy'), n = D.P.length, k = Math.max(2, Math.min(p.k, n)), fo = foldsOf(n, k, p.seed), xs = D.P.map((q) => q[0]), lo = Math.min(D.lo ?? Infinity, ...xs), hi = Math.max(D.hi ?? -Infinity, ...xs);
    const st = { id: ++MKID, D, n, nf: k, fo, lo, hi, f: 0, E: range(k).map(() => new Array(p.dmax + 1).fill(NaN)), ft: trueF(D) };
    st.trE = range(p.dmax + 1).map((d) => (n ? mseOf(D.P, polyFit(D.P, d, 0, lo, hi).f) : NaN));
    st.true = st.ft ? range(p.dmax + 1).map((d) => { const F = polyFit(D.P, d, 0, lo, hi); return mean(range(200).map((i) => { const x = lo + ((hi - lo) * (i + 0.5)) / 200; return (F.f(x) - st.ft(x)) ** 2; })) + (D.sd || 0) ** 2; }) : null;
    return st;
  },
  step(st, p) {
    if (st.f >= st.nf) return false; const tr = st.D.P.filter((_, i) => st.fo[i] !== st.f), te = st.D.P.filter((_, i) => st.fo[i] === st.f);
    for (let d = 0; d <= p.dmax; d++) st.E[st.f][d] = tr.length ? mseOf(te, polyFit(tr, d, 0, st.lo, st.hi).f) : NaN;
    st.f++; st.k++; st.id = ++MKID; if (st.f >= st.nf) return false;
  },
  ax3: () => [['fold'], ['d', 'degree'], ['log err']], cam: () => ({ th: -0.8, ph: 1.0, r: 13, tz: 0.6 }), camKey: (p) => 'cv' + p.k + '|' + p.dmax,
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'Held-out error of every fold (rows, coloured as in the map) for every degree (columns), log scale; the chosen degree solid', map: 'Points coloured by fold; the fold being held out is ringed; the curve is the fit of the drawn degree on the other folds' },
    map: {
      dom: () => xyDom(pb('xy')), equal: false, labels: ['x', 'y'], click: xyClick,
      draw(c, pl, st, pp) {
        const T = themeCols(), cur = Math.min(st.f, st.nf - 1), tr = st.D.P.filter((_, i) => st.fo[i] !== cur);
        if (st.ft) fnLine(c, pl, st.ft, T.ink3, 1.3, [5, 4]);
        if (tr.length) { const F = polyFit(tr, Math.min(pp.deg, pp.dmax), 0, st.lo, st.hi); c.save(); const R = pl.plotRect(); c.beginPath(); c.rect(R.x, R.y, R.w, R.h); c.clip(); fnLine(c, pl, F.f, HOT, 2.4, null, 400); c.restore(); }
        drawPts(c, pl, st.D.P.map((q, i) => [q[0], q[1], st.fo[i]]), { hollow: (i) => st.fo[i] === cur, rad: (i) => (st.fo[i] === cur ? 6 : 4) });
      },
    },
  }),
  d3(V, st, p) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, all = st.E.flat().filter(Number.isFinite), lo = all.length ? Math.log10(Math.min(...all)) - 0.3 : 0, best = cvBest(st);
    const M = st.E.map((row) => row.map((v) => (Number.isFinite(v) ? Math.max(0.02, Math.log10(v) - lo) : NaN)));
    const sx = Math.min(0.7, 7 / st.nf), sy = Math.min(0.55, 6.5 / (p.dmax + 1));
    bars3(V, g, M, { sx, sy, H: 2.6, col: (i) => KC(i), op: (i, j) => (j === best.min ? 1 : i === st.f - 1 ? 0.85 : 0.5), edges: true, pick: (i, j) => `e:${i},${j}` });
    if (Number.isFinite(best.min)) V.label(g, `chosen: d = ${best.min}`, [(-(st.nf - 1) * sx) / 2 - 1.1, (-p.dmax * sy) / 2 + best.min * sy, 0.1], inkC(), { ui: true, size: 2 });
    for (let j = 0; j <= p.dmax; j += p.dmax > 8 ? 2 : 1) V.label(g, 'd ' + j, [((st.nf - 1) * sx) / 2 + 0.6, (-p.dmax * sy) / 2 + j * sy, 0.05], ink2(), { ui: true, size: 1.6 });
  },
  hover3: (st, p, id) => { if (!id || !id.startsWith('e:')) return ''; const [i, j] = id.slice(2).split(',').map(Number); return `fold ${i + 1} held out, degree ${j}: error ${fmtN(st.E[i][j], 4)}`; },
  legend: (st) => swatches(range(Math.min(st.nf, 8)).map((j) => [KC(j), 'fold ' + (j + 1)])) + (st.nf > 8 ? '<span>…</span>' : '') + '<span>○ held out now</span>',
  hint: 'Press Play to run the folds one at a time · click in the map to add a point · drag the 3-D view to turn it',
  tiles(st, p) {
    const b = cvBest(st), cv = cvMean(st);
    return [{ l: 'Folds done', v: `${st.f} / ${st.nf}`, s: st.nf === st.n ? 'leave-one-out' : `${st.nf}-fold, about ${Math.round(st.n / st.nf)} points per fold` }, { l: 'Best degree', v: Number.isFinite(b.min) ? String(b.min) : '–', s: Number.isFinite(b.min) ? `cross-validated error ${fmtN(cv[b.min].m, 4)}` : 'after the first fold' }, { l: 'One-standard-error rule', v: Number.isFinite(b.se1) ? String(b.se1) : '–', s: 'simplest degree within one standard error of the best' }, { l: 'Training error at that degree', v: Number.isFinite(b.min) ? fmtN(st.trE[b.min], 4) : '–', s: 'always optimistic' }, { l: 'Error against the truth', v: st.true && Number.isFinite(b.min) ? fmtN(st.true[b.min], 4) : '–', s: st.true ? 'what we really want to estimate' : 'unknown for this data' }];
  },
  charts(st, p) {
    const cv = cvMean(st), b = cvBest(st), ok = cv.filter((q) => Number.isFinite(q.m));
    return { c1: { title: 'Cross-validated error ± one standard error', series: [{ name: 'cross-validation', color: SC(0), data: ok.map((q) => [q.d, q.m]), marks: true }, { name: 'training error', color: SC(1), data: st.trE.map((v, d) => [d, Math.max(1e-8, v)]), dash: '5 4' }].concat(st.true ? [{ name: 'against the truth', color: SC(2), data: st.true.map((v, d) => [d, v]), dash: '2 3' }] : []), band: ok.length ? [{ data: ok.map((q) => [q.d, Math.max(1e-8, q.m - q.se), q.m + q.se]), color: SC(0) }] : null, xlab: 'degree', ylab: 'mean squared error', ylog: true, vlines: [Number.isFinite(b.min) ? { x: b.min, color: HOT } : null, Number.isFinite(b.se1) ? { x: b.se1, color: SC(2) } : null].filter(Boolean) },
      c2: { title: `Each fold’s held-out error at degree ${Math.min(p.deg, p.dmax)}`, svg: barsSVG(range(st.nf).map((i) => ({ l: 'fold ' + (i + 1), v: st.E[i][Math.min(p.deg, p.dmax)], c: KC(i) })), { w: 560, pl: 70, rh: Math.max(10, Math.min(22, 260 / st.nf)) }) } };
  },
  notes(st) { const b = cvBest(st); return st.f < st.nf ? `<p>${st.f} of ${st.nf} folds done. Each fold’s error is noisy on its own; the average over folds is the estimate.</p>` : `<p>Cross-validation picks degree <b>${b.min}</b>; the one-standard-error rule prefers the simpler degree ${b.se1}. Different random splits (change the seed) can pick different degrees when the curve is flat near its minimum.</p>`; },
  theory(st) {
    const cv = cvMean(st), b = cvBest(st), d = Number.isFinite(b.min) ? b.min : 0, done = st.E.slice(0, st.f).map((r) => r[d]);
    return {
      def: 'Split the n points into k folds F<sub>1</sub>, …, F<sub>k</sub>. For each j, fit on all points outside F<sub>j</sub> and compute the error E<sub>j</sub> on F<sub>j</sub>. CV = (1/k) Σ E<sub>j</sub>, with standard error sd(E)/√k. Choose the model with the smallest CV, or (one-standard-error rule, Breiman and others, 1984) the simplest one within one standard error of it.',
      ax: [
        ['Each point once', 'every point is held out in exactly one fold', `fold sizes ${range(st.nf).map((j) => st.fo.filter((f) => f === j).length).join(', ')}`, st.fo.every((f) => f >= 0 && f < st.nf)],
        ['The average', 'CV = mean of the fold errors', done.length ? `(${done.map((v) => fmtN(v, 3)).join(' + ')}) / ${done.length} = ${fmtN(cv[d].m, 4)}` : 'after the first fold', done.length ? Math.abs(mean(done) - cv[d].m) < 1e-12 : 'after the first fold'],
      ],
      der: [{ h: `Degree ${d}`, li: [`fold errors: ${done.map((v) => fmtN(v, 3)).join(', ') || '–'}`, `CV = ${fmtN(cv[d].m, 4)} ± ${fmtN(cv[d].se, 4)}`, `training error ${fmtN(st.trE[d], 4)} (on points the fit has seen)`] }],
      ex: [['Choosing hyper-parameters (degree, λ, k, depth)', 'Small data sets where a test set is too costly', 'Comparing models fairly'], ['Data in time order or groups: folds must respect them', 'Tuning on the CV score and reporting it as the final error (optimistic)', 'Costly: k fits per candidate']],
    };
  },
  status: (st) => `${st.f} of ${st.nf} folds`,
  statement: (p) => `${p.k}-fold cross-validation over polynomial degrees 0–${p.dmax}`,
});
function cvMean(st) { return range(st.E[0].length).map((d) => { const v = st.E.slice(0, st.f).map((r) => r[d]).filter(Number.isFinite), m = v.length ? mean(v) : NaN, sd = v.length > 1 ? Math.sqrt(sum(v.map((x) => (x - m) ** 2)) / (v.length - 1)) : 0; return { d, m, se: v.length ? sd / Math.sqrt(v.length) : NaN }; }); }
function cvBest(st) { const cv = cvMean(st).filter((q) => Number.isFinite(q.m)); if (!cv.length) return { min: NaN, se1: NaN }; const b = cv.reduce((a, q) => (q.m < a.m ? q : a)); return { min: b.d, se1: cv.find((q) => q.m <= b.m + b.se).d }; }

/* ---------- confusion matrix and threshold metrics ---------- */
const posCls = () => { const q = { k: 'pos', l: 'Positive class', t: 'sel', def: '1' }; Object.defineProperty(q, 'o', { enumerable: true, get() { return (pb('pts').cls || []).map((c, j) => [String(j), c]); } }); return q; };
function fitScores(st, p) {
  const P = pb('pts'), K = Math.max(2, P.cls.length), pos = clamp(+p.pos, 0, K - 1), M = logregInit(P.P, K, { lam: 0.001 }); for (let i = 0; i < 400; i++) logregStep(M, 0.5);
  st.P = P; st.K = K; st.pos = pos; st.M = M; st.pr = P.P.map((q) => logregProba(M, [q[0], q[1]])); st.s = st.pr.map((r) => r[pos]); st.yb = P.P.map((q) => (q[2] === pos ? 1 : 0));
}
function predAt(st, t) { return st.pr.map((r) => { if (r[st.pos] >= t) return st.pos; let b = -1, bv = -1; r.forEach((v, k) => { if (k !== st.pos && v > bv) { bv = v; b = k; } }); return b; }); }
scene({
  id: 'metrics', fam: 'fnd', name: 'Confusion matrix and metrics', title: 'The confusion matrix: counting the four kinds of right and wrong',
  blurb: 'A classifier gives each point a probability; a <b>threshold</b> turns it into a decision. Cross the true classes with the decisions and you get the <b>confusion matrix</b>: true positives, false positives, false negatives, true negatives. Every common metric is a ratio of its cells: accuracy, precision (of those flagged, how many are positive), recall or sensitivity (of the positives, how many are flagged), specificity, F1, Matthews’ correlation. Moving the threshold trades one kind of error for the other. The 3-D bars are the matrix; the diagonal is right, the rest is wrong.',
  kind: 'pts', dex: { pts: 'overlap' },
  params: [posCls(), { k: 't', l: 'Threshold (Play sweeps 0 → 1)', t: 'num', min: 0.01, max: 0.99, step: 0.01, def: 0.5, live: true }],
  anim: 'step', rate: 4,
  init(p) { const st = { id: ++MKID, t: p.t }; fitScores(st, p); st.curve = range(99).map((i) => { const t = (i + 1) / 100; return [t, binStats(st.yb, st.s, t)]; }); return st; },
  update(st, p) { st.t = p.t; st.id = ++MKID; },
  step(st) { if (st.t >= 0.98) return false; st.t = st.k === 0 ? 0.02 : Math.min(0.98, +(st.t + 0.02).toFixed(2)); st.k++; st.id = ++MKID; if (st.t >= 0.98) return false; },
  ax3: () => null, cam: () => ({ th: -1.2, ph: 0.92, r: 9.5, tz: 0.5 }), camKey: () => 'cm' + pb('pts').cls.length,
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'The confusion matrix as bars: rows = true class, columns = decision; green = right, red = wrong', map: 'The probability of the positive class (shading), the threshold line, and every point (✕ = wrong)' },
    map: {
      dom: () => domObj(pb('pts').dom), labels: ['x₁', 'x₂'], click: ptsClick,
      read: (st, pp, x, y) => { const r = logregProba(st.M, [x, y]); return `P(${esc(st.P.cls[st.pos])}) = ${f3(r[st.pos])} → ${r[st.pos] >= st.t ? 'flagged positive' : 'negative'}`; },
      draw(c, pl, st) {
        const T = themeCols(), dk = isDark(); pl.raster('cm', st.id0 || (st.id0 = 'cm' + MKID), (x, y, out) => { const v = logregProba(st.M, [x, y])[st.pos], col = DIVR(0.5 + (v - 0.5) * 0.9); const a = dk ? 0.45 : 0.35, bg = dk ? [33, 41, 53] : [250, 251, 246]; for (let k = 0; k < 3; k++) out[k] = bg[k] + (col[k] - bg[k]) * a; }, 3);
        pl.contours('cmt', 'th' + st.t + st.id0, (x, y) => logregProba(st.M, [x, y])[st.pos], [st.t]).forEach((s) => pl.segs(c, s.s, T.ink, 2.2));
        const yh = predAt(st, st.t); drawPts(c, pl, st.P.P.map((q) => [q[0], q[1], q[2]]), {}); st.P.P.forEach((q, i) => { if (yh[i] !== q[2]) pl.text(c, q[0], q[1], '✕', { col: T.ink, align: 'center', base: 'middle', font: '700 11px Archivo, sans-serif' }); });
      },
    },
  }),
  d3(V, st) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, C = confusion(st.P.P.map((q) => q[2]), predAt(st, st.t), st.K), mx = Math.max(1, ...C.flat());
    bars3(V, g, C, { sx: 1.25, sy: 1.25, H: 2.4, hi: mx, col: (i, j) => (i === j ? '#3a9d5d' : '#d24a3c'), val: (i, j) => String(C[i][j]), vs: 1.4, pick: (i, j) => `m:${i},${j}` });
    const K = st.K, x0 = (-(K - 1) * 1.25) / 2; st.P.cls.forEach((c, k) => { V.label(g, 'true ' + c, [x0 + k * 1.25, x0 - 1.25, 0.02], KC(k), { ui: true, size: 1.6 }); V.label(g, 'decided ' + c, [x0 - 1.7, x0 + k * 1.25, 0.02], KC(k), { ui: true, size: 1.6 }); });
  },
  hover3: (st, p, id) => { if (!id || !id.startsWith('m:')) return ''; const [i, j] = id.slice(2).split(',').map(Number), C = confusion(st.P.P.map((q) => q[2]), predAt(st, st.t), st.K); return `${C[i][j]} points of class ${esc(st.P.cls[i])} decided as ${esc(st.P.cls[j])}`; },
  legend: () => swatches([['#3a9d5d', 'right'], ['#d24a3c', 'wrong']]) + lineSw(inkC(), 'threshold'),
  hint: 'Move the threshold in the setup sheet or press Play to sweep it · click the map to add points · drag the 3-D view to turn it',
  tiles(st) {
    const b = binStats(st.yb, st.s, st.t);
    return [{ l: 'Accuracy', v: pct(b.acc), s: `${b.tp + b.tn} of ${b.P + b.N} right; balanced ${pct(b.bal)}` }, { l: 'Precision', v: pct(b.prec), s: `${b.tp} of ${b.tp + b.fp} flagged are positive` }, { l: 'Recall (sensitivity)', v: pct(b.rec), s: `${b.tp} of ${b.P} positives flagged` }, { l: 'Specificity', v: pct(b.spec), s: `${b.tn} of ${b.N} negatives cleared` }, { l: 'F1 · MCC', v: `${f3(b.f1)} · ${f3(b.mcc)}`, s: 'harmonic mean of precision and recall · correlation' }];
  },
  charts(st) {
    const cv = st.curve, C = confusion(st.P.P.map((q) => q[2]), predAt(st, st.t), st.K);
    return { c1: { title: 'Every metric is a function of the threshold', series: [['accuracy', 'acc'], ['precision', 'prec'], ['recall', 'rec'], ['specificity', 'spec'], ['F1', 'f1']].map(([n, k], i) => ({ name: n, color: SC(i), data: cv.filter((q) => Number.isFinite(q[1][k])).map((q) => [q[0], q[1][k]]) })), xlab: 'threshold', ylab: 'value', y0: 0, y1: 1, vlines: [{ x: st.t, color: HOT }] },
      c2: { title: 'Confusion matrix', svg: matSVG(C, st.P.cls.map((c) => 'true ' + c), st.P.cls.map((c) => 'decided ' + c), { cw: 92, ch: 34, pl: 110, fmt: (v) => String(v) }) } };
  },
  notes(st) { const b = binStats(st.yb, st.s, st.t), best = st.curve.reduce((a, q) => (q[1].f1 > a[1].f1 ? q : a)); return `<p>At threshold ${f2(st.t)}: ${b.fp} false alarms and ${b.fn} misses. Lowering the threshold catches more positives (recall up) at the cost of more false alarms (precision down). F1 is highest at threshold ${f2(best[0])}.</p><p>Accuracy can mislead when one class is rare: flagging nobody is right for every negative. Precision, recall and MCC do not have that blind spot.</p>`; },
  theory(st) {
    const b = binStats(st.yb, st.s, st.t);
    return {
      def: 'With TP, FP, FN, TN the four counts: accuracy = (TP + TN)/n; precision = TP/(TP + FP); recall = sensitivity = TP/(TP + FN); specificity = TN/(TN + FP); F1 = 2·precision·recall/(precision + recall); MCC = (TP·TN − FP·FN)/√((TP + FP)(TP + FN)(TN + FP)(TN + FN)). The scores come from a logistic regression fitted to the points; a point is flagged positive when its probability ≥ the threshold.',
      ax: [
        ['Counts add up', 'TP + FP + FN + TN = n', `${b.tp} + ${b.fp} + ${b.fn} + ${b.tn} = ${b.P + b.N}`, b.tp + b.fp + b.fn + b.tn === st.P.P.length],
        ['F1', 'F1 is the harmonic mean of precision and recall', `2 × ${f3(b.prec)} × ${f3(b.rec)} / (${f3(b.prec)} + ${f3(b.rec)}) = ${f3(b.f1)}`, Number.isFinite(b.prec) && b.prec + b.rec > 0 ? Math.abs((2 * b.prec * b.rec) / (b.prec + b.rec) - b.f1) < 1e-12 : '–'],
      ],
      der: [{ h: `At threshold ${f2(st.t)}`, li: [`TP ${b.tp}, FP ${b.fp}, FN ${b.fn}, TN ${b.tn}`, `precision ${b.tp}/${b.tp + b.fp} = ${f3(b.prec)}, recall ${b.tp}/${b.P} = ${f3(b.rec)}`, `MCC = ${f3(b.mcc)}`] }],
      ex: [['Medical screening: recall matters (do not miss the ill)', 'Spam filters: precision matters (do not bin real mail)', 'Imbalanced classes: use precision, recall, MCC'], ['One number never tells the whole story: look at the matrix', 'Metrics on training data are optimistic']],
    };
  },
  status: (st) => `threshold ${f2(st.t)}`,
  statement: (p, st) => `logistic regression, threshold ${st ? f2(st.t) : p.t}`,
});

/* ---------- ROC and precision–recall ---------- */
scene({
  id: 'roc', fam: 'fnd', name: 'ROC and PR curves', title: 'ROC and precision–recall curves: every threshold at once',
  blurb: 'Instead of one threshold, sweep them all. The <b>ROC curve</b> (from signal detection in the 1940s and 50s, brought to medicine and then to machine learning) plots the true-positive rate against the false-positive rate; the area under it (<b>AUC</b>) is the chance that a random positive scores above a random negative. The <b>precision–recall curve</b> is more honest when positives are rare. In 3-D the ROC curve is lifted by its threshold: the curve climbs from threshold 1 (flag nobody) down to 0 (flag everybody).',
  kind: 'pts', dex: { pts: 'screen' },
  params: [posCls(), { k: 't', l: 'Threshold (Play sweeps 1 → 0)', t: 'num', min: 0.01, max: 0.99, step: 0.01, def: 0.5, live: true }],
  anim: 'step', rate: 5,
  init(p) { const st = { id: ++MKID, t: p.t }; fitScores(st, p); st.roc = rocCurve(st.yb, st.s); st.pr = prCurve(st.yb, st.s); st.auc = aucOf(st.roc); return st; },
  update(st, p) { st.t = p.t; st.id = ++MKID; },
  step(st) { if (st.t <= 0.02 && st.k) return false; st.t = st.k === 0 ? 0.98 : Math.max(0.02, +(st.t - 0.02).toFixed(2)); st.k++; st.id = ++MKID; if (st.t <= 0.02) return false; },
  ax3: () => [['FPR'], ['TPR'], ['t', 'threshold']], cam: () => ({ th: -0.9, ph: 1.0, r: 10, tz: 0.9 }), camKey: () => 'roc',
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'The ROC curve lifted by threshold (orange), its shadow on the floor, and the plane of the current threshold', map: 'The ROC curve: the area under it is the AUC; the dot is the current threshold, the diamond the best by Youden’s J' },
    map: {
      dom: () => ({ x0: 0, x1: 1, y0: 0, y1: 1 }), equal: true, labels: ['false-positive rate', 'true-positive rate'],
      read: (st, pp, x) => { const q = st.roc.pts.reduce((a, r) => (Math.abs(r[0] - x) < Math.abs(a[0] - x) ? r : a)); return `FPR ${f3(q[0])}, TPR ${f3(q[1])} at threshold ${Number.isFinite(q[2]) ? f3(q[2]) : '∞'}`; },
      draw(c, pl, st) {
        const T = themeCols(), P = st.roc.pts.map((q) => [q[0], q[1]]); pl.poly(c, P.concat([[1, 0], [0, 0]]), rgba(HOT, 0.12), null);
        pl.seg(c, 0, 0, 1, 1, rgba(T.ink3, 0.7), 1.2, [4, 4]); pl.line(c, P, HOT, 2.6);
        const b = binStats(st.yb, st.s, st.t), y = youden(st); pl.dot(c, b.fpr, b.rec, 7, HOT, T.ink, 2); pl.text(c, b.fpr, b.rec, `t = ${f2(st.t)}`, { dx: 9, dy: 14, col: T.ink, font: '600 12px Archivo, sans-serif' });
        c.save(); c.translate(pl.sx(y[0]), pl.sy(y[1])); c.rotate(Math.PI / 4); c.fillStyle = SC(2); c.fillRect(-5, -5, 10, 10); c.restore();
        pl.text(c, 0.6, 0.2, `AUC = ${f3(st.auc)}`, { col: T.ink, font: '700 15px Archivo, sans-serif' });
      },
    },
  }),
  d3(V, st) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, T = themeCols(), X = (v) => (v - 0.5) * 4, Y = (v) => (v - 0.5) * 4, Z = (t) => (Number.isFinite(t) ? clamp(t, 0, 1) : 1) * 2.6;
    V.box(g, [0, 0, -0.02], [4.2, 4.2, 0.02], baseHex(), { opacity: 0.5 });
    lines3(V, g, [[[X(0), Y(0), 0.005], [X(1), Y(1), 0.005], ink3(), 0.8]]);
    const P = st.roc.pts; V.curve(g, P.map((q) => [X(q[0]), Y(q[1]), 0.01]), inkHex(), { opacity: 0.6 });
    V.curve(g, P.map((q) => [X(q[0]), Y(q[1]), Z(q[2])]), hexN(HOT), { r: 0.025 });
    lines3(V, g, P.filter((_, i) => i % Math.max(1, Math.round(P.length / 30)) === 0).map((q) => [[X(q[0]), Y(q[1]), 0.01], [X(q[0]), Y(q[1]), Z(q[2])], ink3(), 0.35]));
    V.box(g, [0, 0, Z(st.t)], [4, 4, 0.004], hexN(HOT), { opacity: 0.13 });
    const b = binStats(st.yb, st.s, st.t); V.ball(g, [X(b.fpr), Y(b.rec), Z(st.t)], 0.09, hexN(HOT)); V.ball(g, [X(b.fpr), Y(b.rec), 0.02], 0.05, inkHex());
    V.label(g, `AUC ${f3(st.auc)}`, [X(0.75), Y(0.15), 0.1], inkC(), { ui: true, size: 1.5 });
  },
  legend: () => lineSw(HOT, 'ROC curve') + lineSw(ink3(), 'chance', true) + swatches([[SC(2), 'best by Youden’s J']]),
  hint: 'Move the threshold or press Play to sweep it from 1 to 0 · edit the points in Fig. 2 · drag the 3-D view to turn it',
  tiles(st) {
    const b = binStats(st.yb, st.s, st.t), y = youden(st);
    return [{ l: 'AUC', v: f3(st.auc), s: 'chance a random positive outscores a random negative' }, { l: 'Average precision', v: f3(st.pr.ap), s: `area under the PR curve; chance level ${f3(st.pr.base)}` }, { l: 'At the threshold', v: `TPR ${pct(b.rec, 0)} · FPR ${pct(b.fpr, 0)}`, s: `precision ${pct(b.prec, 0)}` }, { l: 'Best threshold (Youden)', v: Number.isFinite(y[2]) ? f3(y[2]) : '–', s: `TPR − FPR = ${f3(y[1] - y[0])}` }, { l: 'Positives', v: `${b.P} of ${b.P + b.N}`, s: `class ${esc(st.P.cls[st.pos])}` }];
  },
  charts(st) {
    const s0 = st.s.filter((_, i) => !st.yb[i]), s1 = st.s.filter((_, i) => st.yb[i]), hist = (a) => range(20).map((i) => [(i + 0.5) / 20, a.filter((v) => v >= i / 20 && v < (i + 1) / 20 + (i === 19 ? 1e-9 : 0)).length]);
    return { c1: { title: `Precision–recall curve (AP ${f3(st.pr.ap)})`, series: [{ name: 'precision', color: SC(0), data: st.pr.pts.map((q) => [q[0], q[1]]) }, { name: 'chance', color: SC(7), data: [[0, st.pr.base], [1, st.pr.base]], dash: '4 4' }], xlab: 'recall', ylab: 'precision', x0: 0, x1: 1, y0: 0, y1: 1, vlines: [{ x: binStats(st.yb, st.s, st.t).rec, color: HOT }] },
      c2: { title: 'Scores of the two classes', series: [{ name: 'negatives', color: KC(st.pos === 0 ? 1 : 0), data: hist(s0) }, { name: 'positives', color: KC(st.pos), data: hist(s1) }], xlab: 'predicted probability', ylab: 'points', y0: 0, vlines: [{ x: st.t, color: HOT }] } };
  },
  notes(st) { return `<p>AUC ${f3(st.auc)}: ${st.auc > 0.9 ? 'the scores separate the classes well.' : st.auc > 0.75 ? 'useful, but the score distributions overlap.' : 'weak separation.'} The ROC curve does not depend on how common the positives are; the precision–recall curve does, which is why it is preferred when positives are rare (here ${pct(st.pr.base, 0)}).</p>`; },
  theory(st) {
    const P = st.yb.filter((v) => v).length, N = st.yb.length - P; let w = 0; st.s.forEach((a, i) => { if (!st.yb[i]) return; st.s.forEach((b, j) => { if (st.yb[j]) return; w += a > b ? 1 : a === b ? 0.5 : 0; }); }); const mw = P && N ? w / (P * N) : NaN;
    return {
      def: 'For each threshold t: TPR(t) = share of positives with score ≥ t, FPR(t) = share of negatives with score ≥ t. The ROC curve joins (FPR, TPR) from t = ∞ (0, 0) to t = −∞ (1, 1). AUC = P(score of a random positive > score of a random negative), the Mann–Whitney statistic. Precision–recall: (recall, precision) over the same thresholds; average precision AP = Σ (R<sub>k</sub> − R<sub>k−1</sub>) P<sub>k</sub>. Youden’s J = max<sub>t</sub> (TPR − FPR).',
      ax: [['AUC = Mann–Whitney', 'the area equals the share of positive–negative pairs ranked correctly', `${f4(st.auc)} = ${f4(mw)}`, Number.isFinite(mw) ? Math.abs(st.auc - mw) < 1e-9 : '–'], ['Monotone', 'TPR and FPR never fall as the threshold falls', `${st.roc.pts.length} points`, st.roc.pts.every((q, i) => i === 0 || (q[0] >= st.roc.pts[i - 1][0] && q[1] >= st.roc.pts[i - 1][1]))]],
      der: [{ h: 'Counting pairs', li: [`${P} positives × ${N} negatives = ${P * N} pairs`, `${fmtN(w, 6)} ranked correctly (ties count half): AUC = ${f4(mw)}`] }],
      ex: [['Comparing classifiers independently of the threshold', 'Choosing a threshold by its costs', 'PR curves for rare positives (fraud, disease screening)'], ['AUC hides where on the curve a model is good', 'ROC looks rosy when negatives vastly outnumber positives']],
    };
  },
  status: (st) => `threshold ${f2(st.t)}`,
  statement: () => 'ROC and precision–recall of a logistic regression',
});
function aucOf(R) { let a = 0; for (let i = 1; i < R.pts.length; i++) a += (R.pts[i][0] - R.pts[i - 1][0]) * (R.pts[i][1] + R.pts[i - 1][1]) / 2; return a; }
function youden(st) { return st.roc.pts.reduce((a, q) => (q[1] - q[0] > a[1] - a[0] ? q : a), [0, 0, NaN]); }

/* ---------- regularisation paths ---------- */
scene({
  id: 'regpath', fam: 'fnd', name: 'Regularisation paths', title: 'Regularisation paths: every column’s coefficient as the penalty relaxes',
  blurb: 'Solve the penalised regression for a whole range of penalty strengths λ, from so strong that every coefficient is zero to so weak that it is least squares, and draw each coefficient against λ (Efron, Hastie, Johnstone and Tibshirani, 2004; Friedman, Hastie and Tibshirani, 2010). The lasso path shows variables entering one by one, in order of usefulness; noise columns enter last. Cross-validation along the path picks λ. In 3-D each column’s path is a ribbon.',
  kind: 'tab', dex: { tab: 'houses' },
  params: [
    { k: 'pen', l: 'Penalty', t: 'sel', o: PEN_O, def: 'lasso' },
    { k: 'lam', l: 'λ shown (Play sweeps from strong to none)', t: 'num', min: 0.001, max: 300, log: true, def: 2, live: true },
    { k: 'k', l: 'Cross-validation folds', t: 'int', min: 2, max: 10, def: 5 },
    { k: 'seed', l: 'Fold split', t: 'int', min: 1, max: 99, def: 1 },
  ],
  anim: 'step', rate: 6,
  init(p) {
    const T = pb('tab'), st = { id: ++MKID, T, ok: !!(T.y && T.X.length >= 6 && T.cols.length >= 1) }; if (!st.ok) return st;
    const D = design(T.X, T.y), al = penA(p.pen), lm = lamMax(D.Z, D.yc, Math.max(al, 0.05)), L = logspace(lm * 1.05, lm * (al > 0 ? 1e-3 : 2e-5), 60);
    let b = null; st.path = L.map((l) => { b = enet(D.Z, D.yc, l, al, b, 1500); return { l, b: b.slice() }; });
    const fo = foldsOf(T.X.length, Math.min(p.k, T.X.length), p.seed), E = L.map(() => []);
    for (let f = 0; f < Math.min(p.k, T.X.length); f++) { const tr = range(T.X.length).filter((i) => fo[i] !== f), te = range(T.X.length).filter((i) => fo[i] === f), Dt = design(tr.map((i) => T.X[i]), tr.map((i) => T.y[i])); let bb = null; L.forEach((l, j) => { bb = enet(Dt.Z, Dt.yc, l, al, bb, 1500); E[j].push(mean(te.map((i) => (T.y[i] - Dt.ym - dot(Dt.S.f(T.X[i]), bb)) ** 2))); }); }
    st.cv = L.map((l, j) => { const m = mean(E[j]), sd = Math.sqrt(sum(E[j].map((v) => (v - m) ** 2)) / Math.max(1, E[j].length - 1)); return { l, m, se: sd / Math.sqrt(E[j].length) }; });
    const bi = st.cv.reduce((a, q, j) => (q.m < st.cv[a].m ? j : a), 0); st.lmin = st.cv[bi].l; st.l1se = st.cv.find((q) => q.m <= st.cv[bi].m + st.cv[bi].se).l;
    Object.assign(st, { D, al, L }); st.lam = p.lam; st.b = enet(D.Z, D.yc, st.lam, al, null, 3000); st.i = -1;
    return st;
  },
  update(st, p) { if (!st.ok) return; st.lam = p.lam; st.b = enet(st.D.Z, st.D.yc, st.lam, st.al, null, 3000); st.id = ++MKID; },
  step(st) { if (!st.ok) return false; st.i++; if (st.i >= st.path.length) return false; st.lam = st.path[st.i].l; st.b = st.path[st.i].b; st.k++; st.id = ++MKID; if (st.i >= st.path.length - 1) return false; },
  ax3: () => [['log λ'], ['column'], ['β']], cam: () => ({ th: -1.05, ph: 1.15, r: 12.5, tz: 0.2 }), camKey: () => 'rp',
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'Each column’s coefficient as a curtain over log λ, from zero up (or down) to its value; the glass plane is the λ shown', map: 'The coefficient paths (per standard deviation of each column); the vertical line is the λ shown, dashed: chosen by cross-validation' },
    map: {
      dom: (pp, st) => { if (!st || !st.ok) return { x0: -3, x1: 1, y0: -1, y1: 1 }; const bs = st.path.flatMap((q) => q.b), m = Math.max(1e-9, ...bs.map(Math.abs)) * 1.1; return { x0: Math.log10(st.L[st.L.length - 1]), x1: Math.log10(st.L[0]), y0: -m, y1: m }; }, equal: false, labels: ['log₁₀ λ', 'coefficient'],
      read: (st, pp, x) => { if (!st.ok) return ''; const l = 10 ** x, q = st.path.reduce((a, r) => (Math.abs(Math.log(r.l / l)) < Math.abs(Math.log(a.l / l)) ? r : a)); return `λ = ${fmtN(l, 3)}: ${q.b.map((v, j) => `${esc(st.T.cols[j])} ${fmtN(v, 3)}`).join(' · ')}`; },
      draw(c, pl, st) {
        if (!st.ok) return; const T = themeCols(); pl.seg(c, pl.dom.x0, 0, pl.dom.x1, 0, rgba(T.ink3, 0.7), 1);
        st.T.cols.forEach((cn, j) => { pl.line(c, st.path.map((q) => [Math.log10(q.l), q.b[j]]), SC(j), 2.2); const e = st.path[st.path.length - 1]; pl.text(c, Math.log10(e.l), e.b[j], cn, { col: SC(j), font: '600 11px Archivo, sans-serif', dx: 4 }); });
        const v = (l, col, d) => pl.seg(c, Math.log10(l), pl.dom.y0, Math.log10(l), pl.dom.y1, col, 1.6, d); v(st.lmin, SC(2), [5, 4]); v(st.l1se, SC(2), [2, 4]); v(st.lam, HOT, null);
      },
    },
  }),
  d3(V, st) {
    if (!st.ok || !V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, L = st.L, x0 = Math.log10(L[L.length - 1]), x1 = Math.log10(L[0]), X = (l) => (0.5 - (Math.log10(l) - x0) / (x1 - x0)) * 5, p = st.T.cols.length, Y = (j) => (j - (p - 1) / 2) * Math.min(0.75, 5 / p), m = Math.max(1e-9, ...st.path.flatMap((q) => q.b.map(Math.abs))), Z = (v) => (v / m) * 1.8;
    V.box(g, [0, 0, 0], [5.2, p * Math.min(0.75, 5 / p) + 0.3, 0.004], baseHex(), { opacity: 0.22 });
    st.T.cols.forEach((cn, j) => { V.surface(g, (u, v) => { const k = Math.min(st.path.length - 1, Math.round(u * (st.path.length - 1))), q = st.path[k]; return [X(q.l), Y(j), v * Z(q.b[j])]; }, { nu: st.path.length - 1, nv: 1, color: hexN(SC(j)), opacity: 0.55 }); V.curve(g, st.path.map((q) => [X(q.l), Y(j), Z(q.b[j])]), hexN(SC(j)), { r: 0.025 }); V.label(g, cn, [X(L[L.length - 1]) + 0.45, Y(j), Z(st.path[st.path.length - 1].b[j]) + 0.15], SC(j), { ui: true, size: 2 }); });
    V.box(g, [X(st.lam), 0, 0], [0.004, p * Math.min(0.75, 5 / p) + 0.3, 4], hexN(HOT), { opacity: 0.15 });
  },
  legend: (st) => (st.ok ? st.T.cols.map((c, j) => lineSw(SC(j), c)).join('') : ''),
  hint: 'Press Play to relax the penalty step by step · change λ in the setup sheet · edit the table in Fig. 2',
  tiles(st, p) {
    if (!st.ok) return [{ l: 'Data', v: '–', s: 'needs a table with a target column and at least 6 rows' }];
    const q = st.cv.reduce((a, r) => (Math.abs(Math.log(r.l / st.lam)) < Math.abs(Math.log(a.l / st.lam)) ? r : a));
    return [{ l: 'λ', v: fmtN(st.lam, 4), s: st.i >= 0 ? `sweep step ${st.i + 1} of ${st.path.length}` : 'from the setup sheet' }, { l: 'Non-zero coefficients', v: `${st.b.filter((v) => Math.abs(v) > 1e-9).length} of ${st.b.length}`, s: p.pen === 'ridge' ? 'ridge keeps them all' : 'the lasso selects' }, { l: 'Cross-validated error', v: fmtN(q.m, 4), s: `± ${fmtN(q.se, 3)} near this λ` }, { l: 'Best λ by cross-validation', v: fmtN(st.lmin, 3), s: `one-standard-error rule: ${fmtN(st.l1se, 3)}` }, { l: 'Largest coefficient', v: esc(st.T.cols[argmax(st.b.map(Math.abs))]), s: fmtN(st.b[argmax(st.b.map(Math.abs))], 4) + ' per sd' }];
  },
  charts(st, p) {
    if (!st.ok) return {};
    return { c1: { title: `${p.k}-fold cross-validated error along the path`, series: [{ name: 'cross-validated error', color: SC(0), data: st.cv.map((q) => [q.l, q.m]), marks: true }], band: [{ data: st.cv.map((q) => [q.l, q.m - q.se, q.m + q.se]), color: SC(0) }], xlab: 'λ', ylab: 'mean squared error', xlog: true, vlines: [{ x: st.lmin, color: SC(2) }, { x: st.l1se, color: SC(2) }, { x: st.lam, color: HOT }] },
      c2: { title: `Coefficients at λ = ${fmtN(st.lam, 3)} (per sd)`, svg: barsSVG(st.T.cols.map((c, j) => ({ l: c, v: st.b[j], c: SC(j) })), { w: 560, pl: 110 }) } };
  },
  notes(st, p) { if (!st.ok) return '<p>Choose a table with a target column.</p>'; const order = []; st.path.forEach((q) => q.b.forEach((v, j) => { if (Math.abs(v) > 1e-9 && !order.includes(j)) order.push(j); })); return `<p>${p.pen === 'ridge' ? 'Ridge paths shrink smoothly toward zero and none reaches it.' : `Order of entry: ${order.map((j) => esc(st.T.cols[j])).join(' → ')}.`} ${p.pen !== 'ridge' && /Noise/.test(st.T.cols.join(' ')) ? 'The two pure-noise columns enter last and stay small: the lasso has found them out.' : ''}</p><p>Cross-validation picks λ = ${fmtN(st.lmin, 3)}; the one-standard-error rule picks the larger ${fmtN(st.l1se, 3)}, a simpler model that is statistically as good.</p>`; },
  theory(st, p) {
    if (!st.ok) return { def: '', der: [] };
    const n = st.D.Z.length, g = st.D.Z[0].map((_, j) => sum(st.D.Z.map((z, i) => z[j] * (st.D.yc[i] - dot(z, st.b)))) / n);
    return {
      def: 'For each λ on a grid from λ<sub>max</sub> = max<sub>j</sub>|z<sub>j</sub>ᵀy|/(nα) (all coefficients 0) down to λ<sub>max</sub>/1000, minimise (1/2n)‖y − Zβ‖² + λ[α‖β‖₁ + (1 − α)½‖β‖²] by coordinate descent, warm-starting from the previous λ. The lasso path is piecewise linear (the LARS algorithm follows it exactly). Cross-validation: repeat the path on each training fold and average the held-out errors at each λ.',
      ax: [['Optimality', p.pen === 'ridge' ? 'gradient = λβ for every column' : 'for zero coefficients |gradient| ≤ λα', g.map((v) => fmtN(v, 3)).join(', '), p.pen === 'ridge' ? g.every((v, j) => Math.abs(v - st.lam * st.b[j]) < 1e-3 * (1 + Math.abs(v))) : g.every((v, j) => (Math.abs(st.b[j]) < 1e-9 ? Math.abs(v) <= st.lam * st.al * (1 + 1e-3) + 1e-6 : true))], ['Starts at zero', 'at λ_max every coefficient is 0', `λ_max = ${fmtN(st.L[0] / 1.05, 4)}`, p.pen === 'ridge' ? 'not for ridge' : st.path[0].b.every((v) => Math.abs(v) < 1e-9)]],
      der: [{ h: `At λ = ${fmtN(st.lam, 4)}`, li: [st.T.cols.map((c, j) => `${esc(c)} ${fmtN(st.b[j], 4)}`).join(', ')] }],
      ex: [['Seeing which columns matter, and in which order', 'Choosing λ honestly by cross-validation', 'Many columns, few rows'], ['Correlated columns: paths can swap and jump', 'The path’s order is not a ranking of causal importance']],
    };
  },
  status: (st) => (st.ok ? `λ = ${fmtN(st.lam, 4)}` : 'no data'),
  statement: (p) => `${PEN_O.find((q) => q[0] === p.pen)[1].split(' (')[0]} path with ${p.k}-fold cross-validation`,
});

addCases(
  { id: 'gd-ravine', sid: 'gd', p: { surf: 'ravine', race: 'three', lr: 0.016, lrA: 0.2, iters: 150 }, play: true, speed: 45, xp: true, title: 'Zig-zag in a ravine', note: 'The ravine curves 100 times more steeply across than along. Plain gradient descent (blue) bounces from wall to wall and crawls along the floor; momentum (orange) overshoots at first, then builds speed along the valley and finishes far ahead; Adam (teal) scales each direction’s step, heads almost straight for the floor, then hovers near the bottom. Compare the loss curves in the chart.' },
  { id: 'gd-adam', sid: 'gd', p: { surf: 'rosen', race: 'all', lr: 0.001, lrA: 0.05, iters: 2000 }, play: true, speed: 80, xp: true, title: 'Six optimisers race through Rosenbrock’s valley', note: 'All six start on the far side of the banana-shaped valley. Plain gradient descent must use a tiny step (the valley walls are a thousand times steeper than its floor) and is still far from (1, 1) after 2000 steps. Momentum and Nesterov build speed along the curving floor and reach the minimum; Adam gets close. AdaGrad’s steps shrink forever, and RMSProp keeps a fixed step size and jitters along the floor. The chart shows the loss on a log scale.' },
  { id: 'gd-saddle', sid: 'gd', p: { surf: 'saddle', race: 'three', lr: 0.05, lrA: 0.05, iters: 300 }, play: true, speed: 55, title: 'Stuck on a saddle', note: 'The start sits almost exactly on the ridge between two valleys. The gradient across the ridge is nearly zero, so plain gradient descent lingers at the saddle point for a long time; momentum escapes much sooner.' },
  { id: 'gd-lr', sid: 'gd', p: { surf: 'ravine', race: 'gd', lr: 0.0205, iters: 80 }, play: true, speed: 35, title: 'A learning rate just too large', note: 'In this ravine gradient descent is stable only for learning rates below 2/100 = 0.02. At 0.0205 each bounce across the ravine is a little bigger than the last, and the path flies out.' },
  { id: 'gd-noise', sid: 'gd', p: { surf: 'bumpy', race: 'gd', lr: 0.05, noise: 1.5, iters: 600, seed: 3, x0: 0, y0: 2 }, end: true, title: 'Noise shakes it out of a local minimum', note: 'Started at (0, 2), noise-free gradient descent settles in a shallow dip at (0.1, 1.2), 0.35 above the best value. With noisy gradients, as in stochastic gradient descent on mini-batches, it jitters over the small bump and into the deep valley at (1.7, 1.3); here it ends 0.01 above the minimum. Set the noise to 0 and compare, or try other noise seeds: most of them escape, a few stay trapped.' },
  { id: 'bv-degree', sid: 'biasvar', p: { f: 'sine', model: 'poly', deg: 9, n: 40, sd: 0.3, sets: 60 }, play: true, speed: 55, xp: true, title: 'A flexible model: low bias, high variance', note: 'Sixty training sets of 40 points from the same sine wave, each fitted by a degree-9 polynomial. Their average (orange) is close to the truth, so the bias is small, but the fits scatter wildly, especially near the edges: high variance. In the chart, the total error is a U over the degree.' },
  { id: 'bv-simple', sid: 'biasvar', p: { f: 'sine', model: 'poly', deg: 1, n: 40, sd: 0.3, sets: 60 }, end: true, title: 'A simple model: high bias, low variance', note: 'Straight lines barely differ from one training set to the next (low variance), but all of them miss the wave in the same way (high bias).' },
  { id: 'bv-knn', sid: 'biasvar', p: { f: 'step', model: 'knn', k: 3, n: 40, sd: 0.2, sets: 60 }, end: true, title: 'k nearest neighbours: k sets the balance', note: 'Averaging the 3 nearest points follows the steps closely but wobbles from set to set. Raise k and the fits smooth out, but round off the jumps (more bias).' },
  { id: 'cv-select', sid: 'cv', pb: { xy: 'sine' }, p: { k: 5, dmax: 10, deg: 3 }, play: true, speed: 30, xp: true, title: 'Five-fold cross-validation picks a degree', note: 'Each step holds out one fold (ringed points) and fits every degree on the other four. The 3-D bars fill row by row: high degrees give tall bars (large held-out error) in some folds. The average over folds, with its standard error, picks the degree.' },
  { id: 'cv-loo', sid: 'cv', pb: { xy: 'quad' }, p: { k: 20, dmax: 8, deg: 2 }, end: true, title: 'Many folds on a parabola', note: 'Twenty folds of a 30-point parabola: nearly leave-one-out. The cross-validated error drops sharply at degree 2 and is flat after that, so the minimum lands on degree 7 by chance. The one-standard-error rule picks degree 3, a hair from the true degree 2: when the curve is flat, prefer the simpler model.' },
  { id: 'cm-overlap', sid: 'metrics', pb: { pts: 'overlap' }, p: { pos: '1', t: 0.5 }, play: true, speed: 30, xp: true, title: 'Sweeping the threshold through a confusion matrix', note: 'Two overlapping clouds and a logistic regression. Play sweeps the threshold from 0 to 1: the boundary line slides across the map, and in 3-D the counts flow from false positives (top right) to false negatives (bottom left). Precision rises while recall falls.' },
  { id: 'cm-rare', sid: 'metrics', pb: { pts: 'screen' }, p: { pos: '1', t: 0.5 }, title: 'When positives are rare, accuracy flatters', note: 'Thirty per cent of the patients are ill. A classifier that called everybody healthy would already be 70 per cent accurate. Look at recall and MCC instead, and lower the threshold if missing an ill patient is costly.' },
  { id: 'roc-screen', sid: 'roc', pb: { pts: 'screen' }, p: { pos: '1', t: 0.5 }, play: true, speed: 30, xp: true, title: 'Tracing the ROC curve of a screening test', note: 'Play lowers the threshold from 1 to 0. The point climbs the ROC curve (more ill patients caught, more healthy ones flagged); in 3-D the curve rises with the threshold and the glass plane slides down. The area under the curve is the chance that an ill patient scores higher than a healthy one.' },
  { id: 'roc-xor', sid: 'roc', pb: { pts: 'xor' }, p: { pos: '1', t: 0.5 }, title: 'A straight line cannot rank XOR', note: 'Logistic regression scores points by one straight line. On XOR every straight line leaves half of each class on each side, so its scores put a positive above a negative barely more often than a coin would: AUC about 0.52, and the ROC curve hugs the diagonal. A model that can bend (a tree, k nearest neighbours or a neural network) scores near 1.' },
  { id: 'rp-lasso', sid: 'regpath', pb: { tab: 'houses' }, p: { pen: 'lasso', lam: 50, k: 5 }, play: true, speed: 35, xp: true, title: 'Lasso path: columns enter one by one', note: 'Seven columns predict a house price; two are pure noise. As the penalty relaxes, floor area enters first, then distance, age and the garden; rooms, which mostly repeats floor area, comes later, and the two noise columns enter last and stay near zero. Cross-validation (left chart) picks the λ where the error stops falling.' },
  { id: 'rp-ridge', sid: 'regpath', pb: { tab: 'houses' }, p: { pen: 'ridge', lam: 50, k: 5 }, end: true, title: 'Ridge path: everything shrinks together', note: 'Ridge never sets a coefficient to zero: all seven grow smoothly from 0. Correlated columns (floor area and rooms) share the effect.' },
  { id: 'rp-cars', sid: 'regpath', pb: { tab: 'cars' }, p: { pen: 'enet', lam: 5, k: 5 }, end: true, title: 'Elastic net on cars', note: 'Engine size, power and weight are strongly correlated. The elastic net (half lasso, half ridge) brings the three in together and lets them share the effect, where the lasso alone tends to favour one. The number of doors never enters.' },
);
