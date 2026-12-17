/* =====================================================================
   Regression: least squares (and robust losses) fitted by gradient
   descent on a visible loss surface, polynomial regression, and the
   geometry of ridge and lasso penalties
   ===================================================================== */
const LOSS_O = [['sq', 'squared error (least squares)'], ['abs', 'absolute error (least absolute deviations)'], ['huber', 'Huber (squared near 0, absolute far out)']];
const lossD = (k, r, d) => (k === 'sq' ? 2 * r : k === 'abs' ? Math.sign(r) : Math.abs(r) <= d ? r : d * Math.sign(r));
const lossV = (k, r, d) => (k === 'sq' ? r * r : k === 'abs' ? Math.abs(r) : Math.abs(r) <= d ? 0.5 * r * r : d * (Math.abs(r) - 0.5 * d));
const trueF = (D) => { if (!D.f) return null; try { return compileReal(D.f, ['x']); } catch (e) { return null; } };
function lineFit(U, y, w) { let sw = 0, su = 0, sy = 0, suu = 0, suy = 0; U.forEach((u, i) => { const v = w ? w[i] : 1; sw += v; su += v * u; sy += v * y[i]; suu += v * u * u; suy += v * u * y[i]; }); const d = sw * suu - su * su; if (Math.abs(d) < 1e-14) return [sy / Math.max(sw, 1e-12), 0]; const b = (sw * suy - su * sy) / d; return [(sy - b * su) / sw, b]; }
function robustFit(U, y, k, d) { let ab = lineFit(U, y); if (k === 'sq') return ab; for (let it = 0; it < 80; it++) { const w = U.map((u, i) => { const r = Math.abs(y[i] - ab[0] - ab[1] * u); return k === 'abs' ? 1 / Math.max(r, 1e-6) : r <= d ? 1 : d / r; }); ab = lineFit(U, y, w); } return ab; }

/* ---------- linear regression ---------- */
scene({
  id: 'linreg', fam: 'reg', name: 'Linear regression', title: 'Least squares: the line that makes the squared misses smallest',
  blurb: 'Fit y ≈ a + b·x by making the <b>sum of squared residuals</b> as small as possible (Legendre, 1805; Gauss, 1809). Galton (1886) found that children of tall parents are tall, but less so: the fitted slope is below 1, <b>regression to the mean</b>, which gave the method its name. The squared error is a bowl over the two parameters; the exact answer is its bottom (the normal equations), and <b>gradient descent</b> rolls there step by step. Switch to absolute or Huber error and the bowl changes shape, and outliers lose their pull.',
  kind: 'xy', dex: { xy: 'heights' },
  params: [
    { k: 'loss', l: 'Loss', t: 'sel', o: LOSS_O, def: 'sq' },
    { k: 'delta', l: 'Huber δ', t: 'num', min: 0.01, max: 20, log: true, def: 1, vis: (p) => p.loss === 'huber' },
    { k: 'scale', l: 'Centre and scale x first', t: 'bool', def: true, h: 'Fit y = a + b·(x − mean)/sd. Without it, the intercept and slope are tangled and gradient descent crawls along a narrow valley.' },
    { k: 'lr', l: 'Learning rate', t: 'num', min: 0.000001, max: 1.5, log: true, def: 0.1 },
    { k: 'iters', l: 'Gradient steps', t: 'int', min: 5, max: 3000, def: 120 },
    { k: 'squares', l: 'Draw the squared residuals', t: 'bool', def: true, g: 'disp', live: true },
    { k: 'diag', l: 'Draw the line y = x', t: 'bool', def: false, g: 'disp', live: true },
  ],
  anim: 'step', rate: 4,
  init(p) {
    const D = pb('xy'), P = D.P, xs = P.map((q) => q[0]), y = P.map((q) => q[1]), n = P.length, st = { id: ++MKID, D, P, n, it: 0, ok: n >= 2 };
    if (!st.ok) return st;
    const mx = mean(xs), sx = Math.sqrt(mean(xs.map((v) => (v - mx) ** 2))) || 1, my = mean(y), sy = Math.sqrt(mean(y.map((v) => (v - my) ** 2))) || 1;
    const U = p.scale ? xs.map((v) => (v - mx) / sx) : xs.slice(); Object.assign(st, { xs, y, mx, sx, my, sy, U });
    st.ols = lineFit(U, y); st.opt = robustFit(U, y, p.loss, p.delta);
    st.ab = [Math.min(...y), -st.ols[1] || -sy]; if (!p.scale) st.ab = [st.ols[0] + 3 * sy, 0];
    st.path = [st.ab.slice()]; st.L = [[0, lossOf(st, p, st.ab)]];
    const ra = p.scale ? Math.max(Math.abs(st.ab[0] - st.opt[0]), 2 * sy) * 1.25 : Math.max(Math.abs(st.ab[0] - st.opt[0]), 3 * sy) * 1.25, rb = p.scale ? Math.max(Math.abs(st.ab[1] - st.opt[1]), 2 * sy) * 1.25 : Math.max(Math.abs(st.ols[1]), sy / sx) * 1.6;
    st.box = [st.opt[0] - ra, st.opt[0] + ra, st.opt[1] - rb, st.opt[1] + rb];
    return st;
  },
  step(st, p) {
    if (!st.ok || st.it >= p.iters) return false;
    const [a, b] = st.ab, g = [0, 0]; st.U.forEach((u, i) => { const d = lossD(p.loss, st.y[i] - a - b * u, p.delta); g[0] -= d / st.n; g[1] -= (d * u) / st.n; });
    st.ab = [a - p.lr * g[0], b - p.lr * g[1]]; st.g = g; st.it++; st.path.push(st.ab.slice()); st.L.push([st.it, lossOf(st, p, st.ab)]);
    st.k = st.it; st.id = ++MKID; if (!Number.isFinite(st.ab[0] + st.ab[1])) { st.blown = true; return false; } if (st.it >= p.iters) return false;
  },
  ax3: () => [['a', 'intercept'], ['b', 'slope'], ['L', 'loss']], cam: () => ({ th: -0.9, ph: 1.0, r: 9.5, tz: 0.4 }), camKey: () => 'bowl',
  layout: (p) => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: `The ${p.loss === 'sq' ? 'squared-error bowl' : p.loss === 'abs' ? 'absolute-error funnel' : 'Huber loss surface'} over intercept and slope${p.scale ? ' (of the scaled x)' : ''}; the path is gradient descent, the white pin the exact minimum`, map: 'The data, the current line (orange) and the best line (dashed); each miss drawn as a residual' + (p.squares && p.loss === 'sq' ? ' and its square' : '') },
    map: {
      dom: () => xyDom(pb('xy')), labels: ['x', 'y'], click: xyClick,
      read: (st, pp, x) => (st.ok ? `x = ${f3(x)} → current line ${f3(lineAt(st, pp, st.ab, x))}, best ${f3(lineAt(st, pp, st.opt, x))}` : ''),
      draw(c, pl, st, pp) {
        if (!st.ok) return; const T = themeCols(), f = (x) => lineAt(st, pp, st.ab, x), fo = (x) => lineAt(st, pp, st.opt, x);
        if (pp.diag) { const d = pl.dom; pl.seg(c, Math.max(d.x0, d.y0), Math.max(d.x0, d.y0), Math.min(d.x1, d.y1), Math.min(d.x1, d.y1), rgba(T.ink3, 0.7), 1.2, [2, 4]); }
        st.P.forEach(([x, y]) => { const yh = f(x); if (pp.squares && pp.loss === 'sq') { const s = Math.abs(y - yh), X0 = pl.sx(x), Y0 = pl.sy(Math.max(y, yh)), side = Math.abs(pl.sy(0) - pl.sy(s)); c.fillStyle = rgba(HOT, 0.1); c.fillRect(X0, Y0, side * (pl.sx(x + 1) > X0 ? 1 : -1), side); } pl.seg(c, x, y, x, yh, rgba(HOT, 0.75), 1.2); });
        fnLine(c, pl, fo, T.ink3, 1.6, [6, 4]); fnLine(c, pl, f, HOT, 2.6);
        drawPts(c, pl, st.P.map((q) => [q[0], q[1], 0]), { col: () => T.blue });
      },
    },
  }),
  d3(V, st, p) {
    if (!st.ok || !V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, b = st.box, X = (a) => ((a - b[0]) / (b[1] - b[0]) - 0.5) * 4.8, Y = (s) => ((s - b[2]) / (b[3] - b[2]) - 0.5) * 4.8, Lmin = lossOf(st, p, st.opt);
    let Lmax = Lmin; for (let i = 0; i <= 8; i++) for (let j = 0; j <= 8; j++) Lmax = Math.max(Lmax, lossOf(st, p, [b[0] + ((b[1] - b[0]) * i) / 8, b[2] + ((b[3] - b[2]) * j) / 8]));
    const Z = (L) => Math.min(3.2, ((L - Lmin) / (Lmax - Lmin || 1)) * 2.8);
    V.surface(g, (u, v) => { const a = b[0] + (b[1] - b[0]) * u, s = b[2] + (b[3] - b[2]) * v; return [X(a), Y(s), Z(lossOf(st, p, [a, s]))]; }, { nu: 48, nv: 48, colorFn: (u, v, P) => { const c = DIVR(clamp(0.15 + P[2] / 3.2, 0, 1)); return [c[0] / 255, c[1] / 255, c[2] / 255]; }, opacity: 0.82, wire: 12, wireOpacity: 0.12 });
    const pts = st.path.filter((q) => q[0] >= b[0] && q[0] <= b[1] && q[1] >= b[2] && q[1] <= b[3]).map((q) => [X(q[0]), Y(q[1]), Z(lossOf(st, p, q)) + 0.04]);
    if (pts.length > 1) V.curve(g, pts, hexN(HOT), { r: 0.02 }); if (pts.length) V.ball(g, pts[pts.length - 1], 0.09, hexN(HOT));
    V.cyl(g, [X(st.opt[0]), Y(st.opt[1]), 0], [X(st.opt[0]), Y(st.opt[1]), 0.9], 0.02, inkHex()); V.ball(g, [X(st.opt[0]), Y(st.opt[1]), 0.92], 0.06, 0xffffff);
  },
  legend: () => lineSw(HOT, 'gradient descent / current line') + lineSw(ink3(), 'exact best line', true),
  hint: 'Click in the map to add a point (Shift-click removes one) · edit the pairs in Fig. 2 · drag the 3-D view to turn it',
  tiles(st, p) {
    if (!st.ok) return [{ l: 'Data', v: '–', s: 'needs at least two points' }];
    const sl = (ab) => (p.scale ? ab[1] / st.sx : ab[1]), ic = (ab) => (p.scale ? ab[0] - (ab[1] * st.mx) / st.sx : ab[0]), r2 = 1 - mean(st.P.map(([x, y]) => (y - lineAt(st, p, st.opt, x)) ** 2)) / (st.sy * st.sy || 1);
    return [{ l: 'Best line', v: `y = ${fmtN(ic(st.opt), 4)} + ${fmtN(sl(st.opt), 4)}x`, s: p.loss === 'sq' ? 'least squares, exact' : 'minimum of the chosen loss' }, { l: 'Gradient descent', v: st.blown ? 'diverged' : `y = ${fmtN(ic(st.ab), 4)} + ${fmtN(sl(st.ab), 4)}x`, s: `step ${st.it} of ${p.iters}` }, { l: 'Loss now / at best', v: `${fmtN(lossOf(st, p, st.ab), 4)} / ${fmtN(lossOf(st, p, st.opt), 4)}`, s: p.loss === 'sq' ? 'mean squared residual' : p.loss === 'abs' ? 'mean absolute residual' : 'mean Huber loss' }, { l: 'R²', v: f3(r2), s: p.loss === 'sq' ? 'share of the variance of y the best line explains' : 'by squared error; can fall below 0 for a robust line' }, { l: 'Slope', v: fmtN(sl(st.opt), 4), s: pb('xy').name === 'Parents and children' || /heights|Galton/.test(pb('xy').name) ? 'below 1: regression to the mean' : 'change in y per unit of x' }];
  },
  charts(st, p) {
    if (!st.ok) return {};
    return { c1: { title: 'Loss along the gradient-descent path', series: [{ name: 'loss', color: SC(0), data: st.L.filter((q) => Number.isFinite(q[1])) }, { name: 'minimum', color: SC(2), data: [[0, lossOf(st, p, st.opt)], [Math.max(1, st.it), lossOf(st, p, st.opt)]], dash: '5 4' }], xlab: 'step', ylab: 'loss', ylog: p.loss === 'sq' },
      c2: { title: 'Residuals of the best line', series: [{ name: 'residual', color: SC(0), data: st.P.map(([x, y]) => [x, y - lineAt(st, p, st.opt, x)]), dots: true }, { name: 'zero', color: SC(7), data: [[Math.min(...st.xs), 0], [Math.max(...st.xs), 0]], dash: '3 4', w: 1 }], xlab: 'x', ylab: 'y − ŷ' } };
  },
  notes(st, p) { if (!st.ok) return ''; return `<p>${st.blown ? '<b>The learning rate is too large: the steps overshoot and grow.</b> ' : ''}${p.scale ? 'With x centred and scaled, the loss surface has no long, narrow valley, and gradient descent heads almost straight for the bottom.' : 'Without scaling, the intercept and slope trade off along a long, narrow valley: the learning rate must be tiny and gradient descent crawls. Switch on scaling and compare.'}</p><p>${p.loss === 'sq' ? 'Squared error punishes big misses heavily, so a few outliers can pull the line (try the outliers data). Absolute or Huber error resists them.' : p.loss === 'abs' ? 'Absolute error fits a line through the conditional median: outliers barely move it. The surface is a funnel with creases, so gradient descent zig-zags near the bottom.' : `Huber loss is squared within δ = ${p.delta} of the line and absolute beyond it: smooth like least squares, robust like absolute error.`}</p>`; },
  theory(st, p) {
    if (!st.ok) return { def: '', der: [] };
    const U = st.U, y = st.y, n = st.n, mu = mean(U), Suu = sum(U.map((u) => (u - mu) ** 2)), Suy = sum(U.map((u, i) => (u - mu) * (y[i] - st.my))), b = Suu ? Suy / Suu : 0, a = st.my - b * mu, res = y.map((v, i) => v - a - b * U[i]);
    return {
      def: 'Minimise L(a, b) = (1/n) Σ (y<sub>i</sub> − a − b u<sub>i</sub>)². Setting both partial derivatives to zero gives the normal equations; their solution is b = S<sub>uy</sub>/S<sub>uu</sub>, a = ȳ − b ū, where S<sub>uu</sub> = Σ(u<sub>i</sub> − ū)², S<sub>uy</sub> = Σ(u<sub>i</sub> − ū)(y<sub>i</sub> − ȳ). Gradient descent instead repeats (a, b) ← (a, b) − η ∇L, with ∂L/∂a = −(2/n) Σ r<sub>i</sub> and ∂L/∂b = −(2/n) Σ r<sub>i</sub>u<sub>i</sub>. Robust versions replace the square by |r| or the Huber function.',
      ax: [
        ['Residuals balance', 'least-squares residuals sum to 0', fmtN(sum(res), 3), Math.abs(sum(res)) < 1e-8 * n * (st.sy + 1)],
        ['Uncorrelated', 'residuals are uncorrelated with x', fmtN(sum(res.map((r, i) => r * U[i])), 3), Math.abs(sum(res.map((r, i) => r * U[i]))) < 1e-7 * n * (st.sy + 1) * (Math.abs(mu) + 1)],
        ['Through the means', 'the line passes through (x̄, ȳ)', `ŷ(x̄) = ${fmtN(a + b * mu, 6)}, ȳ = ${fmtN(st.my, 6)}`, Math.abs(a + b * mu - st.my) < 1e-8 * (Math.abs(st.my) + 1)],
        ['Gradient descent', 'converges to the same line', `(${fmtN(st.ab[0], 4)}, ${fmtN(st.ab[1], 4)}) vs (${fmtN(st.opt[0], 4)}, ${fmtN(st.opt[1], 4)})`, st.blown ? false : Math.hypot(st.ab[0] - st.opt[0], st.ab[1] - st.opt[1]) < 1e-3 * (st.sy + Math.abs(st.opt[0])) ? true : 'not yet'],
      ],
      der: [
        { h: '1 · The sums', li: [`n = ${n}, ū = ${fmtN(mu, 5)}, ȳ = ${fmtN(st.my, 5)}`, `S<sub>uu</sub> = ${fmtN(Suu, 5)}, S<sub>uy</sub> = ${fmtN(Suy, 5)}`] },
        { h: '2 · The least-squares line', li: [`b = ${fmtN(Suy, 5)} / ${fmtN(Suu, 5)} = ${fmtN(b, 5)}`, `a = ${fmtN(st.my, 5)} − ${fmtN(b, 5)} × ${fmtN(mu, 5)} = ${fmtN(a, 5)}`, p.scale ? `back in the units of x: slope ${fmtN(b / st.sx, 5)}, intercept ${fmtN(a - (b * st.mx) / st.sx, 5)}` : 'x is used as it is'] },
        { h: `3 · Gradient descent, step ${st.it}`, li: [st.g ? `∇L = (${fmtN(st.g[0], 4)}, ${fmtN(st.g[1], 4)})` : 'no step yet', `(a, b) = (${fmtN(st.ab[0], 4)}, ${fmtN(st.ab[1], 4)})`] },
      ],
      ex: [['A trend with roughly constant noise', 'Explaining: the slope is interpretable', 'The base of most of statistics (t-tests, ANOVA)'], ['Curves (use polynomial or other features)', 'Outliers (squared error lets them dominate)', 'Noise that grows with x (weighted least squares)']],
    };
  },
  status: (st, p) => (st.ok ? `gradient step ${st.it} of ${p.iters}` : 'no data'),
  statement: (p) => `fit a line by ${LOSS_O.find((l) => l[0] === p.loss)[1]}`,
});
function lossOf(st, p, ab) { let s = 0; st.U.forEach((u, i) => (s += lossV(p.loss, st.y[i] - ab[0] - ab[1] * u, p.delta))); return s / st.n; }
function lineAt(st, p, ab, x) { return ab[0] + ab[1] * (p.scale ? (x - st.mx) / st.sx : x); }

/* ---------- polynomial regression ---------- */
scene({
  id: 'poly', fam: 'reg', name: 'Polynomial regression', title: 'Polynomials: more wiggle, better fit, worse predictions',
  blurb: 'Fit y with a polynomial a<sub>0</sub> + a<sub>1</sub>x + … + a<sub>d</sub>x<sup>d</sup>: still least squares, because the model is linear in its coefficients. Each extra degree can only lower the error on the training points; with as many coefficients as points it passes through every one. But the error on <b>held-out</b> points falls and then rises: the model has started to fit the noise (<b>overfitting</b>). The 3-D view stacks the fitted curve of every degree side by side, coloured by its held-out error.',
  kind: 'xy', dex: { xy: 'sine' },
  params: [
    { k: 'deg', l: 'Degree d (Play raises it from here)', t: 'int', min: 0, max: 15, def: 3, live: true },
    { k: 'test', l: 'Held out for testing', t: 'num', min: 0, max: 0.6, step: 0.05, def: 0.3 },
    { k: 'seed', l: 'Random split', t: 'int', min: 1, max: 99, def: 2 },
  ],
  anim: 'step', rate: 1.6,
  init(p) {
    const D = pb('xy'), te = splitIdx(D.P.length, p.test, p.seed), tr = D.P.filter((_, i) => !te[i]), ts = D.P.filter((_, i) => te[i]), xs = D.P.map((q) => q[0]);
    const lo = Math.min(D.lo ?? Infinity, ...xs), hi = Math.max(D.hi ?? -Infinity, ...xs), ft = trueF(D), st = { id: ++MKID, D, te, tr, ts, lo, hi, ft, d: p.deg };
    st.fits = range(16).map((d) => (tr.length ? polyFit(tr, d, 0, lo, hi) : null));
    st.err = st.fits.map((F, d) => ({ d, tr: F ? mseOf(tr, F.f) : NaN, ts: F && ts.length ? mseOf(ts, F.f) : NaN, tf: F && ft ? mean(range(200).map((i) => { const x = lo + ((hi - lo) * (i + 0.5)) / 200; return (F.f(x) - ft(x)) ** 2; })) + (D.sd || 0) ** 2 : NaN }));
    return st;
  },
  update(st, p) { st.d = p.deg; st.id = ++MKID; },
  step(st) { if (st.d >= 15) return false; st.d++; st.k++; st.id = ++MKID; if (st.d >= 15) return false; },
  ax3: () => [['x'], ['d', 'degree'], ['y']], cam: () => ({ th: -1.25, ph: 1.12, r: 14, tz: 1.0 }), camKey: () => 'poly',
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'The fitted curve of every degree, side by side (front: degree 0); colour = held-out error, green good, red bad; orange = the degree shown', map: 'Training points (filled), held-out points (hollow), the true curve (dashed, if known) and the fit of degree d' },
    map: {
      dom: () => xyDom(pb('xy')), equal: false, labels: ['x', 'y'], click: xyClick,
      read: (st, pp, x) => { const F = st.fits[st.d]; return F ? `x = ${f3(x)} → degree-${st.d} fit ${f3(F.f(x))}${st.ft ? `, truth ${f3(st.ft(x))}` : ''}` : ''; },
      draw(c, pl, st) {
        const T = themeCols(), F = st.fits[st.d]; if (st.ft) fnLine(c, pl, st.ft, T.ink3, 1.4, [5, 4]);
        if (F) { c.save(); const R = pl.plotRect(); c.beginPath(); c.rect(R.x, R.y, R.w, R.h); c.clip(); fnLine(c, pl, F.f, HOT, 2.6, null, 400); c.restore(); }
        drawPts(c, pl, st.D.P.map((q) => [q[0], q[1], 0]), { col: () => T.blue, hollow: (i) => st.te[i] });
      },
    },
  }),
  d3(V, st) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, dm = xyDom(st.D), X = (x) => ((x - dm.x0) / (dm.x1 - dm.x0) - 0.5) * 5, Z = (y) => clamp((y - dm.y0) / (dm.y1 - dm.y0), -0.15, 1.15) * 2.6, Yd = (d) => (d - 7.5) * 0.34;
    const es = st.err.map((e) => e.ts).filter(Number.isFinite), lo = es.length ? Math.log(Math.min(...es)) : 0, hi = es.length ? Math.log(Math.max(...es)) : 1;
    V.box(g, [0, 0, -0.02], [5.2, 16 * 0.34 + 0.3, 0.02], baseHex(), { opacity: 0.45 });
    st.fits.forEach((F, d) => {
      if (!F) return; const pts = range(121).map((i) => { const x = dm.x0 + ((dm.x1 - dm.x0) * i) / 120; return [X(x), Yd(d), Z(F.f(x))]; }), e = st.err[d].ts, t = Number.isFinite(e) && hi > lo ? (Math.log(e) - lo) / (hi - lo) : 0.5;
      V.curve(g, pts, d === st.d ? hexN(HOT) : hexN(rgbHex(mixRGB([58, 157, 93], [210, 74, 60], t))), { r: d === st.d ? 0.03 : 0.013 });
      if (d % 3 === 0 || d === st.d) V.label(g, 'd = ' + d, [X(dm.x1) + 0.35, Yd(d), 0.1], d === st.d ? HOT : ink2(), { ui: true, size: 1.7 });
    });
    balls3(V, g, st.D.P.map((q, i) => ({ p: [X(q[0]), Yd(st.d), Z(q[1])], c: st.te[i] ? '#ffffff' : themeCols().blue, r: 0.045 })));
    if (st.ft) V.curve(g, range(121).map((i) => { const x = dm.x0 + ((dm.x1 - dm.x0) * i) / 120; return [X(x), Yd(-1.2), Z(st.ft(x))]; }), hexN(ink3()), { r: 0.014 });
  },
  legend: () => lineSw(HOT, 'fit of degree d') + lineSw(ink3(), 'true curve', true) + '<span>● training · ○ held out</span>',
  hint: 'Press Play to raise the degree one step at a time · click in the map to add a point · drag the 3-D view to turn it',
  tiles(st, p) {
    const e = st.err[st.d], best = st.err.filter((q) => Number.isFinite(q.ts)).reduce((a, q) => (q.ts < a.ts ? q : a), { ts: Infinity, d: '–' });
    return [{ l: 'Degree', v: String(st.d), s: `${st.d + 1} coefficients for ${st.tr.length} training points` }, { l: 'Training error', v: fmtN(e.tr, 4), s: 'mean squared' }, { l: 'Held-out error', v: fmtN(e.ts, 4), s: st.ts.length ? `${st.ts.length} points the fit never saw` : 'nothing held out' }, { l: 'Best degree on held-out points', v: String(best.d), s: Number.isFinite(best.ts) ? `error ${fmtN(best.ts, 4)}` : '' }, { l: 'Error against the truth', v: Number.isFinite(e.tf) ? fmtN(e.tf, 4) : '–', s: st.ft ? 'expected squared error on new points' : 'unknown for this data' }];
  },
  charts(st) {
    const F = st.fits[st.d];
    return { c1: { title: 'Training error falls; held-out error falls, then rises', series: [{ name: 'training', color: SC(0), data: st.err.filter((e) => Number.isFinite(e.tr)).map((e) => [e.d, Math.max(1e-8, e.tr)]), marks: true }, { name: 'held out', color: SC(3), data: st.err.filter((e) => Number.isFinite(e.ts)).map((e) => [e.d, e.ts]), marks: true }].concat(st.ft ? [{ name: 'against the truth', color: SC(2), data: st.err.filter((e) => Number.isFinite(e.tf)).map((e) => [e.d, e.tf]), dash: '5 4' }] : []), xlab: 'degree', ylab: 'mean squared error', ylog: true, vlines: [{ x: st.d, color: HOT }] },
      c2: { title: `Coefficient sizes at degree ${st.d}`, series: [{ name: '|aₖ| (x scaled to −1…1)', color: SC(4), data: F ? F.w.map((w, k) => [k, Math.max(1e-6, Math.abs(w))]) : [], marks: true }], xlab: 'k', ylab: '|aₖ|', ylog: true } };
  },
  notes(st) { const e = st.err[st.d], best = st.err.filter((q) => Number.isFinite(q.ts)).reduce((a, q) => (q.ts < a.ts ? q : a), { ts: Infinity, d: 0 }); return `<p>Degree ${st.d}: training error ${fmtN(e.tr, 3)}, held-out error ${fmtN(e.ts, 3)}. ${st.d >= st.tr.length - 1 ? '<b>The curve passes through every training point</b>, and swings wildly between them. ' : ''}The held-out error is lowest at degree ${best.d}.</p><p>High-degree fits need huge coefficients that cancel each other (right chart): a sign of fitting noise. Ridge regression shrinks them (see Ridge and lasso), and cross-validation picks the degree without wasting a fixed test set.</p>`; },
  theory(st) {
    const errs = st.err.filter((e) => Number.isFinite(e.tr)).map((e) => e.tr), F = st.fits[st.d];
    return {
      def: 'With features 1, t, t², …, t<sup>d</sup> (t = x scaled to −1…1), the coefficients minimise Σ(y<sub>i</sub> − Σ<sub>k</sub> a<sub>k</sub>t<sub>i</sub><sup>k</sup>)²: an ordinary least-squares problem with design matrix A<sub>ik</sub> = t<sub>i</sub><sup>k</sup> (a Vandermonde matrix), solved here by QR factorisation. The models are nested: degree d + 1 contains degree d (set a<sub>d+1</sub> = 0).',
      ax: [
        ['Nested models', 'training error never rises with the degree', errs.slice(0, 6).map((v) => fmtN(v, 2)).join(' ≥ ') + ' …', errs.every((v, i) => i === 0 || v <= errs[i - 1] * (1 + 1e-6) + 1e-10)],
        ['Interpolation', 'with d + 1 ≥ n the curve hits every training point', `n = ${st.tr.length}; error at degree ${Math.min(15, st.tr.length - 1)}: ${fmtN(st.err[Math.min(15, Math.max(0, st.tr.length - 1))].tr, 2)}`, st.tr.length - 1 <= 15 ? st.err[st.tr.length - 1].tr < 1e-6 : 'needs fewer points'],
      ],
      der: [
        { h: `1 · The design matrix for degree ${st.d}`, li: [`${st.tr.length} rows × ${st.d + 1} columns; row 1: ${st.tr.length ? range(st.d + 1).map((k) => fmtN(((st.tr[0][0] - (st.lo + st.hi) / 2) / ((st.hi - st.lo) / 2 || 1)) ** k, 3)).join(', ') : '–'}`] },
        { h: '2 · The coefficients', li: [F ? F.w.map((w, k) => `a<sub>${k}</sub> = ${fmtN(w, 4)}`).join(', ') : '–'] },
      ],
      ex: [['Smooth curves with a few bends', 'Low degrees (2 or 3) as a flexible extension of a line'], ['High degrees: wild swings at the edges (Runge’s phenomenon)', 'Extrapolation beyond the data', 'Steps and kinks (use trees or splines)']],
    };
  },
  status: (st) => `degree ${st.d}`,
  statement: (p, st) => `polynomial regression, degree ${st && st.d != null ? st.d : p.deg}, ${pct(p.test, 0)} held out`,
});

/* ---------- ridge and lasso geometry ---------- */
const rlCol = (def) => { const q = { k: def === '0' ? 'c1' : 'c2', l: def === '0' ? 'First column' : 'Second column', t: 'sel', def }; Object.defineProperty(q, 'o', { enumerable: true, get() { const T = pb('tab'); return (T.cols || []).map((c, j) => [String(j), c]); } }); return q; };
scene({
  id: 'ridgelasso', fam: 'reg', name: 'Ridge and lasso', title: 'Ridge and lasso: shrink the coefficients, and why the lasso sets some to zero',
  blurb: 'Add a penalty on the size of the coefficients to the squared error: the squared length for <b>ridge</b> (Hoerl and Kennard, 1970), the sum of absolute values for the <b>lasso</b> (Tibshirani, 1996). Equivalently, find the lowest point of the error bowl inside a region around zero: a disc for ridge, a diamond for the lasso. The bowl’s contours usually first touch the diamond at a <b>corner</b>, where one coefficient is exactly zero: the lasso selects variables. Here two columns of the table predict the target, so the coefficient plane can be drawn. Play sweeps the penalty from very strong to none.',
  kind: 'tab', dex: { tab: 'houses' },
  params: [
    { k: 'pen', l: 'Penalty', t: 'sel', o: PEN_O, def: 'lasso' },
    { k: 'lam', l: 'Penalty strength λ (Play sweeps from strong to none)', t: 'num', min: 0.01, max: 200, log: true, def: 5, live: true },
    rlCol('0'), rlCol('2'),
  ],
  anim: 'step', rate: 5,
  init(p) {
    const T = pb('tab'), st = { id: ++MKID, T, ok: !!(T.y && T.X.length >= 3 && T.cols.length >= 2) };
    if (!st.ok) return st;
    const c1 = clamp(+p.c1, 0, T.cols.length - 1), c2 = clamp(+p.c2, 0, T.cols.length - 1) === c1 ? (c1 + 1) % T.cols.length : clamp(+p.c2, 0, T.cols.length - 1), X = T.X.map((r) => [r[c1], r[c2]]), D = design(X, T.y), al = penA(p.pen);
    Object.assign(st, { c1, c2, D, al, ols: ridgeZ(D.Z, D.yc, 1e-10), lmx: lamMax(D.Z, D.yc, Math.max(al, 0.05)) });
    st.path = logspace(st.lmx * 1.2, st.lmx * (al > 0 ? 1e-3 : 2e-5), 61).map((l) => ({ l, b: enet(D.Z, D.yc, l, al, null, 2000) }));
    st.lam = p.lam; st.i = -1; st.b = enet(D.Z, D.yc, st.lam, al, null, 3000);
    return st;
  },
  update(st, p) { if (!st.ok) return; st.lam = p.lam; st.b = enet(st.D.Z, st.D.yc, st.lam, st.al, null, 3000); st.id = ++MKID; },
  step(st) { if (!st.ok) return false; st.i++; if (st.i >= st.path.length) return false; st.lam = st.path[st.i].l; st.b = st.path[st.i].b; st.k++; st.id = ++MKID; if (st.i >= st.path.length - 1) return false; },
  ax3: () => [['β₁'], ['β₂'], ['RSS']], cam: () => ({ th: -0.85, ph: 0.95, r: 11.5, tz: 0.6 }), camKey: () => 'rl',
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'The squared error over the two coefficients (height = √(error above its minimum), so the contours are evenly spaced), the penalty region (glass) and the penalised solution (orange) on its rim', map: 'Contours of the squared error, the penalty region through the solution, the solution path as λ falls (orange) and least squares (white)' },
    map: {
      dom: (pp, st) => rlDom(st), equal: true, labels: ['β₁', 'β₂'],
      read: (st, pp, x, y) => (st.ok ? `β = (${f3(x)}, ${f3(y)}): mean squared error ${fmtN(rlRss(st, [x, y]), 4)}` : ''),
      draw(c, pl, st, pp) {
        if (!st.ok) return; const T = themeCols(), m = rlRss(st, st.ols), lv = range(9).map((i) => m + (rlRss(st, [0, 0]) - m) * ((i + 1) / 7) ** 2);
        pl.contours('rss', st.id + '|' + st.c1 + st.c2, (x, y) => rlRss(st, [x, y]), lv).forEach((s) => pl.segs(c, s.s, rgba(T.ink3, 0.55), 1));
        const lb = rlRss(st, st.b); pl.contours('rssb', st.id + '|' + lb, (x, y) => rlRss(st, [x, y]), [lb]).forEach((s) => pl.segs(c, s.s, T.blue, 1.8));
        pl.poly(c, rlRegion(st, pp), rgba(HOT, 0.16), HOT, 1.8);
        pl.line(c, st.path.map((q) => q.b), rgba(HOT, 0.8), 1.6, [4, 3]);
        pl.seg(c, pl.dom.x0, 0, pl.dom.x1, 0, rgba(T.ink3, 0.6), 1); pl.seg(c, 0, pl.dom.y0, 0, pl.dom.y1, rgba(T.ink3, 0.6), 1);
        pl.dot(c, st.ols[0], st.ols[1], 6, '#ffffff', T.ink, 1.6); pl.dot(c, st.b[0], st.b[1], 7, HOT, T.ink, 2);
      },
    },
  }),
  d3(V, st, p) {
    if (!st.ok || !V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, d = rlDom(st), X = (b) => ((b - d.x0) / (d.x1 - d.x0) - 0.5) * 4.8, Y = (b) => ((b - d.y0) / (d.y1 - d.y0) - 0.5) * 4.8, m = rlRss(st, st.ols), M = Math.max(rlRss(st, [d.x0, d.y0]), rlRss(st, [d.x1, d.y1]), rlRss(st, [d.x0, d.y1]), rlRss(st, [d.x1, d.y0])), Z = (v) => Math.min(3, Math.sqrt(Math.max(0, v - m) / (M - m || 1)) * 3);
    V.surface(g, (u, v) => { const b = [d.x0 + (d.x1 - d.x0) * u, d.y0 + (d.y1 - d.y0) * v]; return [X(b[0]), Y(b[1]), Z(rlRss(st, b))]; }, { nu: 50, nv: 50, colorFn: (u, v, P) => { const c = DIVR(clamp(0.1 + P[2] / 3.4, 0, 1)); return [c[0] / 255, c[1] / 255, c[2] / 255]; }, opacity: 0.8, wire: 12, wireOpacity: 0.1 });
    const R = rlRegion(st, p), hz = Z(rlRss(st, st.b)) + 0.05; V.surface(g, (u, v) => { const k = Math.min(R.length - 1, Math.round(u * (R.length - 1))), q = R[k]; return [X(q[0]), Y(q[1]), v * Math.max(0.3, hz)]; }, { nu: R.length - 1, nv: 1, color: hexN(HOT), opacity: 0.22 });
    V.curve(g, R.map((q) => [X(q[0]), Y(q[1]), 0.01]), hexN(HOT), { r: 0.015 });
    V.curve(g, st.path.map((q) => [X(q.b[0]), Y(q.b[1]), Z(rlRss(st, q.b)) + 0.03]), hexN(HOT), { r: 0.012, opacity: 0.7 });
    V.ball(g, [X(st.b[0]), Y(st.b[1]), Z(rlRss(st, st.b)) + 0.05], 0.09, hexN(HOT)); V.ball(g, [X(st.ols[0]), Y(st.ols[1]), 0.05], 0.07, 0xffffff);
    lines3(V, g, [[[X(d.x0), Y(0), 0.005], [X(d.x1), Y(0), 0.005], ink3(), 0.7], [[X(0), Y(d.y0), 0.005], [X(0), Y(d.y1), 0.005], ink3(), 0.7]]);
  },
  legend: () => lineSw(HOT, 'penalty region and solution path') + lineSw(themeCols().blue, 'error contour through the solution') + '<span>○ least squares</span>',
  hint: 'Change λ in the setup sheet or press Play to sweep it · pick the two columns · edit the table in Fig. 2',
  tiles(st, p) {
    if (!st.ok) return [{ l: 'Data', v: '–', s: 'needs a table with a target and two columns' }];
    const cn = (j) => esc(st.T.cols[j]);
    return [{ l: 'λ', v: fmtN(st.lam, 4), s: st.i >= 0 ? `sweep step ${st.i + 1} of ${st.path.length}` : 'from the setup sheet' }, { l: 'Coefficients (per sd)', v: `${fmtN(st.b[0], 3)}, ${fmtN(st.b[1], 3)}`, s: `${cn(st.c1)}, ${cn(st.c2)}` }, { l: 'Least squares', v: `${fmtN(st.ols[0], 3)}, ${fmtN(st.ols[1], 3)}`, s: 'no penalty' }, { l: 'Zero coefficients', v: String(st.b.filter((v) => Math.abs(v) < 1e-9).length), s: p.pen === 'ridge' ? 'ridge shrinks but never reaches 0' : 'the lasso can set them exactly to 0' }, { l: 'Correlation of the two columns', v: f3(mean(st.D.Z.map((z) => z[0] * z[1]))), s: 'strong correlation stretches the bowl' }];
  },
  charts(st, p) {
    if (!st.ok) return {};
    return { c1: { title: 'Coefficient paths as the penalty weakens', series: [0, 1].map((j) => ({ name: st.T.cols[j ? st.c2 : st.c1], color: SC(j), data: st.path.map((q) => [q.l, q.b[j]]) })), xlab: 'λ', ylab: 'coefficient (per sd)', xlog: true, vlines: [{ x: st.lam, color: HOT }] },
      c2: { title: 'Squared error against the size of the coefficients', series: [{ name: 'mean squared error', color: SC(2), data: st.path.map((q) => [q.l, rlRss(st, q.b)]) }], xlab: 'λ', ylab: 'mean squared error', xlog: true, vlines: [{ x: st.lam, color: HOT }] } };
  },
  notes(st, p) { if (!st.ok) return '<p>Choose a table with a target column.</p>'; const z = st.b.map((v) => Math.abs(v) < 1e-9); return `<p>${p.pen === 'ridge' ? 'Ridge pulls both coefficients toward zero together; the disc has no corners, so neither becomes exactly zero.' : z.some(Boolean) ? `<b>${esc(st.T.cols[z[0] ? st.c1 : st.c2])} has been dropped</b>: the error contour touches the ${p.pen === 'lasso' ? 'diamond' : 'rounded diamond'} at a corner on an axis.` : 'Both coefficients are non-zero at this λ; raise λ and one of them reaches zero first.'}</p><p>Try two strongly correlated columns (floor area and rooms): the bowl stretches into a diagonal trough, least squares can share the effect in odd ways, and the penalty settles that.</p>`; },
  theory(st, p) {
    if (!st.ok) return { def: '', der: [] };
    const n = st.D.Z.length, al = st.al, g = [0, 1].map((j) => sum(st.D.Z.map((z, i) => z[j] * (st.D.yc[i] - dot(z, st.b)))) / n);
    return {
      def: 'Columns standardised, target centred. Minimise (1/2n)‖y − Zβ‖² + λ[α‖β‖₁ + (1 − α)½‖β‖₂²]: α = 0 ridge, α = 1 lasso. Ridge has a closed form β = (ZᵀZ/n + λI)⁻¹Zᵀy/n. The lasso is solved by coordinate descent: β<sub>j</sub> ← S(z<sub>j</sub>ᵀr<sub>j</sub>/n, λα)/(1 + λ(1 − α)), with S(u, t) = sign(u) max(|u| − t, 0) the soft threshold. Optimality (lasso): |z<sub>j</sub>ᵀ(y − Zβ)/n| ≤ λ, with equality where β<sub>j</sub> ≠ 0.',
      ax: [
        ['Optimality', p.pen === 'ridge' ? 'Zᵀ(y − Zβ)/n = λβ' : 'each |gradient| ≤ λα, equal where β ≠ 0', `g = (${g.map((v) => fmtN(v, 4)).join(', ')}), λα = ${fmtN(st.lam * al, 4)}`, p.pen === 'ridge' ? g.every((v, j) => Math.abs(v - st.lam * st.b[j]) < 1e-4 * (1 + Math.abs(v))) : g.every((v, j) => (Math.abs(st.b[j]) < 1e-9 ? Math.abs(v) <= st.lam * al * (1 + 1e-3) + 1e-6 : Math.abs(Math.abs(v - st.lam * (1 - al) * st.b[j]) - st.lam * al) < 1e-3 * (1 + st.lam)))],
        ['Shrinkage', 'the penalised coefficients are smaller than least squares', `‖β‖ = ${fmtN(Math.hypot(...st.b), 4)} ≤ ${fmtN(Math.hypot(...st.ols), 4)}`, Math.hypot(...st.b) <= Math.hypot(...st.ols) + 1e-9],
        ['All zero', `for λ ≥ λ_max = max|zⱼᵀy|/(nα) every coefficient is 0`, `λ_max = ${fmtN(st.lmx, 4)}`, p.pen === 'ridge' ? 'not for ridge' : enet(st.D.Z, st.D.yc, st.lmx * 1.0001, al, null, 500).every((v) => Math.abs(v) < 1e-9)],
      ],
      der: [
        { h: '1 · The two columns', li: [`${esc(st.T.cols[st.c1])} and ${esc(st.T.cols[st.c2])}, standardised; target ${esc(st.T.yn || 'y')} centred (mean ${fmtN(st.D.ym, 4)})`] },
        { h: `2 · The solution at λ = ${fmtN(st.lam, 4)}`, li: [`β = (${st.b.map((v) => fmtN(v, 4)).join(', ')})`, `region: ${p.pen === 'ridge' ? `disc of radius ${fmtN(Math.hypot(...st.b), 4)}` : p.pen === 'lasso' ? `diamond |β₁| + |β₂| ≤ ${fmtN(Math.abs(st.b[0]) + Math.abs(st.b[1]), 4)}` : 'rounded diamond through the solution'}`] },
      ],
      ex: [['Many correlated columns (ridge)', 'Choosing a few columns out of many (lasso)', 'More columns than rows'], ['Unscaled columns (always standardise first)', 'Lasso picks one of a group of correlated columns at random (elastic net helps)', 'Inference: penalised coefficients are biased']],
    };
  },
  status: (st) => (st.ok ? `λ = ${fmtN(st.lam, 4)}` : 'no data'),
  statement: (p, st) => `${PEN_O.find((q) => q[0] === p.pen)[1].split(' (')[0]}, λ = ${st && st.ok ? fmtN(st.lam, 4) : p.lam}`,
});
function rlRss(st, b) { let s = 0; st.D.Z.forEach((z, i) => (s += (st.D.yc[i] - z[0] * b[0] - z[1] * b[1]) ** 2)); return s / st.D.Z.length; }
function rlDom(st) { if (!st || !st.ok) return { x0: -1, x1: 1, y0: -1, y1: 1 }; const R = Math.max(Math.abs(st.ols[0]), Math.abs(st.ols[1]), 1e-6) * 1.35; return { x0: -R, x1: R, y0: -R, y1: R }; }
function rlRegion(st, p) {
  const al = penA(p.pen), b = st.b, pen = (q) => al * (Math.abs(q[0]) + Math.abs(q[1])) + (1 - al) * 0.5 * (q[0] ** 2 + q[1] ** 2), t = pen(b), out = [];
  for (let i = 0; i <= 160; i++) { const th = (i / 160) * TAU, u = [Math.cos(th), Math.sin(th)]; let lo = 0, hi = 1e6; for (let k = 0; k < 80; k++) { const m = (lo + hi) / 2; if (pen([u[0] * m, u[1] * m]) < t) lo = m; else hi = m; } out.push([u[0] * lo, u[1] * lo]); }
  return out;
}

addCases(
  { id: 'ols-galton', sid: 'linreg', pb: { xy: 'heights' }, p: { loss: 'sq', scale: true, lr: 0.1, iters: 80, diag: true }, play: true, speed: 35, xp: true, title: 'Galton’s regression to the mean', note: 'Children’s heights against their parents’. Gradient descent rolls down the squared-error bowl to the least-squares line. The fitted slope is about 0.57, well below the dotted line y = x: tall parents have tall children, but less extreme ones. Galton called this regression toward mediocrity, and the name stuck to the method.' },
  { id: 'ols-scale', sid: 'linreg', pb: { xy: 'heights' }, p: { loss: 'sq', scale: false, lr: 0.00003, iters: 400 }, play: true, speed: 60, title: 'Unscaled x: gradient descent crawls', note: 'With x around 170 cm, the intercept and slope are tangled: the bowl becomes a long, thin valley. Gradient descent needs a tiny learning rate and still crawls along the valley floor. Switch on scaling and it gets there in a few steps.' },
  { id: 'ols-outliers', sid: 'linreg', pb: { xy: 'outliers' }, p: { loss: 'sq', scale: true, lr: 0.1, iters: 150 }, end: true, xp: true, title: 'Three outliers pull the least-squares line', note: 'Squared error makes a miss of 2 count four times as much as a miss of 1, so three wild points drag the line toward them. Switch the loss to absolute or Huber and the line returns to the bulk of the data.' },
  { id: 'ols-lad', sid: 'linreg', pb: { xy: 'outliers' }, p: { loss: 'abs', scale: true, lr: 0.05, iters: 400, squares: false }, end: true, title: 'Least absolute deviations ignores them', note: 'Absolute error grows only linearly, so the outliers have limited pull: the line goes through the middle of the clean points. The loss surface is a funnel with creases instead of a smooth bowl.' },
  { id: 'poly-overfit', sid: 'poly', pb: { xy: 'sine' }, p: { deg: 0, test: 0.3 }, play: true, speed: 30, xp: true, title: 'Overfitting a noisy sine wave', note: 'Play raises the degree from 0. The training error (blue) keeps falling; the held-out error (red) falls until about degree 3–5, then climbs as the curve starts chasing noise. In 3-D the fits of high degree turn red and swing wildly at the edges.' },
  { id: 'poly-quad', sid: 'poly', pb: { xy: 'quad' }, p: { deg: 1, test: 0.3 }, title: 'Underfitting a parabola', note: 'A straight line cannot bend: training and held-out errors are both high (underfitting, high bias). Raise the degree to 2 and both errors drop sharply; higher degrees add little. Press Play to sweep on.' },
  { id: 'rl-lasso', sid: 'ridgelasso', pb: { tab: 'houses' }, p: { pen: 'lasso', lam: 60, c1: '0', c2: '2' }, play: true, speed: 30, xp: true, title: 'The lasso sets a coefficient to zero', note: 'Floor area and age predict the price. Play weakens the penalty step by step. At first both coefficients are zero; then floor area enters, while age stays exactly zero until λ falls to about 30: the error contour (blue) touches the diamond at its corner on the axis. Only then does age enter, with its negative sign (older houses sell for less).' },
  { id: 'rl-ridge', sid: 'ridgelasso', pb: { tab: 'houses' }, p: { pen: 'ridge', lam: 60, c1: '0', c2: '2' }, play: true, speed: 30, xp: true, title: 'Ridge shrinks both together', note: 'The ridge region is a disc: no corners, so the contour touches it at a point where both coefficients are non-zero. Both grow smoothly from zero toward least squares as the penalty weakens.' },
);
