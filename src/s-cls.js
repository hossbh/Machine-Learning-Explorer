/* =====================================================================
   Classification: logistic regression, k nearest neighbours, naive
   Bayes, LDA and QDA, support vector machines
   ===================================================================== */
let MKID = 0;
/* a key for the cached pictures of a model: new on every restart, throttled while playing */
const mkey = (st) => st.id + '|' + liveKey(st);
/* a query point the user drags in the map; kept across restarts and in links */
function qInit(st, prev, D) { const d = D.dom, q = prev && prev.q; st.q = q && q[0] >= d[0] && q[0] <= d[1] && q[1] >= d[2] && q[1] <= d[3] ? q.slice() : [+((d[0] + d[1]) / 2 + 0.17 * (d[1] - d[0])).toFixed(2), +((d[2] + d[3]) / 2 + 0.1 * (d[3] - d[2])).toFixed(2)]; }
const qHandle = (st) => (st.q ? [{ id: 'q', x: st.q[0], y: st.q[1], sq: true, hollow: true, label: 'q', col: themeCols().pop }] : []);
const qDrag = (st, p, id, x, y) => { if (id === 'q') st.q = [+x.toFixed(3), +y.toFixed(3)]; };
/* the query point in 3-D: a stem from the floor to the terrain and a card with its probabilities */
function q3(V, g, w, st, hOf) {
  if (!st.q || !st.fn) return; const pr = st.fn(st.q[0], st.q[1]), h = hOf(pr), x = w.X(st.q[0]), y = w.Y(st.q[1]);
  V.curve(g, [[x, y, -0.04], [x, y, h + 0.02]], hexN(themeCols().pop), { r: 0.012 });
  V.box(g, [x, y, h + 0.07], [0.12, 0.12, 0.12], hexN(themeCols().pop), { edges: inkHex() });
  V.card(g, ['q', pr.map((v, k) => `${short(st.d.D.cls[k], 6)} ${fmtN(v, 2)}`).join(' · ')], [x, y, h + 0.5], { size: 0.85, color: themeCols().pop, math: true });
}
/* the shared parts of a classifier of the plane */
function clsScene(o) {
  const base = {
    fam: 'cls', kind: 'pts', dex: { pts: 'moons' }, keep: o.query ? ['q'] : undefined,
    ax3: () => [['x₁'], ['x₂'], ['p']], cam: () => camPlane(), camKey: () => 'plane',
    hint: 'Click in the map to add a point of the chosen class (Shift-click removes one)' + (o.query ? ' · drag the square q' : '') + ' · drag the 3-D view to turn it · Ctrl+scroll zooms',
    hover3: (st, p, id) => ptHover(st, id), legend: (st) => clsLegendP(st),
    restore(st) { if (st.q) st.q = st.q.slice(); },
    layout: (p, vw) => ({
      panes: ['3d', 'map'], cls: 'c2',
      caps: { v3: o.cap3 ? o.cap3(p, vw) : 'The model’s probability as a terrain over the plane; balls are the data', map: o.capMap ? o.capMap(p, vw) : 'Decision regions: colour = predicted class, paler = less sure; ink line = the boundary' },
      map: {
        dom: () => domObj(pb('pts').dom), labels: ['x₁', 'x₂'], click: (st, p, x, y, e) => ptsClick(st, p, x, y, e),
        read: (st, p, x, y) => (st.fn ? probRead(st.fn, st.d.D.cls)(x, y) : ''),
        handles: o.query ? (st) => qHandle(st) : null, drag: o.query ? qDrag : null,
        draw: (c, pl, st, p) => { if (!st.fn) return; clsPaint(c, pl, st.id + '|' + liveKey(st), st.fn, st.d.K); if (o.under) o.under(c, pl, st, p); clsPts(c, pl, st, p, o.ptsO ? o.ptsO(st, p) : {}); if (o.over) o.over(c, pl, st, p); },
      },
    }),
    d3(V, st, p) {
      if (!st.fn || !V.setKey(mkey(st) + '|' + p.ter + p.err + (st.q || '') + (o.key3 ? o.key3(st, p) : '') + isDark())) return;
      const w = W3(st.d.D.dom), g = V.stat; floor3(V, g, w, { z: -0.06 });
      if (o.d3) { o.d3(V, g, w, st, p); return; }
      const T = clsTerrain(V, g, w, st.fn, st.d.K, p.ter);
      clsBalls(V, g, w, st, T.hOf, { err: p.err, rad: o.rad3 ? (i) => o.rad3(st, i) : null });
      if (o.query) q3(V, g, w, st, T.hOf);
      if (o.over3) o.over3(V, g, w, st, p, T);
    },
  };
  return scene(Object.assign(base, o, { d3: base.d3, layout: base.layout }));
}

/* ---------- logistic regression ---------- */
const LR_FEATS = { lin: ['x₁', 'x₂'], quad: ['x₁', 'x₂', 'x₁²', 'x₂²', 'x₁x₂'], cubic: ['x₁', 'x₂', 'x₁²', 'x₂²', 'x₁x₂', 'x₁³', 'x₂³', 'x₁²x₂', 'x₁x₂²'] };
const lrPhi = (f) => (z) => { const a = z[0], b = z[1]; if (f === 'lin') return [a, b]; const q = [a, b, a * a, b * b, a * b]; return f === 'quad' ? q : q.concat([a * a * a, b * b * b, a * a * b, a * b * b]); };
function lrModel(d, p) {
  const X = d.tr.map((q) => [q[0], q[1]]), S = scaler(X.length ? X : [[0, 0]]), phi = lrPhi(p.feat), m = 1 + LR_FEATS[p.feat].length, K = d.K, R = K === 2 ? 1 : K;
  const F = d.tr.map((q) => [1, ...phi(S.f([q[0], q[1]]))]), Ft = d.ts.map((q) => [1, ...phi(S.f([q[0], q[1]]))]);
  return { S, phi, F, Ft, y: d.tr.map((q) => q[2]), yt: d.ts.map((q) => q[2]), m, K, R, W: range(R).map(() => vzeros(m)), lam: p.lam };
}
const lrZ = (M, f) => M.W.map((w) => dot(w, f));
const lrP = (M, f) => { const z = lrZ(M, f); if (M.K === 2) { const s = sigm(z[0]); return [1 - s, s]; } return softmaxA(z); };
const lrFeat = (M, x, y) => [1, ...M.phi(M.S.f([x, y]))];
function lrLoss(M, F = M.F, y = M.y) { if (!F.length) return NaN; let L = 0; F.forEach((f, i) => { L -= Math.log(Math.max(1e-12, lrP(M, f)[y[i]])); }); return L / F.length + (M.lam / 2) * sum(M.W.map((w) => sum(w.slice(1).map((v) => v * v)))); }
function lrGrad(M) {
  const G = M.W.map(() => vzeros(M.m)), n = Math.max(1, M.F.length);
  M.F.forEach((f, i) => { const p = lrP(M, f); for (let r = 0; r < M.R; r++) { const e = M.K === 2 ? p[1] - (M.y[i] === 1 ? 1 : 0) : p[r] - (M.y[i] === r ? 1 : 0); for (let j = 0; j < M.m; j++) G[r][j] += (e * f[j]) / n; } });
  G.forEach((g, r) => { for (let j = 1; j < M.m; j++) g[j] += M.lam * M.W[r][j]; });
  return G;
}
function lrNewton(M) {
  const m = M.m, H = range(m).map(() => vzeros(m)), G = lrGrad(M)[0], n = Math.max(1, M.F.length);
  M.F.forEach((f) => { const s = lrP(M, f)[1], wt = (s * (1 - s)) / n; for (let a = 0; a < m; a++) for (let b = 0; b < m; b++) H[a][b] += wt * f[a] * f[b]; });
  for (let a = 0; a < m; a++) H[a][a] += (a ? M.lam : 0) + 1e-9;
  let dl = solve(H, G); if (!dl) return false; const nn = norm(dl); if (nn > 8) dl = vscale(dl, 8 / nn);
  M.W[0] = M.W[0].map((v, j) => v - dl[j]); return true;
}
clsScene({
  id: 'logistic', name: 'Logistic regression', title: 'Logistic regression: probabilities from a weighted sum',
  blurb: 'Logistic regression turns a weighted sum of the features into a probability with the S-shaped <b>logistic function</b> σ(z) = 1/(1 + e<sup>−z</sup>) (several classes: the <b>softmax</b>). The weights are learned by walking downhill on the <b>cross-entropy</b> loss. Watch the probability surface rise from a flat 50 per cent and steepen; add squared and cubic features and the straight boundary bends.',
  params: [
    { k: 'feat', l: 'Features', t: 'sel', o: [['lin', 'x₁, x₂ (straight boundary)'], ['quad', '+ squares and product (conics)'], ['cubic', '+ cubic terms']], def: 'lin' },
    { k: 'method', l: 'Optimiser', t: 'sel', o: [['gd', 'gradient descent'], ['newton', 'Newton–Raphson (two classes)']], def: 'gd' },
    { k: 'lr', l: 'Learning rate η', t: 'num', min: 0.01, max: 20, log: true, def: 1, h: 'The size of each downhill step. Too small: slow. Too large: the loss jumps about.' },
    { k: 'lam', l: 'L2 penalty λ', t: 'num', min: 0, max: 1, step: 0.001, def: 0, h: 'Adds λ/2 · ‖w‖² to the loss: keeps the weights small, the surface gentler, and stops them growing for ever on separable data.' },
    { k: 'iters', l: 'Steps (at most)', t: 'int', min: 10, max: 5000, def: 1200 },
    P_TEST, P_SEED, P_TER, P_ERR,
    { k: 'lv', l: 'Show 10 % and 90 % contours', t: 'bool', def: true, g: 'disp', live: true },
  ],
  anim: 'step', rate: 12,
  views: () => [['ter', 'Probability terrain'], ['loss', 'Loss surface']],
  cap3: (p, vw) => (vw === 'loss' ? 'The loss over the first two weights (w₁, w₂), the others held where they are; the path is gradient descent' : 'P(class | x) as a terrain: it starts flat at 50 % and steepens as the weights grow'),
  key3: (st, p) => (S.view.logistic || 'ter') + p.lv,
  init(p, prev) {
    const d = clsData(p), M = lrModel(d, p), st = { id: ++MKID, d, M, hist: [], path: [], gn: NaN };
    st.fn = (x, y) => lrP(M, lrFeat(M, x, y));
    st.sc = clsScore(d, st.fn); st.hist.push([0, lrLoss(M), lrLoss(M, M.Ft, M.yt)]); st.path.push([0, 0, lrLoss(M)]);
    void prev; return st;
  },
  step(st, p) {
    const M = st.M; if (st.k >= p.iters || !M.F.length) return false;
    if (p.method === 'newton' && M.K === 2) { if (!lrNewton(M)) return false; st.gn = norm(lrGrad(M)[0]); }
    else { const G = lrGrad(M); M.W = M.W.map((w, r) => w.map((v, j) => v - p.lr * G[r][j])); st.gn = norm(G.flat()); }
    st.k++; const L = lrLoss(M); st.hist.push([st.k, L, lrLoss(M, M.Ft, M.yt)]); if (M.K === 2 && M.m >= 3) st.path.push([M.W[0][1], M.W[0][2], L]);
    st.sc = clsScore(st.d, st.fn);
    if (st.gn < 1e-6 || !Number.isFinite(L)) return false;
  },
  over(c, pl, st, p) {
    const M = st.M;
    if (p.lv && M.K === 2) { const s = pl.contours('lv', mkey(st), (x, y) => st.fn(x, y)[1], [0.1, 0.9], PLAY ? 70 : 110); s.forEach((q) => pl.segs(c, q.s, themeCols().ink2, 1.1, [5, 4], 0.8)); }
    if (p.feat === 'lin' && M.K === 2 && (Math.abs(M.W[0][1]) + Math.abs(M.W[0][2])) > 1e-6) {
      const w = [M.W[0][1] / M.S.s[0], M.W[0][2] / M.S.s[1]], b = M.W[0][0] - (M.W[0][1] * M.S.mu[0]) / M.S.s[0] - (M.W[0][2] * M.S.mu[1]) / M.S.s[1], n2 = w[0] ** 2 + w[1] ** 2, m = M.S.mu;
      const t = -(b + dot(w, m)) / n2, f = [m[0] + t * w[0], m[1] + t * w[1]], L = 0.18 * (pl.dom.x1 - pl.dom.x0), u = unit(w);
      pl.arrow(c, f[0], f[1], f[0] + u[0] * L, f[1] + u[1] * L, themeCols().pop, 2.2, 11); pl.mtext(c, f[0] + u[0] * L, f[1] + u[1] * L, 'w', themeCols().pop, { dx: 6, dy: -8 });
    }
  },
  tiles(st, p) { const M = st.M, L = st.hist[st.hist.length - 1]; return [{ l: 'Step', v: String(st.k), s: p.method === 'newton' && M.K === 2 ? 'Newton–Raphson' : `gradient descent, η = ${fmtN(p.lr, 3)}` }, { l: 'Training loss', v: f4(L[1]), s: 'mean cross-entropy' + (p.lam ? ' + penalty' : '') }, ...accTiles(st.sc), { l: 'Gradient size', v: Number.isFinite(st.gn) ? fmtN(st.gn, 3) : '–', s: '‖∇L‖: zero at the minimum' }, { l: 'Largest weight', v: fmtN(Math.max(...M.W.flat().slice(1).map(Math.abs)), 3), s: 'on standardised features' }]; },
  charts(st, p) {
    const M = st.M, nm = ['b', ...LR_FEATS[p.feat]];
    return { c1: { title: 'The loss as it learns', series: [{ name: 'training loss', color: SC(0), data: st.hist.map((h) => [h[0], h[1]]) }, ...(st.d.ts.length ? [{ name: 'test loss', color: SC(1), data: st.hist.map((h) => [h[0], h[2]]), dash: '6 4' }] : [])], xlab: 'step', ylab: 'cross-entropy', y0: 0 },
      c2: { title: M.K === 2 ? 'The weights (standardised features)' : 'The weights of class ' + esc(st.d.D.cls[0]), svg: barsSVG(nm.map((n, j) => ({ l: n, v: M.W[0][j], c: M.W[0][j] >= 0 ? COL.blue : COL.red })), { w: 560, pl: 70 }) } };
  },
  notes(st, p) {
    const M = st.M, s = st.sc, sep = s.accTr === 1 && p.lam === 0;
    return `<p>After <b>${st.k}</b> steps the model is right on <b>${pct(s.accTr)}</b> of the training points${s.nTe ? ` and <b>${pct(s.accTe)}</b> of the held-out ones` : ''}.</p>` +
      (sep ? '<p>Every training point is on the right side and there is no penalty: the loss can always be lowered by making the weights bigger, so they grow for ever and the surface becomes a cliff. This is <b>complete separation</b>; a small λ fixes it.</p>' : '') +
      (p.feat === 'lin' && st.d.D.P.length && s.accTr < 0.9 ? '<p>With only x₁ and x₂ the boundary is a straight line. If the classes curve round each other, try the squared features.</p>' : '') +
      (M.K > 2 ? `<p>With ${M.K} classes each class has its own weights and the softmax shares the probability among them.</p>` : '') +
      (st.hist.length > 3 && st.hist[st.hist.length - 1][1] > st.hist[st.hist.length - 2][1] + 1e-9 ? '<p class="bad-t">The loss went up on the last step: the learning rate is too large.</p>' : '');
  },
  theory(st, p) {
    const M = st.M, i0 = 0, f = M.F[i0], y0 = M.y[i0], pr = f ? lrP(M, f) : null, G = lrGrad(M), nm = ['1', ...LR_FEATS[p.feat]], q = st.d.tr[i0];
    const z = f ? lrZ(M, f) : [0];
    const fd = (() => { if (!f) return NaN; const W0 = M.W[0][1], h = 1e-5; M.W[0][1] = W0 + h; const a = lrLoss(M); M.W[0][1] = W0 - h; const b = lrLoss(M); M.W[0][1] = W0; return (a - b) / (2 * h); })();
    return {
      def: M.K === 2 ? 'P(y = 1 | x) = σ(b + w·φ(x)), σ(z) = 1/(1 + e<sup>−z</sup>). Loss L(w) = −(1/n) Σ<sub>i</sub> [y<sub>i</sub> log p<sub>i</sub> + (1 − y<sub>i</sub>) log(1 − p<sub>i</sub>)] + (λ/2)‖w‖². Gradient ∇L = (1/n) Σ<sub>i</sub> (p<sub>i</sub> − y<sub>i</sub>) φ(x<sub>i</sub>) + λw. Step: w ← w − η∇L.' : 'P(y = c | x) = e<sup>z<sub>c</sub></sup> / Σ<sub>k</sub> e<sup>z<sub>k</sub></sup> with z<sub>c</sub> = b<sub>c</sub> + w<sub>c</sub>·φ(x) (softmax). Loss: mean −log P(y<sub>i</sub> | x<sub>i</sub>). Gradient for class c: (1/n) Σ<sub>i</sub> (p<sub>ic</sub> − [y<sub>i</sub> = c]) φ(x<sub>i</sub>).',
      ax: [
        ['Gradient check', '∂L/∂w₁ from the formula equals a finite difference', `${fmtN(G[0][1], 6)} vs ${fmtN(fd, 6)}`, Math.abs(G[0][1] - fd) < 1e-4 * (1 + Math.abs(fd))],
        ['Probabilities', 'the class probabilities sum to 1 at every point', pr ? pr.map((v) => fmtN(v, 4)).join(' + ') + ' = ' + fmtN(sum(pr), 6) : '–', pr ? Math.abs(sum(pr) - 1) < 1e-9 : 'n/a'],
        ['Descent', 'the loss did not rise on the last step', st.hist.length > 1 ? `${f4(st.hist[st.hist.length - 2][1])} → ${f4(st.hist[st.hist.length - 1][1])}` : 'no step yet', st.hist.length > 1 ? st.hist[st.hist.length - 1][1] <= st.hist[st.hist.length - 2][1] + 1e-12 : 'n/a'],
        ['Linear boundary', 'with features x₁, x₂ only, the boundary p = ½ is a straight line', p.feat === 'lin' ? 'b + w₁z₁ + w₂z₂ = 0' : 'curved features in use', p.feat === 'lin' ? true : 'n/a'],
      ],
      der: f ? [
        { h: `1 · One training point, number 1: x = (${f3(q[0])}, ${f3(q[1])}), class ${esc(st.d.D.cls[y0])}`, li: [`standardise: z = ((x₁ − ${f3(M.S.mu[0])})/${f3(M.S.s[0])}, (x₂ − ${f3(M.S.mu[1])})/${f3(M.S.s[1])}) = (${f3(f[1])}, ${f3(f[2])})`, `features φ = (${nm.map((n, j) => `${n}: ${f3(f[j])}`).join(', ')})`, M.K === 2 ? `z = b + w·φ = ${fmtN(z[0], 4)}, so p = σ(z) = ${f4(pr[1])}` : `scores z = (${z.map((v) => fmtN(v, 3)).join(', ')}), softmax p = (${pr.map(f3).join(', ')})`, `its loss −log p(true class) = ${f4(-Math.log(Math.max(1e-12, pr[y0])))}`] },
        { h: '2 · Its share of the gradient', li: [M.K === 2 ? `error p − y = ${f4(pr[1])} − ${y0 === 1 ? 1 : 0} = ${f4(pr[1] - (y0 === 1 ? 1 : 0))}` : `errors p − onehot(y) = (${pr.map((v, k) => f3(v - (k === y0 ? 1 : 0))).join(', ')})`, 'it pushes each weight by error × feature: points that are badly wrong push hardest, points already right with confidence hardly push at all'] },
        { h: '3 · The average over all ' + M.F.length + ' training points, and the step', li: [`∇L = (${G[0].map((v) => fmtN(v, 3)).join(', ')})${M.R > 1 ? ' for the first class' : ''}`, p.method === 'newton' && M.K === 2 ? 'Newton divides by the curvature: w ← w − H⁻¹∇L with H = (1/n) Σ p(1 − p) φφᵀ + λI, which reaches the minimum in a handful of steps' : `w ← w − ${fmtN(p.lr, 3)} × ∇L; the loss is now ${f4(st.hist[st.hist.length - 1][1])} after ${st.k} steps`] },
      ] : [{ h: 'No training points', li: ['Add points of two classes in the map.'] }],
      ex: [['Classes that a line (or, with extra features, a smooth curve) separates', 'You need calibrated probabilities, not just a label', 'Many features and you want to read the effect of each weight'], ['Classes tangled like the two spirals: the features would have to be invented by hand', 'Perfectly separable classes without a penalty: the weights run away', 'Unscaled features with plain gradient descent: the steps zig-zag']],
    };
  },
  status: (st) => `${st.k} steps · loss ${f4(st.hist[st.hist.length - 1][1])}`,
  statement: (p, st) => (st && st.M ? `p(x) = ${st.M.K === 2 ? 'σ' : 'softmax'}(b + w·φ(x)), ${LR_FEATS[p.feat].length} features` : 'logistic regression'),
});
/* the logistic topic draws a loss surface in its second view */
{
  const sc = SCN.logistic, base = sc.d3;
  sc.d3 = function (V, st, p, T) {
    if ((S.view.logistic || 'ter') !== 'loss') return base.call(this, V, st, p, T);
    const M = st.M; if (!V.setKey('loss|' + mkey(st) + isDark())) return;
    const g = V.stat;
    if (M.K !== 2 || M.m < 3 || !M.F.length) { V.card(g, ['The loss surface is drawn for two classes', 'switch to the probability terrain'], [0, 0, 0.5], { size: 1.1 }); return; }
    const c1 = M.W[0][1], c2 = M.W[0][2], R = Math.max(3, 1.3 * Math.max(Math.abs(c1), Math.abs(c2), ...st.path.map((q) => Math.max(Math.abs(q[0]), Math.abs(q[1]))))), N = PLAY ? 28 : 44, Ls = [];
    const W0 = M.W[0].slice(), Lf = (a, b) => { M.W[0][1] = a; M.W[0][2] = b; const v = lrLoss(M); return v; };
    for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) Ls.push(Lf(-R + (2 * R * i) / N, -R + (2 * R * j) / N));
    M.W[0] = W0;
    const lo = Math.min(...Ls), hi = Math.max(...Ls), s = 4 / (2 * R), zs = 2.2 / (hi - lo || 1), Z = (v) => (v - lo) * zs;
    V.surface(g, (u, v) => [(-R + 2 * R * u) * s, (-R + 2 * R * v) * s, Z(Ls[Math.round(v * N) * (N + 1) + Math.round(u * N)])], { nu: N, nv: N, colorFn: (u, v) => c3((isDark() ? RAMPS.dark : RAMPS.light)(1 - (Ls[Math.round(v * N) * (N + 1) + Math.round(u * N)] - lo) / (hi - lo || 1))), opacity: 0.9, wire: 12 });
    const path = st.path.filter((q) => Math.abs(q[0]) <= R && Math.abs(q[1]) <= R).map((q) => [q[0] * s, q[1] * s, Z(q[2]) + 0.03]);
    if (path.length > 1) V.curve(g, path, hexN(themeCols().pop), { r: 0.018 });
    const e = path[path.length - 1]; if (e) V.ball(g, e, 0.07, hexN(themeCols().pop));
    V.label(g, 'w₁', [2.3, -2.1, 0], ink2(), {}); V.label(g, 'w₂', [-2.1, 2.3, 0], ink2(), {}); V.label(g, 'loss', [-2.1, -2.1, 2.5], ink2(), {});
  };
}

/* ---------- k nearest neighbours ---------- */
function knnCurves(d, pw, wt) {
  const tr = d.tr, ts = d.ts, kmax = Math.min(60, Math.max(1, tr.length - 1)), K = d.K;
  const lists = (Q, self) => Q.map((q, qi) => knnNear(tr, q, kmax + (self ? 1 : 0), pw).filter(([, i]) => !(self === 'loo' && i === qi)).slice(0, kmax));
  const run = (Q, L) => range(kmax).map((k) => { let ok = 0; Q.forEach((q, qi) => { const v = vzeros(K); for (let t = 0; t <= k && t < L[qi].length; t++) { const [dd, i] = L[qi][t]; v[tr[i][2]] += wt ? 1 / Math.max(dd, 1e-9) : 1; } if (argmax(v) === q[2]) ok++; }); return [k + 1, Q.length ? 1 - ok / Q.length : NaN]; });
  return { tr: run(tr, lists(tr, true)), loo: run(tr, lists(tr, 'loo')), te: ts.length ? run(ts, lists(ts, false)) : [], kmax };
}
clsScene({
  id: 'knn', name: 'k nearest neighbours', title: 'k nearest neighbours: ask the neighbours and vote', query: true,
  blurb: 'The simplest learner keeps every example and, for a new point, lets its <b>k nearest neighbours vote</b> (Fix and Hodges, 1951; Cover and Hart, 1967). There is nothing to train; all the work is in the distance. Small k follows every wiggle of the data (low bias, high variance); large k smooths everything into the majority class. Drag the query point <b>q</b> and slide k.',
  params: [
    { k: 'k', l: 'Neighbours k', t: 'int', min: 1, max: 60, def: 7, h: 'How many of the nearest training points vote.' },
    { k: 'wt', l: 'Votes', t: 'sel', o: [['uni', 'one vote each'], ['dist', 'weighted by 1/distance']], def: 'uni' },
    { k: 'pw', l: 'Distance', t: 'sel', o: [['2', 'Euclidean (straight line)'], ['1', 'Manhattan (city blocks)'], ['9', 'Chebyshev (largest difference)']], def: '2' },
    P_TEST, P_SEED, P_TER, P_ERR,
  ],
  init(p, prev) {
    const d = clsData(p), st = { id: ++MKID, d }, o = { pw: +p.pw, wt: p.wt === 'dist' }; qInit(st, prev, d.D);
    st.fn = (x, y) => (d.tr.length ? knnProba(d.tr, d.K, [x, y], p.k, o) : vzeros(d.K).map(() => 1 / d.K));
    st.sc = clsScore(d, st.fn); st.cv = knnCurves(d, +p.pw, p.wt === 'dist'); return st;
  },
  under(c, pl, st, p) {
    if (!st.q || !st.d.tr.length) return; const nn = knnNear(st.d.tr, st.q, p.k, +p.pw), T = themeCols(), r = nn[nn.length - 1][0];
    for (const [, i] of nn) { const q = st.d.tr[i]; pl.seg(c, st.q[0], st.q[1], q[0], q[1], KC(q[2]), 1.3, [4, 3]); }
    if (+p.pw === 2) pl.circle(c, st.q[0], st.q[1], r, T.pop, 1.4, null, [6, 4]);
    else if (+p.pw === 9) pl.poly(c, [[st.q[0] - r, st.q[1] - r], [st.q[0] + r, st.q[1] - r], [st.q[0] + r, st.q[1] + r], [st.q[0] - r, st.q[1] + r]], null, T.pop, 1.4, [6, 4]);
    else pl.poly(c, [[st.q[0] - r, st.q[1]], [st.q[0], st.q[1] - r], [st.q[0] + r, st.q[1]], [st.q[0], st.q[1] + r]], null, T.pop, 1.4, [6, 4]);
  },
  ptsO: (st, p) => { const nn = st.q && st.d.tr.length ? new Set(knnNear(st.d.tr, st.q, p.k, +p.pw).map(([, i]) => st.d.tr[i])) : new Set(); return { ring: (i) => nn.has(st.d.P[i]), ringCol: () => themeCols().pop }; },
  over3(V, g, w, st, p, T) {
    if (!st.q || !st.d.tr.length) return; const nn = knnNear(st.d.tr, st.q, p.k, +p.pw), hq = T.hOf(st.fn(st.q[0], st.q[1]));
    lines3(V, g, nn.map(([, i]) => { const q = st.d.tr[i], k = st.d.P.indexOf(q); return [[w.X(st.q[0]), w.Y(st.q[1]), hq + 0.05], [w.X(q[0]), w.Y(q[1]), T.hOf(st.sc.pr[k]) + 0.06], KC(q[2]), 0.9]; }));
  },
  tiles(st, p) {
    const pr = st.q ? st.fn(st.q[0], st.q[1]) : null, cv = st.cv, best = cv.loo.length ? cv.loo.reduce((a, b) => (b[1] < a[1] ? b : a)) : null;
    return [{ l: 'Neighbours', v: 'k = ' + p.k, s: p.wt === 'dist' ? 'votes weighted by 1/distance' : 'one vote each' }, ...accTiles(st.sc), { l: 'Leave-one-out accuracy', v: cv.loo[p.k - 1] ? pct(1 - cv.loo[p.k - 1][1]) : '–', s: best ? `best k by leave-one-out: ${best[0]}` : '' }, { l: 'Query q', v: pr ? esc(st.d.D.cls[argmax(pr)]) : '–', s: pr ? pr.map((v, k) => `${esc(short(st.d.D.cls[k], 6))} ${fmtN(v, 2)}`).join(' · ') : '' }];
  },
  charts(st, p) {
    const cv = st.cv;
    return { c1: { title: 'Error against k: the bias–variance trade-off in one picture', series: [{ name: 'training error (point votes for itself)', color: SC(0), data: cv.tr }, { name: 'leave-one-out error', color: SC(2), data: cv.loo, dash: '6 4' }, ...(cv.te.length ? [{ name: 'test error', color: SC(1), data: cv.te }] : [])], xlab: 'k', ylab: 'error rate', y0: 0, vlines: [{ x: p.k, color: themeCols().pop }] },
      c2: st.q ? { title: 'The votes at q', svg: barsSVG(st.fn(st.q[0], st.q[1]).map((v, k) => ({ l: st.d.D.cls[k], v, c: KC(k), t: pct(v, 0) })), { w: 560, pl: 110, min: 0, max: 1 }) } : null };
  },
  notes(st, p) {
    const cv = st.cv, k = p.k, t = cv.tr[k - 1], l = cv.loo[k - 1];
    return `<p>With <b>k = ${k}</b> the training error is ${t ? pct(t[1]) : '–'} but the honest leave-one-out error is ${l ? pct(l[1]) : '–'}.${k === 1 ? ' At k = 1 every training point is its own nearest neighbour, so the training error is zero: it says nothing about new points.' : ''}</p>` +
      (k > st.d.tr.length / 3 ? '<p>k is a large share of the data: the vote is dominated by whichever class is most common, and the boundary is washed out.</p>' : '') +
      '<p>kNN needs no training, but every prediction looks at all the stored points; it also suffers when features are on different scales, since the distance then listens mostly to the largest.</p>';
  },
  theory(st, p) {
    const nn = st.q && st.d.tr.length ? knnNear(st.d.tr, st.q, p.k, +p.pw) : [], cls = st.d.D.cls, pr = st.q ? st.fn(st.q[0], st.q[1]) : null, dn = { 2: 'Euclidean √(Δ₁² + Δ₂²)', 1: 'Manhattan |Δ₁| + |Δ₂|', 9: 'Chebyshev max(|Δ₁|, |Δ₂|)' }[p.pw];
    const k1 = st.cv.tr[0];
    return {
      def: `Store the training set. To classify x: find the k training points N<sub>k</sub>(x) closest to x by the ${dn} distance, and let them vote: P̂(c | x) = (1/k) Σ<sub>i ∈ N<sub>k</sub>(x)</sub> [y<sub>i</sub> = c]${p.wt === 'dist' ? ', here with each vote weighted by 1/d(x, x<sub>i</sub>) and renormalised' : ''}. Predict the class with most votes.`,
      ax: [
        ['k = 1 memorises', 'with k = 1 every training point is classified as itself', k1 ? `training error at k = 1: ${pct(k1[1])}` : '–', k1 ? k1[1] < 1e-12 || 'fails only if two identical points disagree' : 'n/a'],
        ['Votes', 'the vote shares sum to 1', pr ? pr.map((v) => fmtN(v, 3)).join(' + ') + ' = ' + fmtN(sum(pr), 6) : '–', pr ? Math.abs(sum(pr) - 1) < 1e-9 : 'n/a'],
        ['Granularity', 'with one vote each, the probabilities are multiples of 1/k', pr ? pr.map((v) => fmtN(v * p.k, 3)).join(', ') + ' votes' : '–', p.wt === 'dist' ? 'n/a' : pr ? pr.every((v) => Math.abs(v * p.k - Math.round(v * p.k)) < 1e-9) : 'n/a'],
      ],
      der: st.q ? [
        { h: `1 · The query q = (${f3(st.q[0])}, ${f3(st.q[1])}) and its ${p.k} nearest training points`, li: nn.slice(0, 12).map(([dd, i], r) => `${ord(r + 1)}: (${f3(st.d.tr[i][0])}, ${f3(st.d.tr[i][1])}), class <b style="color:${KC(st.d.tr[i][2])}">${esc(cls[st.d.tr[i][2]])}</b>, distance ${f3(dd)}${p.wt === 'dist' ? `, weight ${fmtN(1 / Math.max(dd, 1e-9), 3)}` : ''}`).concat(nn.length > 12 ? [`… and ${nn.length - 12} more`] : []) },
        { h: '2 · The vote', li: [cls.map((c, k) => `${esc(c)}: ${p.wt === 'dist' ? fmtN(sum(nn.filter(([, i]) => st.d.tr[i][2] === k).map(([dd]) => 1 / Math.max(dd, 1e-9))), 3) : nn.filter(([, i]) => st.d.tr[i][2] === k).length}`).join(' · '), `prediction: <b>${esc(cls[argmax(pr)])}</b> with P̂ = ${f3(Math.max(...pr))}`] },
      ] : [],
      ex: [['Plenty of data in few dimensions, with an irregular boundary', 'You want a baseline with no training at all', 'The classes change gradually and locally'], ['Many features, most irrelevant: in high dimension every point is far from every other (the curse of dimensionality)', 'Features on very different scales, unless standardised first', 'Millions of points: each prediction scans them all (unless a k-d tree or an approximate index is used)']],
    };
  },
  status: (st, p) => `k = ${p.k} · test accuracy ${st.sc.nTe ? pct(st.sc.accTe) : '–'}`,
  statement: (p) => `ŷ(x) = majority vote of the ${p.k} nearest neighbours`,
});

/* ---------- naive Bayes ---------- */
function nbFit(d, p) {
  const K = d.K, C = range(K).map((c) => d.tr.filter((q) => q[2] === c)), n = d.tr.length, all = scaler(d.tr.length ? d.tr.map((q) => [q[0], q[1]]) : [[0, 0]]);
  const pri = C.map((s) => (p.prior === 'equal' ? 1 / K : (s.length + 1) / (n + K)));
  const marg = C.map((s) => [0, 1].map((j) => {
    const v = s.map((q) => q[j]);
    if (!v.length) return { f: () => 1e-12, mu: 0, sd: 1 };
    const mu = mean(v), sd = Math.sqrt(mean(v.map((t) => (t - mu) ** 2)) + p.vs * all.s[j] ** 2);
    if (p.dist === 'kde') { const h = p.bw * 1.06 * Math.max(sd, 1e-3) * v.length ** -0.2; return { f: (x) => mean(v.map((t) => Math.exp(-0.5 * ((x - t) / h) ** 2))) / (h * Math.sqrt(TAU)), mu, sd, h }; }
    return { f: (x) => Math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * Math.sqrt(TAU)), mu, sd };
  }));
  const joint = (c, x, y) => pri[c] * marg[c][0].f(x) * marg[c][1].f(y);
  return { K, pri, marg, joint, n: C.map((s) => s.length), fn: (x, y) => { const l = range(K).map((c) => (C[c].length ? Math.log(pri[c]) + Math.log(Math.max(1e-300, marg[c][0].f(x))) + Math.log(Math.max(1e-300, marg[c][1].f(y))) : -Infinity)); return softmaxA(l); } };
}
/* class density mountains in 3-D: one translucent surface per class, heights scaled together */
function densMountains(V, g, w, K, dens, o = {}) {
  const N = o.n || 56, d = w.dom, M = (N + 1) * (N + 1), Z = range(K).map(() => new Float32Array(M)); let hi = 1e-300;
  for (let c = 0; c < K; c++) for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) { const v = dens(c, d[0] + ((d[1] - d[0]) * i) / N, d[2] + ((d[3] - d[2]) * j) / N); Z[c][j * (N + 1) + i] = v; if (v > hi) hi = v; }
  const H = o.H || 1.8, at = (u, v) => Math.round(v * N) * (N + 1) + Math.round(u * N);
  for (let c = 0; c < K; c++) {
    const rgb = c3(hexRGB(KC(c)));
    V.surface(g, (u, v) => [w.X(d[0] + (d[1] - d[0]) * u), w.Y(d[2] + (d[3] - d[2]) * v), (Z[c][at(u, v)] / hi) * H], { nu: N, nv: N, color: hexN(KC(c)), colorFn: () => rgb, opacity: 0.55, shine: 50, order: 2 + c, wire: o.wire ? 14 : 0, wireColor: hexN(KC(c)), wireOpacity: 0.35 });
  }
  return { hi, H };
}
clsScene({
  id: 'nbayes', name: 'Naive Bayes', title: 'Naive Bayes: Bayes’ rule with features that ignore each other', query: true,
  blurb: '<b>Naive Bayes</b> applies Bayes’ rule, P(class | x) ∝ P(class) · p(x | class), and makes one bold simplification: within each class the features are <b>independent</b>, so p(x | class) is just the product of one-dimensional densities. In the 3-D view each class’s density is that product of the two curves drawn on the back walls. It is fast, needs little data and is often surprisingly good (it powered the first spam filters); it is wrong when features are correlated within a class.',
  params: [
    { k: 'dist', l: 'Each feature’s density', t: 'sel', o: [['gauss', 'Gaussian (mean and spread)'], ['kde', 'kernel density (a smooth histogram)']], def: 'gauss' },
    { k: 'bw', l: 'Kernel width (× Silverman)', t: 'num', min: 0.1, max: 3, step: 0.05, def: 1, vis: (p) => p.dist === 'kde' },
    { k: 'vs', l: 'Variance smoothing', t: 'num', min: 0, max: 0.5, step: 0.005, def: 0.01, h: 'Adds a little variance to every class, as a share of the overall variance: keeps a class with few points from making a needle.' },
    { k: 'prior', l: 'Prior P(class)', t: 'sel', o: [['fit', 'class shares in the data'], ['equal', 'equal']], def: 'fit' },
    P_TEST, P_SEED, P_TER, P_ERR,
  ],
  dex: { pts: 'blobs3' },
  views: () => [['dens', 'Class densities'], ['ter', 'Posterior terrain']],
  cap3: (p, vw) => (vw === 'ter' ? 'P(class | x) as a terrain over the plane' : 'P(class) · p(x₁ | class) · p(x₂ | class) for each class; the curves on the walls are the two factors'),
  key3: () => S.view.nbayes || 'dens',
  init(p, prev) { const d = clsData(p), st = { id: ++MKID, d }; qInit(st, prev, d.D); st.M = nbFit(d, p); st.fn = st.M.fn; st.sc = clsScore(d, st.fn); return st; },
  under(c, pl, st) {
    const M = st.M; for (let k = 0; k < M.K; k++) { if (!M.n[k]) continue; const a = M.marg[k][0], b = M.marg[k][1]; for (const s of [1, 2]) { c.beginPath(); c.ellipse(pl.sx(a.mu), pl.sy(b.mu), Math.abs(s * a.sd * pl.kx), Math.abs(s * b.sd * pl.ky), 0, 0, TAU); c.strokeStyle = KC(k); c.lineWidth = 1.3; c.setLineDash(s === 2 ? [5, 4] : []); c.stroke(); c.setLineDash([]); } }
  },
  tiles(st, p) { const M = st.M, pr = st.q ? st.fn(st.q[0], st.q[1]) : null; return [{ l: 'Classes', v: String(M.K), s: M.n.join(' / ') + ' training points' }, ...accTiles(st.sc), { l: 'Training log-loss', v: f3(st.sc.ll), s: 'mean −log P(true class)' }, { l: 'Query q', v: pr ? esc(st.d.D.cls[argmax(pr)]) : '–', s: pr ? 'P = ' + f3(Math.max(...pr)) : '' }]; },
  charts(st, p) {
    const M = st.M, D = st.d.D, mk = (j) => { const lo = D.dom[j * 2], hi = D.dom[j * 2 + 1]; return range(M.K).filter((k) => M.n[k]).map((k) => ({ name: D.cls[k], color: KC(k), data: linspace(lo, hi, 160).map((x) => [x, M.marg[k][j].f(x)]) })); };
    return { c1: { title: 'p(x₁ | class): the first factor', series: mk(0), xlab: 'x₁', ylab: 'density', y0: 0 }, c2: { title: 'p(x₂ | class): the second factor', series: mk(1), xlab: 'x₂', ylab: 'density', y0: 0 } };
  },
  notes(st) {
    const d = st.d, corr = range(d.K).map((k) => { const s = d.tr.filter((q) => q[2] === k); if (s.length < 3) return 0; const mx = mean(s.map((q) => q[0])), my = mean(s.map((q) => q[1])), sx = Math.sqrt(mean(s.map((q) => (q[0] - mx) ** 2))), sy = Math.sqrt(mean(s.map((q) => (q[1] - my) ** 2))); return mean(s.map((q) => (q[0] - mx) * (q[1] - my))) / (sx * sy || 1); });
    const big = corr.map((r, k) => [r, k]).filter(([r]) => Math.abs(r) > 0.4);
    return `<p>Within-class correlation of x₁ and x₂: ${corr.map((r, k) => `<span style="color:${KC(k)}">${esc(d.D.cls[k])} ${fmtN(r, 2)}</span>`).join(' · ')}.</p>` + (big.length ? '<p>Some classes have strongly correlated features: naive Bayes pretends they are independent, so its ellipses stay parallel to the axes and its probabilities are over-confident. LDA and QDA model the correlation.</p>' : '<p>The features are nearly uncorrelated within each class, so the independence assumption costs little here.</p>');
  },
  theory(st, p) {
    const M = st.M, cls = st.d.D.cls, q = st.q;
    const rows = q ? range(M.K).filter((k) => M.n[k]).map((k) => { const a = M.marg[k][0].f(q[0]), b = M.marg[k][1].f(q[1]); return { k, pri: M.pri[k], a, b, j: M.pri[k] * a * b }; }) : [], Z = sum(rows.map((r) => r.j));
    return {
      def: 'Bayes’ rule: P(c | x) = P(c) p(x | c) / p(x). Naive assumption: p(x₁, x₂ | c) = p(x₁ | c) · p(x₂ | c). ' + (p.dist === 'kde' ? 'Each factor is a kernel density estimate: an average of small Gaussian bumps, one on each training value of that class.' : 'Each factor is a Gaussian with the class’s mean and standard deviation of that feature.') + ' Predict the class with the largest P(c) p(x₁ | c) p(x₂ | c).',
      ax: [
        ['Independence', 'p(x | c) is the product of the marginals', q && rows[0] ? `${fmtN(rows[0].a, 4)} × ${fmtN(rows[0].b, 4)} = ${fmtN(rows[0].a * rows[0].b, 4)}` : '–', true],
        ['Normalisation', 'the posteriors at q sum to 1', q ? st.fn(q[0], q[1]).map((v) => fmtN(v, 4)).join(' + ') : '–', q ? Math.abs(sum(st.fn(q[0], q[1])) - 1) < 1e-9 : 'n/a'],
        ['Priors', 'the priors sum to 1', M.pri.map((v) => fmtN(v, 3)).join(' + ') + ' = ' + fmtN(sum(M.pri), 4), Math.abs(sum(M.pri) - 1) < 1e-9],
      ],
      der: q ? [
        { h: `1 · Each class’s factors at q = (${f3(q[0])}, ${f3(q[1])})`, li: rows.map((r) => `<b style="color:${KC(r.k)}">${esc(cls[r.k])}</b>: P(c) = ${f3(r.pri)}, p(x₁ | c) = ${fmtN(r.a, 4)}${p.dist === 'gauss' ? ` (μ = ${f3(M.marg[r.k][0].mu)}, σ = ${f3(M.marg[r.k][0].sd)})` : ''}, p(x₂ | c) = ${fmtN(r.b, 4)}${p.dist === 'gauss' ? ` (μ = ${f3(M.marg[r.k][1].mu)}, σ = ${f3(M.marg[r.k][1].sd)})` : ''}`) },
        { h: '2 · Multiply, then divide by the total', li: rows.map((r) => `<b style="color:${KC(r.k)}">${esc(cls[r.k])}</b>: ${f3(r.pri)} × ${fmtN(r.a, 4)} × ${fmtN(r.b, 4)} = ${fmtN(r.j, 4)} → P(c | q) = ${f4(r.j / (Z || 1))}`).concat([`total p(q) = ${fmtN(Z, 4)}; in practice the logarithms are added, so tiny products do not underflow`]) },
      ] : [],
      ex: [['Many features each carrying a little evidence (words in a spam filter)', 'Very little training data', 'You need a model in milliseconds that updates as data arrive'], ['Features strongly correlated within a class: evidence is counted twice', 'You need well-calibrated probabilities: they are pushed towards 0 and 1', 'A class where one feature value never appeared in training gets probability zero, unless smoothed']],
    };
  },
  status: (st) => `test accuracy ${st.sc.nTe ? pct(st.sc.accTe) : '–'}`,
  statement: (p) => `P(c | x) ∝ P(c) · p(x₁ | c) · p(x₂ | c), ${p.dist === 'kde' ? 'kernel densities' : 'Gaussian factors'}`,
});
{
  const sc = SCN.nbayes, base = sc.d3;
  sc.d3 = function (V, st, p, T) {
    if ((S.view.nbayes || 'dens') === 'ter') return base.call(this, V, st, p, T);
    if (!V.setKey('dens|' + mkey(st) + p.err + (st.q || '') + isDark())) return;
    const M = st.M, w = W3(st.d.D.dom), g = V.stat, d = w.dom; floor3(V, g, w, { z: -0.02 });
    const m = densMountains(V, g, w, M.K, (c, x, y) => (M.n[c] ? M.joint(c, x, y) : 0));
    /* the factors drawn on the back walls */
    const H = 1.3;
    for (let c = 0; c < M.K; c++) {
      if (!M.n[c]) continue; const f1 = linspace(d[0], d[1], 120).map((x) => M.marg[c][0].f(x)), f2 = linspace(d[2], d[3], 120).map((y) => M.marg[c][1].f(y)), h1 = Math.max(...f1) || 1, h2 = Math.max(...f2) || 1, s = Math.max(h1, h2);
      V.curve(g, linspace(d[0], d[1], 120).map((x, i) => [w.X(x), w.hy + 0.02, (f1[i] / s) * H]), hexN(KC(c)), { r: 0.014 });
      V.curve(g, linspace(d[2], d[3], 120).map((y, i) => [-w.hx - 0.02, w.Y(y), (f2[i] / s) * H]), hexN(KC(c)), { r: 0.014 });
    }
    V.box(g, [0, w.hy + 0.01, H / 2], [2 * w.hx, 0.01, H], baseHex(), { opacity: 0.25 }); V.box(g, [-w.hx - 0.01, 0, H / 2], [0.01, 2 * w.hy, H], baseHex(), { opacity: 0.25 });
    V.label(g, 'p(x₁ | c)', [w.hx * 0.6, w.hy + 0.1, H + 0.2], ink2(), { size: 0.8 }); V.label(g, 'p(x₂ | c)', [-w.hx - 0.1, -w.hy * 0.6, H + 0.2], ink2(), { size: 0.8 });
    balls3(V, g, st.d.P.map((q, i) => ({ p: [w.X(q[0]), w.Y(q[1]), 0.04], c: KC(q[2]), r: st.d.te[i] ? 0.035 : 0.05 })), { picks: st.d.P.map((_, i) => 'p:' + i) });
    void m;
  };
}

/* ---------- LDA, QDA and regularised discriminant analysis ---------- */
function daFit(d, p) {
  const K = d.K, C = range(K).map((c) => d.tr.filter((q) => q[2] === c)), n = d.tr.length;
  const mu = C.map((s) => (s.length ? [mean(s.map((q) => q[0])), mean(s.map((q) => q[1]))] : [0, 0]));
  const cov = C.map((s, c) => { const m = mu[c]; let a = 0, b = 0, e = 0; for (const q of s) { a += (q[0] - m[0]) ** 2; b += (q[0] - m[0]) * (q[1] - m[1]); e += (q[1] - m[1]) ** 2; } const k = Math.max(1, s.length - 1); return [[a / k, b / k], [b / k, e / k]]; });
  const pooled = [[0, 0], [0, 0]]; C.forEach((s, c) => { for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) pooled[i][j] += (cov[c][i][j] * Math.max(0, s.length - 1)) / Math.max(1, n - K); });
  const lam = p.how === 'lda' ? 1 : p.how === 'qda' ? 0 : p.lam, gam = p.gam;
  const Sg = cov.map((A) => { const B = [[(1 - lam) * A[0][0] + lam * pooled[0][0], (1 - lam) * A[0][1] + lam * pooled[0][1]], [(1 - lam) * A[1][0] + lam * pooled[1][0], (1 - lam) * A[1][1] + lam * pooled[1][1]]], tr = (B[0][0] + B[1][1]) / 2; return [[(1 - gam) * B[0][0] + gam * tr + 1e-9, (1 - gam) * B[0][1]], [(1 - gam) * B[1][0], (1 - gam) * B[1][1] + gam * tr + 1e-9]]; });
  const pri = C.map((s) => (s.length + 0.5) / (n + 0.5 * K));
  const dlt = (c, x) => (C[c].length ? mvnLog(x, mu[c], Sg[c]) + Math.log(pri[c]) : -Infinity);
  return { K, mu, S: Sg, pooled, pri, n: C.map((s) => s.length), lam, gam, dlt, fn: (x, y) => softmaxA(range(K).map((c) => dlt(c, [x, y]))) };
}
function ellipse(c, pl, m, S, k, col, dash) {
  const a = S[0][0], b = S[0][1], e = S[1][1], tr = (a + e) / 2, dd = Math.sqrt(Math.max(0, ((a - e) / 2) ** 2 + b * b)), l1 = tr + dd, l2 = Math.max(1e-12, tr - dd), th = Math.atan2(l1 - a, b || 1e-12);
  const pts = range(73).map((i) => { const t = (i / 72) * TAU, u = k * Math.sqrt(l1) * Math.cos(t), v = k * Math.sqrt(l2) * Math.sin(t); return [m[0] + u * Math.cos(th) - v * Math.sin(th), m[1] + u * Math.sin(th) + v * Math.cos(th)]; });
  pl.line(c, pts, col, 1.5, dash);
}
clsScene({
  id: 'lda', name: 'LDA and QDA', title: 'Discriminant analysis: a Gaussian mountain for each class', query: true,
  blurb: 'Discriminant analysis models each class as a <b>Gaussian</b> cloud with its own mean. <b>LDA</b> (Fisher, 1936) gives all classes the <b>same</b> covariance, which makes the boundaries straight lines; <b>QDA</b> gives each its own, so the boundaries become curves (ellipses, parabolas, hyperbolas). <b>Regularised discriminant analysis</b> (Friedman, 1989) slides between the two: move λ from 0 (QDA) to 1 (LDA) and watch the boundary straighten.',
  params: [
    { k: 'how', l: 'Model', t: 'sel', o: [['lda', 'LDA: one shared covariance'], ['qda', 'QDA: a covariance per class'], ['rda', 'regularised (between the two)']], def: 'lda' },
    { k: 'lam', l: 'λ: towards the shared covariance', t: 'num', min: 0, max: 1, step: 0.01, def: 0.5, vis: (p) => p.how === 'rda' },
    { k: 'gam', l: 'γ: towards round clouds', t: 'num', min: 0, max: 1, step: 0.01, def: 0, h: 'Shrinks each covariance towards a circle of the same size: helps when classes have few points.' },
    P_TEST, P_SEED, P_TER, P_ERR,
  ],
  dex: { pts: 'aniso' },
  views: () => [['dens', 'Class densities'], ['ter', 'Posterior terrain']],
  cap3: (p, vw) => (vw === 'ter' ? 'P(class | x) as a terrain over the plane' : 'P(class) · N(x; μ, Σ) for each class: one Gaussian mountain per class'),
  key3: () => S.view.lda || 'dens',
  init(p, prev) { const d = clsData(p), st = { id: ++MKID, d }; qInit(st, prev, d.D); st.M = daFit(d, p); st.fn = st.M.fn; st.sc = clsScore(d, st.fn); st.cmp = ['nb', 'lda', 'qda'].map((h) => { const M = h === 'nb' ? nbFit(d, { dist: 'gauss', vs: 0.01, prior: 'fit', bw: 1 }) : daFit(d, { how: h, lam: 0, gam: 0 }); return [h, clsScore(d, M.fn)]; }); return st; },
  under(c, pl, st) { const M = st.M; for (let k = 0; k < M.K; k++) if (M.n[k]) { ellipse(c, pl, M.mu[k], M.S[k], 1, KC(k)); ellipse(c, pl, M.mu[k], M.S[k], 2, KC(k), [5, 4]); } },
  over(c, pl, st) { const M = st.M, T = themeCols(); for (let k = 0; k < M.K; k++) if (M.n[k]) { const X = pl.sx(M.mu[k][0]), Y = pl.sy(M.mu[k][1]); c.strokeStyle = T.ink; c.lineWidth = 3; c.beginPath(); c.moveTo(X - 7, Y); c.lineTo(X + 7, Y); c.moveTo(X, Y - 7); c.lineTo(X, Y + 7); c.stroke(); c.strokeStyle = KC(k); c.lineWidth = 1.6; c.stroke(); } },
  tiles(st, p) { const M = st.M; return [{ l: 'Model', v: p.how === 'lda' ? 'LDA' : p.how === 'qda' ? 'QDA' : 'RDA', s: `λ = ${fmtN(M.lam, 2)}, γ = ${fmtN(M.gam, 2)}` }, ...accTiles(st.sc), { l: 'Parameters', v: String(2 * M.K + (M.lam === 1 ? 3 : 3 * M.K) + M.K - 1), s: 'means, covariances and priors' }, { l: 'Training log-loss', v: f3(st.sc.ll), s: 'mean −log P(true class)' }]; },
  charts(st) {
    const d = st.d, M = st.M, out = { c2: { title: 'Naive Bayes, LDA and QDA on these data', svg: barsSVG(st.cmp.flatMap(([h, s]) => [{ l: h.toUpperCase().replace('NB', 'naive Bayes') + ' · train', v: s.accTr, c: SC(0), t: pct(s.accTr) }, ...(s.nTe ? [{ l: h.toUpperCase().replace('NB', 'naive Bayes') + ' · test', v: s.accTe, c: SC(1), t: pct(s.accTe) }] : [])]), { w: 560, pl: 150, min: 0, max: 1 }) } };
    if (M.K >= 2 && M.n[0] && M.n[1]) {
      const w = solve(M.pooled, [M.mu[1][0] - M.mu[0][0], M.mu[1][1] - M.mu[0][1]]) || [1, 0], u = unit(w), pr = d.tr.map((q) => [dot(u, [q[0], q[1]]), q[2]]), lo = Math.min(...pr.map((a) => a[0])), hi = Math.max(...pr.map((a) => a[0])), nb = 24, bw = (hi - lo) / nb || 1;
      out.c1 = { title: 'Fisher’s view: every point projected on the direction Σ⁻¹(μ_B − μ_A)', series: range(Math.min(M.K, 4)).map((k) => ({ name: d.D.cls[k], color: KC(k), data: range(nb).flatMap((b) => { const v = pr.filter((a) => a[1] === k && a[0] >= lo + b * bw && (a[0] < lo + (b + 1) * bw || b === nb - 1)).length; return [[lo + b * bw, v], [lo + (b + 1) * bw, v]]; }) })), xlab: 'projection on Fisher’s direction', ylab: 'points', y0: 0 };
    }
    return out;
  },
  notes(st) { const c = Object.fromEntries(st.cmp.map(([h, s]) => [h, s])); return `<p>Test accuracy (or training accuracy if nothing is held out): naive Bayes ${pct(c.nb.nTe ? c.nb.accTe : c.nb.accTr)}, LDA ${pct(c.lda.nTe ? c.lda.accTe : c.lda.accTr)}, QDA ${pct(c.qda.nTe ? c.qda.accTe : c.qda.accTr)}.</p><p>LDA fits fewer numbers (one covariance), so it is steadier with little data; QDA can follow classes with different shapes but has more to estimate and can overfit. Fisher’s projection (left) is the single direction along which LDA separates the first two classes best.</p>`; },
  theory(st, p) {
    const M = st.M, q = st.q, cls = st.d.D.cls, dl = q ? range(M.K).map((c) => M.dlt(c, q)) : [];
    return {
      def: 'Each class c: x | c ~ N(μ<sub>c</sub>, Σ<sub>c</sub>), prior π<sub>c</sub>. Discriminant δ<sub>c</sub>(x) = −½ log|2πΣ<sub>c</sub>| − ½ (x − μ<sub>c</sub>)ᵀ Σ<sub>c</sub><sup>−1</sup> (x − μ<sub>c</sub>) + log π<sub>c</sub>; P(c | x) = e<sup>δ<sub>c</sub></sup> / Σ<sub>k</sub> e<sup>δ<sub>k</sub></sup>. LDA: Σ<sub>c</sub> = Σ (pooled), so the quadratic terms cancel and δ<sub>c</sub> − δ<sub>k</sub> is linear in x. RDA: Σ<sub>c</sub>(λ, γ) = (1 − γ)[(1 − λ)Σ̂<sub>c</sub> + λΣ̂] + γ (tr/2) I.',
      ax: [
        ['Positive definite', 'every class covariance has a positive determinant', M.S.map((A) => fmtN(A[0][0] * A[1][1] - A[0][1] ** 2, 3)).join(', '), M.S.every((A) => A[0][0] * A[1][1] - A[0][1] ** 2 > 0)],
        ['Linear boundary', 'when the covariances are equal (λ = 1) the boundary is straight', `λ = ${fmtN(M.lam, 2)}`, M.lam === 1 ? true : 'curved'],
        ['Normalisation', 'the posteriors at q sum to 1', q ? st.fn(q[0], q[1]).map((v) => fmtN(v, 4)).join(' + ') : '–', q ? Math.abs(sum(st.fn(q[0], q[1])) - 1) < 1e-9 : 'n/a'],
      ],
      der: [
        { h: '1 · The fitted classes', li: range(M.K).filter((k) => M.n[k]).map((k) => `<b style="color:${KC(k)}">${esc(cls[k])}</b>: n = ${M.n[k]}, μ = (${f3(M.mu[k][0])}, ${f3(M.mu[k][1])}), Σ = [[${f3(M.S[k][0][0])}, ${f3(M.S[k][0][1])}], [${f3(M.S[k][1][0])}, ${f3(M.S[k][1][1])}]], π = ${f3(M.pri[k])}`) },
        ...(q ? [{ h: `2 · The discriminants at q = (${f3(q[0])}, ${f3(q[1])})`, li: range(M.K).filter((k) => M.n[k]).map((k) => `δ<sub>${esc(short(cls[k], 6))}</sub>(q) = ${f3(dl[k])} → P = ${f4(st.fn(q[0], q[1])[k])}`).concat([`the largest δ wins: <b>${esc(cls[argmax(dl)])}</b>`]) }] : []),
      ],
      ex: [['Classes that really are roughly Gaussian clouds', 'LDA: few points per class, or many classes; it also gives a low-dimensional projection for plotting', 'QDA: classes with clearly different spreads or orientations'], ['Classes made of several separate clumps, or curved like the moons', 'Heavy outliers: they drag the means and covariances', 'QDA with few points per class: the covariances are noisy']],
    };
  },
  status: (st, p) => `${p.how.toUpperCase()} · test accuracy ${st.sc.nTe ? pct(st.sc.accTe) : '–'}`,
  statement: (p) => (p.how === 'lda' ? 'x | c ~ N(μ_c, Σ): straight boundaries' : p.how === 'qda' ? 'x | c ~ N(μ_c, Σ_c): curved boundaries' : `Σ_c(λ = ${fmtN(p.lam, 2)}): between QDA and LDA`),
});
{
  const sc = SCN.lda, base = sc.d3;
  sc.d3 = function (V, st, p, T) {
    if ((S.view.lda || 'dens') === 'ter') return base.call(this, V, st, p, T);
    if (!V.setKey('dens|' + mkey(st) + (st.q || '') + isDark())) return;
    const M = st.M, w = W3(st.d.D.dom), g = V.stat; floor3(V, g, w, { z: -0.02 });
    densMountains(V, g, w, M.K, (c, x, y) => (M.n[c] ? Math.exp(M.dlt(c, [x, y])) : 0), { wire: true });
    balls3(V, g, st.d.P.map((q, i) => ({ p: [w.X(q[0]), w.Y(q[1]), 0.04], c: KC(q[2]), r: st.d.te[i] ? 0.035 : 0.05 })), { picks: st.d.P.map((_, i) => 'p:' + i) });
    for (let k = 0; k < M.K; k++) if (M.n[k]) V.curve(g, [[w.X(M.mu[k][0]), w.Y(M.mu[k][1]), 0], [w.X(M.mu[k][0]), w.Y(M.mu[k][1]), 2.0]], hexN(KC(k)), { dash: 0.06, opacity: 0.8 });
  };
}

/* ---------- support vector machines ---------- */
function svmData(p) { const d = clsData(p); if (d.K <= 2) return d; const keep = d.P.map((q) => q[2] < 2), P = d.P.filter((_, i) => keep[i]), te = d.te.filter((_, i) => keep[i]); return { D: Object.assign({}, d.D, { P }), P, K: 2, te, tr: P.filter((_, i) => !te[i]), ts: P.filter((_, i) => te[i]), dropped: d.P.length - P.length }; }
clsScene({
  id: 'svm', name: 'Support vector machines', title: 'Support vector machines: the widest street between two classes',
  blurb: 'A <b>support vector machine</b> (Boser, Guyon and Vapnik, 1992; Cortes and Vapnik, 1995) looks for the boundary with the widest <b>margin</b>, the empty street between the classes. Only the points on or inside the street, the <b>support vectors</b>, decide where it runs. With a <b>kernel</b> the same calculation draws curved boundaries, as if the data had been lifted into many more dimensions. Watch the SMO algorithm (Platt, 1998) adjust two weights at a time until the conditions for the optimum hold.',
  params: [
    { k: 'kernel', l: 'Kernel', t: 'sel', o: [['linear', 'linear: k(x, z) = x·z'], ['rbf', 'Gaussian (RBF): exp(−γ‖x − z‖²)'], ['poly', 'polynomial: (γ x·z + 1)^d']], def: 'rbf' },
    { k: 'C', l: 'C: price of a violation', t: 'num', min: 0.01, max: 1000, log: true, def: 1, h: 'Large C: few points may sit inside the margin (a hard, narrow street). Small C: a wide, soft street that tolerates mistakes.' },
    { k: 'gamma', l: 'γ: kernel reach', t: 'num', min: 0.01, max: 100, log: true, def: 1, vis: (p) => p.kernel !== 'linear', h: 'RBF: large γ makes each support vector’s influence local (wiggly boundaries), small γ makes it broad.' },
    { k: 'degree', l: 'Degree d', t: 'int', min: 2, max: 6, def: 3, vis: (p) => p.kernel === 'poly' },
    P_TEST, P_SEED, P_ERR,
    { k: 'ter', l: '3-D height', t: 'sel', o: [['f', 'the decision value f(x)'], ['flat', 'flat map']], def: 'f', g: 'disp' },
  ],
  anim: 'step', rate: 30, ax3: () => [['x₁'], ['x₂'], ['f']],
  cap3: () => 'The decision value f(x) as a surface: f = 0 is the boundary, f = ±1 the edges of the margin; ringed balls are support vectors',
  capMap: () => 'Solid: the boundary f(x) = 0 · dashed: the margins f(x) = ±1 · ringed: support vectors (filled ring: at the bound α = C)',
  init(p) {
    const d = svmData(p), M = svmInit(d.tr.length >= 2 ? d.tr : [[0, 0, 0], [1, 1, 1]], { kernel: p.kernel, C: p.C, gamma: p.gamma, degree: p.degree, coef0: 1 }), st = { id: ++MKID, d, M, hist: [] };
    svmRho(M); st.f = (x, y) => svmDec(M, [x, y]); st.fn = (x, y) => { const s = sigm(2 * st.f(x, y)); return [1 - s, s]; };
    st.sc = clsScore(d, st.fn); st.hist.push([0, svmDual(M), NaN]); return st;
  },
  step(st) { const M = st.M; const go = svmStep(M); st.k++; if (st.k % 2 === 0 || !go) { st.hist.push([M.it, svmDual(M), M.gap]); st.sc = clsScore(st.d, st.fn); } if (!go) { st.sc = clsScore(st.d, st.fn); return false; } if (M.it > 20000) return false; },
  ptsO(st) { const M = st.M, sv = new Map(); M.src.forEach((q, i) => { if (M.a[i] > 1e-7) sv.set(q, M.a[i] >= M.C - 1e-7 ? 2 : 1); }); const last = M.last ? new Set(M.last.map((i) => M.src[i])) : new Set(); return { ring: (i) => sv.has(st.d.P[i]) || last.has(st.d.P[i]), ringCol: (i) => (last.has(st.d.P[i]) && !st.done ? themeCols().pop : sv.get(st.d.P[i]) === 2 ? COL.warn : themeCols().ink) }; },
  under(c, pl, st) { const s = pl.contours('mg', mkey(st), st.f, [-1, 1], PLAY ? 80 : 130); s.forEach((q) => pl.segs(c, q.s, themeCols().ink, 1.3, [6, 5], 0.85)); },
  over(c, pl, st) { const M = st.M; if (M.last && !st.done) { const a = M.src[M.last[0]], b = M.src[M.last[1]]; pl.seg(c, a[0], a[1], b[0], b[1], themeCols().pop, 2.2); } },
  tiles(st) {
    const M = st.M, nsv = M.a.filter((v) => v > 1e-7).length, nb = M.a.filter((v) => v >= M.C - 1e-7).length;
    let wn = null; if (M.kernel === 'linear') { const w = [0, 0]; M.a.forEach((a, i) => { w[0] += a * M.y[i] * M.X[i][0]; w[1] += a * M.y[i] * M.X[i][1]; }); wn = norm(w); }
    return [{ l: 'SMO iterations', v: String(M.it), s: st.done ? 'optimum reached' : 'two weights updated per iteration' }, { l: 'Support vectors', v: `${nsv} of ${M.n}`, s: `${nb} at the bound α = C` }, ...accTiles(st.sc), { l: wn !== null ? 'Margin width' : 'Optimality gap', v: wn !== null ? (wn > 1e-9 ? fmtN(2 / wn, 3) : '∞') : Number.isFinite(M.gap) ? fmtN(M.gap, 3) : '–', s: wn !== null ? '2/‖w‖, in standardised units' : 'KKT violation; stops below 0.001' }];
  },
  charts(st) {
    const M = st.M;
    return { c1: { title: 'The dual objective W(α) climbing to its maximum', series: [{ name: 'W(α) = Σα − ½ΣΣ αα yy k', color: SC(0), data: st.hist.map((h) => [h[0], h[1]]) }], xlab: 'SMO iteration', ylab: 'W(α)' },
      c2: { title: 'The weights α of the support vectors (sorted)', svg: barsSVG(M.a.map((a, i) => [a, i]).filter(([a]) => a > 1e-7).sort((u, v) => v[0] - u[0]).slice(0, 18).map(([a, i]) => ({ l: `point (${fmtN(M.src[i][0], 2)}, ${fmtN(M.src[i][1], 2)})`, v: a, c: KC(M.src[i][2]), t: fmtN(a, 3) + (a >= M.C - 1e-7 ? ' = C' : '') })), { w: 560, pl: 150, min: 0 }) } };
  },
  notes(st, p) {
    const M = st.M, nsv = M.a.filter((v) => v > 1e-7).length;
    return (st.d.dropped ? `<p class="warn-t">The SVM separates two classes; the ${st.d.dropped} points of the other classes are left out.</p>` : '') +
      `<p>${nsv} of ${M.n} training points are support vectors: the boundary would not move if any of the others were deleted.</p>` +
      (p.kernel === 'rbf' && p.gamma > 10 ? '<p>γ is large: each support vector only reaches a tiny neighbourhood, so the boundary wraps round single points (overfitting). Compare the test accuracy.</p>' : '') +
      (p.C > 100 ? '<p>C is large: the SVM tries hard to classify every training point correctly, even at the price of a narrow margin.</p>' : p.C < 0.1 ? '<p>C is small: many points are allowed inside the margin; the boundary is smooth but may underfit.</p>' : '');
  },
  theory(st, p) {
    const M = st.M, ys = M.a.map((a, i) => [a, i]), free = ys.filter(([a]) => a > 1e-7 && a < M.C - 1e-7), bound = ys.filter(([a]) => a >= M.C - 1e-7), none = ys.filter(([a]) => a <= 1e-7);
    const yf = (i) => M.y[i] * (svmDec(M, M.S.inv(M.X[i])));
    const sy = sum(M.a.map((a, i) => a * M.y[i])), ex = (lst, lab) => lst.slice(0, 2).map(([a, i]) => `${lab}: point (${f3(M.src[i][0])}, ${f3(M.src[i][1])}), y = ${M.y[i] > 0 ? '+1' : '−1'}, α = ${fmtN(a, 4)}, y·f(x) = ${fmtN(yf(i), 4)}`);
    const kv = M.n >= 2 ? M.K[0][1] : NaN;
    return {
      def: 'Primal: minimise ½‖w‖² + C Σ<sub>i</sub> ξ<sub>i</sub> subject to y<sub>i</sub>(w·φ(x<sub>i</sub>) + b) ≥ 1 − ξ<sub>i</sub>, ξ<sub>i</sub> ≥ 0. Dual: maximise W(α) = Σ<sub>i</sub> α<sub>i</sub> − ½ Σ<sub>i,j</sub> α<sub>i</sub> α<sub>j</sub> y<sub>i</sub> y<sub>j</sub> k(x<sub>i</sub>, x<sub>j</sub>) subject to 0 ≤ α<sub>i</sub> ≤ C and Σ<sub>i</sub> α<sub>i</sub> y<sub>i</sub> = 0. Decision: f(x) = Σ<sub>i</sub> α<sub>i</sub> y<sub>i</sub> k(x<sub>i</sub>, x) + b. SMO picks the pair (i, j) that most violates the optimality conditions and solves the two-variable problem exactly.',
      ax: [
        ['Equality constraint', 'Σ α_i y_i = 0', fmtN(sy, 6), Math.abs(sy) < 1e-6],
        ['Box constraint', '0 ≤ α_i ≤ C for every point', `min ${fmtN(Math.min(...M.a), 4)}, max ${fmtN(Math.max(...M.a), 4)}, C = ${fmtN(M.C, 4)}`, M.a.every((a) => a >= -1e-9 && a <= M.C + 1e-9)],
        ['KKT: free vectors', 'points with 0 < α < C lie exactly on the margin: y f(x) = 1', free.length ? free.slice(0, 3).map(([, i]) => fmtN(yf(i), 3)).join(', ') : 'none yet', free.length ? (st.done ? free.every(([, i]) => Math.abs(yf(i) - 1) < 0.02) : 'not yet converged') : 'n/a'],
        ['KKT: the rest', 'points with α = 0 are outside the margin: y f(x) ≥ 1', none.length ? `smallest y f = ${fmtN(Math.min(...none.map(([, i]) => yf(i))), 3)}` : '–', none.length ? (st.done ? Math.min(...none.map(([, i]) => yf(i))) > 1 - 0.02 : 'not yet converged') : 'n/a'],
      ],
      der: [
        { h: '1 · The kernel between the first two training points (standardised)', li: [`x₁ = (${f3(M.X[0] ? M.X[0][0] : 0)}, ${f3(M.X[0] ? M.X[0][1] : 0)}), x₂ = (${f3(M.X[1] ? M.X[1][0] : 0)}, ${f3(M.X[1] ? M.X[1][1] : 0)})`, `${p.kernel === 'rbf' ? `k = exp(−${fmtN(p.gamma, 3)} × ${f3(M.X[1] ? d2(M.X[0], M.X[1]) : 0)})` : p.kernel === 'poly' ? `k = (${fmtN(p.gamma, 3)} × ${f3(M.X[1] ? dot(M.X[0], M.X[1]) : 0)} + 1)^${p.degree}` : 'k = x₁·x₂'} = ${fmtN(kv, 5)}`] },
        { h: `2 · The three kinds of point after ${M.it} iterations`, li: [...ex(free, 'on the margin'), ...ex(bound, 'inside or wrong side (α = C)'), ...ex(none, 'not a support vector'), `b = ${fmtN(-M.rho, 4)}, averaged over the free support vectors`] },
        ...(M.last ? [{ h: '3 · The last SMO step', li: [`pair (${M.last[0] + 1}, ${M.last[1] + 1}): the most violating pair, chosen by second-order information (Fan, Chen and Lin, 2005)`, `remaining violation (gap) = ${fmtN(M.gap, 4)}; the algorithm stops when it falls below 0.001`] }] : []),
      ],
      ex: [['Medium-sized data sets with a clear margin', 'Many features and few examples (text, genes)', 'A curved boundary with the RBF kernel and well-tuned C and γ'], ['Hundreds of thousands of points: the kernel matrix grows with n²', 'You need probabilities: f(x) is a score, not a probability', 'Overlapping classes with a large C: slow and overfitted']],
    };
  },
  status: (st) => `${st.M.it} SMO iterations · ${st.M.a.filter((v) => v > 1e-7).length} support vectors`,
  statement: (p) => `f(x) = Σ αᵢ yᵢ k(xᵢ, x) + b, ${p.kernel === 'linear' ? 'linear' : p.kernel === 'rbf' ? 'RBF' : 'polynomial'} kernel, C = ${fmtN(p.C, 3)}`,
});
{
  const sc = SCN.svm;
  sc.d3 = function (V, st, p) {
    if (!V.setKey('svm|' + mkey(st) + p.ter + p.err + isDark())) return;
    const M = st.M, w = W3(st.d.D.dom), g = V.stat; floor3(V, g, w, { z: -1.32 });
    const fz = (v) => (p.ter === 'flat' ? 0 : clamp(v, -2.6, 2.6) * 0.45);
    const N = PLAY ? 40 : 64, d = w.dom, F = new Float32Array((N + 1) * (N + 1));
    for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) F[j * (N + 1) + i] = st.f(d[0] + ((d[1] - d[0]) * i) / N, d[2] + ((d[3] - d[2]) * j) / N);
    const at = (u, v) => Math.round(v * N) * (N + 1) + Math.round(u * N);
    V.surface(g, (u, v) => [w.X(d[0] + (d[1] - d[0]) * u), w.Y(d[2] + (d[3] - d[2]) * v), fz(F[at(u, v)])], { nu: N, nv: N, colorFn: (u, v) => probC([1 - sigm(2 * F[at(u, v)]), sigm(2 * F[at(u, v)])]), opacity: 0.9 });
    const Fd = Float64Array.from(F);
    [[0, inkHex(), 1], [-1, ink2Hex(), 0.7], [1, ink2Hex(), 0.7]].forEach(([lv, col, op]) => { const s = marching(Fd, N + 1, N + 1, lv), E = []; for (let q = 0; q < s.length; q += 2) E.push(w.X(d[0] + ((d[1] - d[0]) * s[q]) / N), w.Y(d[2] + ((d[3] - d[2]) * s[q + 1]) / N), fz(lv) + 0.02); V.segs(g, E, col, op); });
    if (p.ter !== 'flat') { V.box(g, [0, 0, 0], [2 * w.hx, 2 * w.hy, 0.004], baseHex(), { opacity: 0.35 }); }
    const sv = new Map(); M.src.forEach((q, i) => sv.set(q, M.a[i]));
    balls3(V, g, st.d.P.map((q, i) => ({ p: [w.X(q[0]), w.Y(q[1]), fz(st.f(q[0], q[1])) + 0.05], c: KC(q[2]), r: st.d.te[i] ? 0.035 : 0.055 })), { picks: st.d.P.map((_, i) => 'p:' + i) });
    st.d.P.forEach((q) => { const a = sv.get(q); if (a > 1e-7) V.torus(g, [w.X(q[0]), w.Y(q[1]), fz(st.f(q[0], q[1])) + 0.05], 0.1, 0.014, a >= M.C - 1e-7 ? hexN(COL.warn) : inkHex(), { normal: [0, 0, 1] }); });
    V.label(g, 'f = +1', [w.hx + 0.2, w.hy, fz(1)], ink2(), { size: 0.8 }); V.label(g, 'f = −1', [w.hx + 0.2, w.hy, fz(-1)], ink2(), { size: 0.8 });
  };
}

addCases(
  { id: 'lr-linear', sid: 'logistic', pb: { pts: 'linear' }, p: { feat: 'lin', lr: 1, test: 0.25 }, play: true, xp: true, title: 'Logistic regression learns a straight boundary', note: 'Press Play: the probability surface starts flat at 50 per cent and tilts into an S-shaped ramp as the weights grow. The arrow w is the direction in which the probability of class B rises fastest; the dashed lines are the 10 % and 90 % contours.' },
  { id: 'lr-separable', sid: 'logistic', pb: { pts: 'linear' }, p: { feat: 'lin', lr: 4, lam: 0, test: 0, iters: 4000 }, play: true, xp: true, title: 'Perfect separation: the weights never stop growing', note: 'Every training point can be classified correctly, so the loss keeps falling as the weights grow: the ramp turns into a cliff and the largest weight climbs without end. Now set λ to 0.01: the penalty stops the growth and the probabilities stay honest.' },
  { id: 'lr-circles', sid: 'logistic', pb: { pts: 'circles' }, p: { feat: 'quad', lr: 2, test: 0.3 }, play: true, xp: true, title: 'Squared features bend the boundary into a circle', note: 'With x₁ and x₂ alone no line can separate a disc from the ring around it. Adding x₁², x₂² and x₁x₂ lets the same linear model draw an ellipse: the trick behind kernels and neural networks, done by hand.' },
  { id: 'lr-newton', sid: 'logistic', pb: { pts: 'overlap' }, p: { feat: 'lin', method: 'newton', test: 0.3 }, play: true, view: 'loss', title: 'Newton–Raphson reaches the minimum in a few steps', note: 'Newton’s method divides the gradient by the curvature of the loss and lands near the minimum in four or five steps; compare gradient descent, which needs hundreds. The second view shows the loss bowl over (w₁, w₂) and the path taken.' },
  { id: 'lr-softmax', sid: 'logistic', pb: { pts: 'blobs3' }, p: { feat: 'lin', lr: 1, test: 0.3 }, play: true, title: 'Three classes: the softmax', note: 'Each class gets its own weighted sum and the softmax shares the probability among them. The terrain shows the top probability: plateaus inside each class, valleys along the boundaries.' },
  { id: 'knn-k1', sid: 'knn', pb: { pts: 'moons-noisy' }, p: { k: 1, test: 0.3 }, xp: true, title: 'k = 1: every training point right, new ones less so', note: 'On two noisy moons, one neighbour gets every training point right: the boundary curls round single stray points. On the held-out points it scores about 92 per cent. Slide k up: the boundary smooths out and held-out accuracy climbs to about 97 per cent near k = 17, then falls again when k is too large (about 89 per cent at k = 60). The error curves in Fig. 2 trace this U.' },
  { id: 'knn-k15', sid: 'knn', pb: { pts: 'moons' }, p: { k: 15, test: 0.3 }, title: 'k = 15 on the moons', note: 'Fifteen neighbours vote: the boundary is smooth and follows the moons. Drag the query square q across the boundary and watch its neighbours and the vote change.' },
  { id: 'knn-scale', sid: 'knn', pb: { pts: 'blobs4' }, p: { k: 9, pw: '1', test: 0.3 }, title: 'Manhattan distance: neighbourhoods become diamonds', note: 'With the city-block distance the ‘circle’ of the k nearest points is a diamond, and boundaries prefer 45° angles. Try Chebyshev too: squares.' },
  { id: 'nb-blobs', sid: 'nbayes', pb: { pts: 'blobs3' }, p: { test: 0.3 }, xp: true, title: 'Naive Bayes: a density is a product of two curves', note: 'Each coloured mountain is P(class) × p(x₁ | class) × p(x₂ | class). The curves on the back walls are the two factors: the mountain is exactly what you get by multiplying them. For round blobs the independence assumption is right and naive Bayes is excellent.' },
  { id: 'nb-aniso', sid: 'nbayes', pb: { pts: 'aniso' }, p: { test: 0.3 }, title: 'When the features are correlated, naive Bayes misreads the shape', note: 'These clouds are tilted: within each class x₁ and x₂ move together. Naive Bayes can only draw axis-parallel ellipses and misplaces part of the boundary. Compare LDA on the same data.' },
  { id: 'nb-kde', sid: 'nbayes', pb: { pts: 'moons' }, p: { dist: 'kde', bw: 0.6, test: 0.3 }, title: 'Kernel densities: naive Bayes with flexible curves', note: 'Each factor is now a smooth histogram rather than a bell curve, so the class densities can have several humps. On the moons this helps a little, but the product of two marginals still cannot draw a crescent.' },
  { id: 'lda-aniso', sid: 'lda', pb: { pts: 'aniso' }, p: { how: 'lda', test: 0.3 }, xp: true, title: 'LDA: one shared shape, straight boundaries', note: 'All three classes get the same tilted covariance, so each pair of classes is split by a straight line. Fisher’s projection on the left is the single direction along which the first two classes are best apart.' },
  { id: 'lda-rda', sid: 'lda', pb: { pts: 'circles' }, p: { how: 'rda', lam: 0, test: 0.3 }, xp: true, title: 'From QDA to LDA: slide λ and watch the boundary straighten', note: 'The inner class is a tight cloud, the outer one a wide ring: their covariances differ, so QDA (λ = 0) draws a circle round the centre. Slide λ to 1 and the covariances are forced to be equal: the boundary must become a straight line and fails.' },
  { id: 'svm-linear', sid: 'svm', pb: { pts: 'linear' }, p: { kernel: 'linear', C: 10, test: 0 }, play: true, xp: true, title: 'The widest street: a linear SVM', note: 'Press Play: SMO adjusts two weights at a time (the pair joined by a line). At the end only a handful of ringed points, the support vectors, sit on the dashed edges of the street; every other point could be deleted without moving the boundary.' },
  { id: 'svm-outlier', sid: 'svm', pb: { pts: 'outlier' }, p: { kernel: 'linear', C: 1000, test: 0 }, play: true, title: 'A hard margin and one outlier', note: 'With C = 1000 the SVM pays dearly for every violation, so a single point of class B deep inside class A tilts the whole boundary and narrows the street. Lower C to 0.5 and replay: the outlier is given up, and the street is wide again.' },
  { id: 'svm-rbf', sid: 'svm', pb: { pts: 'moons' }, p: { kernel: 'rbf', C: 3, gamma: 1, test: 0.3 }, play: true, xp: true, title: 'The kernel trick: a curved boundary from the same algorithm', note: 'With the Gaussian kernel, f(x) is a sum of bumps centred on the support vectors. The surface on the left is f(x); its zero contour curls between the moons. Raise γ to 30 and replay: every bump becomes a needle and the boundary wraps round single points.' },
  { id: 'svm-circles', sid: 'svm', pb: { pts: 'circles' }, p: { kernel: 'poly', degree: 2, gamma: 1, C: 10, test: 0.3 }, play: true, title: 'A degree-2 polynomial kernel separates a disc from a ring', note: 'The kernel (x·z + 1)² secretly uses the features x₁², x₂² and x₁x₂, so the boundary is an ellipse, found without ever computing those features.' },
);
