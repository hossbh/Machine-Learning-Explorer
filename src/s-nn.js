/* =====================================================================
   Neural networks: the perceptron, the multilayer perceptron trained by
   back-propagation, convolution filters and feature maps, recurrent
   networks and the LSTM, and attention
   ===================================================================== */
const ACT_O = [['tanh', 'tanh'], ['relu', 'ReLU max(0, z)'], ['lrelu', 'leaky ReLU'], ['sig', 'sigmoid 1/(1 + e⁻ᶻ)']];
const OPT_O = [['adam', 'Adam'], ['mom', 'SGD with momentum'], ['rms', 'RMSProp'], ['sgd', 'plain SGD']];
const actFn = (k) => (k === 'tanh' ? Math.tanh : k === 'relu' ? (v) => (v > 0 ? v : 0) : k === 'lrelu' ? (v) => (v > 0 ? v : 0.05 * v) : sigm);
const actName = (k) => ({ tanh: 'tanh', relu: 'ReLU', lrelu: 'leaky ReLU', sig: 'sigmoid' })[k] || k;
/* a fast forward pass without the autodiff graph (for pictures): returns the logits, or every layer's activations */
function mlpPlain(N) {
  const L = N.L.map((l) => ({ W: l.W.d, b: l.b.d, a: l.W.r, o: l.W.c })), f = actFn(N.act);
  return (x, keep) => {
    let h = x; const acts = keep ? [x] : null;
    L.forEach((l, k) => { const o = new Float64Array(l.o); for (let j = 0; j < l.o; j++) { let s = l.b[j]; for (let i = 0; i < l.a; i++) s += h[i] * l.W[i * l.o + j]; o[j] = k === L.length - 1 ? s : f(s); } h = o; if (keep) acts.push(o); });
    return keep ? acts : h;
  };
}
const netW = (N) => N.L.map((l) => range(l.W.r).map((i) => range(l.W.c).map((j) => l.W.d[i * l.W.c + j])));
const gnormOf = (m) => (m.g ? Math.sqrt(m.g.reduce((s, v) => s + v * v, 0)) : 0);

/* ---------- the perceptron ---------- */
clsScene({
  id: 'perceptron', fam: 'nn', name: 'Perceptron', title: 'The perceptron: learning from one mistake at a time',
  blurb: 'Rosenblatt’s <b>perceptron</b> (1958) adds up its weighted inputs and fires if the sum is positive. It learns online: show it one example; if it is wrong, add the example (times the learning rate) to the weights, w ← w + η y x. If a straight line can separate the classes, it is guaranteed to find one (Novikoff, 1962); if not, it never settles. The 3-D view shows the <b>activation</b> w·x + b as a tilted plane: the boundary is where the plane crosses zero.',
  params: [
    { k: 'lr', l: 'Learning rate η', t: 'num', min: 0.01, max: 2, log: true, def: 0.5 },
    { k: 'variant', l: 'Variant', t: 'sel', o: [['plain', 'plain perceptron'], ['pocket', 'pocket (keep the best weights so far)'], ['avg', 'averaged (vote of all the weights)']], def: 'plain' },
    { k: 'shuffle', l: 'Shuffle every epoch', t: 'bool', def: true },
    { k: 'ep', l: 'Epochs (at most)', t: 'int', min: 1, max: 200, def: 40 },
    P_TEST, P_SEED, P_ERR,
  ],
  anim: 'step', rate: 7,
  cap3: () => 'The activation a(x) = w·x + b as a plane; it fires (class B) where the plane is above zero',
  capMap: () => 'The current boundary; the ringed point is the example being shown, dashed = the line before the last update',
  init(p) {
    const d = svmData(p), r = makeRng(p.seed + 3), n = d.tr.length;
    const st = { id: ++MKID, d, w: [0, 0, 0], ws: [0, 0, 0], nv: 0, pocket: [0, 0, 0], pErr: Infinity, ep: 0, pos: 0, ord: p.shuffle ? r.perm(n) : range(n), r, mist: 0, hist: [], traj: [[0, 0, 0, 0]], upd: null, nupd: 0, conv: false };
    st.wp = () => (p.variant === 'pocket' && st.nupd ? st.pocket : p.variant === 'avg' && st.nv ? st.ws.map((v) => v / st.nv) : st.w);
    st.fn = (x, y) => { const w = st.wp(), a = w[0] + w[1] * x + w[2] * y; return a > 0 ? [0, 1] : a < 0 ? [1, 0] : [0.5, 0.5]; };
    st.errOf = (w) => d.tr.filter((q) => (w[0] + w[1] * q[0] + w[2] * q[1] > 0 ? 1 : 0) !== q[2]).length;
    st.sc = clsScore(d, st.fn);
    return st;
  },
  step(st, p) {
    const d = st.d, n = d.tr.length; if (!n || st.conv || st.ep >= p.ep) return false;
    const i = st.ord[st.pos], q = d.tr[i], y = q[2] === 1 ? 1 : -1, x = [1, q[0], q[1]], a = dot(st.w, x);
    st.cur = i; st.upd = null;
    if (y * a <= 0) { const w0 = st.w.slice(); st.w = st.w.map((v, j) => v + p.lr * y * x[j]); st.upd = { i, w0, a, y }; st.mist++; st.nupd++; st.traj.push([st.nupd, ...st.w]); const e = st.errOf(st.w); if (e < st.pErr) { st.pErr = e; st.pocket = st.w.slice(); } }
    st.ws = st.ws.map((v, j) => v + st.w[j]); st.nv++;
    st.pos++; st.k++; st.id = ++MKID;
    if (st.pos >= n) { st.ep++; st.hist.push([st.ep, st.mist, st.errOf(st.w) / n]); if (st.mist === 0) st.conv = true; st.mist = 0; st.pos = 0; if (p.shuffle) st.ord = st.r.perm(n); }
    st.sc = clsScore(d, st.fn);
    if (st.conv || st.ep >= p.ep) return false;
  },
  ptsO: (st) => ({ ring: (i) => st.cur !== undefined && st.d.P[i] === st.d.tr[st.cur], ringCol: () => themeCols().pop }),
  over(c, pl, st) {
    const T = themeCols(), line = (w, col, lw, dash) => { if (Math.abs(w[1]) + Math.abs(w[2]) < 1e-12) return; const d = pl.dom; if (Math.abs(w[2]) > Math.abs(w[1])) pl.seg(c, d.x0, -(w[0] + w[1] * d.x0) / w[2], d.x1, -(w[0] + w[1] * d.x1) / w[2], col, lw, dash); else pl.seg(c, -(w[0] + w[2] * d.y0) / w[1], d.y0, -(w[0] + w[2] * d.y1) / w[1], d.y1, col, lw, dash); };
    if (st.upd) line(st.upd.w0, T.ink3, 1.6, [6, 5]);
    const w = st.wp(); line(w, T.ink, 2.4);
    if (Math.abs(w[1]) + Math.abs(w[2]) > 1e-12) { const u = unit([w[1], w[2]]), t = -w[0] / Math.hypot(w[1], w[2]), f = [u[0] * t, u[1] * t], L = 0.15 * (pl.dom.x1 - pl.dom.x0); pl.arrow(c, f[0], f[1], f[0] + u[0] * L, f[1] + u[1] * L, T.pop, 2.2, 11); pl.mtext(c, f[0] + u[0] * L, f[1] + u[1] * L, 'w', T.pop, { dx: 6, dy: -8 }); }
  },
  d3(V, g, w, st, p) {
    const W = st.wp(), d = w.dom, A = (x, y) => W[0] + W[1] * x + W[2] * y;
    let m = 1e-9; for (const q of st.d.P) m = Math.max(m, Math.abs(A(q[0], q[1]))); const s = 1.3 / m, Z = (v) => clamp(v * s, -1.6, 1.6);
    V.surface(g, (u, v) => [w.X(d[0] + (d[1] - d[0]) * u), w.Y(d[2] + (d[3] - d[2]) * v), Z(A(d[0] + (d[1] - d[0]) * u, d[2] + (d[3] - d[2]) * v))], { nu: 30, nv: 30, colorFn: (u, v) => { const a = A(d[0] + (d[1] - d[0]) * u, d[2] + (d[3] - d[2]) * v); return probC(a > 0 ? [0.15, 0.85] : [0.85, 0.15]); }, opacity: 0.78, wire: 10 });
    const E = []; if (Math.abs(W[1]) + Math.abs(W[2]) > 1e-12) { for (let k = 0; k <= 60; k++) { const t = k / 60; let x, y; if (Math.abs(W[2]) > Math.abs(W[1])) { x = d[0] + (d[1] - d[0]) * t; y = -(W[0] + W[1] * x) / W[2]; } else { y = d[2] + (d[3] - d[2]) * t; x = -(W[0] + W[2] * y) / W[1]; } if (y >= d[2] && y <= d[3] && x >= d[0] && x <= d[1]) E.push([w.X(x), w.Y(y), 0.01]); } }
    if (E.length > 1) V.curve(g, E, inkHex(), { r: 0.018 });
    balls3(V, g, st.d.P.map((q, i) => ({ p: [w.X(q[0]), w.Y(q[1]), Z(A(q[0], q[1]))], c: KC(q[2]), r: st.d.te[i] ? 0.04 : 0.06 })), { picks: st.d.P.map((_, i) => 'p:' + i) });
    stems3(V, g, w, { P: st.d.P }, (q) => Z(A(q[0], q[1])), { op: 0.22 });
    if (st.cur !== undefined && st.d.tr[st.cur]) { const q = st.d.tr[st.cur]; V.torus(g, [w.X(q[0]), w.Y(q[1]), Z(A(q[0], q[1]))], 0.13, 0.02, hexN(themeCols().pop), { normal: [0, 0, 1] }); }
    if (p.err !== false && st.sc) st.d.P.forEach((q, i) => { if (st.sc.wrong[i]) V.torus(g, [w.X(q[0]), w.Y(q[1]), Z(A(q[0], q[1]))], 0.1, 0.016, isDark() ? 0xff9b85 : 0xb8281b, { normal: [0, 0, 1] }); });
    V.label(g, 'a = 0', [w.hx + 0.3, w.hy, 0], ink2(), { size: 0.8 });
  },
  key3: (st, p) => p.variant,
  tiles(st, p) { const w = st.wp(); return [{ l: 'Epoch', v: String(st.ep + (st.pos ? 1 : 0)), s: `example ${st.pos} of ${st.d.tr.length}` }, { l: 'Updates', v: String(st.nupd), s: 'one per mistake' }, { l: 'Weights', v: `(${f2(w[1])}, ${f2(w[2])})`, s: `bias b = ${f2(w[0])}` }, ...accTiles(st.sc), { l: 'Status', v: st.conv ? 'converged' : st.ep >= p.ep ? 'stopped' : 'learning', s: st.conv ? 'a whole epoch without a mistake' : 'the line still moves' }]; },
  charts(st) {
    return { c1: { title: 'Mistakes in each epoch', series: [{ name: 'mistakes', color: SC(3), data: st.hist.map((h) => [h[0], h[1]]), marks: true }], xlab: 'epoch', ylab: 'mistakes', y0: 0 },
      c2: { title: 'The weights after each update', series: [{ name: 'w₁', color: SC(0), data: st.traj.map((t) => [t[0], t[2]]) }, { name: 'w₂', color: SC(1), data: st.traj.map((t) => [t[0], t[3]]) }, { name: 'b', color: SC(9), data: st.traj.map((t) => [t[0], t[1]]), dash: '5 4' }], xlab: 'update', ylab: 'weight' } };
  },
  notes(st, p) { return st.conv ? `<p>An epoch passed without a single mistake: the classes are linearly separable and the perceptron has found <i>a</i> separating line after <b>${st.nupd}</b> updates. It is not the best line (compare the SVM’s widest street); it is just the first that works.</p>` : `<p>${st.nupd} updates so far. ${st.ep >= 3 && st.hist.slice(-3).every((h) => h[1] > 0) ? 'If the classes overlap, the perceptron never stops: every mistake throws the line somewhere else. The <b>pocket</b> variant keeps the best line seen so far; the <b>averaged</b> perceptron votes with all of them.' : ''}</p>` + (p.variant === 'plain' ? '' : `<p>The line drawn is the ${p.variant === 'pocket' ? 'pocket (best so far)' : 'averaged'} one; learning still moves the current weights.</p>`); },
  theory(st, p) {
    const u = st.upd, tr = st.d.tr, R = Math.max(1e-9, ...tr.map((q) => Math.hypot(1, q[0], q[1]))), w = st.w, nw = Math.hypot(...w), g = nw > 0 && tr.length ? Math.min(...tr.map((q) => ((q[2] === 1 ? 1 : -1) * dot(w, [1, q[0], q[1]])) / nw)) : -1;
    const q = u ? tr[u.i] : null;
    return {
      def: 'Predict ŷ = sign(w·x + b). For each training example (x, y) with y = ±1: if y(w·x + b) ≤ 0, update w ← w + η y x and b ← b + η y. Repeat over the data (epochs) until an epoch has no mistakes. Novikoff (1962): if some unit vector separates the data with margin γ and every ‖(1, x)‖ ≤ R, the number of updates is at most (R/γ)².',
      ax: [
        ['Convergence', 'the plain perceptron stops only on separable data', st.conv ? `converged after ${st.nupd} updates` : `${st.nupd} updates, not converged`, st.conv ? true : 'n/a'],
        ['Novikoff bound', 'updates ≤ (R/γ)² for the margin γ of the final line', g > 0 ? `${st.nupd} ≤ (${f2(R)}/${fmtN(g, 3)})² = ${fmtN((R / g) ** 2, 4)}` : 'the current line does not separate', g > 0 && st.conv ? st.nupd <= (R / g) ** 2 + 1e-9 : 'n/a'],
        ['An update helps', 'after an update, the example’s activation rises by η‖(1, x)‖²', u ? `${f3(u.y * u.a)} → ${f3(u.y * dot(st.w, [1, q[0], q[1]]))}` : 'no update on this step', u ? Math.abs(u.y * dot(st.w, [1, q[0], q[1]]) - u.y * u.a - p.lr * (1 + q[0] ** 2 + q[1] ** 2)) < 1e-9 : 'n/a'],
      ],
      der: [
        { h: '1 · The example being shown', li: st.cur !== undefined && tr[st.cur] ? [`x = (${f3(tr[st.cur][0])}, ${f3(tr[st.cur][1])}), y = ${tr[st.cur][2] === 1 ? '+1' : '−1'} (class ${esc(st.d.D.cls[tr[st.cur][2]])})`, u ? `activation a = b + w·x = ${f3(u.a)}: y·a = ${f3(u.y * u.a)} ≤ 0, a mistake` : 'it is on the right side: no change'] : ['press Step'] },
        ...(u ? [{ h: '2 · The update', li: [`w ← (${u.w0.slice(1).map(f3).join(', ')}) + ${p.lr} × ${u.y > 0 ? '+1' : '−1'} × (${f3(q[0])}, ${f3(q[1])}) = (${st.w.slice(1).map(f3).join(', ')})`, `b ← ${f3(u.w0[0])} ${u.y > 0 ? '+' : '−'} ${p.lr} = ${f3(st.w[0])}`, 'the line turns and shifts towards the right side of the example'], c: themeCols().pop }] : []),
        { h: '3 · Why it cannot learn XOR', li: ['one perceptron draws one straight line', 'XOR needs two: Minsky and Papert (1969); a hidden layer solves it (the multilayer perceptron)'] },
      ],
      ex: [['Linearly separable classes', 'Streams of data: one example at a time, no memory needed', 'The building block of every neural network'], ['Overlapping classes: it never settles', 'XOR and any curved boundary', 'The line found depends on the order of the examples']],
    };
  },
  status: (st) => `epoch ${st.ep + (st.pos ? 1 : 0)} · ${st.nupd} updates${st.conv ? ' · converged' : ''}`,
  statement: (p) => `perceptron rule w ← w + ${p.lr} y x${p.variant !== 'plain' ? ', ' + p.variant : ''}`,
});

/* ---------- the multilayer perceptron ---------- */
const mlpSizes = (p, K) => [2, ...range(p.layers).map(() => p.width), K];
clsScene({
  id: 'mlp', fam: 'nn', name: 'Multilayer perceptron', title: 'A neural network learns to bend its boundary', query: true,
  blurb: 'A <b>multilayer perceptron</b> stacks layers of units: each computes a weighted sum of the layer below and passes it through a nonlinear <b>activation</b> (tanh, ReLU…). The weights are learned by <b>back-propagation</b> (Rumelhart, Hinton and Williams, 1986): the chain rule passes the error back from the output, layer by layer, and an optimiser such as Adam takes a step downhill. With enough hidden units it can draw any boundary. The third view shows why: the hidden layer <b>bends the plane</b> until the classes can be cut by a flat cut.',
  params: [
    { k: 'layers', l: 'Hidden layers', t: 'int', min: 1, max: 4, def: 2 },
    { k: 'width', l: 'Units per hidden layer', t: 'int', min: 1, max: 32, def: 10 },
    { k: 'act', l: 'Activation', t: 'sel', o: ACT_O, def: 'tanh' },
    { k: 'opt', l: 'Optimiser', t: 'sel', o: OPT_O, def: 'adam' },
    { k: 'lr', l: 'Learning rate', t: 'num', min: 0.0005, max: 2, log: true, def: 0.03 },
    { k: 'l2', l: 'Weight decay (L2)', t: 'num', min: 0, max: 0.02, step: 0.0001, def: 0 },
    { k: 'batch', l: 'Batch', t: 'sel', o: [['full', 'all the training points'], ['16', 'mini-batches of 16'], ['4', 'mini-batches of 4']], def: 'full' },
    { k: 'epochs', l: 'Epochs (at most)', t: 'int', min: 10, max: 5000, def: 1500 },
    { k: 'wseed', l: 'Starting weights', t: 'int', min: 1, max: 99, def: 1, h: 'Another seed starts from other random weights: the network can end in a different solution.' },
    P_TEST, P_SEED, P_TER, P_ERR,
  ],
  anim: 'step', rate: 9,
  views: () => [['ter', 'Probability terrain'], ['net', 'The network'], ['hidden', 'The bent plane (hidden layer)']],
  cap3: (p, vw) => (vw === 'net' ? 'The network for the query point q: units coloured by their activation, weights blue (+) and red (−), thicker = larger' : vw === 'hidden' ? 'The input plane as the last hidden layer sees it (its first three principal directions): the network bends and folds the plane until a flat cut separates the classes' : 'P(class | x) as a terrain; the square q is the query point'),
  key3: (st) => (S.view.mlp || 'ter'),
  init(p) {
    const d = clsData(p), K = d.K, X = d.tr.map(XY), S0 = scaler(X.length ? X : [[0, 0]]), N = mlpMake(mlpSizes(p, K), p.act, p.wseed);
    const st = { id: ++MKID, d, N, S: S0, ev: mlpPlain(N), opt: new Optim(N.params, { kind: p.opt, lr: p.lr, l2: p.l2 }), ep: 0, hist: [], gl: [], r: makeRng(p.wseed + 11), Z: X.map((x) => S0.f(x)), lab: d.tr.map((q) => q[2]), gn: NaN };
    st.fn = (x, y) => softmaxA(Array.from(st.ev(st.S.f([x, y]))));
    st.sc = clsScore(d, st.fn); st.hist.push([0, st.sc.ll, st.sc.llTe, st.sc.accTr, st.sc.accTe]);
    return st;
  },
  step(st, p) {
    const n = st.Z.length; if (!n || st.ep >= p.epochs) return false;
    const bs = p.batch === 'full' ? n : +p.batch, ord = bs < n ? st.r.perm(n) : range(n);
    for (let s = 0; s < n; s += bs) {
      const idx = ord.slice(s, s + bs), X = mxOf(idx.map((i) => st.Z[i])), L = AD.xent(mlpFwd(st.N, X).out, idx.map((i) => st.lab[i]));
      st.opt.zero(); backward(L);
      if (s + bs >= n) st.gl = st.N.L.map((l) => gnormOf(l.W));
      st.gn = st.opt.step();
    }
    st.ep++; st.k = st.ep; st.id = ++MKID;
    st.sc = clsScore(st.d, st.fn); st.hist.push([st.ep, st.sc.ll, st.sc.llTe, st.sc.accTr, st.sc.accTe]); (st.glH = st.glH || []).push([st.ep, ...st.gl]);
    if (!Number.isFinite(st.sc.ll)) return false;
    if (st.ep >= p.epochs) return false;
  },
  tiles(st, p) { return [{ l: 'Epoch', v: String(st.ep), s: `${p.opt === 'adam' ? 'Adam' : p.opt}, rate ${fmtN(p.lr, 3)}` }, { l: 'Training loss', v: f4(st.sc.ll), s: 'mean cross-entropy' }, ...accTiles(st.sc), { l: 'Parameters', v: String(nParams(st.N)), s: mlpSizes(p, st.d.K).join(' → ') + ' units' }, { l: 'Gradient size', v: Number.isFinite(st.gn) ? fmtN(st.gn, 3) : '–', s: '‖∇L‖ before the last step' }]; },
  charts(st, p) {
    const H = st.hist;
    return { c1: { title: 'Loss as the network trains', series: [{ name: 'training loss', color: SC(0), data: H.map((h) => [h[0], h[1]]) }, ...(st.d.ts.length ? [{ name: 'test loss', color: SC(1), data: H.map((h) => [h[0], h[2]]), dash: '6 4' }] : [])], xlab: 'epoch', ylab: 'cross-entropy', y0: 0 },
      c2: { title: 'Gradient size in each layer (log scale)', series: (st.glH && st.glH.length ? range(st.N.L.length).map((l) => ({ name: l === st.N.L.length - 1 ? 'output layer' : `layer ${l + 1}`, color: SC(l), data: st.glH.map((h) => [h[0], Math.max(1e-12, h[l + 1])]) })) : []), xlab: 'epoch', ylab: '‖∂L/∂W‖', ylog: true } };
  },
  notes(st, p) {
    const g = st.gl, vanish = g.length > 2 && g[0] > 0 && g[g.length - 1] / g[0] > 100;
    return `<p>After <b>${st.ep}</b> epochs the network is right on <b>${pct(st.sc.accTr)}</b> of the training points${st.sc.nTe ? ` and <b>${pct(st.sc.accTe)}</b> of the held-out ones` : ''}.</p>` +
      (p.width * p.layers <= 2 && st.d.P.length ? '<p>With so few units the boundary can bend only once or twice: try more units.</p>' : '') +
      (vanish ? `<p class="bad-t">The first layer’s gradient is ${fmtN(g[g.length - 1] / g[0], 3)} times smaller than the output layer’s: the <b>vanishing gradient</b>. ${p.act === 'sig' ? 'Sigmoid units squash their slope below ¼, and every layer multiplies the shrinkage. ReLU or tanh help.' : ''}</p>` : '') +
      (st.sc.nTe && st.sc.accTr - st.sc.accTe > 0.08 ? '<p>The training accuracy runs well ahead of the test accuracy: the network is fitting noise. Weight decay, fewer units or fewer epochs help.</p>' : '');
  },
  theory(st, p) {
    const N = st.N, i0 = 0, q = st.d.tr[i0];
    if (!q) return { def: 'Add training points.', der: [] };
    const x = st.S.f(XY(q)), acts = st.ev(x, true), out = Array.from(acts[acts.length - 1]), pr = softmaxA(out), y = q[2];
    const L0 = N.L[N.L.length - 1], h = acts[acts.length - 2], Kk = st.d.K;
    /* gradient check on one weight of the first layer */
    const W = N.L[0].W, j = 0, Lfull = () => mean(st.Z.map((z, i) => -Math.log(Math.max(1e-12, softmaxA(Array.from(st.ev(z)))[st.lab[i]]))));
    const Xm = mxOf(st.Z), Ls = AD.xent(mlpFwd(N, Xm).out, st.lab); for (const P of N.params) if (P.g) P.g.fill(0); backward(Ls); const gA = W.g[j]; for (const P of N.params) if (P.g) P.g.fill(0);
    const w0 = W.d[j], e = 1e-5; W.d[j] = w0 + e; const a = Lfull(); W.d[j] = w0 - e; const b = Lfull(); W.d[j] = w0; const gN = (a - b) / (2 * e);
    const nP = nParams(N), sz = mlpSizes(p, Kk);
    return {
      def: `Each layer: z<sup>(l)</sup> = W<sup>(l)</sup>ᵀ a<sup>(l−1)</sup> + b<sup>(l)</sup>, a<sup>(l)</sup> = ${actName(p.act)}(z<sup>(l)</sup>); output p = softmax(z<sup>(L)</sup>); loss = mean −log p<sub>y</sub>. Back-propagation: δ<sup>(L)</sup> = p − onehot(y); δ<sup>(l)</sup> = (W<sup>(l+1)</sup> δ<sup>(l+1)</sup>) ⊙ φ′(z<sup>(l)</sup>); ∂L/∂W<sup>(l)</sup> = a<sup>(l−1)</sup> δ<sup>(l)</sup>ᵀ. Then the optimiser (${p.opt === 'adam' ? 'Adam' : p.opt}) steps against the gradient.`,
      ax: [
        ['Gradient check', 'back-propagation agrees with a finite difference on a first-layer weight', `${fmtN(gA, 6)} vs ${fmtN(gN, 6)}`, Math.abs(gA - gN) < 1e-4 * (1 + Math.abs(gN))],
        ['Parameters', 'count = Σ (inputs + 1) × outputs over the layers', sz.slice(1).map((s, l) => `(${sz[l]}+1)×${s}`).join(' + ') + ' = ' + nP, sum(sz.slice(1).map((s, l) => (sz[l] + 1) * s)) === nP],
        ['Probabilities', 'the softmax outputs sum to 1', pr.map(f3).join(' + '), Math.abs(sum(pr) - 1) < 1e-9],
      ],
      der: [
        { h: `1 · Forward: training point 1 = (${f3(q[0])}, ${f3(q[1])}), class ${esc(st.d.D.cls[y])}`, li: [`standardised input a⁽⁰⁾ = (${x.map(f3).join(', ')})`, ...acts.slice(1, -1).map((a, l) => `hidden layer ${l + 1}: a⁽${l + 1}⁾ = (${Array.from(a).slice(0, 6).map(f2).join(', ')}${a.length > 6 ? ', …' : ''})`), `output scores z = (${out.map(f3).join(', ')}), softmax p = (${pr.map(f3).join(', ')})`, `loss −log p<sub>${esc(st.d.D.cls[y])}</sub> = ${f4(-Math.log(Math.max(1e-12, pr[y])))}`] },
        { h: '2 · Backward: the output layer', li: [`δ = p − onehot(y) = (${pr.map((v, k) => f3(v - (k === y ? 1 : 0))).join(', ')})`, `∂L/∂W for the weight from hidden unit 1 to output 1 = a₁ × δ₁ = ${f3(h[0])} × ${f3(pr[0] - (y === 0 ? 1 : 0))} = ${f4(h[0] * (pr[0] - (y === 0 ? 1 : 0)))}`, `the error is sent back through Wᵀ and multiplied by each unit’s slope ${p.act === 'tanh' ? '1 − a²' : p.act === 'sig' ? 'a(1 − a) ≤ ¼' : p.act === 'relu' ? '(1 if z > 0, else 0)' : '(1 or 0.05)'}`] },
        { h: '3 · The step', li: [`averaged over ${st.Z.length} training points: one gradient for all ${nP} weights (${L0.W.r}×${L0.W.c} in the last layer)`, `${p.opt === 'adam' ? 'Adam divides each step by a running size of that weight’s gradient, so every weight moves at a sensible pace' : p.opt === 'sgd' ? 'plain SGD: w ← w − η∇L' : p.opt === 'mom' ? 'momentum: a running sum of past gradients keeps the steps going in a consistent direction' : 'RMSProp: each step is divided by a running root-mean-square of its gradient'}`] },
      ],
      ex: [['Curved boundaries of any shape', 'Many inputs and lots of data', 'Learning features rather than hand-making them'], ['Few data: overfits without decay or early stopping', 'Deep sigmoid networks: vanishing gradients', 'A different start can end in a different, worse minimum']],
    };
  },
  status: (st) => `epoch ${st.ep} · loss ${f4(st.sc.ll)} · accuracy ${pct(st.sc.accTr)}`,
  statement: (p) => `MLP 2 → ${range(p.layers).map(() => p.width).join(' → ')} → classes, ${actName(p.act)}, ${p.opt === 'adam' ? 'Adam' : p.opt}`,
});
{ /* the network and the bent plane */
  const sc = SCN.mlp, base = sc.d3;
  sc.d3 = function (V, st, p, T0) {
    const vw = S.view.mlp || 'ter';
    if (vw === 'ter') return base.call(this, V, st, p, T0);
    if (!V.setKey(vw + '|' + mkey(st) + (st.q || '') + isDark())) return;
    const g = V.stat, N = st.N, sz = mlpSizes(p, st.d.K);
    if (vw === 'net') {
      const acts = st.ev(st.S.f(st.q || [0, 0]), true), pr = softmaxA(Array.from(acts[acts.length - 1]));
      const a01 = (l, i) => (l === 0 ? clamp(0.5 + acts[0][i] / 4, 0, 1) : l === sz.length - 1 ? pr[i] : p.act === 'tanh' ? (acts[l][i] + 1) / 2 : p.act === 'sig' ? acts[l][i] : clamp(acts[l][i] / 2, 0, 1));
      const P = net3(V, g, sz, netW(N), { act: a01, gx: Math.min(1.9, 7.5 / (sz.length - 1)), gy: 0.42, nr: 0.1 });
      V.label(g, 'x₁', [P[0][0][0] - 0.5, P[0][0][1], 0], inkC(), { size: 1.5 }); V.label(g, 'x₂', [P[0][1][0] - 0.5, P[0][1][1], 0], inkC(), { size: 1.5 });
      P[P.length - 1].forEach((pt, k) => V.label(g, `${short(st.d.D.cls[k], 6)} ${f2(pr[k])}`, [pt[0] + 0.85, pt[1], 0], KC(k), { ui: true, size: 1.5 }));
      sz.forEach((n, l) => V.label(g, l === 0 ? 'input' : l === sz.length - 1 ? 'output' : 'hidden ' + l, [P[l][0][0], Math.min(...P[l].map((q) => q[1])) - 0.5, 0], ink2(), { ui: true, size: 1.3 }));
      return;
    }
    /* the hidden view: the data and a grid of the input plane, mapped into the last hidden layer */
    const D = st.d.D.dom, last = sz.length - 2, Hd = st.d.P.map((q) => Array.from(st.ev(st.S.f(XY(q)), true)[last]));
    if (!Hd.length) return;
    const wdt = Hd[0].length, pc = wdt >= 3 ? pcaFit(Hd, false) : null, proj = (h) => (pc ? pc.score(h, 3) : [h[0] - 0, wdt > 1 ? h[1] : 0, 0]);
    const Pp = Hd.map(proj); let m = 1e-9; for (const v of Pp) for (const c of v) m = Math.max(m, Math.abs(c)); const s = 2 / m, Pj = (h) => proj(h).map((v) => v * s);
    const G = 28;
    V.surface(g, (u, v) => { const x = D[0] + (D[1] - D[0]) * u, y = D[2] + (D[3] - D[2]) * v; return Pj(Array.from(st.ev(st.S.f([x, y]), true)[last])); }, { nu: G, nv: G, colorFn: (u, v) => probC(st.fn(D[0] + (D[1] - D[0]) * u, D[2] + (D[3] - D[2]) * v)), opacity: 0.55, wire: 14, wireOpacity: 0.25 });
    balls3(V, g, st.d.P.map((q, i) => ({ p: Pp[i].map((v) => v * s), c: KC(q[2]), r: st.d.te[i] ? 0.04 : 0.055 })), { picks: st.d.P.map((_, i) => 'p:' + i) });
    if (pc) V.label(g, `${pct(sum(pc.vals.slice(0, 3)) / (pc.tot || 1), 0)} of the hidden variance shown`, [0, 0, -2.4], ink3(), { ui: true, size: 0.85 });
  };
  sc.cam = (p) => ((S.view.mlp || 'ter') === 'net' ? { th: -Math.PI / 2, ph: 1.05, r: 5.8 + 1.8 * (p.layers + 1), tz: 0 } : (S.view.mlp || 'ter') === 'hidden' ? { th: -0.9, ph: 0.45, r: 8.5, tz: 0 } : camPlane());
  sc.camKey = (p) => (S.view.mlp || 'ter') + p.layers;
  sc.ax3 = () => ((S.view.mlp || 'ter') === 'ter' ? [['x₁'], ['x₂'], ['p']] : (S.view.mlp || 'ter') === 'hidden' ? [['h₁', 'first principal direction of the last hidden layer'], ['h₂', 'second'], ['h₃', 'third']] : null);
}

/* ---------- convolution: filters and feature maps ---------- */
const KERNELS = {
  vert: { l: 'vertical edges (Sobel x)', k: [-1, 0, 1, -2, 0, 2, -1, 0, 1] },
  horiz: { l: 'horizontal edges (Sobel y)', k: [-1, -2, -1, 0, 0, 0, 1, 2, 1] },
  diag: { l: 'diagonal edges', k: [0, 1, 2, -1, 0, 1, -2, -1, 0] },
  lap: { l: 'outlines (Laplacian)', k: [0, 1, 0, 1, -4, 1, 0, 1, 0] },
  blur: { l: 'blur (box)', k: [1, 1, 1, 1, 1, 1, 1, 1, 1].map((v) => v / 9) },
  sharp: { l: 'sharpen', k: [0, -1, 0, -1, 5, -1, 0, -1, 0] },
};
function kernelOf(p) { if (p.kern !== 'custom') return KERNELS[p.kern].k; const v = String(p.custom || '').split(/[\s,;]+/).filter(Boolean).map(Number); return v.length === 9 && v.every(Number.isFinite) ? v : KERNELS.vert.k; }
/* one 3 × 3 convolution (cross-correlation, as in every deep-learning library) of a 16 × 16 image */
function conv16(px, k, o = {}) {
  const N = 16, s = o.stride || 1, pad = o.pad === 'same' ? 1 : 0, M = Math.floor((N + 2 * pad - 3) / s) + 1, out = new Float64Array(M * M), at = (i, j) => (i < 0 || j < 0 || i >= N || j >= N ? 0 : px[i * N + j]);
  for (let a = 0; a < M; a++) for (let b = 0; b < M; b++) { let v = o.bias || 0; for (let u = 0; u < 3; u++) for (let w = 0; w < 3; w++) v += k[u * 3 + w] * at(a * s - pad + u, b * s - pad + w); out[a * M + b] = v; }
  return { out, M, s, pad };
}
const actMap = (v, a) => (a === 'relu' ? Math.max(0, v) : a === 'abs' ? Math.abs(v) : v);
function pool2(v, M, how) { const P = Math.floor(M / 2), o = new Float64Array(P * P); for (let a = 0; a < P; a++) for (let b = 0; b < P; b++) { const c = [v[2 * a * M + 2 * b], v[2 * a * M + 2 * b + 1], v[(2 * a + 1) * M + 2 * b], v[(2 * a + 1) * M + 2 * b + 1]]; o[a * P + b] = how === 'avg' ? mean(c) : Math.max(...c); } return { out: o, P }; }
scene({
  id: 'cnn', fam: 'nn', name: 'Convolution (CNN)', title: 'Convolution: a small filter slides over the image', kind: 'img', dex: { img: 'house' },
  blurb: 'A <b>convolutional network</b> (Fukushima, 1980; LeCun and others, 1989) does not connect every pixel to every unit. A small <b>filter</b> (here 3 × 3 weights) slides across the image; at each position it multiplies the 9 pixels under it by its 9 weights and adds them up. The results form a <b>feature map</b> that lights up wherever the image looks like the filter: an edge, a corner, a stroke. A nonlinearity and <b>pooling</b> follow, and the next layer convolves the feature maps. Edit the picture in Fig. 2 and watch every map change.',
  params: [
    { k: 'kern', l: 'Filter', t: 'sel', o: Object.entries(KERNELS).map(([k, v]) => [k, v.l]).concat([['custom', 'my own 3 × 3 weights']]), def: 'vert' },
    { k: 'custom', l: 'My weights (row by row)', t: 'text', def: '1 0 -1, 1 0 -1, 1 0 -1', vis: (p) => p.kern === 'custom' },
    { k: 'stride', l: 'Stride', t: 'sel', o: [['1', '1 (every position)'], ['2', '2 (every other position)']], def: '1' },
    { k: 'pad', l: 'Padding', t: 'sel', o: [['valid', 'none: the map shrinks to 14 × 14'], ['same', 'zeros round the edge: 16 × 16']], def: 'valid' },
    { k: 'bias', l: 'Bias', t: 'num', min: -2, max: 2, step: 0.1, def: 0, live: true },
    { k: 'act', l: 'Activation', t: 'sel', o: [['relu', 'ReLU (keep the positive)'], ['abs', 'absolute value'], ['none', 'none']], def: 'relu' },
    { k: 'pool', l: 'Pooling 2 × 2', t: 'sel', o: [['max', 'max pooling'], ['avg', 'average pooling'], ['none', 'none']], def: 'max' },
    { k: 'h3', l: '3-D heights', t: 'num', min: 0, max: 2, step: 0.05, def: 0.9, g: 'disp', live: true },
  ],
  anim: 'step', rate: 14,
  ax3: () => null, cam: () => ({ th: -1.25, ph: 0.55, r: 12.5, tz: 1.4 }),
  hint: 'Press Play to slide the filter · paint the image in Fig. 2 · hover a pixel or a cell · drag the 3-D view to turn it',
  init(p) {
    const P = pb('img'), k = kernelOf(p), C = conv16(P.px, k, { stride: +p.stride, pad: p.pad, bias: p.bias });
    const st = { id: ++MKID, px: P.px, ker: k, C, pos: -1 };
    st.A = Array.from(C.out, (v) => actMap(v, p.act)); st.Pool = p.pool === 'none' ? null : pool2(st.A, C.M, p.pool);
    st.bank = Object.entries(KERNELS).map(([id, v]) => { const c = conv16(P.px, v.k, { stride: 1, pad: 'same' }); return { id, l: v.l, v: Array.from(c.out, (x) => actMap(x, p.act)) }; });
    return st;
  },
  update(st, p) { st.C = conv16(st.px, st.ker, { stride: +p.stride, pad: p.pad, bias: p.bias }); st.A = Array.from(st.C.out, (v) => actMap(v, p.act)); st.Pool = p.pool === 'none' ? null : pool2(st.A, st.C.M, p.pool); st.id = ++MKID; },
  step(st) { const n = st.C.M * st.C.M; if (st.pos >= n - 1) return false; st.pos++; st.k = st.pos + 1; if (st.pos >= n - 1) return false; },
  restore(st) { st.pos = -1; },
  layout: () => ({ panes: ['3d', 'html'], cls: 'c2', caps: { v3: 'Bottom: the image (height = brightness). Middle: the feature map filling in as the filter slides. Top: after pooling', html: 'The filter, the patch under it, and the maps' },
    html: { render: (st, p) => cnnHTML(st, p) } }),
  d3(V, st, p) {
    const M = st.C.M, done = st.pos < 0 ? M * M : st.pos + 1;
    if (!V.setKey('cnn|' + st.id + '|' + done + '|' + p.h3 + isDark())) return;
    const g = V.stat, s = 0.24, H = p.h3;
    pixels3(V, g, st.px, 16, 16, { size: s, c: [0, 0, 0], H: 0.35 * H + 0.02, lo: 0, hi: 1, picks: range(256).map((i) => 'px:' + i) });
    V.label(g, 'input image 16 × 16', [-(16 * s) / 2 - 0.2, (16 * s) / 2 + 0.3, 0], ink2(), { ui: true, size: 1.35 });
    const sm = (s * 16) / Math.max(M, 1) * 0.92, z1 = 2.1, vals = st.A.map((v, i) => (i < done ? v : 0)), mx = Math.max(1e-9, ...st.A.map(Math.abs));
    pixels3(V, g, vals, M, M, { size: sm, c: [0, 0, z1], H: 0.6 * H + 0.02, div: true, lo: -mx, hi: mx, signed: true, picks: range(M * M).map((i) => 'fm:' + i) });
    V.label(g, `feature map ${M} × ${M}`, [-(M * sm) / 2 - 0.2, (M * sm) / 2 + 0.3, z1], ink2(), { ui: true, size: 1.35 });
    if (st.pos >= 0) {
      const a = Math.floor(st.pos / M), b = st.pos % M, ss = st.C.s, pd = st.C.pad, i0 = a * ss - pd, j0 = b * ss - pd;
      const cx = (j0 + 1 - 7.5) * s, cy = (7.5 - (i0 + 1)) * s, ox = (b - (M - 1) / 2) * sm, oy = ((M - 1) / 2 - a) * sm;
      V.box(g, [cx, cy, 0.25], [3 * s, 3 * s, 0.5], hexN(themeCols().pop), { opacity: 0.22, edges: hexN(themeCols().pop) });
      lines3(V, g, [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => [[cx + u * 1.5 * s, cy + v * 1.5 * s, 0.5], [ox, oy, z1], themeCols().pop, 0.9]));
    }
    if (st.Pool && done >= M * M) { const P2 = st.Pool.P, sp = sm * 2, z2 = 3.7, mp = Math.max(1e-9, ...Array.from(st.Pool.out).map(Math.abs)); pixels3(V, g, Array.from(st.Pool.out), P2, P2, { size: sp, c: [0, 0, z2], H: 0.6 * H + 0.02, div: true, lo: -mp, hi: mp, signed: true }); V.label(g, `${p.pool} pooled ${P2} × ${P2}`, [-(P2 * sp) / 2 - 0.2, (P2 * sp) / 2 + 0.3, z2], ink2(), { ui: true, size: 1.35 }); }
  },
  hover3(st, p, id) {
    if (!id) return '';
    if (id.startsWith('px:')) { const i = +id.slice(3); return `pixel row ${Math.floor(i / 16) + 1}, column ${(i % 16) + 1}: ${f2(st.px[i])}`; }
    if (id.startsWith('fm:')) { const i = +id.slice(3), M = st.C.M; return `feature map row ${Math.floor(i / M) + 1}, column ${(i % M) + 1}: before ${p.act} ${f3(st.C.out[i])}, after ${f3(st.A[i])}`; }
    return '';
  },
  legend: () => swatches([[rgbCss(DIVR(0.08)), 'negative response'], [rgbCss(DIVR(0.92)), 'positive response'], [themeCols().pop, 'the filter’s window']]),
  tiles(st, p) { const M = st.C.M, on = st.A.filter((v) => v > 1e-9).length; return [{ l: 'Feature map', v: `${M} × ${M}`, s: `(16 + 2×${st.C.pad} − 3)/${st.C.s} + 1` }, { l: 'Weights', v: '9 + 1', s: 'the same 10 at every position' }, { l: 'A dense layer would need', v: String(256 * M * M + M * M), s: 'weights for the same output size' }, { l: 'Units firing', v: pct(on / (M * M), 0), s: 'of the map is positive after ' + p.act }, { l: 'Strongest response', v: f2(Math.max(...st.A)), s: 'where the image looks most like the filter' }]; },
  charts(st) {
    const m = st.bank.map((b) => mean(b.v.map(Math.abs)));
    return { c1: { title: 'How strongly each filter responds to this image', svg: barsSVG(st.bank.map((b, i) => ({ l: b.l, v: m[i], c: SC(i) })), { w: 560, pl: 190 }) }, c2: { title: 'Values in the feature map', svg: (() => { const v = st.A, lo = Math.min(...v), hi = Math.max(...v), B = 16, c = vzeros(B); v.forEach((x) => c[Math.min(B - 1, Math.floor(((x - lo) / (hi - lo || 1)) * B))]++); return barsSVG(c.map((n, i) => ({ l: f2(lo + ((hi - lo) * (i + 0.5)) / B), v: n, c: COL.teal })), { w: 560, pl: 70, rh: 16 }); })() } };
  },
  notes(st, p) { const zero = Math.abs(sum(st.ker)) < 1e-9; return `<p>${zero ? 'The weights of this filter add up to zero, so on a flat patch of the image (all pixels equal) it gives zero: it only responds to <b>change</b>, an edge.' : 'The weights add up to ' + f2(sum(st.ker)) + ', so it keeps the average brightness: a smoothing or sharpening filter.'}</p><p>In a trained network the filters are not chosen by hand: they are weights, learned by back-propagation like any other. The first layer usually learns edge and colour detectors much like these.</p>`; },
  theory(st, p) {
    const M = st.C.M, pos = st.pos >= 0 ? st.pos : Math.floor((M * M) / 2) + Math.floor(M / 2), a = Math.floor(pos / M), b = pos % M, i0 = a * st.C.s - st.C.pad, j0 = b * st.C.s - st.C.pad;
    const at = (i, j) => (i < 0 || j < 0 || i > 15 || j > 15 ? 0 : st.px[i * 16 + j]), patch = range(9).map((t) => at(i0 + Math.floor(t / 3), j0 + (t % 3)));
    const terms = patch.map((v, t) => `${f2(st.ker[t])}×${f2(v)}`), tot = sum(patch.map((v, t) => v * st.ker[t])) + p.bias;
    const C2 = conv16(st.px.map((v) => 2 * v), st.ker, { stride: +p.stride, pad: p.pad });
    return {
      def: 'Feature map F(a, b) = b₀ + Σ<sub>u=0..2</sub> Σ<sub>v=0..2</sub> K(u, v) · I(a·s + u − pad, b·s + v − pad), then F ← φ(F) (ReLU), then 2 × 2 pooling (max or average). Output size ⌊(16 + 2·pad − 3)/s⌋ + 1.',
      ax: [
        ['Output size', 'the map is ⌊(N + 2p − k)/s⌋ + 1 on a side', `⌊(16 + ${2 * st.C.pad} − 3)/${st.C.s}⌋ + 1 = ${M}`, M === Math.floor((16 + 2 * st.C.pad - 3) / st.C.s) + 1],
        ['Linearity', 'convolution of twice the image is twice the map (bias 0)', `${f3(C2.out[pos])} = 2 × ${f3(st.C.out[pos] - p.bias)}`, Math.abs(C2.out[pos] - 2 * (st.C.out[pos] - p.bias)) < 1e-9],
        ['Weight sharing', 'one filter, every position: 10 weights instead of a dense layer', `10 vs ${256 * M * M + M * M}`, true],
      ],
      der: [
        { h: `1 · Position (${a + 1}, ${b + 1}): the patch under the filter`, li: [`rows ${i0 + 1}–${i0 + 3}, columns ${j0 + 1}–${j0 + 3} of the image${st.C.pad ? ' (outside the image counts as 0)' : ''}`, `patch = [${patch.map(f2).join(', ')}]`] },
        { h: '2 · Multiply and add', li: [`${terms.join(' + ')}${p.bias ? ' + ' + f2(p.bias) : ''}`, `= <b>${f3(tot)}</b>`, `after ${p.act}: ${f3(actMap(tot, p.act))}`], c: themeCols().pop },
        { h: '3 · Pooling', li: st.Pool ? [`each 2 × 2 block of the ${M} × ${M} map becomes one number (${p.pool}): ${st.Pool.P} × ${st.Pool.P}`, 'small shifts of the image barely change the pooled map'] : ['no pooling'] },
      ],
      ex: [['Images, sound, any grid of data', 'Patterns that can appear anywhere (translation)', 'Few weights: works with less data than a dense net'], ['Data without a grid (tables)', 'Rotation and scale are not built in', 'Global relations need many layers (or attention)']],
    };
  },
  status: (st) => (st.pos < 0 ? 'the whole map · press Play to slide the filter' : `position ${st.pos + 1} of ${st.C.M * st.C.M}`),
  statement: (p) => `3 × 3 filter, stride ${p.stride}, ${p.pad} padding, ${p.act}, ${p.pool} pooling`,
});
function cnnHTML(st, p) {
  const M = st.C.M, done = st.pos < 0 ? M * M : st.pos + 1, mx = Math.max(1e-9, ...st.A.map(Math.abs)), A = st.A.map((v, i) => (i < done ? v : 0));
  const kt = `<table class="st mx kern">${range(3).map((u) => `<tr>${range(3).map((v) => `<td class="v" style="${heat(st.ker[u * 3 + v], -Math.max(...st.ker.map(Math.abs)), Math.max(...st.ker.map(Math.abs)), { div: true })}">${f2(st.ker[u * 3 + v])}</td>`).join('')}</tr>`).join('')}</table>`;
  const box = (t, img) => `<div class="pixbox"><div class="pixcap">${t}</div>${img}</div>`;
  let h = `<div class="pixrow">${box('image', imgTag(st.px, 16, 16, { lo: 0, hi: 1, px: 112, py: 112 }))}${box('filter', kt)}${box(`feature map${done < M * M ? ` (${done}/${M * M})` : ''}`, imgTag(A, M, M, { div: true, lo: -mx, hi: mx, px: 112, py: 112 }))}${st.Pool && done >= M * M ? box(`${p.pool} pooled`, imgTag(Array.from(st.Pool.out), st.Pool.P, st.Pool.P, { div: true, px: 112, py: 112 })) : ''}</div>`;
  h += `<h4 class="h4">A layer has many filters: the same image through six of them (same padding, ${p.act})</h4><div class="pixrow">${st.bank.map((b) => box(esc(b.l), imgTag(b.v, 16, 16, { div: true, px: 84, py: 84 }))).join('')}</div>`;
  return h;
}

/* ---------- recurrent networks and the LSTM ---------- */
function seqBatch(task, B, L, r) {
  const xs = range(L).map(() => new Mx(B, 1)), tgt = [];
  for (let b = 0; b < B; b++) {
    if (task === 'mem') { const v = r() < 0.5 ? -1 : 1; xs[0].d[b] = v; for (let t = 1; t < L; t++) xs[t].d[b] = 0.4 * r.norm(); tgt.push([v]); }
    else { const w = 0.35 + 0.35 * r(), ph = TAU * r(), seq = range(L + 1).map((t) => Math.sin(w * t + ph) + 0.05 * r.norm()); for (let t = 0; t < L; t++) xs[t].d[b] = seq[t]; tgt.push(seq.slice(1)); }
  }
  return { xs, tgt, B, L };
}
function rnnLoss(M, bt, task) {
  const f = rnnFwd(M, bt.xs), L = bt.L;
  if (task === 'mem') return { f, loss: AD.mse(f.ys[L - 1], bt.tgt.map((t) => t[0])) };
  const ls = f.ys.map((y, t) => AD.mse(y, bt.tgt.map((s) => s[t])));
  return { f, loss: AD.scl(AD.sumL(ls), 1 / L) };
}
scene({
  id: 'rnn', fam: 'nn', name: 'RNN and LSTM', title: 'Recurrent networks: memory, and why plain RNNs forget',
  blurb: 'A <b>recurrent network</b> reads a sequence one step at a time and carries a <b>hidden state</b> h<sub>t</sub> = tanh(W<sub>x</sub>x<sub>t</sub> + W<sub>h</sub>h<sub>t−1</sub> + b) from step to step. Trained by back-propagation through time, its error signal is multiplied by W<sub>h</sub> and a tanh slope at every step back, so it <b>vanishes</b> over long gaps (Hochreiter, 1991; Bengio and others, 1994). The <b>LSTM</b> (Hochreiter and Schmidhuber, 1997) adds a memory cell c<sub>t</sub> guarded by gates; when the forget gate stays open the cell, and its gradient, survive. The task: remember the sign of the first input through a stretch of noise.',
  noData: 'This topic makes its own sequences (Fig. 2 shows one of them). Change the task, the delay and the cell in the setup sheet.',
  params: [
    { k: 'cell', l: 'Cell', t: 'sel', o: [['rnn', 'plain RNN (Elman)'], ['lstm', 'LSTM (gates and a memory cell)']], def: 'rnn' },
    { k: 'task', l: 'Task', t: 'sel', o: [['mem', 'remember the first input (sign)'], ['sine', 'predict the next value of a sine']], def: 'mem' },
    { k: 'L', l: 'Sequence length (delay)', t: 'int', min: 3, max: 40, def: 14 },
    { k: 'H', l: 'Hidden units', t: 'int', min: 2, max: 16, def: 8 },
    { k: 'lr', l: 'Learning rate (Adam)', t: 'num', min: 0.001, max: 0.1, log: true, def: 0.02 },
    { k: 'iters', l: 'Training steps (at most)', t: 'int', min: 50, max: 3000, def: 800 },
    { k: 'wseed', l: 'Starting weights', t: 'int', min: 1, max: 99, def: 1 },
  ],
  anim: 'step', rate: 7,
  ax3: () => null, cam: () => ({ th: -1.3, ph: 0.5, r: 12, tz: 0.6 }),
  hint: 'Press Play to train · hover a bar to read it · drag the 3-D view to turn it',
  init(p) {
    const M = rnnMake(p.cell, 1, p.H, 1, p.wseed), r = makeRng(p.wseed + 5), opt = new Optim(M.params, { kind: 'adam', lr: p.lr, clip: 5 });
    const st = { id: ++MKID, M, r, opt, it: 0, hist: [], ev: seqBatch(p.task, 64, p.L, makeRng(99)) };
    rnnEval(st, p);
    return st;
  },
  step(st, p) {
    if (st.it >= p.iters) return false;
    const bt = seqBatch(p.task, 24, p.L, st.r), { loss } = rnnLoss(st.M, bt, p.task);
    st.opt.zero(); backward(loss); st.opt.step(); st.it++; st.k = st.it; st.id = ++MKID;
    if (st.it % 5 === 0 || st.it < 5) rnnEval(st, p);
    if (st.it >= p.iters) { rnnEval(st, p); return false; }
  },
  layout: (p) => ({ panes: ['3d', 'map'], cls: 'c2', caps: { v3: `One sequence unrolled in time: the input, the hidden state h${p.cell === 'lstm' ? ', the cell c and the forget gate f' : ''} at every step; the curve at the back is ‖∂L/∂h<sub>t</sub>‖`, map: 'The same sequence: the input, what the network should output, and what it does output' },
    map: { dom: () => ({ x0: -0.8, x1: p.L - 0.2, y0: -1.8, y1: 1.8 }), labels: ['time step t', ''], equal: false, zoom: false, pan: false,
      draw: (c, pl, st, p2) => {
        const T = themeCols(), f = st.f0; if (!f) return; const L = p2.L;
        pl.seg(c, -0.8, 0, L, 0, T.rule, 1);
        f.hs.forEach((_, t) => { if (t) for (let u = 0; u < p2.H; u++) pl.seg(c, t - 1, f.hs[t - 1][u], t, f.hs[t][u], rgba(T.ink3, 0.38), 0.9); });
        pl.line(c, f.x.map((v, t) => [t, v]), COL.blue, 2.2); drawPts(c, pl, f.x.map((v, t) => [t, v, 0]), { col: () => COL.blue, r: 3.4 });
        if (p2.task === 'mem') { pl.seg(c, L - 1.4, f.tgt[0], L - 0.6, f.tgt[0], T.ink, 2.6, [5, 3]); drawPts(c, pl, [[L - 1, f.y[L - 1], 0]], { col: () => COL.orange, r: 6, sq: () => true }); pl.text(c, L - 1, f.tgt[0], 'target', { col: T.ink, dy: f.tgt[0] > 0 ? -14 : 14, align: 'center' }); }
        else { pl.line(c, f.tgt.map((v, t) => [t, v]), T.ink, 1.6, [5, 3]); pl.line(c, f.y.map((v, t) => [t, v]), COL.orange, 2.2); }
      } },
  }),
  d3(V, st, p) {
    if (!V.setKey('rnn|' + liveKey(st) + st.it + isDark())) return;
    const g = V.stat, f = st.f0; if (!f) return;
    const L = p.L, H = p.H, s = Math.min(0.34, 8.5 / L), sh = Math.min(0.3, 3 / H), rows = [['input x', [f.x]], ['hidden h', f.hs.map((h) => h)]];
    if (p.cell === 'lstm') rows.push(['cell c', f.cs], ['forget gate f', f.fg]);
    let y0 = -1.6;
    rows.forEach(([name, data], ri) => {
      const isIn = ri === 0, h = isIn ? 1 : H, vals = new Array(L * h).fill(0);
      if (isIn) data[0].forEach((v, t) => (vals[t] = v)); else data.forEach((hv, t) => hv.forEach((v, u) => (vals[u * L + t] = v)));
      const mx = name.startsWith('forget') ? 1 : Math.max(1e-9, ...vals.map(Math.abs)), yc = y0 + (h * sh) / 2;
      pixels3(V, g, vals, L, h, { size: Math.min(s, sh * 1.05), c: [0, yc, 0], H: 0.9, div: !name.startsWith('forget'), lo: name.startsWith('forget') ? 0 : -mx, hi: mx, signed: true, tint: name.startsWith('forget') ? [43, 160, 120] : null });
      V.label(g, name, [-(L * Math.min(s, sh * 1.05)) / 2 - 1.1, yc, 0], ink2(), { ui: true, size: 1.35 });
      y0 += h * sh + 0.45;
    });
    if (st.gh && st.gh.length) { const gm = Math.max(1e-12, ...st.gh), gl = st.gh.map((v) => Math.log10(Math.max(v, gm * 1e-8))), lo = Math.min(...gl), hi = Math.max(...gl), ss = Math.min(s, sh * 1.05); V.curve(g, gl.map((v, t) => [(t - (L - 1) / 2) * ss, y0 + 0.2, 0.15 + (2 * (v - lo)) / (hi - lo || 1)]), hexN(themeCols().pop), { r: 0.025 }); V.label(g, '‖∂L/∂hₜ‖ (log)', [((L - 1) / 2) * ss + 1.1, y0 + 0.2, 2.2], themeCols().pop, { ui: true, size: 1.3 }); }
  },
  legend: (st, p) => lineSw(COL.blue, 'input xₜ') + lineSw(inkC(), 'target', true) + lineSw(COL.orange, 'network output') + lineSw(ink3(), 'hidden units hₜ') + lineSw(themeCols().pop, 'gradient reaching each step (3-D)'),
  tiles(st, p) { const e = st.hist[st.hist.length - 1] || [0, NaN, NaN]; return [{ l: 'Training step', v: String(st.it), s: 'one batch of 24 sequences' }, { l: 'Loss', v: f4(e[1]), s: 'mean squared error on 64 test sequences' }, { l: p.task === 'mem' ? 'Signs remembered' : 'Explained variance', v: pct(e[2]), s: p.task === 'mem' ? 'chance is 50 %' : '1 − MSE / variance' }, { l: 'Gradient ratio', v: st.gh ? fmtN(st.gh[0] / Math.max(1e-30, st.gh[st.gh.length - 1]), 3) : '–', s: '‖∂L/∂h₁‖ / ‖∂L/∂h_L‖' }, { l: 'Parameters', v: String(sum(st.M.params.map((q) => q.d.length))), s: p.cell === 'lstm' ? '4 gates: 4× the weights' : 'one weight matrix' }]; },
  charts(st, p) {
    return { c1: { title: 'Learning curve', series: [{ name: 'test loss', color: SC(0), data: st.hist.map((h) => [h[0], h[1]]) }, { name: p.task === 'mem' ? 'signs remembered' : 'explained variance', color: SC(2), data: st.hist.map((h) => [h[0], h[2]]) }], xlab: 'training step', ylab: 'loss · accuracy', y0: 0 },
      c2: { title: 'How much gradient reaches each step back in time', series: st.gh ? [{ name: '‖∂L/∂hₜ‖', color: themeCols().pop, data: st.gh.map((v, t) => [t + 1, Math.max(1e-14, v)]), marks: true }] : [], xlab: 'time step t (the loss is at the end)', ylab: 'gradient size', ylog: true } };
  },
  notes(st, p) { const e = st.hist[st.hist.length - 1] || [0, NaN, NaN], ratio = st.gh ? st.gh[st.gh.length - 1] / Math.max(1e-30, st.gh[0]) : 1; return (p.task === 'mem' ? `<p>The network now gets the sign right on <b>${pct(e[2])}</b> of the test sequences (50 % is guessing). ${p.cell === 'rnn' && p.L > 10 && e[2] < 0.75 ? `The gradient that reaches the first step is ${fmtN(ratio, 3)} times smaller than at the end: the plain RNN cannot find out that the first input matters. Switch to the LSTM.` : p.cell === 'lstm' && e[2] > 0.9 ? 'The LSTM keeps the sign in its cell: look at the cell row in 3-D, one unit holds a steady value across all the noise.' : ''}</p>` : '<p>Predicting the next value of a sine needs only a short memory: both cells manage it.</p>'); },
  theory(st, p) {
    const f = st.f0, M = st.M, Hh = p.H, Wh = range(Hh).map((i) => range(Hh).map((j) => M.Wh.d[i * M.Wh.c + j])), ev = eigSym(range(Hh).map((i) => range(Hh).map((j) => sum(range(Hh).map((k) => Wh[k][i] * Wh[k][j]))))), smax = Math.sqrt(Math.max(...ev.vals.map((v) => Math.max(0, v))));
    return {
      def: p.cell === 'lstm' ? 'i, f, o = σ(W x<sub>t</sub> + U h<sub>t−1</sub> + b) (input, forget and output gates); g = tanh(W<sub>g</sub>x<sub>t</sub> + U<sub>g</sub>h<sub>t−1</sub> + b<sub>g</sub>); c<sub>t</sub> = f ⊙ c<sub>t−1</sub> + i ⊙ g; h<sub>t</sub> = o ⊙ tanh(c<sub>t</sub>). Along the cell, ∂c<sub>t</sub>/∂c<sub>t−1</sub> = f: if the forget gate stays near 1, the gradient passes unchanged.' : 'h<sub>t</sub> = tanh(W<sub>x</sub>x<sub>t</sub> + W<sub>h</sub>h<sub>t−1</sub> + b), y<sub>t</sub> = W<sub>y</sub>h<sub>t</sub> + b<sub>y</sub>. Back-propagation through time: ∂L/∂h<sub>t−1</sub> = W<sub>h</sub>ᵀ diag(1 − h<sub>t</sub>²) ∂L/∂h<sub>t</sub>. Over k steps the gradient is multiplied k times: it shrinks if the largest singular value of W<sub>h</sub> times the tanh slope is below 1, and explodes if above.',
      ax: [
        ['Shrinking factor', 'largest singular value of W<sub>h</sub> (below 1 with tanh slopes ≤ 1 → vanishing)', fmtN(smax, 4), p.cell === 'rnn' ? (smax < 1 ? 'vanishes' : 'may persist') : 'n/a'],
        ['Gradient over time', 'gradient at the first step / at the last step', st.gh ? fmtN(st.gh[0] / Math.max(1e-30, st.gh[st.gh.length - 1]), 4) : '–', st.gh ? (st.gh[0] / Math.max(1e-30, st.gh[st.gh.length - 1]) > 0.01 ? true : 'vanishing') : 'n/a'],
        ['Forget gate', 'mean forget gate along the sequence (LSTM)', p.cell === 'lstm' && f ? f3(mean(f.fg.flat())) : 'no gates', p.cell === 'lstm' ? true : 'n/a'],
      ],
      der: f ? [
        { h: '1 · One test sequence', li: [`x = (${f.x.slice(0, 6).map(f2).join(', ')}${p.L > 6 ? ', …' : ''})`, p.task === 'mem' ? `target: the sign of x₁ = ${f.tgt[0] > 0 ? '+1' : '−1'}; output at the last step ${f3(f.y[p.L - 1])}` : `target: the next value at every step; last output ${f3(f.y[p.L - 1])} vs ${f3(f.tgt[p.L - 1])}`] },
        { h: '2 · The state carried forward', li: [`h₁ = (${f.hs[0].slice(0, 5).map(f2).join(', ')}${p.H > 5 ? ', …' : ''})`, `h<sub>${p.L}</sub> = (${f.hs[p.L - 1].slice(0, 5).map(f2).join(', ')}${p.H > 5 ? ', …' : ''})`, p.cell === 'lstm' ? `c<sub>${p.L}</sub> = (${f.cs[p.L - 1].slice(0, 5).map(f2).join(', ')}…)` : 'the only memory is h itself'] },
        { h: '3 · Back through time', li: st.gh ? [`‖∂L/∂h<sub>${p.L}</sub>‖ = ${fmtN(st.gh[p.L - 1], 3)}`, `‖∂L/∂h₁‖ = ${fmtN(st.gh[0], 3)}`, 'the update to the weights that read x₁ is proportional to the second number'] : ['train first'] },
      ] : [],
      ex: [['Sequences of any length with one set of weights', 'Short-range patterns (both cells)', 'Long-range memory (LSTM, GRU)'], ['Long gaps with a plain RNN: vanishing gradients', 'Exploding gradients without clipping', 'Sequential: slow on long texts (the transformer’s advantage)']],
    };
  },
  status: (st) => `step ${st.it} · loss ${f4((st.hist[st.hist.length - 1] || [0, NaN])[1])}`,
  statement: (p) => `${p.cell === 'lstm' ? 'LSTM' : 'RNN'}, ${p.H} units, ${p.task === 'mem' ? 'remember over' : 'sine over'} ${p.L} steps`,
});
/* evaluate on the fixed test batch: loss, accuracy, one sequence's states, and the gradient reaching each step */
function rnnEval(st, p) {
  const bt = st.ev, { f, loss } = rnnLoss(st.M, bt, p.task);
  for (const q of st.M.params) if (q.g) q.g.fill(0);
  backward(loss);
  st.gh = f.hs.map((h) => (h.g ? Math.sqrt(h.g.reduce((s, v) => s + v * v, 0)) : 0));
  for (const q of st.M.params) if (q.g) q.g.fill(0);
  const L = bt.L, B = bt.B, y = f.ys.map((m) => m.d);
  let acc;
  if (p.task === 'mem') acc = mean(range(B).map((b) => (Math.sign(y[L - 1][b]) === Math.sign(bt.tgt[b][0]) ? 1 : 0)));
  else { let se = 0, sv = 0; const all = bt.tgt.flat(), mu = mean(all); for (let b = 0; b < B; b++) for (let t = 0; t < L; t++) { se += (y[t][b] - bt.tgt[b][t]) ** 2; sv += (bt.tgt[b][t] - mu) ** 2; } acc = 1 - se / (sv || 1); }
  st.hist.push([st.it || 0, loss.d[0], acc]);
  const H = st.M.H;
  st.f0 = { x: range(L).map((t) => bt.xs[t].d[0]), y: range(L).map((t) => y[t][0]), tgt: bt.tgt[0], hs: f.hs.map((h) => Array.from(h.d.subarray(0, H))), cs: f.cs.map((c) => Array.from(c.d.subarray(0, H))), fg: f.gates.map((gt) => Array.from(gt.f.d.subarray(0, H))) };
}

/* ---------- attention and the transformer ---------- */
function tfBatch(task, B, T, Vin, r) { const out = []; for (let b = 0; b < B; b++) { const s = range(T).map(() => r.int(Vin)); out.push([s, TF_TASKS[task].f(s)]); } return out; }
function parseSeq(txt, T, Vin) { const v = String(txt || '').split(/[\s,;]+/).filter(Boolean).map((x) => clamp(Math.round(+x) || 0, 0, Vin - 1)); while (v.length < T) v.push((v.length * 3 + 1) % Vin); return v.slice(0, T); }
scene({
  id: 'attention', fam: 'nn', name: 'Attention (transformer)', title: 'Attention: every position looks at every other',
  blurb: 'In a <b>transformer</b> (Vaswani and others, 2017) each position of a sequence sends out a <b>query</b> and offers a <b>key</b> and a <b>value</b>. A position’s output is an average of all the values, weighted by how well its query matches each key: softmax(QKᵀ/√d). No recurrence: every position sees every other in one step, so the network learns where to look. Here a one-layer transformer learns a small task on sequences of digits; the 3-D bars are its attention weights, row = the position asking, column = the position it reads.',
  noData: 'This topic makes its own random sequences. Type the sequence to show in the setup sheet.',
  params: [
    { k: 'task', l: 'Task', t: 'sel', o: Object.entries(TF_TASKS).map(([k, v]) => [k, v.l]), def: 'reverse' },
    { k: 'T', l: 'Sequence length', t: 'int', min: 3, max: 8, def: 6 },
    { k: 'Vin', l: 'Different tokens', t: 'int', min: 3, max: 10, def: 8 },
    { k: 'd', l: 'Model width d', t: 'int', min: 8, max: 32, def: 16 },
    { k: 'heads', l: 'Attention heads', t: 'int', min: 1, max: 2, def: 1 },
    { k: 'lr', l: 'Learning rate (Adam)', t: 'num', min: 0.001, max: 0.05, log: true, def: 0.01 },
    { k: 'iters', l: 'Training steps (at most)', t: 'int', min: 50, max: 4000, def: 1500 },
    { k: 'seq', l: 'Sequence to show', t: 'text', def: '5 2 7 1 3 6', g: 'disp' },
    { k: 'wseed', l: 'Starting weights', t: 'int', min: 1, max: 99, def: 2 },
  ],
  anim: 'step', rate: 6,
  ax3: () => null, cam: () => ({ th: -1.0, ph: 0.62, r: 10, tz: 0.6 }),
  hint: 'Press Play to train · type a sequence in the setup sheet · hover a bar · drag the 3-D view to turn it',
  init(p) {
    const Vt = Math.max(p.Vin, p.T), M = tfMake(Vt, p.T, p.d, p.heads, p.wseed), st = { id: ++MKID, M, Vt, opt: new Optim(M.params, { kind: 'adam', lr: p.lr, clip: 2 }), r: makeRng(p.wseed + 9), it: 0, hist: [], test: tfBatch(p.task, 60, p.T, p.Vin, makeRng(77)) };
    tfEval(st, p);
    return st;
  },
  step(st, p) {
    if (st.it >= p.iters) return false;
    const B = tfBatch(p.task, 10, p.T, p.Vin, st.r), causal = !!TF_TASKS[p.task].causal;
    const L = AD.scl(AD.sumL(B.map(([s, t]) => AD.xent(tfFwd(st.M, s, { causal }).logits, t))), 1 / B.length);
    st.opt.zero(); backward(L); st.opt.step(); st.it++; st.k = st.it; st.id = ++MKID; st.lastL = L.d[0];
    if (st.it % 10 === 0 || st.it < 4) tfEval(st, p);
    if (st.it >= p.iters) { tfEval(st, p); return false; }
  },
  update(st, p) { tfEval(st, p, true); },
  layout: () => ({ panes: ['3d', 'html'], cls: 'c2', caps: { v3: 'Attention weights for the sequence shown: row = the position asking (query), column = the position read (key); bar height = weight', html: 'The sequence, the answer, and where each output position looks' }, html: { render: (st, p) => tfHTML(st, p) } }),
  d3(V, st, p) {
    if (!V.setKey('tf|' + liveKey(st) + st.it + p.seq + isDark())) return;
    const g = V.stat, ex = st.ex; if (!ex) return;
    const T = p.T, hs = ex.att.length, gap = T + 1.2;
    ex.att.forEach((A, h) => {
      const g2 = new THREE.Group(); g2.position.set((h - (hs - 1) / 2) * gap * 0.62, 0, 0); g.add(g2);
      bars3(V, g2, A, { sx: 0.62, sy: 0.62, H: 2.2, hi: 1, col: (i, j) => (j === ex.amax[h][i] ? themeCols().pop : SC(h ? 4 : 0)), op: (i, j) => 0.35 + 0.65 * A[i][j], pick: (i, j) => `a:${h}:${i}:${j}`, bw: 0.82 });
      const x0 = (-(T - 1) * 0.62) / 2, y0 = x0;
      ex.inp.forEach((tk, j) => V.label(g2, String(tk), [x0 - 0.8, y0 + j * 0.62, 0.05], inkC(), { size: 1.5 }));
      ex.inp.forEach((tk, i) => V.label(g2, `${i + 1}→${ex.pred[i]}`, [x0 + i * 0.62, y0 - 0.7, 0.05], ex.pred[i] === ex.tgt[i] ? inkC() : (isDark() ? '#ff9b85' : '#b8281b'), { ui: true, size: 1.35 }));
      if (hs > 1) V.label(g2, 'head ' + (h + 1), [0, y0 + T * 0.62 + 0.3, 0.05], ink2(), { ui: true, size: 1.4 });
      if (!h) { V.label(g2, 'input position (key) →', [x0 - 0.8, y0 + T * 0.62 + 0.1, 0.05], ink3(), { ui: true, size: 1.1 }); V.label(g2, 'output position (query) →', [x0 + T * 0.62 - 0.3, y0 - 1.25, 0.05], ink3(), { ui: true, size: 1.1 }); }
    });
  },
  hover3(st, p, id) { if (!id || !id.startsWith('a:')) return ''; const [, h, i, j] = id.split(':').map(Number), ex = st.ex; return `head ${h + 1}: output position ${i + 1} gives weight <b>${f3(ex.att[h][i][j])}</b> to input position ${j + 1} (token ${ex.inp[j]})`; },
  tiles(st, p) { const e = st.hist[st.hist.length - 1] || [0, NaN, NaN, NaN]; return [{ l: 'Training step', v: String(st.it), s: 'one batch of 10 random sequences' }, { l: 'Loss', v: f4(e[1]), s: 'cross-entropy on 60 test sequences' }, { l: 'Tokens right', v: pct(e[2]), s: `chance about ${pct(1 / st.Vt, 0)}` }, { l: 'Whole sequences right', v: pct(e[3]), s: 'every position correct' }, { l: 'Parameters', v: String(sum(st.M.params.map((q) => q.d.length))), s: `d = ${p.d}, ${p.heads} head${p.heads > 1 ? 's' : ''}` }]; },
  charts(st) {
    return { c1: { title: 'Learning curve', series: [{ name: 'test loss', color: SC(0), data: st.hist.map((h) => [h[0], h[1]]) }], xlab: 'training step', ylab: 'cross-entropy', y0: 0 },
      c2: { title: 'Accuracy on test sequences', series: [{ name: 'tokens', color: SC(2), data: st.hist.map((h) => [h[0], h[2]]) }, { name: 'whole sequences', color: SC(1), data: st.hist.map((h) => [h[0], h[3]]) }], xlab: 'training step', ylab: 'accuracy', y0: 0, y1: 1 } };
  },
  notes(st, p) { const e = st.hist[st.hist.length - 1] || [0, 0, 0, 0], ex = st.ex; return `<p>${e[2] > 0.95 ? 'The model has learned the task' : e[2] > 0.5 ? 'The model is learning' : 'The model is still guessing'}: ${pct(e[2])} of the tokens right. ${p.task === 'reverse' && e[2] > 0.9 ? 'The attention matrix has become an <b>anti-diagonal</b>: output position i reads input position T + 1 − i. Nobody programmed that; it was learned.' : p.task === 'shift' && e[2] > 0.9 ? 'Each output position reads the position just before it: a shifted diagonal.' : p.task === 'sort' ? 'To sort, each output position has to find the token of the right rank: its attention moves with the data.' : ''}</p>${ex && TF_TASKS[p.task].causal ? '<p>This task is <b>causal</b>: a position may only read itself and earlier positions, so the upper triangle of the matrix is zero, as in a language model.</p>' : ''}`; },
  theory(st, p) {
    const ex = st.ex; if (!ex) return { def: '', der: [] };
    const q = ex.qkv[0], i = 0, dk = st.M.dk, srow = range(p.T).map((j) => ex.S[0][i][j]), arow = ex.att[0][i];
    return {
      def: 'Q = XW<sub>Q</sub>, K = XW<sub>K</sub>, V = XW<sub>V</sub> (X = token embedding + position embedding). Attention(Q, K, V) = softmax(QKᵀ / √d<sub>k</sub>) V: each row of the weights sums to 1. The output passes through a residual connection and a small feed-forward layer, then a linear layer and softmax give the predicted token at each position.',
      ax: [
        ['Rows sum to 1', 'each position’s attention weights sum to 1', arow.map(f2).join(' + ') + ' = ' + f3(sum(arow)), Math.abs(sum(arow) - 1) < 1e-9],
        ['Causal mask', 'with a causal task, no weight on later positions', TF_TASKS[p.task].causal ? 'max weight above the diagonal: ' + f3(Math.max(0, ...ex.att[0].flatMap((r, a) => r.filter((_, b) => b > a)))) : 'not a causal task', TF_TASKS[p.task].causal ? Math.max(0, ...ex.att[0].flatMap((r, a) => r.filter((_, b) => b > a))) < 1e-12 : 'n/a'],
        ['Scaling', 'scores are divided by √d<sub>k</sub> so the softmax does not saturate', `√${dk} = ${f3(Math.sqrt(dk))}`, true],
      ],
      der: [
        { h: `1 · Output position 1 asks: its query`, li: [`q₁ = (${Array.from(q.Q.d.subarray(0, Math.min(dk, 5))).map(f2).join(', ')}${dk > 5 ? ', …' : ''})`, `scores q₁·k<sub>j</sub>/√${dk} = (${srow.map(f2).join(', ')})`] },
        { h: '2 · Softmax: where it looks', li: [`weights = (${arow.map(f3).join(', ')})`, `most weight on input position ${ex.amax[0][0] + 1} (token ${ex.inp[ex.amax[0][0]]})`] },
        { h: '3 · The answer at position 1', li: [`a weighted average of the values, then the feed-forward layer and the output layer`, `predicted token ${ex.pred[0]}, correct ${ex.tgt[0]}`] },
      ],
      ex: [['Long-range relations in one step', 'Training in parallel over all positions', 'Interpretable weights (sometimes)'], ['Cost grows with the square of the length', 'Needs position information added', 'Data-hungry: large models need huge corpora']],
    };
  },
  status: (st) => `step ${st.it} · ${pct((st.hist[st.hist.length - 1] || [0, 0, 0])[2])} tokens right`,
  statement: (p) => `1-layer transformer, d = ${p.d}, ${p.heads} head${p.heads > 1 ? 's' : ''}: ${TF_TASKS[p.task].l.toLowerCase()}`,
});
function tfEval(st, p, onlyEx) {
  const causal = !!TF_TASKS[p.task].causal;
  if (!onlyEx) {
    let L = 0, ok = 0, tot = 0, seqOk = 0;
    for (const [s, t] of st.test) { const o = tfFwd(st.M, s, { causal }), x = AD.xent(o.logits, t); L += x.d[0]; let all = true; for (let i = 0; i < t.length; i++) { const row = Array.from(x.P.subarray(i * st.Vt, (i + 1) * st.Vt)); if (argmax(row) === t[i]) ok++; else all = false; tot++; } if (all) seqOk++; }
    st.hist.push([st.it, L / st.test.length, ok / tot, seqOk / st.test.length]);
  }
  const inp = parseSeq(p.seq, p.T, p.Vin), tgt = TF_TASKS[p.task].f(inp), o = tfFwd(st.M, inp, { causal }), x = AD.xent(o.logits, tgt);
  const pred = range(p.T).map((i) => argmax(Array.from(x.P.subarray(i * st.Vt, (i + 1) * st.Vt))));
  const att = o.att.map((A) => A.rows()), S2 = o.qkv.map((q) => q.S.rows());
  st.ex = { inp, tgt, pred, att, S: S2, qkv: o.qkv, amax: att.map((A) => A.map((r) => argmax(r))) };
}
function tfHTML(st, p) {
  const ex = st.ex; if (!ex) return '';
  const tok = (v, cls) => `<span class="tok${cls ? ' ' + cls : ''}">${v}</span>`;
  let h = `<div class="toks"><div><b>input</b> ${ex.inp.map((v) => tok(v)).join('')}</div><div><b>correct</b> ${ex.tgt.map((v) => tok(v)).join('')}</div><div><b>model</b> ${ex.pred.map((v, i) => tok(v, v === ex.tgt[i] ? 'ok' : 'bad')).join('')}</div></div>`;
  ex.att.forEach((A, hh) => { h += matSVG(A, ex.inp.map((v, i) => `out ${i + 1}`), ex.inp.map((v, j) => `${j + 1}: ${v}`), { title: ex.att.length > 1 ? `head ${hh + 1}` : 'attention weights', hi: 1, lo: 0, cw: 44, ch: 26, pl: 64, fmt: (v) => (v < 0.005 ? '·' : v.toFixed(2)), col: (i, j) => (j === ex.amax[hh][i] ? themeCols().pop : SC(hh ? 4 : 0)) }); });
  return h;
}

addCases(
  { id: 'mlp-moons', sid: 'mlp', pb: { pts: 'moons' }, p: { layers: 2, width: 10, act: 'tanh', opt: 'adam', lr: 0.03, test: 0.3 }, play: true, speed: 50, xp: true, title: 'A neural network learns the two moons', note: 'Press Play and watch the probability terrain: it starts almost flat, tilts, then folds into a ridge and a valley that follow the moons. Switch to <b>The bent plane</b> to see the trick: the hidden layer has bent the input plane so that the two classes lie on opposite sides of a flat cut. Drag the square q to see the network’s answer anywhere.' },
  { id: 'mlp-net', sid: 'mlp', pb: { pts: 'xor' }, p: { layers: 1, width: 4, act: 'tanh', opt: 'adam', lr: 0.05, test: 0.3 }, view: 'net', play: true, xp: true, title: 'XOR needs a hidden layer: the network on screen', note: 'The single perceptron cannot learn XOR. With one hidden layer of four units it can: in the network view, blue weights are positive and red negative, thicker = larger, and the units light up for the query point q. Drag q from corner to corner and watch which hidden units switch on.' },
  { id: 'mlp-spirals', sid: 'mlp', pb: { pts: 'spirals' }, p: { layers: 3, width: 24, act: 'relu', opt: 'adam', lr: 0.01, test: 0.25, epochs: 2500 }, play: true, speed: 60, xp: true, title: 'Two spirals: a deep ReLU network', note: 'The hardest classic toy problem. Three layers of 24 ReLU units carve the plane into many small linear pieces; the boundary winds round with the spirals after a few hundred epochs. ReLU networks are piecewise linear: look at the terrain from above and you can see the facets.' },
  { id: 'mlp-vanish', sid: 'mlp', pb: { pts: 'circles' }, p: { layers: 4, width: 8, act: 'sig', opt: 'sgd', lr: 0.5, test: 0.3 }, play: true, title: 'Vanishing gradients in a deep sigmoid network', note: 'Four sigmoid layers trained with plain SGD barely move: the chart on the right shows the gradient of the first layer hundreds of times smaller than the output layer’s, because each sigmoid multiplies it by at most ¼. Switch the activation to ReLU, or the optimiser to Adam, and replay.' },
  { id: 'mlp-overfit', sid: 'mlp', pb: { pts: 'overlap' }, p: { layers: 2, width: 32, act: 'relu', opt: 'adam', lr: 0.02, test: 0.4, epochs: 3000 }, play: true, speed: 70, title: 'A big network memorises noise', note: 'The classes overlap, so no rule can be perfect. A network with over a thousand weights keeps lowering its training loss by drawing islands round single points, while the test loss turns up. Set weight decay to 0.005 and replay: the boundary stays smooth.' },
  { id: 'perc-linear', sid: 'perceptron', pb: { pts: 'linear' }, p: { lr: 0.5, test: 0 }, play: true, speed: 45, xp: true, title: 'The perceptron finds a line, one mistake at a time', note: 'Each step shows the perceptron one example (ringed). When it is on the wrong side, the weights jump towards it: the dashed line is where the boundary was before. In 3-D the activation plane tilts until every point of class B is above zero and every point of class A below. Then an epoch passes without a mistake and it stops.' },
  { id: 'perc-xor', sid: 'perceptron', pb: { pts: 'xor' }, p: { lr: 0.5, test: 0, ep: 30 }, play: true, speed: 60, title: 'XOR: the perceptron never settles', note: 'No straight line separates XOR, so every epoch has mistakes and the line swings about for ever. This is Minsky and Papert’s 1969 objection. Try the pocket variant, which keeps the best line seen so far; or go to the multilayer perceptron.' },
  { id: 'cnn-edges', sid: 'cnn', pb: { img: 'house' }, p: { kern: 'vert', pool: 'max' }, play: true, speed: 55, xp: true, title: 'A filter slides over an image and finds its edges', note: 'The orange window is the 3 × 3 filter. At each position it multiplies the nine pixels under it by its nine weights and adds them up; the result fills one cell of the feature map above. This Sobel filter responds to vertical edges: the walls of the house light up, the roof and floor hardly. Try the horizontal filter, or paint on the image in Fig. 2.' },
  { id: 'cnn-bank', sid: 'cnn', pb: { img: 'face' }, p: { kern: 'lap', pool: 'max' }, title: 'Six filters, six feature maps', note: 'A convolutional layer has many filters, each producing its own map. The panel on the right runs the same face through six of them: vertical, horizontal and diagonal edges, outlines, blur and sharpen. A network learns its own filters by back-propagation; its first layer usually ends up with edge detectors like these.' },
  { id: 'cnn-stride', sid: 'cnn', pb: { img: 'three' }, p: { kern: 'diag', stride: '2', pad: 'same', pool: 'none' }, play: true, speed: 50, title: 'Stride 2: a smaller map, every other position', note: 'With stride 2 the filter jumps two pixels at a time, so the map is 8 × 8: a cheap way to shrink the picture, like pooling. Padding with zeros keeps the edges of the digit in play.' },
  { id: 'rnn-vanish', sid: 'rnn', p: { cell: 'rnn', task: 'mem', L: 18, H: 8, iters: 800 }, play: true, speed: 60, xp: true, title: 'A plain RNN forgets: the vanishing gradient', note: 'The network must output the sign of the very first input after 17 steps of noise. The curve at the back of the 3-D view (and the chart on the right) shows how much gradient reaches each step: it falls by orders of magnitude on the way back, so the RNN never learns that the first input matters, and stays near 50 per cent.' },
  { id: 'rnn-lstm', sid: 'rnn', p: { cell: 'lstm', task: 'mem', L: 18, H: 8, iters: 800 }, play: true, speed: 60, xp: true, title: 'The LSTM remembers', note: 'Same task, same length, an LSTM cell. Its forget gate learns to stay open, so one unit of the cell state holds the sign across all the noise (look for the steady row in the cell sheet), and the gradient reaches the first step intact. Accuracy climbs to nearly 100 per cent.' },
  { id: 'rnn-sine', sid: 'rnn', p: { cell: 'rnn', task: 'sine', L: 16, H: 8, iters: 500 }, play: true, speed: 55, title: 'A short memory is enough: predicting a sine', note: 'Predicting the next value of a sine wave needs only the last couple of inputs, so the plain RNN does fine. Long memory is what it lacks, not memory as such.' },
  { id: 'att-reverse', sid: 'attention', p: { task: 'reverse', T: 6, Vin: 8, d: 16, heads: 1, iters: 1500 }, play: true, speed: 60, xp: true, title: 'Attention learns to reverse a sequence', note: 'At first every position spreads its attention evenly. As it trains, the matrix sharpens into an anti-diagonal: output position 1 reads input position 6, position 2 reads 5, and so on. The model was never told where to look; it found it from examples.' },
  { id: 'att-sort', sid: 'attention', p: { task: 'sort', T: 5, Vin: 8, d: 24, heads: 2, iters: 2500, seq: '6 1 4 2 7' }, play: true, speed: 60, title: 'Sorting: attention that depends on the content', note: 'To sort, output position 1 must find the smallest token wherever it is. Unlike reversing, the pattern of attention changes with the sequence: type another sequence in the setup sheet and watch the bars move.' },
  { id: 'att-max', sid: 'attention', p: { task: 'max', T: 6, Vin: 8, d: 16, heads: 1, iters: 1500 }, play: true, speed: 60, title: 'Causal attention: the running maximum', note: 'Each output may only look at itself and earlier positions (the causal mask of a language model), so the upper triangle stays empty. To output the largest token so far, a position learns to attend to it.' },
);
