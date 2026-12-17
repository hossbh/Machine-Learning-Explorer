/* =====================================================================
   Trees and ensembles: CART grown split by split, random forests,
   AdaBoost and gradient boosting
   ===================================================================== */
const P_DEPTH = { k: 'depth', l: 'Largest depth', t: 'int', min: 1, max: 14, def: 6, h: 'How many questions a point can be asked on its way down. Deep trees fit every detail of the training data.' };
const P_LEAF = { k: 'minLeaf', l: 'Smallest leaf', t: 'int', min: 1, max: 30, def: 2, h: 'A split is allowed only if both sides keep at least this many training points.' };
const XY = (q) => [q[0], q[1]];
const vl = (x, color) => ({ x, color: color || themeCols().ink3 });
/* the splits of one weak learner, dashed in the highlight colour */
function learnerSplits(c, pl, T, dom) { for (const nd of T.nodes) if (nd.L >= 0) { const b = nodeBox(T, nd.id, dom); if (nd.f === 0) pl.seg(c, nd.t, b[2], nd.t, b[3], themeCols().pop, 2.6, [7, 4]); else pl.seg(c, b[0], nd.t, b[1], nd.t, themeCols().pop, 2.6, [7, 4]); } }
/* the split lines of a tree, each inside its own box, up to split number lim */
function treeSplits(c, pl, T, dom, lim, o = {}) {
  const T0 = themeCols();
  for (const nd of T.nodes) {
    if (nd.L < 0 || nd.ord >= lim) continue;
    const b = nodeBox(T, nd.id, dom), last = nd.ord === lim - 1 && o.hl !== false;
    const lw = last ? 3 : Math.max(0.9, 2.2 - 0.25 * nd.dep), col = last ? T0.pop : T0.ink;
    if (nd.f === 0) pl.seg(c, nd.t, b[2], nd.t, b[3], col, lw, null); else pl.seg(c, b[0], nd.t, b[1], nd.t, col, lw, null);
    if (o.labels && nd.dep <= 2) { const tx = nd.f === 0 ? nd.t : (b[0] + b[1]) / 2, ty = nd.f === 0 ? (b[2] + b[3]) / 2 : nd.t; pl.text(c, tx, ty, `${nd.f ? 'x₂' : 'x₁'} ≤ ${f2(nd.t)}`, { col, font: '11px Archivo, Arial, sans-serif', dx: 5, dy: -7 }); }
  }
}
/* a tree as a graph in 3-D: nodes by depth, leaves spread left to right; colour = class mix */
function tree3(V, g, T, lim, o = {}) {
  const vis = (nd) => nd.par < 0 || T.nodes[nd.par].ord < lim, open = (nd) => nd.L >= 0 && nd.ord < lim;
  const nodes = T.nodes.filter(vis), leaves = [], pos = {};
  const walk = (id) => { const nd = T.nodes[id]; if (open(nd)) { walk(nd.L); walk(nd.R); } else leaves.push(id); };
  walk(0);
  const nl = leaves.length, sp = Math.min(0.62, 7 / Math.max(1, nl)), maxD = Math.max(...nodes.map((n) => n.dep)), dz = Math.min(0.9, 4.2 / Math.max(1, maxD));
  leaves.forEach((id, i) => (pos[id] = (i - (nl - 1) / 2) * sp));
  const place = (id) => { const nd = T.nodes[id]; if (open(nd)) { place(nd.L); place(nd.R); pos[id] = (pos[nd.L] + pos[nd.R]) / 2; } };
  place(0);
  const P = (nd) => [pos[nd.id], 0, 2.4 - nd.dep * dz], segs = [], n0 = T.nodes[0].n || 1;
  for (const nd of nodes) if (nd.par >= 0) { const a = P(T.nodes[nd.par]), b = P(nd); segs.push([a, [b[0], b[1], a[2] - dz * 0.5], ink3(), 0.8], [[b[0], b[1], a[2] - dz * 0.5], b, ink3(), 0.8]); }
  lines3(V, g, segs);
  for (const nd of nodes) {
    const p = P(nd), s = 0.1 + 0.22 * Math.sqrt(nd.n / n0), leaf = !open(nd), cc = T.cls ? probC(nd.val) : c3(DIVR(clamp(0.5 + nd.val / (2 * (o.vmax || 1)), 0, 1)));
    V.box(g, p, [s, s, s], (Math.round(cc[0] * 255) << 16) | (Math.round(cc[1] * 255) << 8) | Math.round(cc[2] * 255), { edges: nd.ord === lim - 1 ? hexN(themeCols().pop) : leaf ? inkHex() : ink3Hex(), pick: 'nd:' + nd.id });
    if (!leaf && (nodes.length < 40 || nd.dep <= 2)) V.label(g, `${nd.f ? 'x₂' : 'x₁'} ≤ ${f2(nd.t)}`, [p[0], p[1], p[2] + s / 2 + 0.16], nd.ord === lim - 1 ? themeCols().pop : inkC(), { size: 0.78 });
  }
  return { nodes, leaves };
}
/* the accuracy of a tree at every number of splits */
function treeCurve(T, d) {
  const out = [];
  for (let m = 0; m <= T.splits; m++) {
    let a = 0, b = 0;
    d.tr.forEach((q) => { if (argmax(cartPred(T, XY(q), m)) === q[2]) a++; }); d.ts.forEach((q) => { if (argmax(cartPred(T, XY(q), m)) === q[2]) b++; });
    out.push([m, d.tr.length ? a / d.tr.length : NaN, d.ts.length ? b / d.ts.length : NaN]);
  }
  return out;
}
function treeImp(T, lim) { const v = [0, 0]; for (const nd of T.nodes) if (nd.L >= 0 && nd.ord < lim) v[nd.f] += nd.gain * nd.n; const s = v[0] + v[1] || 1; return v.map((x) => x / s); }
const ndHover = (T, id, cls) => { if (!id || !id.startsWith('nd:')) return ''; const nd = T.nodes[+id.slice(3)]; if (!nd) return ''; return `node at depth ${nd.dep}: ${nd.n} training points · ${T.cls ? nd.val.map((v, k) => `<span style="color:${KC(k)}">${esc(short(cls[k], 8))} ${pct(v, 0)}</span>`).join(' · ') : 'mean ' + f3(nd.val)} · impurity ${f3(nd.imp)}${nd.L >= 0 ? ` · split ${nd.f ? 'x₂' : 'x₁'} ≤ ${f3(nd.t)} gains ${f3(nd.gain)}` : ''}`; };

/* ---------- a decision tree, grown one split at a time ---------- */
clsScene({
  id: 'dtree', fam: 'ens', name: 'Decision tree', title: 'A decision tree, grown one split at a time',
  blurb: 'A tree asks yes/no questions about one feature at a time: “is x₁ ≤ 0.4?”. <b>CART</b> (Breiman, Friedman, Olshen and Stone, 1984) chooses each question to make the two groups as <b>pure</b> as possible, measured by the Gini index or the entropy, and splits again inside each group. Press Play to grow the tree breadth-first: each split cuts one box of the plane in two, so the probability terrain becomes a landscape of flat <b>terraces</b>.',
  params: [
    { k: 'crit', l: 'Impurity', t: 'sel', o: [['gini', 'Gini index 1 − Σ p²'], ['entropy', 'entropy −Σ p log₂ p']], def: 'gini' },
    P_DEPTH, P_LEAF, P_TEST, P_SEED, P_TER, P_ERR,
    { k: 'lab', l: 'Label the first splits', t: 'bool', def: true, g: 'disp', live: true },
  ],
  anim: 'step', rate: 0.55,
  views: () => [['ter', 'Terraces'], ['tree', 'The tree itself']],
  cap3: (p, vw) => (vw === 'tree' ? 'The tree: each box is a node, sized by its points and coloured by its class mix; the orange edge marks the newest split' : 'P(class) as terraces: inside each leaf the prediction is constant'),
  key3: (st) => (S.view.dtree || 'ter') + st.lim,
  init(p) {
    const d = clsData(p), T = cartFit(d.tr.map(XY), d.tr.map((q) => q[2]), { K: d.K, depth: p.depth, minLeaf: p.minLeaf, crit: p.crit });
    const st = { id: ++MKID, d, T, lim: 0 };
    st.fn = (x, y) => cartPred(T, [x, y], st.lim);
    st.curve = treeCurve(T, d); st.sc = clsScore(d, st.fn);
    return st;
  },
  step(st) { if (st.lim >= st.T.splits) return false; st.lim++; st.k = st.lim; st.id = ++MKID; st.sc = clsScore(st.d, st.fn); if (st.lim >= st.T.splits) return false; },
  restore(st) { st.lim = 0; },
  over(c, pl, st, p) { treeSplits(c, pl, st.T, st.d.D.dom, st.lim, { labels: p.lab }); },
  hover3: (st, p, id) => (id && id.startsWith('nd:') ? ndHover(st.T, id, st.d.D.cls) : ptHover(st, id)),
  tiles(st) { const lv = cartLeaves(st.T, st.lim); return [{ l: 'Splits', v: `${st.lim} of ${st.T.splits}`, s: 'press Step to add one' }, { l: 'Leaves', v: String(lv.length), s: 'regions with one prediction each' }, { l: 'Depth', v: String(Math.max(0, ...lv.map((n) => n.dep))), s: 'longest chain of questions' }, ...accTiles(st.sc), { l: 'Impurity left', v: f3(sum(lv.map((n) => n.imp * n.n)) / Math.max(1, st.T.nodes[0].n)), s: 'weighted mean over the leaves; root ' + f3(st.T.nodes[0].imp) }]; },
  charts(st) {
    const im = treeImp(st.T, st.lim);
    return { c1: { title: 'Accuracy as the tree grows', series: [{ name: 'training', color: SC(0), data: st.curve.map((r) => [r[0], r[1]]) }, ...(st.d.ts.length ? [{ name: 'test', color: SC(1), data: st.curve.map((r) => [r[0], r[2]]), dash: '6 4' }] : [])], xlab: 'number of splits', ylab: 'accuracy', vlines: [vl(st.lim)], y1: 1 },
      c2: { title: 'Feature importance (impurity removed)', svg: barsSVG([{ l: 'x₁', v: im[0], c: COL.blue, t: pct(im[0], 0) }, { l: 'x₂', v: im[1], c: COL.orange, t: pct(im[1], 0) }], { w: 560, pl: 60, max: 1 }) } };
  },
  notes(st) {
    const c = st.curve, best = c.reduce((a, r) => (r[2] > a[2] ? r : a), c[0]), last = c[c.length - 1];
    return `<p>The full tree has <b>${st.T.splits}</b> splits and reaches <b>${pct(last[1])}</b> on the training points.</p>` + (st.d.ts.length ? `<p>The test accuracy is best, <b>${pct(best[2])}</b>, after <b>${best[0]}</b> splits; the full tree scores ${pct(last[2])}. ${last[2] < best[2] - 0.02 ? 'The later splits fit noise: this is why trees are <b>pruned</b>, or grown with a depth limit.' : 'Here the later splits do little harm.'}</p>` : '') + '<p>Every boundary is parallel to an axis: a diagonal boundary has to be drawn as a staircase.</p>';
  },
  theory(st, p) {
    const T = st.T, r = T.nodes[0], cls = st.d.D.cls, cnt = (nd) => nd.val.map((v) => Math.round(v * nd.n));
    const imp = (nd) => (p.crit === 'entropy' ? 'H = −Σ p log₂ p' : 'G = 1 − Σ p²') + ` = ${f3(nd.imp)}`;
    const last = T.nodes.find((n) => n.ord === st.lim - 1) || (T.splits ? r : null);
    const der = [{ h: `1 · The root: all ${r.n} training points`, li: [`counts ${cnt(r).map((v, k) => `${esc(cls[k])} ${v}`).join(', ')}, so p = (${r.val.map(f3).join(', ')})`, imp(r)] }];
    if (last && last.L >= 0) {
      const L = T.nodes[last.L], R = T.nodes[last.R];
      der.push({ h: `2 · ${last === r && st.lim === 0 ? 'The first split it will make' : 'The newest split'}: ${last.f ? 'x₂' : 'x₁'} ≤ ${f3(last.t)} (depth ${last.dep})`, li: [`left: ${L.n} points (${cnt(L).join(' / ')}), ${imp(L)}`, `right: ${R.n} points (${cnt(R).join(' / ')}), ${imp(R)}`, `gain = ${f3(last.imp)} − ${L.n}/${last.n} × ${f3(L.imp)} − ${R.n}/${last.n} × ${f3(R.imp)} = <b>${f3(last.gain)}</b>`, 'every threshold between two neighbouring values of x₁ and of x₂ was tried; this one removed the most impurity'], c: themeCols().pop });
    }
    der.push({ h: '3 · Predicting', li: ['a new point follows the answers down to a leaf and gets the class mix of the training points there', `with ${st.lim} splits there are ${cartLeaves(T, st.lim).length} leaves, so the map has that many flat terraces`] });
    const lv = cartLeaves(T, st.lim);
    return {
      def: 'At each node choose the feature j and threshold t that maximise the gain Δ = I(node) − (n<sub>L</sub>/n) I(left) − (n<sub>R</sub>/n) I(right), where I is the Gini index 1 − Σ<sub>k</sub> p<sub>k</sub>² or the entropy −Σ<sub>k</sub> p<sub>k</sub> log₂ p<sub>k</sub>. Stop at the depth limit, when a node is pure or when a side would hold fewer than the smallest leaf.',
      ax: [
        ['Gains', 'every split removes impurity: Δ ≥ 0', `smallest gain ${f3(Math.min(...T.nodes.filter((n) => n.L >= 0).map((n) => n.gain), Infinity))}`, T.nodes.filter((n) => n.L >= 0).every((n) => n.gain >= 0)],
        ['Partition', 'the leaves hold every training point exactly once', `${sum(lv.map((n) => n.n))} = ${r.n}`, sum(lv.map((n) => n.n)) === r.n],
        ['Leaf size', 'no leaf is smaller than the smallest leaf allowed', `smallest leaf ${Math.min(...lv.map((n) => n.n))} ≥ ${p.minLeaf}`, Math.min(...lv.map((n) => n.n)) >= Math.min(p.minLeaf, r.n)],
        ['Monotone fit', 'training accuracy never falls by more than a hair as splits are added', st.curve.map((c) => pct(c[1], 0)).slice(0, 8).join(' → ') + (st.curve.length > 8 ? ' …' : ''), st.curve.every((c, i) => i === 0 || c[1] >= st.curve[i - 1][1] - 0.05)],
      ],
      der,
      ex: [['Mixed features and readable rules', 'Interactions: a split inside a split', 'No scaling needed: only the order of values matters'], ['Diagonal boundaries: staircases', 'Instability: move one point and the top split can change', 'Deep trees memorise noise (high variance)']],
    };
  },
  status: (st) => `${st.lim} of ${st.T.splits} splits · ${cartLeaves(st.T, st.lim).length} leaves`,
  statement: (p) => `CART, ${p.crit === 'gini' ? 'Gini' : 'entropy'}, depth ≤ ${p.depth}, leaves ≥ ${p.minLeaf}`,
});
{ /* the tree view in 3-D */
  const sc = SCN.dtree, base = sc.d3;
  sc.d3 = function (V, st, p, T0) {
    if ((S.view.dtree || 'ter') !== 'tree') return base.call(this, V, st, p, T0);
    if (!V.setKey('tree|' + st.lim + '|' + st.T.splits + st.id + isDark())) return;
    tree3(V, V.stat, st.T, st.lim);
  };
  sc.cam = () => ((S.view.dtree || 'ter') === 'tree' ? { th: -Math.PI / 2, ph: 0.12, r: 10.5, tz: 0.6 } : camPlane());
  sc.camKey = () => S.view.dtree || 'ter';
  sc.ax3 = () => ((S.view.dtree || 'ter') === 'tree' ? null : [['x₁'], ['x₂'], ['p']]);
}

/* ---------- random forests ---------- */
clsScene({
  id: 'forest', fam: 'ens', name: 'Random forest', title: 'A random forest: many different trees, one average',
  blurb: 'One deep tree is accurate on its own data and erratic on new data. <b>Bagging</b> (Breiman, 1996) grows many trees, each on a <b>bootstrap sample</b> (n points drawn with replacement), and averages their votes; a <b>random forest</b> (Breiman, 2001) also lets each split look at a random subset of the features, so the trees disagree more and their errors cancel. The points a tree never saw give an honest <b>out-of-bag</b> error for free.',
  params: [
    { k: 'T', l: 'Trees', t: 'int', min: 1, max: 200, def: 60 },
    P_DEPTH, P_LEAF,
    { k: 'mtry', l: 'Features tried at each split', t: 'sel', o: [['1', 'one, at random (random forest)'], ['2', 'both (bagging)']], def: '1' },
    { k: 'boot', l: 'Bootstrap samples', t: 'bool', def: true, h: 'Off: every tree sees all the points, so (with both features) every tree is the same.' },
    { k: 'extra', l: 'Random thresholds (extra trees)', t: 'bool', def: false, h: 'Geurts, Ernst and Wehenkel (2006): each split takes a random threshold, even more diversity.' },
    P_TEST, P_SEED, P_TER, P_ERR,
  ],
  anim: 'step', rate: 3,
  views: () => [['ter', 'Forest terrain'], ['stack', 'Single trees, stacked']],
  cap3: (p, vw) => (vw === 'stack' ? 'Eight of the trees, each as its own map, stacked; on top, the average of all the trees so far' : 'The forest’s probability: an average of terraces is a smooth slope'),
  key3: (st) => (S.view.forest || 'ter') + st.m,
  init(p) {
    const d = clsData(p), F = forestFit(d.tr, d.K, { T: p.T, depth: p.depth, minLeaf: p.minLeaf, mtry: +p.mtry, boot: p.boot, extra: p.extra, seed: p.seed + 7 });
    const st = { id: ++MKID, d, F, m: 1 };
    st.fn = (x, y) => forestProba(F, [x, y], st.m);
    /* errors as trees are added: training, test, out-of-bag */
    const acc = (Q) => { const S0 = Q.map(() => vzeros(d.K)), out = []; F.trees.forEach((T) => { Q.forEach((q, i) => { const v = cartPred(T, XY(q)); for (let k = 0; k < d.K; k++) S0[i][k] += v[k]; }); let ok = 0; Q.forEach((q, i) => { if (argmax(S0[i]) === q[2]) ok++; }); out.push(Q.length ? 1 - ok / Q.length : NaN); }); return out; };
    st.eTr = acc(d.tr); st.eTe = acc(d.ts);
    st.single = F.trees.map((T) => { let ok = 0; d.ts.forEach((q) => { if (argmax(cartPred(T, XY(q))) === q[2]) ok++; }); return d.ts.length ? ok / d.ts.length : NaN; });
    st.sc = clsScore(d, st.fn);
    return st;
  },
  step(st) { if (st.m >= st.F.trees.length) return false; st.m++; st.k = st.m; st.id = ++MKID; st.sc = clsScore(st.d, st.fn); if (st.m >= st.F.trees.length) return false; },
  restore(st) { st.m = 1; },
  tiles(st) { const n = st.m - 1; return [{ l: 'Trees', v: `${st.m} of ${st.F.trees.length}`, s: 'each on its own bootstrap sample' }, ...accTiles(st.sc), { l: 'Out-of-bag error', v: pct(st.F.hist[n]), s: 'each point judged only by trees that never saw it' }, { l: 'One tree alone', v: st.d.ts.length ? pct(st.single[0]) : '–', s: 'test accuracy of the first tree' }, { l: 'Average single tree', v: st.d.ts.length ? pct(mean(st.single.slice(0, st.m))) : '–', s: 'the forest beats it by averaging' }]; },
  charts(st) {
    const x = (a) => a.map((v, i) => [i + 1, v]);
    return { c1: { title: 'Error as trees are added', series: [{ name: 'out-of-bag', color: SC(2), data: x(st.F.hist) }, ...(st.d.ts.length ? [{ name: 'test', color: SC(1), data: x(st.eTe), dash: '6 4' }] : []), { name: 'training', color: SC(0), data: x(st.eTr) }], xlab: 'number of trees', ylab: 'error rate', vlines: [vl(st.m)], y0: 0 },
      c2: st.d.ts.length ? { title: 'Test accuracy of the individual trees, and of the forest', series: [{ name: 'tree t alone', color: SC(4), data: x(st.single), dots: true, w: 0.01 }, { name: 'forest of trees 1…t', color: SC(1), data: x(st.eTe.map((e) => 1 - e)) }], xlab: 'tree t', ylab: 'test accuracy' } : null };
  },
  notes(st) { const n = st.F.trees.length; return `<p>The first tree alone ${st.d.ts.length ? `scores ${pct(st.single[0])} on the test points; the forest of ${n} scores ${pct(1 - st.eTe[n - 1])}` : 'is jagged'}. The terraces of single trees average into a smooth slope.</p><p>Adding trees never causes overfitting by itself: the error curve flattens, it does not turn up. What helps is diversity: switch off the bootstrap with both features tried and all the trees become identical.</p>`; },
  theory(st, p) {
    const n = st.d.tr.length, P0 = (1 - 1 / Math.max(1, n)) ** n;
    const q = st.d.tr[0], votes = q ? st.F.trees.slice(0, st.m).map((T) => argmax(cartPred(T, XY(q)))) : [];
    return {
      def: 'For t = 1…T: draw a bootstrap sample of n points with replacement; grow a deep tree on it, choosing each split among m randomly chosen features. Predict with the average of the trees’ class proportions, p̂(x) = (1/T) Σ<sub>t</sub> p̂<sub>t</sub>(x). Out-of-bag error: each point is predicted by the trees whose samples missed it.',
      ax: [
        ['Bootstrap', 'a sample leaves out about (1 − 1/n)ⁿ ≈ 36.8 % of the points', `(1 − 1/${n})^${n} = ${pct(P0)}`, Math.abs(P0 - Math.exp(-1)) < 0.01],
        ['Averaging', 'the forest’s probabilities sum to 1', q ? st.fn(q[0], q[1]).map(f3).join(' + ') : '–', q ? Math.abs(sum(st.fn(q[0], q[1])) - 1) < 1e-9 : 'n/a'],
        ['Out-of-bag', 'the OOB error is close to the test error', st.d.ts.length ? `${pct(st.F.hist[st.m - 1])} vs ${pct(st.eTe[st.m - 1])}` : 'no test points', st.d.ts.length && st.m > 10 ? Math.abs(st.F.hist[st.m - 1] - st.eTe[st.m - 1]) < 0.12 : 'n/a'],
      ],
      der: [
        { h: '1 · One bootstrap sample', li: [`draw ${n} points with replacement: on average ${(n * (1 - P0)).toFixed(0)} different points, some twice or more`, `the other ${(n * P0).toFixed(0)} are out of bag for that tree`] },
        { h: '2 · One deep tree per sample', li: [`depth up to ${p.depth}, ${p.mtry === '1' ? 'one feature chosen at random at each split' : 'both features tried at each split'}${p.extra ? ', thresholds drawn at random' : ''}`, 'each tree on its own overfits: low bias, high variance'] },
        { h: '3 · The vote for training point 1', li: q ? [`x = (${f3(q[0])}, ${f3(q[1])}), class ${esc(st.d.D.cls[q[2]])}`, `the ${st.m} trees vote ${st.d.D.cls.map((c, k) => `${esc(c)} ${votes.filter((v) => v === k).length}`).join(', ')}`, `forest probability (${st.fn(q[0], q[1]).map(f3).join(', ')})`] : ['no points'] },
        { h: '4 · Why it works', li: ['averaging T predictors with variance σ² and pairwise correlation ρ leaves variance ρσ² + (1 − ρ)σ²/T', 'random features lower ρ; more trees shrink the second term'] },
      ],
      ex: [['Strong accuracy with almost no tuning', 'Tabular data with mixed features', 'An honest error estimate without a test set'], ['Smooth boundaries need many trees', 'Hundreds of trees are slow and not readable', 'Extrapolation: outside the data the prediction is flat']],
    };
  },
  status: (st) => `${st.m} trees · OOB error ${pct(st.F.hist[st.m - 1])}`,
  statement: (p) => `${p.T} trees, depth ≤ ${p.depth}, ${p.mtry === '1' ? 'random feature per split' : 'bagging'}${p.extra ? ', extra trees' : ''}`,
});
{ /* the stack of single trees */
  const sc = SCN.forest, base = sc.d3;
  sc.d3 = function (V, st, p, T0) {
    if ((S.view.forest || 'ter') !== 'stack') return base.call(this, V, st, p, T0);
    if (!V.setKey('stack|' + st.id + '|' + st.m + isDark())) return;
    const g = V.stat, w = W3(st.d.D.dom, 3.2), d = w.dom, show = st.F.trees.slice(0, Math.min(8, st.m)), N = PLAY ? 30 : 46, gap = 0.42;
    const layer = (fn, z, op) => V.surface(g, (u, v) => [w.X(d[0] + (d[1] - d[0]) * u), w.Y(d[2] + (d[3] - d[2]) * v), z], { nu: N, nv: N, colorFn: (u, v) => probC(fn(d[0] + (d[1] - d[0]) * u, d[2] + (d[3] - d[2]) * v)), opacity: op, shine: 10 });
    show.forEach((T, t) => { layer((x, y) => cartPred(T, [x, y]), t * gap, 0.9); V.label(g, 'tree ' + (t + 1), [w.hx + 0.35, -w.hy, t * gap], ink2(), { size: 0.75 }); });
    const zt = show.length * gap + 0.5; layer(st.fn, zt, 0.97);
    V.label(g, `average of ${st.m} trees`, [w.hx + 0.35, -w.hy, zt], themeCols().pop, { size: 0.9 });
    balls3(V, g, st.d.P.map((q, i) => ({ p: [w.X(q[0]), w.Y(q[1]), zt + 0.05], c: KC(q[2]), r: st.d.te[i] ? 0.028 : 0.04 })), { picks: st.d.P.map((_, i) => 'p:' + i) });
  };
  sc.cam = () => ((S.view.forest || 'ter') === 'stack' ? { th: -1.05, ph: 0.42, r: 11.5, tz: 1.6 } : camPlane());
  sc.camKey = () => S.view.forest || 'ter';
}

/* ---------- AdaBoost ---------- */
clsScene({
  id: 'adaboost', fam: 'ens', name: 'AdaBoost', title: 'AdaBoost: each new learner studies the last one’s mistakes',
  blurb: 'Can many <b>weak</b> learners, each only a little better than guessing, make a strong one? <b>AdaBoost</b> (Freund and Schapire, 1995) says yes. It trains a decision <b>stump</b> (a one-question tree), then <b>raises the weight</b> of every point the stump got wrong, so the next stump concentrates on them; the final vote weights each stump by α = ½ log((1 − ε)/ε). Watch the points swell when they are misclassified.',
  params: [
    { k: 'T', l: 'Rounds', t: 'int', min: 1, max: 300, def: 80 },
    { k: 'depth', l: 'Weak learner', t: 'sel', o: [['1', 'stump (one split)'], ['2', 'tree of depth 2'], ['3', 'tree of depth 3']], def: '1' },
    { k: 'lr', l: 'Shrinkage', t: 'num', min: 0.05, max: 1, step: 0.05, def: 1, h: 'Multiplies each α: smaller steps, more rounds, often better on new data.' },
    P_TEST, P_SEED, P_TER, P_ERR,
    { k: 'wsz', l: 'Size points by weight', t: 'bool', def: true, g: 'disp', live: true },
  ],
  anim: 'step', rate: 1.6,
  cap3: () => 'The weighted vote as terraces; ball size = the weight the next learner gives the point',
  key3: (st, p) => st.r + '|' + p.wsz,
  rad3: (st, i) => st.radOf(i, 0.03, 0.17),
  ptsO: (st, p) => (p.wsz ? { rad: (i) => st.radOf(i, 2.6, 13) } : {}),
  init(p) {
    const d = clsData(p), A = adaFit(d.tr, d.K, { T: p.T, depth: +p.depth, lr: p.lr }), st = { id: ++MKID, d, A, r: 1 };
    st.fn = (x, y) => { const v = adaScore(A, [x, y], st.r), s = sum(v); return s > 0 ? v.map((a) => a / s) : vzeros(d.K).map(() => 1 / d.K); };
    const trIdx = []; d.P.forEach((q, i) => { if (!d.te[i]) trIdx.push(i); }); st.trPos = new Map(trIdx.map((i, j) => [i, j]));
    st.radOf = (i, lo, hi) => { const j = st.trPos.get(i), R = A.rounds[Math.min(st.r, A.rounds.length) - 1]; if (j === undefined || !R) return lo * 1.3; const n = d.tr.length; return clamp(lo * 1.4 * Math.sqrt(R.wNext[j] * n), lo, hi); };
    const err = (Q) => { const out = []; const S0 = Q.map(() => vzeros(d.K)); A.rounds.forEach((R) => { Q.forEach((q, i) => { S0[i][argmax(cartPred(R.T, XY(q)))] += R.alpha; }); let ok = 0; Q.forEach((q, i) => { if (argmax(S0[i]) === q[2]) ok++; }); out.push(Q.length ? 1 - ok / Q.length : NaN); }); return out; };
    st.eTr = err(d.tr); st.eTe = err(d.ts); let b = 1; st.bound = A.rounds.map((R) => (b *= 2 * Math.sqrt(R.err * (1 - R.err))));
    st.sc = clsScore(d, st.fn);
    return st;
  },
  step(st) { if (st.r >= st.A.rounds.length) return false; st.r++; st.k = st.r; st.id = ++MKID; st.sc = clsScore(st.d, st.fn); if (st.r >= st.A.rounds.length) return false; },
  restore(st) { st.r = 1; },
  over(c, pl, st) { const R = st.A.rounds[st.r - 1]; if (R) learnerSplits(c, pl, R.T, st.d.D.dom); },
  tiles(st) { const R = st.A.rounds[st.r - 1] || {}; return [{ l: 'Round', v: `${st.r} of ${st.A.rounds.length}`, s: 'one weak learner per round' }, { l: 'Its weighted error ε', v: f3(R.err), s: 'below ½: better than guessing' }, { l: 'Its say α', v: f3(R.alpha), s: '½ log((1 − ε)/ε), doubled here as in SAMME' }, ...accTiles(st.sc), { l: 'Heaviest point', v: pct(Math.max(...(R.wNext || [0]))), s: 'of the total weight' }]; },
  charts(st) {
    const x = (a) => a.map((v, i) => [i + 1, v]);
    return { c1: { title: 'Error as rounds are added', series: [{ name: 'training', color: SC(0), data: x(st.eTr) }, ...(st.d.ts.length ? [{ name: 'test', color: SC(1), data: x(st.eTe), dash: '6 4' }] : []), ...(st.d.K === 2 ? [{ name: 'bound Π 2√(ε(1 − ε))', color: SC(3), data: x(st.bound), dash: '2 3' }] : [])], xlab: 'round', ylab: 'error rate', vlines: [vl(st.r)], y0: 0, y1: Math.min(1, Math.max(0.6, ...st.eTe.filter(Number.isFinite))) },
      c2: { title: 'Each learner’s weighted error ε', series: [{ name: 'ε of round t', color: SC(4), data: x(st.A.rounds.map((R) => R.err)), dots: true }, { name: 'guessing (½)', color: SC(9), data: [[1, 0.5], [Math.max(2, st.A.rounds.length), 0.5]], dash: '5 4' }], xlab: 'round', ylab: 'ε', y0: 0, y1: 0.6, vlines: [vl(st.r)] } };
  },
  notes(st) { const z = st.eTr.findIndex((e) => e === 0); return `<p>${z >= 0 ? `The training error reaches zero at round <b>${z + 1}</b>, and yet boosting goes on improving: it keeps widening the margins of the training points.` : 'The training error has not reached zero.'} ${st.d.ts.length ? `The test error is now ${pct(st.eTe[st.r - 1])}.` : ''}</p><p>Each stump’s error is measured with the current weights, so later stumps face harder problems and their ε creeps towards ½.</p>`; },
  theory(st, p) {
    const R = st.A.rounds[st.r - 1], n = st.d.tr.length, K = st.d.K;
    if (!R) return { def: 'No rounds yet.', der: [] };
    const wrong = R.pred.map((v, i) => v !== st.A.y[i]), nw = wrong.filter(Boolean).length, wi = wrong.indexOf(true), ri = wrong.indexOf(false), ea = Math.exp(R.alpha);
    return {
      def: 'Start with weights w<sub>i</sub> = 1/n. For t = 1…T: fit a weak learner h<sub>t</sub> to the weighted data; ε<sub>t</sub> = Σ<sub>i</sub> w<sub>i</sub> [h<sub>t</sub>(x<sub>i</sub>) ≠ y<sub>i</sub>]; α<sub>t</sub> = log((1 − ε<sub>t</sub>)/ε<sub>t</sub>) + log(K − 1); multiply the weight of each mistake by e<sup>α<sub>t</sub></sup> and renormalise. Predict the class with the largest Σ<sub>t</sub> α<sub>t</sub> [h<sub>t</sub>(x) = k].',
      ax: [
        ['Weak learner', 'ε < (K − 1)/K: better than guessing', `ε = ${f3(R.err)} < ${f3((K - 1) / K)}`, R.err < (K - 1) / K],
        ['Weights', 'the weights still sum to 1 after the update', f4(sum(R.wNext)), Math.abs(sum(R.wNext) - 1) < 1e-9],
        ['Half and half', 'after the update the mistakes carry half the weight (binary, α unshrunk)', `${f3(sum(R.wNext.filter((_, i) => wrong[i])))}`, K === 2 && p.lr === 1 ? Math.abs(sum(R.wNext.filter((_, i) => wrong[i])) - 0.5) < 1e-6 : 'n/a'],
        ['Training bound', 'training error ≤ Π 2√(ε(1 − ε)) (two classes)', K === 2 ? `${pct(st.eTr[st.r - 1])} ≤ ${pct(st.bound[st.r - 1])}` : 'more than two classes', K === 2 && p.lr === 1 ? st.eTr[st.r - 1] <= st.bound[st.r - 1] + 1e-9 : 'n/a'],
      ],
      der: [
        { h: `1 · Round ${st.r}: the learner and its error`, li: [`${R.T.nodes.filter((nd) => nd.L >= 0).map((nd) => `${nd.f ? 'x₂' : 'x₁'} ≤ ${f3(nd.t)}`).join(', then ') || 'no split possible'}`, `it gets ${nw} of ${n} training points wrong; their total weight is ε = ${f4(R.err)}`] },
        { h: '2 · Its say in the vote', li: [`α = ${p.lr !== 1 ? p.lr + ' × ' : ''}(log((1 − ${f3(R.err)})/${f3(R.err)})${K > 2 ? ` + log(${K - 1})` : ''}) = ${f4(R.alpha)}`, 'a learner with ε near ½ gets almost no say; a good one gets a large say'] },
        { h: '3 · The new weights', li: [wi >= 0 ? `a misclassified point: ${fmtN(R.w[wi], 4)} × e^${f3(R.alpha)} = ${fmtN(R.w[wi] * ea, 4)}, then ÷ total → ${fmtN(R.wNext[wi], 4)}` : 'no mistakes', ri >= 0 ? `a correct point: ${fmtN(R.w[ri], 4)} stays, then ÷ total → ${fmtN(R.wNext[ri], 4)}` : '', 'the next learner sees the reweighted data'] },
      ],
      ex: [['Turning stumps into a strong classifier', 'Clean labels', 'Feature selection for free: each stump picks one feature'], ['Label noise: a mislabelled point keeps gaining weight', 'Outliers dominate late rounds', 'Sequential: rounds cannot be trained in parallel']],
    };
  },
  status: (st) => `round ${st.r} · training error ${pct(st.eTr[st.r - 1])}`,
  statement: (p) => `AdaBoost (SAMME), ${p.depth === '1' ? 'stumps' : 'trees of depth ' + p.depth}, ${p.T} rounds${p.lr !== 1 ? ', shrinkage ' + p.lr : ''}`,
});

/* ---------- gradient boosting ---------- */
const gbTask = () => ((S.pp.gboost && S.pp.gboost.task) || 'reg');
scene({
  id: 'gboost', fam: 'ens', name: 'Gradient boosting', title: 'Gradient boosting: each small tree fits what is still wrong',
  get kinds() { return gbTask() === 'cls' ? ['pts'] : ['xy']; },
  dex: { xy: 'sine', pts: 'moons' },
  blurb: 'Fit a small tree; compute what it still gets wrong (the <b>residuals</b>); fit the next small tree to the residuals; add a fraction ν of it; repeat. Friedman (2001) saw this as <b>gradient descent in the space of functions</b>: for squared error the residuals are the negative gradient, for other losses the next tree fits the gradient of that loss. It is the method behind XGBoost, LightGBM and CatBoost, and the usual winner on tables of data.',
  params: [
    { k: 'task', l: 'Task', t: 'sel', o: [['reg', 'regression on (x, y) pairs'], ['cls', 'classification of points (two classes)']], def: 'reg', ed: true, rebuild: true },
    { k: 'T', l: 'Rounds', t: 'int', min: 1, max: 400, def: 120 },
    { k: 'lr', l: 'Learning rate ν', t: 'num', min: 0.01, max: 1, log: true, def: 0.15, h: 'The fraction of each new tree that is added. Small ν needs more rounds and usually generalises better.' },
    { k: 'depth', l: 'Depth of each tree', t: 'int', min: 1, max: 6, def: 2 },
    { k: 'minLeaf', l: 'Smallest leaf', t: 'int', min: 1, max: 20, def: 2 },
    Object.assign({}, P_TEST, { def: 0.25 }), P_SEED,
    { k: 'res', l: 'Show residuals', t: 'bool', def: true, g: 'disp', live: true, vis: (p) => p.task !== 'cls' },
    Object.assign({}, P_TER, { vis: (p) => p.task === 'cls' }), Object.assign({}, P_ERR, { vis: (p) => p.task === 'cls' }),
  ],
  anim: 'step', rate: 4,
  ax3: (p) => (p.task === 'cls' ? [['x₁'], ['x₂'], ['p']] : [['x'], ['round', 'boosting round'], ['y']]),
  cam: (p) => (p.task === 'cls' ? camPlane() : { th: -0.62, ph: 0.36, r: 10.5, tz: 0.2 }), camKey: (p) => p.task,
  hint: 'Click in the map to add a point (Shift-click removes one) · drag the 3-D view to turn it · Ctrl+scroll zooms',
  init(p) {
    const st = { id: ++MKID, r: 1 };
    if (p.task === 'cls') {
      const D = pb('pts'), P2 = D.P.filter((q) => q[2] < 2), d = Object.assign(clsData(p), {}); d.P = P2; d.K = 2;
      const te = p.test > 0 ? splitIdx(P2.length, p.test, p.seed) : P2.map(() => false); d.te = te; d.tr = P2.filter((_, i) => !te[i]); d.ts = P2.filter((_, i) => te[i]);
      const B = gbFit(d.tr.map(XY), d.tr.map((q) => q[2]), { task: 'cls', lr: p.lr, T: p.T, depth: p.depth, minLeaf: p.minLeaf });
      Object.assign(st, { d, B, cls: true });
      st.fn = (x, y) => { const s = sigm(gbF(B, [x, y], st.r)); return [1 - s, s]; };
      st.lossTe = range(B.trees.length).map((r) => mean(d.ts.map((q) => { const s = sigm(gbF(B, XY(q), r + 1)); return -Math.log(Math.max(1e-12, q[2] ? s : 1 - s)); })));
      st.sc = clsScore(d, st.fn);
    } else {
      const D = pb('xy'), te = p.test > 0 ? splitIdx(D.P.length, p.test, p.seed) : D.P.map(() => false), tr = D.P.filter((_, i) => !te[i]), ts = D.P.filter((_, i) => te[i]);
      const B = gbFit(tr.map((q) => [q[0]]), tr.map((q) => q[1]), { lr: p.lr, T: p.T, depth: p.depth, minLeaf: p.minLeaf });
      Object.assign(st, { D, te, tr, ts, B, cls: false });
      st.f = (x, r = st.r) => gbF(B, [x], r);
      st.lossTe = range(B.trees.length).map((r) => (ts.length ? mean(ts.map((q) => (q[1] - gbF(B, [q[0]], r + 1)) ** 2)) : NaN));
    }
    return st;
  },
  restore(st) { st.r = 1; },
  step(st) { if (st.r >= st.B.trees.length) return false; st.r++; st.k = st.r; st.id = ++MKID; if (st.cls) st.sc = clsScore(st.d, st.fn); if (st.r >= st.B.trees.length) return false; },
  layout: (p) => (p.task === 'cls' ? {
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'The boosted probability σ(F(x)) as a terrain', map: 'Decision regions after the rounds so far; the newest tree’s splits dashed' },
    map: { dom: () => domObj(pb('pts').dom), labels: ['x₁', 'x₂'], click: ptsClick, read: (st, p, x, y) => probRead(st.fn, st.d.D.cls.slice(0, 2))(x, y),
      draw: (c, pl, st, p) => { clsPaint(c, pl, st.id + '|' + liveKey(st), st.fn, 2); const R = st.B.trees[st.r - 1]; if (R) learnerSplits(c, pl, R.T, st.d.D.dom); clsPts(c, pl, st, p); } },
  } : {
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'The fit after each round, as a waterfall: round 1 at the front, the current round at the back; stems are residuals', map: 'The data, the fit so far (ink), and the newest tree ν·h(x) fitted to the residuals (orange)' },
    map: { dom: () => xyDom(pb('xy')), equal: false, labels: ['x', 'y'], click: xyClick, read: (st, p, x) => `x = ${f3(x)} → F(x) = ${f3(st.f(x))}`,
      draw: (c, pl, st, p) => {
        const T0 = themeCols(), D = st.D;
        if (D.f) { try { const g = compileReal(D.f, ['x']); fnLine(c, pl, (x) => g(x), T0.ink3, 1.4, [4, 4]); } catch (e) { /* no truth */ } }
        if (p.res) st.tr.forEach((q) => pl.seg(c, q[0], q[1], q[0], st.f(q[0]), T0.ink3, 1, [2, 3]));
        const B = st.B, R = B.trees[st.r - 1], base = (x) => st.f(x, st.r - 1);
        if (R && st.r > 1) fnLine(c, pl, (x) => base(x) + B.nu * cartPred(R.T, [x]), T0.pop, 1.6, [6, 4], 400);
        fnLine(c, pl, (x) => st.f(x), T0.ink, 2.6, null, 500);
        if (R) fnLine(c, pl, (x) => (pl.dom.y0 + pl.dom.y1) / 2 + (B.nu * cartPred(R.T, [x])) * 3, T0.pop, 1.6, null, 400);
        drawPts(c, pl, D.P.map((q, i) => [q[0], q[1], st.te[i] ? 1 : 0]), { hollow: (i) => st.te[i], col: () => COL.blue });
        pl.text(c, pl.dom.x0 + 0.02 * (pl.dom.x1 - pl.dom.x0), (pl.dom.y0 + pl.dom.y1) / 2, 'newest tree × 3', { col: T0.pop, font: '11px Archivo, Arial, sans-serif', dy: -8 });
      } },
  }),
  d3(V, st, p) {
    if (!V.setKey(mkey(st) + p.task + p.res + p.ter + p.err + isDark())) return;
    const g = V.stat;
    if (st.cls) { const w = W3(st.d.D.dom); floor3(V, g, w, { z: -0.06 }); const T = clsTerrain(V, g, w, st.fn, 2, p.ter); clsBalls(V, g, w, st, T.hOf, { err: p.err }); return; }
    const D = st.D, dm = xyDom(D), sx = 4 / (dm.x1 - dm.x0), sz = 2.4 / (dm.y1 - dm.y0), X = (x) => (x - (dm.x0 + dm.x1) / 2) * sx, Z = (y) => (y - dm.y0) * sz;
    const show = [...new Set([1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, st.r].filter((r) => r <= st.r))], gap = Math.min(0.5, 4.2 / Math.max(1, show.length)), Y = (k) => -2.1 + k * gap;
    V.box(g, [0, Y(show.length - 1) / 2 - 1.05, -0.02], [4.4, show.length * gap + 0.4, 0.02], baseHex(), { opacity: 0.5 });
    const xs = range(161).map((i) => dm.x0 + ((dm.x1 - dm.x0) * i) / 160);
    show.forEach((r, k) => {
      const last = r === st.r, dv = DIVR(0.15 + 0.7 * (k / Math.max(1, show.length - 1))), col = last ? hexN(themeCols().pop) : (Math.round(dv[0]) << 16) | (Math.round(dv[1]) << 8) | Math.round(dv[2]);
      V.curve(g, xs.map((x) => [X(x), Y(k), Z(st.f(x, r))]), col, { r: last ? 0.028 : 0.014, opacity: last ? 1 : 0.85 });
      V.label(g, 'round ' + r, [X(dm.x1) + 0.35, Y(k), Z(st.f(dm.x1, r))], last ? themeCols().pop : ink2(), { size: 0.72 });
    });
    const yk = Y(show.length - 1);
    balls3(V, g, st.tr.map((q) => ({ p: [X(q[0]), yk, Z(q[1])], c: COL.blue, r: 0.05 })).concat(st.ts.map((q) => ({ p: [X(q[0]), yk, Z(q[1])], c: '#9ab8e6', r: 0.035 }))));
    if (p.res) { const E = []; st.tr.forEach((q) => E.push(X(q[0]), yk, Z(q[1]), X(q[0]), yk, Z(st.f(q[0])))); V.segs(g, E, ink2Hex(), 0.6); }
  },
  legend: (st, p) => (st.cls ? clsLegendP(st) : lineSw(inkC(), 'F(x): the fit so far') + lineSw(themeCols().pop, 'the newest tree ν·h(x), × 3 for visibility') + (st.D.f ? lineSw(ink3(), 'the true function', true) : '') + swatches([[COL.blue, 'training points'], ['#9ab8e6', 'held out']])),
  hover3: (st, p, id) => (st.cls ? ptHover(st, id) : ''),
  tiles(st, p) {
    const B = st.B, L = B.hist[st.r - 1];
    if (st.cls) return [{ l: 'Round', v: `${st.r} of ${B.trees.length}`, s: `ν = ${p.lr}, depth ${p.depth}` }, { l: 'Training log-loss', v: f4(L), s: 'mean −log p(true class)' }, { l: 'Test log-loss', v: f4(st.lossTe[st.r - 1]), s: 'on held-out points' }, ...accTiles(st.sc)];
    return [{ l: 'Round', v: `${st.r} of ${B.trees.length}`, s: `ν = ${p.lr}, depth ${p.depth}` }, { l: 'Training MSE', v: f4(L), s: 'mean squared residual' }, { l: 'Test MSE', v: f4(st.lossTe[st.r - 1]), s: st.ts.length + ' held-out points' }, { l: 'Starting value F₀', v: f3(B.F0), s: 'the mean of y' }, { l: 'Largest residual', v: f3(Math.max(0, ...st.tr.map((q) => Math.abs(q[1] - st.f(q[0]))))), s: 'what the next tree will chase' }];
  },
  charts(st) {
    const B = st.B, x = (a) => a.map((v, i) => [i + 1, v]), te = st.lossTe.filter(Number.isFinite), best = te.length ? st.lossTe.indexOf(Math.min(...te)) + 1 : 0;
    return { c1: { title: st.cls ? 'Log-loss as rounds are added' : 'Squared error as rounds are added', series: [{ name: 'training', color: SC(0), data: x(B.hist) }, ...(te.length ? [{ name: 'test', color: SC(1), data: x(st.lossTe), dash: '6 4' }] : [])], xlab: 'round', ylab: st.cls ? 'log-loss' : 'mean squared error', vlines: [vl(st.r), ...(best ? [vl(best, COL.ok)] : [])], y0: 0, ylog: false },
      c2: st.cls ? null : { title: 'Residuals now, against x', series: [{ name: 'residual y − F(x)', color: SC(4), data: st.tr.map((q) => [q[0], q[1] - st.f(q[0])]).sort((a, b) => a[0] - b[0]), dots: true, w: 0.01 }, { name: 'zero', color: SC(9), data: [[st.D.lo, 0], [st.D.hi, 0]], dash: '4 4' }], xlab: 'x', ylab: 'residual' } };
  },
  notes(st) { const te = st.lossTe.filter(Number.isFinite), best = te.length ? st.lossTe.indexOf(Math.min(...te)) + 1 : 0; return `<p>The training loss falls at every round and would reach zero eventually. ${best ? `The test loss is lowest at round <b>${best}</b>${best < st.B.trees.length * 0.8 ? '; after that the trees start fitting noise, which is why boosting is stopped early (or ν made smaller).' : '.'}` : ''}</p><p>Each tree on its own is crude (depth ${st.B.trees[0] ? Math.max(...st.B.trees[0].T.nodes.map((n) => n.dep)) : 0}); the sum of many crude, shrunken trees is smooth.</p>`; },
  theory(st, p) {
    const B = st.B, R = B.trees[st.r - 1]; if (!R || !(st.cls ? st.d.tr.length : st.tr.length)) return { def: 'Add some training points.', der: [] };
    const xi = st.cls ? XY(st.d.tr[0]) : [st.tr[0][0]], yi = st.cls ? st.d.tr[0][2] : st.tr[0][1], Fp = gbF(B, xi, st.r - 1), h = cartPred(R.T, xi);
    return {
      def: st.cls ? 'F₀ = log(p̄/(1 − p̄)). Round m: residuals r<sub>i</sub> = y<sub>i</sub> − σ(F<sub>m−1</sub>(x<sub>i</sub>)) (the negative gradient of the log-loss); fit a regression tree to them; set each leaf to the Newton step Σr<sub>i</sub>/Σp<sub>i</sub>(1 − p<sub>i</sub>); F<sub>m</sub> = F<sub>m−1</sub> + ν h<sub>m</sub>.' : 'F₀ = ȳ. Round m: residuals r<sub>i</sub> = y<sub>i</sub> − F<sub>m−1</sub>(x<sub>i</sub>) = −∂L/∂F for L = ½(y − F)²; fit a small regression tree h<sub>m</sub> to the residuals; F<sub>m</sub>(x) = F<sub>m−1</sub>(x) + ν h<sub>m</sub>(x).',
      ax: [
        ['Descent', 'the training loss never rises from one round to the next', `${f4(B.hist[Math.max(0, st.r - 2)])} → ${f4(B.hist[st.r - 1])}`, B.hist.every((v, k) => k === 0 || v <= B.hist[k - 1] + 1e-9)],
        ['Sum of trees', 'F(x) = F₀ + ν Σ h<sub>m</sub>(x) at the first training point', `${f4(B.F0)} + ${f4(Fp - B.F0 + B.nu * h)} = ${f4(gbF(B, xi, st.r))}`, Math.abs(B.F0 + (Fp - B.F0) + B.nu * h - gbF(B, xi, st.r)) < 1e-9],
        ['Mean residual', st.cls ? 'the first residuals average zero' : 'after the first tree, residuals still average about zero', f4(mean(R.r)), Math.abs(mean(R.r)) < 0.05],
      ],
      der: [
        { h: `1 · Round ${st.r}: one training point`, li: [`x = ${xi.map(f3).join(', ')}, y = ${st.cls ? yi : f3(yi)}`, `F after ${st.r - 1} rounds = ${f4(Fp)}${st.cls ? `, p = σ(F) = ${f4(sigm(Fp))}` : ''}`, `residual r = ${st.cls ? `${yi} − ${f4(sigm(Fp))}` : `${f3(yi)} − ${f4(Fp)}`} = ${f4(st.cls ? yi - sigm(Fp) : yi - Fp)}`] },
        { h: '2 · The new tree', li: [`fitted to the ${R.r.length} residuals: ${R.T.nodes.filter((n) => n.L >= 0).length} splits, ${cartLeaves(R.T).length} leaves`, `it predicts h(x) = ${f4(h)} for this point`, `F ← ${f4(Fp)} + ${p.lr} × ${f4(h)} = ${f4(Fp + B.nu * h)}`] },
        { h: '3 · Why only a fraction ν', li: ['adding the whole tree would fit this round’s residuals at once and overshoot on noise', 'small steps along the gradient, many rounds: shrinkage is regularisation'] },
      ],
      ex: [['Tables of mixed numeric data (the usual winner)', 'Any differentiable loss: squared, absolute, log, ranking', 'Feature importance and partial-dependence plots'], ['Too many rounds or too large ν: overfits', 'Many hyperparameters to tune together', 'Sequential training; extrapolates flatly']],
    };
  },
  status: (st) => `round ${st.r} · training loss ${f4(st.B.hist[st.r - 1])}`,
  statement: (p) => `${p.task === 'cls' ? 'log-loss' : 'squared error'}, ${p.T} trees of depth ${p.depth}, ν = ${p.lr}`,
});

addCases(
  { id: 'tree-grow', sid: 'dtree', pb: { pts: 'moons-noisy' }, p: { depth: 8, minLeaf: 1, test: 0.3 }, play: true, speed: 40, xp: true, title: 'A tree grows, one question at a time', note: 'Each step adds one split, in breadth-first order; the newest is orange. The terraces in 3-D are the leaves. Watch the accuracy chart: after three splits the tree already gets 92 per cent of the held-out points right. The next twelve splits push training accuracy from 94 to 100 per cent by carving out single stray points, while held-out accuracy stays at about 92 per cent: the extra questions memorise noise.' },
  { id: 'tree-view', sid: 'dtree', pb: { pts: 'blobs3' }, p: { depth: 4, minLeaf: 3, test: 0.3 }, view: 'tree', end: true, title: 'The tree itself', note: 'The same model drawn as a tree: each box is a node, sized by its points and coloured by its mix of classes. Hover a node to read its counts, impurity and the gain of its split.' },
  { id: 'tree-xor', sid: 'dtree', pb: { pts: 'xor' }, p: { depth: 2, minLeaf: 2, test: 0.3 }, play: true, title: 'XOR: the first split looks useless', note: 'On XOR no single split helps much: the first cut leaves both halves mixed. Only the second level reveals the pattern. Greedy, one-step-ahead splitting can miss structure that needs two questions.' },
  { id: 'tree-diag', sid: 'dtree', pb: { pts: 'linear' }, p: { depth: 10, minLeaf: 1, test: 0.3 }, end: true, title: 'A diagonal boundary becomes a staircase', note: 'The classes are separated by a slanted line, but a tree can only cut parallel to the axes, so it builds a staircase and needs many splits to do what logistic regression does with one line.' },
  { id: 'rf-grow', sid: 'forest', pb: { pts: 'moons' }, p: { T: 80, depth: 10, test: 0.3 }, play: true, xp: true, title: 'A forest smooths what single trees cannot', note: 'Press Play to add trees one by one. Each tree alone is jagged and overfits; the average turns their terraces into a smooth slope and the test error drops, then levels off. It never turns back up: more trees do not overfit.' },
  { id: 'rf-stack', sid: 'forest', pb: { pts: 'circles' }, p: { T: 40, depth: 8, test: 0.3 }, view: 'stack', play: true, xp: true, title: 'Eight different trees and their average', note: 'Each layer is one tree grown on its own bootstrap sample: they disagree in detail because each saw different points. The top layer is the forest: the disagreements average out and the ring emerges.' },
  { id: 'rf-bag', sid: 'forest', pb: { pts: 'moons' }, p: { T: 40, depth: 10, mtry: '2', boot: false, test: 0.3 }, end: true, title: 'No randomness: forty copies of one tree', note: 'Without bootstrap samples and with both features tried at each split, every tree is identical and averaging changes nothing. Switch the bootstrap back on to see diversity appear.' },
  { id: 'ada-stumps', sid: 'adaboost', pb: { pts: 'circles' }, p: { T: 120, depth: '1', test: 0.3 }, play: true, speed: 42, xp: true, title: 'AdaBoost: stumps learn a circle', note: 'Each round adds one stump (orange dashed line) and enlarges the points it got wrong, so the next stump has to deal with them. A single stump can only cut the plane in two, yet the weighted vote of many builds a closed region around the inner class.' },
  { id: 'ada-noise', sid: 'adaboost', pb: { pts: 'overlap' }, p: { T: 200, depth: '2', test: 0.3 }, end: true, title: 'Label noise: the weights pile up on a few points', note: 'Where the classes overlap, some points can never be classified right, and their weights grow every round until a handful dominate. The training error keeps falling while the test error does not: AdaBoost is sensitive to noisy labels.' },
  { id: 'gb-sine', sid: 'gboost', pb: { xy: 'sine' }, p: { task: 'reg', T: 150, lr: 0.15, depth: 2, test: 0.25 }, play: true, xp: true, title: 'Gradient boosting fits the residuals, round after round', note: 'The orange curve at the bottom is the newest small tree, fitted to what the model still gets wrong. Added with ν = 0.15, it nudges the fit (ink). The 3-D waterfall shows the fit after rounds 1, 2, 3, 5, 8, 13, …: a step function slowly becoming a sine wave.' },
  { id: 'gb-overfit', sid: 'gboost', pb: { xy: 'sine' }, p: { task: 'reg', T: 400, lr: 0.8, depth: 3, test: 0.3 }, end: true, title: 'Too fast, too long: boosting overfits', note: 'With ν = 0.8 and deeper trees the training error falls to almost nothing in a few rounds, and the test error turns up: the fit threads every noisy point. Lower ν to 0.05 and compare where the test curve bottoms out.' },
  { id: 'gb-cls', sid: 'gboost', pb: { pts: 'moons' }, p: { task: 'cls', T: 200, lr: 0.2, depth: 2, test: 0.3 }, play: true, title: 'Boosting for classification: the log-loss', note: 'For two classes the model is F(x) and the probability σ(F(x)); each tree fits the residuals y − p, the negative gradient of the log-loss. The terrain rises round by round from a flat start.' },
);
