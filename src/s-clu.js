/* =====================================================================
   Clustering: k-means, hierarchical clustering, DBSCAN and Gaussian
   mixtures fitted by EM. The class of each point is ignored while
   clustering; it is used only to score the result (adjusted Rand index)
   ===================================================================== */
const NOISE = () => (isDark() ? '#7d8796' : '#9aa19c');
const CC = (j) => (j < 0 ? NOISE() : KC(j));
function cluScene(o) {
  const base = {
    fam: 'clu', kind: 'pts', dex: { pts: 'blobs3' },
    ax3: () => [['x₁'], ['x₂'], o.zName ? [o.zName[0], o.zName[1]] : ['z']], cam: () => camPlane(), camKey: () => 'plane',
    hint: 'Click in the map to add a point (Shift-click removes one) · the colours are clusters, not classes · drag the 3-D view to turn it',
    hover3: (st, p, id) => { if (!id || !id.startsWith('p:')) return ''; const i = +id.slice(2), q = st.X[i]; return q ? `point ${i + 1}: (${f3(q[0])}, ${f3(q[1])}) · ${st.lab && st.lab[i] >= 0 ? `cluster ${st.lab[i] + 1}` : st.lab ? 'noise' : ''} · true group ${esc(pb('pts').cls[pb('pts').P[i][2]])}` : ''; },
    layout: (p) => ({
      panes: ['3d', 'map'], cls: 'c2', caps: { v3: o.cap3 ? o.cap3(p) : '', map: o.capMap ? o.capMap(p) : 'Each colour is a cluster found without looking at the classes' },
      map: { dom: () => domObj(pb('pts').dom), labels: ['x₁', 'x₂'], click: ptsClick, read: o.read || null, draw: (c, pl, st, p2) => o.draw2(c, pl, st, p2) },
    }),
    d3(V, st, p) {
      if (!V.setKey(mkey(st) + (o.key3 ? o.key3(st, p) : '') + isDark())) return;
      const w = W3(pb('pts').dom), g = V.stat; floor3(V, g, w, { z: -0.02 }); o.d3(V, g, w, st, p);
    },
  };
  return scene(Object.assign(base, o, { d3: base.d3, layout: base.layout }));
}
const cluX = () => pb('pts').P.map(XY), cluY = () => pb('pts').P.map((q) => q[2]);
const ariTile = (lab) => { const y = cluY(); return { l: 'Agreement with the classes', v: y.length ? f3(ari(lab, y)) : '–', s: 'adjusted Rand index: 1 = the same groups, 0 = chance' }; };
const cluLegend = (k, noise) => swatches(range(Math.min(k, 6)).map((j) => [KC(j), 'cluster ' + (j + 1)])) + (k > 6 ? `<span>… ${k - 6} more</span>` : '') + (noise ? swatches([[NOISE(), 'noise']]) : '');

/* ---------- k-means ---------- */
cluScene({
  id: 'kmeans', name: 'k-means', title: 'k-means: move each centre to the middle of its points',
  blurb: 'Choose k centres. <b>Assign</b> every point to its nearest centre; <b>move</b> every centre to the mean of its points; repeat until nothing changes (Lloyd, 1957; MacQueen, 1967). Each half-step lowers the total squared distance J, so it always stops, but at a local minimum that depends on the start: <b>k-means++</b> (Arthur and Vassilvitskii, 2007) picks starting centres far apart. The 3-D view is the landscape k-means flattens: the height is each spot’s squared distance to its nearest centre.',
  dex: { pts: 'blobs4' },
  params: [
    { k: 'k', l: 'Clusters k', t: 'int', min: 1, max: 10, def: 4 },
    { k: 'init', l: 'Starting centres', t: 'sel', o: [['pp', 'k-means++ (spread out)'], ['random', 'random data points'], ['bad', 'bunched in one corner']], def: 'pp' },
    { k: 'seed', l: 'Random start', t: 'int', min: 1, max: 99, def: 1 },
    { k: 'vor', l: 'Shade the regions', t: 'bool', def: true, g: 'disp', live: true },
  ],
  anim: 'step', rate: 1.4, zName: ['d²', 'squared distance to the nearest centre'],
  cap3: () => 'Height = squared distance to the nearest centre; k-means lowers the average height of the points. Columns are the centres, lines their paths',
  capMap: () => 'Points coloured by their nearest centre; squares are the centres, lines their paths so far',
  init(p) {
    const X = cluX(), k = Math.max(1, Math.min(p.k, X.length || 1)), C = X.length ? kmInit(X, k, p.init, p.seed) : [];
    const st = { id: ++MKID, X, C, A: X.length ? kmAssign(X, C) : [], phase: 'move', trail: C.map((c) => [c.slice()]), it: 0, J: [], done: false };
    st.lab = st.A; st.J.push([0, X.length ? kmInertia(X, st.A, C) : 0]);
    st.elbow = range(10).map((j) => { const kk = j + 1; if (kk > X.length) return [kk, NaN, NaN]; const r = kmeans(X, kk, { seed: p.seed }); return [kk, r.J, kk > 1 ? silhouette(X, r.A).mean : NaN]; });
    return st;
  },
  step(st) {
    if (!st.X.length) return false;
    let moved = true;
    if (st.phase === 'move') { const C2 = kmUpdate(st.X, st.A, st.C); moved = C2.some((c, j) => d2(c, st.C[j]) > 1e-18); st.C = C2; st.C.forEach((c, j) => st.trail[j].push(c.slice())); st.phase = 'assign'; st.it++; st.last = 'move'; }
    else { const A2 = kmAssign(st.X, st.C); st.changed = A2.filter((a, i) => a !== st.A[i]).length; st.A = A2; st.lab = A2; st.phase = 'move'; st.last = 'assign'; }
    st.J.push([st.J.length / 2, kmInertia(st.X, st.A, st.C)]); st.k++; st.id = ++MKID;
    if ((st.last === 'assign' && st.changed === 0) || (st.last === 'move' && !moved && st.it > 1)) return false;
  },
  read: (st, p, x, y) => { if (!st.C.length) return ''; const d = st.C.map((c) => d2([x, y], c)), j = argmin(d); return `(${f3(x)}, ${f3(y)}) → nearest centre ${j + 1}, d² = ${f3(d[j])}`; },
  draw2(c, pl, st, p) {
    if (p.vor && st.C.length) { const dk = isDark(), K = st.C.length; const bg = dk ? [33, 41, 53] : [250, 251, 246], al = dk ? 0.2 : 0.15; void K; pl.raster('vor', st.id + '|' + dk, (x, y, out) => { const h = KRGB[argmin(st.C.map((cc) => d2([x, y], cc))) % KRGB.length]; for (let t = 0; t < 3; t++) out[t] = bg[t] + (h[t] - bg[t]) * al; }, 3); }
    st.trail.forEach((t, j) => pl.line(c, t, KC(j), 1.8, [4, 3]));
    drawPts(c, pl, st.X.map((x, i) => [x[0], x[1], st.A[i]]), {});
    st.C.forEach((cc, j) => { const X = pl.sx(cc[0]), Y = pl.sy(cc[1]); c.fillStyle = KC(j); c.strokeStyle = themeCols().ink; c.lineWidth = 2.2; c.beginPath(); c.rect(X - 8, Y - 8, 16, 16); c.fill(); c.stroke(); pl.text(c, cc[0], cc[1], String(j + 1), { col: '#fff', font: '700 11px Archivo, sans-serif', align: 'center', halo: false }); });
  },
  d3(V, g, w, st) {
    if (!st.C.length) return;
    const d = w.dom, D = (x, y) => Math.min(...st.C.map((c) => d2([x, y], c))), J = (x, y) => argmin(st.C.map((c) => d2([x, y], c)));
    let m = 1e-9; for (const x of st.X) m = Math.max(m, D(x[0], x[1])); const s = 1.35 / m, Z = (v) => Math.min(1.8, v * s);
    terrain3(V, g, w, (x, y) => { const j = J(x, y), c = c3(hexRGB(KC(j))); const t = isDark() ? 0.55 : 0.5; return [Z(D(x, y)), c[0] * t + (1 - t) * (isDark() ? 0.16 : 0.96), c[1] * t + (1 - t) * (isDark() ? 0.19 : 0.97), c[2] * t + (1 - t) * (isDark() ? 0.24 : 0.94)]; }, { opacity: 0.86, n: PLAY ? 50 : 80 });
    balls3(V, g, st.X.map((x, i) => ({ p: [w.X(x[0]), w.Y(x[1]), Z(D(x[0], x[1])) + 0.04], c: KC(st.A[i]), r: 0.05 })), { picks: st.X.map((_, i) => 'p:' + i) });
    st.C.forEach((c, j) => { V.cyl(g, [w.X(c[0]), w.Y(c[1]), 0], [w.X(c[0]), w.Y(c[1]), 0.9], 0.05, hexN(KC(j))); V.box(g, [w.X(c[0]), w.Y(c[1]), 0.95], [0.16, 0.16, 0.16], hexN(KC(j)), { edges: inkHex() }); V.curve(g, st.trail[j].map((q) => [w.X(q[0]), w.Y(q[1]), 0.02]), hexN(KC(j)), { r: 0.014 }); });
  },
  legend: (st) => cluLegend(st.C.length) + '<span>■ centre</span>',
  tiles(st, p) { const J = st.J[st.J.length - 1][1]; return [{ l: 'Iteration', v: String(st.it), s: st.last ? (st.last === 'assign' ? `assigned: ${st.changed} points changed centre` : 'centres moved to the means') : 'centres placed' }, { l: 'Total squared distance J', v: f3(J), s: 'within-cluster sum of squares' }, { l: 'Clusters', v: String(st.C.length), s: 'sizes ' + range(st.C.length).map((j) => st.A.filter((a) => a === j).length).join(', ') }, ariTile(st.A), { l: 'Silhouette', v: st.C.length > 1 && st.X.length > 2 ? f3(silhouette(st.X, st.A).mean) : '–', s: '−1 … 1, higher = tighter, better separated' }]; },
  charts(st, p) {
    return { c1: { title: 'J falls at every half-step', series: [{ name: 'J', color: SC(0), data: st.J, marks: true }], xlab: 'iteration', ylab: 'sum of squared distances', y0: 0 },
      c2: { title: 'Choosing k: the elbow and the silhouette', series: [{ name: 'J (scaled to its value at k = 1)', color: SC(0), data: st.elbow.map((e) => [e[0], e[1] / (st.elbow[0][1] || 1)]), marks: true }, { name: 'mean silhouette', color: SC(2), data: st.elbow.filter((e) => Number.isFinite(e[2])).map((e) => [e[0], e[2]]), marks: true }], xlab: 'k', ylab: 'J / J₁ · silhouette', vlines: [{ x: p.k, color: themeCols().pop }], y0: 0, y1: 1 } };
  },
  notes(st, p) { const best = st.elbow.filter((e) => Number.isFinite(e[2])).reduce((a, e) => (e[2] > a[2] ? e : a), [0, 0, -2]); return `<p>${st.done ? 'Converged' : 'Iterating'}: J = ${f3(st.J[st.J.length - 1][1])}. The silhouette is highest at <b>k = ${best[0]}</b>${best[0] === p.k ? ', the k on screen' : ''}.</p><p>k-means draws straight boundaries halfway between centres (a Voronoi diagram), so it prefers round clusters of similar size. On the moons or a ring it cuts the shapes in pieces.${p.init === 'bad' ? ' With the centres bunched in a corner, watch how long they take to spread, and where they end up.' : ''}</p>`; },
  theory(st, p) {
    const X = st.X; if (!X.length) return { def: '', der: [] };
    const x = X[0], d = st.C.map((c) => d2(x, c)), j = argmin(d), mem = X.filter((_, i) => st.A[i] === j), Js = st.J.map((e) => e[1]);
    return {
      def: 'Minimise J = Σ<sub>i</sub> ‖x<sub>i</sub> − μ<sub>c(i)</sub>‖². Assignment step: c(i) = argmin<sub>j</sub> ‖x<sub>i</sub> − μ<sub>j</sub>‖² (J cannot rise). Update step: μ<sub>j</sub> = mean of the points assigned to j (the point that minimises their squared distances, so J cannot rise). Stop when no assignment changes.',
      ax: [
        ['Monotone', 'J never increases', Js.slice(-4).map(f3).join(' → '), Js.every((v, i) => i === 0 || v <= Js[i - 1] + 1e-9)],
        ['Centres are means', 'each centre is the mean of its points (after an update)', mem.length ? `centre ${j + 1} = (${f3(st.C[j][0])}, ${f3(st.C[j][1])}), mean = (${f3(mean(mem.map((q) => q[0])))}, ${f3(mean(mem.map((q) => q[1])))})` : 'empty cluster', st.phase === 'assign' && mem.length ? d2(st.C[j], [mean(mem.map((q) => q[0])), mean(mem.map((q) => q[1]))]) < 1e-12 : 'after an update'],
        ['Nearest centre', 'every point is assigned to its nearest centre (after an assignment)', `point 1: distances² ${d.map(f2).join(', ')}`, st.phase === 'move' ? st.A[0] === j : 'after an assignment'],
      ],
      der: [
        { h: `1 · Assign point 1 = (${f3(x[0])}, ${f3(x[1])})`, li: [st.C.map((c, k) => `‖x − μ${k + 1}‖² = ${f3(d[k])}`).join('; '), `nearest: centre ${j + 1}`] },
        { h: `2 · Move centre ${j + 1}`, li: [`its ${mem.length} points have mean (${mem.length ? f3(mean(mem.map((q) => q[0]))) : '–'}, ${mem.length ? f3(mean(mem.map((q) => q[1]))) : '–'})`, 'the centre jumps there; the boundaries (halfway lines between centres) follow'] },
        { h: '3 · Stopping', li: ['there are finitely many ways to assign the points and J falls at every change, so the loop must stop', 'but only at a local minimum: rerun with other starts and keep the best J'] },
      ],
      ex: [['Round, similar-sized, well-separated clusters', 'Large data: each iteration is cheap', 'Compression (vector quantisation)'], ['Elongated or curved clusters (moons, rings)', 'Clusters of very different sizes or densities', 'Outliers drag centres; k must be chosen']],
    };
  },
  status: (st) => `iteration ${st.it} · J = ${f3(st.J[st.J.length - 1][1])}`,
  statement: (p) => `k-means, k = ${p.k}, ${p.init === 'pp' ? 'k-means++' : p.init} start`,
});

/* ---------- hierarchical clustering ---------- */
const LINKS = [['single', 'single: the closest pair'], ['complete', 'complete: the farthest pair'], ['average', 'average of all pairs'], ['ward', 'Ward: least growth in variance']];
function dendroSVG(merges, n, m, lab, o = {}) {
  const W = o.w || 560, H = o.h || 250, pl = 46, pb = 18, pt = 12, ih = H - pt - pb, iw = W - pl - 10;
  const kids = {}; merges.forEach((g) => (kids[g.id] = [g.a, g.b])); const order = [], walk = (id) => { if (id < n) order.push(id); else { walk(kids[id][0]); walk(kids[id][1]); } };
  if (merges.length) walk(merges[merges.length - 1].id); else order.push(...range(n));
  const xs = {}, hs = {}, hmax = Math.max(1e-9, ...merges.map((g) => g.h)); order.forEach((id, i) => { xs[id] = pl + ((i + 0.5) / n) * iw; hs[id] = 0; });
  const Y = (h) => pt + ih - (h / hmax) * ih; let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  for (const t of niceTicks(0, hmax, 4)) s += `<line x1="${pl}" x2="${W - 10}" y1="${Y(t)}" y2="${Y(t)}" class="gl"/><text x="${pl - 6}" y="${Y(t) + 4}" text-anchor="end" class="mt tick">${fmtN(t, 3)}</text>`;
  const colOf = (id) => { let x = id; while (x >= n) x = kids[x][0]; return lab[x]; };
  merges.forEach((g, t) => { xs[g.id] = (xs[g.a] + xs[g.b]) / 2; hs[g.id] = g.h; const done = t < m, col = done ? KC(colOf(g.id)) : 'currentColor', op = done ? 0.95 : 0.35; s += `<path d="M${xs[g.a].toFixed(1)} ${Y(hs[g.a]).toFixed(1)}V${Y(g.h).toFixed(1)}H${xs[g.b].toFixed(1)}V${Y(hs[g.b]).toFixed(1)}" fill="none" stroke="${col}" stroke-opacity="${op}" stroke-width="${done ? 1.5 : 1}"/>`; });
  if (m < merges.length) { const hc = m > 0 ? (merges[m - 1].h + merges[m].h) / 2 : merges[0].h / 2; s += `<line x1="${pl}" x2="${W - 10}" y1="${Y(hc)}" y2="${Y(hc)}" stroke="${themeCols().pop}" stroke-width="1.6" stroke-dasharray="6 4"/><text x="${W - 12}" y="${Y(hc) - 5}" text-anchor="end" class="mt tick" fill="${themeCols().pop}">cut</text>`; }
  return s + '</svg>';
}
cluScene({
  id: 'hier', name: 'Hierarchical clustering', title: 'Hierarchical clustering: merge the two closest groups, again and again',
  blurb: 'Start with every point as its own group and repeatedly <b>merge the two closest groups</b>, recording the distance of each merge. The record is a tree, the <b>dendrogram</b>: cut it at any height to get a clustering. What “closest” means is the <b>linkage</b>: single (the nearest pair of points, which follows chains), complete (the farthest pair, compact groups), average, or Ward (the merge that adds least variance). In 3-D the tree stands on the map: every merge is a joint at the height of its distance.',
  dex: { pts: 'smile' },
  params: [
    { k: 'link', l: 'Linkage', t: 'sel', o: LINKS, def: 'ward' },
    { k: 'kc', l: 'Clusters at the cut', t: 'int', min: 1, max: 12, def: 4, live: true },
  ],
  anim: 'step', rate: 22, zName: ['h', 'height of the merge'],
  cap3: () => 'The dendrogram standing on the data: each joint sits above the middle of its group, at the height of its merge (square-root scale); the plane is the cut',
  capMap: () => 'Groups after the merges so far; lines join merged groups',
  init(p) {
    const X = cluX(), n = X.length, M = n > 1 ? agglom(X, p.link) : [], st = { id: ++MKID, X, n, M, m: 0 };
    st.cutM = Math.max(0, n - Math.max(1, p.kc)); st.lab = n ? agglomCut(n, M, 0) : [];
    st.cen = {}; st.cnt = {}; X.forEach((x, i) => { st.cen[i] = x.slice(); st.cnt[i] = 1; }); M.forEach((g) => { const a = st.cen[g.a], b = st.cen[g.b], na = st.cnt[g.a], nb = st.cnt[g.b]; st.cen[g.id] = [(a[0] * na + b[0] * nb) / (na + nb), (a[1] * na + b[1] * nb) / (na + nb)]; st.cnt[g.id] = na + nb; });
    return st;
  },
  update(st, p) { st.cutM = Math.max(0, st.n - Math.max(1, p.kc)); if (st.m > st.cutM || st.done) st.m = st.cutM; st.lab = st.n ? agglomCut(st.n, st.M, st.m) : []; st.id = ++MKID; },
  step(st) { if (st.m >= st.cutM) return false; st.m++; st.k = st.m; st.lab = agglomCut(st.n, st.M, st.m); st.id = ++MKID; if (st.m >= st.cutM) return false; },
  draw2(c, pl, st) {
    const T = themeCols();
    st.M.slice(0, st.m).forEach((g) => { const a = st.cen[g.a], b = st.cen[g.b]; pl.seg(c, a[0], a[1], b[0], b[1], rgba(T.ink3, 0.55), 1); });
    drawPts(c, pl, st.X.map((x, i) => [x[0], x[1], st.lab[i]]), {});
    const g = st.M[st.m - 1]; if (g) { const a = st.cen[g.a], b = st.cen[g.b]; pl.seg(c, a[0], a[1], b[0], b[1], T.pop, 2.6); }
  },
  key3: (st) => st.m,
  d3(V, g, w, st) {
    if (!st.M.length) return;
    const hmax = Math.max(1e-9, ...st.M.map((q) => q.h)), Z = (h) => Math.sqrt(h / hmax) * 2.8, P = (id, h) => [w.X(st.cen[id][0]), w.Y(st.cen[id][1]), Z(h)], segs = [];
    const hOf = (id) => (id < st.n ? 0 : st.M[id - st.n].h), rep = (id) => { let x = id; while (x >= st.n) x = st.M[x - st.n].a; return x; };
    st.M.forEach((q, t) => { const done = t < st.m, col = done ? KC(st.lab[rep(q.id)]) : ink3(), op = done ? 0.95 : 0.25; for (const ch of [q.a, q.b]) { const a = P(ch, hOf(ch)), b = [a[0], a[1], Z(q.h)], c = P(q.id, q.h); segs.push([a, b, col, op], [b, c, col, op]); } });
    lines3(V, g, segs.filter((q, t) => Math.floor(t / 4) < st.M.length - 14));
    segs.forEach((q, t) => { if (Math.floor(t / 4) >= st.M.length - 14) V.cyl(g, q[0], q[1], q[3] > 0.5 ? 0.022 : 0.012, hexN(q[2]), { opacity: q[3] > 0.5 ? 1 : 0.4 }); });
    balls3(V, g, st.X.map((x, i) => ({ p: [w.X(x[0]), w.Y(x[1]), 0.03], c: KC(st.lab[i]), r: 0.045 })), { picks: st.X.map((_, i) => 'p:' + i) });
    const q = st.M[st.m - 1]; if (q) V.ball(g, P(q.id, q.h), 0.07, hexN(themeCols().pop));
    if (st.m < st.M.length) { const hc = st.m > 0 ? (st.M[st.m - 1].h + st.M[st.m].h) / 2 : st.M[0].h / 2; V.box(g, [0, 0, Z(hc)], [2 * w.hx, 2 * w.hy, 0.005], hexN(themeCols().pop), { opacity: 0.16 }); V.label(g, `cut → ${st.n - st.m} groups`, [-w.hx + 0.2, w.hy + 0.35, Z(hc) + 0.12], themeCols().pop, { ui: true, size: 2.2 }); }
  },
  legend: (st) => cluLegend(Math.min(12, st.n - st.m)),
  tiles(st, p) { const g = st.M[st.m - 1]; return [{ l: 'Merges', v: `${st.m} of ${Math.max(0, st.n - 1)}`, s: `stopping at ${p.kc} clusters` }, { l: 'Groups now', v: String(st.n - st.m), s: 'every point starts alone' }, { l: 'Last merge height', v: g ? f3(g.h) : '–', s: g ? `joined groups of ${st.cnt[g.a]} and ${st.cnt[g.b]} points` : '' }, ariTile(st.lab), { l: 'Next merge height', v: st.M[st.m] ? f3(st.M[st.m].h) : '–', s: 'a big jump means real groups are about to be merged' }]; },
  charts(st, p) {
    return { c1: { title: 'Merge heights: look for the big jump', series: [{ name: 'height of merge t', color: SC(0), data: st.M.map((g, t) => [t + 1, g.h]) }], xlab: 'merge', ylab: 'height', vlines: [{ x: st.m, color: themeCols().pop }], y0: 0 },
      c2: { title: 'The dendrogram', svg: dendroSVG(st.M, st.n, st.m, st.lab) } };
  },
  notes(st, p) { const hs = st.M.map((g) => g.h), jumps = hs.slice(1).map((h, i) => [h - hs[i], st.n - i - 1]).sort((a, b) => b[0] - a[0]); return `<p>The largest jump in merge height comes when going from <b>${jumps.length ? jumps[0][1] : 1}</b> clusters to one fewer: a natural place to cut.</p><p>${p.link === 'single' ? 'Single linkage follows chains of close points: it finds the face’s curved outline, but one bridge of points can join two groups.' : p.link === 'complete' ? 'Complete linkage judges a merge by its farthest pair: compact groups, but it can split a long cluster.' : p.link === 'ward' ? 'Ward merges whatever adds the least variance: round, even-sized groups, much like k-means.' : 'Average linkage is a compromise between single and complete.'}</p>`; },
  theory(st, p) {
    const g = st.M[st.m - 1] || st.M[0];
    return {
      def: 'Start with n singleton groups. Repeat n − 1 times: merge the pair of groups A, B with the smallest linkage d(A, B); record its height. Lance–Williams update for the new group’s distance to every other group k: single min(d<sub>kA</sub>, d<sub>kB</sub>); complete max; average (n<sub>A</sub>d<sub>kA</sub> + n<sub>B</sub>d<sub>kB</sub>)/(n<sub>A</sub> + n<sub>B</sub>); Ward ((n<sub>k</sub> + n<sub>A</sub>)d<sub>kA</sub> + (n<sub>k</sub> + n<sub>B</sub>)d<sub>kB</sub> − n<sub>k</sub>d<sub>AB</sub>)/(n<sub>k</sub> + n<sub>A</sub> + n<sub>B</sub>) on squared distances.',
      ax: [
        ['Monotone heights', 'merge heights never decrease (no inversions for these four linkages)', st.M.slice(Math.max(0, st.m - 3), st.m + 1).map((q) => f3(q.h)).join(' ≤ '), st.M.every((q, t) => t === 0 || q.h >= st.M[t - 1].h - 1e-9)],
        ['Counts', 'after m merges there are n − m groups', `${st.n} − ${st.m} = ${new Set(st.lab).size}`, new Set(st.lab).size === st.n - st.m],
      ],
      der: g ? [
        { h: `Merge ${st.m || 1}: two groups at height ${f3(g.h)}`, li: [`one of ${st.cnt[g.a]} point${st.cnt[g.a] > 1 ? 's' : ''} centred at (${f2(st.cen[g.a][0])}, ${f2(st.cen[g.a][1])})`, `one of ${st.cnt[g.b]} point${st.cnt[g.b] > 1 ? 's' : ''} centred at (${f2(st.cen[g.b][0])}, ${f2(st.cen[g.b][1])})`, `they were the closest pair of groups under ${p.link} linkage`, 'the distance from the new group to every other group is updated by the Lance–Williams formula'] },
        { h: 'Cutting the tree', li: [`a horizontal cut between merge ${st.cutM} and ${st.cutM + 1} leaves ${p.kc} groups`, 'the whole tree is computed once; any k is a different cut of it'] },
      ] : [],
      ex: [['No k needed in advance: every k at once', 'Any distance or similarity, not only Euclidean', 'Small data sets where the tree itself is the result (taxonomy)'], ['n² memory and n² to n³ time', 'A bad merge can never be undone', 'Single linkage chains; complete linkage breaks long clusters']],
    };
  },
  status: (st) => `${st.m} merges · ${st.n - st.m} groups`,
  statement: (p) => `agglomerative clustering, ${p.link} linkage, cut at ${p.kc}`,
});

/* ---------- DBSCAN ---------- */
cluScene({
  id: 'dbscan', name: 'DBSCAN', title: 'DBSCAN: clusters are crowds, the rest is noise',
  blurb: 'Ester, Kriegel, Sander and Xu (1996): a point with at least <b>minPts</b> neighbours within distance <b>ε</b> is a <b>core</b> point. A cluster grows from a core point to every point within ε, and keeps growing from any new core point it reaches; points reached but not core are <b>border</b> points; points never reached are <b>noise</b>. No k to choose, clusters of any shape, and outliers left out. In 3-D each point stands as a pillar as tall as its number of neighbours; the plane at minPts separates the core points from the rest.',
  dex: { pts: 'smile' },
  params: [
    { k: 'eps', l: 'Radius ε', t: 'num', min: 0.02, max: 2, step: 0.01, def: 0.3 },
    { k: 'minPts', l: 'minPts', t: 'int', min: 1, max: 20, def: 5 },
    { k: 'circ', l: 'Draw the ε-circles', t: 'bool', def: true, g: 'disp', live: true },
  ],
  anim: 'step', rate: 28, zName: ['n', 'neighbours within ε'],
  cap3: () => 'Each point as a pillar: height = its neighbours within ε. Above the plane = core points',
  capMap: () => 'Clusters grow outward from core points (filled); border points hollow; grey × = noise',
  init(p) {
    const X = cluX(), R = X.length ? dbscan(X, p.eps, p.minPts) : { lab: [], core: [], N: [], ev: [], k: 0 };
    return { id: ++MKID, X, R, e: 0, lab: X.map(() => -2), kd: X.length > p.minPts ? kdist(X, Math.max(1, p.minPts - 1)) : [] };
  },
  step(st) { if (st.e >= st.R.ev.length) return false; const n = Math.max(1, Math.round(st.R.ev.length / 120)); for (let t = 0; t < n && st.e < st.R.ev.length; t++) { const [i, c] = st.R.ev[st.e++]; st.lab[i] = c; } st.k = st.e; st.id = ++MKID; if (st.e >= st.R.ev.length) return false; },
  draw2(c, pl, st, p) {
    const T = themeCols(), R = st.R, last = st.R.ev[st.e - 1];
    if (p.circ) { st.X.forEach((x, i) => { if (R.core[i] && st.lab[i] >= 0) pl.circle(c, x[0], x[1], p.eps, rgba(KC(st.lab[i]), 0.25), 1); }); }
    if (last && last[2] >= 0) { const a = st.X[last[2]], b = st.X[last[0]]; pl.circle(c, a[0], a[1], p.eps, T.pop, 2, null, [5, 4]); pl.seg(c, a[0], a[1], b[0], b[1], T.pop, 2); }
    drawPts(c, pl, st.X.map((x, i) => [x[0], x[1], Math.max(0, st.lab[i])]), { col: (i) => (st.lab[i] === -2 ? rgba(T.ink3, 0.45) : CC(st.lab[i])), hollow: (i) => st.lab[i] >= 0 && !R.core[i], rad: (i) => (st.lab[i] === -1 ? 2.5 : R.core[i] ? 4.6 : 3.8) });
    st.X.forEach((x, i) => { if (st.lab[i] === -1) pl.text(c, x[0], x[1], '×', { col: NOISE(), align: 'center', font: '700 14px Archivo, sans-serif' }); });
  },
  key3: (st, p) => st.e + '|' + p.minPts,
  d3(V, g, w, st, p) {
    const R = st.R, mx = Math.max(p.minPts + 2, ...R.N.map((a) => a.length)), Z = (v) => (v / mx) * 2.4;
    st.X.forEach((x, i) => { const h = Z(R.N[i].length), col = st.lab[i] === -2 ? (isDark() ? 0x55606e : 0xc9cfc6) : hexN(CC(st.lab[i])); V.box(g, [w.X(x[0]), w.Y(x[1]), h / 2], [0.07, 0.07, Math.max(0.01, h)], col, { opacity: st.lab[i] === -2 ? 0.5 : 0.95, pick: 'p:' + i }); });
    V.box(g, [0, 0, Z(p.minPts - 0.5)], [2 * w.hx, 2 * w.hy, 0.005], hexN(themeCols().pop), { opacity: 0.15 });
    V.label(g, `core: ≥ ${p.minPts} neighbours`, [-w.hx + 0.3, w.hy + 0.35, Z(p.minPts - 0.5) + 0.1], themeCols().pop, { ui: true, size: 2 });
  },
  legend: (st) => cluLegend(st.R.k, true) + '<span>● core · ○ border · × noise</span>',
  tiles(st, p) { const R = st.R, nc = R.core.filter(Boolean).length, nn = R.lab.filter((v) => v < 0).length; return [{ l: 'Clusters', v: String(R.k), s: 'found, not chosen' }, { l: 'Core points', v: String(nc), s: `≥ ${p.minPts} points within ε (itself included)` }, { l: 'Border points', v: String(R.lab.filter((v, i) => v >= 0 && !R.core[i]).length), s: 'reached from a core point' }, { l: 'Noise', v: String(nn), s: pct(nn / Math.max(1, st.X.length), 0) + ' of the points' }, ariTile(R.lab)]; },
  charts(st, p) {
    return { c1: { title: `Choosing ε: distance to the ${ord(Math.max(1, p.minPts - 1))} nearest neighbour, sorted`, series: [{ name: 'k-distance', color: SC(0), data: st.kd.map((v, i) => [i + 1, v]) }, { name: 'ε', color: themeCols().pop, data: [[1, p.eps], [Math.max(2, st.kd.length), p.eps]], dash: '6 4' }], xlab: 'points, sorted', ylab: 'distance', y0: 0 },
      c2: { title: 'Cluster sizes', svg: barsSVG(range(st.R.k).map((j) => ({ l: 'cluster ' + (j + 1), v: st.R.lab.filter((v) => v === j).length, c: KC(j) })).concat([{ l: 'noise', v: st.R.lab.filter((v) => v < 0).length, c: NOISE() }]), { w: 560, pl: 90 }) } };
  },
  notes(st, p) { return `<p>${st.R.k} clusters and ${st.R.lab.filter((v) => v < 0).length} noise points with ε = ${p.eps} and minPts = ${p.minPts}. The k-distance chart helps: the knee of the curve is a good ε, points to the left of it are noise.</p><p>One ε serves the whole picture: where clusters have very different densities (try <i>Uneven densities</i>), no single ε fits them all; HDBSCAN removes that limit.</p>`; },
  theory(st, p) {
    const R = st.R, i = R.core.findIndex(Boolean);
    return {
      def: 'N<sub>ε</sub>(x) = { y : ‖x − y‖ ≤ ε }. x is a core point if |N<sub>ε</sub>(x)| ≥ minPts. Clusters: the connected components of core points, where two core points connect if they are within ε, together with every point within ε of one of their core points (border points). Everything else is noise.',
      ax: [
        ['Every cluster has a core', 'each cluster contains at least one core point', range(R.k).map((j) => R.lab.some((v, t) => v === j && R.core[t]) ? '✓' : '✗').join(' '), range(R.k).every((j) => R.lab.some((v, t) => v === j && R.core[t]))],
        ['Noise is far from cores', 'no noise point lies within ε of a core point', `${R.lab.filter((v) => v < 0).length} noise points checked`, R.lab.every((v, t) => v >= 0 || !R.N[t].some((q) => R.core[q]))],
      ],
      der: i >= 0 ? [
        { h: `1 · A core point: point ${i + 1} at (${f3(st.X[i][0])}, ${f3(st.X[i][1])})`, li: [`${R.N[i].length} points within ε = ${p.eps} (itself included) ≥ minPts = ${p.minPts}`, `it starts cluster ${R.lab[i] + 1}`] },
        { h: '2 · Growing the cluster', li: ['every neighbour joins; each neighbour that is itself a core point adds its own neighbours to the queue', 'the cluster stops when no core point on its edge has unvisited neighbours'] },
        { h: '3 · What is left', li: [`${R.lab.filter((v) => v < 0).length} points were never reached: noise`] },
      ] : [{ h: 'No core points', li: ['raise ε or lower minPts'] }],
      ex: [['Clusters of any shape (the smiley’s mouth, the moons)', 'Data with outliers: they are labelled, not forced into a cluster', 'No k to choose'], ['Clusters of very different densities', 'Choosing ε in many dimensions', 'Border points between two clusters go to whichever reaches them first']],
    };
  },
  status: (st) => `${st.e} of ${st.R.ev.length} points labelled · ${st.R.k} clusters`,
  statement: (p) => `DBSCAN, ε = ${p.eps}, minPts = ${p.minPts}`,
});

/* ---------- Gaussian mixtures ---------- */
function ellipsePts(m, S, r, n = 64) { const e = eigSym(S), out = []; for (let t = 0; t <= n; t++) { const a = (t / n) * TAU, u = Math.cos(a) * r * Math.sqrt(Math.max(0, e.vals[0])), v = Math.sin(a) * r * Math.sqrt(Math.max(0, e.vals[1])); out.push([m[0] + u * e.vecs[0][0] + v * e.vecs[1][0], m[1] + u * e.vecs[0][1] + v * e.vecs[1][1]]); } return out; }
cluScene({
  id: 'gmm', name: 'Gaussian mixture (EM)', title: 'Gaussian mixtures: soft clusters fitted by expectation–maximisation',
  blurb: 'Model the data as a mixture of K Gaussian clouds, each with its own centre, shape and share. The <b>EM algorithm</b> (Dempster, Laird and Rubin, 1977) alternates two steps. <b>E</b>: for each point, the probability (responsibility) that each cloud produced it. <b>M</b>: refit each cloud to all the points, weighted by those responsibilities. The likelihood rises at every step. Unlike k-means the memberships are soft (the colours blend) and the clusters can be stretched and tilted. The 3-D surface is the fitted density.',
  dex: { pts: 'aniso' },
  params: [
    { k: 'K', l: 'Components K', t: 'int', min: 1, max: 6, def: 3 },
    { k: 'init', l: 'Start', t: 'sel', o: [['pp', 'k-means++ centres'], ['random', 'random points']], def: 'pp' },
    { k: 'seed', l: 'Random start', t: 'int', min: 1, max: 99, def: 2 },
    { k: 'reg', l: 'Covariance floor', t: 'num', min: 0.0001, max: 0.1, log: true, def: 0.001, h: 'Added to the variances so a component cannot collapse onto a single point.' },
    { k: 'iters', l: 'EM steps (at most)', t: 'int', min: 5, max: 500, def: 150 },
  ],
  anim: 'step', rate: 3, zName: ['p(x)', 'the fitted density'],
  cap3: () => 'The fitted density p(x) = Σ πₖ N(x; μₖ, Σₖ), coloured by which component is responsible',
  capMap: () => 'Colours blend by responsibility; ellipses at 1 and 2 standard deviations',
  init(p) {
    const X = cluX(), K = Math.max(1, Math.min(p.K, X.length || 1)), G = X.length ? gmmInit(X, K, p.seed, p.init) : null, st = { id: ++MKID, X, G };
    if (G) { const r = gmmResp(G, X); G.R = r.R; st.ll = [[0, r.ll]]; st.lab = r.R.map(argmax); }
    st.bic = range(6).map((j) => { const k = j + 1; if (!X.length || k > X.length) return [k, NaN]; const H = gmmInit(X, k, p.seed, 'pp'); let ll = 0; for (let t = 0; t < 60; t++) ll = gmmStep(H, X, p.reg); return [k, -2 * ll + (6 * k - 1) * Math.log(X.length)]; });
    return st;
  },
  step(st, p) {
    if (!st.G || st.G.it >= p.iters) return false;
    gmmStep(st.G, st.X, p.reg); const r = gmmResp(st.G, st.X); st.G.R = r.R; st.lab = r.R.map(argmax); st.ll.push([st.G.it, r.ll]);
    st.k = st.G.it; st.id = ++MKID;
    const L = st.ll; if (L.length > 3 && Math.abs(L[L.length - 1][1] - L[L.length - 2][1]) < 1e-7) return false;
    if (st.G.it >= p.iters) return false;
  },
  read: (st, p, x, y) => { if (!st.G) return ''; const r = gmmResp(st.G, [[x, y]]).R[0]; return `(${f3(x)}, ${f3(y)}) → p(x) = ${f3(gmmDens(st.G, [x, y]))} · ${r.map((v, k) => `<span style="color:${KC(k)}">${f2(v)}</span>`).join(' · ')}`; },
  draw2(c, pl, st) {
    if (!st.G) return; const G = st.G, dk = isDark();
    pl.raster('gmm', st.id + '|' + dk, (x, y, out) => probRGB(gmmResp(G, [[x, y]]).R[0], out, dk), 4);
    for (let k = 0; k < G.K; k++) { pl.line(c, ellipsePts(G.mu[k], G.S[k], 1), KC(k), 2.2); pl.line(c, ellipsePts(G.mu[k], G.S[k], 2), KC(k), 1.4, [5, 4]); }
    drawPts(c, pl, st.X.map((x) => [x[0], x[1], 0]), { col: (i) => { const r = G.R[i]; let a = 0, b = 0, cc = 0; r.forEach((v, k) => { const h = KRGB[k % KRGB.length]; a += v * h[0]; b += v * h[1]; cc += v * h[2]; }); return `rgb(${a | 0},${b | 0},${cc | 0})`; } });
    G.mu.forEach((m, k) => { pl.dot(c, m[0], m[1], 6, KC(k), themeCols().ink, 2); });
  },
  d3(V, g, w, st) {
    const G = st.G; if (!G) return;
    const d = w.dom; let m = 1e-12; for (let i = 0; i <= 30; i++) for (let j = 0; j <= 30; j++) m = Math.max(m, gmmDens(G, [d[0] + ((d[1] - d[0]) * i) / 30, d[2] + ((d[3] - d[2]) * j) / 30]));
    const Z = (v) => (v / m) * 2.2;
    terrain3(V, g, w, (x, y) => { const pr = gmmResp(G, [[x, y]]).R[0], c = probC(pr); return [Z(gmmDens(G, [x, y])), c[0], c[1], c[2]]; }, { opacity: 0.9, n: PLAY ? 48 : 72, wire: 16 });
    balls3(V, g, st.X.map((x, i) => ({ p: [w.X(x[0]), w.Y(x[1]), Z(gmmDens(G, x)) + 0.04], c: KC(st.lab[i]), r: 0.045 })), { picks: st.X.map((_, i) => 'p:' + i) });
    G.mu.forEach((mu, k) => { const h = Z(gmmDens(G, mu)); V.cyl(g, [w.X(mu[0]), w.Y(mu[1]), 0], [w.X(mu[0]), w.Y(mu[1]), h + 0.3], 0.025, hexN(KC(k))); V.label(g, `π = ${f2(G.pi[k])}`, [w.X(mu[0]), w.Y(mu[1]), h + 0.5], KC(k), { ui: true, size: 1.8 }); });
  },
  legend: (st) => cluLegend(st.G ? st.G.K : 0) + lineSw(inkC(), '1σ ellipse') + lineSw(inkC(), '2σ', true),
  tiles(st, p) { const G = st.G; if (!G) return []; const L = st.ll[st.ll.length - 1][1]; return [{ l: 'EM step', v: String(G.it), s: 'one E step and one M step' }, { l: 'Log-likelihood', v: f3(L), s: `per point ${f3(L / st.X.length)}` }, { l: 'Shares π', v: G.pi.map((v) => pct(v, 0)).join(' · '), s: 'the mixing weights' }, ariTile(st.lab), { l: 'Uncertain points', v: String(G.R.filter((r) => Math.max(...r) < 0.8).length), s: 'no component above 80 %' }]; },
  charts(st, p) {
    const b = st.bic.filter((e) => Number.isFinite(e[1]));
    return { c1: { title: 'The log-likelihood never falls', series: [{ name: 'log-likelihood', color: SC(0), data: st.ll }], xlab: 'EM step', ylab: 'log p(data)' },
      c2: { title: 'Choosing K: the BIC (lower is better)', series: [{ name: 'BIC', color: SC(2), data: b, marks: true }], xlab: 'K', ylab: 'BIC', vlines: [{ x: p.K, color: themeCols().pop }] } };
  },
  notes(st, p) { const b = st.bic.filter((e) => Number.isFinite(e[1])), best = b.length ? b.reduce((a, e) => (e[1] < a[1] ? e : a)) : null; return `<p>${best ? `The BIC is lowest at <b>K = ${best[0]}</b>.` : ''} The likelihood climbs fast at first and then creeps; EM can stall at a poor local optimum, so try other starts.</p><p>Compare k-means on the stretched blobs: k-means cuts them with straight lines halfway between centres; the mixture learns their tilt and length.</p>`; },
  theory(st, p) {
    const G = st.G; if (!G || !st.X.length) return { def: '', der: [] };
    const x = st.X[0], l = range(G.K).map((k) => Math.log(G.pi[k]) + mvnLog(x, G.mu[k], G.S[k])), r = G.R[0], L = st.ll.map((e) => e[1]);
    return {
      def: 'p(x) = Σ<sub>k</sub> π<sub>k</sub> N(x; μ<sub>k</sub>, Σ<sub>k</sub>). E step: r<sub>ik</sub> = π<sub>k</sub> N(x<sub>i</sub>; μ<sub>k</sub>, Σ<sub>k</sub>) / Σ<sub>j</sub> π<sub>j</sub> N(x<sub>i</sub>; μ<sub>j</sub>, Σ<sub>j</sub>). M step: n<sub>k</sub> = Σ<sub>i</sub> r<sub>ik</sub>, π<sub>k</sub> = n<sub>k</sub>/n, μ<sub>k</sub> = Σ<sub>i</sub> r<sub>ik</sub>x<sub>i</sub>/n<sub>k</sub>, Σ<sub>k</sub> = Σ<sub>i</sub> r<sub>ik</sub>(x<sub>i</sub> − μ<sub>k</sub>)(x<sub>i</sub> − μ<sub>k</sub>)ᵀ/n<sub>k</sub> + floor.',
      ax: [
        ['EM ascent', 'the log-likelihood never decreases', L.slice(-3).map(f3).join(' → '), L.every((v, i) => i === 0 || v >= L[i - 1] - 1e-6)],
        ['Responsibilities', 'each point’s responsibilities sum to 1', r.map(f3).join(' + '), Math.abs(sum(r) - 1) < 1e-9],
        ['Shares', 'the mixing weights sum to 1', G.pi.map(f3).join(' + '), Math.abs(sum(G.pi) - 1) < 1e-9],
      ],
      der: [
        { h: `1 · E step for point 1 = (${f3(x[0])}, ${f3(x[1])})`, li: [`log π<sub>k</sub> + log N(x; μ<sub>k</sub>, Σ<sub>k</sub>) = (${l.map(f3).join(', ')})`, `normalised: r = (${r.map(f3).join(', ')})`] },
        { h: '2 · M step for component 1', li: [`n₁ = Σ r<sub>i1</sub> = ${f3(G.pi[0] * st.X.length)}, π₁ = ${f3(G.pi[0])}`, `μ₁ = (${f3(G.mu[0][0])}, ${f3(G.mu[0][1])})`, `Σ₁ = [[${f3(G.S[0][0][0])}, ${f3(G.S[0][0][1])}], [${f3(G.S[0][1][0])}, ${f3(G.S[0][1][1])}]]`] },
        { h: '3 · Why it climbs', li: ['the E step makes a lower bound on the log-likelihood touch it; the M step maximises that bound', 'so each step can only raise the likelihood, to a local maximum'] },
      ],
      ex: [['Elliptical, overlapping clusters', 'Soft memberships and a density for new points', 'Choosing K by a likelihood criterion (BIC)'], ['Clusters that are not elliptical (moons, rings)', 'Local optima: depends on the start', 'Many dimensions: many covariance parameters']],
    };
  },
  status: (st) => (st.G ? `EM step ${st.G.it} · log-likelihood ${f3(st.ll[st.ll.length - 1][1])}` : 'no points'),
  statement: (p) => `Gaussian mixture, K = ${p.K}, full covariances, EM`,
});

addCases(
  { id: 'km-blobs', sid: 'kmeans', pb: { pts: 'blobs4' }, p: { k: 4, init: 'random', seed: 3 }, play: true, xp: true, title: 'k-means: assign, move, repeat', note: 'Each half-step either reassigns every point to its nearest centre or moves every centre to the middle of its points. The 3-D landscape is the squared distance to the nearest centre: the centres slide downhill into the clusters and the points sink lower at each step. The chart shows J falling and stopping.' },
  { id: 'km-bad', sid: 'kmeans', pb: { pts: 'blobs4' }, p: { k: 4, init: 'bad', seed: 1 }, play: true, title: 'A bad start: a local minimum', note: 'All four centres start bunched in one corner. They spread out, but two of them end up sharing one cluster while another cluster is split: a local minimum with a higher J. k-means++ starts them far apart and usually avoids this.' },
  { id: 'km-moons', sid: 'kmeans', pb: { pts: 'moons' }, p: { k: 2, seed: 2 }, end: true, title: 'k-means cannot follow curved clusters', note: 'k-means draws a straight line halfway between its two centres, so it slices the moons across the middle. Compare DBSCAN or single linkage on the same data.' },
  { id: 'hier-ward', sid: 'hier', pb: { pts: 'blobs3' }, p: { link: 'ward', kc: 3 }, play: true, speed: 55, xp: true, title: 'Merging, step by step, into a tree', note: 'Every point starts alone. At each step the two closest groups merge (orange) and, in 3-D, a joint appears above them at the height of the merge. The tree grows upward; the translucent plane is the cut that leaves three clusters.' },
  { id: 'hier-single', sid: 'hier', pb: { pts: 'smile' }, p: { link: 'single', kc: 4 }, end: true, title: 'Single linkage follows the shape of the face', note: 'Single linkage joins groups through their closest pair of points, so it follows chains: the outline of the face, the curved mouth. Switch to Ward and the face is cut into round chunks.' },
  { id: 'db-smile', sid: 'dbscan', pb: { pts: 'smile' }, p: { eps: 0.3, minPts: 4 }, play: true, speed: 50, xp: true, title: 'DBSCAN finds the face, the eyes and the mouth', note: 'Clusters grow outward from crowded (core) points, each within ε of the last. The face, two eyes and the curved mouth come out as four clusters with no k given. In 3-D, the pillars above the orange plane have at least minPts neighbours: those are the core points.' },
  { id: 'db-density', sid: 'dbscan', pb: { pts: 'density' }, p: { eps: 0.3, minPts: 5 }, end: true, title: 'One ε cannot fit every density', note: 'A tight cluster, a loose one and scattered noise. An ε small enough to separate the tight cluster from its neighbours breaks the loose one into noise; a larger ε merges things. The k-distance chart shows no single knee.' },
  { id: 'gmm-aniso', sid: 'gmm', pb: { pts: 'aniso' }, p: { K: 3, seed: 2 }, play: true, xp: true, title: 'EM learns tilted, stretched clusters', note: 'The ellipses start round and identical. Each E step shares every point among the components; each M step refits their centres, shapes and shares. Within a few dozen steps the ellipses tilt and stretch along the clusters, and the density surface rises into three ridges.' },
  { id: 'gmm-overlap', sid: 'gmm', pb: { pts: 'overlap' }, p: { K: 2, seed: 4 }, end: true, title: 'Soft memberships where clusters overlap', note: 'Where the two clouds overlap, points belong partly to each: their colours blend. A hard method such as k-means would force each point into one cluster.' },
);
