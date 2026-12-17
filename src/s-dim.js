/* =====================================================================
   Dimensionality reduction: principal components, t-SNE and UMAP-style
   neighbour embeddings, and autoencoders
   ===================================================================== */
/* a grey-scale image as one flat textured tile (cheaper than a box per pixel) */
function tile3(V, g, v, w, h, c, size, o = {}) {
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h; const x = cv.getContext('2d'), im = x.createImageData(w, h), dk = isDark(), tn = o.tint;
  for (let i = 0; i < w * h; i++) { const t = clamp(v[i], 0, 1), q = dk ? 30 + 225 * t : 252 - 232 * t; const col = tn ? [q + (tn[0] - q) * 0.45 * t, q + (tn[1] - q) * 0.45 * t, q + (tn[2] - q) * 0.45 * t] : [q, q, q]; im.data[i * 4] = col[0]; im.data[i * 4 + 1] = col[1]; im.data[i * 4 + 2] = col[2]; im.data[i * 4 + 3] = 255; }
  x.putImageData(im, 0, 0);
  const tex = new THREE.CanvasTexture(cv); tex.magFilter = THREE.NearestFilter; tex.minFilter = THREE.LinearFilter;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(size, (size * h) / w), new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: (o.opacity ?? 1) < 1, opacity: o.opacity ?? 1 }));
  m.position.set(c[0], c[1], c[2]); if (o.rotX) m.rotation.x = o.rotX; if (o.pick) m.userData.pick = o.pick; g.add(m); return m;
}
const niceR = (Y, d0 = 0) => { let m = 1e-6; for (const y of Y) m = Math.max(m, Math.abs(y[d0]), Math.abs(y[d0 + 1])); m *= 1.1; return 1.25 ** Math.ceil(Math.log(m) / Math.log(1.25)); };
const rowTxt = (cols, r) => cols.map((c, j) => `${esc(c)} ${fmtN(r[j], 4)}`).join(' · ');

/* ---------- principal component analysis ---------- */
const tabColP = (k, l, def, none) => { const q = { k, l, t: 'sel', def, g: 'disp', live: true }; Object.defineProperty(q, 'o', { enumerable: true, get() { const T = pb('tab'); return (T.cols || []).map((c, j) => [String(j), c]).concat(none ? [['-1', '(none: flat)']] : []); } }); return q; };
scene({
  id: 'pca', fam: 'dim', name: 'Principal components (PCA)', title: 'Principal components: the directions in which the data varies most',
  blurb: 'Pearson (1901) and Hotelling (1933): find the direction along which the data is most spread out, then the most spread-out direction at right angles to it, and so on. These are the eigenvectors of the covariance matrix, and each eigenvalue is the variance along its direction. Keeping the first few components gives the best flat approximation of the data. Here the arrows are found live by <b>power iteration</b> (multiply a vector by the covariance matrix again and again until it stops turning); the 3-D view shows the data, the components and each point’s drop onto the kept line or plane.',
  kind: 'tab', dex: { tab: 'body' },
  params: [
    { k: 'scale', l: 'Standardise the columns', t: 'bool', def: true, h: 'Divide every column by its standard deviation first. Without it the column with the biggest numbers dominates.' },
    { k: 'k', l: 'Components kept', t: 'int', min: 1, max: 3, def: 2, live: true },
    { k: 'seed', l: 'Power-iteration start', t: 'int', min: 1, max: 99, def: 3 },
    tabColP('fx', '3-D axis x', '0'),
    tabColP('fy', '3-D axis y', '1'),
    tabColP('fz', '3-D axis z', '2', true),
  ],
  anim: 'step', rate: 2.2,
  init(p) {
    const T = pb('tab'), X = T.X || [], d = (T.cols || []).length, st = { id: ++MKID, T, ok: X.length >= 3 && d >= 2 };
    if (!st.ok) return st;
    const F = pcaFit(X, p.scale), n = X.length, C = range(d).map((i) => range(d).map((j) => sum(F.Z.map((z) => z[i] * z[j])) / (n - 1)));
    const r = makeRng(p.seed), v0 = unit(range(d).map(() => r.norm()));
    Object.assign(st, { F, C, d, n, S: F.Z.map((z) => F.vecs.map((v) => dot(v, z))), pw: { comp: 0, v: v0, it: 0, Cd: C.map((row) => row.slice()), found: [], hist: [[]], r }, tot: F.tot });
    st.pw.hist[0].push([0, quadForm(C, v0)]);
    return st;
  },
  step(st) {
    if (!st.ok) return false; const w = st.pw, m = Math.min(st.d, 3); if (w.comp >= m) return false;
    const Cv = matVec(w.Cd, w.v), nv = Math.hypot(...Cv), v2 = nv > 1e-14 ? Cv.map((t) => t / nv) : w.v, cs = Math.abs(dot(v2, w.v));
    w.v = v2; w.it++; w.hist[w.comp].push([w.it, quadForm(w.Cd, v2)]); st.k++; st.id = ++MKID;
    if (1 - cs < 1e-9 || w.it >= 40) {
      const k = argmax(w.v.map(Math.abs)), v = w.v[k] < 0 ? w.v.map((t) => -t) : w.v, lam = quadForm(w.Cd, v); w.found.push({ v, lam, it: w.it });
      w.Cd = w.Cd.map((row, i) => row.map((c, j) => c - lam * v[i] * v[j])); w.comp++;
      if (w.comp >= m) return false;
      let u = range(st.d).map(() => w.r.norm()); for (const f of w.found) { const a = dot(u, f.v); u = u.map((t, i) => t - a * f.v[i]); } w.v = unit(u); w.it = 0; w.hist.push([[0, quadForm(w.Cd, w.v)]]);
    }
  },
  views: () => null,
  ax3: (p) => { const T = pb('tab'), c = (k) => (T.cols && T.cols[+p[k]] ? [T.cols[+p[k]]] : ['']); return [c('fx'), c('fy'), +p.fz >= 0 ? c('fz') : ['']]; },
  cam: () => ({ th: -0.85, ph: 1.0, r: 9.5, tz: 0 }), camKey: () => 'pca',
  layout: (p) => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'The data in three of its columns (standardised), the principal axes (length 2√λ) and every point’s drop onto the kept components', map: 'The data seen along the first two components; arrows show how each column loads on them' },
    map: {
      dom: (pp, st) => { if (!st || !st.ok) return { x0: -3, x1: 3, y0: -3, y1: 3 }; const R = niceR(st.S); return { x0: -R, x1: R, y0: -R, y1: R }; }, equal: true,
      labels: ['PC1', 'PC2'],
      read: (st, pp, x, y) => { if (!st.ok) return ''; const r = st.F.back([x, y]); return `PC1 = ${f2(x)}, PC2 = ${f2(y)} stands for ${rowTxt(st.T.cols, r)}`; },
      draw(c, pl, st, pp) {
        if (!st.ok) return; const T = themeCols(), R = niceR(st.S), cols = ptCols(st, pp);
        drawPts(c, pl, st.S.map((s) => [s[0], s[1], 0]), { col: (i) => cols[i] });
        if (pp.k === 1) st.S.forEach((s, i) => pl.seg(c, s[0], s[1], s[0], 0, rgba(cols[i], 0.45), 1));
        const L = 0.85 * R; st.F.vecs[0].forEach((_, j) => { const a = st.F.vecs[0][j] * L, b = (st.F.vecs[1] || [])[j] * L || 0; pl.arrow(c, 0, 0, a, b, T.pop, 2, 9); pl.text(c, a, b, st.T.cols[j], { col: T.pop, font: '600 12px Archivo, sans-serif', dx: a >= 0 ? 6 : -6, align: a >= 0 ? 'left' : 'right', dy: b >= 0 ? -6 : 12 }); });
      },
    },
  }),
  d3(V, st, p) {
    if (!st.ok || !V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, ix = [+p.fx, +p.fy, +p.fz], Z = st.F.Z, M = Math.max(1e-9, ...Z.map((z) => Math.max(...ix.filter((j) => j >= 0 && j < st.d).map((j) => Math.abs(z[j]))))), s = 2.1 / M;
    const P3 = (z) => ix.map((j) => (j >= 0 && j < st.d ? z[j] * s : 0)), cols = ptCols(st, p), T = themeCols();
    V.box(g, [0, 0, -2.4], [4.8, 4.8, 0.02], baseHex(), { opacity: 0.35 });
    const k = Math.min(p.k, st.d), rec = Z.map((z) => { const r = vzeros(st.d); for (let c = 0; c < k; c++) { const a = dot(st.F.vecs[c], z); for (let j = 0; j < st.d; j++) r[j] += a * st.F.vecs[c][j]; } return r; });
    balls3(V, g, Z.map((z, i) => ({ p: P3(z), c: cols[i], r: 0.07 })), { picks: Z.map((_, i) => 'r:' + i) });
    balls3(V, g, rec.map((r) => ({ p: P3(r), c: ink3(), r: 0.03 })));
    lines3(V, g, Z.map((z, i) => [P3(z), P3(rec[i]), cols[i], 0.5]));
    st.pw.found.forEach((f, c) => { const L = 2 * Math.sqrt(f.lam) * s, a = P3(f.v.map((t) => -t * L / s)), b = P3(f.v.map((t) => (t * L) / s)); V.cyl(g, a, b, 0.025, hexN(SC(c))); V.arrow(g, [0, 0, 0], b, hexN(SC(c)), 0.03); V.label(g, `PC${c + 1}`, b.map((t) => t * 1.12), SC(c), { ui: true, size: 1.3 }); });
    const w = st.pw; if (w.comp < Math.min(st.d, 3)) { const b = P3(w.v.map((t) => (t * 2.4) / s)); V.arrow(g, [0, 0, 0], b, hexN(T.pop), 0.04); V.label(g, `power iteration ${w.it}`, b.map((t) => t * 1.15), T.pop, { ui: true, size: 1.2 }); }
    if (k >= 2 && st.pw.found.length >= 2) { const f1 = st.pw.found[0], f2_ = st.pw.found[1], A = 2.4 * Math.sqrt(f1.lam), B = 2.4 * Math.sqrt(f2_.lam); V.surface(g, (u, v) => P3(f1.v.map((t, j) => (u - 0.5) * 2 * A * t + (v - 0.5) * 2 * B * f2_.v[j])), { nu: 2, nv: 2, color: hexN(T.pop), opacity: 0.13, wire: 4, wireColor: hexN(T.pop), wireOpacity: 0.3 }); }
  },
  hover3: (st, p, id) => { if (!id || !id.startsWith('r:') || !st.ok) return ''; const i = +id.slice(2); return `row ${i + 1}: ${rowTxt(st.T.cols, st.T.X[i])} · scores ${st.S[i].slice(0, 3).map(f2).join(', ')}`; },
  legend: (st) => (st.ok ? lineSw(SC(0), 'PC1') + lineSw(SC(1), 'PC2') + lineSw(SC(2), 'PC3') + lineSw(themeCols().pop, 'power iteration / loadings') + (st.T.y ? swatches([[rgbCss(DIVR(0.1)), 'low ' + esc(st.T.yn || 'target')], [rgbCss(DIVR(0.9)), 'high']]) : swatches([[rgbCss(DIVR(0.1)), 'low PC1 score'], [rgbCss(DIVR(0.9)), 'high']])) : ''),
  hint: 'Hover a point or a spot of the map (it shows the row that spot stands for) · edit the table in Fig. 2 · drag the 3-D view to turn it',
  tiles(st, p) {
    if (!st.ok) return [{ l: 'Data', v: '–', s: 'needs at least 3 rows and 2 columns' }];
    const v = st.F.vals, k = Math.min(p.k, st.d), ek = sum(v.slice(0, k)) / st.tot, w = st.pw, cur = w.comp < Math.min(st.d, 3);
    return [{ l: 'PC1 explains', v: pct(v[0] / st.tot), s: `variance ${f3(v[0])} of ${f3(st.tot)}` }, { l: `First ${k} explain`, v: pct(ek), s: `reconstruction error ${pct(1 - ek)} of the variance` }, { l: 'Power iteration', v: cur ? `PC${w.comp + 1}, step ${w.it}` : 'done', s: cur ? `vᵀΣv = ${f4(quadForm(w.Cd, w.v))} → λ${w.comp + 1} = ${f4(v[w.comp])}` : `found ${w.found.length} components` }, { l: 'Columns × rows', v: `${st.d} × ${st.n}`, s: p.scale ? 'standardised' : 'centred only' }, { l: 'Largest loading on PC1', v: esc(st.T.cols[argmax(st.F.vecs[0].map(Math.abs))]), s: st.F.vecs[0].map((t, j) => `${esc(st.T.cols[j])} ${f2(t)}`).slice(0, 4).join(' · ') }];
  },
  charts(st, p) {
    if (!st.ok) return {}; const v = st.F.vals; let cum = 0;
    return { c1: { title: 'Scree plot: variance explained by each component', series: [{ name: 'each component', color: SC(0), data: v.map((t, i) => [i + 1, (100 * t) / st.tot]), marks: true }, { name: 'cumulative', color: SC(2), data: v.map((t, i) => [i + 1, (100 * (cum += t)) / st.tot]), marks: true, dash: '6 4' }], xlab: 'component', ylab: '% of the variance', y0: 0, y1: 100, vlines: [{ x: p.k, color: themeCols().pop }] },
      c2: { title: 'Power iteration: vᵀΣv climbs to each eigenvalue', series: st.pw.hist.map((h, c) => ({ name: `PC${c + 1}`, color: SC(c), data: h, marks: h.length < 30 })).concat(v.slice(0, Math.min(3, st.d)).map((t, c) => ({ name: `λ${c + 1}`, color: SC(c), data: [[0, t], [Math.max(8, ...st.pw.hist.map((h) => h.length - 1)), t]], dash: '3 4', w: 1 }))), xlab: 'iteration', ylab: 'vᵀΣv', y0: 0 } };
  },
  notes(st, p) {
    if (!st.ok) return '<p>PCA needs a table with at least three rows and two columns.</p>';
    const v1 = st.F.vecs[0], cols = st.T.cols, ord_ = range(st.d).sort((a, b) => Math.abs(v1[b]) - Math.abs(v1[a])), same = v1.every((t) => t >= -0.05) || v1.every((t) => t <= 0.05);
    return `<p>PC1 explains <b>${pct(st.F.vals[0] / st.tot)}</b> of the variance. It loads most on ${ord_.slice(0, 3).map((j) => `${esc(cols[j])} (${f2(v1[j])})`).join(', ')}${same ? ': all columns move together, so PC1 is an overall “size” score' : ''}.</p><p>${p.scale ? 'The columns were standardised, so each counts equally.' : 'Without standardising, the column with the largest spread dominates PC1: switch Standardise on and compare.'} PCA only finds flat directions: on a curved shape such as the Swiss roll it squashes the roll flat instead of unrolling it (compare t-SNE and UMAP).</p>`;
  },
  theory(st, p) {
    if (!st.ok) return { def: '', der: [] };
    const v1 = st.F.vecs[0], v2 = st.F.vecs[1] || v1, Cv = matVec(st.C, v1), tr = sum(st.C.map((r, i) => r[i])), f = st.pw.found[0];
    return {
      def: 'Centre (and, if chosen, standardise) the columns: Z. Covariance Σ = ZᵀZ / (n − 1). Its eigenvectors v<sub>1</sub>, v<sub>2</sub>, … (Σv = λv, λ<sub>1</sub> ≥ λ<sub>2</sub> ≥ …) are the principal axes; λ<sub>k</sub> is the variance along v<sub>k</sub>. Scores s<sub>ik</sub> = v<sub>k</sub>·z<sub>i</sub>. Keeping k components, z ≈ Σ<sub>c≤k</sub> s<sub>c</sub>v<sub>c</sub>, with squared error Σ<sub>c>k</sub>λ<sub>c</sub> (the least possible for any k-dimensional flat). Power iteration: v ← Σv / ‖Σv‖ converges to v<sub>1</sub>; subtracting λ<sub>1</sub>v<sub>1</sub>v<sub>1</sub>ᵀ from Σ (deflation) then gives v<sub>2</sub>.',
      ax: [
        ['Eigen-equation', 'Σv₁ = λ₁v₁', `(Σv₁)₁ = ${f4(Cv[0])}, λ₁v₁₁ = ${f4(st.F.vals[0] * v1[0])}`, Math.abs(Cv[0] - st.F.vals[0] * v1[0]) < 1e-6 * (1 + Math.abs(Cv[0]))],
        ['Orthonormal axes', '‖v₁‖ = 1 and v₁·v₂ = 0', `‖v₁‖ = ${f4(Math.hypot(...v1))}, v₁·v₂ = ${fmtN(dot(v1, v2), 2)}`, Math.abs(Math.hypot(...v1) - 1) < 1e-9 && (st.d < 2 || Math.abs(dot(v1, v2)) < 1e-9)],
        ['Variance adds up', 'Σλ = total variance = trace Σ', `${f4(st.tot)} = ${f4(tr)}`, Math.abs(st.tot - tr) < 1e-6 * (1 + tr)],
        ['Power iteration', 'finds v₁ (|cos| = 1 with the exact eigenvector)', f ? `|cos| = ${fmtN(Math.abs(dot(f.v, v1)), 8)} after ${f.it} steps` : 'still iterating', f ? Math.abs(Math.abs(dot(f.v, v1)) - 1) < 1e-4 : 'after it converges'],
      ],
      der: [
        { h: '1 · The covariance matrix', li: [`${st.d} × ${st.d}; first row: ${st.C[0].map(f3).join(', ')}`, p.scale ? 'standardised columns: the diagonal is all 1, the rest are correlations' : 'centred columns: the diagonal holds each column’s variance'] },
        { h: '2 · The first axis', li: [`v₁ = (${v1.map(f3).join(', ')})`, `λ₁ = ${f4(st.F.vals[0])}: ${pct(st.F.vals[0] / st.tot)} of the total ${f4(st.tot)}`] },
        { h: `3 · Row 1 in components`, li: [`z₁ = (${st.F.Z[0].map(f2).join(', ')})`, `scores (${st.S[0].slice(0, 3).map(f3).join(', ')}${st.d > 3 ? ', …' : ''})`, `kept ${Math.min(p.k, st.d)}: squared error ${f4(sum(st.S[0].slice(Math.min(p.k, st.d)).map((t) => t * t)))}`] },
      ],
      ex: [['Correlated measurements that mostly say one thing (size, overall ability)', 'Compression and denoising before another method', 'Seeing many-column data in two dimensions'], ['Curved structure (a rolled sheet, a circle)', 'Unscaled columns in different units', 'Directions of high variance that are not the interesting ones']],
    };
  },
  status: (st) => (st.ok ? (st.pw.comp < Math.min(st.d, 3) ? `power iteration: PC${st.pw.comp + 1}, step ${st.pw.it}` : 'components found') : 'no data'),
  statement: (p) => `PCA, ${p.scale ? 'standardised' : 'centred'} columns, keeping ${p.k}`,
});
function quadForm(C, v) { let s = 0; for (let i = 0; i < v.length; i++) for (let j = 0; j < v.length; j++) s += v[i] * C[i][j] * v[j]; return s; }
function matVec(C, v) { return C.map((r) => dot(r, v)); }
function ptCols(st, p) {
  const y = st.T.y, val = y && y.length === st.n ? y : st.S.map((s) => s[0]), lo = Math.min(...val), hi = Math.max(...val);
  return val.map((v) => rgbHex(DIVR(hi > lo ? (v - lo) / (hi - lo) : 0.5)));
}

/* ---------- t-SNE and UMAP ---------- */
const HD_O = [['digits', 'handwritten digits (8 × 8 = 64 numbers each)'], ['clusters', 'five clusters in 10 dimensions'], ['swiss', 'a Swiss roll (3-D)'], ['sphere', 'a sphere in bands (3-D)']];
function condRow(X, i, perp) {
  const n = X.length, D = X.map((x) => d2(X[i], x)), H0 = Math.log(perp); let lo = 0, hi = Infinity, beta = 1, row = [], h = 0;
  for (let it = 0; it < 60; it++) { row = D.map((d, j) => (j === i ? 0 : Math.exp(-d * beta))); const s = Math.max(sum(row), 1e-300); h = Math.log(s) + (beta * sum(row.map((v, j) => v * D[j]))) / s; row = row.map((v) => v / s); if (Math.abs(h - H0) < 1e-5) break; if (h > H0) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; } else { hi = beta; beta = (beta + lo) / 2; } }
  void n; return { beta, h, row };
}
scene({
  id: 'tsne', fam: 'dim', name: 't-SNE and UMAP', title: 't-SNE and UMAP: draw the neighbours, not the distances',
  blurb: 'PCA keeps the large distances and blurs the small ones. <b>t-SNE</b> (van der Maaten and Hinton, 2008) does the opposite: it turns the distances in the data into neighbour probabilities (each point’s Gaussian width set by the <b>perplexity</b>, roughly its number of neighbours), and moves points in the picture until neighbour probabilities there, under a heavy-tailed Student t, match. <b>UMAP</b> (McInnes, Healy and Melville, 2018) builds a fuzzy k-nearest-neighbour graph and pulls along its edges while pushing random pairs apart. Both keep neighbourhoods; neither keeps the sizes of clusters or the distances between them. The 3-D view shows the data itself; slide <i>Blend</i> to watch it flatten into the picture.',
  noData: 'This topic makes its own data (choose it in the setup sheet): digits, clusters, a Swiss roll or a sphere.',
  params: [
    { k: 'data', l: 'Data', t: 'sel', o: HD_O, def: 'digits' },
    { k: 'n', l: 'Points', t: 'int', min: 60, max: 400, def: 250 },
    { k: 'method', l: 'Method', t: 'sel', o: [['tsne', 't-SNE'], ['umap', 'UMAP-style graph layout']], def: 'tsne' },
    { k: 'perp', l: 'Perplexity', t: 'num', min: 2, max: 80, step: 1, def: 25, vis: (p) => p.method === 'tsne' },
    { k: 'nn', l: 'Neighbours k', t: 'int', min: 3, max: 50, def: 15, vis: (p) => p.method === 'umap' },
    { k: 'minDist', l: 'Minimum distance', t: 'sel', o: [['0.05', '0.05 (tight clumps)'], ['0.1', '0.1'], ['0.25', '0.25'], ['0.5', '0.5'], ['0.8', '0.8 (spread out)']], def: '0.1', vis: (p) => p.method === 'umap' },
    { k: 'iters', l: 'Iterations', t: 'int', min: 50, max: 1500, def: 500 },
    { k: 'seed', l: 'Random start', t: 'int', min: 1, max: 99, def: 1 },
    { k: 'blend', l: 'Blend the 3-D view into the picture', t: 'num', min: 0, max: 1, step: 0.01, def: 0, g: 'disp', live: true },
    { k: 'graph', l: 'Draw the neighbour graph (3-D)', t: 'bool', def: false, g: 'disp', live: true },
    { k: 'thumbs', l: 'Show digit thumbnails', t: 'bool', def: true, g: 'disp', live: true, vis: (p) => p.data === 'digits' },
  ],
  anim: 'step', rate: 9,
  init(p) {
    const D = genHD(p.data, p.n, 9), X = D.X, n = X.length, st = { id: ++MKID, X, y: D.y, n, it: 0 };
    const F = X[0].length === 3 ? null : pcaFit(X, false), P3 = X.map((x) => (F ? F.score(x, 3) : x.slice())), m = Math.max(1e-9, ...P3.flat().map(Math.abs));
    st.P3 = P3.map((q) => q.map((t) => (t * 2) / m)); st.pc2 = F ? X.map((x) => F.score(x, 2)) : X.map((x) => [x[0], x[1]]);
    const nnX = X.map((x, i) => X.map((z, j) => [d2(x, z), j]).filter((t) => t[1] !== i).sort((a, b) => a[0] - b[0]));
    st.nnSet = nnX.map((a) => new Set(a.slice(0, 7).map((t) => t[1])));
    const E = new Set(); st.edges = []; nnX.forEach((a, i) => a.slice(0, 3).forEach(([, j]) => { const k = i < j ? i + ',' + j : j + ',' + i; if (!E.has(k)) { E.add(k); st.edges.push([i, j]); } }));
    if (p.method === 'tsne') { st.T = tsneInit(X, { perp: p.perp, seed: p.seed }); st.Y = st.T.Y; } else { st.U = umapInit(X, { k: p.nn, minDist: +p.minDist, seed: p.seed, epochs: p.iters }); st.Y = st.U.Y; }
    st.trP = keepNN(st, st.pc2); st.tr = [[0, keepNN(st, st.Y)]]; st.el = [];
    if (p.data === 'digits') st.thumb = range(n).filter((i) => i % Math.max(1, Math.round(n / 40)) === 0);
    return st;
  },
  step(st, p) {
    if (st.it >= p.iters) return false;
    if (st.T) tsneStep(st.T); else umapEpoch(st.U);
    st.it++; st.k = st.it; st.id = ++MKID;
    if (st.it % 20 === 0 || st.it === p.iters) st.tr.push([st.it, keepNN(st, st.Y)]);
    if (st.U && (st.it % 5 === 0 || st.it === 1)) { const r = st.U.r, Y = st.Y; let a = 0, b = 0; for (const [i, j] of st.edges) a += Math.sqrt(d2(Y[i], Y[j])); for (let t = 0; t < 300; t++) b += Math.sqrt(d2(Y[r.int(st.n)], Y[r.int(st.n)])); st.el.push([st.it, a / st.edges.length, b / 300]); }
    if (st.it >= p.iters) return false;
  },
  ax3: () => null, cam: () => ({ th: -1.0, ph: 1.05, r: 9.2, tz: 0 }), camKey: () => 'hd',
  layout: (p) => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: p.data === 'swiss' || p.data === 'sphere' ? 'The data in its own three dimensions' : 'The data seen through its first three principal components', map: `The ${p.method === 'tsne' ? 't-SNE' : 'UMAP-style'} picture: colours are the true groups, which the method never sees` },
    map: {
      dom: (pp, st) => { const R = st && st.Y ? niceR(st.Y) : 1; return { x0: -R, x1: R, y0: -R, y1: R }; }, equal: true, labels: ['', ''], axes: false,
      read: (st, pp, x, y) => { if (!st.Y) return ''; let b = 0, bd = Infinity; st.Y.forEach((q, i) => { const d = (q[0] - x) ** 2 + (q[1] - y) ** 2; if (d < bd) { bd = d; b = i; } }); return `point ${b + 1}: ${grpName(pp.data, st.y[b])}${pp.data === 'digits' ? ' ' + imgTag(st.X[b], 8, 8, { px: 32, lo: 0, hi: 1 }) : ''}`; },
      draw(c, pl, st, pp) {
        drawPts(c, pl, st.Y.map((q, i) => [q[0], q[1], st.y[i]]), { r: 3.6 });
        if (pp.data === 'digits' && pp.thumbs && st.thumb) {
          const dk = isDark(); if (!st.thc) st.thc = {};
          for (const i of st.thumb) { let cv = st.thc[i + '' + dk]; if (!cv) { cv = document.createElement('canvas'); cv.width = 8; cv.height = 8; const x = cv.getContext('2d'), im = x.createImageData(8, 8); st.X[i].forEach((v, k) => { const q = dk ? 30 + 225 * v : 252 - 232 * v; im.data[k * 4] = im.data[k * 4 + 1] = im.data[k * 4 + 2] = q; im.data[k * 4 + 3] = 235; }); x.putImageData(im, 0, 0); st.thc[i + '' + dk] = cv; }
            const X = pl.sx(st.Y[i][0]), Y = pl.sy(st.Y[i][1]); c.imageSmoothingEnabled = false; c.drawImage(cv, X - 11, Y - 11, 22, 22); c.strokeStyle = KC(st.y[i]); c.lineWidth = 1.6; c.strokeRect(X - 11, Y - 11, 22, 22); }
        }
      },
    },
  }),
  d3(V, st, p) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, R = niceR(st.Y), b = p.blend, pos = st.P3.map((q, i) => [q[0] * (1 - b) + (st.Y[i][0] / R) * 2.4 * b, q[1] * (1 - b) + (st.Y[i][1] / R) * 2.4 * b, q[2] * (1 - b)]);
    V.box(g, [0, 0, -2.35], [5, 5, 0.02], baseHex(), { opacity: 0.35 });
    if (p.graph) lines3(V, g, st.edges.map(([i, j]) => [pos[i], pos[j], st.y[i] === st.y[j] ? KC(st.y[i]) : ink3(), st.y[i] === st.y[j] ? 0.55 : 0.8]));
    balls3(V, g, pos.map((q, i) => ({ p: q, c: KC(st.y[i]), r: 0.06 })), { picks: pos.map((_, i) => 'p:' + i) });
  },
  hover3: (st, p, id) => (id && id.startsWith('p:') ? `point ${+id.slice(2) + 1}: ${grpName(p.data, st.y[+id.slice(2)])}` : ''),
  legend: (st, p) => { const k = Math.max(...st.y) + 1; return swatches(range(k).map((j) => [KC(j), grpName(p.data, j)])); },
  hint: 'Hover the picture to see which point it is · slide Blend in the setup sheet · drag the 3-D view to turn it',
  tiles(st, p) {
    const tr = st.tr[st.tr.length - 1][1];
    return [{ l: st.T ? 'Iteration' : 'Epoch', v: `${st.it} / ${p.iters}`, s: st.T ? (st.it < st.T.exIt ? `early exaggeration ×${st.T.exag}: clusters form first` : 'fine-tuning') : `learning rate ${f2(Math.max(0.02, 1 - st.it / p.iters))}` }, { l: 'Neighbours kept', v: pct(tr, 0), s: 'share of each point’s 7 nearest neighbours in the data that are among its 7 nearest in the picture' }, { l: 'PCA keeps', v: pct(st.trP, 0), s: 'the same score for the first two principal components' }, st.T ? { l: 'KL divergence', v: st.T.kl.length ? f3(st.T.kl[st.T.kl.length - 1]) : '–', s: 'what t-SNE minimises' } : { l: 'Graph edges', v: String(st.U.edges.length), s: `fuzzy ${st.U.k}-nearest-neighbour graph` }, { l: 'Data', v: `${st.n} × ${st.X[0].length}`, s: 'points × dimensions' }];
  },
  charts(st, p) {
    const c2 = { title: 'Neighbours kept, against PCA', series: [{ name: p.method === 'tsne' ? 't-SNE' : 'UMAP', color: SC(0), data: st.tr, marks: true }, { name: 'PCA (2 components)', color: SC(3), data: [[0, st.trP], [p.iters, st.trP]], dash: '6 4' }], xlab: 'iteration', ylab: 'share kept', y0: 0, y1: 1 };
    if (st.T) return { c1: { title: 'KL(P ‖ Q) falls as the picture improves', series: [{ name: 'KL divergence', color: SC(0), data: st.T.kl.map((v, i) => [i + 1, v]) }], xlab: 'iteration', ylab: 'KL', vlines: [{ x: st.T.exIt, color: themeCols().pop }], y0: 0 }, c2 };
    return { c1: { title: 'Attraction along edges, repulsion between random pairs', series: [{ name: 'graph edges: mean length', color: SC(0), data: st.el.map((e) => [e[0], e[1]]) }, { name: 'random pairs: mean distance', color: SC(2), data: st.el.map((e) => [e[0], e[2]]) }], xlab: 'epoch', ylab: 'distance in the picture', y0: 0 }, c2 };
  },
  notes(st, p) {
    const tr = st.tr[st.tr.length - 1][1];
    return `<p>The picture keeps <b>${pct(tr, 0)}</b> of each point’s nearest neighbours; the first two principal components keep ${pct(st.trP, 0)}.</p><p>${p.method === 'tsne' ? `Perplexity ${p.perp} is roughly how many neighbours each point listens to: small values give many small clumps, large values fewer, rounder ones.` : `k = ${p.nn} neighbours sets how local the graph is; minimum distance ${p.minDist} sets how tightly points may pack.`} Do not read sizes or gaps: a tight cluster and a loose one can come out the same size, and the distance between two clusters means little.${p.data === 'swiss' ? ' The Swiss roll is a flat sheet rolled up: a neighbour method can unroll it, PCA cannot.' : ''}</p>`;
  },
  theory(st, p) {
    if (st.T) {
      const c = condRow(st.X, 0, Math.min(p.perp, (st.n - 1) / 3)), top = c.row.map((v, j) => [v, j]).sort((a, b) => b[0] - a[0]).slice(0, 4), Ps = (() => { let s = 0; for (let i = 0; i < st.n * st.n; i++) s += st.T.P[i]; return s; })(), kl = st.T.kl.length ? st.T.kl[st.T.kl.length - 1] : NaN;
      return {
        def: 'p<sub>j|i</sub> = exp(−‖x<sub>i</sub> − x<sub>j</sub>‖² β<sub>i</sub>) / Σ<sub>k≠i</sub> exp(−‖x<sub>i</sub> − x<sub>k</sub>‖² β<sub>i</sub>), with β<sub>i</sub> chosen so that 2<sup>H(P<sub>i</sub>)</sup> = perplexity; p<sub>ij</sub> = (p<sub>j|i</sub> + p<sub>i|j</sub>)/2n. In the picture q<sub>ij</sub> = (1 + ‖y<sub>i</sub> − y<sub>j</sub>‖²)<sup>−1</sup> / Σ<sub>k≠l</sub>(1 + ‖y<sub>k</sub> − y<sub>l</sub>‖²)<sup>−1</sup>. Minimise KL(P‖Q) = Σ p<sub>ij</sub> log(p<sub>ij</sub>/q<sub>ij</sub>) by gradient descent: ∂KL/∂y<sub>i</sub> = 4 Σ<sub>j</sub> (p<sub>ij</sub> − q<sub>ij</sub>)(y<sub>i</sub> − y<sub>j</sub>)(1 + ‖y<sub>i</sub> − y<sub>j</sub>‖²)<sup>−1</sup>. The heavy tail of the t lets moderately distant points sit far apart, which opens gaps between clusters.',
        ax: [
          ['Probabilities', 'Σ p_ij = 1', fmtN(Ps, 6), Math.abs(Ps - 1) < 1e-6],
          ['Perplexity', 'each point’s Gaussian is tuned to the perplexity', `point 1: 2^H = ${f3(Math.exp(c.h))} (target ${f3(Math.min(p.perp, (st.n - 1) / 3))})`, Math.abs(Math.exp(c.h) / Math.min(p.perp, (st.n - 1) / 3) - 1) < 0.01],
          ['KL ≥ 0', 'the divergence is never negative', f4(kl), Number.isFinite(kl) ? kl >= -1e-9 : 'after the first step'],
        ],
        der: [
          { h: '1 · Point 1 listens to its neighbours', li: [`β₁ = ${f3(c.beta)} (Gaussian width σ = ${f3(1 / Math.sqrt(2 * c.beta))})`, `strongest p<sub>j|1</sub>: ${top.map(([v, j]) => `point ${j + 1} (${grpName(p.data, st.y[j])}) ${f3(v)}`).join(', ')}`] },
          { h: '2 · The picture', li: [`iteration ${st.it}: KL = ${f4(kl)}`, `early exaggeration multiplies P by ${st.T.exag} for the first ${st.T.exIt} iterations so that clusters form before they settle`] },
        ],
        ex: [['Seeing clusters in many-dimensional data (cells, documents, images)', 'Local structure: who is close to whom'], ['Global layout: distances between clusters, cluster sizes', 'n² cost (exact version); different runs differ', 'Not a model: new points cannot be placed without rerunning']],
      };
    }
    const U = st.U, e0 = U.edges.filter((e) => e[0] === 0 || e[1] === 0).sort((a, b) => b[2] - a[2]);
    const mx = range(st.n).map(() => 0); U.edges.forEach(([a, b, w]) => { mx[a] = Math.max(mx[a], w); mx[b] = Math.max(mx[b], w); });
    return {
      def: 'For each point, ρ<sub>i</sub> = distance to its nearest neighbour and σ<sub>i</sub> chosen so that Σ<sub>j∈kNN(i)</sub> exp(−(d<sub>ij</sub> − ρ<sub>i</sub>)/σ<sub>i</sub>) = log₂ k. Edge weights w<sub>j|i</sub> = exp(−(d<sub>ij</sub> − ρ<sub>i</sub>)/σ<sub>i</sub>), symmetrised as a fuzzy union w = a + b − ab. In the picture, similarity 1/(1 + a‖y<sub>i</sub> − y<sub>j</sub>‖<sup>2b</sup>) with a, b set by the minimum distance. Minimise the cross-entropy between the two by stochastic gradient descent: edges are sampled in proportion to their weight and pull their ends together; for each, a few random points push away.',
      ax: [
        ['Strongest edge', 'every point’s nearest neighbour gets weight 1', `smallest of the per-point maxima: ${f3(Math.min(...mx))}`, Math.min(...mx) > 1 - 1e-9],
        ['Fuzzy union', 'weights stay between 0 and 1', `max ${f3(Math.max(...U.edges.map((e) => e[2])))}`, U.edges.every((e) => e[2] >= 0 && e[2] <= 1 + 1e-9)],
      ],
      der: [
        { h: '1 · Point 1 in the graph', li: [`${e0.length} edges; the strongest: ${e0.slice(0, 4).map(([a, b, w]) => `point ${(a === 0 ? b : a) + 1} (${grpName(p.data, st.y[a === 0 ? b : a])}) ${f3(w)}`).join(', ')}`] },
        { h: '2 · The layout', li: [`epoch ${st.it} of ${p.iters}; a = ${U.a}, b = ${U.b} for minimum distance ${p.minDist}`, 'the learning rate falls linearly to zero, freezing the picture'] },
      ],
      ex: [['Large data (it scales far better than exact t-SNE)', 'Keeps somewhat more of the global layout', 'Can place new points with the learned graph'], ['Distances between clusters still not to be trusted', 'Many knobs (k, minimum distance)', 'Results vary with the random start']],
    };
  },
  status: (st, p) => `${p.method === 'tsne' ? 'iteration' : 'epoch'} ${st.it} of ${p.iters}`,
  statement: (p) => `${p.method === 'tsne' ? `t-SNE, perplexity ${p.perp}` : `UMAP-style, k = ${p.nn}, min. distance ${p.minDist}`}, ${p.n} points`,
});
function keepNN(st, Y) { const n = Y.length; let s = 0; for (let i = 0; i < n; i++) { const b = Y.map((y, j) => [d2(Y[i], y), j]).filter((t) => t[1] !== i).sort((a, c) => a[0] - c[0]).slice(0, 7); for (const [, j] of b) if (st.nnSet[i].has(j)) s++; } return s / (7 * n); }
function grpName(data, k) { return data === 'digits' ? 'digit ' + k : data === 'swiss' ? 'band ' + (k + 1) + ' along the roll' : data === 'sphere' ? ['top cap', 'upper band', 'lower band', 'bottom cap'][k] || 'band ' + k : 'cluster ' + (k + 1); }

/* ---------- autoencoders ---------- */
const AE_SETS = [['all', 'all ten digits'], ['017', 'digits 0, 1 and 7'], ['358', 'digits 3, 5 and 8 (alike)'], ['04', 'digits 0 to 4']];
const aeDigits = (s) => (s === '017' ? [0, 1, 7] : s === '358' ? [3, 5, 8] : s === '04' ? [0, 1, 2, 3, 4] : range(10));
function aeFn(f) { return f === 'lin' ? (v) => v : f === 'sig' ? sigm : actFn(f); }
function aeRun(N, X, from, to, act) {
  let H = X;
  for (let k = from; k < to; k++) {
    const l = N.L[k], a = l.W.r, b = l.W.c, W = l.W.d, B = l.b.d, f = aeFn(k === N.L.length - 1 ? (act === 'lin' ? 'lin' : 'sig') : k === 1 ? 'lin' : act);
    H = H.map((x) => { const o = new Float64Array(b); for (let j = 0; j < b; j++) o[j] = B[j]; for (let i = 0; i < a; i++) { const v = x[i]; if (!v) continue; for (let j = 0; j < b; j++) o[j] += v * W[i * b + j]; } for (let j = 0; j < b; j++) o[j] = f(o[j]); return o; });
  }
  return H;
}
function aeKnn(Ztr, ytr, Zte, yte) { if (!Zte.length) return NaN; let ok = 0; Zte.forEach((z, i) => { const nb = Ztr.map((q, j) => [d2(z, q), ytr[j]]).sort((a, b) => a[0] - b[0]).slice(0, 5), cnt = {}; nb.forEach(([, c]) => (cnt[c] = (cnt[c] || 0) + 1)); const best = +Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a])[0]; if (best === yte[i]) ok++; }); return ok / Zte.length; }
scene({
  id: 'autoenc', fam: 'dim', name: 'Autoencoder', title: 'Autoencoders: squeeze every picture through a few numbers and back',
  blurb: 'A network learns to copy its input to its output through a narrow <b>bottleneck</b> (Rumelhart, Hinton and Williams, 1986; Hinton and Salakhutdinov, 2006). The encoder squeezes each 8 × 8 digit (64 numbers) into a <b>code</b> of two or three; the decoder rebuilds the picture from the code alone. With no activations it can only learn the same flat subspace as PCA; with them it can bend. The 3-D view lays the decoder’s output over the code plane: every tile is the picture that spot of the code space stands for, and the coloured points above are the digits’ codes.',
  noData: 'This topic makes its own handwritten digits (8 × 8 pixels); choose which digits in the setup sheet.',
  params: [
    { k: 'set', l: 'Digits', t: 'sel', o: AE_SETS, def: 'all' },
    { k: 'code', l: 'Code size (bottleneck)', t: 'sel', o: [['2', '2 numbers'], ['3', '3 numbers']], def: '2' },
    { k: 'hid', l: 'Hidden units (each side)', t: 'int', min: 4, max: 64, def: 32 },
    { k: 'act', l: 'Activation', t: 'sel', o: [['tanh', 'tanh'], ['relu', 'ReLU'], ['lin', 'none (linear: the same subspace as PCA)']], def: 'tanh' },
    { k: 'lr', l: 'Learning rate (Adam)', t: 'num', min: 0.0005, max: 0.05, log: true, def: 0.01 },
    { k: 'noise', l: 'Input noise (denoising)', t: 'num', min: 0, max: 0.5, step: 0.01, def: 0 },
    { k: 'epochs', l: 'Epochs (at most)', t: 'int', min: 10, max: 1000, def: 300 },
    { k: 'wseed', l: 'Starting weights', t: 'int', min: 1, max: 99, def: 1 },
  ],
  anim: 'step', rate: 5,
  views: (p) => [['man', 'Decoded images over the code space'], ['rec', 'Inputs, codes and reconstructions']],
  init(p) {
    const D = genDigits(300, { seed: 5, noise: 0.06, digits: aeDigits(p.set) }), te = splitIdx(D.X.length, 0.2, 3), k = +p.code;
    const tr = range(D.X.length).filter((i) => !te[i]), ts = range(D.X.length).filter((i) => te[i]);
    const N = mlpMake([64, p.hid, k, p.hid, 64], p.act === 'lin' ? 'tanh' : p.act, p.wseed), opt = new Optim(N.params, { kind: 'adam', lr: p.lr });
    const st = { id: ++MKID, X: D.X, y: D.y, tr, ts, kc: k, N, opt, ep: 0, hist: [], r: makeRng(p.wseed + 7) };
    const F = pcaFit(tr.map((i) => D.X[i]), false), rec = (x) => F.back(F.score(x, k)), mseOf_ = (idx) => mean(idx.map((i) => mean(rec(D.X[i]).map((v, j) => (v - D.X[i][j]) ** 2))));
    st.pcaTr = mseOf_(tr); st.pcaTe = mseOf_(ts); st.pcaZ = D.X.map((x) => F.score(x, k));
    st.pcaKnn = aeKnn(tr.map((i) => st.pcaZ[i]), tr.map((i) => D.y[i]), ts.map((i) => st.pcaZ[i]), ts.map((i) => D.y[i]));
    aeEval(st, p); return st;
  },
  step(st, p) {
    if (st.ep >= p.epochs) return false;
    const idx = st.r.perm(st.tr.length).map((t) => st.tr[t]), B = 30;
    for (let b = 0; b < idx.length; b += B) {
      const bi = idx.slice(b, b + B), X = mxOf(bi.map((i) => (p.noise > 0 ? st.X[i].map((v) => clamp(v + p.noise * st.r.norm(), 0, 1)) : st.X[i]))), tgt = new Float64Array(bi.length * 64);
      bi.forEach((i, r) => st.X[i].forEach((v, j) => (tgt[r * 64 + j] = v)));
      let h = X; st.N.L.forEach((l, k) => { h = AD.act(AD.add(AD.mm(h, l.W), l.b), k === st.N.L.length - 1 ? (p.act === 'lin' ? 'lin' : 'sig') : k === 1 ? 'lin' : p.act); });
      const L = AD.mse(h, tgt); st.opt.zero(); backward(L); st.opt.step();
    }
    st.ep++; st.k = st.ep; aeEval(st, p); st.id = ++MKID;
    if (st.ep >= p.epochs) return false;
  },
  ax3: () => null,
  cam: (p) => ((S.view.autoenc || 'man') === 'rec' ? { th: -Math.PI / 2, ph: 0.75, r: 9.5, tz: 0 } : +p.code === 3 ? { th: -1.0, ph: 1.0, r: 9.5, tz: 0 } : { th: -Math.PI / 2, ph: 0.62, r: 9.6, tz: 0.4 }),
  camKey: (p) => (S.view.autoenc || 'man') + p.code,
  layout: (p) => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: (S.view.autoenc || 'man') === 'rec' ? 'Ten held-out digits (front), their codes (bars) and what the decoder rebuilds from the codes alone (back)' : +p.code === 3 ? 'The 3-number codes of the digits' : 'Each tile is the decoder’s picture for that spot of the code space; the points above are the codes of the digits', map: 'The code space: where the encoder puts each digit (hollow = held out). Hover to decode any spot' },
    map: {
      dom: (pp, st) => { if (!st || !st.Z) return { x0: -1, x1: 1, y0: -1, y1: 1 }; const b = aeBox(st); return { x0: b[0], x1: b[1], y0: b[2], y1: b[3] }; }, labels: ['code 1', 'code 2'],
      read: (st, pp, x, y) => { const z = [x, y]; if (st.kc === 3) z.push(0); const im = aeRun(st.N, [z], 2, 4, pp.act)[0]; return `code (${f2(x)}, ${f2(y)}${st.kc === 3 ? ', 0' : ''}) decodes to ${imgTag(Array.from(im), 8, 8, { px: 40, lo: 0, hi: 1 })}`; },
      draw(c, pl, st) { const te = new Set(st.ts); drawPts(c, pl, st.Z.map((z, i) => [z[0], z[1], st.y[i]]), { hollow: (i) => te.has(i), r: 3.6 }); },
    },
  }),
  d3(V, st, p) {
    if (!V.setKey(mkey(st) + (S.view.autoenc || 'man') + isDark())) return;
    const g = V.stat, vw = S.view.autoenc || 'man';
    if (vw === 'rec') {
      const pick = [...new Set(st.ts.map((i) => st.y[i]))].map((d) => st.ts.find((i) => st.y[i] === d)).slice(0, 10), Xr = aeRun(st.N, pick.map((i) => st.X[i]), 0, 4, p.act), Zc = aeRun(st.N, pick.map((i) => st.X[i]), 0, 2, p.act), m = Math.max(1e-9, ...st.Z.flat().map(Math.abs));
      pick.forEach((i, t) => { const x = (t - (pick.length - 1) / 2) * 0.95; tile3(V, g, st.X[i], 8, 8, [x, -1.6, 0], 0.8, { tint: hexRGB(KC(st.y[i])) }); tile3(V, g, Array.from(Xr[t]), 8, 8, [x, 1.6, 0], 0.8);
        Array.from(Zc[t]).forEach((v, j) => { const h = (v / m) * 0.9, xx = x + (j - (st.kc - 1) / 2) * 0.22; V.box(g, [xx, 0, h / 2], [0.16, 0.16, Math.max(0.01, Math.abs(h))], hexN(SC(j)), { opacity: 0.95 }); });
        lines3(V, g, [[[x, -1.2, 0], [x, -0.25, 0], ink3(), 0.6], [[x, 0.25, 0], [x, 1.2, 0], ink3(), 0.6]]); });
      V.label(g, 'input', [-(pick.length / 2) * 0.95 - 0.7, -1.6, 0], ink2(), { ui: true, size: 1.2 }); V.label(g, 'code', [-(pick.length / 2) * 0.95 - 0.7, 0, 0], ink2(), { ui: true, size: 1.2 }); V.label(g, 'output', [-(pick.length / 2) * 0.95 - 0.7, 1.6, 0], ink2(), { ui: true, size: 1.2 });
      return;
    }
    const b = aeBox(st), W = 4.8, Xw = (v) => ((v - b[0]) / (b[1] - b[0]) - 0.5) * W, Yw = (v) => ((v - b[2]) / (b[3] - b[2]) - 0.5) * W;
    if (st.kc === 2) {
      const G = 10, cells = []; for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) cells.push([b[0] + ((i + 0.5) / G) * (b[1] - b[0]), b[2] + ((j + 0.5) / G) * (b[3] - b[2])]);
      const ims = aeRun(st.N, cells, 2, 4, p.act); cells.forEach((cz, t) => tile3(V, g, Array.from(ims[t]), 8, 8, [Xw(cz[0]), Yw(cz[1]), 0], (W / G) * 0.94));
      balls3(V, g, st.Z.map((z, i) => ({ p: [Xw(z[0]), Yw(z[1]), 0.7], c: KC(st.y[i]), r: 0.045 })), { picks: st.Z.map((_, i) => 'p:' + i) });
      V.box(g, [0, 0, 0.7], [W, W, 0.004], baseHex(), { opacity: 0.12 });
    } else {
      const m = Math.max(1e-9, ...st.Z.flat().map(Math.abs)), s = 2.2 / m;
      V.box(g, [0, 0, -2.4], [4.8, 4.8, 0.02], baseHex(), { opacity: 0.35 });
      balls3(V, g, st.Z.map((z, i) => ({ p: z.map((t) => t * s), c: KC(st.y[i]), r: 0.06 })), { picks: st.Z.map((_, i) => 'p:' + i) });
    }
  },
  hover3: (st, p, id) => { if (!id || !id.startsWith('p:')) return ''; const i = +id.slice(2); return `digit ${st.y[i]} · code (${Array.from(st.Z[i]).map(f2).join(', ')}) ${imgTag(st.X[i], 8, 8, { px: 32, lo: 0, hi: 1 })}`; },
  legend: (st) => swatches([...new Set(st.y)].sort((a, b) => a - b).map((d) => [KC(d), 'digit ' + d])) + '<span>○ held out</span>',
  hint: 'Hover the code space to decode any spot · switch views above the 3-D picture · drag the 3-D view to turn it',
  tiles(st, p) {
    const h = st.hist[st.hist.length - 1];
    return [{ l: 'Epoch', v: `${st.ep} / ${p.epochs}`, s: `${st.tr.length} training digits, batches of 30` }, { l: 'Reconstruction error', v: f4(h[1]), s: `mean squared, per pixel (held out: ${f4(h[2])})` }, { l: `PCA with ${st.kc} components`, v: f4(st.pcaTr), s: `held out ${f4(st.pcaTe)}; ${h[1] < st.pcaTr ? 'the network does better' : 'PCA does better so far'}` }, { l: 'Digits told apart by code', v: pct(st.knn, 0), s: `5-nearest-neighbour accuracy on held-out codes (PCA: ${pct(st.pcaKnn, 0)})` }, { l: 'Parameters', v: String(nParams(st.N)), s: `64 → ${p.hid} → ${st.kc} → ${p.hid} → 64` }];
  },
  charts(st, p) {
    const pick = [...new Set(st.ts.map((i) => st.y[i]))].map((d) => st.ts.find((i) => st.y[i] === d)).slice(0, 10), R = aeRun(st.N, pick.map((i) => st.X[i]), 0, 4, p.act), w = 52;
    let svg = `<svg viewBox="0 0 ${pick.length * w + 70} 128" role="img"><text x="0" y="34" class="mt tick">input</text><text x="0" y="96" class="mt tick">output</text>`;
    pick.forEach((i, t) => { svg += `<image x="${70 + t * w}" y="8" width="44" height="44" href="${imgURL(st.X[i], 8, 8, { lo: 0, hi: 1 })}" style="image-rendering:pixelated"/><image x="${70 + t * w}" y="70" width="44" height="44" href="${imgURL(Array.from(R[t]), 8, 8, { lo: 0, hi: 1 })}" style="image-rendering:pixelated"/>`; });
    svg += '</svg>';
    return { c1: { title: 'Reconstruction error against PCA', series: [{ name: 'training', color: SC(0), data: st.hist.map((h) => [h[0], h[1]]) }, { name: 'held out', color: SC(2), data: st.hist.map((h) => [h[0], h[2]]) }, { name: `PCA, ${st.kc} components`, color: SC(3), data: [[0, st.pcaTr], [Math.max(1, st.ep), st.pcaTr]], dash: '6 4' }], xlab: 'epoch', ylab: 'mean squared error', ylog: true },
      c2: { title: 'Held-out digits and their reconstructions', svg } };
  },
  notes(st, p) { const h = st.hist[st.hist.length - 1]; return `<p>Each picture of 64 numbers passes through <b>${st.kc}</b>. The network’s error is ${f4(h[1])} against PCA’s ${f4(st.pcaTr)} with the same ${st.kc} numbers${p.act === 'lin' ? ': a linear network can at best match PCA, since both can only learn a flat subspace' : h[1] < st.pcaTr ? ': the bends in the network beat the flat subspace' : ''}.</p><p>Hover the code space: every spot decodes to a picture, so the space between the clusters shows blends of digits. ${p.noise > 0 ? 'With input noise the network learns to remove noise it never sees in its target (a denoising autoencoder).' : 'A variational autoencoder (Kingma and Welling, 2013) makes this space smooth enough to generate new digits.'}</p>`; },
  theory(st, p) {
    const x = st.X[st.tr[0]], z = Array.from(aeRun(st.N, [x], 0, 2, p.act)[0]), xr = Array.from(aeRun(st.N, [z], 2, 4, p.act)[0]), e = mean(xr.map((v, j) => (v - x[j]) ** 2)), h = st.hist[st.hist.length - 1];
    return {
      def: 'Encoder z = f(x) = W<sub>2</sub>ᵀ σ(W<sub>1</sub>ᵀx + b<sub>1</sub>) + b<sub>2</sub> (k numbers); decoder x̂ = g(z) = s(W<sub>4</sub>ᵀ σ(W<sub>3</sub>ᵀz + b<sub>3</sub>) + b<sub>4</sub>) with s the logistic function (pixels lie in 0…1). Train all weights to minimise the mean squared error (1/64) Σ<sub>j</sub>(x̂<sub>j</sub> − x<sub>j</sub>)² by back-propagation. Denoising: feed x + noise, still compare with x. With every σ and s the identity, x̂ is a rank-k linear map of x, so the best it can do is PCA’s error with k components.',
      ax: [
        ['The PCA bound', 'a linear autoencoder cannot beat PCA on its training data', `${f4(h[1])} ≥ ${f4(st.pcaTr)}`, p.act === 'lin' ? h[1] >= st.pcaTr - 1e-6 : 'only for the linear network'],
        ['Bottleneck', 'everything the decoder knows passes through k numbers', `${st.kc} numbers for 64 pixels`, true],
      ],
      der: [
        { h: `1 · Encode a training ${st.y[st.tr[0]]}`, li: [`64 pixels → ${p.hid} hidden units → code z = (${z.map(f3).join(', ')})`] },
        { h: '2 · Decode', li: [`z → ${p.hid} hidden units → 64 pixels`, `squared error per pixel ${f4(e)}`] },
        { h: '3 · Learn', li: ['the error’s gradient flows back through the decoder, the code and the encoder', `epoch ${st.ep}: training error ${f4(h[1])}, held out ${f4(h[2])}`] },
      ],
      ex: [['Compression and denoising', 'Learned features for another model; anomaly detection (large reconstruction error)', 'With a variational code: generating new examples'], ['A code space with gaps and odd shapes', 'Nothing forces the code to be meaningful', 'Can learn to copy if the bottleneck is too wide']],
    };
  },
  status: (st) => `epoch ${st.ep} · error ${f4(st.hist[st.hist.length - 1][1])}`,
  statement: (p) => `autoencoder 64 → ${p.hid} → ${p.code} → ${p.hid} → 64, ${p.act === 'lin' ? 'linear' : actName(p.act)}`,
});
function aeEval(st, p) {
  st.Z = aeRun(st.N, st.X, 0, 2, p.act).map((z) => Array.from(z));
  const R = aeRun(st.N, st.Z, 2, 4, p.act), e = (i) => { let s = 0; for (let j = 0; j < 64; j++) s += (R[i][j] - st.X[i][j]) ** 2; return s / 64; };
  st.hist.push([st.ep, mean(st.tr.map(e)), mean(st.ts.map(e))]);
  if (st.ep % 10 === 0 || st.ep === p.epochs || st.knn === undefined) st.knn = aeKnn(st.tr.map((i) => st.Z[i]), st.tr.map((i) => st.y[i]), st.ts.map((i) => st.Z[i]), st.ts.map((i) => st.y[i]));
}
function aeBox(st) { let a = Infinity, b = -Infinity, c = Infinity, d = -Infinity; for (const z of st.Z) { a = Math.min(a, z[0]); b = Math.max(b, z[0]); c = Math.min(c, z[1]); d = Math.max(d, z[1]); } const px = (b - a) * 0.08 + 1e-6, py = (d - c) * 0.08 + 1e-6; return [a - px, b + px, c - py, d + py]; }

addCases(
  { id: 'pca-body', sid: 'pca', pb: { tab: 'body' }, p: { scale: true, k: 2, seed: 3 }, play: true, speed: 30, xp: true, title: 'Four measurements, mostly one: size', note: 'Height, arm span, foot length and weight all rise together. Power iteration swings a random arrow (orange) until it points along the longest direction of the cloud: PC1, an overall size score that carries most of the variance. Then it finds PC2 at right angles. Each point drops onto the plane of the first two components (grey stems).' },
  { id: 'pca-scale', sid: 'pca', pb: { tab: 'houses' }, p: { scale: false, k: 2 }, end: true, title: 'Without standardising, big numbers win', note: 'Floor area is measured in tens of square metres, the noise columns in single units. Without standardising, PC1 is almost exactly floor area alone. Switch Standardise on and the components start mixing the columns.' },
  { id: 'pca-swiss', sid: 'pca', pb: { tab: 'swiss' }, p: { scale: false, k: 2, fx: '0', fy: '1', fz: '2' }, end: true, title: 'PCA flattens a Swiss roll instead of unrolling it', note: 'The points lie on a rolled-up sheet. The best flat plane cuts across the roll, so points far apart along the sheet land on top of each other in the picture. Compare t-SNE and UMAP on the same roll.' },
  { id: 'tsne-digits', sid: 'tsne', p: { data: 'digits', n: 250, method: 'tsne', perp: 25, iters: 500 }, play: true, speed: 55, xp: true, title: 't-SNE sorts handwritten digits it was never told about', note: 'Each digit is 64 numbers. t-SNE starts from a tiny random blob; during early exaggeration the clusters pull together, then they spread out. The colours are the true digits, which t-SNE never sees: it finds them from neighbourhoods alone, and keeps far more neighbours than the first two principal components do.' },
  { id: 'umap-digits', sid: 'tsne', p: { data: 'digits', n: 250, method: 'umap', nn: 15, minDist: '0.1', iters: 300, graph: true }, play: true, speed: 55, xp: true, title: 'UMAP lays out the neighbour graph', note: 'UMAP connects each point to its nearest neighbours (the lines in 3-D), then lays the graph flat: edges pull, random pairs push. Edge length falls while random pairs stay far apart.' },
  { id: 'tsne-swiss', sid: 'tsne', p: { data: 'swiss', n: 300, method: 'umap', nn: 12, minDist: '0.25', iters: 400, blend: 0 }, end: true, title: 'Unrolling the Swiss roll', note: 'A neighbour method can unroll the sheet: points next to each other along the roll stay next to each other in the picture. Slide Blend in the setup sheet to morph the roll into the flat picture.' },
  { id: 'tsne-perp', sid: 'tsne', p: { data: 'clusters', n: 250, method: 'tsne', perp: 4, iters: 600 }, end: true, title: 'Perplexity too low: false clumps', note: 'With perplexity 4, each point listens to only a handful of neighbours, so the five real clusters break into many small clumps. Raise it to 30 and they come back as five.' },
  { id: 'ae-digits', sid: 'autoenc', p: { set: 'all', code: '2', hid: 32, act: 'tanh', epochs: 300 }, play: true, speed: 55, xp: true, title: 'An autoencoder builds a map of digits', note: 'Every digit is squeezed into two numbers and rebuilt from them alone. As training goes on the tiles under the code points turn from grey blur into digits, and digits of the same kind gather. Hover the map to decode any spot.' },
  { id: 'ae-linear', sid: 'autoenc', p: { set: 'all', code: '2', hid: 32, act: 'lin', epochs: 300 }, end: true, title: 'A linear autoencoder is PCA in disguise', note: 'With no activations the network can only learn a flat subspace: its error comes down to PCA’s with two components, and no lower.' },
  { id: 'ae-rec', sid: 'autoenc', p: { set: '017', code: '2', hid: 16, act: 'tanh', epochs: 200 }, view: 'rec', end: true, title: 'Inputs, codes and reconstructions', note: 'Held-out 0, 1 and 7: two numbers each are enough to tell them apart and to rebuild them recognisably.' },
);
