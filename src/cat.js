/* =====================================================================
   The catalogue: families of methods, colours and the shared drawing
   helpers (points and decision maps in 2-D; terrains, point clouds,
   bar grids and networks in 3-D; tables and small charts)
   ===================================================================== */
const FAMS = [
  { id: 'fnd', name: 'Foundations', full: 'Training and evaluating models', blurb: 'Gradient descent and its variants on loss surfaces, the bias–variance trade-off, cross-validation, the confusion matrix and its rates, ROC and precision–recall curves, and regularisation paths.' },
  { id: 'reg', name: 'Regression', full: 'Regression: predicting a number', blurb: 'Least squares and its loss bowl, robust losses, polynomial features and overfitting, and the geometry of ridge and lasso penalties.' },
  { id: 'cls', name: 'Classification', full: 'Classification: predicting a class', blurb: 'Logistic regression, k nearest neighbours, naive Bayes, linear and quadratic discriminant analysis, and support vector machines with kernels.' },
  { id: 'ens', name: 'Trees · ensembles', full: 'Decision trees and ensembles', blurb: 'Decision trees grown split by split (CART), random forests that average many trees, AdaBoost and gradient boosting that add them up.' },
  { id: 'nn', name: 'Neural networks', full: 'Neural networks and deep learning', blurb: 'The perceptron, multilayer networks trained by back-propagation, convolution filters and feature maps, recurrent networks and the LSTM, and attention, the core of the transformer.' },
  { id: 'clu', name: 'Clustering', full: 'Clustering: finding groups', blurb: 'k-means and k-means++, hierarchical clustering and its dendrogram, density-based DBSCAN, and Gaussian mixtures fitted by expectation–maximisation.' },
  { id: 'dim', name: 'Embeddings', full: 'Dimensionality reduction and embeddings', blurb: 'Principal component analysis, neighbour embeddings (t-SNE and a UMAP-style layout) and autoencoders that learn a small code.' },
  { id: 'rl', name: 'Reinforcement', full: 'Reinforcement learning', blurb: 'Multi-armed bandits and the exploration dilemma, Q-learning and SARSA in a grid world, and policy gradients.' },
];
const FAM = Object.fromEntries(FAMS.map((f) => [f.id, f]));
const addCases = (...a) => a.forEach((c) => { if (SCN[c.sid]) CASES.push(c); });
const COL = { ok: '#2f9e57', bad: '#d24a3c', warn: '#e0a32b', blue: '#3d7dd8', orange: '#e0892b', green: '#3a9d5d', red: '#d24a3c', purple: '#8b5fc7', teal: '#2ba3a1', gold: '#c9a227', grey: '#8a929c', pink: '#d15b9a', indigo: '#5c6bc0' };
/* one colour per class; optimisers, models and series take the second palette */
const KC = (k) => CATX[((k % CATX.length) + CATX.length) % CATX.length];
const KRGB = CATX.map(hexRGB);
const SPAL = ['#3d7dd8', '#e0892b', '#3a9d5d', '#d24a3c', '#8b5fc7', '#2ba3a1', '#c9a227', '#d15b9a', '#5c6bc0', '#8a929c'];
const SC = (j) => SPAL[((j % SPAL.length) + SPAL.length) % SPAL.length];
const hexN = (c) => parseInt(css3(c).slice(1), 16);
const inkHex = () => (isDark() ? 0xeef2f7 : 0x18211b), ink2Hex = () => (isDark() ? 0xc4ccd8 : 0x445047), ink3Hex = () => (isDark() ? 0x9aa5b5 : 0x66726a);
const ink2 = () => (isDark() ? '#c4ccd8' : '#445047'), ink3 = () => (isDark() ? '#9aa5b5' : '#66726a'), inkC = () => (isDark() ? '#eef2f7' : '#18211b');
const baseHex = () => (isDark() ? 0x2c3646 : 0xe6ece0);
const f2 = (v) => fmtN(v, 2), f3 = (v) => fmtN(v, 3), f4 = (v) => fmtN(v, 4);
const pct = (v, d = 1) => (Number.isFinite(v) ? (100 * v).toFixed(d) + '%' : '–');
const ldot = (c) => `<i class="lg-dot" style="background:${c}"></i>`;
const ord = (n) => n + (n % 100 >= 11 && n % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th');
const short = (s, n = 14) => (s.length > n ? s.slice(0, n - 1) + '…' : s);
const swatches = (list) => list.map(([c, l]) => `<span><i class="lg-dot" style="background:${c}"></i>${l}</span>`).join('');
const clsLegend = (P) => swatches(P.cls.map((c, k) => [KC(k), esc(c)]));
const lineSw = (c, l, dash) => `<span><svg width="26" height="10" aria-hidden="true"><line x1="1" y1="5" x2="25" y2="5" stroke="${c}" stroke-width="2.4"${dash ? ' stroke-dasharray="5 3"' : ''}/></svg>${l}</span>`;
/* while playing, pictures are rebuilt about ten times a second; when paused, at every step */
const liveKey = (st) => (PLAY ? 'p' + Math.floor(performance.now() / 110) : 'k' + (st.k || 0));
const ptsKey = () => pbRev(['pts']) + '|' + isDark();

/* ---------- 2-D: points, decision maps, curves ---------- */
/* the colour of a point of the plane from its class probabilities: the classes' colours mixed, pale where the model is unsure */
function probRGB(pr, out, dark) {
  let r = 0, g = 0, b = 0, mx = 0; const K = pr.length;
  for (let k = 0; k < K; k++) { const c = KRGB[k % KRGB.length], p = pr[k]; r += p * c[0]; g += p * c[1]; b += p * c[2]; if (p > mx) mx = p; }
  const conf = K > 1 ? clamp((mx - 1 / K) / (1 - 1 / K), 0, 1) : 1, a = (dark ? 0.16 : 0.13) + (dark ? 0.42 : 0.4) * conf, bg = dark ? [33, 41, 53] : [250, 251, 246];
  out[0] = bg[0] + (r - bg[0]) * a; out[1] = bg[1] + (g - bg[1]) * a; out[2] = bg[2] + (b - bg[2]) * a; out[3] = 255;
  return out;
}
/* a decision map: fn(x, y) returns class probabilities; cached until key or view changes */
function clsMap(pl, key, fn, q) { const dk = isDark(); pl.raster('cls', key + dk, (x, y, out) => probRGB(fn(x, y), out, dk), q || (PLAY ? 4 : 2)); }
/* the boundary where the predicted class changes, as contour lines of the winning margin */
function clsEdges(c, pl, key, fn, K, col, lw = 1.6) {
  if (K === 2) { const s = pl.contours('e', key, (x, y) => { const p = fn(x, y); return p[1] - p[0]; }, [0], PLAY ? 80 : 150); pl.segs(c, s[0].s, col, lw); return; }
  for (let k = 0; k < K; k++) { const s = pl.contours('e' + k, key, (x, y) => { const p = fn(x, y); let m = -Infinity; for (let j = 0; j < K; j++) if (j !== k) m = Math.max(m, p[j]); return p[k] - m; }, [0], PLAY ? 70 : 120); pl.segs(c, s[0].s, col, lw * 0.85); }
}
function drawPts(c, pl, pts, o = {}) {
  const dark = isDark(), r0 = o.r || (pts.length > 250 ? 3.4 : 4.6), edge = dark ? 'rgba(10,14,20,.7)' : 'rgba(255,255,255,.95)', T = themeCols();
  for (let i = 0; i < pts.length; i++) {
    const q = pts[i], X = pl.sx(q[0]), Y = pl.sy(q[1]), k = o.col ? null : q[2], col = o.col ? o.col(i) : KC(k), r = o.rad ? o.rad(i) : r0, a = o.alpha ? o.alpha(i) : 1;
    if (a <= 0) continue; c.globalAlpha = a;
    c.beginPath(); if (o.sq && o.sq(i)) c.rect(X - r, Y - r, 2 * r, 2 * r); else c.arc(X, Y, r, 0, TAU);
    if (o.hollow && o.hollow(i)) { c.fillStyle = T.field; c.fill(); c.lineWidth = 2; c.strokeStyle = col; c.stroke(); }
    else { c.fillStyle = col; c.fill(); c.lineWidth = 1.1; c.strokeStyle = edge; c.stroke(); }
    if (o.ring && o.ring(i)) { c.beginPath(); c.arc(X, Y, r + 3.5, 0, TAU); c.lineWidth = 1.8; c.strokeStyle = o.ringCol ? o.ringCol(i) : T.ink; c.stroke(); }
    if (o.wrong && o.wrong(i)) { c.lineWidth = 1.8; c.strokeStyle = dark ? '#ff9b85' : '#b8281b'; c.beginPath(); c.moveTo(X - r - 2, Y - r - 2); c.lineTo(X + r + 2, Y + r + 2); c.moveTo(X + r + 2, Y - r - 2); c.lineTo(X - r - 2, Y + r + 2); c.stroke(); }
    c.globalAlpha = 1;
  }
}
const domObj = (d) => ({ x0: d[0], x1: d[1], y0: d[2], y1: d[3] });
/* a function of x drawn as a polyline over the view */
function fnLine(c, pl, f, col, lw = 2, dash, n = 300) { const d = pl.dom, pts = []; for (let i = 0; i <= n; i++) { const x = d.x0 + ((d.x1 - d.x0) * i) / n, y = f(x); if (Number.isFinite(y)) pts.push([x, clamp(y, d.y0 - 10 * (d.y1 - d.y0), d.y1 + 10 * (d.y1 - d.y0))]); } pl.line(c, pts, col, lw, dash); }
/* the domain of an x–y data set */
function xyDom(P, extra = []) { const xs = P.P.map((p) => p[0]), ys = P.P.map((p) => p[1]).concat(extra); const x0 = Math.min(P.lo, ...xs), x1 = Math.max(P.hi, ...xs), y0 = ys.length ? Math.min(...ys) : 0, y1 = ys.length ? Math.max(...ys) : 1, px = (x1 - x0) * 0.06 || 0.5, py = (y1 - y0) * 0.14 || 0.5; return { x0: x0 - px, x1: x1 + px, y0: y0 - py, y1: y1 + py }; }

/* ---------- small pictures as data URLs (images, feature maps, filters) ---------- */
function imgURL(v, w, h, o = {}) {
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h; const g = cv.getContext('2d'), im = g.createImageData(w, h), dark = o.dark ?? isDark();
  const lo = o.lo ?? Math.min(...v), hi = o.hi ?? Math.max(...v), m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
  for (let i = 0; i < w * h; i++) {
    let c;
    if (o.div) { const t = 0.5 + v[i] / (2 * m); c = DIVR(t); }
    else { const t = hi > lo ? clamp((v[i] - lo) / (hi - lo), 0, 1) : 0; const g0 = dark ? 30 + 225 * t : 255 - 235 * t; c = o.tint ? [g0 * 0.85 + o.tint[0] * 0.15 * t, g0 * 0.85 + o.tint[1] * 0.15 * t, g0 * 0.85 + o.tint[2] * 0.15 * t] : [g0, g0, g0]; }
    im.data[i * 4] = c[0]; im.data[i * 4 + 1] = c[1]; im.data[i * 4 + 2] = c[2]; im.data[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0); return cv.toDataURL();
}
const imgTag = (v, w, h, o = {}) => `<img class="pix" src="${imgURL(v, w, h, o)}" width="${o.px || w * 4}" height="${o.py || h * 4}" alt="${esc(o.alt || '')}"${o.title ? ` title="${esc(o.title)}"` : ''}>`;

/* ---------- HTML tables ---------- */
function tab(head, rows, o = {}) {
  const tr = (r) => (Array.isArray(r) ? `<tr>${r.map((x) => `<td>${x}</td>`).join('')}</tr>` : `<tr${r.cls ? ` class="${r.cls}"` : ''}${r.a ? ' ' + r.a : ''}>${r.c.map((x) => `<td>${x}</td>`).join('')}</tr>`);
  return `<table class="st${o.cls ? ' ' + o.cls : ''}">${head ? `<tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr>` : ''}${rows.map(tr).join('')}</table>`;
}
function heat(v, lo, hi, o = {}) {
  if (!Number.isFinite(v)) return '';
  if (o.div) { const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1, t = 0.5 + v / (2 * m); return `background:${rgbCss(DIVR(t), 0.55)}`; }
  const t = hi > lo ? clamp((v - lo) / (hi - lo), 0, 1) : 0.5, c = hexRGB(o.col || '#3d7dd8');
  return `background:rgba(${c[0]},${c[1]},${c[2]},${(0.06 + 0.42 * t).toFixed(3)})`;
}
function mtab(M, rn, cn2, o = {}) {
  const flat = M.flat().filter((v) => typeof v === 'number' && Number.isFinite(v)), lo = o.lo ?? Math.min(...flat), hi = o.hi ?? Math.max(...flat), fm = o.fmt || f3;
  return `<table class="st mx${o.cls ? ' ' + o.cls : ''}"><tr><th>${o.corner || ''}</th>${cn2.map((c) => `<th>${c}</th>`).join('')}</tr>${M.map((r, i) => `<tr><th>${rn[i]}</th>${r.map((v, j) => `<td class="v" style="${o.noHeat ? '' : heat(v, lo, hi, o)}">${typeof v === 'number' ? fm(v) : v}</td>`).join('')}</tr>`).join('')}</table>`;
}
/* a horizontal bar chart as SVG (items: { l, v, c, t }) */
function barsSVG(items, o = {}) {
  const W = o.w || 760, rh = o.rh || 24, pl = o.pl || 170, pr = 70, pt = o.title ? 22 : 8, H = pt + items.length * rh + 26;
  const vs = items.map((x) => x.v).filter(Number.isFinite), lo = Math.min(0, o.min ?? Math.min(...vs)), hi = Math.max(o.max ?? Math.max(...vs), lo + 1e-9);
  const X = (v) => pl + ((v - lo) / (hi - lo)) * (W - pl - pr);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  if (o.title) s += `<text x="${pl}" y="14" class="mt lab">${esc(o.title)}</text>`;
  for (const t of niceTicks(lo, hi, 5)) s += `<line x1="${X(t)}" x2="${X(t)}" y1="${pt}" y2="${pt + items.length * rh}" class="gl"/><text x="${X(t)}" y="${pt + items.length * rh + 15}" text-anchor="middle" class="mt tick">${fmtN(t, 3)}</text>`;
  items.forEach((x, i) => {
    const y = pt + i * rh, a = X(Math.min(0, x.v)), b = X(Math.max(0, x.v));
    s += `<text x="${pl - 8}" y="${y + rh / 2 + 4}" text-anchor="end" class="mt bl">${esc(short(x.l, 26))}</text>`;
    if (Number.isFinite(x.v)) s += `<rect x="${a}" y="${y + 4}" width="${Math.max(1, b - a)}" height="${rh - 8}" rx="2" fill="${x.c || '#3d7dd8'}" opacity="${x.op ?? 0.85}"/><text x="${b + 5}" y="${y + rh / 2 + 4}" class="mt tick">${x.t ?? fmtN(x.v, 3)}</text>`;
  });
  if (lo < 0) s += `<line x1="${X(0)}" x2="${X(0)}" y1="${pt}" y2="${pt + items.length * rh}" class="axis"/>`;
  return s + '</svg>';
}
/* a small heat-map matrix as SVG (for confusion matrices and attention) */
function matSVG(M, rows, cols, o = {}) {
  const n = M.length, m = M[0].length, cw = o.cw || 46, ch = o.ch || 30, pl = o.pl || 110, pt = o.pt || 40, W = pl + m * cw + 10, H = pt + n * ch + 10, flat = M.flat(), hi = o.hi ?? Math.max(...flat, 1e-9), lo = o.lo ?? Math.min(0, ...flat);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" style="max-width:${W}px">`;
  if (o.title) s += `<text x="${pl}" y="12" class="mt lab">${esc(o.title)}</text>`;
  cols.forEach((c, j) => (s += `<text x="${pl + j * cw + cw / 2}" y="${pt - 8}" text-anchor="middle" class="mt bl">${esc(short(c, 9))}</text>`));
  rows.forEach((r, i) => (s += `<text x="${pl - 8}" y="${pt + i * ch + ch / 2 + 4}" text-anchor="end" class="mt bl">${esc(short(r, 14))}</text>`));
  M.forEach((r, i) => r.forEach((v, j) => { const t = hi > lo ? (v - lo) / (hi - lo) : 0, col = o.col ? o.col(i, j) : '#3d7dd8'; s += `<rect x="${pl + j * cw + 1}" y="${pt + i * ch + 1}" width="${cw - 2}" height="${ch - 2}" rx="2" fill="${col}" fill-opacity="${(0.06 + 0.8 * t).toFixed(3)}"/><text x="${pl + j * cw + cw / 2}" y="${pt + i * ch + ch / 2 + 4}" text-anchor="middle" class="mt tick" style="font-weight:600">${o.fmt ? o.fmt(v) : fmtN(v, 3)}</text>`; }));
  return s + '</svg>';
}

/* ---------- 3-D: the data plane, terrains, point clouds, bar grids, networks ---------- */
/* the plane of the data in 3-D: the domain [x0, x1] × [y0, y1] mapped onto a square of side 4 centred at the origin */
function W3(dom, side = 4) { const cx = (dom[0] + dom[1]) / 2, cy = (dom[2] + dom[3]) / 2, s = side / Math.max(dom[1] - dom[0], dom[3] - dom[2]); return { X: (x) => (x - cx) * s, Y: (y) => (y - cy) * s, s, hx: ((dom[1] - dom[0]) * s) / 2, hy: ((dom[3] - dom[2]) * s) / 2, dom }; }
function floor3(V, g, w, o = {}) {
  const z = o.z ?? 0, c = ink3Hex(), E = [];
  if (o.plate !== false) V.box(g, [0, 0, z - 0.02], [2 * w.hx, 2 * w.hy, 0.02], baseHex(), { opacity: o.op ?? 0.55 });
  const tx = niceTicks(w.dom[0], w.dom[1], 5), ty = niceTicks(w.dom[2], w.dom[3], 5);
  for (const t of tx) E.push(w.X(t), -w.hy, z, w.X(t), w.hy, z);
  for (const t of ty) E.push(-w.hx, w.Y(t), z, w.hx, w.Y(t), z);
  V.segs(g, E, c, 0.16);
  if (o.labels !== false) { V.label(g, o.lx || 'x₁', [w.hx + 0.3, -w.hy, z], ink3(), { size: 0.85 }); V.label(g, o.ly || 'x₂', [-w.hx, w.hy + 0.3, z], ink3(), { size: 0.85 }); }
}
/* a surface over the data plane: fn(x, y) → [height, r, g, b] (colour in 0…1) */
function terrain3(V, g, w, fn, o = {}) {
  const N = o.n || (PLAY ? 44 : 72), d = w.dom, H = new Float32Array((N + 1) * (N + 1)), Cc = new Float32Array((N + 1) * (N + 1) * 3);
  for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) { const x = d[0] + ((d[1] - d[0]) * i) / N, y = d[2] + ((d[3] - d[2]) * j) / N, v = fn(x, y), k = j * (N + 1) + i; H[k] = Number.isFinite(v[0]) ? v[0] : 0; Cc[k * 3] = v[1]; Cc[k * 3 + 1] = v[2]; Cc[k * 3 + 2] = v[3]; }
  const at = (u, v) => j0(u, v), j0 = (u, v) => Math.round(v * N) * (N + 1) + Math.round(u * N);
  return V.surface(g, (u, v) => [w.X(d[0] + (d[1] - d[0]) * u), w.Y(d[2] + (d[3] - d[2]) * v), H[at(u, v)]], Object.assign({ nu: N, nv: N, colorFn: (u, v) => { const k = at(u, v) * 3; return [Cc[k], Cc[k + 1], Cc[k + 2]]; }, opacity: o.opacity ?? 0.92, shine: 30, wire: o.wire, wireColor: o.wireColor, wireOpacity: 0.1 }, o.extra || {}));
}
/* class probabilities as terrain colours (0…1) */
function probC(pr) { const o = probRGB(pr, [0, 0, 0, 0], isDark()); return [o[0] / 255, o[1] / 255, o[2] / 255]; }
/* many balls at once (one draw call): items { p: [x, y, z], c: '#hex' or number, r } */
function balls3(V, g, items, o = {}) {
  if (!items.length) return null;
  const seg = o.seg || (items.length > 400 ? 8 : 14), geo = new THREE.SphereGeometry(1, seg, Math.round(seg * 0.7)), mat = new THREE.MeshPhongMaterial({ color: 0xffffff, shininess: 60, specular: new THREE.Color(0x333333), transparent: (o.opacity ?? 1) < 1, opacity: o.opacity ?? 1 });
  const m = new THREE.InstancedMesh(geo, mat, items.length), M4 = new THREE.Matrix4(), col = new THREE.Color();
  items.forEach((it, i) => { const r = it.r || o.r || 0.06; M4.makeScale(r, r, r); M4.setPosition(it.p[0], it.p[1], it.p[2]); m.setMatrixAt(i, M4); col.set(typeof it.c === 'number' ? it.c : css3(it.c || '#888888')); m.setColorAt(i, col); });
  m.instanceMatrix.needsUpdate = true; if (m.instanceColor) m.instanceColor.needsUpdate = true;
  if (o.picks) m.userData.picks = o.picks; if (o.pick !== undefined) m.userData.pick = o.pick;
  g.add(m); return m;
}
/* the points of the data set standing on (or above) the plane */
function ptsBalls3(V, g, w, P, zf, o = {}) {
  const items = P.P.map((q, i) => ({ p: [w.X(q[0]), w.Y(q[1]), zf ? zf(q, i) : 0.04], c: o.col ? o.col(i) : KC(q[2]), r: o.rad ? o.rad(i) : o.r || (P.P.length > 220 ? 0.045 : 0.06) }));
  return balls3(V, g, items, { picks: P.P.map((_, i) => 'p:' + i) });
}
/* stems from the plane up to each ball */
function stems3(V, g, w, P, zf, o = {}) { const E = []; P.P.forEach((q, i) => { const z = zf(q, i); E.push(w.X(q[0]), w.Y(q[1]), 0, w.X(q[0]), w.Y(q[1]), z); }); V.segs(g, E, o.col ?? ink3Hex(), o.op ?? 0.3); }
/* a 3-D bar grid (rows along x, columns along y, heights along z) */
function bars3(V, g, M, o = {}) {
  const m = M.length, n = M[0] ? M[0].length : 0, sx = o.sx || 1, sy = o.sy || 1, H = o.H || 2.2, bw = (o.bw || 0.62) * Math.min(sx, sy);
  const flat = M.flat().filter(Number.isFinite), hi = o.hi ?? Math.max(1e-9, ...flat.map(Math.abs));
  const x0 = (-(m - 1) * sx) / 2, y0 = (-(n - 1) * sy) / 2, P = (i, j) => [x0 + i * sx, y0 + j * sy];
  if (o.base !== false) V.box(g, [0, 0, -0.03], [m * sx + 0.4, n * sy + 0.4, 0.05], baseHex(), { opacity: 0.6 });
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) {
    const v = M[i][j]; if (!Number.isFinite(v)) continue;
    const h = (Math.abs(v) / hi) * H * Math.sign(v || 1), [x, y] = P(i, j), hh = Math.max(0.012, Math.abs(h));
    V.box(g, [x, y, h >= 0 ? hh / 2 : -hh / 2], [bw, bw, hh], o.col ? o.col(i, j) : SC(j), { opacity: o.op ? o.op(i, j) : 0.92, pick: o.pick ? o.pick(i, j) : undefined, edges: o.edges, shine: 60 });
    if (o.val && o.val(i, j)) V.label(g, o.val(i, j), [x, y, h + (h >= 0 ? 0.22 : -0.22)], inkC(), { ui: true, size: o.vs || 1.25 });
  }
  if (o.rows) o.rows.forEach((t, i) => V.label(g, short(t, 14), [x0 + i * sx, y0 - sy * 0.95, 0.05], o.rowCol ? o.rowCol(i) : inkC(), { ui: true, size: o.ls || 1.2 }));
  if (o.cols) o.cols.forEach((t, j) => V.label(g, short(t, 14), [x0 + (m - 1) * sx + sx * 1.05, y0 + j * sy, 0.05], o.colCol ? o.colCol(j) : inkC(), { ui: true, size: o.ls || 1.2 }));
  return { P, x0, y0, H, hi };
}
/* lines with one colour per segment, in one draw call: segs [[a, b, '#hex', opacity]] */
function lines3(V, g, segs, o = {}) {
  if (!segs.length) return null;
  const pos = new Float32Array(segs.length * 6), col = new Float32Array(segs.length * 6), bg = hexRGB(css3(isDark() ? '#263040' : '#eef3e9'));
  segs.forEach(([a, b, c, op = 1], i) => { const rgb = hexRGB(css3(c)); for (let k = 0; k < 3; k++) { pos[i * 6 + k] = a[k]; pos[i * 6 + 3 + k] = b[k]; const v = (bg[k] + (rgb[k] - bg[k]) * op) / 255; col[i * 6 + k] = v; col[i * 6 + 3 + k] = v; } });
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const L = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: !!o.opacity, opacity: o.opacity ?? 1 })); g.add(L); return L;
}
/* a pixel grid as boxes in 3-D: values v (w × h) at height scale, laid in the plane z = z0 centred at c */
function pixels3(V, g, v, w, h, o = {}) {
  const s = o.size || 0.16, c = o.c || [0, 0, 0], H = o.H || 0, lo = o.lo ?? Math.min(...v), hi = o.hi ?? Math.max(...v), m = Math.max(Math.abs(lo), Math.abs(hi)) || 1, items = [];
  const geo = new THREE.BoxGeometry(1, 1, 1), mat = new THREE.MeshPhongMaterial({ color: 0xffffff, shininess: 30, transparent: (o.opacity ?? 1) < 1, opacity: o.opacity ?? 1 }), mesh = new THREE.InstancedMesh(geo, mat, w * h), M4 = new THREE.Matrix4(), col = new THREE.Color(), dark = isDark();
  for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) {
    const k = i * w + j, val = v[k], x = c[0] + (j - (w - 1) / 2) * s, y = c[1] + ((h - 1) / 2 - i) * s;
    let rgb; if (o.div) rgb = DIVR(0.5 + val / (2 * m)); else { const t = hi > lo ? clamp((val - lo) / (hi - lo), 0, 1) : 0; const gq = dark ? 40 + 215 * t : 245 - 225 * t; rgb = o.tint ? [gq * (1 - 0.35 * t) + o.tint[0] * 0.35 * t, gq * (1 - 0.35 * t) + o.tint[1] * 0.35 * t, gq * (1 - 0.35 * t) + o.tint[2] * 0.35 * t] : [gq, gq, gq]; }
    const hz = H ? Math.max(0.01, (Math.abs(val) / m) * H) : 0.03;
    M4.makeScale(s * 0.94, s * 0.94, hz); M4.setPosition(x, y, c[2] + (H && val < 0 && o.signed ? -hz / 2 : hz / 2)); mesh.setMatrixAt(k, M4); col.setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255); mesh.setColorAt(k, col); items.push(k);
  }
  mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true; if (o.picks) mesh.userData.picks = o.picks; g.add(mesh); return mesh;
}
/* a layered network diagram: sizes per layer, weights W[l][i][j] (i in layer l, j in layer l + 1), activations per node in 0…1 */
function net3(V, g, sizes, W, o = {}) {
  const L = sizes.length, gapX = o.gx || 1.5, P = [], segs = [];
  for (let l = 0; l < L; l++) { const n = sizes[l], sp = Math.min(o.gy || 0.42, 3.4 / Math.max(1, n - 1)); P.push(range(n).map((i) => [(l - (L - 1) / 2) * gapX, (i - (n - 1) / 2) * sp, 0])); }
  const wm = Math.max(1e-9, ...W.flat(2).map(Math.abs));
  for (let l = 0; l < L - 1; l++) for (let i = 0; i < sizes[l]; i++) for (let j = 0; j < sizes[l + 1]; j++) { const v = W[l][i][j], t = Math.abs(v) / wm; if (t < 0.03) continue; segs.push([P[l][i], P[l + 1][j], v >= 0 ? '#3d7dd8' : '#d24a3c', 0.12 + 0.88 * t]); }
  lines3(V, g, segs);
  const items = []; for (let l = 0; l < L; l++) for (let i = 0; i < sizes[l]; i++) { const a = o.act ? o.act(l, i) : 0.5; items.push({ p: P[l][i], c: o.ncol ? o.ncol(l, i, a) : rgbCss(DIVR(clamp(a, 0, 1))), r: o.nr || 0.09 }); }
  balls3(V, g, items.map((it) => ({ p: it.p, c: it.c.startsWith('rgba') ? '#' + it.c.match(/\d+/g).slice(0, 3).map((x) => (+x).toString(16).padStart(2, '0')).join('') : it.c, r: it.r })), { picks: items.map((_, k) => 'n:' + k) });
  return P;
}
/* where the 3-D view looks from for the data plane */
const camPlane = (k = 1) => ({ th: -1.15, ph: 0.62, r: 10.5 * k, tz: 0.35 });
/* the case the page opens on */
const LANDING = 'mlp-moons';

/* =====================================================================
   The classification kit: a train/test split, the score of a model, the
   decision map (one cached grid of probabilities for the colours and the
   boundaries) and the probability terrain in 3-D
   ===================================================================== */
const P_TEST = { k: 'test', l: 'Held out for testing', t: 'num', min: 0, max: 0.6, step: 0.05, def: 0.3, g: 'obj', h: 'The share of the points kept aside: the model never sees them while it learns; the test score is measured on them. They are drawn hollow.' };
const P_SEED = { k: 'seed', l: 'Which points are held out', t: 'int', min: 1, max: 99, def: 1, g: 'obj', h: 'Another seed holds out other points: see how much the test score depends on luck.' };
const P_TER = { k: 'ter', l: '3-D height', t: 'sel', o: [['auto', 'probability (class B, or the top class)'], ['top', 'confidence: the top probability'], ['flat', 'flat map']], def: 'auto', g: 'disp' };
const P_ERR = { k: 'err', l: 'Mark mistakes with ×', t: 'bool', def: true, g: 'disp', live: true };
function clsData(p) {
  const D = pb('pts'), n = D.P.length, te = (p.test || 0) > 0 ? splitIdx(n, p.test, p.seed ?? 1) : new Array(n).fill(false);
  const tr = [], ts = []; D.P.forEach((q, i) => (te[i] ? ts : tr).push(q));
  return { D, P: D.P, K: D.cls.length, te, tr, ts };
}
/* the score of a model: prob(x, y) → class probabilities */
function clsScore(d, prob) {
  const pr = d.P.map((q) => prob(q[0], q[1])), yh = pr.map(argmax);
  let okTr = 0, nTr = 0, okTe = 0, nTe = 0, ll = 0, llTe = 0;
  d.P.forEach((q, i) => { const ok = yh[i] === q[2], l = -Math.log(Math.max(1e-12, pr[i][q[2]] ?? 0)); if (d.te[i]) { nTe++; if (ok) okTe++; llTe += l; } else { nTr++; if (ok) okTr++; ll += l; } });
  return { pr, yh, wrong: yh.map((v, i) => v !== d.P[i][2]), accTr: nTr ? okTr / nTr : NaN, accTe: nTe ? okTe / nTe : NaN, ll: nTr ? ll / nTr : NaN, llTe: nTe ? llTe / nTe : NaN, nTr, nTe };
}
const accTiles = (s) => [{ l: 'Training accuracy', v: pct(s.accTr), s: `${s.nTr} points the model learned from` }, { l: 'Test accuracy', v: s.nTe ? pct(s.accTe) : '–', s: s.nTe ? `${s.nTe} held-out points` : 'no points held out' }];
/* one grid of class probabilities over the view, cached: colours and boundaries both come from it */
function probGrid(pl, key, fn, K, G) {
  const d = pl.dom, R = pl.plotRect(), H = Math.max(10, Math.round((G * R.h) / Math.max(1, R.w)));
  const k = key + '|' + [d.x0, d.x1, d.y0, d.y1].map((v) => v.toPrecision(7)).join(',') + '|' + G + 'x' + H + '|' + K;
  let rc = pl._rc.pg;
  if (!rc || rc.k !== k) {
    const Pk = new Float32Array(G * H * K);
    for (let j = 0; j < H; j++) { const y = d.y0 + ((d.y1 - d.y0) * j) / (H - 1); for (let i = 0; i < G; i++) { const pr = fn(d.x0 + ((d.x1 - d.x0) * i) / (G - 1), y), o = (j * G + i) * K; for (let c = 0; c < K; c++) Pk[o + c] = pr[c] ?? 0; } }
    const segs = [];
    const toW = (s) => { for (let q = 0; q < s.length; q += 2) { s[q] = d.x0 + ((d.x1 - d.x0) * s[q]) / (G - 1); s[q + 1] = d.y0 + ((d.y1 - d.y0) * s[q + 1]) / (H - 1); } return s; };
    if (K === 2) { const Z = new Float64Array(G * H); for (let t = 0; t < G * H; t++) Z[t] = Pk[t * 2 + 1] - Pk[t * 2]; segs.push(toW(marching(Z, G, H, 0))); }
    else for (let c = 0; c < K; c++) { const Z = new Float64Array(G * H); let any = false; for (let t = 0; t < G * H; t++) { let m = -1; for (let e = 0; e < K; e++) if (e !== c && Pk[t * K + e] > m) m = Pk[t * K + e]; Z[t] = Pk[t * K + c] - m; if (Z[t] > 0) any = true; } if (any) segs.push(toW(marching(Z, G, H, 0))); }
    rc = pl._rc.pg = { k, Pk, G, H, K, segs, dom: { x0: d.x0, x1: d.x1, y0: d.y0, y1: d.y1 } };
  }
  return rc;
}
function gridAt(g, x, y, out) {
  const d = g.dom, u = clamp(((x - d.x0) / (d.x1 - d.x0)) * (g.G - 1), 0, g.G - 1.0001), v = clamp(((y - d.y0) / (d.y1 - d.y0)) * (g.H - 1), 0, g.H - 1.0001), i = Math.floor(u), j = Math.floor(v), fu = u - i, fv = v - j, K = g.K;
  const a = (j * g.G + i) * K, b = a + K, c = a + g.G * K, e = c + K;
  for (let k = 0; k < K; k++) out[k] = (1 - fv) * ((1 - fu) * g.Pk[a + k] + fu * g.Pk[b + k]) + fv * ((1 - fu) * g.Pk[c + k] + fu * g.Pk[e + k]);
  return out;
}
/* the decision map: colours mixed by probability, boundaries in ink */
function clsPaint(c, pl, key, fn, K, o = {}) {
  const g = probGrid(pl, key, fn, K, o.G || (PLAY ? 90 : 150)), dk = isDark(), tmp = new Array(K);
  pl.raster('cls', g.k + dk, (x, y, out) => probRGB(gridAt(g, x, y, tmp), out, dk), 2);
  if (o.edges !== false) for (const s of g.segs) pl.segs(c, s, themeCols().ink, o.lw || 1.6, null, 0.85);
  return g;
}
function clsPts(c, pl, st, p, o = {}) {
  const d = st.d, s = st.sc;
  drawPts(c, pl, d.P, Object.assign({ hollow: (i) => d.te[i], wrong: s && p.err !== false ? (i) => s.wrong[i] : null }, o));
}
/* the probability terrain: heights from the probabilities, colours from the classes */
function clsTerrain(V, g, w, fn, K, mode, o = {}) {
  const N = o.n || (PLAY ? 40 : 64), d = w.dom, Hs = o.H ?? 1.5, M = (N + 1) * (N + 1), Pk = new Float32Array(M * K), Z = new Float32Array(M), Cc = new Float32Array(M * 3);
  const hOf = (pr) => (mode === 'flat' ? 0.02 : (K === 2 && mode !== 'top' ? pr[1] : Math.max(...pr)) * Hs);
  for (let j = 0; j <= N; j++) for (let i = 0; i <= N; i++) { const x = d[0] + ((d[1] - d[0]) * i) / N, y = d[2] + ((d[3] - d[2]) * j) / N, pr = fn(x, y), t = j * (N + 1) + i; for (let k = 0; k < K; k++) Pk[t * K + k] = pr[k] ?? 0; Z[t] = hOf(pr); const cc = probC(pr); Cc[t * 3] = cc[0]; Cc[t * 3 + 1] = cc[1]; Cc[t * 3 + 2] = cc[2]; }
  const at = (u, v) => Math.round(v * N) * (N + 1) + Math.round(u * N);
  V.surface(g, (u, v) => [w.X(d[0] + (d[1] - d[0]) * u), w.Y(d[2] + (d[3] - d[2]) * v), Z[at(u, v)]], { nu: N, nv: N, colorFn: (u, v) => { const t = at(u, v) * 3; return [Cc[t], Cc[t + 1], Cc[t + 2]]; }, opacity: o.opacity ?? 0.94, shine: 25 });
  /* the boundary, lifted onto the surface */
  const segs = [], Zi = (gx, gy) => { const i = clamp(Math.floor(gx), 0, N - 1), j = clamp(Math.floor(gy), 0, N - 1), fu = gx - i, fv = gy - j, a = j * (N + 1) + i; return (1 - fv) * ((1 - fu) * Z[a] + fu * Z[a + 1]) + fv * ((1 - fu) * Z[a + N + 1] + fu * Z[a + N + 2]); };
  const add = (s) => { for (let q = 0; q < s.length; q += 4) { const p0 = [w.X(d[0] + ((d[1] - d[0]) * s[q]) / N), w.Y(d[2] + ((d[3] - d[2]) * s[q + 1]) / N), Zi(s[q], s[q + 1]) + 0.015], p1 = [w.X(d[0] + ((d[1] - d[0]) * s[q + 2]) / N), w.Y(d[2] + ((d[3] - d[2]) * s[q + 3]) / N), Zi(s[q + 2], s[q + 3]) + 0.015]; segs.push(...p0, ...p1); } };
  if (K === 2) { const F = new Float64Array(M); for (let t = 0; t < M; t++) F[t] = Pk[t * 2 + 1] - Pk[t * 2]; add(marching(F, N + 1, N + 1, 0)); }
  else for (let c = 0; c < K; c++) { const F = new Float64Array(M); for (let t = 0; t < M; t++) { let m = -1; for (let e = 0; e < K; e++) if (e !== c && Pk[t * K + e] > m) m = Pk[t * K + e]; F[t] = Pk[t * K + c] - m; } add(marching(F, N + 1, N + 1, 0)); }
  if (segs.length) V.segs(g, segs, inkHex(), 0.9);
  return { hOf };
}
/* the data on the terrain: balls at the height of the model's own probability; held-out points smaller and paler; mistakes ringed */
function clsBalls(V, g, w, st, hOf, o = {}) {
  const d = st.d, s = st.sc, r0 = d.P.length > 220 ? 0.045 : 0.06;
  balls3(V, g, d.P.map((q, i) => ({ p: [w.X(q[0]), w.Y(q[1]), (s ? hOf(s.pr[i]) : 0) + r0 * 0.9], c: d.te[i] ? rgbHex(mixRGB(hexRGB(KC(q[2])), isDark() ? [43, 52, 66] : [255, 255, 255], 0.45)) : KC(q[2]), r: o.rad ? o.rad(i) : d.te[i] ? r0 * 0.8 : r0 })), { picks: d.P.map((_, i) => 'p:' + i) });
  if (s && o.err !== false) { let m = 0; d.P.forEach((q, i) => { if (s.wrong[i] && m++ < 80) V.torus(g, [w.X(q[0]), w.Y(q[1]), hOf(s.pr[i]) + r0 * 0.9], r0 * 1.7, r0 * 0.28, isDark() ? 0xff9b85 : 0xb8281b, { normal: [0, 0, 1] }); }); }
}
const mixRGB = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const rgbHex = (c) => '#' + c.map((v) => Math.round(clamp(v, 0, 255)).toString(16).padStart(2, '0')).join('');
/* the hover read-out of a data point in 3-D */
function ptHover(st, id) { if (!id || !id.startsWith('p:')) return ''; const i = +id.slice(2), q = st.d.P[i], s = st.sc; if (!q) return ''; return `point ${i + 1}: (${f3(q[0])}, ${f3(q[1])}), class <b style="color:${KC(q[2])}">${esc(st.d.D.cls[q[2]])}</b>${st.d.te[i] ? ' (held out)' : ''}${s ? ` · predicted <b>${esc(st.d.D.cls[s.yh[i]])}</b> with p = ${f3(s.pr[i][s.yh[i]])}` : ''}`; }
/* the read-out of the class probabilities under the pointer in the map */
const probRead = (fn, cls) => (x, y) => { const pr = fn(x, y); return `(${f3(x)}, ${f3(y)}) → ${pr.map((v, k) => `<span style="color:${KC(k)}">P(${esc(short(cls[k], 8))}) = ${f3(v)}</span>`).join(' · ')}`; };
const clsLegendP = (st) => clsLegend(st.d.D) + `<span><svg width="14" height="12" aria-hidden="true"><circle cx="7" cy="6" r="4" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>held out for testing</span><span><b style="color:${isDark() ? '#ff9b85' : '#b8281b'}">×</b> misclassified</span>`;
