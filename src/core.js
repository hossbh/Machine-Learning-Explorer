/* =====================================================================
   Helpers
   ===================================================================== */
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const TAU = Math.PI * 2;
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const clone = (o) => JSON.parse(JSON.stringify(o));
const sum = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
const mean = (a) => (a.length ? sum(a) / a.length : NaN);
const sd = (a) => { if (a.length < 2) return 0; const m = mean(a); let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - m) ** 2; return Math.sqrt(s / (a.length - 1)); };
const last = (a) => (a.length ? a[a.length - 1] : undefined);
const median = (a) => { if (!a.length) return NaN; const b = a.slice().sort((p, q) => p - q), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };
const range = (n) => Array.from({ length: n }, (_, i) => i);
const pv = (v) => `<span class="pv">${v}</span>`;

/* number formatting: plain text (fmtN), HTML with ×10ⁿ (fmtH), vectors (fmtV) */
function fmtN(v, d = 4) {
  if (v === undefined || v === null || Number.isNaN(v)) return '–';
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞';
  if (v === 0) return '0';
  const a = Math.abs(v);
  let s;
  if (a >= 1e6 || a < 1e-4) { s = v.toExponential(Math.max(0, d - 1)); s = s.replace(/\.?0+e/, 'e').replace('e+', 'e'); }
  else { s = v.toPrecision(d); if (s.includes('e')) s = (+s).toString(); if (s.includes('.')) s = s.replace(/\.?0+$/, ''); }
  return s.replace(/-/g, '−');
}
function fmtH(v, d = 4) {
  const s = fmtN(v, d), i = s.indexOf('e');
  if (i < 0) return s;
  const m = s.slice(0, i), e = s.slice(i + 1);
  return (m === '1' ? '' : m + '×') + '10<sup>' + e + '</sup>';
}
const fmtV = (x, d = 4) => (x ? '(' + Array.from(x).map((v) => fmtN(v, d)).join(', ') + ')' : '–');
const fmtVH = (x, d = 4) => (x ? '(' + Array.from(x).map((v) => fmtH(v, d)).join(', ') + ')' : '–');
const fmtInt = (n) => (Number.isFinite(n) ? String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ' ') : '–');
const fmtMs = (ms) => (ms < 1 ? '< 1 ms' : ms < 1000 ? Math.round(ms) + ' ms' : (ms / 1000).toFixed(ms < 10000 ? 2 : 1) + ' s');

/* =====================================================================
   Random numbers: a seeded generator, so the same seed gives the same run
   ===================================================================== */
function makeRng(seed) {
  let a = seed >>> 0;
  const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  r.int = (n) => Math.floor(r() * n);
  r.norm = () => { let u = 0; while (u === 0) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(TAU * r()); };
  r.uni = (a, b) => a + (b - a) * r();
  r.shuffle = (arr) => { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)), t = arr[i]; arr[i] = arr[j]; arr[j] = t; } return arr; };
  r.perm = (n) => r.shuffle(range(n));
  return r;
}

/* =====================================================================
   Small dense linear algebra (arrays of numbers; n is at most a few dozen)
   ===================================================================== */
const vzeros = (n) => new Array(n).fill(0);
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const norm = (a) => Math.sqrt(dot(a, a));
const normInf = (a) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i])); return m; };
const vadd = (a, b) => a.map((v, i) => v + b[i]);
const vsub = (a, b) => a.map((v, i) => v - b[i]);
const vscale = (a, s) => a.map((v) => v * s);
const vaxpy = (x, a, d) => x.map((v, i) => v + a * d[i]);
const dist = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2; return Math.sqrt(s); };
const meye = (n, s = 1) => range(n).map((i) => { const r = vzeros(n); r[i] = s; return r; });
const mcopy = (A) => A.map((r) => r.slice());
const mvec = (A, x) => A.map((r) => dot(r, x));
const mT = (A) => (A.length ? A[0].map((_, j) => A.map((r) => r[j])) : []);
const mmul = (A, B) => { const Bt = mT(B); return A.map((r) => Bt.map((c) => dot(r, c))); };
const outer = (a, b) => a.map((v) => b.map((w) => v * w));
const madd = (A, B, s = 1) => A.map((r, i) => r.map((v, j) => v + s * B[i][j]));
const msym = (A) => A.map((r, i) => r.map((v, j) => 0.5 * (v + A[j][i])));
const quadf = (A, x) => dot(x, mvec(A, x));

function chol(A) { // A = L Lᵀ; null if not positive definite
  const n = A.length, L = range(n).map(() => vzeros(n));
  for (let j = 0; j < n; j++) {
    let s = A[j][j];
    for (let k = 0; k < j; k++) s -= L[j][k] * L[j][k];
    if (!(s > 1e-300) || !Number.isFinite(s)) return null;
    const d = Math.sqrt(s); L[j][j] = d;
    for (let i = j + 1; i < n; i++) { let t = A[i][j]; for (let k = 0; k < j; k++) t -= L[i][k] * L[j][k]; L[i][j] = t / d; }
  }
  return L;
}
function cholSolve(L, b) {
  const n = L.length, y = vzeros(n), x = vzeros(n);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
  return x;
}
function solve(A, b) { // Gaussian elimination with partial pivoting; null if singular
  const n = A.length, M = A.map((r, i) => r.concat([b[i]]));
  for (let c = 0; c < n; c++) {
    let p = c, mx = Math.abs(M[c][c]);
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > mx) { mx = Math.abs(M[r][c]); p = r; }
    if (!(mx > 1e-14)) return null;
    if (p !== c) { const t = M[p]; M[p] = M[c]; M[c] = t; }
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = vzeros(n);
  for (let i = n - 1; i >= 0; i--) { let s = M[i][n]; for (let k = i + 1; k < n; k++) s -= M[i][k] * x[k]; x[i] = s / M[i][i]; }
  return x.every(Number.isFinite) ? x : null;
}
function minv(A) { const n = A.length, I = meye(n), cols = []; for (let j = 0; j < n; j++) { const c = solve(A, I[j]); if (!c) return null; cols.push(c); } return mT(cols); }
function eigSym(A) { // cyclic Jacobi; returns ascending eigenvalues and eigenvectors (vecs[k] is the k-th vector)
  const n = A.length, a = mcopy(A), V = meye(n);
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
      for (let k = 0; k < n; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk; }
      for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
    }
  }
  const idx = range(n).sort((i, j) => a[i][i] - a[j][j]);
  return { vals: idx.map((i) => a[i][i]), vecs: idx.map((i) => V.map((r) => r[i])) };
}
function nullBasis(rows, n) { // orthonormal basis of {p : rows·p = 0}
  const Q = [];
  for (const r of rows) { let v = r.slice(); for (const q of Q) v = vaxpy(v, -dot(v, q), q); const nv = norm(v); if (nv > 1e-10) Q.push(vscale(v, 1 / nv)); }
  const Z = [];
  for (let i = 0; i < n && Q.length + Z.length < n; i++) {
    let v = vzeros(n); v[i] = 1;
    for (const q of Q.concat(Z)) v = vaxpy(v, -dot(v, q), q);
    const nv = norm(v); if (nv > 1e-8) Z.push(vscale(v, 1 / nv));
  }
  return Z;
}
function lstsq(A, b) { // min ‖A x − b‖ via regularised normal equations
  const At = mT(A), N = mmul(At, A), r = mvec(At, b);
  for (let i = 0; i < N.length; i++) N[i][i] += 1e-12 * (1 + Math.abs(N[i][i]));
  return solve(N, r);
}

const SUB = (s) => s.replace(/_([\w+\-−:]+)/g, '<sub>$1</sub>').replace(/\^(\w+)/g, '<sup>$1</sup>');

/* =====================================================================
   Colour
   ===================================================================== */
const hexRGB = (h) => { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
function ramp(stops) {
  const s = stops.map(hexRGB), n = s.length - 1;
  const f = (t) => { t = t !== t ? 0 : clamp(t, 0, 1) * n; const i = Math.min(n - 1, Math.floor(t)), u = t - i, a = s[i], b = s[i + 1]; return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u]; };
  f.css = `linear-gradient(90deg, ${stops.join(', ')})`;
  return f;
}
const RAMPS = {
  light: ramp(['#1f3f6b', '#2c6f93', '#4f9e97', '#94c79a', '#dfe3ad', '#f1c98b', '#e2956a']),
  dark: ramp(['#06162e', '#0f3566', '#1c6896', '#2f9aa6', '#7fcca8', '#e4e6a6', '#ffcd86']),
};
const CATX = ['#3d7dd8', '#e0892b', '#3a9d5d', '#d24a3c', '#8b5fc7', '#2ba3a1', '#c9a227', '#8a929c', '#d15b9a', '#5c6bc0'];
const isDark = () => document.documentElement.dataset.theme === 'dark' || (document.documentElement.dataset.theme !== 'light' && matchMedia('(prefers-color-scheme: dark)').matches);
function cssv(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function rgba(hex, a) { const c = hexRGB(hex.length === 4 ? '#' + hex[1] + hex[1] + hex[2] + hex[2] + hex[3] + hex[3] : hex); return `rgba(${c[0]},${c[1]},${c[2]},${a})`; }
function themeCols() {
  return { ink: cssv('--ink'), ink2: cssv('--ink-2'), ink3: cssv('--ink-3'), sheet: cssv('--sheet'), field: cssv('--field'), blue: cssv('--blue'), red: cssv('--red'), hl: cssv('--hl'), ok: cssv('--ok'), rule: cssv('--rule'), rule2: cssv('--rule-2'), path: isDark() ? '#ffffff' : '#111a14', pop: isDark() ? '#8fc4ff' : '#1b4f9c' };
}

/* =====================================================================
   Marching squares: contour segments of a grid at one level
   ===================================================================== */
function marching(Z, G, H, level) {
  const out = [];
  for (let j = 0; j < H - 1; j++) for (let i = 0; i < G - 1; i++) {
    const a = Z[j * G + i], b = Z[j * G + i + 1], c = Z[(j + 1) * G + i + 1], d = Z[(j + 1) * G + i];
    if (!(a === a && b === b && c === c && d === d) || !Number.isFinite(a + b + c + d)) continue;
    const idx = (a > level ? 1 : 0) | (b > level ? 2 : 0) | (c > level ? 4 : 0) | (d > level ? 8 : 0);
    if (idx === 0 || idx === 15) continue;
    const t = (p, q) => (level - p) / (q - p);
    const E = [() => [i + t(a, b), j], () => [i + 1, j + t(b, c)], () => [i + 1 - t(c, d), j + 1], () => [i, j + 1 - t(d, a)]];
    const seg = (p, q) => { const P = E[p](), Q = E[q](); out.push(P[0], P[1], Q[0], Q[1]); };
    switch (idx) {
      case 1: case 14: seg(3, 0); break;
      case 2: case 13: seg(0, 1); break;
      case 3: case 12: seg(3, 1); break;
      case 4: case 11: seg(1, 2); break;
      case 6: case 9: seg(0, 2); break;
      case 7: case 8: seg(2, 3); break;
      case 5: { const m = (a + b + c + d) / 4; if (m > level) { seg(3, 2); seg(0, 1); } else { seg(3, 0); seg(1, 2); } break; }
      case 10: { const m = (a + b + c + d) / 4; if (m > level) { seg(0, 3); seg(1, 2); } else { seg(0, 1); seg(2, 3); } break; }
    }
  }
  return out;
}
function niceTicks(a, b, n = 6) {
  if (!(b > a)) return [a];
  const span = b - a, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0))), r = step0 / mag;
  const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag;
  const out = []; for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

/* =====================================================================
   SVG line chart (themed via CSS classes, or explicit colours for reports)
   ===================================================================== */
function lineChart(o) {
  const W = o.w || 760, H = o.h || 250, pl = 58, pr = 14, pt = o.ylab ? 28 : 10, pb = 36, iw = W - pl - pr, ih = H - pt - pb;
  const pal = o.pal; // when set, explicit colours (report)
  const S = o.series.filter((s) => s.data && s.data.length);
  let xs = [], ys = [];
  for (const s of S) for (const [x, y] of s.data) { if (Number.isFinite(x)) xs.push(x); if (Number.isFinite(y) && (!o.ylog || y > 0)) ys.push(y); }
  if (o.band) for (const b of o.band) for (const [, a, c] of b.data) { if (Number.isFinite(a) && (!o.ylog || a > 0)) ys.push(a); if (Number.isFinite(c) && (!o.ylog || c > 0)) ys.push(c); }
  if (!xs.length || !ys.length) return `<svg viewBox="0 0 ${W} ${H}" role="img"><text x="${W / 2}" y="${H / 2}" text-anchor="middle" class="mt" ${pal ? `fill="${pal.ink3}"` : ''}>No data yet</text></svg>`;
  if (o.xlog) xs = xs.filter((v) => v > 0);
  let x0 = o.x0 ?? Math.min(...xs), x1 = o.x1 ?? Math.max(...xs); if (x1 <= x0) x1 = x0 + 1;
  if (o.xlog) { x0 = o.x0 !== undefined ? Math.log10(o.x0) : Math.floor(Math.log10(x0)); x1 = o.x1 !== undefined ? Math.log10(o.x1) : Math.ceil(Math.log10(x1)); if (x1 <= x0) x1 = x0 + 1; }
  let y0, y1;
  if (o.ylog) { const lo = Math.min(...ys), hi = Math.max(...ys); y0 = Math.floor(Math.log10(lo)); y1 = Math.ceil(Math.log10(hi)); if (y1 <= y0) y1 = y0 + 1; if (y1 - y0 > 24) y0 = y1 - 24; }
  else { y0 = o.y0 ?? Math.min(...ys); y1 = o.y1 ?? Math.max(...ys); if (y1 <= y0) { y1 = y0 + 1; y0 -= 1; } const pad = (y1 - y0) * 0.06; if (o.y0 === undefined) y0 -= pad; if (o.y1 === undefined) y1 += pad; }
  const X = o.xlog ? (x) => pl + ((Math.log10(Math.max(x, 1e-300)) - x0) / (x1 - x0)) * iw : (x) => pl + ((x - x0) / (x1 - x0)) * iw;
  const Y = (y) => (o.ylog ? pt + ih - ((Math.log10(Math.max(y, 1e-300)) - y0) / (y1 - y0)) * ih : pt + ih - ((y - y0) / (y1 - y0)) * ih);
  const cls = (c, col) => (pal ? `stroke="${col}"` : `class="${c}"`);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" preserveAspectRatio="xMidYMid meet" data-x0="${x0}" data-x1="${x1}" data-pl="${pl}" data-iw="${iw}" data-xlog="${o.xlog ? 1 : 0}">`;
  // grid & ticks
  const tdig = (a, b, t) => { const st = t.length > 1 ? Math.abs(t[1] - t[0]) : Math.abs(b - a) || 1, mx = Math.max(Math.abs(a), Math.abs(b)) || 1; return clamp(Math.ceil(Math.log10(mx) - Math.log10(st)) + 1, 3, 10); };
  const xt = o.xlog ? range(Math.max(0, Math.floor(x1 + 1e-9) - Math.ceil(x0 - 1e-9) + 1)).map((e) => 10 ** (Math.ceil(x0 - 1e-9) + e)) : niceTicks(x0, x1, Math.max(3, Math.floor(iw / 80)));
  const xd = o.xlog ? 4 : tdig(x0, x1, xt);
  for (const v of xt) s += `<line x1="${X(v)}" x2="${X(v)}" y1="${pt}" y2="${pt + ih}" ${cls('gl', pal && pal.grid)}/><text x="${X(v)}" y="${pt + ih + 15}" text-anchor="middle" class="mt tick" ${pal ? `fill="${pal.ink3}" font-size="11"` : ''}>${fmtN(v, xd)}</text>`;
  if (o.ylog) {
    const step = Math.max(1, Math.ceil((y1 - y0) / 7));
    for (let e = y0; e <= y1; e += step) s += `<line x1="${pl}" x2="${pl + iw}" y1="${Y(10 ** e)}" y2="${Y(10 ** e)}" ${cls('gl', pal && pal.grid)}/><text x="${pl - 6}" y="${Y(10 ** e) + 4}" text-anchor="end" class="mt tick" ${pal ? `fill="${pal.ink3}" font-size="11"` : ''}>10<tspan dy="-5" font-size="8">${e}</tspan></text>`;
  } else { const yt = niceTicks(y0, y1, 5), yd = tdig(y0, y1, yt); for (const v of yt) s += `<line x1="${pl}" x2="${pl + iw}" y1="${Y(v)}" y2="${Y(v)}" ${cls('gl', pal && pal.grid)}/><text x="${pl - 6}" y="${Y(v) + 4}" text-anchor="end" class="mt tick" ${pal ? `fill="${pal.ink3}" font-size="11"` : ''}>${fmtN(v, yd)}</text>`; }
  s += `<line x1="${pl}" x2="${pl}" y1="${pt}" y2="${pt + ih}" ${cls('axis', pal && pal.ink3)}/><line x1="${pl}" x2="${pl + iw}" y1="${pt + ih}" y2="${pt + ih}" ${cls('axis', pal && pal.ink3)}/>`;
  if (o.xlab) s += `<text x="${pl + iw}" y="${H - 4}" text-anchor="end" class="mt lab" ${pal ? `fill="${pal.ink3}" font-size="10.5" font-family="Archivo, Arial"` : ''}>${esc(o.xlab)} →</text>`;
  if (o.ylab) s += `<text x="${pl - 50}" y="${pt - 10}" text-anchor="start" class="mt lab" ${pal ? `fill="${pal.ink3}" font-size="10.5" font-family="Archivo, Arial"` : ''}>↑ ${esc(o.ylab)}</text>`;
  if (o.band) for (const b of o.band) {
    const up = b.data.filter((d) => Number.isFinite(d[2]) && (!o.ylog || d[2] > 0)).map((d) => `${X(d[0]).toFixed(1)},${Y(d[2]).toFixed(1)}`);
    const dn = b.data.filter((d) => Number.isFinite(d[1]) && (!o.ylog || d[1] > 0)).map((d) => `${X(d[0]).toFixed(1)},${Y(d[1]).toFixed(1)}`).reverse();
    if (up.length > 1) s += `<polygon points="${up.concat(dn).join(' ')}" fill="${b.color}" opacity="0.16"/>`;
  }
  s += `<clipPath id="cc${(o.id || 'c')}"><rect x="${pl}" y="${pt - 2}" width="${iw}" height="${ih + 4}"/></clipPath><g clip-path="url(#cc${o.id || 'c'})">`;
  for (const se of S) {
    const pts = []; let seg = [];
    for (const [x, y] of se.data) { if (Number.isFinite(x) && Number.isFinite(y) && (!o.ylog || y > 0) && (!o.xlog || x > 0)) seg.push(`${X(x).toFixed(1)},${Y(y).toFixed(1)}`); else if (seg.length) { pts.push(seg); seg = []; } }
    if (seg.length) pts.push(seg);
    for (const p of pts) {
      if (se.dots) for (const q of p) { const [a, b] = q.split(','); s += `<circle cx="${a}" cy="${b}" r="${se.r || 2.4}" fill="${se.color}" opacity="${se.op ?? 0.85}"/>`; }
      else { if (p.length === 1 || se.marks) for (const q of p) { const [qa, qb] = q.split(','); s += `<circle cx="${qa}" cy="${qb}" r="${se.r || 3}" fill="${se.color}" opacity="${se.op ?? 1}"/>`; } }
      if (!se.dots) s += `<polyline points="${p.join(' ')}" fill="none" stroke="${se.color}" stroke-width="${se.w || 2}" ${se.dash ? `stroke-dasharray="${se.dash}"` : ''} stroke-linejoin="round" opacity="${se.op ?? 1}"/>`;
    }
  }
  if (o.vlines) for (const v of o.vlines) s += `<line x1="${X(v.x)}" x2="${X(v.x)}" y1="${pt}" y2="${pt + ih}" stroke="${v.color}" stroke-dasharray="3 3"/>`;
  s += `</g><line class="hover-l" x1="0" x2="0" y1="${pt}" y2="${pt + ih}" visibility="hidden"/></svg>`;
  return s;
}
function legendSwatch(s) { return s.dots ? `<svg width="14" height="12" aria-hidden="true"><circle cx="7" cy="6" r="3.6" fill="${s.color}"/></svg>` : `<svg width="30" height="12" aria-hidden="true"><line x1="1" y1="6" x2="29" y2="6" stroke="${s.color}" stroke-width="${Math.max(2, s.w || 2.2)}"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''}/>${s.marks ? `<circle cx="15" cy="6" r="3.2" fill="${s.color}"/>` : ''}</svg>`; }
function legendHTML(series) { return series.filter((s) => s.name).map((s) => `<span>${legendSwatch(s)}${SUB(s.name)}</span>`).join(''); }
function hookHover(svgWrap, series, readEl, fmtX) {
  const svg = svgWrap.querySelector('svg'); if (!svg || !svg.dataset.x0) return;
  const x0 = +svg.dataset.x0, x1 = +svg.dataset.x1, pl = +svg.dataset.pl, iw = +svg.dataset.iw, xl = svg.dataset.xlog === '1';
  const hl = svg.querySelector('.hover-l');
  svg.onmousemove = (e) => {
    const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal, px = ((e.clientX - r.left) / r.width) * vb.width;
    let x = x0 + ((px - pl) / iw) * (x1 - x0); if (xl) x = 10 ** x;
    if (px < pl || px > pl + iw) return;
    hl.setAttribute('x1', px); hl.setAttribute('x2', px); hl.setAttribute('visibility', 'visible');
    const parts = series.filter((s) => s.name && s.data.length).map((s) => { let b = s.data[0]; for (const d of s.data) if (Math.abs(d[0] - x) < Math.abs(b[0] - x)) b = d; return `${SUB(s.name)} <b>${fmtN(b[1], 5)}</b>`; });
    readEl.innerHTML = `${fmtX ? fmtX(x) : 'x = <b>' + fmtN(x, 4) + '</b>'} · ${parts.join(' · ')}`;
  };
  svg.onmouseleave = () => { hl.setAttribute('visibility', 'hidden'); readEl.innerHTML = ''; };
}

const $ = (id) => document.getElementById(id);
function lsGet(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
function lsSet(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage blocked */ } }
let toastT = 0;
function toast(msg) { const t = $('toast'); t.textContent = msg; t.classList.add('on'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('on'), 2600); }
function download(name, data, type = 'text/plain') {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}

/* parameter controls: number box + slider (log sliders for wide ranges) */
function ctlHTML(p, val, attr) {
  const id = `${attr}-${p.k}`, tip = esc(p.h || '');
  if (p.t === 'sel') return `<div class="pc"><label class="pc-l" for="${id}" title="${tip}">${esc(p.l)}</label><select class="sel" id="${id}" data-${attr}="${p.k}">${p.o.map(([v, l]) => `<option value="${v}"${v === val ? ' selected' : ''}>${esc(l)}</option>`).join('')}</select></div>`;
  if (p.t === 'bool') return `<label class="tgl" title="${tip}"><input type="checkbox" data-${attr}="${p.k}"${val ? ' checked' : ''}><span class="tgl-box"></span>${esc(p.l)}</label>`;
  const sv = p.log ? Math.round((1000 * Math.log(val / p.min)) / Math.log(p.max / p.min)) : val;
  const smin = p.log ? 0 : p.min, smax = p.log ? 1000 : p.max, sstep = p.log ? 1 : p.step || (p.t === 'int' ? 1 : (p.max - p.min) / 200);
  return `<div class="pf" data-pf="${p.k}"><label class="pf-l" for="${id}" title="${tip}"><span>${esc(p.l)}</span>${p.s ? `<span class="m">${SUB(p.s)}</span>` : ''}</label><input class="fld-i" id="${id}" data-${attr}="${p.k}" data-kind="box" value="${p.t === 'int' ? val : fmtN(val, 4).replace(/−/g, '-')}" inputmode="decimal"><input type="range" data-${attr}="${p.k}" data-kind="sl" min="${smin}" max="${smax}" step="${sstep}" value="${sv}" aria-label="${esc(p.l)}"></div>`;
}
function readCtl(p, el) {
  if (p.t === 'sel') return el.value;
  if (p.t === 'bool') return el.checked;
  let v;
  if (el.dataset.kind === 'sl') v = p.log ? p.min * Math.pow(p.max / p.min, +el.value / 1000) : +el.value;
  else v = parseFloat(String(el.value).replace('−', '-'));
  if (!Number.isFinite(v)) return null;
  if (p.t === 'int') v = Math.round(v);
  if (p.log && el.dataset.kind === 'sl') v = +v.toPrecision(3);
  return clamp(v, p.min, p.max);
}
function syncCtl(root, attr, p, v) {
  const box = root.querySelector(`[data-${attr}="${p.k}"][data-kind="box"]`), sl = root.querySelector(`[data-${attr}="${p.k}"][data-kind="sl"]`);
  if (box && document.activeElement !== box) box.value = p.t === 'int' ? v : fmtN(v, 4).replace(/−/g, '-');
  if (sl) sl.value = p.log ? Math.round((1000 * Math.log(v / p.min)) / Math.log(p.max / p.min)) : v;
}
function tilesHTML(arr) { return arr.map((t) => `<div class="tile"><div class="tile-l">${t.l}</div><div class="tile-v">${t.v}</div><div class="tile-s">${t.s || ''}</div></div>`).join(''); }
function chartInto(wrapId, legId, readId, spec, id) {
  const w = $(wrapId); if (!w) return;
  if (!spec || !(spec.series || spec.svg)) { w.innerHTML = ''; if (legId) $(legId).innerHTML = ''; return; }
  if (spec.svg) { w.innerHTML = spec.svg; if (legId) $(legId).innerHTML = spec.leg || ''; if (readId) $(readId).innerHTML = ''; return; }
  w.innerHTML = lineChart(Object.assign({ id }, spec));
  if (legId) $(legId).innerHTML = legendHTML(spec.series);
  if (readId) hookHover(w, spec.series, $(readId), spec.fmtX);
}
/* a palette with explicit colours for the report (light paper) */
const REP_PAL = { ink: '#18211b', ink3: '#66726a', grid: 'rgba(54,108,72,.14)' };


/* =====================================================================
   More helpers: complex numbers, special functions, colour, formatting
   ===================================================================== */
const Cx = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1]],
  mul: (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]],
  div: (a, b) => { const d = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; },
  sc: (a, s) => [a[0] * s, a[1] * s],
  abs: (a) => Math.hypot(a[0], a[1]),
  arg: (a) => Math.atan2(a[1], a[0]),
  conj: (a) => [a[0], -a[1]],
  exp: (a) => { const e = Math.exp(a[0]); return [e * Math.cos(a[1]), e * Math.sin(a[1])]; },
  log: (a) => [Math.log(Math.hypot(a[0], a[1])), Math.atan2(a[1], a[0])],
  sqrt: (a) => { const r = Math.hypot(a[0], a[1]), s = Math.sqrt((r + Math.abs(a[0])) / 2); if (s === 0) return [0, 0]; return a[0] >= 0 ? [s, a[1] / (2 * s)] : [Math.abs(a[1]) / (2 * s), a[1] >= 0 ? s : -s]; },
  sin: (a) => [Math.sin(a[0]) * Math.cosh(a[1]), Math.cos(a[0]) * Math.sinh(a[1])],
  cos: (a) => [Math.cos(a[0]) * Math.cosh(a[1]), -Math.sin(a[0]) * Math.sinh(a[1])],
  sinh: (a) => [Math.sinh(a[0]) * Math.cos(a[1]), Math.cosh(a[0]) * Math.sin(a[1])],
  cosh: (a) => [Math.cosh(a[0]) * Math.cos(a[1]), Math.sinh(a[0]) * Math.sin(a[1])],
  powi: (a, n) => { let r = [1, 0], b = a, k = Math.abs(n); while (k) { if (k & 1) r = Cx.mul(r, b); b = Cx.mul(b, b); k >>= 1; } return n < 0 ? Cx.div([1, 0], r) : r; },
  pow: (a, b) => { if (b[1] === 0 && Number.isInteger(b[0]) && Math.abs(b[0]) <= 64) return Cx.powi(a, b[0]); if (a[0] === 0 && a[1] === 0) return [0, 0]; return Cx.exp(Cx.mul(b, Cx.log(a))); },
};
const fmtC = (a, d = 4) => { if (!a) return '–'; const re = Math.abs(a[0]) < 5e-13 ? 0 : a[0], im = Math.abs(a[1]) < 5e-13 ? 0 : a[1]; if (im === 0) return fmtN(re, d); if (re === 0) return (im < 0 ? '−' : '') + (Math.abs(im) === 1 ? '' : fmtN(Math.abs(im), d)) + '<i>i</i>'; return `${fmtN(re, d)} ${im < 0 ? '−' : '+'} ${Math.abs(im) === 1 ? '' : fmtN(Math.abs(im), d)}<i>i</i>`; };
function gammaF(x) {
  if (x < 0.5) return Math.PI / (Math.sin(Math.PI * x) * gammaF(1 - x));
  x -= 1; const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  let a = c[0]; const t = x + 7.5; for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return Math.sqrt(TAU) * Math.pow(t, x + 0.5) * Math.exp(-t) * a;
}
function hsl(h, s, l) { h = ((h % 1) + 1) % 1; const a = s * Math.min(l, 1 - l); const f = (n) => { const k = (n + h * 12) % 12; return 255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1))); }; return [f(0), f(8), f(4)]; }
const DIVR = ramp(['#2457a6', '#79a8dc', '#ecedea', '#eda06d', '#c0392b']);
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
const wrapPi = (a) => { a = (a + Math.PI) % TAU; if (a < 0) a += TAU; return a - Math.PI; };
const mth = (s) => `<span class="m">${s}</span>`;
const eqn = (s) => `<span class="eqn">${s}</span>`;
const yes = (b) => (b ? '<span class="ok-t">yes</span>' : '<span class="bad-t">no</span>');
const ck = (b) => (b ? '✓' : '✗');
const css3 = (c) => (typeof c === 'number' ? '#' + c.toString(16).padStart(6, '0') : c);
const rgbCss = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const fmtP = (v) => (Number.isFinite(v) ? fmtN(v, 4) : '∞');
const vec2H = (v, d = 3) => `(${fmtN(v[0], d)}, ${fmtN(v[1], d)})`;
const vec3H = (v, d = 3) => `(${fmtN(v[0], d)}, ${fmtN(v[1], d)}, ${fmtN(v[2], d)})`;
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const n = norm(a); return n > 0 ? vscale(a, 1 / n) : a.slice(); };
const det2 = (a, b) => a[0] * b[1] - a[1] * b[0];
const mtxH = (M, d = 3) => `<table class="mtx">${M.map((r) => `<tr>${r.map((v) => `<td>${typeof v === 'string' ? v : fmtN(v, d)}</td>`).join('')}</tr>`).join('')}</table>`;
const binom = (n, k) => { if (k < 0 || k > n) return 0; let r = 1; for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i; return Math.round(r); };
function simpson(f, a, b, n = 400) { if (n % 2) n++; const h = (b - a) / n; let s = f(a) + f(b); for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * f(a + i * h); return (s * h) / 3; }

/* =====================================================================
   Expressions: a small parser for what you type (real and complex)
   ===================================================================== */
class ExprError extends Error {}
const FN1 = new Set(['sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'exp', 'log', 'ln', 'sqrt', 'abs', 'sign', 'floor', 'ceil', 'round', 'sec', 'csc', 'cot', 'step', 'frac', 'conj', 're', 'im', 'arg', 'cbrt']);
const FN2 = new Set(['min', 'max', 'pow', 'atan2', 'hypot', 'mod']);
function tokenize(src) {
  const t = [], s = String(src); let i = 0;
  while (i < s.length) {
    const c = s[i];
    if (/\s/.test(c)) { i++; continue; }
    if (/[0-9.]/.test(c)) { const m = /^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?/i.exec(s.slice(i)); if (!m) throw new ExprError(`Bad number near "${s.slice(i, i + 6)}"`); t.push({ t: 'n', v: parseFloat(m[0]) }); i += m[0].length; continue; }
    if (/[A-Za-z_πθφ]/.test(c)) { const m = /^[A-Za-z_πθφ][A-Za-z_0-9]*/.exec(s.slice(i)); t.push({ t: 'id', v: m[0] }); i += m[0].length; continue; }
    if ('+-*/^(),'.includes(c)) { t.push({ t: 'op', v: c }); i++; continue; }
    if (c === '−') { t.push({ t: 'op', v: '-' }); i++; continue; }
    if (c === '·' || c === '×') { t.push({ t: 'op', v: '*' }); i++; continue; }
    if (c === '²') { t.push({ t: 'op', v: '^' }, { t: 'n', v: 2 }); i++; continue; }
    if (c === '³') { t.push({ t: 'op', v: '^' }, { t: 'n', v: 3 }); i++; continue; }
    throw new ExprError(`Unexpected "${c}"`);
  }
  return t;
}
function parseExpr(src, vars, cplx) {
  const T = tokenize(src); let i = 0;
  if (!T.length) throw new ExprError('Empty expression');
  const eat = (v) => { const k = T[i]; if (k && k.t === 'op' && k.v === v) { i++; return true; } return false; };
  const need = (v) => { if (!eat(v)) throw new ExprError(`Expected "${v}"`); };
  const expr = () => { let a = term(); for (;;) { if (eat('+')) a = { k: 'b', op: '+', a, b: term() }; else if (eat('-')) a = { k: 'b', op: '-', a, b: term() }; else return a; } };
  const term = () => { let a = unary(); for (;;) { if (eat('*')) a = { k: 'b', op: '*', a, b: unary() }; else if (eat('/')) a = { k: 'b', op: '/', a, b: unary() }; else { const k = T[i]; if (k && (k.t === 'n' || k.t === 'id' || (k.t === 'op' && k.v === '('))) a = { k: 'b', op: '*', a, b: power() }; else return a; } } };
  const unary = () => { if (eat('-')) return { k: 'u', a: unary() }; if (eat('+')) return unary(); return power(); };
  const power = () => { const b = atom(); if (eat('^')) return { k: 'b', op: '^', a: b, b: unary() }; return b; };
  const atom = () => {
    const k = T[i++]; if (!k) throw new ExprError('The expression ends too early');
    if (k.t === 'n') return { k: 'n', v: k.v };
    if (k.t === 'op' && k.v === '(') { const e = expr(); need(')'); return e; }
    if (k.t === 'id') {
      const n = k.v;
      if (FN1.has(n) || FN2.has(n)) { need('('); const args = [expr()]; while (eat(',')) args.push(expr()); need(')'); if (FN1.has(n) && args.length !== 1) throw new ExprError(`${n}() takes one argument`); if (FN2.has(n) && args.length !== 2) throw new ExprError(`${n}() takes two arguments`); return { k: 'f', n, args }; }
      if (n === 'pi' || n === 'π') return { k: 'c', n: 'pi' };
      if (n === 'e' && !vars.includes('e')) return { k: 'c', n: 'e' };
      if (cplx && n === 'i' && !vars.includes('i')) return { k: 'c', n: 'i' };
      if (vars.includes(n)) return { k: 'v', n };
      throw new ExprError(`Unknown name "${n}" (variables: ${vars.join(', ')})`);
    }
    throw new ExprError(`Unexpected "${k.v}"`);
  };
  const e = expr(); if (i < T.length) throw new ExprError(`Unexpected "${T[i].v}"`);
  return e;
}
const RF = {
  sin: (a) => `Math.sin(${a})`, cos: (a) => `Math.cos(${a})`, tan: (a) => `Math.tan(${a})`, asin: (a) => `Math.asin(${a})`, acos: (a) => `Math.acos(${a})`, atan: (a) => `Math.atan(${a})`,
  sinh: (a) => `Math.sinh(${a})`, cosh: (a) => `Math.cosh(${a})`, tanh: (a) => `Math.tanh(${a})`, exp: (a) => `Math.exp(${a})`, log: (a) => `Math.log(${a})`, ln: (a) => `Math.log(${a})`,
  sqrt: (a) => `Math.sqrt(${a})`, abs: (a) => `Math.abs(${a})`, sign: (a) => `Math.sign(${a})`, floor: (a) => `Math.floor(${a})`, ceil: (a) => `Math.ceil(${a})`, round: (a) => `Math.round(${a})`,
  sec: (a) => `(1/Math.cos(${a}))`, csc: (a) => `(1/Math.sin(${a}))`, cot: (a) => `(1/Math.tan(${a}))`, step: (a) => `((${a})>=0?1:0)`, frac: (a) => `((${a})-Math.floor(${a}))`, cbrt: (a) => `Math.cbrt(${a})`,
  re: (a) => `(${a})`, im: () => '0', conj: (a) => `(${a})`, arg: (a) => `((${a})<0?Math.PI:0)`,
  min: (a, b) => `Math.min(${a},${b})`, max: (a, b) => `Math.max(${a},${b})`, pow: (a, b) => `Math.pow(${a},${b})`, atan2: (a, b) => `Math.atan2(${a},${b})`, hypot: (a, b) => `Math.hypot(${a},${b})`, mod: (a, b) => `((((${a})%(${b}))+(${b}))%(${b}))`,
};
function jsOf(e) {
  switch (e.k) {
    case 'n': return '(' + e.v + ')';
    case 'c': return e.n === 'pi' ? 'Math.PI' : 'Math.E';
    case 'v': return e.n;
    case 'u': return `(-${jsOf(e.a)})`;
    case 'b': return e.op === '^' ? `Math.pow(${jsOf(e.a)},${jsOf(e.b)})` : `(${jsOf(e.a)}${e.op}${jsOf(e.b)})`;
    case 'f': return RF[e.n](...e.args.map(jsOf));
  }
  throw new ExprError('Bad expression');
}
/* compile a real expression in the given variables: returns f(...vars) */
function compileReal(src, vars) {
  const ast = parseExpr(src, vars, false);
  const fn = new Function(...vars, '"use strict"; return ' + jsOf(ast) + ';');
  return fn;
}
/* compile a complex expression in z: returns f([re, im]) → [re, im] */
function compileCplx(src) {
  const ast = parseExpr(src, ['z'], true);
  const CF1 = { sin: Cx.sin, cos: Cx.cos, tan: (a) => Cx.div(Cx.sin(a), Cx.cos(a)), sinh: Cx.sinh, cosh: Cx.cosh, tanh: (a) => Cx.div(Cx.sinh(a), Cx.cosh(a)), exp: Cx.exp, log: Cx.log, ln: Cx.log, sqrt: Cx.sqrt, abs: (a) => [Cx.abs(a), 0], conj: Cx.conj, re: (a) => [a[0], 0], im: (a) => [a[1], 0], arg: (a) => [Cx.arg(a), 0], sec: (a) => Cx.div([1, 0], Cx.cos(a)), csc: (a) => Cx.div([1, 0], Cx.sin(a)), cot: (a) => Cx.div(Cx.cos(a), Cx.sin(a)), cbrt: (a) => Cx.pow(a, [1 / 3, 0]) };
  const build = (e) => {
    switch (e.k) {
      case 'n': { const v = [e.v, 0]; return () => v; }
      case 'c': { const v = e.n === 'pi' ? [Math.PI, 0] : e.n === 'e' ? [Math.E, 0] : [0, 1]; return () => v; }
      case 'v': return (z) => z;
      case 'u': { const a = build(e.a); return (z) => { const r = a(z); return [-r[0], -r[1]]; }; }
      case 'b': {
        const a = build(e.a), b = build(e.b);
        if (e.op === '+') return (z) => Cx.add(a(z), b(z));
        if (e.op === '-') return (z) => Cx.sub(a(z), b(z));
        if (e.op === '*') return (z) => Cx.mul(a(z), b(z));
        if (e.op === '/') return (z) => Cx.div(a(z), b(z));
        if (e.b.k === 'n' && Number.isInteger(e.b.v)) { const n = e.b.v; return (z) => Cx.powi(a(z), n); }
        return (z) => Cx.pow(a(z), b(z));
      }
      case 'f': {
        if (CF1[e.n]) { const a = build(e.args[0]), f = CF1[e.n]; return (z) => f(a(z)); }
        if (e.n === 'pow') { const a = build(e.args[0]), b = build(e.args[1]); return (z) => Cx.pow(a(z), b(z)); }
        throw new ExprError(`${e.n}() is not available for complex numbers`);
      }
    }
    throw new ExprError('Bad expression');
  };
  return build(ast);
}

/* =====================================================================
   A 2-D drawing plane: world coordinates, pan and zoom, draggable handles
   ===================================================================== */
class Plane {
  constructor(cv) {
    this.cv = cv; this.ctx = cv.getContext('2d');
    this.dom = null; this.want = null; this.home = null;
    this.pad = { l: 46, r: 12, t: 10, b: 30 };
    this.equal = true; this.axes = 'frame'; this.canPan = true; this.canZoom = true; this.labels = ['', ''];
    this.handles = null; this.onDrag = null; this.onDragEnd = null; this.onClick = null; this.onHover = null; this.onView = null;
    this._rc = {};
    this._bind();
  }
  size() {
    const r = this.cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(50, Math.round(r.width)), h = Math.max(50, Math.round(r.height));
    if (this.cv.width !== Math.round(w * dpr) || this.cv.height !== Math.round(h * dpr)) { this.cv.width = Math.round(w * dpr); this.cv.height = Math.round(h * dpr); }
    this.W = w; this.H = h; this.dpr = dpr;
    return { w, h };
  }
  plotRect() { const L = this.labels || ['', ''], p = this.axes === 'frame' ? { l: this.pad.l, r: this.pad.r, t: L[1] ? 26 : this.pad.t, b: L[0] ? 38 : this.pad.b } : { l: 3, r: 3, t: 3, b: 3 }; return { x: p.l, y: p.t, w: this.W - p.l - p.r, h: this.H - p.t - p.b }; }
  isHome() { const a = this.want, b = this.home; if (!a || !b) return true; const s = Math.max(Math.abs(b.x1 - b.x0), Math.abs(b.y1 - b.y0)) * 1e-6; return ['x0', 'x1', 'y0', 'y1'].every((k) => Math.abs(a[k] - b[k]) <= s); }
  resetView() { if (!this.home) return; this.want = Object.assign({}, this.home); this.fit(); if (this.onView) this.onView(); }
  setDomain(d) { this.want = Object.assign({}, d); this.home = Object.assign({}, d); this.size(); this.fit(); }
  fit() {
    if (!this.want) return; if (!this.W) this.size();
    const w = this.want, R = this.plotRect();
    if (!this.equal) { this.dom = Object.assign({}, w); return; }
    const rx = w.x1 - w.x0, ry = w.y1 - w.y0, s = Math.max(rx / R.w, ry / R.h), cx = (w.x0 + w.x1) / 2, cy = (w.y0 + w.y1) / 2;
    this.dom = { x0: cx - (s * R.w) / 2, x1: cx + (s * R.w) / 2, y0: cy - (s * R.h) / 2, y1: cy + (s * R.h) / 2 };
  }
  sx(x) { const R = this.plotRect(), d = this.dom; return R.x + ((x - d.x0) / (d.x1 - d.x0)) * R.w; }
  sy(y) { const R = this.plotRect(), d = this.dom; return R.y + R.h - ((y - d.y0) / (d.y1 - d.y0)) * R.h; }
  wx(px) { const R = this.plotRect(), d = this.dom; return d.x0 + ((px - R.x) / R.w) * (d.x1 - d.x0); }
  wy(py) { const R = this.plotRect(), d = this.dom; return d.y0 + ((R.y + R.h - py) / R.h) * (d.y1 - d.y0); }
  get kx() { const R = this.plotRect(); return R.w / (this.dom.x1 - this.dom.x0); }
  get ky() { const R = this.plotRect(); return R.h / (this.dom.y1 - this.dom.y0); }
  paint(fn) {
    const { w, h } = this.size();
    if (this._sw !== w || this._sh !== h) { this._sw = w; this._sh = h; this.fit(); }
    const c = this.ctx, T = themeCols(), R = this.plotRect();
    c.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    c.clearRect(0, 0, w, h); c.fillStyle = T.field; c.fillRect(0, 0, w, h);
    if (!this.dom) return;
    c.save(); c.beginPath(); c.rect(R.x, R.y, R.w, R.h); c.clip(); c.lineCap = 'round'; c.lineJoin = 'round';
    try { fn(c, this, T); } catch (e) { console.error(e); }
    if (this.handles) { let hs = []; try { hs = this.handles() || []; } catch (e) { console.error(e); } for (const hd of hs) this.drawHandle(c, hd, T); }
    c.restore();
    if (this.axes === 'frame') this.frame(c, T);
  }
  frame(c, T) {
    const R = this.plotRect(), d = this.dom;
    c.strokeStyle = T.rule2; c.lineWidth = 1; c.setLineDash([]); c.strokeRect(R.x + 0.5, R.y + 0.5, R.w - 1, R.h - 1);
    c.fillStyle = T.ink3; c.font = '11px "STIX Two Text", serif'; c.textAlign = 'center'; c.textBaseline = 'top';
    const dig = (t, a, b) => clamp(Math.ceil(Math.log10(Math.max(Math.abs(a), Math.abs(b)) || 1) - Math.log10(t.length > 1 ? Math.abs(t[1] - t[0]) : 1)) + 1, 3, 9), xt = niceTicks(d.x0, d.x1, Math.max(3, Math.floor(R.w / 90))), yt = niceTicks(d.y0, d.y1, Math.max(3, Math.floor(R.h / 60))), dx = dig(xt, d.x0, d.x1), dy = dig(yt, d.y0, d.y1);
    for (const v of xt) { const px = this.sx(v); c.fillRect(px, R.y + R.h, 1, 4); c.fillText(this.tickFmt ? this.tickFmt(v, 0) : fmtN(v, dx), px, R.y + R.h + 6); }
    c.textAlign = 'right'; c.textBaseline = 'middle';
    for (const v of yt) { const py = this.sy(v); c.fillRect(R.x - 4, py, 4, 1); c.fillText(this.tickFmt ? this.tickFmt(v, 1) : fmtN(v, dy), R.x - 6, py); }
    c.font = 'italic 13px "STIX Two Text", serif'; c.fillStyle = T.ink2; c.textAlign = 'right'; c.textBaseline = 'bottom';
    if (this.labels[0]) c.fillText(this.labels[0] + '  →', R.x + R.w, R.y + R.h + 35);
    if (this.labels[1]) { c.textAlign = 'left'; c.fillText('↑  ' + this.labels[1], Math.max(2, R.x - 30), R.y - 7); }
  }
  drawHandle(c, hd, T) {
    const X = this.sx(hd.x), Y = this.sy(hd.y), r = hd.r || 6.5, col = hd.col || T.blue;
    c.setLineDash([]);
    c.beginPath(); c.arc(X, Y, r + 3, 0, TAU); c.fillStyle = rgba(T.field.length === 7 ? T.field : '#ffffff', 0.75); c.fill();
    c.beginPath(); if (hd.sq) c.rect(X - r, Y - r, 2 * r, 2 * r); else c.arc(X, Y, r, 0, TAU);
    c.fillStyle = hd.hollow ? T.field : col; c.fill(); c.lineWidth = hd.hollow ? 2.4 : 1.4; c.strokeStyle = hd.hollow ? col : T.ink; c.stroke();
    if (hd.label) { c.font = 'italic 600 15px "STIX Two Text", serif'; c.textAlign = 'left'; c.textBaseline = 'bottom'; c.lineWidth = 3.5; c.strokeStyle = rgba(T.field.length === 7 ? T.field : '#ffffff', 0.85); c.strokeText(hd.label, X + r + 3, Y - r + 1); c.fillStyle = col; c.fillText(hd.label, X + r + 3, Y - r + 1); }
  }
  /* drawing helpers, world coordinates */
  dot(c, x, y, r, fill, stroke, lw = 1.5) { c.beginPath(); c.arc(this.sx(x), this.sy(y), r, 0, TAU); if (fill) { c.fillStyle = fill; c.fill(); } if (stroke) { c.strokeStyle = stroke; c.lineWidth = lw; c.setLineDash([]); c.stroke(); } }
  path(c, pts, close) { c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(this.sx(p[0]), this.sy(p[1])) : c.moveTo(this.sx(p[0]), this.sy(p[1])))); if (close) c.closePath(); }
  line(c, pts, col, lw = 1.6, dash, alpha = 1) { if (pts.length < 2) return; this.path(c, pts); c.strokeStyle = col; c.lineWidth = lw; c.setLineDash(dash || []); c.globalAlpha = alpha; c.stroke(); c.globalAlpha = 1; c.setLineDash([]); }
  poly(c, pts, fill, stroke, lw = 1.4, dash) { if (pts.length < 2) return; this.path(c, pts, true); if (fill) { c.fillStyle = fill; c.fill(); } if (stroke) { c.strokeStyle = stroke; c.lineWidth = lw; c.setLineDash(dash || []); c.stroke(); c.setLineDash([]); } }
  seg(c, x0, y0, x1, y1, col, lw = 1.4, dash) { c.beginPath(); c.moveTo(this.sx(x0), this.sy(y0)); c.lineTo(this.sx(x1), this.sy(y1)); c.strokeStyle = col; c.lineWidth = lw; c.setLineDash(dash || []); c.stroke(); c.setLineDash([]); }
  arrow(c, x0, y0, x1, y1, col, lw = 2, head = 10) {
    const a = this.sx(x0), b = this.sy(y0), p = this.sx(x1), q = this.sy(y1), L = Math.hypot(p - a, q - b);
    if (L < 0.5) return; const hh = Math.min(head, L * 0.45), ux = (p - a) / L, uy = (q - b) / L;
    c.setLineDash([]); c.strokeStyle = col; c.fillStyle = col; c.lineWidth = lw; c.beginPath(); c.moveTo(a, b); c.lineTo(p - ux * hh * 0.7, q - uy * hh * 0.7); c.stroke();
    c.beginPath(); c.moveTo(p, q); c.lineTo(p - ux * hh - uy * hh * 0.42, q - uy * hh + ux * hh * 0.42); c.lineTo(p - ux * hh + uy * hh * 0.42, q - uy * hh - ux * hh * 0.42); c.closePath(); c.fill();
  }
  circle(c, cx, cy, r, stroke, lw = 1.4, fill, dash) { c.beginPath(); c.ellipse(this.sx(cx), this.sy(cy), Math.abs(r * this.kx), Math.abs(r * this.ky), 0, 0, TAU); if (fill) { c.fillStyle = fill; c.fill(); } if (stroke) { c.strokeStyle = stroke; c.lineWidth = lw; c.setLineDash(dash || []); c.stroke(); c.setLineDash([]); } }
  text(c, x, y, s, o = {}) {
    c.font = o.font || '13px Archivo, Arial, sans-serif'; c.textAlign = o.align || 'left'; c.textBaseline = o.base || 'middle';
    const X = this.sx(x) + (o.dx || 0), Y = this.sy(y) + (o.dy || 0);
    if (o.halo !== false) { c.lineWidth = o.hw || 3.5; c.strokeStyle = o.haloCol || rgba(themeCols().field.length === 7 ? themeCols().field : '#ffffff', 0.85); c.strokeText(s, X, Y); }
    c.fillStyle = o.col || themeCols().ink; c.fillText(s, X, Y);
  }
  mtext(c, x, y, s, col, o = {}) { this.text(c, x, y, s, Object.assign({ font: `italic ${o.size || 15}px "STIX Two Text", serif`, col }, o)); }
  gridLines(c, step, col, lw = 1, x0, y0) {
    const d = this.dom, ox = x0 || 0, oy = y0 || 0; c.strokeStyle = col; c.lineWidth = lw; c.setLineDash([]); c.beginPath();
    if ((d.x1 - d.x0) / step < 400) for (let k = Math.ceil((d.x0 - ox) / step); ox + k * step <= d.x1; k++) { const X = Math.round(this.sx(ox + k * step)) + 0.5; c.moveTo(X, this.sy(d.y0)); c.lineTo(X, this.sy(d.y1)); }
    if ((d.y1 - d.y0) / step < 400) for (let k = Math.ceil((d.y0 - oy) / step); oy + k * step <= d.y1; k++) { const Y = Math.round(this.sy(oy + k * step)) + 0.5; c.moveTo(this.sx(d.x0), Y); c.lineTo(this.sx(d.x1), Y); }
    c.stroke();
  }
  originAxes(c, T, lab = ['', '']) {
    const d = this.dom; c.setLineDash([]);
    this.arrow(c, d.x0, 0, d.x1, 0, T.ink3, 1.1, 8); this.arrow(c, 0, d.y0, 0, d.y1, T.ink3, 1.1, 8);
    if (lab[0]) this.mtext(c, d.x1, 0, lab[0], T.ink2, { dx: -14, dy: 12, align: 'right' });
    if (lab[1]) this.mtext(c, 0, d.y1, lab[1], T.ink2, { dx: 10, dy: 10 });
  }
  /* a per-pixel picture of fn(x, y, out) (out = [r, g, b, a]); cached until key or view changes */
  raster(slot, key, fn, q = 2) {
    const R = this.plotRect(), d = this.dom;
    const k = key + '|' + [d.x0, d.x1, d.y0, d.y1].map((v) => v.toPrecision(8)).join(',') + ',' + Math.round(R.w) + ',' + Math.round(R.h) + ',' + q;
    let rc = this._rc[slot];
    if (!rc || rc.k !== k) {
      const W = Math.max(4, Math.round(R.w / q)), H = Math.max(4, Math.round(R.h / q)), img = new ImageData(W, H), D = img.data, out = [0, 0, 0, 255];
      for (let j = 0; j < H; j++) {
        const y = d.y1 - ((j + 0.5) / H) * (d.y1 - d.y0);
        for (let i = 0; i < W; i++) { const x = d.x0 + ((i + 0.5) / W) * (d.x1 - d.x0); out[3] = 255; fn(x, y, out); const o = (j * W + i) * 4; D[o] = out[0]; D[o + 1] = out[1]; D[o + 2] = out[2]; D[o + 3] = out[3]; }
      }
      const cv = (rc && rc.cv) || document.createElement('canvas'); cv.width = W; cv.height = H; cv.getContext('2d').putImageData(img, 0, 0);
      rc = this._rc[slot] = { k, cv };
    }
    const c = this.ctx; c.imageSmoothingEnabled = true; c.drawImage(rc.cv, R.x, R.y, R.w, R.h);
  }
  /* contour lines of fn on a grid over the view (world-coordinate segments), cached */
  contours(slot, key, fn, levels, G = 140) {
    const d = this.dom, R = this.plotRect(), H = Math.max(10, Math.round((G * R.h) / R.w));
    const k = key + '|' + [d.x0, d.x1, d.y0, d.y1].map((v) => v.toPrecision(8)).join(',') + '|' + levels.join(',') + '|' + G;
    let rc = this._rc['c' + slot];
    if (!rc || rc.k !== k) {
      const Z = new Float64Array(G * H);
      for (let j = 0; j < H; j++) { const y = d.y0 + ((d.y1 - d.y0) * j) / (H - 1); for (let i = 0; i < G; i++) { const v = fn(d.x0 + ((d.x1 - d.x0) * i) / (G - 1), y); Z[j * G + i] = Number.isFinite(v) ? v : NaN; } }
      const out = levels.map((l) => { const s = marching(Z, G, H, l); for (let q = 0; q < s.length; q += 2) { s[q] = d.x0 + ((d.x1 - d.x0) * s[q]) / (G - 1); s[q + 1] = d.y0 + ((d.y1 - d.y0) * s[q + 1]) / (H - 1); } return { l, s }; });
      rc = this._rc['c' + slot] = { k, out };
    }
    return rc.out;
  }
  segs(c, s, col, lw = 1, dash, alpha = 1) { c.beginPath(); for (let q = 0; q < s.length; q += 4) { c.moveTo(this.sx(s[q]), this.sy(s[q + 1])); c.lineTo(this.sx(s[q + 2]), this.sy(s[q + 3])); } c.strokeStyle = col; c.lineWidth = lw; c.globalAlpha = alpha; c.setLineDash(dash || []); c.stroke(); c.globalAlpha = 1; c.setLineDash([]); }
  _bind() {
    const cv = this.cv; let down = null;
    const pos = (e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const hit = (p) => { if (!this.handles || !this.dom) return null; let best = null, bd = 17, hs = []; try { hs = this.handles() || []; } catch (e) { hs = []; } for (const h of hs) { if (h.fixed) continue; const d = Math.hypot(this.sx(h.x) - p[0], this.sy(h.y) - p[1]); if (d < bd) { bd = d; best = h; } } return best; };
    cv.addEventListener('pointerdown', (e) => { if (!this.dom) return; const p = pos(e), h = hit(p); down = { p, want: Object.assign({}, this.want), moved: false, h }; try { cv.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ } if (h) cv.style.cursor = 'grabbing'; });
    cv.addEventListener('pointermove', (e) => {
      if (!this.dom) return; const p = pos(e);
      if (down) {
        const dx = p[0] - down.p[0], dy = p[1] - down.p[1];
        if (!down.moved && Math.hypot(dx, dy) > 3) down.moved = true;
        if (down.h) { if (down.moved && this.onDrag) this.onDrag(down.h.id, this.wx(p[0]), this.wy(p[1]), down.h); }
        else if (down.moved && this.canPan) {
          const R = this.plotRect(), w0 = down.want, sx = (this.dom.x1 - this.dom.x0) / R.w, sy = (this.dom.y1 - this.dom.y0) / R.h;
          this.want = { x0: w0.x0 - dx * sx, x1: w0.x1 - dx * sx, y0: w0.y0 + dy * sy, y1: w0.y1 + dy * sy }; this.fit(); if (this.onView) this.onView();
        }
      } else {
        cv.style.cursor = hit(p) ? 'grab' : this.onClick ? 'crosshair' : this.canPan ? 'move' : 'default';
        if (this.onHover) this.onHover(this.wx(p[0]), this.wy(p[1]));
      }
    });
    cv.addEventListener('pointerup', (e) => {
      if (!down) return; const p = pos(e), R = this.plotRect();
      if (!down.moved && !down.h && this.onClick && p[0] >= R.x && p[0] <= R.x + R.w && p[1] >= R.y && p[1] <= R.y + R.h) this.onClick(this.wx(p[0]), this.wy(p[1]), e);
      if (down.h && this.onDragEnd) this.onDragEnd(down.h.id);
      down = null; cv.style.cursor = '';
    });
    cv.addEventListener('pointercancel', () => { down = null; });
    cv.addEventListener('pointerleave', () => { if (!down && this.onHover) this.onHover(null); });
    cv.addEventListener('wheel', (e) => {
      if (!this.dom || !this.canZoom) return; if (!(e.ctrlKey || e.metaKey)) { if (this.onWheelHint) this.onWheelHint(); return; } e.preventDefault();
      const p = pos(e), wx = this.wx(p[0]), wy = this.wy(p[1]), s = Math.exp(Math.sign(e.deltaY) * 0.14), w = this.want;
      this.want = { x0: wx + (w.x0 - wx) * s, x1: wx + (w.x1 - wx) * s, y0: wy + (w.y0 - wy) * s, y1: wy + (w.y1 - wy) * s }; this.fit(); if (this.onView) this.onView();
    }, { passive: false });
    cv.addEventListener('dblclick', () => { if (this.home && (this.canPan || this.canZoom)) { this.want = Object.assign({}, this.home); this.fit(); if (this.onView) this.onView(); } });
  }
}

/* =====================================================================
   A 3-D view (three.js) with its own orbit controller and helpers
   ===================================================================== */
class View3D {
  constructor(host) {
    this.host = host; this.ok = false; this.need = true; this.spin = false;
    if (typeof THREE === 'undefined') return;
    try { this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: true }); } catch (e) { return; }
    this.ok = true;
    const R = this.renderer; R.setPixelRatio(Math.min(2, window.devicePixelRatio || 1)); host.appendChild(R.domElement);
    this.scene = new THREE.Scene();
    this.cam = new THREE.PerspectiveCamera(36, 1, 0.01, 400); this.scene.add(this.cam);
    this.home = { th: -0.95, ph: 0.42, r: 6, tx: 0, ty: 0, tz: 0 }; this.orb = Object.assign({}, this.home);
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.52));
    const d1 = new THREE.DirectionalLight(0xffffff, 0.58); d1.position.set(-1.2, 1.4, 2); this.cam.add(d1);
    const d2 = new THREE.DirectionalLight(0xffffff, 0.22); d2.position.set(1, -2, 6); this.scene.add(d2);
    this.stat = new THREE.Group(); this.dyn = new THREE.Group(); this.scene.add(this.stat); this.scene.add(this.dyn);
    this.key = null;
    this._bind();
  }
  _bind() {
    const el = this.renderer.domElement; let d = null, hovT = 0;
    /* picking: any object (or an ancestor) with userData.pick is clickable; onPick(id) and onHover(id) report it */
    this.ray = new THREE.Raycaster(); this.ray.params.Line = { threshold: 0.04 }; this.ray.params.Points = { threshold: 0.06 };
    this.pickAt = (e) => {
      if (!this.pickOn) return null;
      const r = el.getBoundingClientRect(), m = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      this.cam.updateMatrixWorld(); this.ray.setFromCamera(m, this.cam);
      let hits = []; try { hits = this.ray.intersectObjects([this.stat, this.dyn], true); } catch (_) { hits = []; }
      for (const h of hits) { if (h.object.userData && h.object.userData.picks && h.instanceId !== undefined && h.object.visible !== false) return h.object.userData.picks[h.instanceId]; let o = h.object; while (o && (!o.userData || o.userData.pick === undefined)) o = o.parent; if (o && o.visible !== false) return o.userData.pick; }
      return null;
    };
    el.addEventListener('pointerdown', (e) => { d = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moved: false, pan: e.button === 2 || e.shiftKey }; this.fly = null; try { el.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ } });
    el.addEventListener('pointermove', (e) => {
      if (!d) {
        if (!this.pickOn) return; const t = performance.now(); if (t - hovT < 40) return; hovT = t;
        const id = this.pickAt(e); if (id !== this.hov) { this.hov = id; el.style.cursor = id !== null ? 'pointer' : ''; if (this.onHover) this.onHover(id, e); }
        return;
      }
      const dx = e.clientX - d.x, dy = e.clientY - d.y; d.x = e.clientX; d.y = e.clientY;
      if (!d.moved && Math.hypot(e.clientX - d.x0, e.clientY - d.y0) > 4) d.moved = true;
      const o = this.orb;
      if (d.pan) { const s = o.r * 0.0016, rx = -Math.sin(o.th), ry = Math.cos(o.th), ux = -Math.sin(o.ph) * Math.cos(o.th), uy = -Math.sin(o.ph) * Math.sin(o.th), uz = Math.cos(o.ph); o.tx -= rx * dx * s - ux * dy * s; o.ty -= ry * dx * s - uy * dy * s; o.tz += uz * dy * s; }
      else { o.th -= dx * 0.008; o.ph = clamp(o.ph + dy * 0.008, -1.5, 1.5); }
      this.need = true;
    });
    el.addEventListener('pointerup', (e) => { if (d && !d.moved && this.pickOn && this.onPick) { const id = this.pickAt(e); if (id !== null) this.onPick(id, e); } d = null; });
    el.addEventListener('pointercancel', () => (d = null));
    el.addEventListener('pointerleave', () => { if (this.hov !== null && this.hov !== undefined) { this.hov = null; el.style.cursor = ''; if (this.onHover) this.onHover(null); } });
    el.addEventListener('contextmenu', (e) => e.preventDefault());
    el.addEventListener('wheel', (e) => { if (!(e.ctrlKey || e.metaKey)) { if (this.onWheelHint) this.onWheelHint(); return; } e.preventDefault(); this.fly = null; this.orb.r = clamp(this.orb.r * Math.exp(Math.sign(e.deltaY) * 0.1), 0.3, 160); this.need = true; }, { passive: false });
    el.addEventListener('dblclick', () => this.view('iso'));
  }
  setHome(o) { this.home = Object.assign({ th: -0.95, ph: 0.42, r: 6, tx: 0, ty: 0, tz: 0 }, o || {}); this.orb = Object.assign({}, this.home); this.need = true; }
  view(n) { const o = this.orb; Object.assign(o, this.home); if (n === 'top') { o.th = -Math.PI / 2; o.ph = 1.5; } else if (n === 'front') { o.th = -Math.PI / 2; o.ph = 0.01; } else if (n === 'side') { o.th = 0; o.ph = 0.01; } this.need = true; }
  setKey(k) { if (this.key === k) return false; this.key = k; this.clear(this.stat); this.clear(this.dyn); this.need = true; return true; }
  clear(g) {
    const disp = (o) => { for (const ch of o.children.slice()) disp(ch); if (o.geometry) o.geometry.dispose(); if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { if (m.map) m.map.dispose(); m.dispose(); }); };
    for (const ch of g.children.slice()) { disp(ch); g.remove(ch); }
    this.need = true;
  }
  mat(color, o = {}) {
    const op = o.opacity ?? 1;
    return new THREE.MeshPhongMaterial({ color: new THREE.Color(o.vc ? 0xffffff : color ?? 0xffffff), vertexColors: !!o.vc, side: THREE.DoubleSide, shininess: o.shine ?? 38, specular: new THREE.Color(o.spec ?? 0x2a2a2a), transparent: op < 1, opacity: op, depthWrite: op >= 1 || !!o.depthWrite, flatShading: !!o.flat, emissive: new THREE.Color(o.emissive ?? 0x000000) });
  }
  /* parametric surface fn(u, v) → [x, y, z]; o.colorFn(u, v, P) → [r, g, b] in 0..1 */
  surface(g, fn, o = {}) {
    const nu = o.nu || 64, nv = o.nv || 64, [u0, u1] = o.u || [0, 1], [v0, v1] = o.v || [0, 1];
    const N = (nu + 1) * (nv + 1), pos = new Float32Array(N * 3), col = o.colorFn ? new Float32Array(N * 3) : null;
    for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) {
      const u = u0 + ((u1 - u0) * i) / nu, v = v0 + ((v1 - v0) * j) / nv, k = j * (nu + 1) + i, P = fn(u, v);
      const ok = P && Number.isFinite(P[0]) && Number.isFinite(P[1]) && Number.isFinite(P[2]);
      pos[k * 3] = ok ? P[0] : 0; pos[k * 3 + 1] = ok ? P[1] : 0; pos[k * 3 + 2] = ok ? P[2] : 0;
      if (col) { const c = o.colorFn(u, v, P); col[k * 3] = c[0]; col[k * 3 + 1] = c[1]; col[k * 3 + 2] = c[2]; }
    }
    const idx = [];
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) { const a = j * (nu + 1) + i, b = a + 1, c = a + nu + 1, d = c + 1; idx.push(a, b, d, a, d, c); }
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); if (col) geo.setAttribute('color', new THREE.BufferAttribute(col, 3)); geo.setIndex(idx); geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, this.mat(o.color ?? 0x8fb6e0, Object.assign({}, o, { vc: !!col }))); if (o.order) m.renderOrder = o.order; g.add(m);
    if (o.wire) {
      const L = [], nw = o.wire, nwv = o.wireV || nw, st = o.wireRes || 48;
      for (let a = 0; a <= nw; a++) { const u = u0 + ((u1 - u0) * a) / nw; for (let b = 0; b < st; b++) { const p = fn(u, v0 + ((v1 - v0) * b) / st), q = fn(u, v0 + ((v1 - v0) * (b + 1)) / st); if (p && q) L.push(...p, ...q); } }
      for (let a = 0; a <= nwv; a++) { const v = v0 + ((v1 - v0) * a) / nwv; for (let b = 0; b < st; b++) { const p = fn(u0 + ((u1 - u0) * b) / st, v), q = fn(u0 + ((u1 - u0) * (b + 1)) / st, v); if (p && q) L.push(...p, ...q); } }
      this.segs(g, L, o.wireColor ?? (isDark() ? 0xeef2f7 : 0x18211b), o.wireOpacity ?? 0.22);
    }
    return m;
  }
  segs(g, flat, color, opacity = 1) {
    const a = flat.filter((v) => Number.isFinite(v)); if (a.length < 6) return null;
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(a.slice(0, a.length - (a.length % 6)), 3));
    const L = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: new THREE.Color(color), transparent: opacity < 1, opacity, depthWrite: opacity >= 1 })); g.add(L); return L;
  }
  curve(g, pts0, color, o = {}) {
    const pts = []; for (const p of pts0) { if (!p || !Number.isFinite(p[0] + p[1] + p[2])) continue; const q = pts[pts.length - 1]; if (!q || Math.abs(q[0] - p[0]) + Math.abs(q[1] - p[1]) + Math.abs(q[2] - p[2]) > 1e-7) pts.push(p); }
    if (pts.length < 2) return null;
    if (o.r) {
      const cu = new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(p[0], p[1], p[2])), !!o.closed, 'centripetal');
      const geo = new THREE.TubeGeometry(cu, Math.min(1400, Math.max(12, pts.length * (o.seg || 2))), o.r, o.radial || 8, !!o.closed);
      const m = new THREE.Mesh(geo, this.mat(color, o)); g.add(m); return m;
    }
    const geo = new THREE.BufferGeometry(), a = new Float32Array(pts.length * 3); pts.forEach((p, i) => { a[i * 3] = p[0]; a[i * 3 + 1] = p[1]; a[i * 3 + 2] = p[2]; }); geo.setAttribute('position', new THREE.BufferAttribute(a, 3));
    const op = o.opacity ?? 1; let mat;
    if (o.colors) { const cc = new Float32Array(pts.length * 3); for (let i = 0; i < pts.length; i++) { const c = o.colors[Math.min(o.colors.length - 1, i)]; cc[i * 3] = c[0]; cc[i * 3 + 1] = c[1]; cc[i * 3 + 2] = c[2]; } geo.setAttribute('color', new THREE.BufferAttribute(cc, 3)); mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: op < 1, opacity: op }); }
    else if (o.dash) mat = new THREE.LineDashedMaterial({ color: new THREE.Color(color), dashSize: o.dash, gapSize: o.dash * 0.8, transparent: op < 1, opacity: op });
    else mat = new THREE.LineBasicMaterial({ color: new THREE.Color(color), transparent: op < 1, opacity: op });
    const L = new THREE.Line(geo, mat); if (o.dash) L.computeLineDistances(); g.add(L); return L;
  }
  arrow(g, a, b, color, r = 0.022, o = {}) {
    const A = new THREE.Vector3(a[0], a[1], a[2]), d = new THREE.Vector3(b[0] - a[0], b[1] - a[1], b[2] - a[2]), L = d.length();
    if (!(L > 1e-6)) return null;
    const hl = Math.min(L * 0.4, r * 7), hr = r * 2.5, grp = new THREE.Group(), m = this.mat(color, o);
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(r, r, Math.max(1e-4, L - hl), 10), m); cyl.position.y = (L - hl) / 2;
    const cone = new THREE.Mesh(new THREE.ConeGeometry(hr, hl, 18), m); cone.position.y = L - hl / 2;
    grp.add(cyl); grp.add(cone); grp.position.copy(A); grp.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize()); g.add(grp); return grp;
  }
  ball(g, p, r, color, o = {}) { const m = new THREE.Mesh(new THREE.SphereGeometry(r, o.seg || 22, o.seg ? Math.round(o.seg * 0.7) : 16), this.mat(color, o)); m.position.set(p[0], p[1], p[2]); g.add(m); return m; }
  points(g, pts, color, size = 4, o = {}) {
    const a = new Float32Array(pts.length * 3); pts.forEach((p, i) => { a[i * 3] = p[0]; a[i * 3 + 1] = p[1]; a[i * 3 + 2] = p[2]; });
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(a, 3));
    if (o.colors) { const cc = new Float32Array(pts.length * 3); o.colors.forEach((c, i) => { cc[i * 3] = c[0]; cc[i * 3 + 1] = c[1]; cc[i * 3 + 2] = c[2]; }); geo.setAttribute('color', new THREE.BufferAttribute(cc, 3)); }
    const P = new THREE.Points(geo, new THREE.PointsMaterial({ color: o.colors ? 0xffffff : new THREE.Color(color), vertexColors: !!o.colors, size, sizeAttenuation: false, transparent: (o.opacity ?? 1) < 1, opacity: o.opacity ?? 1 })); g.add(P); return P;
  }
  label(g, text, p, color, o = {}) {
    const fs = 56, font = o.ui ? `650 ${Math.round(fs * 0.72)}px Archivo, Arial, sans-serif` : `italic ${fs}px "STIX Two Text", "Times New Roman", serif`;
    const cv = document.createElement('canvas'), cx = cv.getContext('2d'); cx.font = font;
    const w = Math.ceil(cx.measureText(text).width) + 20, h = fs + 22; cv.width = w; cv.height = h;
    cx.font = font; cx.textBaseline = 'middle'; cx.textAlign = 'center';
    cx.lineWidth = 12; cx.strokeStyle = isDark() ? 'rgba(29,36,48,.85)' : 'rgba(255,255,255,.85)'; cx.strokeText(text, w / 2, h / 2);
    cx.fillStyle = css3(color); cx.fillText(text, w / 2, h / 2);
    const tex = new THREE.CanvasTexture(cv); tex.minFilter = THREE.LinearFilter;
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
    const s = (o.size || 1) * 0.0023; sp.scale.set(w * s, h * s, 1); sp.position.set(p[0], p[1], p[2]); sp.renderOrder = 20; g.add(sp); return sp;
  }
  axes(g, L = 1.4, lab = ['x', 'y', 'z'], col) {
    const c = col ?? (isDark() ? 0x9aa5b5 : 0x66726a);
    [[L, 0, 0], [0, L, 0], [0, 0, L]].forEach((e, i) => { this.arrow(g, [0, 0, 0], e, c, 0.008); if (lab[i]) this.label(g, lab[i], [e[0] * 1.09, e[1] * 1.09, e[2] * 1.09], css3(c), { size: 0.85 }); });
  }
  /* a small axis marker in the bottom-right corner; labs = [[short, long], …] or null to hide */
  setAxes(labs) {
    const key = labs ? labs.map((a) => a[0]).join('|') + isDark() : 'none'; if (this.gzKey === key) return; this.gzKey = key; this.need = true;
    if (this.gz) { this.clear(this.gz); } this.gzOn = !!labs; if (!labs) return;
    if (!this.gz) { this.gzScene = new THREE.Scene(); this.gz = new THREE.Group(); this.gzScene.add(this.gz); this.gzScene.add(new THREE.AmbientLight(0xffffff, 0.75)); const d = new THREE.DirectionalLight(0xffffff, 0.45); d.position.set(2, 3, 4); this.gzScene.add(d); this.gzCam = new THREE.OrthographicCamera(-1.75, 1.75, 1.75, -1.75, 0.1, 20); }
    const cols = [0xd24a3c, 0x3a9d5d, 0x3d7dd8], css = ['#d24a3c', '#3a9d5d', '#3d7dd8'];
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, i) => { this.arrow(this.gz, [0, 0, 0], vscale(e, 1.05), cols[i], 0.045); this.label(this.gz, labs[i][0], vscale(e, 1.45), css[i], { size: 5.2 }); });
  }
  render(dt) {
    if (!this.ok) return;
    const r = this.host.getBoundingClientRect(), w = Math.max(10, r.width | 0), h = Math.max(10, r.height | 0);
    if (this._w !== w || this._h !== h) { this.renderer.setSize(w, h, false); this.renderer.domElement.style.width = w + 'px'; this.renderer.domElement.style.height = h + 'px'; this.cam.aspect = w / h; this.cam.fov = w < h ? (2 * Math.atan(Math.tan((18 * Math.PI) / 180) * (h / w)) * 180) / Math.PI : 36; this.cam.updateProjectionMatrix(); this._w = w; this._h = h; this.need = true; }
    if (this.spin && dt) { this.orb.th += dt * 0.22; this.need = true; }
    if (this.fly && dt) { const o = this.orb, f = this.fly, a = Math.min(1, dt * (f.rate || 2.6)); let far = 0; for (const k of ['tx', 'ty', 'tz', 'r', 'th', 'ph']) if (f[k] !== undefined) { o[k] += (f[k] - o[k]) * a; far = Math.max(far, Math.abs(f[k] - o[k])); } this.need = true; if (far < 1e-3) this.fly = null; }
    if (this.anim && dt) this.need = true;
    if (!this.need) return;
    const o = this.orb;
    this.cam.up.set(0, 0, 1);
    this.cam.position.set(o.tx + o.r * Math.cos(o.ph) * Math.cos(o.th), o.ty + o.r * Math.cos(o.ph) * Math.sin(o.th), o.tz + o.r * Math.sin(o.ph));
    this.cam.lookAt(o.tx, o.ty, o.tz);
    this.renderer.render(this.scene, this.cam);
    if (this.gzOn && this.gzScene && !document.body.classList.contains('shot3')) { const R = this.renderer, s = Math.min(104, Math.round(Math.min(w, h) * 0.26)), dir = vsub([this.cam.position.x, this.cam.position.y, this.cam.position.z], [o.tx, o.ty, o.tz]), n = norm(dir) || 1; this.gzCam.position.set((dir[0] / n) * 6, (dir[1] / n) * 6, (dir[2] / n) * 6); this.gzCam.up.set(0, 0, 1); this.gzCam.lookAt(0, 0, 0); R.autoClear = false; R.clearDepth(); R.setScissorTest(true); R.setScissor(w - s - 4, 4, s, s); R.setViewport(w - s - 4, 4, s, s); R.render(this.gzScene, this.gzCam); R.setScissorTest(false); R.setViewport(0, 0, w, h); R.autoClear = true; }
    this.need = false;
  }
}
const c3 = (rgb) => [rgb[0] / 255, rgb[1] / 255, rgb[2] / 255];

