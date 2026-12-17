/* =====================================================================
   The machine-learning library: data sets, models, metrics and the
   algorithms behind every topic. Everything is exact, seeded and small
   enough to run in the browser on a few hundred points.
   ===================================================================== */
const sigm = (z) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));
const soft = (v, t) => (v > t ? v - t : v < -t ? v + t : 0);
const sq = (v) => v * v;
const d2 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; } return s; };
const argmax = (a) => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; };
const argmin = (a) => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] < a[k]) k = i; return k; };
const logsumexp = (a) => { const m = Math.max(...a); if (!Number.isFinite(m)) return m; let s = 0; for (const v of a) s += Math.exp(v - m); return m + Math.log(s); };
const softmaxA = (a) => { const m = Math.max(...a), e = a.map((v) => Math.exp(v - m)), s = sum(e); return e.map((v) => v / s); };
const linspace = (a, b, n) => range(n).map((i) => (n === 1 ? a : a + ((b - a) * i) / (n - 1)));
const logspace = (a, b, n) => linspace(Math.log10(a), Math.log10(b), n).map((e) => 10 ** e);
const colOf = (X, j) => X.map((r) => r[j]);

/* ---------- data sets: points in the plane ---------- */
function genPts(kind, o = {}) {
  const r = makeRng(o.seed ?? 7), n = o.n ?? 160, s = o.noise ?? 0.12, P = [];
  const add = (x, y, c) => P.push([+x.toFixed(3), +y.toFixed(3), c]);
  const blob = (cx, cy, sd, m, c, rho = 0, sy) => { for (let i = 0; i < m; i++) { const a = r.norm(), b = r.norm(); add(cx + sd * a, cy + (sy ?? sd) * (rho * a + Math.sqrt(1 - rho * rho) * b), c); } };
  switch (kind) {
    case 'moons': for (let i = 0; i < n; i++) { const c = i % 2, t = Math.PI * r(); if (!c) add(Math.cos(t) + s * r.norm(), Math.sin(t) + s * r.norm(), 0); else add(1 - Math.cos(t) + s * r.norm(), 0.5 - Math.sin(t) + s * r.norm(), 1); } break;
    case 'circles': for (let i = 0; i < n; i++) { const c = i % 2, t = TAU * r(), R = c ? 0.45 : 1; add(R * Math.cos(t) + s * r.norm(), R * Math.sin(t) + s * r.norm(), c); } break;
    case 'xor': for (let i = 0; i < n; i++) { let x = r.uni(-1, 1), y = r.uni(-1, 1); x += 0.08 * Math.sign(x); y += 0.08 * Math.sign(y); add(x + s * r.norm() * 0.5, y + s * r.norm() * 0.5, (x > 0) !== (y > 0) ? 1 : 0); } break;
    case 'spirals': { const h = n >> 1; for (let c = 0; c < 2; c++) for (let i = 0; i < h; i++) { const t = 0.25 + (i / h) * 3 * Math.PI, R = t / (3 * Math.PI) * 1.2, a = t + c * Math.PI; add(R * Math.cos(a) + s * 0.4 * r.norm(), R * Math.sin(a) + s * 0.4 * r.norm(), c); } break; }
    case 'blobs': { const k = o.k ?? 3, sd = o.sd ?? 0.42; for (let c = 0; c < k; c++) { const a = Math.PI / 2 + (c * TAU) / k; blob(1.5 * Math.cos(a), 1.5 * Math.sin(a), sd * (1 + s), Math.round(n / k), c); } break; }
    case 'linear': while (P.length < n) { const c = P.length % 2, x = r.norm() * 0.55 + (c ? 0.9 : -0.9), y = r.norm() * 0.55 + (c ? 0.5 : -0.5); if ((c ? 1 : -1) * (x + 0.8 * y) > 0.3) add(x, y, c); } break;
    case 'overlap': blob(-0.55, -0.35, 0.62 * (1 + s), n >> 1, 0, 0.35); blob(0.55, 0.35, 0.62 * (1 + s), n - (n >> 1), 1, 0.35); break;
    case 'screen': { const m1 = Math.round(n * 0.3); blob(-0.4, -0.3, 0.6 * (1 + s), n - m1, 0, 0.3); blob(0.75, 0.6, 0.65 * (1 + s), m1, 1, 0.2); break; }
    case 'aniso': { const A = [[0.6, -0.64], [-0.4, 0.85]], C = [[-1.6, 1.2], [0.4, -0.6], [1.9, 1.6]]; for (let c = 0; c < 3; c++) for (let i = 0; i < Math.round(n / 3); i++) { const a = r.norm() * 0.75, b = r.norm() * 0.75; add(C[c][0] + A[0][0] * a + A[0][1] * b, C[c][1] + A[1][0] * a + A[1][1] * b, c); } break; }
    case 'density': blob(-1.3, 1.0, 0.16, Math.round(n * 0.34), 0); blob(1.1, 0.8, 0.55, Math.round(n * 0.34), 1); blob(-0.2, -1.2, 0.3, Math.round(n * 0.22), 2); for (let i = 0; i < Math.round(n * 0.1); i++) add(r.uni(-2.4, 2.6), r.uni(-2.2, 2.2), 3); break;
    case 'smile': for (let i = 0; i < 160; i++) { const t = (TAU * (i + r())) / 160; add(2 * Math.cos(t) + 0.05 * r.norm(), 2 * Math.sin(t) + 0.05 * r.norm(), 0); } blob(-0.7, 0.7, 0.13, 26, 1); blob(0.7, 0.7, 0.13, 26, 2); for (let i = 0; i < 50; i++) { const t = Math.PI * (1.2 + 0.6 * r()); add(1.1 * Math.cos(t) + 0.05 * r.norm(), 1.1 * Math.sin(t) + 0.1 + 0.05 * r.norm(), 3); } break;
    case 'outlier': genPts('linear', { n: n - 1, seed: o.seed }).forEach((p) => P.push(p)); add(-1.1, -0.9, 1); break;
    case 'uniform': for (let i = 0; i < n; i++) add(r.uni(-2, 2), r.uni(-2, 2), 0); break;
    default: blob(0, 0, 1, n, 0);
  }
  return P;
}
/* the domain of a set of points, padded and rounded so small edits rarely move it */
function ptsDom(P) {
  if (!P.length) return [-2, 2, -2, 2];
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of P) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
  const span = Math.max(x1 - x0, y1 - y0, 0.5), pad = 0.12 * span, st = span > 6 ? 1 : span > 2.5 ? 0.5 : 0.25;
  return [Math.floor((x0 - pad) / st) * st, Math.ceil((x1 + pad) / st) * st, Math.floor((y0 - pad) / st) * st, Math.ceil((y1 + pad) / st) * st];
}

/* ---------- data sets: one input, one output ---------- */
function genXY(kind, o = {}) {
  const r = makeRng(o.seed ?? 3), n = o.n ?? 24, sd = o.sd ?? 0.2, P = [];
  const F = { sine: 'sin(2*pi*x)', linear: '0.5 + 1.6*x', outliers: '0.4 + 1.2*x', quad: '2*(x - 0.5)^2 - 0.3', step: 'step(x - 0.35) + 0.6*step(x - 0.7)', hetero: '0.2 + 1.5*x', heights: '170 + 0.45*(x - 170)', cubic: '4*(x-0.5)^3 - (x - 0.5)' };
  const f = o.f || F[kind] || F.sine, fn = compileReal(f, ['x']), lo = o.lo ?? (kind === 'heights' ? 150 : 0), hi = o.hi ?? (kind === 'heights' ? 195 : 1);
  for (let i = 0; i < n; i++) {
    const x = kind === 'heights' ? 172 + 7 * r.norm() : lo + (hi - lo) * (o.even ? (i + 0.5) / n : r());
    let e = sd * r.norm(); if (kind === 'hetero') e *= 0.2 + 3 * (x - lo) / (hi - lo); if (kind === 'heights') e = 6 * r.norm();
    P.push([+x.toFixed(3), +(fn(x) + e).toFixed(3)]);
  }
  if (kind === 'outliers') { P.push([0.15, 1.9], [0.25, 2.1], [0.9, -0.3]); }
  return { P, f, sd: kind === 'heights' ? 6 : sd, lo, hi };
}

/* ---------- data sets: tables ---------- */
function genTab(kind, o = {}) {
  const r = makeRng(o.seed ?? 11), n = o.n ?? 60;
  if (kind === 'houses') {
    const cols = ['Floor area', 'Rooms', 'Age', 'Distance', 'Garden', 'Noise A', 'Noise B'], X = [], y = [];
    for (let i = 0; i < n; i++) {
      const area = 60 + 90 * r() + 10 * r.norm(), rooms = Math.max(1, Math.round(area / 32 + 0.8 * r.norm())), age = Math.round(r() * 60), d = +(1 + 18 * r() ** 1.3).toFixed(1), gar = r() < 0.4 ? 1 : 0;
      X.push([+area.toFixed(0), rooms, age, d, gar, +r.norm().toFixed(2), +r.norm().toFixed(2)]);
      y.push(+(60 + 2.4 * area + 6 * rooms - 0.9 * age - 6.5 * d + 22 * gar + 18 * r.norm()).toFixed(0));
    }
    return { cols, X, y, yn: 'Price (k$)' };
  }
  if (kind === 'body') {
    const cols = ['Height', 'Arm span', 'Foot length', 'Weight'], X = [];
    for (let i = 0; i < n; i++) { const h = 170 + 9 * r.norm(); X.push([+h.toFixed(1), +(h + 1.5 + 3.2 * r.norm()).toFixed(1), +(0.152 * h + 0.9 * r.norm()).toFixed(1), +(h - 102 + 9 * r.norm()).toFixed(1)]); }
    return { cols, X, y: null, yn: '' };
  }
  if (kind === 'cars') {
    const cols = ['Engine size', 'Power', 'Weight', 'Acceleration', 'Doors'], X = [], y = [];
    for (let i = 0; i < n; i++) { const e = 1 + 3 * r() ** 1.2, pw = 45 * e + 25 + 14 * r.norm(), w = 900 + 320 * e + 120 * r.norm(), acc = 17 - 0.035 * pw + 0.6 * r.norm(); X.push([+e.toFixed(1), Math.round(pw), Math.round(w), +acc.toFixed(1), r() < 0.5 ? 3 : 5]); y.push(+(52 - 6.5 * e - 0.004 * w + 1.8 * r.norm()).toFixed(1)); }
    return { cols, X, y, yn: 'Fuel economy (mpg)' };
  }
  if (kind === 'swiss') {
    const cols = ['x', 'y', 'z'], X = [], y = [];
    for (let i = 0; i < n; i++) { const t = 1.5 * Math.PI * (1 + 2 * r()), h = 21 * r(); X.push([+(t * Math.cos(t) / 3).toFixed(3), +(h / 3 - 3.5).toFixed(3), +(t * Math.sin(t) / 3).toFixed(3)]); y.push(+t.toFixed(3)); }
    return { cols, X, y, yn: 'Position along the roll' };
  }
  return { cols: ['a', 'b'], X: [[0, 0], [1, 1]], y: null, yn: '' };
}

/* ---------- data sets: hand-written digits (8 × 8), drawn from templates ---------- */
const DIGT = [
  ['..XXXX..', '.X....X.', '.X....X.', '.X....X.', '.X....X.', '.X....X.', '.X....X.', '..XXXX..'],
  ['...XX...', '..XXX...', '...XX...', '...XX...', '...XX...', '...XX...', '...XX...', '..XXXX..'],
  ['..XXXX..', '.X....X.', '......X.', '.....X..', '....X...', '...X....', '..X.....', '.XXXXXX.'],
  ['..XXXX..', '.X....X.', '......X.', '...XXX..', '......X.', '......X.', '.X....X.', '..XXXX..'],
  ['....XX..', '...X.X..', '..X..X..', '.X...X..', '.XXXXXX.', '.....X..', '.....X..', '.....X..'],
  ['.XXXXXX.', '.X......', '.X......', '.XXXXX..', '......X.', '......X.', '.X....X.', '..XXXX..'],
  ['...XXX..', '..X.....', '.X......', '.XXXXX..', '.X....X.', '.X....X.', '.X....X.', '..XXXX..'],
  ['.XXXXXX.', '......X.', '.....X..', '....X...', '...X....', '...X....', '...X....', '...X....'],
  ['..XXXX..', '.X....X.', '.X....X.', '..XXXX..', '.X....X.', '.X....X.', '.X....X.', '..XXXX..'],
  ['..XXXX..', '.X....X.', '.X....X.', '..XXXXX.', '......X.', '.....X..', '....X...', '..XX....'],
];
const DIGF = DIGT.map((t) => { const a = t.map((row) => [...row].map((ch) => (ch === 'X' ? 1 : 0))), b = range(8).map(() => vzeros(8)); for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) { let s = 0, w = 0; for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) { const ii = i + di, jj = j + dj, k = di || dj ? 0.18 : 1; if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) s += k * a[ii][jj]; w += k; } b[i][j] = Math.min(1, (1.6 * s) / w); } return b; });
function digitImg(d, r, o = {}) {
  const T = DIGF[d], N = o.N || 8, amp = o.amp ?? 1, a = amp * 0.13 * r.norm(), sc = 1 + amp * 0.07 * r.norm(), sh = amp * 0.12 * r.norm(), tx = amp * 0.45 * r.norm(), ty = amp * 0.45 * r.norm(), th = r() * 0.6 * amp, ink = 0.78 + 0.22 * r();
  const ca = Math.cos(a), sa = Math.sin(a), out = new Array(N * N);
  const samp = (u, v) => { const i0 = Math.floor(v), j0 = Math.floor(u), fy = v - i0, fx = u - j0; let s = 0; for (const [ii, jj, w] of [[i0, j0, (1 - fy) * (1 - fx)], [i0, j0 + 1, (1 - fy) * fx], [i0 + 1, j0, fy * (1 - fx)], [i0 + 1, j0 + 1, fy * fx]]) if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) s += w * T[ii][jj]; return s; };
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
    const x = ((j + 0.5) * 8) / N - 4 - tx, y = ((i + 0.5) * 8) / N - 4 - ty;
    let xr = ca * x + sa * y; const yr = -sa * x + ca * y; xr -= sh * yr;
    const v = samp(xr / sc + 3.5, yr / sc + 3.5);
    out[i * N + j] = clamp(Math.min(1, v * (1 + th)) * ink + (o.noise ?? 0.06) * r.norm(), 0, 1);
  }
  return out;
}
function genDigits(n, o = {}) {
  const r = makeRng(o.seed ?? 5), X = [], y = [], ds = o.digits || range(10);
  for (let i = 0; i < n; i++) { const d = ds[i % ds.length]; X.push(digitImg(d, r, o)); y.push(d); }
  return { X, y };
}
/* other high-dimensional sets for the embeddings */
function genHD(kind, n, seed = 9) {
  const r = makeRng(seed);
  if (kind === 'digits') return genDigits(n, { seed, noise: 0.08 });
  if (kind === 'swiss') { const T = genTab('swiss', { n, seed }); return { X: T.X, y: T.y.map((t) => Math.min(5, Math.floor((t - 4.71) / 2.0))) }; }
  if (kind === 'clusters') { const C = range(5).map(() => range(10).map(() => 3 * r.norm())), X = [], y = []; for (let i = 0; i < n; i++) { const c = i % 5, s = 0.6 + 0.4 * (c % 2); X.push(C[c].map((v) => v + s * r.norm())); y.push(c); } return { X, y }; }
  if (kind === 'sphere') { const X = [], y = []; for (let i = 0; i < n; i++) { const v = unit([r.norm(), r.norm(), r.norm()]); X.push(v); y.push(v[2] > 0.5 ? 0 : v[2] > 0 ? 1 : v[2] > -0.5 ? 2 : 3); } return { X, y }; }
  return { X: [], y: [] };
}

/* ---------- splitting and scaling ---------- */
function splitIdx(n, frac, seed = 1) { const r = makeRng(seed), p = r.perm(n), m = Math.round(n * frac), te = new Array(n).fill(false); for (let i = 0; i < m; i++) te[p[i]] = true; return te; }
function foldsOf(n, k, seed = 1) { const r = makeRng(seed), p = r.perm(n), f = new Array(n); p.forEach((i, j) => (f[i] = j % k)); return f; }
function scaler(X) { const d = X[0] ? X[0].length : 0, mu = range(d).map((j) => mean(colOf(X, j))), s = range(d).map((j) => { const v = mean(colOf(X, j).map((x) => (x - mu[j]) ** 2)); return Math.sqrt(v) || 1; }); return { mu, s, f: (x) => x.map((v, j) => (v - mu[j]) / s[j]), inv: (z) => z.map((v, j) => v * s[j] + mu[j]) }; }

/* ---------- least squares, polynomials, ridge, lasso ---------- */
function qrSolve(A, b) {
  const m = A.length, n = A[0].length; if (m < n) return null;
  const R = A.map((r) => r.slice()), y = b.slice();
  for (let k = 0; k < n; k++) {
    let nr = 0; for (let i = k; i < m; i++) nr += R[i][k] ** 2; nr = Math.sqrt(nr);
    if (nr < 1e-13) return null;
    const a = R[k][k] > 0 ? -nr : nr, v = new Array(m).fill(0); v[k] = R[k][k] - a; for (let i = k + 1; i < m; i++) v[i] = R[i][k];
    let vv = 0; for (let i = k; i < m; i++) vv += v[i] * v[i]; if (vv < 1e-300) continue;
    for (let j = k; j < n; j++) { let s = 0; for (let i = k; i < m; i++) s += v[i] * R[i][j]; s = (2 * s) / vv; for (let i = k; i < m; i++) R[i][j] -= s * v[i]; }
    let s = 0; for (let i = k; i < m; i++) s += v[i] * y[i]; s = (2 * s) / vv; for (let i = k; i < m; i++) y[i] -= s * v[i];
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let j = i + 1; j < n; j++) s -= R[i][j] * x[j]; if (Math.abs(R[i][i]) < 1e-12) return null; x[i] = s / R[i][i]; }
  return x;
}
/* a polynomial of degree deg through (x, y) pairs, with an optional ridge penalty; x is mapped to [−1, 1] first */
function polyFit(P, deg, lam = 0, lo, hi) {
  const xs = P.map((p) => p[0]), a = lo ?? Math.min(...xs), b = hi ?? Math.max(...xs), c = (a + b) / 2, h = (b - a) / 2 || 1;
  const row = (x) => { const t = (x - c) / h, r = [1]; for (let k = 1; k <= deg; k++) r.push(r[k - 1] * t); return r; };
  const A = P.map((p) => row(p[0])), y = P.map((p) => p[1]);
  const lm = lam > 0 ? lam : A.length <= deg ? 1e-9 : 0;
  if (lm > 0) for (let k = 1; k <= deg; k++) { const r = vzeros(deg + 1); r[k] = Math.sqrt(lm * P.length); A.push(r); y.push(0); }
  let w = A.length >= deg + 1 ? qrSolve(A, y) : null;
  if (!w) { for (let k = 1; k <= deg; k++) { const r = vzeros(deg + 1); r[k] = 1e-5; A.push(r); y.push(0); } w = qrSolve(A, y) || vzeros(deg + 1); }
  const f = (x) => { const t = (x - c) / h; let s = 0, tp = 1; for (let k = 0; k <= deg; k++) { s += w[k] * tp; tp *= t; } return s; };
  return { w, f, c, h, deg };
}
const mseOf = (P, f) => (P.length ? mean(P.map((p) => (p[1] - f(p[0])) ** 2)) : NaN);
const r2Of = (P, f) => { const m = mean(P.map((p) => p[1])), st = sum(P.map((p) => (p[1] - m) ** 2)); return 1 - sum(P.map((p) => (p[1] - f(p[0])) ** 2)) / (st || 1); };
/* standardised design for the linear models of tables: Z (mean 0, sd 1), centred y */
function design(X, y) { const S = scaler(X), Z = X.map(S.f), ym = mean(y); return { S, Z, yc: y.map((v) => v - ym), ym }; }
function enet(Z, y, lam, alpha, b0, iters = 400) {
  const n = Z.length, p = Z[0].length, b = b0 ? b0.slice() : vzeros(p), r = y.map((v, i) => v - dot(Z[i], b));
  for (let it = 0; it < iters; it++) {
    let mx = 0;
    for (let j = 0; j < p; j++) {
      let rho = 0; for (let i = 0; i < n; i++) rho += Z[i][j] * r[i];
      const nb = soft(rho / n + b[j], lam * alpha) / (1 + lam * (1 - alpha)), dd = nb - b[j];
      if (dd) { for (let i = 0; i < n; i++) r[i] -= dd * Z[i][j]; b[j] = nb; mx = Math.max(mx, Math.abs(dd)); }
    }
    if (mx < 1e-8) break;
  }
  return b;
}
function ridgeZ(Z, y, lam) { const p = Z[0].length, n = Z.length, A = mmul(mT(Z), Z).map((r, i) => r.map((v, j) => v / n + (i === j ? lam : 0))), c = mvec(mT(Z), y).map((v) => v / n); return solve(A, c) || vzeros(p); }
function lamMax(Z, y, alpha) { const n = Z.length; return Math.max(...range(Z[0].length).map((j) => Math.abs(sum(Z.map((r, i) => r[j] * y[i]))) / n)) / Math.max(alpha, 1e-3); }
function enetPath(Z, y, alpha, nl = 60) {
  const lm = lamMax(Z, y, alpha), L = logspace(lm, lm * 1e-3, nl); let b = null;
  return L.map((l) => { b = alpha > 0 ? enet(Z, y, l, alpha, b) : ridgeZ(Z, y, l); return { l, b: b.slice() }; });
}

/* ---------- classifiers ---------- */
/* logistic and softmax regression on standardised inputs, by gradient steps */
function logregInit(P, K, o = {}) { const X = P.map((p) => [p[0], p[1]]), S = scaler(X); return { S, Z: X.map(S.f), y: P.map((p) => p[2]), K, W: range(K === 2 ? 1 : K).map(() => [0, 0, 0]), lam: o.lam ?? 0, hist: [] }; }
function logregProba(M, x) {
  const z = M.S.f(x);
  if (M.K === 2) { const p = sigm(M.W[0][0] + M.W[0][1] * z[0] + M.W[0][2] * z[1]); return [1 - p, p]; }
  return softmaxA(M.W.map((w) => w[0] + w[1] * z[0] + w[2] * z[1]));
}
function logregLoss(M) { let L = 0; M.Z.forEach((z, i) => { const p = logregProbaZ(M, z); L -= Math.log(Math.max(1e-12, p[M.y[i]])); }); return L / Math.max(1, M.Z.length) + (M.lam / 2) * sum(M.W.map((w) => w[1] * w[1] + w[2] * w[2])); }
function logregProbaZ(M, z) { if (M.K === 2) { const p = sigm(M.W[0][0] + M.W[0][1] * z[0] + M.W[0][2] * z[1]); return [1 - p, p]; } return softmaxA(M.W.map((w) => w[0] + w[1] * z[0] + w[2] * z[1])); }
function logregGrad(M) {
  const G = M.W.map(() => [0, 0, 0]), n = Math.max(1, M.Z.length);
  M.Z.forEach((z, i) => { const p = logregProbaZ(M, z), xz = [1, z[0], z[1]]; if (M.K === 2) { const e = p[1] - (M.y[i] === 1 ? 1 : 0); for (let j = 0; j < 3; j++) G[0][j] += (e * xz[j]) / n; } else for (let k = 0; k < M.K; k++) { const e = p[k] - (M.y[i] === k ? 1 : 0); for (let j = 0; j < 3; j++) G[k][j] += (e * xz[j]) / n; } });
  G.forEach((g, k) => { g[1] += M.lam * M.W[k][1]; g[2] += M.lam * M.W[k][2]; });
  return G;
}
function logregStep(M, lr) { const G = logregGrad(M); M.W = M.W.map((w, k) => w.map((v, j) => v - lr * G[k][j])); M.hist.push(logregLoss(M)); return norm(G.flat()); }
/* k nearest neighbours: votes, optionally weighted by 1/distance */
function knnNear(X, x, k, pw = 2) { const dd = X.map((p, i) => [pw === 1 ? Math.abs(p[0] - x[0]) + Math.abs(p[1] - x[1]) : pw === 9 ? Math.max(Math.abs(p[0] - x[0]), Math.abs(p[1] - x[1])) : Math.hypot(p[0] - x[0], p[1] - x[1]), i]); dd.sort((a, b) => a[0] - b[0]); return dd.slice(0, Math.min(k, dd.length)); }
function knnProba(P, K, x, k, o = {}) { const nn = knnNear(P, x, k, o.pw), v = vzeros(K); for (const [d, i] of nn) v[P[i][2]] += o.wt ? 1 / Math.max(d, 1e-9) : 1; const s = sum(v) || 1; return v.map((a) => a / s); }
/* Gaussian class models: naive Bayes (diagonal), LDA (shared covariance), QDA (one per class) */
function gaussFit(P, K, how, o = {}) {
  const C = range(K).map((c) => P.filter((p) => p[2] === c)), n = P.length, al = o.shrink ?? 0, sm = o.smooth ?? 1e-3;
  const mu = C.map((S) => (S.length ? [mean(S.map((p) => p[0])), mean(S.map((p) => p[1]))] : [0, 0]));
  const cov = C.map((S, c) => { const m = mu[c]; let a = 0, b = 0, d = 0; for (const p of S) { a += (p[0] - m[0]) ** 2; b += (p[0] - m[0]) * (p[1] - m[1]); d += (p[1] - m[1]) ** 2; } const k = Math.max(1, S.length - (how === 'nb' ? 0 : 1)); return [[a / k, b / k], [b / k, d / k]]; });
  let pooled = [[0, 0], [0, 0]]; C.forEach((S, c) => { for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) pooled[i][j] += (cov[c][i][j] * Math.max(0, S.length - 1)) / Math.max(1, n - K); });
  const tot = scaler(P.map((p) => [p[0], p[1]])), vs = sm * Math.max(tot.s[0], tot.s[1]) ** 2;
  const fix = (S) => { let A = S.map((r) => r.slice()); if (how === 'nb') A = [[A[0][0], 0], [0, A[1][1]]]; const tr = (A[0][0] + A[1][1]) / 2; A = [[(1 - al) * A[0][0] + al * tr + vs, (1 - al) * A[0][1]], [(1 - al) * A[1][0], (1 - al) * A[1][1] + al * tr + vs]]; return A; };
  const S = range(K).map((c) => fix(how === 'lda' ? pooled : cov[c]));
  const pri = C.map((s) => (s.length + 0.5) / (n + 0.5 * K));
  const inv = S.map((A) => { const dt = A[0][0] * A[1][1] - A[0][1] * A[1][0]; return { I: [[A[1][1] / dt, -A[0][1] / dt], [-A[1][0] / dt, A[0][0] / dt]], ld: Math.log(Math.max(dt, 1e-300)) }; });
  return { K, how, mu, S, pri, inv, C: C.map((s) => s.length) };
}
function gaussLogDens(G, c, x) { const m = G.mu[c], I = G.inv[c].I, a = x[0] - m[0], b = x[1] - m[1]; return -0.5 * (a * (I[0][0] * a + I[0][1] * b) + b * (I[1][0] * a + I[1][1] * b)) - 0.5 * G.inv[c].ld - Math.log(TAU); }
function gaussProba(G, x) { const l = range(G.K).map((c) => (G.C[c] ? gaussLogDens(G, c, x) + Math.log(G.pri[c]) : -Infinity)); return softmaxA(l); }
/* support vector machine: the dual solved by SMO with second-order working-set selection (Fan, Chen and Lin, 2005) */
function kernelFn(kind, o) { const g = o.gamma ?? 1, c0 = o.coef0 ?? 1, dg = o.degree ?? 3; if (kind === 'rbf') return (a, b) => Math.exp(-g * d2(a, b)); if (kind === 'poly') return (a, b) => (g * dot(a, b) + c0) ** dg; return (a, b) => dot(a, b); }
function svmInit(P, o) {
  const two = P.filter((p) => p[2] === 0 || p[2] === 1), X0 = two.map((p) => [p[0], p[1]]), S = scaler(X0), X = X0.map(S.f), y = two.map((p) => (p[2] === 1 ? 1 : -1)), n = X.length, kf = kernelFn(o.kernel, o);
  const K = range(n).map((i) => range(n).map((j) => kf(X[i], X[j])));
  return { S, X, y, n, kf, K, C: o.C, a: vzeros(n), G: new Array(n).fill(-1), it: 0, done: false, gap: Infinity, src: two, kernel: o.kernel, o };
}
function svmStep(M, eps = 1e-3) {
  const { y, K, C, a, G, n } = M; if (M.done || n < 2) { M.done = true; return false; }
  const up = (t) => (y[t] > 0 ? a[t] < C : a[t] > 0), low = (t) => (y[t] > 0 ? a[t] > 0 : a[t] < C);
  let Gmax = -Infinity, Gmax2 = -Infinity, i = -1, j = -1, omin = Infinity;
  for (let t = 0; t < n; t++) if (up(t) && -y[t] * G[t] >= Gmax) { Gmax = -y[t] * G[t]; i = t; }
  if (i < 0) { M.done = true; return false; }
  for (let t = 0; t < n; t++) if (low(t)) { const v = -y[t] * G[t]; if (-v >= Gmax2) Gmax2 = -v; const gd = Gmax - v; if (gd > 0) { const q = K[i][i] + K[t][t] - 2 * K[i][t], od = -(gd * gd) / (q > 1e-12 ? q : 1e-12); if (od <= omin) { omin = od; j = t; } } }
  M.gap = Gmax + Gmax2;
  if (M.gap < eps || j < 0) { M.done = true; svmRho(M); return false; }
  const Qij = y[i] * y[j] * K[i][j], ai = a[i], aj = a[j];
  if (y[i] !== y[j]) {
    let q = K[i][i] + K[j][j] + 2 * Qij; if (q <= 0) q = 1e-12; const dl = (-G[i] - G[j]) / q, df = a[i] - a[j];
    a[i] += dl; a[j] += dl;
    if (df > 0) { if (a[j] < 0) { a[j] = 0; a[i] = df; } } else if (a[i] < 0) { a[i] = 0; a[j] = -df; }
    if (df > 0) { if (a[i] > C) { a[i] = C; a[j] = C - df; } } else if (a[j] > C) { a[j] = C; a[i] = C + df; }
  } else {
    let q = K[i][i] + K[j][j] - 2 * Qij; if (q <= 0) q = 1e-12; const dl = (G[i] - G[j]) / q, sm2 = a[i] + a[j];
    a[i] -= dl; a[j] += dl;
    if (sm2 > C) { if (a[i] > C) { a[i] = C; a[j] = sm2 - C; } } else if (a[j] < 0) { a[j] = 0; a[i] = sm2; }
    if (sm2 > C) { if (a[j] > C) { a[j] = C; a[i] = sm2 - C; } } else if (a[i] < 0) { a[i] = 0; a[j] = sm2; }
  }
  const di = a[i] - ai, dj = a[j] - aj;
  for (let t = 0; t < n; t++) G[t] += y[t] * (y[i] * K[i][t] * di + y[j] * K[j][t] * dj);
  M.it++; M.last = [i, j]; svmRho(M);
  return true;
}
function svmRho(M) {
  const { y, a, G, C, n } = M; let ub = Infinity, lb = -Infinity, sf = 0, nf = 0;
  for (let i = 0; i < n; i++) { const yg = y[i] * G[i]; if (a[i] >= C - 1e-12) { if (y[i] < 0) ub = Math.min(ub, yg); else lb = Math.max(lb, yg); } else if (a[i] <= 1e-12) { if (y[i] > 0) ub = Math.min(ub, yg); else lb = Math.max(lb, yg); } else { nf++; sf += yg; } }
  M.rho = nf ? sf / nf : Number.isFinite(ub + lb) ? (ub + lb) / 2 : 0;
}
function svmDec(M, x) { const z = M.S.f(x); let s = -(M.rho || 0); for (let i = 0; i < M.n; i++) if (M.a[i] > 1e-9) s += M.a[i] * M.y[i] * M.kf(M.X[i], z); return s; }
function svmDual(M) { let s = sum(M.a), q = 0; for (let i = 0; i < M.n; i++) if (M.a[i]) for (let j = 0; j < M.n; j++) if (M.a[j]) q += M.a[i] * M.a[j] * M.y[i] * M.y[j] * M.K[i][j]; return s - q / 2; }

/* ---------- trees (CART), forests and boosting ---------- */
function impurity(cnt, tot, crit) { if (tot <= 0) return 0; if (crit === 'entropy') { let h = 0; for (const c of cnt) if (c > 0) { const p = c / tot; h -= p * Math.log2(p); } return h; } let g = 1; for (const c of cnt) g -= (c / tot) ** 2; return g; }
/* X: rows, y: classes (cls) or numbers (reg); o: task, K, depth, minLeaf, crit, mtry, rng, w, keepIdx. Splits are made breadth-first and numbered (ord) */
function cartFit(X, y, o = {}) {
  const n = X.length, d = X[0] ? X[0].length : 0, K = o.K || 2, cls = o.task !== 'reg', w = o.w || new Array(n).fill(1), crit = o.crit || (cls ? 'gini' : 'mse');
  const depth = o.depth ?? 6, minLeaf = o.minLeaf ?? 1, rng = o.rng || makeRng(1), mtry = o.mtry || d;
  const nodes = [];
  const leafVal = (idx) => { if (cls) { const v = vzeros(K); let t = 0; for (const i of idx) { v[y[i]] += w[i]; t += w[i]; } return v.map((a) => a / (t || 1)); } let s = 0, t = 0; for (const i of idx) { s += w[i] * y[i]; t += w[i]; } return s / (t || 1); };
  const impOf = (idx) => { if (cls) { const v = vzeros(K); let t = 0; for (const i of idx) { v[y[i]] += w[i]; t += w[i]; } return impurity(v, t, crit); } let s = 0, s2 = 0, t = 0; for (const i of idx) { s += w[i] * y[i]; s2 += w[i] * y[i] * y[i]; t += w[i]; } return t ? s2 / t - (s / t) ** 2 : 0; };
  const mk = (idx, dep, par) => { const nd = { id: nodes.length, idx, n: idx.length, wt: sum(idx.map((i) => w[i])), dep, val: leafVal(idx), imp: impOf(idx), par, L: -1, R: -1, f: -1, t: 0, ord: Infinity, gain: 0 }; nodes.push(nd); return nd; };
  const best = (idx) => {
    let bg = 1e-12, bf = -1, bt = 0; const tot = sum(idx.map((i) => w[i])), I0 = impOf(idx);
    const feats = mtry < d ? rng.perm(d).slice(0, mtry) : range(d);
    for (const f of feats) {
      const s = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
      if (o.extra) { const lo = X[s[0]][f], hi = X[s[s.length - 1]][f]; if (hi <= lo) continue; const t = rng.uni(lo, hi), L = s.filter((i) => X[i][f] <= t), R = s.filter((i) => X[i][f] > t); if (L.length < minLeaf || R.length < minLeaf) continue; const wl = sum(L.map((i) => w[i])), g = I0 - (wl / tot) * impOf(L) - (1 - wl / tot) * impOf(R); if (g > bg) { bg = g; bf = f; bt = t; } continue; }
      if (cls) {
        const lc = vzeros(K), rc = vzeros(K); let lw = 0, rw = 0; for (const i of s) { rc[y[i]] += w[i]; rw += w[i]; }
        for (let k = 0; k < s.length - 1; k++) { const i = s[k]; lc[y[i]] += w[i]; rc[y[i]] -= w[i]; lw += w[i]; rw -= w[i]; if (k + 1 < minLeaf || s.length - k - 1 < minLeaf) continue; const a = X[i][f], b = X[s[k + 1]][f]; if (b - a < 1e-12) continue; const g = I0 - (lw / tot) * impurity(lc, lw, crit) - (rw / tot) * impurity(rc, rw, crit); if (g > bg + 1e-12) { bg = g; bf = f; bt = (a + b) / 2; } }
      } else {
        let ls = 0, ls2 = 0, lw = 0, rs = 0, rs2 = 0, rw = 0; for (const i of s) { rs += w[i] * y[i]; rs2 += w[i] * y[i] * y[i]; rw += w[i]; }
        for (let k = 0; k < s.length - 1; k++) { const i = s[k], v = y[i]; ls += w[i] * v; ls2 += w[i] * v * v; lw += w[i]; rs -= w[i] * v; rs2 -= w[i] * v * v; rw -= w[i]; if (k + 1 < minLeaf || s.length - k - 1 < minLeaf) continue; const a = X[i][f], b = X[s[k + 1]][f]; if (b - a < 1e-12) continue; const vl = ls2 / lw - (ls / lw) ** 2, vr = rs2 / rw - (rs / rw) ** 2, g = I0 - (lw / tot) * vl - (rw / tot) * vr; if (g > bg + 1e-12) { bg = g; bf = f; bt = (a + b) / 2; } }
      }
    }
    return bf < 0 ? null : { f: bf, t: bt, g: bg };
  };
  const root = mk(range(n), 0, -1), Q = [root]; let ord = 0;
  while (Q.length) {
    const nd = Q.shift(); if (nd.dep >= depth || nd.n < 2 * minLeaf || nd.imp < 1e-12) continue;
    const all = nd.idx, b = best(all); if (!b) continue;
    nd.f = b.f; nd.t = b.t; nd.gain = b.g; nd.ord = ord++;
    const L = all.filter((i) => X[i][b.f] <= b.t), R = all.filter((i) => X[i][b.f] > b.t);
    const l = mk(L, nd.dep + 1, nd.id), r = mk(R, nd.dep + 1, nd.id); nd.L = l.id; nd.R = r.id; Q.push(l, r);
  }
  if (!o.keepIdx) for (const nd of nodes) nd.idx = null;
  return { nodes, K, cls, splits: ord };
}
function inNode(nodes, id, x) { let nd = nodes[id], path = []; while (nd.par >= 0) { path.push(nd.id); nd = nodes[nd.par]; } let cur = nodes[0]; for (let k = path.length - 1; k >= 0; k--) { const nx = x[cur.f] <= cur.t ? cur.L : cur.R; if (nx !== path[k]) return false; cur = nodes[nx]; } return true; }
function cartLeaf(T, x, lim = Infinity) { let nd = T.nodes[0]; while (nd.L >= 0 && nd.ord < lim) nd = T.nodes[x[nd.f] <= nd.t ? nd.L : nd.R]; return nd; }
const cartPred = (T, x, lim) => cartLeaf(T, x, lim).val;
function cartLeaves(T, lim = Infinity) { return T.nodes.filter((nd) => (nd.L < 0 || nd.ord >= lim) && (nd.par < 0 || T.nodes[nd.par].ord < lim)); }
/* the rectangle of a node in the plane, inside dom = [x0, x1, y0, y1] */
function nodeBox(T, id, dom) { const b = dom.slice(); let nd = T.nodes[id]; while (nd.par >= 0) { const p = T.nodes[nd.par], left = p.L === nd.id; if (p.f === 0) { if (left) b[1] = Math.min(b[1], p.t); else b[0] = Math.max(b[0], p.t); } else if (p.f === 1) { if (left) b[3] = Math.min(b[3], p.t); else b[2] = Math.max(b[2], p.t); } nd = p; } return b; }
function forestFit(P, K, o = {}) {
  const X = P.map((p) => [p[0], p[1]]), y = P.map((p) => p[2]), n = X.length, rng = makeRng(o.seed ?? 1), trees = [], oob = range(n).map(() => vzeros(K)), hist = [];
  for (let t = 0; t < (o.T ?? 30); t++) {
    const bs = o.boot === false ? range(n) : range(n).map(() => rng.int(n)), inb = new Set(bs);
    const T = cartFit(bs.map((i) => X[i]), bs.map((i) => y[i]), { K, depth: o.depth ?? 8, minLeaf: o.minLeaf ?? 1, mtry: o.mtry ?? 1, rng, crit: o.crit, extra: o.extra });
    trees.push(T);
    for (let i = 0; i < n; i++) if (!inb.has(i)) { const v = cartPred(T, X[i]); for (let k = 0; k < K; k++) oob[i][k] += v[k]; }
    let ok = 0, m = 0; for (let i = 0; i < n; i++) if (sum(oob[i]) > 0) { m++; if (argmax(oob[i]) === y[i]) ok++; }
    hist.push(m ? 1 - ok / m : NaN);
  }
  return { trees, K, hist };
}
function forestProba(F, x, T = F.trees.length) { const v = vzeros(F.K); const m = Math.min(T, F.trees.length); for (let t = 0; t < m; t++) { const p = cartPred(F.trees[t], x); for (let k = 0; k < F.K; k++) v[k] += p[k] / m; } return v; }
/* AdaBoost (SAMME) with decision stumps or shallow trees */
function adaFit(P, K, o = {}) {
  const X = P.map((p) => [p[0], p[1]]), y = P.map((p) => p[2]), n = X.length; let w = new Array(n).fill(1 / n); const rounds = [];
  for (let t = 0; t < (o.T ?? 40); t++) {
    const T = cartFit(X, y, { K, depth: o.depth ?? 1, w, minLeaf: 1 }), pred = X.map((x) => argmax(cartPred(T, x)));
    const err = clamp(sum(range(n).map((i) => (pred[i] !== y[i] ? w[i] : 0))), 1e-10, 1 - 1e-10), alpha = (o.lr ?? 1) * (Math.log((1 - err) / err) + Math.log(Math.max(1, K - 1)));
    if (alpha <= 0) break;
    const wOld = w.slice(); w = w.map((v, i) => v * (pred[i] !== y[i] ? Math.exp(alpha) : 1)); const s = sum(w); w = w.map((v) => v / s);
    rounds.push({ T, alpha, err, w: wOld, wNext: w.slice(), pred });
  }
  return { rounds, K, X, y };
}
function adaScore(A, x, R = A.rounds.length) { const v = vzeros(A.K); for (let t = 0; t < Math.min(R, A.rounds.length); t++) { const r = A.rounds[t]; v[argmax(cartPred(r.T, x))] += r.alpha; } return v; }
/* gradient boosting with regression trees: squared loss (regression) or log-loss (two classes) */
function gbFit(X, y, o = {}) {
  const n = X.length, cls = o.task === 'cls', nu = o.lr ?? 0.1, out = { cls, nu, trees: [], hist: [], F0: 0 };
  out.F0 = cls ? Math.log((mean(y) + 1e-3) / (1 - mean(y) + 1e-3)) : mean(y);
  const F = new Array(n).fill(out.F0);
  for (let t = 0; t < (o.T ?? 60); t++) {
    const p = cls ? F.map(sigm) : null, r = cls ? y.map((v, i) => v - p[i]) : y.map((v, i) => v - F[i]);
    const T = cartFit(X, r, { task: 'reg', depth: o.depth ?? 2, minLeaf: o.minLeaf ?? 2, keepIdx: true });
    if (cls) for (const nd of T.nodes) if (nd.L < 0 && nd.idx) { const a = sum(nd.idx.map((i) => r[i])), b = sum(nd.idx.map((i) => p[i] * (1 - p[i]))); nd.val = a / Math.max(b, 1e-9); }
    for (let i = 0; i < n; i++) F[i] += nu * cartPred(T, X[i]);
    out.trees.push({ T, r: r.slice(), F: F.slice() });
    out.hist.push(cls ? mean(y.map((v, i) => -(v * Math.log(Math.max(1e-12, sigm(F[i]))) + (1 - v) * Math.log(Math.max(1e-12, 1 - sigm(F[i])))))) : mean(y.map((v, i) => (v - F[i]) ** 2)));
  }
  return out;
}
function gbF(B, x, R = B.trees.length) { let s = B.F0; for (let t = 0; t < Math.min(R, B.trees.length); t++) s += B.nu * cartPred(B.trees[t].T, x); return s; }

/* ---------- clustering ---------- */
function kmInit(X, k, how, seed) {
  const r = makeRng(seed), n = X.length;
  if (how === 'random') return r.perm(n).slice(0, k).map((i) => X[i].slice());
  if (how === 'bad') { const s = X.slice().sort((a, b) => a[0] + a[1] - b[0] - b[1]); return range(k).map((i) => s[Math.min(n - 1, i)].slice()); }
  const C = [X[r.int(n)].slice()];
  while (C.length < k) { const dd = X.map((x) => Math.min(...C.map((c) => d2(x, c)))), s = sum(dd); let u = r() * s, i = 0; while (i < n - 1 && u > dd[i]) { u -= dd[i]; i++; } C.push(X[i].slice()); }
  return C;
}
const kmAssign = (X, C) => X.map((x) => { let b = 0, bd = Infinity; C.forEach((c, j) => { const d = d2(x, c); if (d < bd) { bd = d; b = j; } }); return b; });
function kmUpdate(X, A, C) { return C.map((c, j) => { const m = X.filter((_, i) => A[i] === j); return m.length ? range(c.length).map((t) => mean(m.map((x) => x[t]))) : c.slice(); }); }
const kmInertia = (X, A, C) => sum(X.map((x, i) => d2(x, C[A[i]])));
function kmeans(X, k, o = {}) { let C = kmInit(X, k, o.init || 'pp', o.seed ?? 1), A = kmAssign(X, C); for (let it = 0; it < 100; it++) { const C2 = kmUpdate(X, A, C), A2 = kmAssign(X, C2); C = C2; if (A2.every((a, i) => a === A[i])) { A = A2; break; } A = A2; } return { C, A, J: kmInertia(X, A, C) }; }
function silhouette(X, A) {
  const n = X.length, K = Math.max(...A) + 1; if (K < 2) return { s: new Array(n).fill(0), mean: 0 };
  const s = X.map((x, i) => { const dm = vzeros(K), cn = vzeros(K); for (let j = 0; j < n; j++) if (j !== i && A[j] >= 0) { dm[A[j]] += Math.sqrt(d2(x, X[j])); cn[A[j]]++; } if (A[i] < 0 || cn[A[i]] === 0) return 0; const a = dm[A[i]] / cn[A[i]]; let b = Infinity; for (let c = 0; c < K; c++) if (c !== A[i] && cn[c]) b = Math.min(b, dm[c] / cn[c]); return Number.isFinite(b) ? (b - a) / Math.max(a, b) : 0; });
  const v = s.filter((_, i) => A[i] >= 0); return { s, mean: v.length ? mean(v) : 0 };
}
/* the adjusted Rand index between a clustering and the true groups (noise −1 counts as its own group) */
function ari(A, B) {
  const n = A.length, ka = new Map(), kb = new Map(), kab = new Map(); const c2 = (m) => (m * (m - 1)) / 2;
  for (let i = 0; i < n; i++) { ka.set(A[i], (ka.get(A[i]) || 0) + 1); kb.set(B[i], (kb.get(B[i]) || 0) + 1); const k = A[i] + ',' + B[i]; kab.set(k, (kab.get(k) || 0) + 1); }
  const s = sum([...kab.values()].map(c2)), sa = sum([...ka.values()].map(c2)), sb = sum([...kb.values()].map(c2)), e = (sa * sb) / Math.max(1, c2(n)), mx = (sa + sb) / 2;
  return mx - e === 0 ? 1 : (s - e) / (mx - e);
}
/* agglomerative clustering with the Lance–Williams update: single, complete, average and Ward linkage */
function agglom(X, how) {
  const n = X.length, D = range(n).map((i) => range(n).map((j) => (how === 'ward' ? d2(X[i], X[j]) : Math.sqrt(d2(X[i], X[j]))))), size = new Array(n).fill(1), act = new Array(n).fill(true), id = range(n), merges = [];
  for (let step = 0; step < n - 1; step++) {
    let bi = -1, bj = -1, bd = Infinity;
    for (let i = 0; i < n; i++) if (act[i]) for (let j = i + 1; j < n; j++) if (act[j] && D[i][j] < bd) { bd = D[i][j]; bi = i; bj = j; }
    const ni = size[bi], nj = size[bj];
    merges.push({ a: id[bi], b: id[bj], h: how === 'ward' ? Math.sqrt(Math.max(0, 2 * bd)) : bd, n: ni + nj, id: n + step });
    for (let k = 0; k < n; k++) if (act[k] && k !== bi && k !== bj) {
      const dki = D[k][bi], dkj = D[k][bj], nk = size[k];
      const v = how === 'single' ? Math.min(dki, dkj) : how === 'complete' ? Math.max(dki, dkj) : how === 'average' ? (ni * dki + nj * dkj) / (ni + nj) : ((nk + ni) * dki + (nk + nj) * dkj - nk * bd) / (nk + ni + nj);
      D[k][bi] = D[bi][k] = v;
    }
    act[bj] = false; size[bi] = ni + nj; id[bi] = n + step;
  }
  return merges;
}
/* labels after the first m merges (clusters numbered by size) */
function agglomCut(n, merges, m) {
  const par = range(n + merges.length); const find = (x) => { while (par[x] !== x) x = par[x] = par[par[x]]; return x; };
  for (let t = 0; t < m; t++) { const g = merges[t]; par[find(g.a)] = g.id; par[find(g.b)] = g.id; }
  const roots = range(n).map(find), cnt = new Map(); roots.forEach((r) => cnt.set(r, (cnt.get(r) || 0) + 1));
  const ord = [...cnt.keys()].sort((a, b) => cnt.get(b) - cnt.get(a) || a - b), lab = new Map(ord.map((r, i) => [r, i]));
  return roots.map((r) => lab.get(r));
}
/* DBSCAN, recording the order in which points join clusters so that it can be animated */
function dbscan(X, eps, minPts) {
  const n = X.length, N = X.map((x) => range(n).filter((j) => Math.sqrt(d2(x, X[j])) <= eps)), core = N.map((a) => a.length >= minPts), lab = new Array(n).fill(-2), ev = [];
  let c = -1;
  for (let i = 0; i < n; i++) {
    if (lab[i] !== -2 || !core[i]) continue;
    c++; lab[i] = c; ev.push([i, c, -1]); const Q = [i];
    while (Q.length) { const p = Q.shift(); if (!core[p]) continue; for (const q of N[p]) if (lab[q] === -2 || lab[q] === -1) { const was = lab[q]; lab[q] = c; ev.push([q, c, p]); if (was === -2 && core[q]) Q.push(q); } }
  }
  for (let i = 0; i < n; i++) if (lab[i] === -2) { lab[i] = -1; ev.push([i, -1, -1]); }
  return { lab, core, N, ev, k: c + 1 };
}
const kdist = (X, k) => X.map((x) => { const d = X.map((y) => Math.sqrt(d2(x, y))).sort((a, b) => a - b); return d[Math.min(k, d.length - 1)]; }).sort((a, b) => b - a);
/* Gaussian mixtures fitted by expectation–maximisation */
function gmmInit(X, K, seed, how) { const C = how === 'random' ? kmInit(X, K, 'random', seed) : kmInit(X, K, 'pp', seed), s = scaler(X), v = ((s.s[0] ** 2 + s.s[1] ** 2) / 2) * 0.25; return { K, mu: C, S: C.map(() => [[v, 0], [0, v]]), pi: new Array(K).fill(1 / K), ll: [], it: 0 }; }
function mvnLog(x, m, S) { const dt = S[0][0] * S[1][1] - S[0][1] * S[1][0], a = x[0] - m[0], b = x[1] - m[1]; return -0.5 * ((S[1][1] * a * a - 2 * S[0][1] * a * b + S[0][0] * b * b) / dt) - 0.5 * Math.log(Math.max(dt, 1e-300)) - Math.log(TAU); }
function gmmResp(G, X) { let ll = 0; const R = X.map((x) => { const l = range(G.K).map((k) => Math.log(G.pi[k] + 1e-300) + mvnLog(x, G.mu[k], G.S[k])), m = logsumexp(l); ll += m; return l.map((v) => Math.exp(v - m)); }); return { R, ll }; }
function gmmStep(G, X, reg = 1e-3) {
  const { R, ll } = gmmResp(G, X), n = X.length; G.ll.push(ll);
  for (let k = 0; k < G.K; k++) {
    const nk = sum(R.map((r) => r[k])) + 1e-10, m = [sum(X.map((x, i) => R[i][k] * x[0])) / nk, sum(X.map((x, i) => R[i][k] * x[1])) / nk];
    let a = 0, b = 0, c = 0; X.forEach((x, i) => { const u = x[0] - m[0], v = x[1] - m[1]; a += R[i][k] * u * u; b += R[i][k] * u * v; c += R[i][k] * v * v; });
    G.mu[k] = m; G.S[k] = [[a / nk + reg, b / nk], [b / nk, c / nk + reg]]; G.pi[k] = nk / n;
  }
  G.it++; G.R = R; return ll;
}
const gmmDens = (G, x) => sum(range(G.K).map((k) => G.pi[k] * Math.exp(mvnLog(x, G.mu[k], G.S[k]))));

/* ---------- embeddings ---------- */
function pcaFit(X, scale) {
  const d = X[0].length, n = X.length, S = scaler(X), mu = S.mu, sc = scale ? S.s : new Array(d).fill(1), Z = X.map((x) => x.map((v, j) => (v - mu[j]) / sc[j]));
  const C = range(d).map((i) => range(d).map((j) => sum(Z.map((z) => z[i] * z[j])) / Math.max(1, n - 1)));
  const e = eigSym(C), ord = range(d).sort((a, b) => e.vals[b] - e.vals[a]), vals = ord.map((i) => Math.max(0, e.vals[i])), vecs = ord.map((i) => { const v = e.vecs[i], k = argmax(v.map(Math.abs)); return v[k] < 0 ? v.map((t) => -t) : v; });
  return { mu, sc, Z, vals, vecs, tot: sum(vals), score: (x, k) => vecs.slice(0, k).map((v) => dot(v, x.map((t, j) => (t - mu[j]) / sc[j]))), back: (s) => range(d).map((j) => mu[j] + sc[j] * sum(s.map((a, k) => a * vecs[k][j]))) };
}
/* t-SNE (van der Maaten and Hinton, 2008), exact gradients with momentum, gains and early exaggeration */
function tsneInit(X, o = {}) {
  const n = X.length, r = makeRng(o.seed ?? 1), dim = o.dim || 2, perp = Math.min(o.perp ?? 25, (n - 1) / 3), D = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const v = d2(X[i], X[j]); D[i * n + j] = D[j * n + i] = v; }
  const P = new Float64Array(n * n), H = Math.log(perp);
  for (let i = 0; i < n; i++) {
    let lo = 0, hi = Infinity, beta = 1, row = new Float64Array(n);
    for (let it = 0; it < 60; it++) {
      let s = 0, sd = 0; for (let j = 0; j < n; j++) { if (j === i) { row[j] = 0; continue; } const v = Math.exp(-D[i * n + j] * beta); row[j] = v; s += v; sd += v * D[i * n + j]; }
      s = Math.max(s, 1e-300); const h = Math.log(s) + (beta * sd) / s;
      if (Math.abs(h - H) < 1e-5) break;
      if (h > H) { lo = beta; beta = hi === Infinity ? beta * 2 : (beta + hi) / 2; } else { hi = beta; beta = (beta + lo) / 2; }
    }
    const s = sum(row); for (let j = 0; j < n; j++) P[i * n + j] = row[j] / Math.max(s, 1e-300);
  }
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const v = Math.max((P[i * n + j] + P[j * n + i]) / (2 * n), 1e-12); P[i * n + j] = P[j * n + i] = v; }
  const Y = range(n).map(() => range(dim).map(() => 1e-2 * r.norm()));
  return { n, dim, P, Y, V: Y.map((y) => y.map(() => 0)), gains: Y.map((y) => y.map(() => 1)), it: 0, kl: [], lr: o.lr ?? Math.max(50, n / 4), exag: o.exag ?? 12, exIt: o.exIt ?? 80 };
}
function tsneStep(T) {
  const { n, dim, P, Y } = T, num = new Float64Array(n * n); let Z = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { let s = 0; for (let k = 0; k < dim; k++) s += (Y[i][k] - Y[j][k]) ** 2; const q = 1 / (1 + s); num[i * n + j] = num[j * n + i] = q; Z += 2 * q; }
  const ex = T.it < T.exIt ? T.exag : 1, mom = T.it < 120 ? 0.5 : 0.8; let kl = 0;
  for (let i = 0; i < n; i++) {
    const g = new Array(dim).fill(0);
    for (let j = 0; j < n; j++) { if (i === j) continue; const q = num[i * n + j], pij = P[i * n + j], m = (ex * pij - q / Z) * q; for (let k = 0; k < dim; k++) g[k] += 4 * m * (Y[i][k] - Y[j][k]); if (j > i) kl += 2 * pij * Math.log(pij / Math.max(q / Z, 1e-300)); }
    for (let k = 0; k < dim; k++) { const gi = T.gains[i][k] = Math.max(0.01, Math.sign(g[k]) !== Math.sign(T.V[i][k]) ? T.gains[i][k] + 0.2 : T.gains[i][k] * 0.8); T.V[i][k] = mom * T.V[i][k] - T.lr * gi * g[k]; }
  }
  for (let i = 0; i < n; i++) for (let k = 0; k < dim; k++) Y[i][k] += T.V[i][k];
  for (let k = 0; k < dim; k++) { const m = mean(Y.map((y) => y[k])); for (const y of Y) y[k] -= m; }
  T.it++; T.kl.push(kl); return kl;
}
/* a UMAP-style embedding (after McInnes, Healy and Melville, 2018): a fuzzy k-nearest-neighbour graph, then attraction along edges and repulsion from random points */
function umapInit(X, o = {}) {
  const n = X.length, k = Math.min(o.k ?? 15, n - 1), r = makeRng(o.seed ?? 1), dim = o.dim || 2, E = new Map();
  for (let i = 0; i < n; i++) {
    const dd = X.map((y, j) => [Math.sqrt(d2(X[i], y)), j]).filter((a) => a[1] !== i).sort((a, b) => a[0] - b[0]).slice(0, k), rho = dd[0][0], tgt = Math.log2(k);
    let lo = 0, hi = Infinity, s = 1;
    for (let it = 0; it < 64; it++) { const v = sum(dd.map(([d]) => Math.exp(-Math.max(0, d - rho) / s))); if (Math.abs(v - tgt) < 1e-5) break; if (v > tgt) { hi = s; s = (lo + hi) / 2; } else { lo = s; s = hi === Infinity ? s * 2 : (lo + hi) / 2; } }
    for (const [d, j] of dd) { const w = Math.exp(-Math.max(0, d - rho) / s), key = i < j ? i + ',' + j : j + ',' + i, prev = E.get(key); E.set(key, prev === undefined ? w : prev + w - prev * w); }
  }
  const edges = [...E.entries()].map(([key, w]) => { const [a, b] = key.split(',').map(Number); return [a, b, w]; });
  const md = o.minDist ?? 0.1, ab = md <= 0.05 ? [1.93, 0.79] : md <= 0.1 ? [1.58, 0.9] : md <= 0.25 ? [1.12, 0.93] : md <= 0.5 ? [0.58, 1.0] : [0.26, 1.13];
  const Y = o.Y0 || range(n).map(() => range(dim).map(() => r.uni(-5, 5)));
  return { n, dim, edges, Y, a: ab[0], b: ab[1], ep: 0, epochs: o.epochs ?? 200, r, neg: o.neg ?? 5, k };
}
function umapEpoch(U) {
  const { Y, a, b, dim, n, r } = U, lr = Math.max(0.02, 1 - U.ep / U.epochs), wmax = Math.max(...U.edges.map((e) => e[2]));
  for (const [i, j, w] of U.edges) {
    if (r() > w / wmax) continue;
    let s = 0; for (let k = 0; k < dim; k++) s += (Y[i][k] - Y[j][k]) ** 2;
    if (s > 0) { const c = (-2 * a * b * s ** (b - 1)) / (1 + a * s ** b); for (let k = 0; k < dim; k++) { const g = clamp(c * (Y[i][k] - Y[j][k]), -4, 4) * lr; Y[i][k] += g; Y[j][k] -= g; } }
    for (let t = 0; t < U.neg; t++) { const m = r.int(n); if (m === i) continue; let q = 0; for (let k = 0; k < dim; k++) q += (Y[i][k] - Y[m][k]) ** 2; const c = (2 * b) / ((0.001 + q) * (1 + a * q ** b)); for (let k = 0; k < dim; k++) Y[i][k] += clamp(c * (Y[i][k] - Y[m][k]), -4, 4) * lr; }
  }
  U.ep++;
}
/* how well an embedding keeps neighbours: the share of each point's k nearest neighbours (in the data) that stay among its k nearest in the picture */
function trustK(X, Y, k = 7) { const n = X.length; let s = 0; for (let i = 0; i < n; i++) { const a = new Set(X.map((x, j) => [d2(X[i], x), j]).filter((t) => t[1] !== i).sort((p, q) => p[0] - q[0]).slice(0, k).map((t) => t[1])); const b = Y.map((y, j) => [d2(Y[i], y), j]).filter((t) => t[1] !== i).sort((p, q) => p[0] - q[0]).slice(0, k).map((t) => t[1]); s += b.filter((j) => a.has(j)).length / k; } return s / n; }

/* ---------- metrics ---------- */
function confusion(y, yh, K) { const M = range(K).map(() => vzeros(K)); y.forEach((v, i) => { if (v >= 0 && v < K && yh[i] >= 0 && yh[i] < K) M[v][yh[i]]++; }); return M; }
function binStats(y, s, t) {
  let tp = 0, fp = 0, fn = 0, tn = 0; y.forEach((v, i) => { const p = s[i] >= t; if (v === 1) { if (p) tp++; else fn++; } else if (p) fp++; else tn++; });
  const P = tp + fn, N = fp + tn, prec = tp + fp ? tp / (tp + fp) : NaN, rec = P ? tp / P : NaN, spec = N ? tn / N : NaN, acc = (tp + tn) / Math.max(1, P + N), f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
  const den = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), mcc = den ? (tp * tn - fp * fn) / den : 0;
  return { tp, fp, fn, tn, P, N, prec, rec, spec, acc, f1, mcc, fpr: N ? fp / N : NaN, npv: tn + fn ? tn / (tn + fn) : NaN, bal: (rec + spec) / 2 };
}
function rocCurve(y, s) {
  const idx = range(y.length).sort((a, b) => s[b] - s[a]), P = y.filter((v) => v === 1).length, N = y.length - P, pts = [[0, 0, Infinity]];
  let tp = 0, fp = 0;
  for (let k = 0; k < idx.length; k++) { const i = idx[k]; if (y[i] === 1) tp++; else fp++; if (k === idx.length - 1 || s[idx[k + 1]] !== s[i]) pts.push([fp / Math.max(1, N), tp / Math.max(1, P), s[i]]); }
  let auc = 0; for (let k = 1; k < pts.length; k++) auc += (pts[k][0] - pts[k - 1][0]) * (pts[k][1] + pts[k - 1][1]) / 2;
  return { pts, auc, P, N };
}
function prCurve(y, s) {
  const idx = range(y.length).sort((a, b) => s[b] - s[a]), P = y.filter((v) => v === 1).length, pts = []; let tp = 0, fp = 0, ap = 0, lastR = 0;
  for (let k = 0; k < idx.length; k++) { const i = idx[k]; if (y[i] === 1) tp++; else fp++; if (k === idx.length - 1 || s[idx[k + 1]] !== s[i]) { const rc = tp / Math.max(1, P), pr = tp / (tp + fp); ap += (rc - lastR) * pr; lastR = rc; pts.push([rc, pr, s[i]]); } }
  return { pts, ap, base: P / Math.max(1, y.length) };
}

/* ---------- reinforcement learning ---------- */
const ACTS = [[0, 1, '↑'], [1, 0, '→'], [0, -1, '↓'], [-1, 0, '←']];
function gridParse(G) {
  const h = G.rows.length, w = G.rows[0].length, cell = (x, y) => (y >= 0 && y < h && x >= 0 && x < w ? G.rows[h - 1 - y][x] : '#');
  let start = [0, 0]; const goals = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const c = cell(x, y); if (c === 'S') start = [x, y]; if (c === 'G') goals.push([x, y]); }
  return { w, h, cell, start, goals, wind: G.wind || null, slip: G.slip || 0, rs: G.rs ?? -1, rc: G.rc ?? -100, rg: G.rg ?? 0, rp: G.rp ?? -10 };
}
/* one move in the grid world: returns [next x, next y, reward, terminal] */
function gridMove(W, x, y, a, rng) {
  let ai = a; if (W.slip && rng && rng() < W.slip) ai = (a + (rng() < 0.5 ? 1 : 3)) % 4;
  if (W.cell(x, y) === 'R') ai = (ai + 2) % 4;
  let nx = x + ACTS[ai][0], ny = y + ACTS[ai][1];
  if (W.wind) ny += W.wind[x] || 0;
  nx = clamp(nx, 0, W.w - 1); ny = clamp(ny, 0, W.h - 1);
  if (W.cell(nx, ny) === '#') { nx = x; ny = y; if (W.wind) { ny = clamp(y + (W.wind[x] || 0), 0, W.h - 1); if (W.cell(x, ny) === '#') ny = y; } }
  const c = W.cell(nx, ny);
  if (c === 'C') return [W.start[0], W.start[1], W.rc, false];
  if (c === 'G') return [nx, ny, W.rg, true];
  if (c === 'P') return [nx, ny, W.rp, true];
  return [nx, ny, W.rs, false];
}
/* value iteration for the optimal values and policy (deterministic moves; slips averaged) */
function valueIter(W, gamma, sweeps = 400) {
  const V = range(W.h).map(() => vzeros(W.w));
  const term = (x, y) => W.cell(x, y) === 'G' || W.cell(x, y) === 'P' || W.cell(x, y) === '#';
  const q = (x, y, a) => { const outs = W.slip ? [[a, 1 - W.slip], [(a + 1) % 4, W.slip / 2], [(a + 3) % 4, W.slip / 2]] : [[a, 1]]; let s = 0; for (const [b, pr] of outs) { const Wd = Object.assign({}, W, { slip: 0 }), [nx, ny, rw, t] = gridMove(Wd, x, y, b); s += pr * (rw + (t ? 0 : gamma * V[ny][nx])); } return s; };
  for (let it = 0; it < sweeps; it++) { let dm = 0; for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) { if (term(x, y)) continue; const v = Math.max(...range(4).map((a) => q(x, y, a))); dm = Math.max(dm, Math.abs(v - V[y][x])); V[y][x] = v; } if (dm < 1e-9) break; }
  const pol = range(W.h).map((y) => range(W.w).map((x) => (term(x, y) ? -1 : argmax(range(4).map((a) => q(x, y, a))))));
  return { V, pol };
}
