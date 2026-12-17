/* =====================================================================
   A small reverse-mode automatic differentiation engine for matrices:
   enough to train the networks of the Explorer (multilayer perceptrons,
   autoencoders, RNNs and LSTMs, attention) with SGD, momentum or Adam
   ===================================================================== */
class Mx {
  constructor(r, c, d) { this.r = r; this.c = c; this.d = d || new Float64Array(r * c); this.g = null; this.par = null; this.bw = null; }
  at(i, j) { return this.d[i * this.c + j]; }
  grad() { if (!this.g) this.g = new Float64Array(this.r * this.c); return this.g; }
  rows() { return range(this.r).map((i) => Array.from(this.d.subarray(i * this.c, (i + 1) * this.c))); }
}
const mxOf = (A) => { const r = A.length, c = A[0].length, m = new Mx(r, c); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) m.d[i * c + j] = A[i][j]; return m; };
function mxParam(r, c, rng, sc) { const m = new Mx(r, c); if (rng) for (let i = 0; i < m.d.length; i++) m.d[i] = sc * rng.norm(); m.isP = true; return m; }
const mxNode = (r, c, par, bw) => { const m = new Mx(r, c); m.par = par; m.bw = bw; return m; };
const AD = {
  mm(a, b) {
    const o = mxNode(a.r, b.c, [a, b]), A = a.d, B = b.d, O = o.d, n = a.r, k = a.c, m = b.c;
    for (let i = 0; i < n; i++) for (let t = 0; t < k; t++) { const v = A[i * k + t]; if (v === 0) continue; for (let j = 0; j < m; j++) O[i * m + j] += v * B[t * m + j]; }
    o.bw = () => { const G = o.g, ga = a.grad(), gb = b.grad(); for (let i = 0; i < n; i++) for (let t = 0; t < k; t++) { let s = 0; const v = A[i * k + t]; for (let j = 0; j < m; j++) { const g = G[i * m + j]; s += g * B[t * m + j]; gb[t * m + j] += v * g; } ga[i * k + t] += s; } };
    return o;
  },
  add(a, b) {
    const bc = b.r === 1 && a.r > 1, o = mxNode(a.r, a.c, [a, b]);
    for (let i = 0; i < o.d.length; i++) o.d[i] = a.d[i] + b.d[bc ? i % a.c : i];
    o.bw = () => { const ga = a.grad(), gb = b.grad(); for (let i = 0; i < o.d.length; i++) { ga[i] += o.g[i]; gb[bc ? i % a.c : i] += o.g[i]; } };
    return o;
  },
  sub(a, b) { const o = mxNode(a.r, a.c, [a, b]); for (let i = 0; i < o.d.length; i++) o.d[i] = a.d[i] - b.d[i]; o.bw = () => { const ga = a.grad(), gb = b.grad(); for (let i = 0; i < o.d.length; i++) { ga[i] += o.g[i]; gb[i] -= o.g[i]; } }; return o; },
  mul(a, b) { const o = mxNode(a.r, a.c, [a, b]); for (let i = 0; i < o.d.length; i++) o.d[i] = a.d[i] * b.d[i]; o.bw = () => { const ga = a.grad(), gb = b.grad(); for (let i = 0; i < o.d.length; i++) { ga[i] += o.g[i] * b.d[i]; gb[i] += o.g[i] * a.d[i]; } }; return o; },
  scl(a, s) { const o = mxNode(a.r, a.c, [a]); for (let i = 0; i < o.d.length; i++) o.d[i] = a.d[i] * s; o.bw = () => { const ga = a.grad(); for (let i = 0; i < o.d.length; i++) ga[i] += o.g[i] * s; }; return o; },
  act(a, kind) {
    if (kind === 'lin') return a;
    const o = mxNode(a.r, a.c, [a]), D = o.d;
    for (let i = 0; i < D.length; i++) { const v = a.d[i]; D[i] = kind === 'tanh' ? Math.tanh(v) : kind === 'relu' ? (v > 0 ? v : 0) : kind === 'lrelu' ? (v > 0 ? v : 0.05 * v) : sigm(v); }
    o.bw = () => { const ga = a.grad(); for (let i = 0; i < D.length; i++) { const y = D[i]; ga[i] += o.g[i] * (kind === 'tanh' ? 1 - y * y : kind === 'relu' ? (a.d[i] > 0 ? 1 : 0) : kind === 'lrelu' ? (a.d[i] > 0 ? 1 : 0.05) : y * (1 - y)); } };
    return o;
  },
  softmax(a, mask) {
    const o = mxNode(a.r, a.c, [a]), n = a.c;
    for (let i = 0; i < a.r; i++) { let m = -Infinity; for (let j = 0; j < n; j++) if (!mask || mask(i, j)) m = Math.max(m, a.d[i * n + j]); let s = 0; for (let j = 0; j < n; j++) { const v = !mask || mask(i, j) ? Math.exp(a.d[i * n + j] - m) : 0; o.d[i * n + j] = v; s += v; } for (let j = 0; j < n; j++) o.d[i * n + j] /= s || 1; }
    o.bw = () => { const ga = a.grad(); for (let i = 0; i < a.r; i++) { let s = 0; for (let j = 0; j < n; j++) s += o.g[i * n + j] * o.d[i * n + j]; for (let j = 0; j < n; j++) ga[i * n + j] += o.d[i * n + j] * (o.g[i * n + j] - s); } };
    return o;
  },
  T(a) { const o = mxNode(a.c, a.r, [a]); for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) o.d[j * a.r + i] = a.d[i * a.c + j]; o.bw = () => { const ga = a.grad(); for (let i = 0; i < a.r; i++) for (let j = 0; j < a.c; j++) ga[i * a.c + j] += o.g[j * a.r + i]; }; return o; },
  cat(list) {
    const r = list[0].r, c = sum(list.map((m) => m.c)), o = mxNode(r, c, list); let off = 0; const offs = [];
    for (const m of list) { offs.push(off); for (let i = 0; i < r; i++) for (let j = 0; j < m.c; j++) o.d[i * c + off + j] = m.d[i * m.c + j]; off += m.c; }
    o.bw = () => list.forEach((m, k) => { const gm = m.grad(); for (let i = 0; i < r; i++) for (let j = 0; j < m.c; j++) gm[i * m.c + j] += o.g[i * c + offs[k] + j]; });
    return o;
  },
  cols(a, c0, c1) { const w = c1 - c0, o = mxNode(a.r, w, [a]); for (let i = 0; i < a.r; i++) for (let j = 0; j < w; j++) o.d[i * w + j] = a.d[i * a.c + c0 + j]; o.bw = () => { const ga = a.grad(); for (let i = 0; i < a.r; i++) for (let j = 0; j < w; j++) ga[i * a.c + c0 + j] += o.g[i * w + j]; }; return o; },
  rows(a, idx) { const o = mxNode(idx.length, a.c, [a]); idx.forEach((r, i) => { for (let j = 0; j < a.c; j++) o.d[i * a.c + j] = a.d[r * a.c + j]; }); o.bw = () => { const ga = a.grad(); idx.forEach((r, i) => { for (let j = 0; j < a.c; j++) ga[r * a.c + j] += o.g[i * a.c + j]; }); }; return o; },
  /* losses: mean cross-entropy of logits against class labels, mean squared error against a target */
  xent(z, lab) {
    const o = mxNode(1, 1, [z]), n = z.r, K = z.c, P = new Float64Array(n * K); let L = 0;
    for (let i = 0; i < n; i++) { let m = -Infinity; for (let j = 0; j < K; j++) m = Math.max(m, z.d[i * K + j]); let s = 0; for (let j = 0; j < K; j++) { P[i * K + j] = Math.exp(z.d[i * K + j] - m); s += P[i * K + j]; } for (let j = 0; j < K; j++) P[i * K + j] /= s; if (lab[i] >= 0) L -= Math.log(Math.max(1e-12, P[i * K + lab[i]])); }
    const m = lab.filter((v) => v >= 0).length || 1; o.d[0] = L / m; o.P = P;
    o.bw = () => { const gz = z.grad(), g = o.g[0] / m; for (let i = 0; i < n; i++) { if (lab[i] < 0) continue; for (let j = 0; j < K; j++) gz[i * K + j] += g * (P[i * K + j] - (j === lab[i] ? 1 : 0)); } };
    return o;
  },
  mse(a, t, mask) {
    const o = mxNode(1, 1, [a]); let L = 0, m = 0; for (let i = 0; i < a.d.length; i++) if (!mask || mask[i]) { L += (a.d[i] - t[i]) ** 2; m++; } m = m || 1; o.d[0] = L / m;
    o.bw = () => { const ga = a.grad(), g = o.g[0]; for (let i = 0; i < a.d.length; i++) if (!mask || mask[i]) ga[i] += (g * 2 * (a.d[i] - t[i])) / m; };
    return o;
  },
  sumL(list) { const o = mxNode(1, 1, list); o.d[0] = sum(list.map((l) => l.d[0])); o.bw = () => list.forEach((l) => (l.grad()[0] += o.g[0])); return o; },
};
/* back-propagation: every node's gradient, from the loss back to the parameters */
function backward(loss) {
  const order = [], seen = new Set(), stack = [[loss, 0]];
  while (stack.length) { const top = stack[stack.length - 1], [n, i] = top; if (!seen.has(n)) seen.add(n); const ps = n.par || []; if (i < ps.length) { top[1]++; const p = ps[i]; if (!seen.has(p)) stack.push([p, 0]); } else { stack.pop(); order.push(n); } }
  loss.grad()[0] = 1;
  for (let k = order.length - 1; k >= 0; k--) { const n = order[k]; if (n.bw && n.g) n.bw(); }
}
class Optim {
  constructor(params, o = {}) { this.P = params; this.kind = o.kind || 'adam'; this.lr = o.lr ?? 0.01; this.mom = o.mom ?? 0.9; this.l2 = o.l2 || 0; this.clip = o.clip || 0; this.t = 0; this.m = params.map((p) => new Float64Array(p.d.length)); this.v = params.map((p) => new Float64Array(p.d.length)); }
  zero() { for (const p of this.P) if (p.g) p.g.fill(0); }
  gnorm() { let s = 0; for (const p of this.P) if (p.g) for (let i = 0; i < p.g.length; i++) s += p.g[i] ** 2; return Math.sqrt(s); }
  step() {
    this.t++; const gn = this.gnorm(), k = this.clip && gn > this.clip ? this.clip / gn : 1, b1 = 0.9, b2 = 0.999;
    this.P.forEach((p, q) => { if (!p.g) return; const m = this.m[q], v = this.v[q]; for (let i = 0; i < p.d.length; i++) { const g = p.g[i] * k + this.l2 * p.d[i]; if (this.kind === 'sgd') p.d[i] -= this.lr * g; else if (this.kind === 'mom') { m[i] = this.mom * m[i] + g; p.d[i] -= this.lr * m[i]; } else if (this.kind === 'rms') { v[i] = 0.9 * v[i] + 0.1 * g * g; p.d[i] -= (this.lr * g) / (Math.sqrt(v[i]) + 1e-8); } else { m[i] = b1 * m[i] + (1 - b1) * g; v[i] = b2 * v[i] + (1 - b2) * g * g; p.d[i] -= (this.lr * (m[i] / (1 - b1 ** this.t))) / (Math.sqrt(v[i] / (1 - b2 ** this.t)) + 1e-8); } } });
    return gn;
  }
}
/* a multilayer perceptron: sizes [in, h1, …, out]; forward returns the logits and every layer's activations */
function mlpMake(sizes, act, seed) {
  const r = makeRng(seed), L = [];
  for (let l = 0; l < sizes.length - 1; l++) { const a = sizes[l], b = sizes[l + 1], sc = act === 'relu' || act === 'lrelu' ? Math.sqrt(2 / a) : Math.sqrt(2 / (a + b)); L.push({ W: mxParam(a, b, r, sc), b: mxParam(1, b) }); }
  return { sizes, act, L, params: L.flatMap((l) => [l.W, l.b]) };
}
function mlpFwd(N, X, outAct = 'lin') {
  let h = X; const acts = [X];
  N.L.forEach((l, k) => { const z = AD.add(AD.mm(h, l.W), l.b); h = AD.act(z, k === N.L.length - 1 ? outAct : N.act); acts.push(h); });
  return { out: h, acts };
}
const nParams = (N) => sum(N.params.map((p) => p.d.length));
/* recurrent networks: a plain (Elman) RNN or an LSTM cell, unrolled over time; xs[t] is a batch (B × input) */
function rnnMake(kind, nin, H, nout, seed) {
  const r = makeRng(seed), G = kind === 'lstm' ? 4 : 1, M = { kind, nin, H, nout, Wx: mxParam(nin, G * H, r, Math.sqrt(1 / nin)), Wh: mxParam(H, G * H, r, Math.sqrt(1 / H)), b: mxParam(1, G * H), Wy: mxParam(H, nout, r, Math.sqrt(1 / H)), by: mxParam(1, nout) };
  if (kind === 'lstm') for (let j = H; j < 2 * H; j++) M.b.d[j] = 1;
  M.params = [M.Wx, M.Wh, M.b, M.Wy, M.by];
  return M;
}
function rnnFwd(M, xs) {
  const B = xs[0].r, H = M.H, hs = [], cs = [], gates = [], ys = [];
  let h = new Mx(B, H), c = new Mx(B, H);
  for (let t = 0; t < xs.length; t++) {
    const z = AD.add(AD.add(AD.mm(xs[t], M.Wx), AD.mm(h, M.Wh)), M.b);
    if (M.kind === 'lstm') {
      const i = AD.act(AD.cols(z, 0, H), 'sig'), f = AD.act(AD.cols(z, H, 2 * H), 'sig'), g = AD.act(AD.cols(z, 2 * H, 3 * H), 'tanh'), o = AD.act(AD.cols(z, 3 * H, 4 * H), 'sig');
      c = AD.add(AD.mul(f, c), AD.mul(i, g)); h = AD.mul(o, AD.act(c, 'tanh')); gates.push({ i, f, g, o }); cs.push(c);
    } else h = AD.act(z, 'tanh');
    hs.push(h); ys.push(AD.add(AD.mm(h, M.Wy), M.by));
  }
  return { hs, cs, gates, ys };
}
/* a one-layer transformer block for short token sequences: embeddings, learned positions, multi-head self-attention, a feed-forward layer, residual connections */
function tfMake(V, T, d, H, seed) {
  const r = makeRng(seed), dk = Math.max(1, Math.floor(d / H)), s = 1 / Math.sqrt(d);
  const M = { V, T, d, H, dk, E: mxParam(V, d, r, 0.6), Pos: mxParam(T, d, r, 0.6), heads: range(H).map(() => ({ Wq: mxParam(d, dk, r, s), Wk: mxParam(d, dk, r, s), Wv: mxParam(d, dk, r, s) })), Wo: mxParam(H * dk, d, r, 1 / Math.sqrt(H * dk)), W1: mxParam(d, 2 * d, r, Math.sqrt(2 / d)), b1: mxParam(1, 2 * d), W2: mxParam(2 * d, d, r, Math.sqrt(1 / (2 * d))), b2: mxParam(1, d), Wout: mxParam(d, V, r, s), bout: mxParam(1, V) };
  M.params = [M.E, M.Pos, ...M.heads.flatMap((h) => [h.Wq, h.Wk, h.Wv]), M.Wo, M.W1, M.b1, M.W2, M.b2, M.Wout, M.bout];
  return M;
}
function tfFwd(M, toks, o = {}) {
  const T = toks.length, X = AD.add(AD.rows(M.E, toks), AD.rows(M.Pos, range(T))), att = [], qkv = [];
  const outs = M.heads.map((h) => { const Q = AD.mm(X, h.Wq), K = AD.mm(X, h.Wk), Vv = AD.mm(X, h.Wv), S = AD.scl(AD.mm(Q, AD.T(K)), 1 / Math.sqrt(M.dk)), A = AD.softmax(S, o.causal ? (i, j) => j <= i : null); att.push(A); qkv.push({ Q, K, V: Vv, S }); return AD.mm(A, Vv); });
  const Y = AD.add(X, AD.mm(outs.length > 1 ? AD.cat(outs) : outs[0], M.Wo));
  const Z = AD.add(Y, AD.add(AD.mm(AD.act(AD.add(AD.mm(Y, M.W1), M.b1), 'relu'), M.W2), M.b2));
  return { logits: AD.add(AD.mm(Z, M.Wout), M.bout), att, qkv, X, Y, Z };
}
/* the toy tasks for the transformer: each returns the target sequence for an input */
const TF_TASKS = {
  reverse: { l: 'Reverse the sequence', f: (s) => s.slice().reverse() },
  sort: { l: 'Sort the sequence', f: (s) => s.slice().sort((a, b) => a - b) },
  max: { l: 'Running maximum (causal)', f: (s) => s.map((_, i) => Math.max(...s.slice(0, i + 1))), causal: true },
  count: { l: 'Count each token’s copies', f: (s) => s.map((v) => s.filter((u) => u === v).length - 1) },
  shift: { l: 'Rotate right by one', f: (s) => s.map((_, i) => s[(i + s.length - 1) % s.length]) },
};
