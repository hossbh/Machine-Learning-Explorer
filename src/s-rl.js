/* =====================================================================
   Reinforcement learning: multi-armed bandits, Q-learning and SARSA on
   grid worlds, and the REINFORCE policy gradient
   ===================================================================== */
const argmaxR = (a, r) => { let m = -Infinity; for (const v of a) if (v > m) m = v; const ix = []; a.forEach((v, i) => { if (v >= m - 1e-12) ix.push(i); }); return ix.length === 1 || !r ? ix[0] : ix[r.int(ix.length)]; };
const movAvg = (a, k) => a.map((_, i) => { const lo = Math.max(0, i - k + 1); let s = 0; for (let j = lo; j <= i; j++) s += a[j]; return s / (i - lo + 1); });
const thin = (pts, m = 300) => { if (pts.length <= m) return pts; const st = pts.length / m, out = []; for (let i = 0; i < m; i++) out.push(pts[Math.floor(i * st)]); out.push(pts[pts.length - 1]); return out; };
function gammaS(k, r) { if (k < 1) return gammaS(k + 1, r) * r() ** (1 / k); const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d); for (;;) { const x = r.norm(), v = (1 + c * x) ** 3; if (v <= 0) continue; const u = r(); if (u < 1 - 0.0331 * x ** 4 || Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v; } }
const betaS = (a, b, r) => { const x = gammaS(a, r), y = gammaS(b, r); return x / (x + y); };

/* ---------- bandits ---------- */
const B_STRAT = [['greedy', 'greedy: always the best so far'], ['eps', 'ε-greedy'], ['ucb', 'upper confidence bound (UCB)'], ['ts', 'Thompson sampling'], ['grad', 'gradient bandit (preferences)']];
const B_REF = [{ strat: 'greedy', alpha: 'avg', q0: 0, l: 'greedy' }, { strat: 'eps', eps: 0.1, alpha: 'avg', q0: 0, l: 'ε = 0.1' }, { strat: 'ucb', c: 2, alpha: 'avg', l: 'UCB, c = 2' }, { strat: 'ts', l: 'Thompson' }];
function bNew(A, p, rng) { const K = A.arms.length, q0 = p.strat === 'greedy' || p.strat === 'eps' ? +p.q0 || 0 : 0; return { K, Q: new Array(K).fill(q0), N: vzeros(K), S: vzeros(K), H: vzeros(K), rbar: 0, t: 0, rng }; }
function bPick(b, A, p) {
  const r = b.rng, K = b.K;
  if (p.strat === 'eps' && r() < p.eps) return { a: r.int(K), why: 'explore' };
  if (p.strat === 'greedy' || p.strat === 'eps') return { a: argmaxR(b.Q, r), why: 'greedy', u: b.Q.slice() };
  if (p.strat === 'ucb') { for (let a = 0; a < K; a++) if (!b.N[a]) return { a, why: 'untried' }; const u = b.Q.map((q, a) => q + p.c * Math.sqrt(Math.log(b.t + 1) / b.N[a])); return { a: argmaxR(u, r), why: 'ucb', u }; }
  if (p.strat === 'ts') { const u = range(K).map((a) => { if (A.type === 'bern') return betaS(1 + b.S[a], 1 + b.N[a] - b.S[a], r); const sd = A.arms[a].sd || 1, pr = 1 + b.N[a] / (sd * sd); return b.S[a] / (sd * sd) / pr + r.norm() / Math.sqrt(pr); }); return { a: argmax(u), why: 'sample', u }; }
  const pi = softmaxA(b.H); let u = r(), a = 0; while (a < K - 1 && u > pi[a]) { u -= pi[a]; a++; } return { a, why: 'sample', u: pi };
}
const bPull = (A, a, r) => { const m = A.arms[a]; return A.type === 'bern' ? (r() < m.mu ? 1 : 0) : m.mu + (m.sd ?? 1) * r.norm(); };
function bUpd(b, p, a, R) {
  b.t++; b.N[a]++; b.S[a] += R; const al = (p.strat === 'greedy' || p.strat === 'eps') && p.alpha === '0.1' ? 0.1 : 1 / b.N[a];
  b.Q[a] += al * (R - b.Q[a]);
  if (p.strat === 'grad') { const pi = softmaxA(b.H); for (let k = 0; k < b.K; k++) b.H[k] += p.ag * (R - b.rbar) * ((k === a ? 1 : 0) - pi[k]); }
  b.rbar += (R - b.rbar) / b.t;
}
function bSim(A, p, T, runs, seed) {
  const K = A.arms.length, best = argmax(A.arms.map((m) => m.mu)), rew = new Float64Array(T), opt = new Float64Array(T);
  for (let run = 0; run < runs; run++) { const r = makeRng(seed * 7919 + run * 104729 + 13), b = bNew(A, p, r); for (let t = 0; t < T; t++) { const { a } = bPick(b, A, p), R = bPull(A, a, r); bUpd(b, p, a, R); rew[t] += R / runs; if (a === best) opt[t] += 1 / runs; } }
  void K; return { rew, opt };
}
scene({
  id: 'bandit', fam: 'rl', name: 'Multi-armed bandits', title: 'Bandits: explore or exploit?',
  blurb: 'A row of slot machines, each paying out at random around its own unknown mean. Every pull both earns a reward and teaches you something. Always pulling the best arm so far (<b>greedy</b>) can lock onto a poor arm forever; <b>ε-greedy</b> tries a random arm now and then; <b>UCB</b> (Auer, Cesa-Bianchi and Fischer, 2002) adds a bonus for arms tried rarely; <b>Thompson sampling</b> (Thompson, 1933) pulls each arm with the probability that it is the best. The 3-D view shows each arm’s true mean (glass), the current estimate (solid), how often it has been pulled (disc) and, for UCB and Thompson, the exploration bonus or the posterior.',
  kind: 'arms', dex: { arms: 'ten' },
  params: [
    { k: 'strat', l: 'Strategy', t: 'sel', o: B_STRAT, def: 'eps' },
    { k: 'eps', l: 'Exploration ε', t: 'num', min: 0, max: 0.5, step: 0.01, def: 0.1, vis: (p) => p.strat === 'eps' },
    { k: 'c', l: 'UCB bonus c', t: 'num', min: 0, max: 4, step: 0.1, def: 2, vis: (p) => p.strat === 'ucb' },
    { k: 'ag', l: 'Preference step α', t: 'num', min: 0.01, max: 1, step: 0.01, def: 0.1, vis: (p) => p.strat === 'grad' },
    { k: 'q0', l: 'Starting estimate', t: 'num', min: -2, max: 5, step: 0.1, def: 0, vis: (p) => p.strat === 'greedy' || p.strat === 'eps', h: 'A high starting estimate (optimism) makes even a greedy player try every arm.' },
    { k: 'alpha', l: 'Estimate update', t: 'sel', o: [['avg', 'sample average (1/n)'], ['0.1', 'constant step 0.1']], def: 'avg', vis: (p) => p.strat === 'greedy' || p.strat === 'eps' },
    { k: 'T', l: 'Pulls', t: 'int', min: 100, max: 5000, def: 1000 },
    { k: 'runs', l: 'Runs averaged in the charts', t: 'int', min: 10, max: 400, def: 100 },
    { k: 'seed', l: 'Random run', t: 'int', min: 1, max: 99, def: 1 },
  ],
  anim: 'step', rate: 18,
  init(p) {
    const A = pb('arms'), r = makeRng(p.seed), st = { id: ++MKID, A, b: bNew(A, p, r), r, hist: [], cum: 0, reg: 0, best: argmax(A.arms.map((m) => m.mu)), last: null };
    st.sim = bSim(A, p, p.T, p.runs, p.seed); st.ref = B_REF.map((q) => ({ l: q.l, s: bSim(A, Object.assign({}, p, q), p.T, Math.min(p.runs, 100), p.seed) }));
    return st;
  },
  step(st, p) {
    if (st.b.t >= p.T) return false;
    const ch = bPick(st.b, st.A, p), R = bPull(st.A, ch.a, st.r), old = st.b.Q[ch.a]; bUpd(st.b, p, ch.a, R);
    st.hist.push([st.b.t, ch.a, R]); st.cum += R; st.reg += st.A.arms[st.best].mu - st.A.arms[ch.a].mu; st.last = Object.assign(ch, { R, old, nw: st.b.Q[ch.a], n: st.b.N[ch.a] });
    st.k = st.b.t; st.id = ++MKID; if (st.b.t >= p.T) return false;
  },
  ax3: () => null, cam: (p) => ({ th: -Math.PI / 2 + 0.25, ph: 1.12, r: 4 + 0.85 * pb('arms').arms.length, tz: 0.7 }), camKey: () => 'arms' + pb('arms').arms.length,
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'Each arm: true mean (glass), estimate (solid), pulls so far (disc at its foot); orange: the last pull', map: 'Every pull so far: which arm, when (the best arm’s row is shaded)' },
    map: {
      dom: (pp) => ({ x0: 0, x1: pp.T, y0: -0.6, y1: pb('arms').arms.length - 0.4 }), equal: false, labels: ['pull', 'arm'], tickFmt: null,
      read: (st, pp, x, y) => { const a = Math.round(y), m = st.A.arms[a]; return m ? `${esc(m.n)}: true mean ${fmtN(m.mu, 3)} · estimate ${fmtN(st.b.Q[a], 3)} · ${st.b.N[a]} pulls` : ''; },
      draw(c, pl, st, pp) {
        const T = themeCols(); c.fillStyle = rgba(T.pop, 0.1); c.fillRect(pl.sx(0), pl.sy(st.best + 0.45), pl.sx(pp.T) - pl.sx(0), pl.sy(st.best - 0.45) - pl.sy(st.best + 0.45));
        const sz = st.hist.length > 1500 ? 1.6 : 2.4; for (const [t, a] of st.hist) { c.fillStyle = KC(a); c.fillRect(pl.sx(t) - sz / 2, pl.sy(a) - 5, Math.max(1, sz), 10); }
        st.A.arms.forEach((m, a) => pl.text(c, 0, a, m.n, { col: KC(a), font: '600 11px Archivo, sans-serif', dx: 4, dy: -8 }));
      },
    },
  }),
  d3(V, st, p) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, A = st.A, K = A.arms.length, sp = Math.min(0.95, 8 / K), b = st.b, vals = A.arms.map((m) => m.mu).concat(b.Q.filter((_, a) => b.N[a] > 0));
    const lo = A.type === 'bern' ? 0 : Math.min(0, ...vals) - 0.3, hi = A.type === 'bern' ? Math.max(...A.arms.map((m) => m.mu)) * 1.5 + 1e-3 : Math.max(...vals) + 0.4, Z = (v) => ((v - lo) / (hi - lo)) * 2.6, X = (a) => (a - (K - 1) / 2) * sp;
    V.box(g, [0, 0, -0.02], [K * sp + 0.4, 1.4, 0.02], baseHex(), { opacity: 0.45 });
    if (lo < 0) V.box(g, [0, 0, Z(0)], [K * sp + 0.4, 1.4, 0.004], hexN(ink3()), { opacity: 0.12 });
    A.arms.forEach((m, a) => {
      const x = X(a), col = hexN(KC(a)); V.box(g, [x, 0.12, Z(m.mu) / 2], [sp * 0.62, 0.3, Math.max(0.01, Z(m.mu))], col, { opacity: 0.22, edges: col, pick: 'a:' + a });
      if (b.N[a]) V.box(g, [x, -0.18, Z(b.Q[a]) / 2], [sp * 0.36, 0.2, Math.max(0.01, Z(b.Q[a]))], col, { pick: 'a:' + a });
      if (b.t) V.disc(g, [x, -0.18, 0.005], 0.06 + 0.32 * Math.sqrt(b.N[a] / b.t) * sp, col, { opacity: 0.55 });
      V.label(g, m.n, [x, -0.75, 0.05], KC(a), { ui: true, size: 0.95 });
      if (p.strat === 'ucb' && b.N[a]) { const u = b.Q[a] + p.c * Math.sqrt(Math.log(b.t + 1) / b.N[a]); V.cyl(g, [x, -0.18, Z(b.Q[a])], [x, -0.18, Math.min(Z(u), 3.4)], 0.018, hexN(themeCols().pop), { opacity: 0.85 }); V.ball(g, [x, -0.18, Math.min(Z(u), 3.4)], 0.035, hexN(themeCols().pop)); }
      if (p.strat === 'ts') { const pts = []; for (let i = 0; i <= 40; i++) { const v = lo + ((hi - lo) * i) / 40; let d; if (A.type === 'bern') { const al = 1 + b.S[a], be = 1 + b.N[a] - b.S[a]; d = v <= 0 || v >= 1 ? 0 : Math.exp((al - 1) * Math.log(v) + (be - 1) * Math.log(1 - v) - lbeta(al, be)) * (hi - lo) / 12; } else { const sd = m.sd || 1, pr = 1 + b.N[a] / (sd * sd), mu = b.S[a] / (sd * sd) / pr; d = Math.sqrt(pr / TAU) * Math.exp(-0.5 * pr * (v - mu) ** 2) * (hi - lo) / 6; } pts.push([x + 0.05 + Math.min(sp * 0.45, d * sp * 0.5), -0.18, Z(v)]); } V.curve(g, pts, hexN(KC(a)), { r: 0.012 }); }
    });
    const L = st.last; if (L) V.ball(g, [X(L.a), -0.18, Z(L.nw) + 0.08], 0.07, hexN(themeCols().pop));
  },
  hover3: (st, p, id) => { if (!id || !id.startsWith('a:')) return ''; const a = +id.slice(2), m = st.A.arms[a]; return `${esc(m.n)}: true mean ${fmtN(m.mu, 3)} · estimate ${fmtN(st.b.Q[a], 3)} after ${st.b.N[a]} pulls`; },
  legend: (st, p) => `<span>glass = true mean · solid = estimate · disc = share of pulls</span>${p.strat === 'ucb' ? lineSw(themeCols().pop, 'UCB bonus') : p.strat === 'ts' ? '<span>curve = posterior of the mean</span>' : ''}`,
  hint: 'Press Play to pull · edit the arms in Fig. 2 · hover an arm · drag the 3-D view to turn it',
  tiles(st, p) {
    const b = st.b, L = st.last;
    return [{ l: 'Pull', v: `${b.t} / ${p.T}`, s: L ? `${esc(st.A.arms[L.a].n)} (${L.why === 'explore' ? 'exploring' : L.why === 'untried' ? 'not tried yet' : L.why === 'sample' ? 'sampled' : 'best estimate'}) paid ${fmtN(L.R, 3)}` : 'nothing pulled yet' },
      { l: 'Total reward', v: fmtN(st.cum, 4), s: b.t ? `${fmtN(st.cum / b.t, 3)} a pull; the best arm averages ${fmtN(st.A.arms[st.best].mu, 3)}` : '' },
      { l: 'Regret', v: fmtN(st.reg, 4), s: 'Σ (best mean − mean of the arm pulled)' },
      { l: 'Best arm pulled', v: b.t ? pct(b.N[st.best] / b.t, 0) : '–', s: esc(st.A.arms[st.best].n) },
      { l: 'Over ' + p.runs + ' runs', v: pct(mean(Array.from(st.sim.opt.slice(-Math.ceil(p.T / 10)))), 0), s: 'optimal arm in the last tenth of the pulls' }];
  },
  charts(st, p) {
    const k = Math.max(1, Math.round(p.T / 80)), mk = (arr) => thin(movAvg(Array.from(arr), k).map((v, t) => [t + 1, v]));
    const me = { name: 'this strategy', color: SC(0), data: mk(st.sim.rew), w: 2.6 }, me2 = { name: 'this strategy', color: SC(0), data: mk(st.sim.opt).map(([t, v]) => [t, 100 * v]), w: 2.6 };
    return { c1: { title: `Average reward per pull (mean of ${p.runs} runs)`, series: [me, ...st.ref.map((q, i) => ({ name: q.l, color: SC(i + 1), data: mk(q.s.rew), dash: '5 4', w: 1.2 }))], xlab: 'pull', ylab: 'reward', vlines: [{ x: st.b.t, color: themeCols().pop }] },
      c2: { title: '% of pulls on the best arm', series: [me2, ...st.ref.map((q, i) => ({ name: q.l, color: SC(i + 1), data: mk(q.s.opt).map(([t, v]) => [t, 100 * v]), dash: '5 4', w: 1.2 }))], xlab: 'pull', ylab: '% optimal', y0: 0, y1: 100 } };
  },
  notes(st, p) { const o = mean(Array.from(st.sim.opt.slice(-Math.ceil(p.T / 10)))); return `<p>Averaged over ${p.runs} runs, this strategy pulls the best arm <b>${pct(o, 0)}</b> of the time by the end. ${p.strat === 'greedy' && !(p.q0 > 0) ? 'Pure greed settles on whichever arm looked good first and rarely learns better.' : p.strat === 'greedy' ? 'The optimistic start makes greed explore: every arm disappoints at first, so each gets tried.' : p.strat === 'eps' ? `ε-greedy keeps exploring at rate ${p.eps} forever, so it can never pull the best arm more than ${pct(1 - p.eps + p.eps / st.A.arms.length, 0)} of the time.` : p.strat === 'ucb' ? 'UCB explores where it is unsure: the bonus shrinks as an arm is pulled, so bad arms are dropped quickly.' : p.strat === 'ts' ? 'Thompson sampling explores in proportion to its doubt, and its regret grows only like the logarithm of the pulls.' : 'The gradient bandit learns preferences, not values; it compares each reward with the average reward so far.'}</p>`; },
  theory(st, p) {
    const b = st.b, L = st.last, a = L ? L.a : 0;
    return {
      def: 'Estimate of arm a after n pulls: Q<sub>n+1</sub> = Q<sub>n</sub> + α(R<sub>n</sub> − Q<sub>n</sub>), with α = 1/n (the sample mean) or a constant. ε-greedy: with probability ε a random arm, else argmax<sub>a</sub> Q(a). UCB: argmax<sub>a</sub> Q(a) + c√(ln t / N(a)). Thompson: draw a mean from each arm’s posterior (Beta(1 + wins, 1 + losses) or a normal), pull the arm with the largest draw. Gradient bandit: π(a) ∝ e<sup>H(a)</sup>, H(a) ← H(a) + α(R − R̄)(1[a = A] − π(a)). Regret after T pulls: Σ<sub>t</sub> (μ* − μ<sub>A<sub>t</sub></sub>).',
      ax: [
        ['Counts', 'the pulls of all arms add up to t', `${b.N.join(' + ')} = ${b.t}`, sum(b.N) === b.t],
        ['Sample mean', 'with α = 1/n the estimate is the average payoff of that arm', b.N[a] ? `Q = ${fmtN(b.Q[a], 6)}, average = ${fmtN(b.S[a] / b.N[a], 6)}` : 'no pulls yet', b.N[a] && (p.alpha === 'avg' || !['greedy', 'eps'].includes(p.strat)) ? Math.abs(b.Q[a] - b.S[a] / b.N[a]) < 1e-9 : 'with α = 1/n'],
        ['Regret', 'regret never decreases', fmtN(st.reg, 4), st.reg >= -1e-12],
      ],
      der: L ? [
        { h: `1 · Choose (pull ${b.t})`, li: [L.u ? `scores ${L.u.map((v, i) => `${esc(st.A.arms[i].n)} ${fmtN(v, 3)}`).join(', ')}` : L.why === 'explore' ? `a random arm (probability ε = ${p.eps})` : 'an arm not tried yet', `chosen: ${esc(st.A.arms[a].n)}`] },
        { h: '2 · Pull and learn', li: [`reward R = ${fmtN(L.R, 4)}`, `Q ← ${fmtN(L.old, 4)} + ${p.alpha === 'avg' || !['greedy', 'eps'].includes(p.strat) ? `1/${L.n}` : p.alpha} × (${fmtN(L.R, 4)} − ${fmtN(L.old, 4)}) = ${fmtN(L.nw, 4)}`] },
      ] : [{ h: 'Press Step', li: ['each step pulls one arm'] }],
      ex: [['A/B testing that adapts while it runs (adverts, headlines)', 'Clinical trials that favour the better treatment as evidence comes in', 'Choosing among a few options again and again'], ['Choices that change the situation (use the full RL of the next topics)', 'Payoffs that drift: use a constant step, not 1/n', 'Very many arms']],
    };
  },
  status: (st, p) => `pull ${st.b.t} of ${p.T}`,
  statement: (p) => `${B_STRAT.find((s) => s[0] === p.strat)[1]}${p.strat === 'eps' ? `, ε = ${p.eps}` : p.strat === 'ucb' ? `, c = ${p.c}` : ''}`,
});
function lbeta(a, b) { return lgam(a) + lgam(b) - lgam(a + b); }
function lgam(x) { const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5]; let y = x; const t0 = x + 5.5 - (x + 0.5) * Math.log(x + 5.5); let s = 1.000000000190015; for (const v of c) s += v / ++y; return -t0 + Math.log((2.5066282746310005 * s) / x); }

/* ---------- grid worlds: shared drawing ---------- */
const GRIDK = { '#': 'wall', C: 'cliff', P: 'pit', G: 'goal', S: 'start', R: 'reversed', '.': '' };
function gw3(W) { const s = Math.min(0.8, 8.4 / Math.max(W.w, W.h)); return { s, X: (x) => (x - (W.w - 1) / 2) * s, Y: (y) => (y - (W.h - 1) / 2) * s }; }
function gridCam(W) { const q = gw3(W); return { th: -Math.PI / 2, ph: 0.78, r: 3.2 + 1.05 * q.s * Math.max(W.w, W.h * 1.6), tz: 0.2 }; }
function gridFloor3(V, g, W, q) {
  const dk = isDark(), T = themeCols();
  for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) {
    const c = W.cell(x, y), X = q.X(x), Y = q.Y(y), s = q.s;
    if (c === '#') V.box(g, [X, Y, 0.25 * s], [s * 0.98, s * 0.98, 0.5 * s], dk ? 0x5b6577 : 0x6d776f, { edges: inkHex() });
    else if (c === 'C') V.box(g, [X, Y, -0.08 * s], [s * 0.98, s * 0.98, 0.04 * s], hexN(T.bad || '#c0392b'), { opacity: 0.75 });
    else if (c === 'P') V.box(g, [X, Y, -0.1 * s], [s * 0.9, s * 0.9, 0.05 * s], 0x7a1f14, { opacity: 0.9 });
    else V.box(g, [X, Y, -0.02], [s * 0.96, s * 0.96, 0.02], c === 'G' ? 0x3a9d5d : c === 'S' ? 0x3d7dd8 : c === 'R' ? 0x8b5fc7 : baseHex(), { opacity: c === '.' ? 0.6 : 0.8 });
    if (c === 'G') { V.cyl(g, [X, Y, 0], [X, Y, 0.9 * s], 0.02, inkHex()); V.box(g, [X + 0.13 * s, Y, 0.8 * s], [0.26 * s, 0.02, 0.18 * s], 0x3a9d5d); }
    if (c === 'S' || c === 'R') V.label(g, c === 'S' ? 'start' : 'reversed', [X, Y - 0.38 * s, 0.05], ink2(), { ui: true, size: 0.8 });
  }
}
function gridFloor2(c, pl, W, val) {
  const dk = isDark(), T = themeCols();
  for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) {
    const ch = W.cell(x, y), X0 = pl.sx(x - 0.5), X1 = pl.sx(x + 0.5), Y0 = pl.sy(y + 0.5), Y1 = pl.sy(y - 0.5);
    let f = ch === '#' ? (dk ? '#5b6577' : '#6d776f') : ch === 'C' ? rgba(T.bad || '#c0392b', 0.55) : ch === 'P' ? '#7a1f14' : ch === 'G' ? rgba('#3a9d5d', 0.7) : null;
    if (!f && val) { const v = val(x, y); if (v !== null) f = rgbCss(DIVR(v), 0.75); }
    if (f) { c.fillStyle = f; c.fillRect(X0, Y0, X1 - X0, Y1 - Y0); }
    if (ch === 'S' || ch === 'R') { c.strokeStyle = ch === 'S' ? '#3d7dd8' : '#8b5fc7'; c.lineWidth = 2.5; c.strokeRect(X0 + 2, Y0 + 2, X1 - X0 - 4, Y1 - Y0 - 4); }
    if ('SGRCP'.includes(ch)) pl.text(c, x, y + 0.32, ch === 'S' ? 'S' : ch === 'G' ? 'G' : ch === 'R' ? '⇄' : ch === 'C' ? '' : 'pit', { col: T.ink, align: 'center', font: '700 11px Archivo, sans-serif' });
  }
  c.strokeStyle = rgba(T.ink3, 0.35); c.lineWidth = 1; c.beginPath(); for (let x = 0; x <= W.w; x++) { c.moveTo(pl.sx(x - 0.5), pl.sy(-0.5)); c.lineTo(pl.sx(x - 0.5), pl.sy(W.h - 0.5)); } for (let y = 0; y <= W.h; y++) { c.moveTo(pl.sx(-0.5), pl.sy(y - 0.5)); c.lineTo(pl.sx(W.w - 0.5), pl.sy(y - 0.5)); } c.stroke();
}
function gridClick(st, p, x, y) { const P = pb('grid'), gx = Math.round(x), gy = Math.round(y); if (gx < 0 || gy < 0 || gx >= P.rows[0].length || gy >= P.rows.length) return; OPS.grid.cell(P, { r: P.rows.length - 1 - gy, x: gx }); PB.cur.grid = FIX.grid(P); pbTouch('grid', 'struct'); }
const isTerm = (W, x, y) => { const c = W.cell(x, y); return c === 'G' || c === 'P'; };
const gridDom = () => { const P = pb('grid'); return { x0: -0.5, x1: P.rows[0].length - 0.5, y0: -0.5, y1: P.rows.length - 0.5 }; };
/* exact value of every cell under a stochastic policy pi(x, y) → [4 probabilities], by solving the linear Bellman equations */
function polEval(W, pi, gamma) {
  const idx = new Map(), cells = []; for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) { const c = W.cell(x, y); if (c !== '#' && c !== 'G' && c !== 'P') { idx.set(x + ',' + y, cells.length); cells.push([x, y]); } }
  const n = cells.length, A = range(n).map(() => new Float64Array(n + 1)), W0 = Object.assign({}, W, { slip: 0 });
  cells.forEach(([x, y], i) => {
    A[i][i] += 1; const pr = pi(x, y);
    for (let a = 0; a < 4; a++) { if (!pr[a]) continue; const outs = W.slip ? [[a, 1 - W.slip], [(a + 1) % 4, W.slip / 2], [(a + 3) % 4, W.slip / 2]] : [[a, 1]]; for (const [b2, q] of outs) { const [nx, ny, rw, t] = gridMove(W0, x, y, b2); A[i][n] += pr[a] * q * rw; if (!t) { const j = idx.get(nx + ',' + ny); if (j !== undefined) A[i][j] -= gamma * pr[a] * q; } } }
  });
  for (let c = 0; c < n; c++) { let m = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[m][c])) m = r; if (Math.abs(A[m][c]) < 1e-10) return null; [A[c], A[m]] = [A[m], A[c]]; for (let r = 0; r < n; r++) if (r !== c) { const f = A[r][c] / A[c][c]; if (f) for (let k = c; k <= n; k++) A[r][k] -= f * A[c][k]; } }
  const V = range(W.h).map(() => vzeros(W.w)); cells.forEach(([x, y], i) => (V[y][x] = A[i][n] / A[i][i])); return V;
}

/* ---------- Q-learning and SARSA ---------- */
const QALG = [['q', 'Q-learning (learns the best path)'], ['sarsa', 'SARSA (learns the path it actually walks)'], ['esarsa', 'Expected SARSA']];
function qNew(W) { return range(W.h).map(() => range(W.w).map(() => [0, 0, 0, 0])); }
const epsG = (Q, x, y, eps, r) => (r() < eps ? r.int(4) : argmaxR(Q[y][x], r));
function qTarget(alg, Q, W, nx, ny, R, term, gamma, eps, r) {
  if (term) return { tg: R, a2: null };
  const q = Q[ny][nx];
  if (alg === 'q') return { tg: R + gamma * Math.max(...q), a2: null };
  if (alg === 'sarsa') { const a2 = epsG(Q, nx, ny, eps, r); return { tg: R + gamma * q[a2], a2 }; }
  const m = Math.max(...q), nb = q.filter((v) => v >= m - 1e-12).length, ex = q.reduce((s, v) => s + v * (eps / 4 + (v >= m - 1e-12 ? (1 - eps) / nb : 0)), 0); return { tg: R + gamma * ex, a2: null };
}
function qRunAll(W, p, alg) { const r = makeRng(p.seed), Q = qNew(W), ret = [], len = []; for (let e = 0; e < p.episodes; e++) { let [x, y] = W.start, a = epsG(Q, x, y, p.eps, r), G = 0, n = 0; for (; n < p.maxLen; n++) { const [nx, ny, R, term] = gridMove(W, x, y, a, r), { tg, a2 } = qTarget(alg, Q, W, nx, ny, R, term, p.gamma, p.eps, r); Q[y][x][a] += p.alpha * (tg - Q[y][x][a]); G += R; x = nx; y = ny; if (term) { n++; break; } a = a2 !== null ? a2 : epsG(Q, x, y, p.eps, r); } ret.push(G); len.push(n); } return { ret, len, Q }; }
function greedyWalk(W, Q, max = 200) { let [x, y] = W.start, G = 0; const path = [[x, y]]; for (let n = 0; n < max; n++) { const a = argmax(Q[y][x]), [nx, ny, R, t] = gridMove(Object.assign({}, W, { slip: 0 }), x, y, a); G += R; x = nx; y = ny; path.push([x, y]); if (t) return { G, path, ok: W.cell(x, y) === 'G' }; } return { G, path, ok: false }; }
scene({
  id: 'qlearn', fam: 'rl', name: 'Q-learning and SARSA', title: 'Q-learning and SARSA: learning the value of every move',
  blurb: 'An agent walks a grid, collecting rewards. It keeps a table Q(s, a): how much reward it expects after move a in cell s. After every move it nudges that number toward what just happened plus its estimate of the future (<b>temporal-difference learning</b>, Sutton, 1988). <b>Q-learning</b> (Watkins, 1989) assumes it will act greedily from now on and learns the best path; <b>SARSA</b> (Rummery and Niranjan, 1994) uses the move it actually takes next, exploration included, and so learns a safer path. On the cliff, Q-learning walks the edge and sometimes falls; SARSA keeps its distance. The 3-D columns are max<sub>a</sub> Q(s, a), the arrows the greedy policy.',
  kind: 'grid', dex: { grid: 'cliff' },
  params: [
    { k: 'alg', l: 'Algorithm', t: 'sel', o: QALG, def: 'q' },
    { k: 'eps', l: 'Exploration ε', t: 'num', min: 0, max: 0.5, step: 0.01, def: 0.1 },
    { k: 'alpha', l: 'Step size α', t: 'num', min: 0.01, max: 1, step: 0.01, def: 0.5 },
    { k: 'gamma', l: 'Discount γ', t: 'num', min: 0.5, max: 1, step: 0.01, def: 1 },
    { k: 'episodes', l: 'Episodes', t: 'int', min: 10, max: 3000, def: 500 },
    { k: 'maxLen', l: 'Longest episode', t: 'int', min: 20, max: 2000, def: 500 },
    { k: 'seed', l: 'Random run', t: 'int', min: 1, max: 99, def: 1 },
    { k: 'tri', l: 'Show all four Q values per cell', t: 'bool', def: true, g: 'disp', live: true },
  ],
  anim: 'step', rate: 40,
  init(p) {
    const W = gridParse(pb('grid')), st = { id: ++MKID, W, Q: qNew(W), r: makeRng(p.seed), ep: 0, n: 0, G: 0, ret: [], len: [], last: null };
    st.x = W.start[0]; st.y = W.start[1]; st.a = epsG(st.Q, st.x, st.y, p.eps, st.r); st.path = [[st.x, st.y]]; st.prev = null;
    st.cmp = QALG.map(([alg]) => ({ alg, ...qRunAll(W, p, alg) }));
    try { st.opt = valueIter(W, Math.min(p.gamma, 0.9999)); } catch (e) { st.opt = null; }
    return st;
  },
  step(st, p) {
    if (st.ep >= p.episodes) return false;
    const W = st.W, { x, y, a } = st, [nx, ny, R, term] = gridMove(W, x, y, a, st.r), old = st.Q[y][x][a], { tg, a2 } = qTarget(p.alg, st.Q, W, nx, ny, R, term, p.gamma, p.eps, st.r);
    st.Q[y][x][a] = old + p.alpha * (tg - old); st.last = { x, y, a, R, nx, ny, old, tg, nw: st.Q[y][x][a], term, a2 };
    st.G += R; st.n++; st.x = nx; st.y = ny; st.path.push([nx, ny]);
    if (term || st.n >= p.maxLen) { st.ret.push(st.G); st.len.push(st.n); st.ep++; st.prev = st.path; st.G = 0; st.n = 0; [st.x, st.y] = W.start; st.path = [[st.x, st.y]]; st.a = epsG(st.Q, st.x, st.y, p.eps, st.r); }
    else st.a = a2 !== null ? a2 : epsG(st.Q, st.x, st.y, p.eps, st.r);
    st.k++; st.id = ++MKID; if (st.ep >= p.episodes) return false;
  },
  ax3: () => null, cam: () => gridCam(gridParse(pb('grid'))), camKey: () => { const P = pb('grid'); return 'g' + P.rows.length + 'x' + P.rows[0].length; },
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'Column height and colour: the best Q value of each cell; arrows: the greedy move; orange: the agent and its path this episode', map: 'Each cell split into four triangles, one per move, coloured by Q(s, a); click a cell to change it' },
    map: {
      dom: gridDom, equal: true, labels: ['', ''], axes: false, click: gridClick,
      read: (st, pp, x, y) => { const gx = Math.round(x), gy = Math.round(y), c = st.W.cell(gx, gy); if (c === '#') return 'wall'; const q = st.Q[gy] && st.Q[gy][gx]; return q ? `cell (${gx + 1}, ${gy + 1})${GRIDK[c] ? ' · ' + GRIDK[c] : ''} · Q: ${ACTS.map((m, a) => `${m[2]} ${fmtN(q[a], 3)}`).join('  ')}` : ''; },
      draw(c, pl, st, pp) {
        const W = st.W, { lo, hi } = qRange(st), nv = (v) => (hi > lo ? (v - lo) / (hi - lo) : 0.5);
        gridFloor2(c, pl, W, pp.tri ? null : (x, y) => nv(Math.max(...st.Q[y][x])));
        if (pp.tri) for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) { const ch = W.cell(x, y); if ('#GPC'.includes(ch)) continue; const cx = pl.sx(x), cy = pl.sy(y), hx = Math.abs(pl.sx(x + 0.5) - cx) - 1, hy = Math.abs(pl.sy(y + 0.5) - cy) - 1; const cn = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]; [[0, 1], [1, 2], [2, 3], [3, 0]].forEach(([i, j], a) => { c.fillStyle = rgbCss(DIVR(nv(st.Q[y][x][a])), 0.85); c.beginPath(); c.moveTo(cx, cy); c.lineTo(cx + cn[i][0], cy + cn[i][1]); c.lineTo(cx + cn[j][0], cy + cn[j][1]); c.closePath(); c.fill(); }); }
        for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) { if ('#GPC'.includes(W.cell(x, y))) continue; const q = st.Q[y][x]; if (q.every((v) => v === 0)) continue; const a = argmax(q), d = ACTS[a]; pl.arrow(c, x - d[0] * 0.22, y - d[1] * 0.22, x + d[0] * 0.25, y + d[1] * 0.25, themeCols().ink, 1.6, 7); }
        const T = themeCols(); if (st.prev && st.prev.length > 1) pl.line(c, st.prev, rgba(T.ink3, 0.6), 2, [4, 3]); pl.line(c, st.path, T.pop, 2.6); pl.dot(c, st.x, st.y, 7, T.pop, T.ink, 2);
      },
    },
  }),
  d3(V, st, p) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, W = st.W, q = gw3(W), { lo, hi } = qRange(st), T = themeCols(); gridFloor3(V, g, W, q);
    for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) {
      const ch = W.cell(x, y); if ('#GPC'.includes(ch)) continue; const Qs = st.Q[y][x], v = Math.max(...Qs), t = hi > lo ? (v - lo) / (hi - lo) : 0.5, h = 0.05 + 1.6 * t * q.s * 2;
      V.box(g, [q.X(x), q.Y(y), h / 2], [q.s * 0.6, q.s * 0.6, h], hexN(rgbHex(DIVR(t))), { opacity: 0.9, pick: 'c:' + x + ',' + y });
      if (Qs.some((u) => u !== 0)) { const d = ACTS[argmax(Qs)]; V.arrow(g, [q.X(x) - d[0] * 0.22 * q.s, q.Y(y) - d[1] * 0.22 * q.s, h + 0.04], [q.X(x) + d[0] * 0.3 * q.s, q.Y(y) + d[1] * 0.3 * q.s, h + 0.04], inkHex(), 0.012 * q.s / 0.6); }
    }
    const hz = (x, y) => { if ('#GPC'.includes(st.W.cell(x, y))) return 0.15; const v = Math.max(...st.Q[y][x]), t = hi > lo ? (v - lo) / (hi - lo) : 0.5; return 0.05 + 3.2 * t * q.s + 0.12; };
    if (st.path.length > 1) V.curve(g, st.path.map(([x, y]) => [q.X(x), q.Y(y), hz(x, y)]), hexN(T.pop), { r: 0.018 });
    V.ball(g, [q.X(st.x), q.Y(st.y), hz(st.x, st.y) + 0.05], 0.09 * q.s / 0.6, hexN(T.pop));
  },
  hover3: (st, p, id) => { if (!id || !id.startsWith('c:')) return ''; const [x, y] = id.slice(2).split(',').map(Number), qq = st.Q[y][x]; return `cell (${x + 1}, ${y + 1}) · Q: ${ACTS.map((m, a) => `${m[2]} ${fmtN(qq[a], 3)}`).join('  ')}`; },
  legend: () => swatches([[rgbCss(DIVR(0.05)), 'low value'], [rgbCss(DIVR(0.95)), 'high value'], [themeCols().pop, 'the agent']]) + '<span>arrows: greedy move</span>',
  hint: 'Press Play to walk · click cells in the 2-D map to edit the world · hover a column · drag the 3-D view to turn it',
  tiles(st, p) {
    const gw = greedyWalk(st.W, st.Q, 4 * st.W.w * st.W.h + 20), V0 = st.opt ? st.opt.V[st.W.start[1]][st.W.start[0]] : NaN, l50 = st.ret.slice(-50);
    return [{ l: 'Episode', v: `${st.ep} / ${p.episodes}`, s: `step ${st.n} of this episode` }, { l: 'Last episode', v: st.ret.length ? fmtN(st.ret[st.ret.length - 1], 4) : '–', s: st.len.length ? `${st.len[st.len.length - 1]} moves, exploring` : '' }, { l: 'Average of the last 50', v: l50.length ? fmtN(mean(l50), 4) : '–', s: 'reward per episode while exploring' }, { l: 'Greedy path', v: gw.ok ? fmtN(gw.G, 4) : 'no goal', s: gw.ok ? `${gw.path.length - 1} moves if it stopped exploring` : 'the greedy policy does not reach the goal yet' }, { l: 'Best possible', v: Number.isFinite(V0) ? fmtN(V0, 4) : '–', s: 'value iteration with the true rules' }];
  },
  charts(st, p) {
    const k = Math.max(1, Math.round(p.episodes / 40));
    return { c1: { title: `Reward per episode, all three algorithms (moving average of ${k})`, series: st.cmp.map((c, i) => ({ name: QALG[i][1].split(' (')[0], color: SC(i), data: thin(movAvg(c.ret, k).map((v, e) => [e + 1, v])), w: c.alg === p.alg ? 2.6 : 1.3, dash: c.alg === p.alg ? null : '5 4' })), xlab: 'episode', ylab: 'sum of rewards', vlines: [{ x: st.ep, color: themeCols().pop }] },
      c2: { title: 'Moves per episode (this run)', series: [{ name: 'moves', color: SC(0), data: thin(st.len.map((v, e) => [e + 1, v])) }], xlab: 'episode', ylab: 'moves', y0: 0 } };
  },
  notes(st, p) {
    const m = st.cmp.map((c) => mean(c.ret.slice(-Math.ceil(p.episodes / 5)))), gw = greedyWalk(st.W, st.Q, 4 * st.W.w * st.W.h + 20);
    return `<p>Over the last fifth of the episodes, while still exploring with ε = ${p.eps}: Q-learning averages <b>${fmtN(m[0], 3)}</b>, SARSA <b>${fmtN(m[1], 3)}</b>, Expected SARSA <b>${fmtN(m[2], 3)}</b> per episode.</p><p>${pb('grid').rows.some((r) => r.includes('C')) ? 'On the cliff, Q-learning’s greedy path runs right along the edge (the shortest), but its random moves sometimes drop it off, so it earns less while exploring. SARSA learns that exploration is part of life and keeps a row away.' : 'Both methods converge to the same greedy path when exploration is small.'} The greedy path now ${gw.ok ? `reaches the goal in ${gw.path.length - 1} moves` : 'does not reach the goal yet'}.</p>`;
  },
  theory(st, p) {
    const L = st.last, W = st.W, sQ = st.Q[W.start[1]][W.start[0]], V0 = st.opt ? st.opt.V[W.start[1]][W.start[0]] : NaN;
    return {
      def: 'After move a in cell s, reward R and next cell s′: Q(s, a) ← Q(s, a) + α[target − Q(s, a)]. Q-learning: target = R + γ max<sub>a′</sub> Q(s′, a′). SARSA: target = R + γ Q(s′, a′) for the move a′ actually chosen next (ε-greedy). Expected SARSA: target = R + γ Σ<sub>a′</sub> π(a′|s′) Q(s′, a′). At the end of an episode the target is just R. With every cell–move pair tried infinitely often and α shrinking, Q-learning converges to the optimal Q* (Watkins and Dayan, 1992).',
      ax: [
        ['The update', 'new Q = old Q + α (target − old Q)', L ? `${fmtN(L.old, 5)} + ${p.alpha} × (${fmtN(L.tg, 5)} − ${fmtN(L.old, 5)}) = ${fmtN(L.nw, 5)}` : 'after the first move', L ? Math.abs(L.old + p.alpha * (L.tg - L.old) - L.nw) < 1e-9 : 'after the first move'],
        ['Towards the optimum', 'max Q at the start approaches the best possible value', `${fmtN(Math.max(...sQ), 4)} vs ${fmtN(V0, 4)}`, Number.isFinite(V0) ? (Math.abs(Math.max(...sQ) - V0) < 0.5 + 0.02 * Math.abs(V0) ? true : 'not yet') : '–'],
      ],
      der: L ? [
        { h: `1 · Move ${ACTS[L.a][2]} from cell (${L.x + 1}, ${L.y + 1})`, li: [`landed in (${L.nx + 1}, ${L.ny + 1}) with reward ${fmtN(L.R, 4)}${L.term ? ' (episode over)' : ''}`] },
        { h: '2 · The target', li: [L.term ? `the episode ended: target = R = ${fmtN(L.R, 4)}` : p.alg === 'q' ? `R + γ max Q(s′) = ${fmtN(L.R, 4)} + ${p.gamma} × ${fmtN((L.tg - L.R) / (p.gamma || 1), 4)} = ${fmtN(L.tg, 4)}` : p.alg === 'sarsa' ? `next move ${ACTS[L.a2][2]}: R + γ Q(s′, a′) = ${fmtN(L.tg, 4)}` : `R + γ × (expected Q under ε-greedy) = ${fmtN(L.tg, 4)}`] },
        { h: '3 · The update', li: [`Q ← ${fmtN(L.old, 4)} + ${p.alpha} × (${fmtN(L.tg, 4)} − ${fmtN(L.old, 4)}) = ${fmtN(L.nw, 4)}`] },
      ] : [{ h: 'Press Step', li: ['each step is one move of the agent'] }],
      ex: [['Small worlds you can tabulate: games, routing, inventory', 'Learning from experience without a model of the rules', 'The basis of deep Q-networks (Mnih and others, 2015)'], ['Large or continuous state spaces (needs function approximation)', 'Slow when rewards are rare', 'Q-learning plus approximation plus off-policy data can diverge']],
    };
  },
  status: (st, p) => `episode ${st.ep} of ${p.episodes}, move ${st.n}`,
  statement: (p) => `${QALG.find((q) => q[0] === p.alg)[1].split(' (')[0]}, ε = ${p.eps}, α = ${p.alpha}, γ = ${p.gamma}`,
});
function qRange(st) { let lo = Infinity, hi = -Infinity; for (let y = 0; y < st.W.h; y++) for (let x = 0; x < st.W.w; x++) { if ('#GPC'.includes(st.W.cell(x, y))) continue; const v = Math.max(...st.Q[y][x]); lo = Math.min(lo, v); hi = Math.max(hi, v); } if (!Number.isFinite(lo)) { lo = 0; hi = 1; } return { lo, hi }; }

/* ---------- policy gradient (REINFORCE) ---------- */
function pgPi(st, x, y) { return softmaxA(st.feat === 'blind' ? st.th[0] : st.th[y * st.W.w + x]); }
function pgJ(st, p) { const V = polEval(st.W, (x, y) => pgPi(st, x, y), p.gamma); return V ? V[st.W.start[1]][st.W.start[0]] : -Infinity; }
scene({
  id: 'pgrad', fam: 'rl', name: 'Policy gradient (REINFORCE)', title: 'Policy gradient: make the moves of good episodes more likely',
  blurb: 'Instead of learning values, learn the policy itself: each cell has preferences θ for its four moves, turned into probabilities by a softmax. Play a whole episode, then push up the probability of every move in proportion to the return that followed it (<b>REINFORCE</b>, Williams, 1992); subtracting a <b>baseline</b> (the usual return) cuts the noise without biasing the direction. A policy gradient can learn a <b>random</b> policy when that is best: in the short corridor the agent cannot tell its cells apart, and one cell reverses every move, so the best it can do is go right with probability about 0.59 (Sutton and Barto, Example 13.1). Value methods with ε-greedy cannot find that.',
  kind: 'grid', dex: { grid: 'corridor' },
  params: [
    { k: 'feat', l: 'What the agent sees', t: 'sel', o: [['blind', 'nothing: one set of preferences for every cell'], ['table', 'its cell: preferences per cell']], def: 'blind' },
    { k: 'alpha', l: 'Step size α', t: 'num', min: 0.0005, max: 0.5, log: true, def: 0.005 },
    { k: 'base', l: 'Subtract a baseline', t: 'bool', def: true },
    { k: 'gamma', l: 'Discount γ', t: 'num', min: 0.5, max: 1, step: 0.01, def: 1 },
    { k: 'episodes', l: 'Episodes', t: 'int', min: 20, max: 5000, def: 1000 },
    { k: 'maxLen', l: 'Longest episode', t: 'int', min: 20, max: 1000, def: 200 },
    { k: 'seed', l: 'Random run', t: 'int', min: 1, max: 99, def: 1 },
  ],
  anim: 'step', rate: 8,
  init(p) {
    const W = gridParse(pb('grid')), n = p.feat === 'blind' ? 1 : W.w * W.h, st = { id: ++MKID, W, feat: p.feat, th: range(n).map(() => [0, 0, 0, 0]), bl: vzeros(n), r: makeRng(p.seed), ep: 0, ret: [], Js: [], path: [], last: null };
    st.Js.push([0, pgJ(st, p)]);
    try { st.opt = valueIter(W, Math.min(p.gamma, 0.9999)); } catch (e) { st.opt = null; }
    if (p.feat === 'blind' && W.h === 1) { st.curve = []; for (let i = 1; i < 50; i++) { const pr = i / 50, V = polEval(W, () => [0, pr, 0, 1 - pr], p.gamma); st.curve.push([pr, V ? V[W.start[1]][W.start[0]] : NaN]); } st.best = st.curve.filter((c) => Number.isFinite(c[1])).reduce((a, c) => (c[1] > a[1] ? c : a), [0, -Infinity]); }
    return st;
  },
  step(st, p) {
    if (st.ep >= p.episodes) return false;
    const W = st.W, r = st.r, traj = []; let [x, y] = W.start;
    for (let n = 0; n < p.maxLen; n++) { const pi = pgPi(st, x, y); let u = r(), a = 0; while (a < 3 && u > pi[a]) { u -= pi[a]; a++; } const [nx, ny, R, t] = gridMove(W, x, y, a, r); traj.push({ x, y, a, R, pi }); x = nx; y = ny; if (t) break; }
    let G = 0; const Gs = new Array(traj.length); for (let t = traj.length - 1; t >= 0; t--) { G = traj[t].R + p.gamma * G; Gs[t] = G; }
    const first = traj.length ? { s: [traj[0].x, traj[0].y], a: traj[0].a, G: Gs[0], b: 0, pi: traj[0].pi.slice(), th0: null } : null;
    traj.forEach((s, t) => { const k = st.feat === 'blind' ? 0 : s.y * W.w + s.x, b = p.base ? st.bl[k] : 0, d = Gs[t] - b, g = p.gamma ** t; if (t === 0 && first) { first.b = b; first.th0 = st.th[k].slice(); } const pi = softmaxA(st.th[k]); for (let a = 0; a < 4; a++) st.th[k][a] += p.alpha * g * d * ((a === s.a ? 1 : 0) - pi[a]); if (p.base) st.bl[k] += 0.05 * (Gs[t] - st.bl[k]); if (t === 0 && first) first.th1 = st.th[k].slice(); });
    st.ret.push(Gs.length ? Gs[0] : 0); st.path = traj.map((s) => [s.x, s.y]).concat([[x, y]]); st.last = first; st.ep++;
    if (st.ep % 10 === 0 || st.ep === p.episodes || st.ep < 10) st.Js.push([st.ep, pgJ(st, p)]);
    st.k = st.ep; st.id = ++MKID; if (st.ep >= p.episodes) return false;
  },
  ax3: () => null, cam: () => gridCam(gridParse(pb('grid'))), camKey: () => { const P = pb('grid'); return 'g' + P.rows.length + 'x' + P.rows[0].length; },
  layout: () => ({
    panes: ['3d', 'map'], cls: 'c2', caps: { v3: 'Every cell’s policy: arrow length = probability of that move (orange = the likeliest); the line is the last episode', map: 'Arrow length = probability of each move; dashed: the last episode. Click a cell to change it' },
    map: {
      dom: gridDom, equal: true, labels: ['', ''], axes: false, click: gridClick,
      read: (st, pp, x, y) => { const gx = Math.round(x), gy = Math.round(y), c = st.W.cell(gx, gy); if (c === '#' || c === undefined) return ''; const pi = pgPi(st, gx, gy); return `cell (${gx + 1}, ${gy + 1})${GRIDK[c] ? ' · ' + GRIDK[c] : ''} · π: ${ACTS.map((m, a) => `${m[2]} ${f2(pi[a])}`).join('  ')}`; },
      draw(c, pl, st) {
        const W = st.W, T = themeCols(); gridFloor2(c, pl, W, null);
        if (st.path.length > 1) pl.line(c, st.path.map(([x, y], i) => [x + 0.08 * Math.sin(i * 1.7), y + 0.08 * Math.cos(i * 1.3)]), rgba(T.ink3, 0.7), 1.6, [4, 3]);
        for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) { if ('#GPC'.includes(W.cell(x, y))) continue; const pi = pgPi(st, x, y), am = argmax(pi); pi.forEach((v, a) => { if (v < 0.02) return; const d = ACTS[a]; pl.arrow(c, x, y, x + d[0] * 0.46 * v, y + d[1] * 0.46 * v, a === am ? T.pop : T.ink, 1.4 + 2 * v, 6); }); }
      },
    },
  }),
  d3(V, st) {
    if (!V.setKey(mkey(st) + isDark())) return;
    const g = V.stat, W = st.W, q = gw3(W), T = themeCols(); gridFloor3(V, g, W, q);
    for (let y = 0; y < W.h; y++) for (let x = 0; x < W.w; x++) {
      if ('#GPC'.includes(W.cell(x, y))) continue; const pi = pgPi(st, x, y), am = argmax(pi), z = 0.12;
      pi.forEach((v, a) => { if (v < 0.01) return; const d = ACTS[a]; V.arrow(g, [q.X(x), q.Y(y), z], [q.X(x) + d[0] * 0.48 * q.s * v, q.Y(y) + d[1] * 0.48 * q.s * v, z], a === am ? hexN(T.pop) : inkHex(), 0.016 + 0.03 * v * q.s, { pick: 'c:' + x + ',' + y }); });
      V.box(g, [q.X(x), q.Y(y), z / 2], [0.06, 0.06, z], inkHex(), { opacity: 0.4 });
    }
    if (st.path.length > 1) V.curve(g, st.path.map(([x, y], i) => [q.X(x) + 0.12 * q.s * Math.sin(i * 1.7), q.Y(y) + 0.12 * q.s * Math.cos(i * 1.3), 0.3 + 0.004 * i]), hexN(ink3()), { r: 0.01, opacity: 0.8 });
    if (st.feat === 'blind') { const pi = pgPi(st, 0, 0); V.label(g, `π = ${ACTS.map((m, a) => `${m[2]} ${f2(pi[a])}`).join(' ')}`, [0, q.Y(W.h - 1) + 0.7 * q.s + 0.3, 0.4], T.pop, { ui: true, size: 1.3 }); }
  },
  hover3: (st, p, id) => { if (!id || !id.startsWith('c:')) return ''; const [x, y] = id.slice(2).split(',').map(Number), pi = pgPi(st, x, y); return `cell (${x + 1}, ${y + 1}) · π: ${ACTS.map((m, a) => `${m[2]} ${f2(pi[a])}`).join('  ')}`; },
  legend: () => lineSw(themeCols().pop, 'likeliest move') + lineSw(inkC(), 'other moves') + lineSw(ink3(), 'last episode', true),
  hint: 'Press Play: one step is one whole episode · click cells in the 2-D map to edit the world · drag the 3-D view to turn it',
  tiles(st, p) {
    const J = st.Js[st.Js.length - 1][1], V0 = st.opt ? st.opt.V[st.W.start[1]][st.W.start[0]] : NaN, pi = pgPi(st, st.W.start[0], st.W.start[1]), l = st.ret.slice(-50);
    return [{ l: 'Episode', v: `${st.ep} / ${p.episodes}`, s: st.path.length ? `last one took ${st.path.length - 1} moves` : '' }, { l: 'Average return (last 50)', v: l.length ? fmtN(mean(l), 4) : '–', s: 'sampled episodes' }, { l: 'Exact value of this policy', v: Number.isFinite(J) ? fmtN(J, 4) : 'never ends', s: 'solving the Bellman equations for the start cell' }, st.best ? { l: 'Best blind policy', v: fmtN(st.best[1], 4), s: `go right with probability ${f2(st.best[0])}` } : { l: 'Best possible', v: Number.isFinite(V0) ? fmtN(V0, 4) : '–', s: 'value iteration (sees every cell)' }, { l: 'Policy at the start', v: ACTS.map((m, a) => `${m[2]}${f2(pi[a])}`).join(' '), s: 'probability of each move' }];
  },
  charts(st, p) {
    const k = Math.max(1, Math.round(p.episodes / 50)), c1 = { title: 'Return per episode and the exact value of the policy', series: [{ name: `sampled return (moving average of ${k})`, color: SC(0), data: thin(movAvg(st.ret, k).map((v, e) => [e + 1, v])) }, { name: 'exact value J(π)', color: SC(2), data: st.Js.filter((j) => Number.isFinite(j[1])), w: 2.4 }], xlab: 'episode', ylab: 'return' };
    if (st.curve) { const pi = pgPi(st, 0, 0), pr = pi[1] / Math.max(1e-9, pi[1] + pi[3]); return { c1, c2: { title: 'Value of the start if the agent only goes left or right', series: [{ name: 'J(p)', color: SC(0), data: st.curve, w: 2.2 }], xlab: 'probability of going right, p', ylab: 'value of the start', vlines: [{ x: st.best[0], color: SC(2) }, { x: pr, color: themeCols().pop }], x0: 0, x1: 1 } }; }
    return { c1, c2: { title: 'Gap to the best possible value', series: [{ name: 'V*(start) − J(π)', color: SC(3), data: st.Js.filter((j) => Number.isFinite(j[1]) && st.opt).map(([e, J]) => [e, Math.max(1e-6, st.opt.V[st.W.start[1]][st.W.start[0]] - J)]) }], xlab: 'episode', ylab: 'gap', ylog: true } };
  },
  notes(st, p) { const pi = pgPi(st, st.W.start[0], st.W.start[1]); return `<p>${st.curve ? `The agent goes right with probability <b>${f2(pi[1] / Math.max(1e-9, pi[1] + pi[3]))}</b> (of its left-or-right moves); the best possible for an agent that cannot see is ${f2(st.best[0])}, worth ${fmtN(st.best[1], 4)}. Any deterministic policy never reaches the goal: always right gets stuck at the reversed cell, always left never leaves the start.` : 'Each cell learns its own preferences, so the policy can become deterministic: the arrows sharpen toward one move per cell.'}</p><p>${p.base ? 'The baseline (a running average of the returns) is subtracted from each return, which keeps the direction of the gradient but makes the steps far less noisy.' : 'Without a baseline every return is negative here, so every move taken is pushed down; the good moves only win because they are pushed down less. Expect noisy learning.'}</p>`; },
  theory(st, p) {
    const L = st.last, J = st.Js[st.Js.length - 1][1], V0 = st.opt ? st.opt.V[st.W.start[1]][st.W.start[0]] : NaN, pi = pgPi(st, st.W.start[0], st.W.start[1]);
    return {
      def: 'Policy π(a|s) = e<sup>θ(s,a)</sup> / Σ<sub>b</sub> e<sup>θ(s,b)</sup>. Goal: maximise J(θ) = expected return from the start. Policy gradient theorem: ∇J ∝ E[G<sub>t</sub> ∇ log π(A<sub>t</sub>|S<sub>t</sub>)]. REINFORCE: after each episode, for every step t, θ ← θ + α γ<sup>t</sup> (G<sub>t</sub> − b(S<sub>t</sub>)) ∇ log π(A<sub>t</sub>|S<sub>t</sub>), where ∂ log π(a|s) / ∂θ(s, b) = 1[a = b] − π(b|s). Any baseline b(s) that does not depend on the action leaves the expected step unchanged.',
      ax: [
        ['Probabilities', 'π(·|s) sums to 1', pi.map(f3).join(' + '), Math.abs(sum(pi) - 1) < 1e-12],
        ['Softmax gradient', 'Σ_b ∂ log π(a|s)/∂θ(s,b) = 0, so the preferences’ total never changes', st.th[0].map(f3).join(' + ') + ' = ' + fmtN(sum(st.th[0]), 3), Math.abs(sum(st.th[0])) < 1e-9],
        ['Bounded by the optimum', 'J(π) ≤ V*(start)', `${fmtN(J, 4)} ≤ ${fmtN(V0, 4)}`, Number.isFinite(V0) && Number.isFinite(J) ? J <= V0 + 1e-6 : '–'],
      ],
      der: L ? [
        { h: '1 · The last episode', li: [`${st.path.length - 1} moves, return G₀ = ${fmtN(L.G, 4)}`, `first move ${ACTS[L.a][2]} with probability ${f3(L.pi[L.a])}`] },
        { h: '2 · Its update at the first step', li: [`baseline b = ${fmtN(L.b, 4)}, so G₀ − b = ${fmtN(L.G - L.b, 4)}`, `θ(start) ← (${L.th0.map(f3).join(', ')}) + ${p.alpha} × ${fmtN(L.G - L.b, 3)} × (1[a = b] − π(b))`, `= (${L.th1.map(f3).join(', ')})${st.feat === 'blind' ? ' (later steps of the episode change it further, since every cell shares θ)' : ''}`] },
      ] : [{ h: 'Press Step', li: ['one step plays one whole episode, then updates the policy'] }],
      ex: [['Policies that must be random (hidden state, games against opponents)', 'Continuous actions (robot control)', 'The base of actor–critic methods, PPO and the fine-tuning of language models from feedback'], ['High variance: many episodes needed', 'Learns only after whole episodes', 'Can settle on a local optimum']],
    };
  },
  status: (st, p) => `episode ${st.ep} of ${p.episodes}`,
  statement: (p) => `REINFORCE${p.base ? ' with a baseline' : ''}, ${p.feat === 'blind' ? 'one shared policy' : 'a policy per cell'}, α = ${p.alpha}`,
});

addCases(
  { id: 'band-greedy', sid: 'bandit', pb: { arms: 'ten' }, p: { strat: 'greedy', q0: 0, T: 1000, runs: 100 }, play: true, speed: 60, xp: true, title: 'Greedy gets stuck', note: 'Ten arms, and the player always pulls the arm with the best average so far. It soon locks onto whichever arm paid well early and never learns about the others: the solid estimates of most arms stay at zero. In the charts (100 runs) greedy ends up on the best arm in fewer than half of the runs.' },
  { id: 'band-eps', sid: 'bandit', pb: { arms: 'ten' }, p: { strat: 'eps', eps: 0.1, T: 1000, runs: 100 }, play: true, speed: 60, xp: true, title: 'A little exploration pays', note: 'With probability 0.1 the player pulls a random arm. Every estimate improves, the best arm is found, and in the long run the average reward beats greedy, at the price of 10 per cent wasted pulls forever.' },
  { id: 'band-ucb', sid: 'bandit', pb: { arms: 'ten' }, p: { strat: 'ucb', c: 2, T: 1000, runs: 100 }, play: true, speed: 60, title: 'UCB: optimism in the face of uncertainty', note: 'Each arm gets a bonus (orange) that shrinks as it is pulled. Arms that are clearly worse are dropped quickly; close calls keep getting tried.' },
  { id: 'band-ts', sid: 'bandit', pb: { arms: 'ads' }, p: { strat: 'ts', T: 3000, runs: 60 }, play: true, speed: 75, xp: true, title: 'Thompson sampling picks an advert', note: 'Five adverts with click rates between 3 and 6.5 per cent. Each pull, Thompson sampling draws a plausible click rate for each advert from its posterior (the curves) and shows the best draw. The posteriors narrow, and the video advert takes over.' },
  { id: 'band-optimist', sid: 'bandit', pb: { arms: 'ten' }, p: { strat: 'greedy', q0: 5, alpha: '0.1', T: 1000, runs: 100 }, end: true, title: 'Optimistic start: greed that explores', note: 'Every estimate starts at 5, far above any real mean. Each arm disappoints when pulled, so a greedy player tries them all before settling: optimism alone drives the exploration (Sutton and Barto, section 2.6).' },
  { id: 'ql-cliff', sid: 'qlearn', pb: { grid: 'cliff' }, p: { alg: 'q', eps: 0.1, alpha: 0.5, gamma: 1, episodes: 500 }, play: true, speed: 80, xp: true, title: 'Q-learning on the cliff', note: 'Start bottom left, goal bottom right, cliff in between: −1 a step, −100 for falling. Q-learning learns the values of the shortest path along the edge (the arrows), but while exploring it sometimes steps off, so its reward per episode stays below SARSA’s in the chart.' },
  { id: 'ql-sarsa', sid: 'qlearn', pb: { grid: 'cliff' }, p: { alg: 'sarsa', eps: 0.1, alpha: 0.5, gamma: 1, episodes: 500 }, end: true, xp: true, title: 'SARSA keeps away from the edge', note: 'SARSA learns the values of the policy it actually follows, exploration included. A random step next to the cliff is costly, so its greedy path goes up and around: longer, but safer while exploring.' },
  { id: 'ql-maze', sid: 'qlearn', pb: { grid: 'maze' }, p: { alg: 'q', eps: 0.1, alpha: 0.5, gamma: 0.95, episodes: 300 }, play: true, speed: 85, title: 'Learning a maze', note: 'Values spread backward from the goal one cell per visit: watch the bright columns creep from the goal toward the start, and the arrows line up into a path.' },
  { id: 'ql-windy', sid: 'qlearn', pb: { grid: 'windy' }, p: { alg: 'sarsa', eps: 0.1, alpha: 0.5, gamma: 1, episodes: 200 }, end: true, title: 'A windy grid', note: 'A wind blows the agent upward in the middle columns. SARSA learns to aim low and let the wind carry it to the goal (Sutton and Barto, Example 6.5).' },
  { id: 'ql-pits', sid: 'qlearn', pb: { grid: 'pits' }, p: { alg: 'q', eps: 0.1, alpha: 0.2, gamma: 0.95, episodes: 800 }, end: true, title: 'Slippery floor, pits and a goal', note: 'One move in five slips sideways. The learned path keeps a cell away from the pits where it can, because a slip there would be costly.' },
  { id: 'pg-corridor', sid: 'pgrad', pb: { grid: 'corridor' }, p: { feat: 'blind', alpha: 0.005, base: true, episodes: 2000 }, play: true, speed: 70, xp: true, title: 'The short corridor: the best policy is random', note: 'The agent cannot tell its cells apart, and the second cell reverses every move. Always going right gets stuck; always going left never starts. REINFORCE climbs the curve in the right-hand chart toward the best random policy (right 59 per cent of the time, worth −11.6), while the probabilities of the useless up and down moves fade away.' },
  { id: 'pg-table', sid: 'pgrad', pb: { grid: 'corridor' }, p: { feat: 'table', alpha: 0.05, base: true, episodes: 600 }, end: true, title: 'Seeing the cells: a deterministic policy', note: 'Give the agent its cell and each cell learns its own preferences: right at the start, left in the reversed cell (which moves it right), right after that. The value climbs toward −3, the shortest path.' },
  { id: 'pg-maze', sid: 'pgrad', pb: { grid: 'maze' }, p: { feat: 'table', alpha: 0.05, base: true, gamma: 0.98, episodes: 1500 }, end: true, title: 'REINFORCE in a maze', note: 'Each episode makes the moves of the path just taken more likely in proportion to how well the episode went. Long, wandering episodes early on; the arrows slowly sharpen into a route.' },
);
