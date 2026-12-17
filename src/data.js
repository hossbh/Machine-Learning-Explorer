/* =====================================================================
   Data: the example data sets of each kind, the store (edits are kept
   as "My data" in this browser) and the editors of Fig. 2
   ===================================================================== */
const KINDS = {
  pts: { name: 'Points in the plane', what: 'points (x₁, x₂) with a class' },
  xy: { name: 'Pairs (x, y)', what: 'one input and one output' },
  tab: { name: 'Data table', what: 'rows of numeric features and a target' },
  img: { name: 'Image', what: 'a 16 × 16 grey-scale picture' },
  grid: { name: 'Grid world', what: 'walls, a cliff, pits, a start and a goal' },
  arms: { name: 'Bandit arms', what: 'slot machines and their mean payoffs' },
};
const CLN = ['A', 'B', 'C', 'D', 'E'];
const ptsEx = (id, name, note, kind, o, cls) => ({ id, name, note, d: () => ({ name, cls: cls || CLN.slice(0, Math.max(2, Math.max(...genPts(kind, o).map((p) => p[2])) + 1)), P: genPts(kind, o) }) });
const xyEx = (id, name, note, kind, o) => ({ id, name, note, d: () => Object.assign({ name }, genXY(kind, o)) });
const tabEx = (id, name, note, kind, o) => ({ id, name, note, d: () => Object.assign({ name }, genTab(kind, o)) });
const EX = {
  pts: [
    ptsEx('moons', 'Two moons', 'Two interleaving half circles: no straight line separates them.', 'moons', { n: 160, noise: 0.13, seed: 7 }),
    ptsEx('moons-noisy', 'Two noisy moons', 'The same two half circles with three times the noise: the classes now overlap, so no boundary gets every point right.', 'moons', { n: 220, noise: 0.35, seed: 7 }),
    ptsEx('blobs3', 'Three blobs', 'Three round clouds of points, one per class.', 'blobs', { n: 150, noise: 0.15, seed: 4, k: 3 }),
    ptsEx('linear', 'Two separable clouds', 'Two clouds that a straight line separates with a margin to spare.', 'linear', { n: 80, seed: 3 }),
    ptsEx('overlap', 'Two overlapping clouds', 'Two elongated clouds that overlap: no rule can be right everywhere.', 'overlap', { n: 180, noise: 0.05, seed: 5 }),
    ptsEx('circles', 'Circle in a ring', 'One class inside a ring of the other: a curved boundary is needed.', 'circles', { n: 160, noise: 0.08, seed: 2 }),
    ptsEx('xor', 'XOR', 'Opposite corners share a class: the problem that stopped the single-layer perceptron.', 'xor', { n: 160, noise: 0.15, seed: 6 }),
    ptsEx('spirals', 'Two spirals', 'Two interleaved spirals: hard for every model.', 'spirals', { n: 200, noise: 0.1, seed: 8 }),
    ptsEx('screen', 'Screening test', 'Two blood markers in 160 patients, 30 per cent of them ill. Class B (ill) is the positive class.', 'screen', { n: 160, noise: 0.1, seed: 12 }, ['healthy', 'ill']),
    ptsEx('aniso', 'Stretched blobs', 'Three elongated, tilted clusters: round-cluster methods struggle.', 'aniso', { n: 150, seed: 170 }),
    ptsEx('density', 'Uneven densities', 'A tight cluster, a loose one, a middling one and scattered noise (class D).', 'density', { n: 200, seed: 9 }, ['tight', 'loose', 'middle', 'noise']),
    ptsEx('smile', 'Smiley face', 'A face, two eyes and a mouth: clusters of very different shapes.', 'smile', { seed: 3 }, ['face', 'left eye', 'right eye', 'mouth']),
    ptsEx('blobs4', 'Four blobs', 'Four clouds close together.', 'blobs', { n: 160, noise: 0.5, seed: 21, k: 4 }),
    ptsEx('outlier', 'Separable with an outlier', 'Two separable clouds plus one point of class B deep inside class A.', 'outlier', { n: 60, seed: 3 }),
  ],
  xy: [
    xyEx('sine', 'A noisy sine wave', 'Twenty points from y = sin 2πx plus noise (σ = 0.2): the classic test of overfitting.', 'sine', { n: 20, sd: 0.2, seed: 3 }),
    xyEx('linear', 'A straight line with noise', 'y = 0.5 + 1.6x plus noise.', 'linear', { n: 25, sd: 0.25, seed: 5 }),
    xyEx('outliers', 'A line with three outliers', 'A clean linear trend with three wild points: squared error lets them pull the line.', 'outliers', { n: 22, sd: 0.12, seed: 7 }),
    xyEx('quad', 'A parabola', 'y = 2(x − 0.5)² − 0.3 plus noise: a straight line underfits.', 'quad', { n: 30, sd: 0.08, seed: 2 }),
    xyEx('step', 'Steps', 'A function with two jumps: trees fit it easily, polynomials ring.', 'step', { n: 60, sd: 0.1, seed: 4 }),
    xyEx('hetero', 'Growing noise', 'A linear trend whose noise grows with x.', 'hetero', { n: 50, sd: 0.06, seed: 6 }),
    xyEx('heights', 'Parents and children', 'Mid-parent height against child height (cm), simulated in the spirit of Galton’s 1886 data: tall parents have children who are tall, but less so.', 'heights', { n: 60, seed: 11 }),
    xyEx('cubic', 'A cubic wiggle', 'y = 4(x − ½)³ − (x − ½) plus noise.', 'cubic', { n: 40, sd: 0.04, seed: 8 }),
  ],
  tab: [
    tabEx('houses', 'House prices', 'Sixty simulated houses: floor area (m²), rooms, age (years), distance to the centre (km), garden (0/1) and two pure-noise columns. The price really depends on the first five; rooms is strongly correlated with area.', 'houses', { n: 60, seed: 11 }),
    tabEx('body', 'Body measurements', 'Height, arm span, foot length and weight of sixty simulated adults (cm, cm, cm, kg): four measurements that mostly say one thing, size.', 'body', { n: 60, seed: 13 }),
    tabEx('cars', 'Cars and fuel economy', 'Engine size (L), power (hp), weight (kg), acceleration (s), doors, and fuel economy (mpg) of seventy simulated cars.', 'cars', { n: 70, seed: 17 }),
    tabEx('swiss', 'A Swiss roll', 'Points on a rolled-up sheet in three dimensions: a straight projection cannot unroll it.', 'swiss', { n: 300, seed: 19 }),
  ],
  img: [
    { id: 'three', name: 'A handwritten 3', note: 'A 16 × 16 digit three.', d: () => ({ name: 'A handwritten 3', px: imgDigit(3) }) },
    { id: 'house', name: 'A house', note: 'Straight edges in every direction: walls, a roof and a door.', d: () => ({ name: 'A house', px: imgDraw('house') }) },
    { id: 'ring', name: 'A ring', note: 'A circle: every edge direction at once.', d: () => ({ name: 'A ring', px: imgDraw('ring') }) },
    { id: 'stripes', name: 'Diagonal stripes', note: 'Stripes at 45°: one diagonal filter sees them, the others hardly.', d: () => ({ name: 'Diagonal stripes', px: imgDraw('stripes') }) },
    { id: 'check', name: 'A checkerboard', note: 'Squares of 4 × 4 pixels.', d: () => ({ name: 'A checkerboard', px: imgDraw('check') }) },
    { id: 'seven', name: 'A handwritten 7', note: 'A 16 × 16 digit seven.', d: () => ({ name: 'A handwritten 7', px: imgDigit(7) }) },
    { id: 'face', name: 'A face', note: 'Two eyes, a nose and a smile.', d: () => ({ name: 'A face', px: imgDraw('face') }) },
  ],
  grid: [
    { id: 'cliff', name: 'Cliff walking', note: 'Sutton and Barto’s cliff: −1 a step, −100 for falling off (and back to the start). The shortest path runs along the edge.', d: () => ({ name: 'Cliff walking', rows: ['............', '............', '............', 'SCCCCCCCCCCG'], rs: -1, rc: -100, rg: 0, rp: -10, slip: 0 }) },
    { id: 'maze', name: 'A small maze', note: 'Walls to go around; −1 a step until the goal.', d: () => ({ name: 'A small maze', rows: ['S..#....', '.#.#.##.', '.#...#..', '.####.#.', '......#G'], rs: -1, rc: -100, rg: 0, rp: -10, slip: 0 }) },
    { id: 'pits', name: 'Goal and pits', note: 'A goal worth +10 and two pits worth −10, with slippery moves (20 per cent of moves go sideways).', d: () => ({ name: 'Goal and pits', rows: ['....G', '.#.P.', '.....', 'S..P.'], rs: -0.1, rc: -100, rg: 10, rp: -10, slip: 0.2 }) },
    { id: 'windy', name: 'Windy grid world', note: 'Sutton and Barto’s windy grid: a wind of strength 0–2 pushes the agent up in the middle columns.', d: () => ({ name: 'Windy grid world', rows: ['..........', '..........', '..........', 'S......G..', '..........', '..........', '..........'], wind: [0, 0, 0, 1, 1, 1, 2, 2, 1, 0], rs: -1, rc: -100, rg: 0, rp: -10, slip: 0 }) },
    { id: 'corridor', name: 'Short corridor', note: 'Sutton and Barto’s short corridor (Example 13.1): start, a cell where every move goes the opposite way (R), one more cell and the goal; −1 a step. An agent that cannot tell the cells apart needs a random policy.', d: () => ({ name: 'Short corridor', rows: ['SR.G'], rs: -1, rc: -100, rg: -1, rp: -10, slip: 0 }) },
  ],
  arms: [
    { id: 'ten', name: 'The 10-armed testbed', note: 'Ten arms whose mean payoffs were drawn from a standard normal distribution, payoffs with unit noise (Sutton and Barto, chapter 2).', d: () => { const r = makeRng(31); return { name: 'The 10-armed testbed', type: 'gauss', arms: range(10).map((i) => ({ n: 'Arm ' + (i + 1), mu: +r.norm().toFixed(2), sd: 1 })) }; } },
    { id: 'ads', name: 'Click-through of five adverts', note: 'Five adverts with click rates between 3 and 6.5 per cent: each show is a coin toss, so telling them apart takes many shows.', d: () => ({ name: 'Click-through of five adverts', type: 'bern', arms: [['Banner', 0.04], ['Video', 0.065], ['Carousel', 0.05], ['Text', 0.03], ['Pop-up', 0.035]].map(([n, p]) => ({ n, mu: p, sd: 0 })) }) },
    { id: 'close', name: 'Two close arms', note: 'Two arms with means 1.0 and 1.2 and much noise (σ = 2): exploration has to be patient.', d: () => ({ name: 'Two close arms', type: 'gauss', arms: [{ n: 'A', mu: 1, sd: 2 }, { n: 'B', mu: 1.2, sd: 2 }] }) },
  ],
};
/* images */
function imgDigit(dg) { const r = makeRng(dg + 2); return digitImg(dg, r, { N: 16, amp: 0.2, noise: 0 }).map((v) => +v.toFixed(2)); }
function imgDraw(k) {
  const N = 16, px = new Array(N * N).fill(0), set = (x, y, v = 1) => { if (x >= 0 && x < N && y >= 0 && y < N) px[y * N + x] = Math.max(px[y * N + x], v); };
  if (k === 'house') { for (let x = 3; x <= 12; x++) { set(x, 7); set(x, 14); } for (let y = 7; y <= 14; y++) { set(3, y); set(12, y); } for (let i = 0; i <= 5; i++) { set(2 + i, 7 - i); set(13 - i, 7 - i); } set(7, 2); set(8, 2); for (let y = 10; y <= 14; y++) { set(6, y); set(9, y); } set(7, 10); set(8, 10); }
  if (k === 'ring') for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const d = Math.hypot(x - 7.5, y - 7.5); set(x, y, clamp(1 - Math.abs(d - 5) / 1.3, 0, 1)); }
  if (k === 'stripes') for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if ((x + y) % 6 < 2) set(x, y);
  if (k === 'check') for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if (((x >> 2) + (y >> 2)) % 2) set(x, y);
  if (k === 'face') { for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const d = Math.hypot(x - 7.5, y - 7.5); set(x, y, clamp(1 - Math.abs(d - 6.6) / 0.9, 0, 1)); } [[5, 5], [10, 5]].forEach(([a, b]) => { set(a, b); set(a + 1, b); set(a, b + 1); set(a + 1, b + 1); }); set(7, 8, 0.8); set(8, 8, 0.8); set(7, 9, 0.8); for (let x = 4; x <= 11; x++) set(x, Math.round(11 + 0.12 * (x - 7.5) ** 2 * -0.6 + 0.6), 1); }
  return px.map((v) => +v.toFixed(2));
}
/* clean up a data set after an edit or a load */
const FIX = {
  pts(d) {
    const P = (d.P || []).filter((p) => Array.isArray(p) && Number.isFinite(+p[0]) && Number.isFinite(+p[1])).map((p) => [+p[0], +p[1], Math.max(0, Math.round(+p[2] || 0))]);
    let cls = Array.isArray(d.cls) && d.cls.length ? d.cls.map(String) : CLN.slice(0, 2); const mc = P.length ? Math.max(...P.map((p) => p[2])) : 0;
    while (cls.length <= mc && cls.length < 6) cls.push(CLN[cls.length] || 'class ' + (cls.length + 1));
    cls = cls.slice(0, 6); P.forEach((p) => (p[2] = Math.min(p[2], cls.length - 1)));
    const dom = ptsDom(P), old = d.dom; const keep = old && old.length === 4 && P.every((p) => p[0] >= old[0] && p[0] <= old[1] && p[1] >= old[2] && p[1] <= old[3]);
    return { name: d.name || 'My points', cls, P, dom: keep ? old : dom };
  },
  xy(d) {
    const P = (d.P || []).filter((p) => Array.isArray(p) && Number.isFinite(+p[0]) && Number.isFinite(+p[1])).map((p) => [+p[0], +p[1]]);
    let f = typeof d.f === 'string' ? d.f : ''; if (f) { try { compileReal(f, ['x']); } catch (e) { f = ''; } }
    const xs = P.map((p) => p[0]), mn = xs.length ? Math.min(...xs) : 0, mx = xs.length ? Math.max(...xs) : 1, lo = Number.isFinite(d.lo) ? Math.min(d.lo, mn) : mn; let hi = Number.isFinite(d.hi) ? Math.max(d.hi, mx) : mx; if (!(hi > lo)) hi = lo + 1;
    return { name: d.name || 'My data', P, f, sd: Number.isFinite(d.sd) ? d.sd : 0.2, lo, hi };
  },
  tab(d) {
    const cols = (d.cols || []).map(String), p = cols.length;
    const X = (d.X || []).filter((r) => Array.isArray(r)).map((r) => range(p).map((j) => (Number.isFinite(+r[j]) ? +r[j] : 0)));
    const y = Array.isArray(d.y) && d.y.length === X.length ? d.y.map((v) => (Number.isFinite(+v) ? +v : 0)) : null;
    return { name: d.name || 'My table', cols, X, y, yn: d.yn || (y ? 'Target' : '') };
  },
  img(d) { const px = Array.isArray(d.px) ? d.px.slice(0, 256).map((v) => clamp(+v || 0, 0, 1)) : []; while (px.length < 256) px.push(0); return { name: d.name || 'My image', px }; },
  grid(d) {
    let rows = (d.rows || ['S...G']).map((r) => String(r).replace(/[^.#SGCPR]/g, '.')); const w = clamp(Math.max(...rows.map((r) => r.length)), 2, 14); rows = rows.slice(0, 10).map((r) => r.padEnd(w, '.').slice(0, w));
    let s = rows.join(''); if (!s.includes('S')) rows[rows.length - 1] = 'S' + rows[rows.length - 1].slice(1); s = rows.join(''); if (!s.includes('G')) rows[0] = rows[0].slice(0, w - 1) + 'G';
    const n = (v, df) => (Number.isFinite(+v) ? +v : df);
    return { name: d.name || 'My grid', rows, rs: n(d.rs, -1), rc: n(d.rc, -100), rg: n(d.rg, 0), rp: n(d.rp, -10), slip: clamp(n(d.slip, 0), 0, 0.8), wind: Array.isArray(d.wind) ? range(w).map((i) => Math.round(+d.wind[i] || 0)) : null };
  },
  arms(d) { const type = d.type === 'bern' ? 'bern' : 'gauss'; let arms = (d.arms || []).map((a, i) => ({ n: String(a.n || 'Arm ' + (i + 1)), mu: Number.isFinite(+a.mu) ? (type === 'bern' ? clamp(+a.mu, 0, 1) : +a.mu) : 0, sd: Number.isFinite(+a.sd) ? Math.max(0, +a.sd) : 1 })); if (arms.length < 2) arms = arms.concat([{ n: 'Arm 2', mu: 0.5, sd: 1 }]); return { name: d.name || 'My arms', type, arms: arms.slice(0, 12) }; },
};

/* ---------- the store ---------- */
const PB = { cur: {}, src: {}, rev: {} };
const MYKEY = (k) => 'mlx-my-' + k;
const exList = (kind) => EX[kind] || [];
function pbLoad(kind, id, data) {
  let d = null, src = id;
  if (data) { d = clone(data); src = 'link'; }
  else if (id === 'my') { try { d = JSON.parse(lsGet(MYKEY(kind)) || 'null'); } catch (e) { d = null; } }
  else { const e = exList(kind).find((x) => x.id === id); d = e ? e.d() : null; }
  if (!d) { const e = exList(kind)[0]; src = e ? e.id : 'my'; d = e ? e.d() : {}; }
  try { PB.cur[kind] = FIX[kind](d); } catch (err) { console.error(err); const e = exList(kind)[0]; PB.cur[kind] = FIX[kind](e.d()); src = e.id; }
  PB.src[kind] = src; PB.rev[kind] = (PB.rev[kind] || 0) + 1;
  return PB.cur[kind];
}
const pb = (kind) => PB.cur[kind] || pbLoad(kind, (exList(kind)[0] || {}).id);
const pbRev = (kinds) => kinds.map((k) => PB.rev[k] || 0).join('.');
const scKinds = (sc) => (sc ? (sc.kinds || (sc.kind ? [sc.kind] : [])) : []);
function pbTouch(kind, how = 'val') {
  PB.rev[kind] = (PB.rev[kind] || 0) + 1;
  if (PB.src[kind] !== 'my') { if (!pbTouch.told) { toast('Your edits are kept as “My data” in this browser'); pbTouch.told = true; } PB.src[kind] = 'my'; }
  lsSet(MYKEY(kind), JSON.stringify(PB.cur[kind]));
  pbApply(how);
}
function pbApply(how) {
  clearTimeout(pbApply.t);
  const go = () => { if (!CUR.sc) return; restart(PLAY && CUR.sc.anim ? true : false); buildSetup(); if (how === 'struct') edRender(); else edDerived(); updStatement(); saveHash(); };
  if (how === 'val') pbApply.t = setTimeout(go, 250); else go();
}
function pbUse(kind, id) { pbLoad(kind, id); if (CUR.sc && scKinds(CUR.sc).includes(kind)) { restart(false); buildSetup(); edRender(); updStatement(); saveHash(); } }

/* ---------- the editors (Fig. 2) ---------- */
const numS = (v) => (v === null || v === undefined || v === '' ? '' : String(+(+v).toPrecision(8)));
const inN = (path, v, o = {}) => `<input class="ei n${o.cls ? ' ' + o.cls : ''}" data-e="${path}" data-t="${o.t || 'n'}" value="${esc(numS(v))}" inputmode="decimal"${o.tip ? ` title="${esc(o.tip)}"` : ''} aria-label="${esc(o.al || path)}">`;
const inS = (path, v, o = {}) => `<input class="ei s${o.cls ? ' ' + o.cls : ''}" data-e="${path}" data-t="${o.t || 's'}" value="${esc(v ?? '')}" spellcheck="false" aria-label="${esc(o.al || path)}"${o.ph ? ` placeholder="${esc(o.ph)}"` : ''}>`;
const selE = (path, v, opts, t = 's', o = {}) => `<select class="ei sl${o.cls ? ' ' + o.cls : ''}" data-e="${path}" data-t="${t}" aria-label="${esc(o.al || path)}">${opts.map(([a, l]) => `<option value="${a}"${String(a) === String(v) ? ' selected' : ''}>${esc(l)}</option>`).join('')}</select>`;
const xb = (op, at, tip) => `<button class="xb" data-ed="${op}" ${at} title="${esc(tip)}" aria-label="${esc(tip)}">×</button>`;
const eb = (op, label, tip, at = '') => `<button class="btn sm" data-ed="${op}" ${at} title="${esc(tip || label)}">${label}</button>`;
let BRUSH = 0;
function edRender() {
  const box = $('edBox'); if (!box || !CUR.sc) return;
  const ks = scKinds(CUR.sc);
  if (!ks.length) { box.innerHTML = `<p class="hint">${CUR.sc.noData || 'This topic has no data set to edit: change its settings in the setup sheet, or type your own function there.'}</p>`; return; }
  box.innerHTML = ks.map((k) => `<div class="eds" data-kind="${k}">${edHead(k)}${ED[k](pb(k), CUR.sc)}</div>`).join('');
  edDerived();
  if (ks.includes('img')) imgEdDraw();
}
function edHead(kind) {
  const P = pb(kind), src = PB.src[kind], hasMy = !!lsGet(MYKEY(kind));
  const opts = exList(kind).map((e) => [e.id, e.name]).concat(hasMy || src === 'my' ? [['my', 'My data (saved in this browser)']] : []).concat(src === 'link' ? [['link', 'From the shared link']] : []);
  const ex = exList(kind).find((e) => e.id === src);
  return `<div class="edh"><span class="edk">${esc(KINDS[kind].name)}</span><select class="sel" data-ex="${kind}" aria-label="Example data">${opts.map(([v, l]) => `<option value="${v}"${v === src ? ' selected' : ''}>${esc(l)}</option>`).join('')}</select>${inS('name', P.name, { cls: 'nm', al: 'Name of the data set' })}<span class="edtools">${edTools(kind)}${eb('json', 'Save', 'Download these data as a JSON file')}<label class="btn sm" title="Open data saved as JSON">Open<input type="file" accept=".json,application/json" data-open="${kind}" hidden></label></span></div>${ex ? `<p class="edn">${esc(ex.note)}</p>` : ''}`;
}
function edTools(kind) {
  switch (kind) {
    case 'pts': return eb('add', '+ Point', 'Add a point (or click in the picture)') + eb('addC', '+ Class', 'Add a class') + eb('gen', 'Generate', 'Draw a fresh data set of a chosen shape') + eb('paste', 'Paste', 'Paste x, y, class rows from a spreadsheet') + eb('csv', 'CSV', 'Download the points as CSV') + eb('clear', 'Clear', 'Remove every point');
    case 'xy': return eb('add', '+ Point', 'Add a point (or click in the picture)') + eb('gen', 'Generate', 'Draw fresh data from a function') + eb('paste', 'Paste', 'Paste x, y rows from a spreadsheet') + eb('csv', 'CSV', 'Download the pairs as CSV') + eb('clear', 'Clear', 'Remove every point');
    case 'tab': return eb('add', '+ Row', 'Add a row') + eb('addC', '+ Column', 'Add a feature') + eb('paste', 'Paste', 'Paste a table with a header row from a spreadsheet') + eb('csv', 'CSV', 'Download the table as CSV');
    case 'img': return eb('clear', 'Clear', 'Blank the image') + eb('inv', 'Invert', 'Swap black and white') + eb('blur', 'Blur', 'Soften the image') + eb('noise', 'Noise', 'Add random noise');
    case 'grid': return eb('addX', '+ Column') + eb('delX', '− Column') + eb('addY', '+ Row') + eb('delY', '− Row');
    case 'arms': return eb('add', '+ Arm', 'Add an arm') + eb('rnd', 'Random means', 'Draw new means at random');
    default: return '';
  }
}
const GEN_O = [['moons', 'Two moons'], ['blobs', 'Blobs'], ['circles', 'Circle in a ring'], ['xor', 'XOR'], ['spirals', 'Spirals'], ['linear', 'Separable'], ['overlap', 'Overlapping'], ['aniso', 'Stretched blobs'], ['density', 'Uneven densities'], ['uniform', 'Uniform (one class)']];
const ED = {
  pts(P) {
    const cs = P.cls.map((c, k) => `<span class="cand"><i class="lg-dot" style="background:${KC(k)}"></i>${inS(`cls.${k}`, c, { al: 'Class name', cls: 'sm2' })}${P.cls.length > 2 ? xb('delC', `data-k="${k}"`, 'Remove class ' + c + ' and its points') : ''}</span>`).join('');
    const br = `<span class="brush">Click in the picture adds: ${P.cls.map((c, k) => `<button class="seg-b${BRUSH === k ? ' on' : ''}" data-brush="${k}" style="border-color:${KC(k)}">${esc(c)}</button>`).join('')} · Shift-click removes the nearest point</span>`;
    const rows = P.P.map((p, i) => `<tr><td class="v">${i + 1}</td><td>${inN(`P.${i}.0`, p[0], { al: 'x₁ of point ' + (i + 1) })}</td><td>${inN(`P.${i}.1`, p[1], { al: 'x₂ of point ' + (i + 1) })}</td><td>${selE(`P.${i}.2`, p[2], P.cls.map((c, k) => [k, c]), 'c', { al: 'Class of point ' + (i + 1) })}<i class="lg-dot" style="background:${KC(p[2])};margin-left:6px"></i></td><td>${xb('del', `data-i="${i}"`, 'Remove point ' + (i + 1))}</td></tr>`).join('');
    return `<div class="edrow"><span class="edl">Classes</span>${cs}</div><div class="edrow">${br}</div>${genBox('pts')}${pasteBox('pts')}<div class="tscroll edscroll"><table class="edt pts"><tr><th>#</th><th>x₁</th><th>x₂</th><th>Class</th><th></th></tr>${rows}</table></div><p class="edn" data-d="count"></p>`;
  },
  xy(P) {
    const rows = P.P.map((p, i) => `<tr><td class="v">${i + 1}</td><td>${inN(`P.${i}.0`, p[0], { al: 'x of point ' + (i + 1) })}</td><td>${inN(`P.${i}.1`, p[1], { al: 'y of point ' + (i + 1) })}</td><td>${xb('del', `data-i="${i}"`, 'Remove point ' + (i + 1))}</td></tr>`).join('');
    return `<div class="edrow"><span class="edl">True function</span>${inS('f', P.f, { cls: 'wide', al: 'True function of x', ph: 'unknown (real data)', t: 'fx' })}<span class="edl">noise σ</span>${inN('sd', P.sd, { cls: 'sm', al: 'Noise standard deviation' })}<span class="hint">Click in the picture to add a point; shift-click removes the nearest.</span></div>${genBox('xy')}${pasteBox('xy')}<div class="tscroll edscroll"><table class="edt"><tr><th>#</th><th>x</th><th>y</th><th></th></tr>${rows}</table></div><p class="edn" data-d="count"></p>`;
  },
  tab(P) {
    const p = P.cols.length;
    const head = `<tr><th>#</th>${P.cols.map((c, j) => `<th class="kh" style="border-top-color:${KC(j)}">${inS(`cols.${j}`, c, { al: 'Column name' })}${p > 2 ? xb('delC', `data-j="${j}"`, 'Remove ' + c) : ''}</th>`).join('')}${P.y ? `<th class="kh tgt">${inS('yn', P.yn, { al: 'Target name' })}<span class="note2">target</span></th>` : ''}<th></th></tr>`;
    const rows = P.X.map((r, i) => `<tr><td class="v">${i + 1}</td>${r.map((v, j) => `<td>${inN(`X.${i}.${j}`, v, { al: P.cols[j] + ' of row ' + (i + 1) })}</td>`).join('')}${P.y ? `<td>${inN(`y.${i}`, P.y[i], { al: 'Target of row ' + (i + 1) })}</td>` : ''}<td>${P.X.length > 3 ? xb('del', `data-i="${i}"`, 'Remove row ' + (i + 1)) : ''}</td></tr>`).join('');
    return `${pasteBox('tab')}<div class="tscroll edscroll"><table class="edt">${head}${rows}</table></div><p class="edn" data-d="count"></p>`;
  },
  img(P) { return `<div class="imged"><canvas class="imgcv" width="320" height="320" aria-label="Image editor: drag to paint, shift-drag to erase"></canvas><div class="imgtools"><p class="hint">Drag on the image to paint; hold Shift to erase. Brush:</p><input type="range" min="0.1" max="1" step="0.05" value="${imgEdDraw.ink ?? 1}" data-ink="1" aria-label="Brush brightness"><span class="edn">The picture and every feature map follow your strokes.</span></div></div>`; },
  grid(P) {
    const W = gridParse(P), lab = { '.': '', '#': 'wall', S: 'start', G: 'goal', C: 'cliff', P: 'pit', R: 'reversed: moves go the opposite way' };
    let h = `<div class="tscroll"><table class="edt grid"><tr><th></th>${range(W.w).map((x) => `<th>${x + 1}</th>`).join('')}</tr>`;
    for (let r = 0; r < P.rows.length; r++) h += `<tr><th>${P.rows.length - r}</th>${[...P.rows[r]].map((ch, x) => `<td><button class="gcell g-${ch === '.' ? 'e' : ch}" data-ed="cell" data-r="${r}" data-x="${x}" title="${esc(lab[ch] || 'empty')}: click to change">${ch === '.' ? '' : ch}</button></td>`).join('')}</tr>`;
    h += '</table></div>';
    h += `<div class="edrow"><span class="edl">Rewards</span>step ${inN('rs', P.rs, { cls: 'sm', al: 'Reward per step' })} goal ${inN('rg', P.rg, { cls: 'sm', al: 'Reward at the goal' })} cliff ${inN('rc', P.rc, { cls: 'sm', al: 'Reward for the cliff' })} pit ${inN('rp', P.rp, { cls: 'sm', al: 'Reward for a pit' })} slip ${inN('slip', P.slip, { cls: 'sm', al: 'Probability of slipping sideways' })}</div>`;
    h += `<div class="edrow"><span class="edl">Wind</span>${inS('wind', P.wind ? P.wind.join(' ') : '', { t: 'wind', cls: 'wide', ph: 'none (one number per column: how far the wind lifts)', al: 'Wind per column' })}</div>`;
    return h + '<p class="edn">Click a cell to cycle it: empty → wall (#) → cliff (C, back to the start) → pit (P, ends the episode) → reversed (R, every move goes the opposite way) → goal (G) → start (S).</p>';
  },
  arms(P) {
    const rows = P.arms.map((a, i) => `<tr><td><i class="lg-dot" style="background:${KC(i)}"></i>${inS(`arms.${i}.n`, a.n, { al: 'Arm name', cls: 'sm2' })}</td><td>${inN(`arms.${i}.mu`, a.mu, { al: (P.type === 'bern' ? 'Probability of a win, ' : 'Mean payoff, ') + a.n })}</td>${P.type === 'gauss' ? `<td>${inN(`arms.${i}.sd`, a.sd, { al: 'Noise σ, ' + a.n })}</td>` : ''}<td>${P.arms.length > 2 ? xb('del', `data-i="${i}"`, 'Remove ' + a.n) : ''}</td></tr>`).join('');
    return `<div class="edrow"><span class="edl">Payoffs</span>${selE('type', P.type, [['gauss', 'normal (mean, σ)'], ['bern', 'win or lose (probability)']], 's', { al: 'Kind of payoff' })}</div><div class="tscroll"><table class="edt"><tr><th>Arm</th><th>${P.type === 'bern' ? 'P(win)' : 'Mean'}</th>${P.type === 'gauss' ? '<th>σ</th>' : ''}<th></th></tr>${rows}</table></div>`;
  },
};
function genBox(kind) {
  if (kind === 'pts') return `<div class="genbox" hidden><span class="edl">Shape</span><select class="sel" data-g="shape">${GEN_O.map(([v, l]) => `<option value="${v}">${l}</option>`).join('')}</select><span class="edl">points</span><input class="ei n sm" data-g="n" value="150"><span class="edl">noise</span><input class="ei n sm" data-g="noise" value="0.15"><span class="edl">classes</span><input class="ei n sm" data-g="k" value="3" title="for blobs"><span class="edl">seed</span><input class="ei n sm" data-g="seed" value="${1 + Math.floor(Math.random() * 999)}">${eb('genGo', 'Draw', 'Replace the points with a fresh sample')}</div>`;
  return `<div class="genbox" hidden><span class="edl">y =</span><input class="ei s wide" data-g="f" value="${esc(pb('xy').f || 'sin(2*pi*x)')}"><span class="edl">x from</span><input class="ei n sm" data-g="lo" value="${numS(pb('xy').lo)}"><span class="edl">to</span><input class="ei n sm" data-g="hi" value="${numS(pb('xy').hi)}"><span class="edl">points</span><input class="ei n sm" data-g="n" value="${Math.max(5, pb('xy').P.length)}"><span class="edl">noise σ</span><input class="ei n sm" data-g="sd" value="${numS(pb('xy').sd)}"><span class="edl">seed</span><input class="ei n sm" data-g="seed" value="${1 + Math.floor(Math.random() * 999)}">${eb('genGo', 'Draw', 'Replace the pairs with a fresh sample')}</div>`;
}
function pasteBox(kind) {
  const ph = { pts: 'x1\tx2\tclass&#10;0.5\t1.2\tA&#10;-0.3\t0.8\tB', xy: 'x\ty&#10;0.1\t0.52&#10;0.2\t0.97', tab: 'area\trooms\tage\tprice&#10;85\t3\t20\t250&#10;120\t4\t5\t380' }[kind];
  const hint = { pts: 'Columns x₁, x₂ and the class (a name or a number). A header row is optional.', xy: 'Two columns, x and y. A header row is optional.', tab: 'A header row of names, then rows of numbers. The last column is the target if its name starts with “target”, “y” or “price”; otherwise tick the box.' }[kind];
  return `<div class="paste" hidden><p class="hint">${hint}</p><textarea class="ed" rows="6" spellcheck="false" placeholder="${ph}"></textarea><div class="row">${kind === 'tab' ? '<label class="tgl"><input type="checkbox" data-lasty="1"><span class="tgl-box"></span>The last column is the target</label>' : ''}${eb('pasteGo', 'Use these data', 'Replace the data with the pasted table')}</div></div>`;
}
function edDerived() {
  const box = $('edBox'); if (!box || !CUR.sc) return;
  for (const k of scKinds(CUR.sc)) {
    const P = pb(k), sel = box.querySelector(`[data-ex="${k}"]`);
    if (sel && sel.value !== PB.src[k]) { if (![...sel.options].some((o) => o.value === PB.src[k])) sel.insertAdjacentHTML('beforeend', `<option value="${PB.src[k]}">My data (saved in this browser)</option>`); sel.value = PB.src[k]; }
    const c = box.querySelector(`.eds[data-kind="${k}"] [data-d="count"]`);
    if (c) c.textContent = k === 'pts' ? `${P.P.length} points: ${P.cls.map((n, j) => `${P.P.filter((p) => p[2] === j).length} ${n}`).join(', ')}` : k === 'xy' ? `${P.P.length} pairs` : k === 'tab' ? `${P.X.length} rows × ${P.cols.length} features${P.y ? ' and a target' : ''}` : '';
  }
}
function setPath(o, path, v) { const ks = path.split('.'); let t = o; for (let i = 0; i < ks.length - 1; i++) t = t[/^\d+$/.test(ks[i]) ? +ks[i] : ks[i]]; t[/^\d+$/.test(ks[ks.length - 1]) ? +ks[ks.length - 1] : ks[ks.length - 1]] = v; }
const parseNum = (s) => { const t = String(s).trim().replace(/−/g, '-').replace(/\s/g, ''); if (/^-?\d+\/\d+$/.test(t)) { const [a, b] = t.split('/'); return +b ? +a / +b : NaN; } return t === '' ? NaN : +t.replace(',', '.'); };
function edInput(el) {
  const kind = el.closest('.eds').dataset.kind, P = pb(kind), path = el.dataset.e, t = el.dataset.t;
  let v;
  try {
    if (t === 's') v = el.value;
    else if (t === 'c') v = +el.value;
    else if (t === 'fx') { v = el.value.trim(); if (v) compileReal(v, ['x']); }
    else if (t === 'wind') { v = el.value.trim() ? el.value.trim().split(/[\s,;]+/).map((x) => { const n = parseNum(x); if (!Number.isFinite(n)) throw new Error('not a number'); return Math.round(n); }) : null; }
    else { v = parseNum(el.value); if (!Number.isFinite(v)) throw new Error('not a number'); }
  } catch (e) { el.classList.add('bad'); el.title = e.message; return; }
  el.classList.remove('bad'); el.title = '';
  if (kind === 'arms' && path === 'type') { P.type = v; P.arms.forEach((a) => { if (v === 'bern') a.mu = clamp(Math.abs(a.mu) > 1 ? 0.5 : Math.abs(a.mu), 0, 1); }); PB.cur.arms = FIX.arms(P); pbTouch(kind, 'struct'); return; }
  setPath(P, path, v);
  if (kind === 'pts' && /^P\.\d+\.[01]$/.test(path)) { const D = ptsDom(P.P), o = P.dom; if (P.P.some((p) => p[0] < o[0] || p[0] > o[1] || p[1] < o[2] || p[1] > o[3])) P.dom = D; }
  if (kind === 'xy') PB.cur.xy = FIX.xy(P);
  if (kind === 'grid' && path === 'wind') PB.cur.grid = FIX.grid(P);
  pbTouch(kind, el.tagName === 'SELECT' ? 'struct' : 'val');
}
const OPS = {
  pts: {
    add(P) { const d = P.dom; P.P.push([+((d[0] + d[1]) / 2).toFixed(3), +((d[2] + d[3]) / 2).toFixed(3), BRUSH]); },
    del(P, d) { P.P.splice(+d.i, 1); },
    addC(P) { if (P.cls.length < 5) P.cls.push(CLN[P.cls.length]); },
    delC(P, d) { const k = +d.k; P.cls.splice(k, 1); P.P = P.P.filter((p) => p[2] !== k).map((p) => [p[0], p[1], p[2] > k ? p[2] - 1 : p[2]]); BRUSH = 0; },
    clear(P) { P.P = []; },
  },
  xy: { add(P) { P.P.push([+((P.lo + P.hi) / 2).toFixed(3), 0]); }, del(P, d) { P.P.splice(+d.i, 1); }, clear(P) { P.P = []; } },
  tab: {
    add(P) { P.X.push(P.cols.map((_, j) => +mean(colOf(P.X, j)).toPrecision(4))); if (P.y) P.y.push(+mean(P.y).toPrecision(4)); },
    del(P, d) { P.X.splice(+d.i, 1); if (P.y) P.y.splice(+d.i, 1); },
    addC(P) { P.cols.push('Feature ' + (P.cols.length + 1)); const r = makeRng(P.X.length + P.cols.length); P.X.forEach((row) => row.push(+r.norm().toFixed(2))); },
    delC(P, d) { const j = +d.j; P.cols.splice(j, 1); P.X.forEach((row) => row.splice(j, 1)); },
  },
  img: {
    clear(P) { P.px = P.px.map(() => 0); }, inv(P) { P.px = P.px.map((v) => +(1 - v).toFixed(2)); },
    blur(P) { const q = P.px.slice(); P.px = q.map((_, k) => { const x = k % 16, y = (k / 16) | 0; let s = 0, w = 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const a = x + dx, b = y + dy; if (a >= 0 && a < 16 && b >= 0 && b < 16) { const c = dx || dy ? 1 : 2; s += c * q[b * 16 + a]; w += c; } } return +(s / w).toFixed(2); }); },
    noise(P) { const r = makeRng(Date.now() % 9973); P.px = P.px.map((v) => +clamp(v + 0.15 * r.norm(), 0, 1).toFixed(2)); },
  },
  grid: {
    cell(P, d) { const cyc = '.#CPRGS', r = +d.r, x = +d.x, row = [...P.rows[r]]; const nx = cyc[(cyc.indexOf(row[x]) + 1) % cyc.length]; if (nx === 'S') P.rows = P.rows.map((s) => s.replace('S', '.')); row[x] = nx; P.rows[r] = row.join(''); },
    addX(P) { P.rows = P.rows.map((s) => s + '.'); if (P.wind) P.wind.push(0); }, delX(P) { if (P.rows[0].length > 2) { P.rows = P.rows.map((s) => s.slice(0, -1)); if (P.wind) P.wind.pop(); } },
    addY(P) { P.rows.unshift('.'.repeat(P.rows[0].length)); }, delY(P) { if (P.rows.length > 1) P.rows.shift(); },
  },
  arms: { add(P) { P.arms.push({ n: 'Arm ' + (P.arms.length + 1), mu: P.type === 'bern' ? 0.05 : 0, sd: 1 }); }, del(P, d) { P.arms.splice(+d.i, 1); }, rnd(P) { const r = makeRng(Date.now() % 10007); P.arms.forEach((a) => (a.mu = P.type === 'bern' ? +(0.02 + 0.08 * r()).toFixed(3) : +r.norm().toFixed(2))); } },
};
function parseRows(txt) { const lines = txt.split(/\r?\n/).map((l) => l.trim()).filter(Boolean); if (!lines.length) throw new Error('Nothing to paste'); const sep = lines[0].includes('\t') ? '\t' : lines[0].includes(';') ? ';' : lines[0].includes(',') ? ',' : /\s+/; return lines.map((l) => l.split(sep).map((c) => c.trim())); }
function pasteData(kind, txt, lastY) {
  const R = parseRows(txt), hasHead = R[0].some((c) => !Number.isFinite(parseNum(c)) && !(kind === 'pts' && R[0].length >= 3 && R[0].indexOf(c) === 2)), body = hasHead ? R.slice(1) : R;
  if (kind === 'pts') { const names = [...new Set(body.map((r) => r[2] ?? '0'))]; const num = names.every((n) => /^\d+$/.test(n)); const cls = num ? range(Math.max(...names.map(Number)) + 1).map((k) => CLN[k] || 'class ' + (k + 1)) : names; return { name: 'Pasted points', cls, P: body.filter((r) => r.length >= 2).map((r) => { const x = parseNum(r[0]), y = parseNum(r[1]); if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error(`“${r.join(' ')}” is not a point`); return [x, y, num ? +(r[2] ?? 0) : cls.indexOf(r[2])]; }) }; }
  if (kind === 'xy') return { name: 'Pasted data', f: '', P: body.map((r) => { const x = parseNum(r[0]), y = parseNum(r[1]); if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error(`“${r.join(' ')}” is not a pair of numbers`); return [x, y]; }) };
  const head = hasHead ? R[0] : R[0].map((_, j) => 'Feature ' + (j + 1)), ty = lastY || /^(target|y|price)/i.test(head[head.length - 1]);
  const X = body.map((r) => r.map((c) => { const v = parseNum(c); if (!Number.isFinite(v)) throw new Error(`“${c}” is not a number`); return v; }));
  if (X.length < 3) throw new Error('At least three rows are needed');
  return ty ? { name: 'Pasted table', cols: head.slice(0, -1), X: X.map((r) => r.slice(0, -1)), y: X.map((r) => r[r.length - 1]), yn: head[head.length - 1] } : { name: 'Pasted table', cols: head, X, y: null };
}
function csvData(kind, P) {
  const q = (s) => (/[",;\n]/.test(s) ? '"' + String(s).replace(/"/g, '""') + '"' : s);
  if (kind === 'pts') return ['x1,x2,class', ...P.P.map((p) => `${p[0]},${p[1]},${q(P.cls[p[2]])}`)].join('\n');
  if (kind === 'xy') return ['x,y', ...P.P.map((p) => `${p[0]},${p[1]}`)].join('\n');
  return [[...P.cols, ...(P.y ? [P.yn] : [])].map(q).join(','), ...P.X.map((r, i) => [...r, ...(P.y ? [P.y[i]] : [])].join(','))].join('\n');
}
/* the image editor: paint with the mouse */
function imgEdDraw() {
  const cv = document.querySelector('#edBox .imgcv'); if (!cv) return;
  const P = pb('img'), g = cv.getContext('2d'), s = cv.width / 16, T = themeCols();
  g.fillStyle = T.field; g.fillRect(0, 0, cv.width, cv.height);
  for (let k = 0; k < 256; k++) { const v = P.px[k], c = Math.round(255 * (isDark() ? v : 1 - v)); g.fillStyle = `rgb(${c},${c},${c})`; g.fillRect((k % 16) * s, ((k / 16) | 0) * s, s, s); }
  g.strokeStyle = rgba(isDark() ? '#ffffff' : '#000000', 0.12); g.lineWidth = 1; g.beginPath(); for (let i = 0; i <= 16; i++) { g.moveTo(i * s + 0.5, 0); g.lineTo(i * s + 0.5, cv.height); g.moveTo(0, i * s + 0.5); g.lineTo(cv.width, i * s + 0.5); } g.stroke();
}
function bindImgEd(box) {
  let down = false;
  const paint = (e) => { const cv = e.target.closest('.imgcv'); if (!cv) return; const r = cv.getBoundingClientRect(), x = Math.floor(((e.clientX - r.left) / r.width) * 16), y = Math.floor(((e.clientY - r.top) / r.height) * 16); if (x < 0 || x > 15 || y < 0 || y > 15) return; const P = pb('img'), v = e.shiftKey ? 0 : imgEdDraw.ink ?? 1; let ch = false; for (const [dx, dy, k] of [[0, 0, 1], [1, 0, 0.35], [-1, 0, 0.35], [0, 1, 0.35], [0, -1, 0.35]]) { const a = x + dx, b = y + dy; if (a < 0 || a > 15 || b < 0 || b > 15) continue; const i = b * 16 + a, nv = e.shiftKey ? (k === 1 ? 0 : P.px[i] * 0.5) : Math.max(P.px[i], v * k); if (Math.abs(nv - P.px[i]) > 1e-3) { P.px[i] = +nv.toFixed(2); ch = true; } } if (ch) { imgEdDraw(); PB.rev.img = (PB.rev.img || 0) + 1; if (PB.src.img !== 'my') PB.src.img = 'my'; clearTimeout(bindImgEd.t); bindImgEd.t = setTimeout(() => pbTouch('img', 'val'), 60); } };
  box.addEventListener('pointerdown', (e) => { if (!e.target.closest('.imgcv')) return; down = true; try { e.target.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ } paint(e); e.preventDefault(); });
  box.addEventListener('pointermove', (e) => { if (down) paint(e); });
  box.addEventListener('pointerup', () => { down = false; });
  box.addEventListener('input', (e) => { if (e.target.dataset.ink) imgEdDraw.ink = +e.target.value; });
}
function bindEditor() {
  const box = $('edBox');
  bindImgEd(box);
  box.addEventListener('input', (e) => { const el = e.target; if (el.dataset.e && el.tagName === 'INPUT') edInput(el); });
  box.addEventListener('change', (e) => {
    const el = e.target;
    if (el.dataset.ex) { const kind = el.dataset.ex; if (el.value === 'link') return; pbUse(kind, el.value); return; }
    if (el.dataset.open) { const f = el.files && el.files[0]; if (!f) return; f.text().then((t) => { const kind = el.dataset.open; try { const d = JSON.parse(t); PB.cur[kind] = FIX[kind](d.data || d); PB.src[kind] = 'my'; pbTouch(kind, 'struct'); toast('Data opened'); } catch (err) { toast('Could not read that file: ' + err.message); } }); return; }
    if (el.dataset.e && el.tagName === 'SELECT') edInput(el);
  });
  box.addEventListener('click', (e) => {
    const br = e.target.closest('[data-brush]'); if (br) { BRUSH = +br.dataset.brush; box.querySelectorAll('[data-brush]').forEach((b) => b.classList.toggle('on', b === br)); buildSetup(); return; }
    const b = e.target.closest('[data-ed]'); if (!b) return;
    const eds = b.closest('.eds'), kind = eds.dataset.kind, P = pb(kind), op = b.dataset.ed;
    if (op === 'paste' || op === 'gen') { const p = eds.querySelector(op === 'paste' ? '.paste' : '.genbox'); if (p) { p.hidden = !p.hidden; const f = p.querySelector('textarea, select, input'); if (!p.hidden && f) f.focus(); } return; }
    if (op === 'pasteGo') { try { const lb = eds.querySelector('[data-lasty]'); PB.cur[kind] = FIX[kind](pasteData(kind, eds.querySelector('.paste textarea').value, lb && lb.checked)); PB.src[kind] = 'my'; pbTouch(kind, 'struct'); toast('Data pasted'); } catch (err) { toast(err.message); } return; }
    if (op === 'genGo') {
      const g = (k) => { const el = eds.querySelector(`[data-g="${k}"]`); return el ? el.value : ''; };
      try {
        if (kind === 'pts') { const sh = g('shape'), k = clamp(Math.round(parseNum(g('k')) || 3), 2, 5), Pn = genPts(sh, { n: clamp(Math.round(parseNum(g('n')) || 150), 4, 400), noise: clamp(parseNum(g('noise')) || 0, 0, 2), seed: Math.round(parseNum(g('seed')) || 1), k }); PB.cur.pts = FIX.pts({ name: GEN_O.find((o) => o[0] === sh)[1], cls: CLN.slice(0, Math.max(...Pn.map((p) => p[2])) + 1), P: Pn }); }
        else { const lo = parseNum(g('lo')), hi = parseNum(g('hi')), f = g('f'); compileReal(f, ['x']); PB.cur.xy = FIX.xy(Object.assign({ name: 'y = ' + f }, genXY('custom', { f, lo: Number.isFinite(lo) ? lo : 0, hi: Number.isFinite(hi) && hi > lo ? hi : lo + 1, n: clamp(Math.round(parseNum(g('n')) || 20), 2, 400), sd: Math.max(0, parseNum(g('sd')) || 0), seed: Math.round(parseNum(g('seed')) || 1) }))); }
        PB.src[kind] = 'my'; pbTouch(kind, 'struct');
      } catch (err) { toast(err.message); }
      return;
    }
    if (op === 'csv') { download(`${P.name.replace(/[^\w-]+/g, '-').toLowerCase() || 'data'}.csv`, csvData(kind, P), 'text/csv'); return; }
    if (op === 'json') { download(`${P.name.replace(/[^\w-]+/g, '-').toLowerCase() || 'data'}.json`, JSON.stringify({ tool: 'Machine Learning Explorer', kind, data: P }, null, 1), 'application/json'); return; }
    if (OPS[kind] && OPS[kind][op]) { OPS[kind][op](P, b.dataset); PB.cur[kind] = FIX[kind](P); pbTouch(kind, 'struct'); }
  });
}
/* clicks in the 2-D picture: add a point of the brush class, or (with Shift) remove the nearest */
function ptsClick(st, p, x, y, e) {
  const P = pb('pts');
  if (e && (e.shiftKey || e.button === 2)) { if (!P.P.length) return; let b = 0, bd = Infinity; P.P.forEach((q, i) => { const d = (q[0] - x) ** 2 + (q[1] - y) ** 2; if (d < bd) { bd = d; b = i; } }); P.P.splice(b, 1); }
  else P.P.push([+x.toFixed(3), +y.toFixed(3), Math.min(BRUSH, P.cls.length - 1)]);
  PB.cur.pts = FIX.pts(P); pbTouch('pts', 'struct');
}
function xyClick(st, p, x, y, e) {
  const P = pb('xy');
  if (e && e.shiftKey) { if (!P.P.length) return; let b = 0, bd = Infinity; P.P.forEach((q, i) => { const d = (q[0] - x) ** 2 + (q[1] - y) ** 2; if (d < bd) { bd = d; b = i; } }); P.P.splice(b, 1); }
  else P.P.push([+x.toFixed(3), +y.toFixed(3)]);
  PB.cur.xy = FIX.xy(P);
  pbTouch('xy', 'struct');
}
const brushHTML = () => { const P = pb('pts'); return `<div class="pc"><span class="pc-l">Click adds</span><div class="seg brushseg">${P.cls.map((c, k) => `<button class="seg-b${BRUSH === k ? ' on' : ''}" data-brush="${k}" title="A click in the picture adds a point of class ${esc(c)}; Shift-click removes the nearest point"><i class="lg-dot" style="background:${KC(k)}"></i>${esc(short(c, 9))}</button>`).join('')}</div></div>`; };
