const SCENES = [], SCN = {}, CASES = [];
function scene(o) { o.params = o.params || []; SCENES.push(o); SCN[o.id] = o; return o; }
let S = null;
const CUR = { sc: null, p: null, st: null, panes: [], note: null, domKey: null, sideKey: null };
const VW = { map: null, side: null, v3: null };
let PLAY = false;

function defParams(sc) { return Object.fromEntries(sc.params.map((q) => [q.k, q.def])); }
function curP() { const sc = CUR.sc; return Object.assign(defParams(sc), S.pp[sc.id] || {}); }
function setPrm(k, v) { const id = CUR.sc.id; S.pp[id] = Object.assign({}, S.pp[id] || {}, { [k]: v }); CUR.p = curP(); }
/* set a parameter from inside a scene (e.g. while playing) and keep its control in step */
function syncParam(k, v) { setPrm(k, v); const q = CUR.sc.params.find((x) => x.k === k); if (q && $('setup')) syncCtl($('setup'), 'sp', q, v); }
const T0 = () => themeCols();

/* =====================================================================
   Controller: family selector, setup sheet, stage, play loop, figures
   ===================================================================== */
function defaultState() { return { sid: 'mlp', pp: {}, mem: {}, view: {}, speed: 45 }; }
function buildFamSeg() {
  $('famSeg').innerHTML = FAMS.map((f) => `<button class="seg-b" data-v="${f.id}" title="${esc(f.full + ': ' + f.blurb)}">${esc(f.name)}</button>`).join('');
  $('famSeg').onclick = (e) => { const b = e.target.closest('.seg-b'); if (!b) return; const fid = b.dataset.v; if (CUR.sc && fid === CUR.sc.fam) return; const sid = S.mem[fid] || SCENES.find((s) => s.fam === fid).id; CUR.note = null; $('caseSel').value = ''; loadScene(sid); };
}
function markFam() { $('famSeg').querySelectorAll('.seg-b').forEach((b) => b.classList.toggle('on', b.dataset.v === CUR.sc.fam)); }

function loadScene(sid, opts = {}) {
  const sc = SCN[sid] || SCENES[0];
  if (CUR.sc) S.mem[CUR.sc.fam] = CUR.sc.id;
  PLAY = false;
  CUR.sc = sc; S.sid = sc.id; CUR.p = curP(); CUR.domKey = null; CUR.sideKey = null;
  if (VW.v3) { VW.v3.key = null; VW.v3.clear(VW.v3.stat); VW.v3.clear(VW.v3.dyn); if (VW.v3.ok) { VW.v3.setFog(0); VW.v3.anim = false; VW.v3.fly = null; } }
  CUR.htmlLast = null; CUR.sel3 = null;
  markFam();
  initState(opts.keep);
  buildSetup();
  setupStage(true);
  updStatement();
  $('caseNote').innerHTML = CUR.note ? CUR.note + xplCase(CUR.xid) + xplRefs(CUR.xid) + xplFold(sc.id, `Background: ${sc.name}`, sc.blurb) : `<b>${esc(sc.name)}.</b> ${sc.blurb}` + xplTopicCols(sc.id);
  CUR.note = null;
  updPlay(); dirty(true); updFig3(); markTree(); updStory(); edRender(); saveHash();
}
function initState(keep) {
  const sc = CUR.sc;
  try { CUR.st = sc.init ? sc.init(CUR.p, null) : {}; } catch (e) { console.error(e); toast('Error: ' + e.message); CUR.st = {}; }
  if (keep) { Object.assign(CUR.st, clone(keep)); if (sc.restore) sc.restore(CUR.st, CUR.p); }
  CUR.st.k = CUR.st.k || 0; CUR.st.t = CUR.st.t || 0; CUR.st.done = false;
}
function restart(play) {
  const sc = CUR.sc, prev = CUR.st;
  try { CUR.st = sc.init ? sc.init(CUR.p, prev) : {}; } catch (e) { console.error(e); toast('Error: ' + e.message); return; }
  CUR.st.k = CUR.st.k || 0; CUR.st.t = CUR.st.t || 0; CUR.st.done = false;
  PLAY = play === true && !!sc.anim;
  updPlay(); dirty(true); updFig3(); saveHash();
}
function updStatement() { const sc = CUR.sc; let s = ''; try { s = sc.statement ? sc.statement(CUR.p, CUR.st) : esc(sc.name); } catch (e) { s = esc(sc.name); } if (s !== updStatement.last) { $('tbRule').innerHTML = s; updStatement.last = s; } }

function ctlText(q, val) {
  return `<div class="pc"><label class="pc-l" title="${esc(q.h || '')}">${esc(q.l)}</label><div class="row" style="flex-wrap:nowrap;gap:4px"><input class="ed" data-sp="${q.k}" data-kind="txt" value="${esc(val)}" spellcheck="false"><button class="btn sm" data-apply="${q.k}">Apply</button></div><div class="edmsg" id="msg-${q.k}"></div></div>`;
}
function buildSetup() {
  const sc = CUR.sc, p = CUR.p, fam = FAM[sc.fam];
  const grp = (n, t, body, open = true) => `<details class="grp"${open ? ' open' : ''}><summary class="grp-h"><span class="grp-n">${n}</span><span class="grp-t">${t}</span></summary><div class="grp-b">${body}</div></details>`;
  const list = SCENES.filter((s) => s.fam === sc.fam);
  const sel = `<select class="sel" id="spaceSel" aria-label="Topic">${list.map((s) => `<option value="${s.id}"${s.id === sc.id ? ' selected' : ''}>${esc(s.name)}</option>`).join('')}</select>`;
  const P = (g) => sc.params.filter((q) => (q.g || 'space') === g && (!q.vis || q.vis(p))).map((q) => (q.t === 'text' ? ctlText(q, p[q.k]) : ctlHTML(q, p[q.k], 'sp'))).join('');
  let n = 1, h = grp(n++, fam.full, `<p class="famdesc">${esc(fam.blurb)}</p><div class="pc"><span class="pc-l">Topic</span>${sel}</div><p class="adesc">${sc.blurb}</p>${P('space')}`);
  let ob = P('obj'); try { if (sc.extra) ob += sc.extra(CUR.st, p); } catch (e) { console.error(e); }
  if (ob) h += grp(n++, sc.objTitle || 'Explore', ob);
  if (scKinds(sc).includes('pts') && sc.brush !== false) h += grp(n++, 'Your points', brushHTML() + '<p class="hint">A click in the picture adds a point of the chosen class; Shift-click (or right-click) removes the nearest one. Every point is in the table of Fig. 2.</p>');
  const dp = P('disp');
  if (dp) h += grp(n++, 'Display', dp);
  if (sc.howto) h += grp(n++, 'How to interact', `<p class="hint">${sc.howto}</p>`, false);
  $('setup').innerHTML = h;
}
function bindSetup() {
  const root = $('setup');
  const findQ = (k) => CUR.sc.params.find((q) => q.k === k);
  const applyText = (k) => {
    const q = findQ(k), el = root.querySelector(`[data-sp="${k}"][data-kind="txt"]`), msg = $('msg-' + k); if (!q || !el) return;
    try { if (q.check) q.check(el.value.trim()); setPrm(k, el.value.trim()); if (msg) { msg.className = 'edmsg ok'; msg.textContent = 'Applied.'; } el.classList.remove('bad'); afterParam(q); }
    catch (e) { if (msg) { msg.className = 'edmsg err'; msg.textContent = e.message; } el.classList.add('bad'); }
  };
  const onCtl = (e) => {
    const el = e.target;
    if (el.id === 'spaceSel') { CUR.note = null; $('caseSel').value = ''; loadScene(el.value); return; }
    if (el.dataset.sp === undefined) return;
    if (el.dataset.kind === 'txt') { if (e.type === 'change') applyText(el.dataset.sp); return; }
    const q = findQ(el.dataset.sp); if (!q) return;
    const v = readCtl(q, el); if (v === null) return;
    setPrm(q.k, v); syncCtl(root, 'sp', q, v);
    afterParam(q);
  };
  root.addEventListener('change', onCtl);
  root.addEventListener('input', (e) => { const el = e.target; if (el.type === 'range' || (el.dataset.kind === 'box' && /^-?[\d.]+(e-?\d+)?$/i.test(el.value.trim()))) onCtl(e); });
  root.addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target.dataset.kind === 'txt') { e.preventDefault(); applyText(e.target.dataset.sp); } });
  root.addEventListener('click', (e) => {
    const br = e.target.closest('[data-brush]'); if (br) { BRUSH = +br.dataset.brush; buildSetup(); edRender(); return; }
    const t = e.target.closest('button'); if (!t) return;
    if (t.dataset.apply) { applyText(t.dataset.apply); return; }
    if (t.dataset.act && CUR.sc.act) { const r = CUR.sc.act(t.dataset.act, CUR.st, CUR.p, t); if (r === 'restart') restart(); else if (r === 'setup') { buildSetup(); dirty(true); updFig3(); } else { dirty(true); updFig3(); } saveHash(); }
  });
}
function afterParam(q) {
  const sc = CUR.sc;
  if (q.live) { if (sc.update) sc.update(CUR.st, CUR.p, q.k); dirty(true); clearTimeout(afterParam.t); afterParam.t = setTimeout(() => { updFig3(); saveHash(); }, 120); }
  else restart(PLAY);
  if (q.t === 'sel' || q.t === 'bool' || q.rebuild || sc.params.some((x) => x.vis)) buildSetup();
  if (q.t === 'sel' || q.relayout) setupStage(false);
  if (q.ed) edRender();
  updStatement();
}

/* ---------- stage (Fig. 1) ---------- */
function setupStage(force) {
  const sc = CUR.sc, p = CUR.p;
  const views = sc.views ? sc.views(p) : null;
  if (views && !views.find((v) => v[0] === S.view[sc.id])) S.view[sc.id] = views[0][0];
  const vw = views ? S.view[sc.id] : null;
  $('viewSeg').innerHTML = views ? views.map(([v, l]) => `<button class="seg-b${v === vw ? ' on' : ''}" data-v="${v}">${l}</button>`).join('') : '';
  $('viewSeg').hidden = !views || views.length < 2;
  const L = sc.layout ? sc.layout(p, vw) : { panes: ['map'] };
  CUR.panes = L.panes; CUR.L = L;
  $('stage').className = 'stage ' + (L.cls || '');
  $('paneMap').hidden = !L.panes.includes('map');
  $('pane3d').hidden = !L.panes.includes('3d');
  $('paneSide').hidden = !L.panes.includes('side');
  $('paneHtml').hidden = !L.panes.includes('html'); CUR.htmlLast = null;
  for (const [id, k] of [['mapCap', 'map'], ['sideCap', 'side'], ['v3Cap', 'v3'], ['htmlCap', 'html']]) { const t = (L.caps && L.caps[k]) || ''; $(id).innerHTML = SUB(esc(t)); $(id).title = t; }
  $('f1title').textContent = sc.title || 'The topic';
  $('hintT').textContent = sc.hint || 'Drag the handles · drag the background to pan · scroll to zoom · double-click to reset the view';
  if (L.panes.includes('3d') && !VW.v3) {
    VW.v3 = new View3D($('v3host')); VW.v3.onWheelHint = wheelHint;
    if (!VW.v3.ok) { $('v3msg').hidden = false; $('v3msg').textContent = 'WebGL is not available in this browser, so the 3-D view is off. The 2-D views work as usual.'; }
  }
  if (VW.v3 && VW.v3.ok) VW.v3.setAxes(sc.ax3 === null ? null : sc.ax3 ? sc.ax3(p) : [['x'], ['y'], ['z']]);
  if (VW.v3 && VW.v3.ok) {
    const V = VW.v3; V.pickOn = !!(sc.pick || sc.hover3); V.hov = null; $('v3Read').innerHTML = '';
    V.onPick = (id, e) => { if (!CUR.sc.pick) return; let r; try { r = CUR.sc.pick(CUR.st, CUR.p, id, e); } catch (err) { console.error(err); } if (r === 'restart') restart(PLAY); else if (r === 'setup') buildSetup(); if (r !== false) { dirty(true); f3Soon(); saveHash(); } };
    V.onHover = (id) => { let h = ''; try { h = id === null ? '' : CUR.sc.hover3 ? CUR.sc.hover3(CUR.st, CUR.p, id) || '' : ''; } catch (err) { console.error(err); } $('v3Read').innerHTML = h; if (CUR.sc.hoverDirty) { CUR.hov3 = id; dirty(); } };
  }
  const camKey = sc.id + (sc.camKey ? '|' + sc.camKey(p, vw) : '');
  if (VW.v3 && L.panes.includes('3d') && (force || CUR.camFor !== camKey)) { VW.v3.setHome(sc.cam ? sc.cam(p, vw) : {}); VW.v3.spin = !!sc.spin; CUR.camFor = camKey; $('spinBtn').classList.toggle('on', VW.v3.spin); }
  const cfg = (pl, o, which) => {
    pl.axes = o.axes === false ? 'none' : o.axes || 'frame'; pl.equal = o.equal !== false; pl.canPan = o.pan !== false; pl.canZoom = o.zoom !== false; pl.labels = o.labels || (pl.axes === 'frame' ? ['x', 'y'] : ['', '']); pl.tickFmt = o.tickFmt || null;
    $(which === 'side' ? 'sideReset' : 'mapReset').hidden = !(pl.canPan || pl.canZoom);
    const st = () => CUR.st, pp = () => CUR.p;
    pl.handles = o.handles ? () => o.handles(st(), pp()) : null;
    pl.onDrag = o.drag ? (id, x, y, h) => { o.drag(st(), pp(), id, x, y, h); dirty(true); f3Soon(); } : null;
    pl.onDragEnd = () => { updFig3(); saveHash(); };
    pl.onClick = o.click ? (x, y, e) => { const r = o.click(st(), pp(), x, y, e); dirty(true); f3Soon(); if (r === 'setup') buildSetup(); saveHash(); } : null;
    pl.onHover = o.read ? (x, y) => { const el = $(which === 'side' ? 'sideRead' : 'mapRead'); el.innerHTML = x === null ? '' : o.read(st(), pp(), x, y) || ''; } : (x) => { if (x === null) $(which === 'side' ? 'sideRead' : 'mapRead').innerHTML = ''; };
    if (!o.read) $(which === 'side' ? 'sideRead' : 'mapRead').innerHTML = '';
  };
  cfg(VW.map, L.map || {}, 'map');
  cfg(VW.side, L.side || {}, 'side');
  applyDomains(true); markRV();
  const an = sc.anim;
  $('playBtn').disabled = !an; $('stepBtn').disabled = !an; $('restartBtn').disabled = !an && !sc.init; $('endBtn').hidden = !(an === 'step' || (an === 'time' && sc.tEnd));
  $('speedBox').style.visibility = an ? '' : 'hidden';
  updSpeedLabel();
}
function applyDomains(force) {
  const sc = CUR.sc, p = CUR.p, L = CUR.L;
  const dm = L.map && L.map.dom ? L.map.dom(p, CUR.st) : null, ds = L.side && L.side.dom ? L.side.dom(p, CUR.st) : null;
  const km = JSON.stringify(dm), ks = JSON.stringify(ds);
  if (dm && (force || km !== CUR.domKey)) { VW.map.size(); VW.map.setDomain(dm); CUR.domKey = km; }
  if (ds && (force || ks !== CUR.sideKey)) { VW.side.size(); VW.side.setDomain(ds); CUR.sideKey = ks; }
  void sc;
}
let wheelT = 0;
function wheelHint() { const t = performance.now(); if (t - wheelT < 6000) return; wheelT = t; toast('To zoom, hold Ctrl (⌘ on a Mac) while scrolling. Reset view or a double-click goes back.'); }
function markRV() { if (!VW.map) return; $('mapReset').classList.toggle('on', !VW.map.isHome()); $('sideReset').classList.toggle('on', !VW.side.isHome()); }
function bindStage() {
  VW.map = new Plane($('mapCv')); VW.side = new Plane($('sideCv'));
  VW.map.onView = () => { dirty(); markRV(); }; VW.side.onView = () => { dirty(); markRV(); };
  VW.map.onWheelHint = VW.side.onWheelHint = wheelHint;
  $('mapReset').onclick = () => VW.map.resetView(); $('sideReset').onclick = () => VW.side.resetView();
  $('viewSeg').onclick = (e) => { const b = e.target.closest('.seg-b'); if (!b) return; S.view[CUR.sc.id] = b.dataset.v; setupStage(false); dirty(true); saveHash(); };
  document.querySelectorAll('#pane3d [data-view]').forEach((b) => (b.onclick = () => VW.v3 && VW.v3.view(b.dataset.view)));
  $('spinBtn').onclick = () => { if (!VW.v3) return; VW.v3.spin = !VW.v3.spin; $('spinBtn').classList.toggle('on', VW.v3.spin); };
  $('hintX').onclick = () => { $('hint').hidden = true; lsSet('mlx-hint', '1'); };
  if (lsGet('mlx-hint')) $('hint').hidden = true;
  const ro = new ResizeObserver(() => dirty(true)); ro.observe($('paneMap')); ro.observe($('paneSide'));
  $('htmlBox').addEventListener('click', (e) => { const L = CUR.L; if (!L || !L.html || !L.html.click) return; let r; try { r = L.html.click(CUR.st, CUR.p, e.target, e); } catch (err) { console.error(err); } if (r === undefined || r === false) return; if (r === 'restart') restart(PLAY); else if (r === 'setup') buildSetup(); CUR.htmlLast = null; dirty(true); f3Soon(); saveHash(); });
  $('htmlBox').addEventListener('change', (e) => { const L = CUR.L; if (!L || !L.html || !L.html.change) return; let r; try { r = L.html.change(CUR.st, CUR.p, e.target, e); } catch (err) { console.error(err); } if (r === undefined || r === false) return; if (r === 'restart') restart(PLAY); CUR.htmlLast = null; dirty(true); f3Soon(); saveHash(); });
}

/* ---------- run control ---------- */
function rate() { return Math.pow(10, -0.45 + (2.6 * S.speed) / 100) * (CUR.sc.rate || 1); }
function tmul() { return Math.pow(10, -1 + (2 * S.speed) / 100) * (CUR.sc.rate || 1); }
function updSpeedLabel() { const sc = CUR.sc; if (!sc) return; $('speedV').textContent = sc.anim === 'step' ? (rate() < 10 ? rate().toFixed(1) : Math.round(rate())) + ' steps/s' : sc.anim === 'time' ? '×' + (tmul() < 1 ? tmul().toFixed(2) : tmul().toFixed(1)) : ''; }
function stepOnce() {
  const sc = CUR.sc, st = CUR.st; if (!sc.anim) return; PLAY = false;
  if (st.done) { restart(); return; }
  if (sc.anim === 'step') { if (sc.step(st, CUR.p) === false) st.done = true; }
  else { if (sc.tick(st, CUR.p, sc.stepDt || 0.25) === false) st.done = true; }
  updPlay(); dirty(true); updFig3();
}
function runToEnd() {
  const sc = CUR.sc, st = CUR.st; if (!sc.anim) return; PLAY = false; updPlay();
  const t0 = performance.now(); let drawn = t0;
  const chunk = () => {
    const t1 = performance.now();
    while (!st.done && performance.now() - t1 < 60) {
      if (sc.anim === 'step') { if (sc.step(st, CUR.p) === false) st.done = true; }
      else { if (sc.tick(st, CUR.p, 0.05) === false || (sc.tEnd && st.t >= sc.tEnd(CUR.p))) st.done = true; }
    }
    /* redraw now and then, not after every chunk: drawing can cost more than the steps */
    if (st.done || performance.now() - drawn > 500) { dirty(true); drawn = performance.now(); }
    if (!st.done && st === CUR.st && performance.now() - t0 < 20000) setTimeout(chunk, 0); else { updFig3(); updPlay(); }
  };
  chunk();
}
function updPlay() {
  const done = CUR.st && CUR.st.done;
  $('playBtn').innerHTML = PLAY ? '<svg viewBox="0 0 12 12"><rect x="2" y="1.5" width="3" height="9"/><rect x="7" y="1.5" width="3" height="9"/></svg>Pause' : done ? '<svg viewBox="0 0 12 12"><path d="M6 1.5a4.5 4.5 0 1 1-4.3 3.2l1.4.5A3 3 0 1 0 6 3v1.8L3 2.3 6 -.2z"/></svg>Replay' : '<svg viewBox="0 0 12 12"><path d="M2.5 1.5l8 4.5-8 4.5z"/></svg>Play';
  updStatus();
}
let DIRTY = true, LASTFIG = 0, LASTF3 = 0, accT = 0, lastFrame = 0;
function dirty(full) { DIRTY = true; if (full) LASTFIG = 0; }
let f3T = 0;
function f3Soon() { clearTimeout(f3T); f3T = setTimeout(updFig3, 160); }
function frame(t) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (t - (lastFrame || t)) / 1000); lastFrame = t;
  const sc = CUR.sc, st = CUR.st; if (!sc || !st) return;
  if (PLAY && sc.anim && !st.done) {
    try {
      if (sc.anim === 'step') {
        accT += dt * rate(); let n = Math.floor(accT); accT -= n;
        const tEnd = performance.now() + 22;
        while (n-- > 0 && performance.now() < tEnd) { if (sc.step(st, CUR.p) === false) { st.done = true; break; } }
        if (n > 0) accT = 0;
      } else if (sc.tick(st, CUR.p, dt * tmul()) === false || (sc.tEnd && st.t >= sc.tEnd(CUR.p))) st.done = true;
    } catch (e) { console.error(e); st.done = true; toast('Error: ' + e.message); }
    if (st.done) { PLAY = false; updPlay(); updFig3(); }
    DIRTY = true;
    if (t - LASTF3 > 450) { LASTF3 = t; updFig3(); }
  }
  if (DIRTY) {
    DIRTY = false;
    render();
    const now = performance.now();
    if (now - LASTFIG > (PLAY ? 260 : 0)) { LASTFIG = now; updFig2(); updStatus(); }
  }
  if (VW.v3 && VW.v3.ok && CUR.panes.includes('3d')) { if (sc.idle) { try { sc.idle(VW.v3, st, CUR.p, dt, t / 1000); VW.v3.need = true; } catch (e) { console.error(e); } } VW.v3.render(dt); }
}
function render() {
  const sc = CUR.sc, st = CUR.st, p = CUR.p, L = CUR.L;
  applyDomains(false);
  if (CUR.panes.includes('map') && L.map && L.map.draw) VW.map.paint((c, pl, T) => L.map.draw(c, pl, st, p, T));
  if (CUR.panes.includes('side') && L.side && L.side.draw) VW.side.paint((c, pl, T) => L.side.draw(c, pl, st, p, T));
  if (CUR.panes.includes('3d') && VW.v3 && VW.v3.ok) VW.v3.setAxes(sc.ax3 === null ? null : sc.ax3 ? sc.ax3(p) : [['x'], ['y'], ['z']]);
  if (CUR.panes.includes('3d') && VW.v3 && VW.v3.ok && sc.d3) { try { sc.d3(VW.v3, st, p, T0()); } catch (e) { console.error(e); } VW.v3.need = true; }
  if (CUR.panes.includes('html') && L.html && L.html.render) { let h = ''; try { h = L.html.render(st, p); } catch (e) { console.error(e); h = `<p class="bad-t">${esc(e.message)}</p>`; } if (h !== CUR.htmlLast) { $('htmlBox').innerHTML = h; CUR.htmlLast = h; } }
  let hud = ''; try { hud = sc.hud ? sc.hud(st, p) : ''; } catch (e) { console.error(e); }
  $('hud').innerHTML = hud; $('hud').hidden = !hud;
  let lg = ''; try { lg = sc.legend ? sc.legend(st, p) : ''; } catch (e) { console.error(e); }
  if (CUR.panes.includes('3d') && sc.ax3) { try { const a = sc.ax3(p); if (a && a.some((x) => x[1])) lg += `<span class="ax3">3-D axes: ${a.map((x, i) => `<i class="lg-sw" style="border-color:${['#d24a3c', '#3a9d5d', '#3d7dd8'][i]};width:14px"></i><b>${x[0]}</b>${x[1] ? ' = ' + x[1] : ''}`).join(' · ')}</span>`; } catch (e) { console.error(e); } }
  $('legend').innerHTML = lg;
}
function updStatus() {
  const sc = CUR.sc, st = CUR.st; if (!sc || !st) return;
  updStatement();
  const chip = !sc.anim ? '<span class="chip info">interactive</span>' : PLAY ? '<span class="chip ok">playing</span>' : st.done ? '<span class="chip warn">finished</span>' : '<span class="chip info">ready</span>';
  let s = ''; try { s = sc.status ? sc.status(st, CUR.p) : ''; } catch (e) { s = ''; }
  $('tbBeh').innerHTML = `${chip}<span>${esc(sc.name)}</span>${s ? `<span>· ${s}</span>` : ''}`;
}
function updFig2() {
  const sc = CUR.sc, st = CUR.st, p = CUR.p;
  let tiles = [], ch = {}, notes = '';
  try { tiles = sc.tiles ? sc.tiles(st, p) : []; } catch (e) { console.error(e); }
  try { ch = sc.charts ? sc.charts(st, p) || {} : {}; } catch (e) { console.error(e); }
  try { notes = sc.notes ? sc.notes(st, p) : ''; } catch (e) { console.error(e); }
  $('tiles').innerHTML = tilesHTML(tiles); $('tiles').hidden = !tiles.length;
  $('c1t').textContent = (ch.c1 && ch.c1.title) || '';
  const ok = (c) => c && (c.svg || (c.series && c.series.length));
  chartInto('ch1', 'cleg', 'ch1r', ok(ch.c1) ? ch.c1 : null, 'a');
  $('c2t').textContent = (ch.c2 && ch.c2.title) || '';
  chartInto('ch2', 'cleg2', 'ch2r', ok(ch.c2) ? Object.assign({ w: 560, h: 270 }, ch.c2) : null, 'b');
  $('notes').innerHTML = notes;
  $('ch2').closest('.f2row').classList.toggle('solo', !ok(ch.c2));
  $('ch1').closest('.chart').hidden = !ok(ch.c1);
}
function theoryHTML(th) {
  const ax = th.ax && th.ax.length ? `<h3 class="h" style="margin-top:14px">${th.axTitle || 'Checks on your data'}</h3><div class="tscroll"><table class="ktab ax"><tr><th>Check</th><th>Statement</th><th>With your numbers</th><th></th></tr>${th.ax.map((a) => `<tr><td>${a[0]}</td><td class="st">${a[1]}</td><td class="v">${a[2]}</td><td class="${a[3] === true ? 'ok' : a[3] === false ? 'bad' : 'na'}">${a[3] === true ? '✓ holds' : a[3] === false ? '✗ fails' : a[3] || ''}</td></tr>`).join('')}</table></div>` : '';
  const der = (th.der || []).map((d) => `<div class="rc"${d.c ? ` style="border-left-color:${d.c}"` : ''}><div class="rc-h">${d.h}</div><ol class="der">${d.li.map((x) => `<li>${x}</li>`).join('')}</ol></div>`).join('');
  const ex = th.ex ? `<h3 class="h" style="margin-top:14px">${th.exTitle || 'Where it works and where it struggles'}</h3><div class="exs"><div class="lc"><h3>${(th.exT || ['Works well'])[0]}</h3><ul>${th.ex[0].map((x) => `<li>${x}</li>`).join('')}</ul></div><div class="lc"><h3>${(th.exT || ['', 'Struggles'])[1]}</h3><ul>${th.ex[1].map((x) => `<li>${x}</li>`).join('')}</ul></div></div>` : '';
  return { ax, der, ex };
}
function updFig3() {
  const sc = CUR.sc; if (!sc) return;
  if (!sc.theory) { $('f3').innerHTML = '<p class="hint">No worked steps for this topic yet.</p>'; return; }
  let th; try { th = sc.theory(CUR.st, CUR.p); } catch (e) { console.error(e); $('f3').innerHTML = `<p class="bad-t">${esc(e.message)}</p>`; return; }
  const h = theoryHTML(th);
  $('f3').innerHTML = `<div class="f3"><div><h3 class="h">${th.defTitle || 'The method'}</h3><div class="mathbox">${th.def}</div>${h.ax}${h.ex}</div><div><h3 class="h">${th.derTitle || 'Step by step, with your numbers'}</h3>${h.der}</div></div>`;
}

/* ---------- top bar ---------- */
function applyTheme(v) {
  const r = document.documentElement;
  if (v === 'auto') delete r.dataset.theme; else r.dataset.theme = v;
  $('themeSeg').querySelectorAll('.seg-b').forEach((b) => b.classList.toggle('on', b.dataset.v === v));
  lsSet('mlx-theme', v); themeChanged();
}
function themeChanged() { CUR.htmlLast = null; if (VW.map) { VW.map._rc = {}; VW.side._rc = {}; } if (VW.v3) { VW.v3.key = null; if (VW.v3.ok && VW.v3.scene.fog) VW.v3.scene.fog.color = new THREE.Color(cssv('--v3bg2')); } if (CUR.sc && CUR.sc.onTheme) CUR.sc.onTheme(CUR.st); dirty(true); }
function saveHash() {
  if (!S || !CUR.sc) return;
  const sc = CUR.sc, kept = {};
  if (sc.keep) for (const k of sc.keep) if (CUR.st[k] !== undefined) kept[k] = CUR.st[k];
  const pbs = {}; for (const k of scKinds(sc)) pbs[k] = PB.src[k] === 'my' || PB.src[k] === 'link' ? PB.cur[k] : PB.src[k];
  const st = { s: sc.id, p: S.pp[sc.id], k: sc.keep ? kept : undefined, v: S.view[sc.id], b: pbs };
  clearTimeout(saveHash.t);
  saveHash.t = setTimeout(() => { try { const s = btoa(unescape(encodeURIComponent(JSON.stringify(st)))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, ''); history.replaceState(null, '', '#s=' + s); } catch (e) { /* ignore */ } }, 200);
}
function loadHash() {
  const m = /#s=([\w-]+)/.exec(location.hash); if (!m) return null;
  try {
    const st = JSON.parse(decodeURIComponent(escape(atob(m[1].replace(/-/g, '+').replace(/_/g, '/')))));
    if (!SCN[st.s]) return null;
    if (st.p) S.pp[st.s] = st.p; if (st.v) S.view[st.s] = st.v;
    if (st.b) for (const k in st.b) if (FIX[k]) { if (typeof st.b[k] === 'string') pbLoad(k, st.b[k]); else pbLoad(k, null, st.b[k]); }
    return st;
  } catch (e) { return null; }
}
function canvasesNow() {
  const out = [];
  if (CUR.panes.includes('map') && !$('paneMap').hidden) out.push($('mapCv'));
  if (CUR.panes.includes('3d') && VW.v3 && VW.v3.ok && !$('pane3d').hidden) { VW.v3.need = true; VW.v3.render(); out.push(VW.v3.renderer.domElement); }
  if (CUR.panes.includes('side') && !$('paneSide').hidden) out.push($('sideCv'));
  return out;
}
function composite(bg) {
  render(); const cvs = canvasesNow(); if (!cvs.length) return null;
  const H = Math.max(...cvs.map((c) => c.height)), W = cvs.reduce((s, c) => s + c.width, 0) + 8 * (cvs.length - 1);
  const out = document.createElement('canvas'); out.width = W; out.height = H; const g = out.getContext('2d');
  g.fillStyle = bg || T0().field; g.fillRect(0, 0, W, H);
  let x = 0; for (const c of cvs) { if (c === VW.v3?.renderer?.domElement) { g.fillStyle = cssv('--v3bg') || '#eef3e9'; g.fillRect(x, 0, c.width, H); } g.drawImage(c, x, (H - c.height) / 2); x += c.width + 8; }
  return out;
}
function savePNG() { const cv = composite(); if (!cv) { toast('Nothing to save in this view'); return; } cv.toBlob((b) => download(`ml-${CUR.sc.id}.png`, b, 'image/png')); }
function bindTop() {
  $('themeSeg').onclick = (e) => { const b = e.target.closest('.seg-b'); if (b) applyTheme(b.dataset.v); };
  $('linkBtn').onclick = () => { saveHash(); setTimeout(() => navigator.clipboard.writeText(location.href).then(() => toast('Link copied: it reopens this topic and its settings'), () => toast('Copy the address bar to share')), 260); };
  $('pngBtn').onclick = savePNG;
  $('repBtn').onclick = () => $('fig5').scrollIntoView({ behavior: 'smooth' });
  $('playBtn').onclick = () => { const sc = CUR.sc; if (!sc.anim) return; if (CUR.st.done) { restart(true); return; } PLAY = !PLAY; updPlay(); if (!PLAY) updFig3(); dirty(); };
  $('stepBtn').onclick = stepOnce;
  $('restartBtn').onclick = () => restart(PLAY);
  $('endBtn').onclick = runToEnd;
  const sp = $('speed'); sp.value = S.speed; sp.oninput = () => { S.speed = +sp.value; updSpeedLabel(); }; updSpeedLabel();
  $('csvBtn').onclick = () => { const sc = CUR.sc; const csv = sc.csv ? sc.csv(CUR.st, CUR.p) : 'quantity,value,detail\n' + (sc.tiles ? sc.tiles(CUR.st, CUR.p) : []).map((t) => [t.l, t.v, t.s || ''].map((x) => '"' + String(x).replace(/<[^>]+>/g, '').replace(/"/g, '""') + '"').join(',')).join('\n'); download(`ml-${sc.id}.csv`, csv, 'text/csv'); };
  $('caseSel').onchange = () => { const c = CASES.find((x) => x.id === $('caseSel').value); if (c) applyCase(c); };
  $('caseReset').onclick = () => { const c = CASES.find((x) => x.id === $('caseSel').value); if (c) applyCase(c); else { S.pp[CUR.sc.id] = {}; CUR.note = null; loadScene(CUR.sc.id); } };
  document.addEventListener('keydown', (e) => {
    if (e.target.closest('input, textarea, select')) return;
    if (e.key === ' ') { e.preventDefault(); $('playBtn').click(); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); stepOnce(); }
    else if (e.key === 'r' || e.key === 'R') restart();
    else if (e.key === 'e' || e.key === 'E') runToEnd();
  });
  /* a focused button would otherwise be clicked again when Space is released (Restart right after Play) */
  document.addEventListener('keyup', (e) => { if (e.key === ' ' && !e.target.closest('input, textarea, select')) e.preventDefault(); });
}
function applyCase(c) {
  const sc0 = SCN[c.sid];
  S.pp[c.sid] = Object.assign({}, c.p || {});
  for (const k of scKinds(sc0)) if (!(c.pb && c.pb[k])) pbLoad(k, (sc0.dex && sc0.dex[k]) || (exList(k)[0] || {}).id);
  if (c.pb) for (const k in c.pb) pbLoad(k, c.pb[k]);
  if (c.prep) for (const k in c.prep) { try { c.prep[k](pb(k)); PB.cur[k] = FIX[k](PB.cur[k]); } catch (e) { console.error(e); } }
  if (c.view) S.view[c.sid] = c.view;
  if (c.speed !== undefined) { S.speed = c.speed; $('speed').value = S.speed; }
  $('caseSel').value = c.id;
  CUR.note = `<b>${esc(c.title)}.</b> ${c.note}`;
  CUR.xid = c.id;
  loadScene(c.sid, { keep: c.keep });
  updSpeedLabel();
  if (c.play && CUR.sc.anim) { PLAY = true; updPlay(); }
}
function buildCases() {
  const groups = FAMS.map((f) => ({ f, list: CASES.filter((c) => SCN[c.sid] && SCN[c.sid].fam === f.id) })).filter((g) => g.list.length);
  $('caseSel').innerHTML = '<option value="">Choose a ready-made case…</option>' + groups.map((g) => `<optgroup label="${esc(g.f.full)}">${g.list.map((c) => `<option value="${c.id}">${esc(c.title)}</option>`).join('')}</optgroup>`).join('');
}


