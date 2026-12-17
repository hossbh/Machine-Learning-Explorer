/* =====================================================================
   Start
   ===================================================================== */
function init() {
  S = defaultState();
  const th = lsGet('mlx-theme') || 'auto';
  if (th !== 'auto') document.documentElement.dataset.theme = th;
  $('themeSeg').querySelectorAll('.seg-b').forEach((b) => b.classList.toggle('on', b.dataset.v === th));
  for (let i = FAMS.length - 1; i >= 0; i--) if (!SCENES.some((s) => s.fam === FAMS[i].id)) FAMS.splice(i, 1);
  buildFamSeg(); buildCases(); bindSetup(); bindEditor(); bindStage(); bindTop(); buildLearn(); buildTree();
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (!document.documentElement.dataset.theme) themeChanged(); });
  const hc = /#case=([\w-]+)/.exec(location.hash), shot = /[#&]shot=1/.test(location.hash), end = /[#&]end=1/.test(location.hash);
  if (shot) document.body.classList.add('shot');
  if (/[#&]shot=3/.test(location.hash)) document.body.classList.add('shot', 'shot3');
  const ht = /[#&]theme=(dark|light)/.exec(location.hash); if (ht) document.documentElement.dataset.theme = ht[1];
  const c0 = hc && CASES.find((x) => x.id === hc[1]);
  const adv = /[#&]adv=(\d+)/.exec(location.hash);
  if (c0) {
    applyCase(c0);
    if (adv) { PLAY = false; const sc = CUR.sc; for (let i = 0; i < +adv[1] && !CUR.st.done; i++) { if (sc.anim === 'step') { if (sc.step(CUR.st, CUR.p) === false) CUR.st.done = true; } else if (sc.anim === 'time') { if (sc.tick(CUR.st, CUR.p, 0.05) === false) CUR.st.done = true; } } updPlay(); dirty(true); updFig3(); }
    else if (end) { PLAY = false; updPlay(); setTimeout(runToEnd, 60); }
  }
  else { const h = loadHash(); if (h) loadScene(h.s, { keep: h.k }); else { const c = CASES.find((x) => x.id === LANDING) || CASES[0]; if (c) applyCase(c); else loadScene(SCENES[0].id); } }
  /* canvas text in the 3-D view uses the web fonts: redraw once they have loaded */
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (VW.v3) VW.v3.key = null; CUR.htmlLast = null; dirty(true); });
  requestAnimationFrame(frame);
  /* a small hook for automated checks: every topic can be opened and stepped from the console */
  window.MLX = { pb: (k) => pb(k), pbUse, PB, x: (src) => eval(src), scenes: () => SCENES.map((s) => s.id), cases: () => CASES.map((c) => c.id), open: (id) => loadScene(id), openCase: (id) => applyCase(CASES.find((c) => c.id === id)), step: (n = 1) => { for (let i = 0; i < n; i++) stepOnce(); }, cur: () => CUR, check() { render(); updFig2(); updFig3(); return { scene: CUR.sc.id, f3: $('f3').textContent.length, tiles: $('tiles').children.length, html: $('htmlBox').textContent.length, err: /Error|undefined|NaN/.test($('f3').textContent + $('tiles').textContent + $('htmlBox').textContent + $('notes').textContent) }; } };
}
init();
