/* =====================================================================
   More 3-D helpers for the Logic Explorer: text cards, glows, arcs with
   arrowheads, self-loops, boxes, cylinders, flat text and fog
   ===================================================================== */
function roundRect(c, x, y, w, h, r) { c.beginPath(); c.moveTo(x + r, y); c.lineTo(x + w - r, y); c.quadraticCurveTo(x + w, y, x + w, y + r); c.lineTo(x + w, y + h - r); c.quadraticCurveTo(x + w, y + h, x + w - r, y + h); c.lineTo(x + r, y + h); c.quadraticCurveTo(x, y + h, x, y + h - r); c.lineTo(x, y + r); c.quadraticCurveTo(x, y, x + r, y); c.closePath(); }
const V3F = { ui: (px, w = 650) => `${w} ${px}px Archivo, Arial, sans-serif`, math: (px) => `italic ${px}px "STIX Two Text", "Times New Roman", serif`, mono: (px) => `${px}px ui-monospace, Consolas, monospace`, serif: (px) => `${px}px "STIX Two Text", "Times New Roman", serif` };

/* a card: a camera-facing sprite with a rounded box and one or more lines of text */
View3D.prototype.card = function (g, lines, p, o = {}) {
  const L = (Array.isArray(lines) ? lines : [lines]).filter((s) => s !== null && s !== undefined && s !== '');
  const dark = isDark(), fs = o.fs || 40, pad = o.pad ?? 14, lh = fs * 1.22;
  const fonts = L.map((_, i) => (i === 0 ? (o.font || (o.math ? V3F.math(fs) : V3F.ui(fs, o.weight || 650))) : (o.font2 || V3F.ui(Math.round(fs * 0.72), 450))));
  const cv = document.createElement('canvas'), cx = cv.getContext('2d');
  let w = 0; L.forEach((s, i) => { cx.font = fonts[i]; w = Math.max(w, cx.measureText(s).width); });
  const hs = L.map((_, i) => (i === 0 ? lh : lh * 0.74)), H = hs.reduce((a, b) => a + b, 0) + pad * 1.2, W = Math.ceil(w + pad * 2);
  cv.width = W + 8; cv.height = Math.ceil(H) + 8;
  const bg = o.bg ?? (dark ? 'rgba(43,52,66,.93)' : 'rgba(255,255,255,.92)'), bd = o.border ?? css3(o.color ?? (dark ? '#9aa5b5' : '#66726a'));
  if (o.box !== false) { roundRect(cx, 4, 4, W, H, o.radius ?? 10); cx.fillStyle = bg; cx.fill(); cx.lineWidth = o.lw ?? 3; cx.strokeStyle = bd; cx.stroke(); }
  if (o.stripe) { cx.save(); roundRect(cx, 4, 4, W, H, o.radius ?? 10); cx.clip(); cx.fillStyle = css3(o.stripe); cx.fillRect(4, 4, 9, H); cx.restore(); }
  let y = 4 + pad * 0.6; cx.textBaseline = 'middle'; cx.textAlign = o.align === 'left' ? 'left' : 'center';
  L.forEach((s, i) => {
    cx.font = fonts[i]; const yy = y + hs[i] / 2, xx = o.align === 'left' ? 4 + pad + (o.stripe ? 6 : 0) : 4 + W / 2;
    if (o.box === false) { cx.lineWidth = 10; cx.strokeStyle = dark ? 'rgba(29,36,48,.85)' : 'rgba(255,255,255,.88)'; cx.strokeText(s, xx, yy); }
    cx.fillStyle = i === 0 ? css3(o.color ?? (dark ? '#eef2f7' : '#18211b')) : css3(o.color2 ?? (dark ? '#c4ccd8' : '#445047')); cx.fillText(s, xx, yy); y += hs[i];
  });
  const tex = new THREE.CanvasTexture(cv); tex.minFilter = THREE.LinearFilter; tex.anisotropy = 2;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: !!o.depth, depthWrite: false, transparent: true, opacity: o.opacity ?? 1 }));
  const s = (o.size || 1) * 0.0026; sp.scale.set(cv.width * s, cv.height * s, 1); sp.position.set(p[0], p[1], p[2]);
  if (o.center) sp.center.set(o.center[0], o.center[1]);
  sp.renderOrder = o.order ?? 22; if (o.pick !== undefined) sp.userData.pick = o.pick; g.add(sp); return sp;
};
/* a soft glowing halo (additive in the dark theme) */
const GLOWTEX = {};
function glowTex(col) {
  const key = col + isDark(); if (GLOWTEX[key] && GLOWTEX[key].image) return GLOWTEX[key];
  const cv = document.createElement('canvas'); cv.width = cv.height = 128; const c = cv.getContext('2d'), gr = c.createRadialGradient(64, 64, 0, 64, 64, 64), rgb = hexRGB(css3(col));
  gr.addColorStop(0, `rgba(${rgb},0.9)`); gr.addColorStop(0.25, `rgba(${rgb},0.45)`); gr.addColorStop(1, `rgba(${rgb},0)`); c.fillStyle = gr; c.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(cv); t.userData = { shared: true }; GLOWTEX[key] = t; return t;
}
View3D.prototype.glow = function (g, p, r, col, o = {}) {
  const m = new THREE.SpriteMaterial({ map: glowTex(css3(col)), depthWrite: false, transparent: true, opacity: o.opacity ?? (isDark() ? 0.85 : 0.55), blending: isDark() ? THREE.AdditiveBlending : THREE.NormalBlending });
  const sp = new THREE.Sprite(m); sp.scale.set(r * 2, r * 2, 1); sp.position.set(p[0], p[1], p[2]); sp.renderOrder = o.order ?? 5; g.add(sp); return sp;
};
/* a curved arc from a to b, lifted along `up` (or bent sideways), optional arrowhead; trims keep it off the end nodes */
View3D.prototype.arc = function (g, a, b, col, o = {}) {
  const d = vsub(b, a), L = norm(d); if (!(L > 1e-6)) return null;
  let up = o.up || [0, 0, 1]; const k = o.lift ?? 0.25 * L;
  if (Math.abs(dot(unit(d), unit(up))) > 0.98) up = [1, 0, 0];
  const nrm = unit(vsub(up, vscale(unit(d), dot(up, unit(d))))), c = vadd(vscale(vadd(a, b), 0.5), vscale(nrm, k));
  const N = o.n || 28, pts = [];
  for (let i = 0; i <= N; i++) { const t = i / N, u = 1 - t; pts.push([u * u * a[0] + 2 * u * t * c[0] + t * t * b[0], u * u * a[1] + 2 * u * t * c[1] + t * t * b[1], u * u * a[2] + 2 * u * t * c[2] + t * t * b[2]]); }
  const ta = o.trimA ?? o.trim ?? 0, tb = o.trimB ?? o.trim ?? 0;
  const keep = pts.filter((q) => dist(q, a) >= ta && dist(q, b) >= tb);
  if (keep.length < 2) return null;
  const grp = new THREE.Group();
  if (o.head !== false && o.arrow !== false) {
    const e = keep[keep.length - 1], f = keep[keep.length - 2], dir = unit(vsub(e, f)), hl = o.hl || (o.r ? o.r * 7 : 0.09), hr = o.hr || (o.r ? o.r * 2.6 : 0.035);
    const base = vsub(e, vscale(dir, hl)); keep[keep.length - 1] = base;
    const cone = new THREE.Mesh(new THREE.ConeGeometry(hr, hl, 14), this.mat(col, o)); cone.position.set(base[0] + (dir[0] * hl) / 2, base[1] + (dir[1] * hl) / 2, base[2] + (dir[2] * hl) / 2);
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(dir[0], dir[1], dir[2])); grp.add(cone);
  }
  this.curve(grp, keep, col, o);
  if (o.pick !== undefined) grp.userData.pick = o.pick;
  g.add(grp); return grp;
};
/* a self-loop on a node at p (radius rn), pointing outward along dir */
View3D.prototype.loop = function (g, p, rn, col, o = {}) {
  const dir = unit(o.dir || [0, 0, 1]), side = unit(Math.abs(dir[2]) > 0.9 ? cross3(dir, [1, 0, 0]) : cross3(dir, [0, 0, 1])), R = o.R || rn * 0.9;
  const c = vadd(p, vscale(dir, rn + R * 0.75)), pts = [];
  for (let i = 0; i <= 40; i++) { const a = -Math.PI * 0.62 + (i / 40) * Math.PI * 2 * 0.81; pts.push(vadd(c, vadd(vscale(dir, -Math.cos(a) * R), vscale(side, Math.sin(a) * R)))); }
  const grp = new THREE.Group(), e = pts[pts.length - 1], f = pts[pts.length - 3], dd = unit(vsub(e, f)), hl = o.hl || 0.08, hr = o.hr || 0.032;
  this.curve(grp, pts.slice(0, -1), col, o);
  const cone = new THREE.Mesh(new THREE.ConeGeometry(hr, hl, 12), this.mat(col, o)); cone.position.set(e[0], e[1], e[2]); cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(dd[0], dd[1], dd[2])); grp.add(cone);
  if (o.pick !== undefined) grp.userData.pick = o.pick;
  g.add(grp); return grp;
};
View3D.prototype.box = function (g, p, s, col, o = {}) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(s[0], s[1], s[2]), this.mat(col, o)); m.position.set(p[0], p[1], p[2]);
  if (o.rotZ) m.rotation.z = o.rotZ;
  if (o.edges) { const e = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: new THREE.Color(o.edges), transparent: true, opacity: o.edgeOp ?? 0.6 })); m.add(e); }
  if (o.pick !== undefined) m.userData.pick = o.pick; g.add(m); return m;
};
View3D.prototype.cyl = function (g, a, b, r, col, o = {}) {
  const d = vsub(b, a), L = norm(d); if (!(L > 1e-6)) return null;
  const m = new THREE.Mesh(new THREE.CylinderGeometry(o.r2 ?? r, r, L, o.seg || 16, 1, !!o.open), this.mat(col, o)); const u = unit(d);
  m.position.set((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2); m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(u[0], u[1], u[2]));
  if (o.pick !== undefined) m.userData.pick = o.pick; g.add(m); return m;
};
/* text painted on a flat plane (not camera-facing): normal n, in-plane up direction `up`, width w (world units) */
View3D.prototype.flatText = function (g, text, p, o = {}) {
  const fs = o.fs || 64, font = o.font || (o.math ? V3F.math(fs) : V3F.ui(fs, o.weight || 650)), cv = document.createElement('canvas'), cx = cv.getContext('2d'); cx.font = font;
  const lines = String(text).split('\n'); let w = 0; for (const s of lines) w = Math.max(w, cx.measureText(s).width);
  cv.width = Math.ceil(w + 24); cv.height = Math.ceil(fs * 1.25 * lines.length + 16); cx.font = font; cx.textAlign = 'center'; cx.textBaseline = 'middle';
  if (o.bg) { cx.fillStyle = o.bg; roundRect(cx, 1, 1, cv.width - 2, cv.height - 2, 10); cx.fill(); }
  cx.fillStyle = css3(o.color ?? (isDark() ? '#eef2f7' : '#18211b'));
  lines.forEach((s, i) => cx.fillText(s, cv.width / 2, 8 + fs * 1.25 * (i + 0.5)));
  const tex = new THREE.CanvasTexture(cv); tex.minFilter = THREE.LinearFilter; tex.anisotropy = 4;
  const W = o.w || (cv.width / fs) * (o.h || 0.2), H = (W * cv.height) / cv.width;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(W, H), new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, side: THREE.DoubleSide, opacity: o.opacity ?? 1 }));
  const n = unit(o.normal || [0, 0, 1]); let up = o.up || [0, 1, 0]; up = unit(vsub(up, vscale(n, dot(up, n)))); const x = cross3(up, n);
  const M = new THREE.Matrix4().makeBasis(new THREE.Vector3(...x), new THREE.Vector3(...up), new THREE.Vector3(...n)); m.quaternion.setFromRotationMatrix(M);
  m.position.set(p[0], p[1], p[2]); m.renderOrder = o.order ?? 12; if (o.pick !== undefined) m.userData.pick = o.pick; g.add(m); return m;
};
View3D.prototype.disc = function (g, p, r, col, o = {}) {
  const m = new THREE.Mesh(o.r0 ? new THREE.RingGeometry(o.r0, r, o.seg || 64) : new THREE.CircleGeometry(r, o.seg || 64), this.mat(col, o)); m.position.set(p[0], p[1], p[2]);
  if (o.normal) { const n = unit(o.normal); m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(n[0], n[1], n[2])); }
  if (o.pick !== undefined) m.userData.pick = o.pick; g.add(m); return m;
};
View3D.prototype.torus = function (g, p, R, r, col, o = {}) {
  const m = new THREE.Mesh(new THREE.TorusGeometry(R, r, o.rs || 12, o.ts || 64), this.mat(col, o)); m.position.set(p[0], p[1], p[2]);
  if (o.normal) { const n = unit(o.normal); m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(n[0], n[1], n[2])); }
  if (o.pick !== undefined) m.userData.pick = o.pick; g.add(m); return m;
};
View3D.prototype.setFog = function (near, far) { this.scene.fog = near ? new THREE.Fog(new THREE.Color(cssv('--v3bg2') || '#d9e3d2'), near, far) : null; };
View3D.prototype.flyTo = function (o) { this.fly = Object.assign({}, o); this.need = true; };
/* a pick-able node: a ball with optional glow and a card label */
View3D.prototype.node = function (g, p, r, col, o = {}) {
  const b = this.ball(g, p, r, col, Object.assign({ shine: 70 }, o)); if (o.pick !== undefined) b.userData.pick = o.pick;
  if (o.glow) this.glow(g, p, r * (o.glowR || 3.2), col, { opacity: o.glowOp });
  if (o.ring) this.torus(g, p, r * 1.45, r * 0.12, o.ring, { normal: o.ringN || [0, 0, 1] });
  return b;
};
/* layouts: circle, grid and a few-step force layout for small graphs in 3-D */
function layoutCircle(n, R = 1.6, z = 0, a0 = Math.PI / 2) { return range(n).map((i) => [R * Math.cos(a0 + (i * TAU) / n), R * Math.sin(a0 + (i * TAU) / n), z]); }
function layoutForce(n, edges, seed = 1, o = {}) {
  const rng = makeRng(seed), P = range(n).map(() => [rng.uni(-1, 1), rng.uni(-1, 1), o.flat ? 0 : rng.uni(-1, 1)]), K = o.k || 1.1;
  for (let it = 0; it < (o.iters || 300); it++) {
    const F = range(n).map(() => [0, 0, 0]), temp = 0.12 * (1 - it / (o.iters || 300)) + 0.004;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const d = vsub(P[i], P[j]), L = Math.max(0.05, norm(d)), f = (K * K) / L; for (let k = 0; k < 3; k++) { F[i][k] += (d[k] / L) * f; F[j][k] -= (d[k] / L) * f; } }
    for (const [a, b] of edges) { if (a === b) continue; const d = vsub(P[a], P[b]), L = Math.max(0.05, norm(d)), f = (L * L) / K; for (let k = 0; k < 3; k++) { F[a][k] -= (d[k] / L) * f; F[b][k] += (d[k] / L) * f; } }
    for (let i = 0; i < n; i++) { for (let k = 0; k < 3; k++) F[i][k] -= P[i][k] * 0.05; const L = norm(F[i]) || 1; for (let k = 0; k < (o.flat ? 2 : 3); k++) P[i][k] += (F[i][k] / L) * Math.min(L, temp); }
  }
  const c = [0, 1, 2].map((k) => mean(P.map((q) => q[k]))), s = Math.max(1e-6, ...P.map((q) => norm(vsub(q, c))));
  return P.map((q) => vscale(vsub(q, c), (o.R || 1.6) / s));
}
/* a layered tree layout in 3-D: children spread on circles of the next level (a cone tree) or in a plane */
function layoutTree(root, kids, o = {}) {
  const pos = new Map(), dz = o.dz ?? 0.9, plane = o.plane !== false;
  const width = new Map(); const W = (n) => { const ks = kids(n); const w = ks.length ? ks.reduce((s, k) => s + W(k), 0) : 1; width.set(n, w); return w; }; W(root);
  const place = (n, x0, depth) => { const w = width.get(n); pos.set(n, [x0 + w / 2, 0, -depth * dz]); let x = x0; for (const k of kids(n)) { place(k, x, depth + 1); x += width.get(k); } };
  place(root, 0, 0);
  const tw = width.get(root), sx = (o.w || 4) / Math.max(1, tw);
  for (const [n, q] of pos) { q[0] = (q[0] - tw / 2) * sx; if (!plane) { /* bend the plane into a shallow arc for depth */ const a = q[0] / (o.w || 4); q[1] = -Math.cos(a * 2.2) * 0.9 + 0.9; } }
  return pos;
}
