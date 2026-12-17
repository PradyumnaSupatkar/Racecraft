// Racecraft viewer: the same AI driver at several points of its training, racing on one circuit.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const COLORS = ["#8d99a6", "#e7a21a", "#d2402b", "#2f6fd0", "#0fa36b"];
const st = { doc: null, cars: [], sel: 0, t: 0, end: 1, play: true, rate: 1, cam: "chase", live: false, race: false, cmp: false, field: 2, nlap: 1, status: null };
const REAL = "#e0701a", AI = "#2f6fd0";      // Overtakes mode: real passes, simulated passes

const renderer = new THREE.WebGLRenderer({ canvas: $("scene"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
const scene = new THREE.Scene();
scene.background = new THREE.Color("#b9d3e0");
scene.fog = new THREE.Fog("#b9d3e0", 500, 3200);
const camera = new THREE.PerspectiveCamera(50, 1, 0.3, 9000);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enabled = false;
orbit.maxPolarAngle = 1.5;
scene.add(new THREE.HemisphereLight("#dcefff", "#5d7a48", 1.5));
const sun = new THREE.DirectionalLight("#fff1d6", 2.8);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70, near: 1, far: 500 });
scene.add(sun, sun.target);
let world = null;

// height of the road at distance d (m) along the lap, and at a map point
const road = (d, s = st.doc) => { if (!s.z) return 0; const n = s.z.length, f = (((d % s.L) + s.L) % s.L) / s.L * n, i = Math.floor(f) % n, u = f - Math.floor(f); return s.z[i] + (s.z[(i + 1) % n] - s.z[i]) * u; };
const climb = (d) => (road(d + 4) - road(d - 4)) / 8;
const P = (x, y, h = 0) => new THREE.Vector3(x, h, -y);      // simulator plane -> three.js
const std = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.9, ...o });

function rng(seed) { return () => (seed = (seed * 16807) % 2147483647) / 2147483647; }

// a strip between two offsets from the centreline (metres, left positive); drop: how far below the road its outer side a lies
function strip(d, a, b, y, mat, color, drop = 0) {
  const n = d.cx.length, pos = [], idx = [], col = [], c = new THREE.Color();
  for (let i = 0; i <= n; i++) {
    const j = i % n, nx = -Math.sin(d.psi[j]), ny = Math.cos(d.psi[j]);
    for (const [side, reach] of [a(j), b(j)].entries()) {
      let o = reach;
      const K = d.k[j];      // never reach past the corner's centre, or the strip folds over itself
      if (o * K > 0) o = Math.sign(o) * Math.min(Math.abs(o), 0.88 / Math.abs(K));
      pos.push(d.cx[j] + nx * o, y + (d.z ? d.z[j] : 0) - (side ? 0 : typeof drop === "function" ? drop(j) : drop), -(d.cy[j] + ny * o));
    }
    if (color) { c.set(color(j)); col.push(c.r, c.g, c.b, c.r, c.g, c.b); }
    if (i < n) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  if (color) g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  mat.side = THREE.DoubleSide;
  if (color) mat.vertexColors = true;
  const m = new THREE.Mesh(g, mat);
  m.receiveShadow = true;
  return m;
}

// asphalt and grass grain drawn once on a canvas
function grain(base, spread, rep) {
  const c = document.createElement("canvas"); c.width = c.height = 256;
  const x = c.getContext("2d"), im = x.createImageData(256, 256), r = rng(7), b = new THREE.Color(base);
  for (let i = 0; i < im.data.length; i += 4) {
    const k = 1 + (r() - 0.5) * spread;
    im.data[i] = b.r ** (1 / 2.2) * 255 * k; im.data[i + 1] = b.g ** (1 / 2.2) * 255 * k; im.data[i + 2] = b.b ** (1 / 2.2) * 255 * k; im.data[i + 3] = 255;
  }
  x.putImageData(im, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(rep, rep); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}

// Land around the circuit: a height field that takes the height of the nearby road, a little below it, and
// levels out far away. The verge strips along the road reach down into it.
function land(d, box) {
  const n = d.cx.length, T = [];
  for (let i = 0; i < n; i += 4) T.push([d.cx[i], d.cy[i], d.z ? d.z[i] : 0]);
  const mean = T.reduce((s, t) => s + t[2], 0) / T.length;
  const height = (x, y) => {
    let W = 1e-7, H = 1e-7 * mean, near = 1e9, cap = 1e9;      // cap: no road may be buried, whichever one passes here
    for (const [a, b, z] of T) { const q = (x - a) ** 2 + (y - b) ** 2, w = 1 / (q + 150) ** 2; W += w; H += w * z; if (q < near) near = q; cap = Math.min(cap, z - 0.35 + 0.4 * Math.max(0, Math.sqrt(q) - 12)); }
    const r = Math.sqrt(near), far = Math.min(1, Math.max(0, (r - 250) / 500));
    return Math.min((H / W) * (1 - far) + mean * far - 0.35, cap);
  };
  const axis = (a, b) => { const v = [a - 6000, a - 1500, a - 700]; for (let x = a - 420; x <= b + 420; x += 14) v.push(x); return v.concat([b + 700, b + 1500, b + 6000]); };
  const X = axis(box[0], box[1]), Y = axis(box[2], box[3]), pos = [], uv = [], idx = [];
  Y.forEach((y) => X.forEach((x) => { pos.push(x, height(x, y), -y); uv.push(x / 13, y / 13); }));
  for (let j = 0; j < Y.length - 1; j++) for (let i = 0; i < X.length - 1; i++) { const a = j * X.length + i, b = a + X.length; idx.push(a, a + 1, b, a + 1, b + 1, b); }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals();
  const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map: grain("#6f9150", 0.22, 1), roughness: 1 }));
  m.receiveShadow = true;
  return { mesh: m, height };
}

function buildWorld(d) {
  const g = new THREE.Group(), n = d.cx.length;
  const X0 = Math.min(...d.cx), X1 = Math.max(...d.cx), Y0 = Math.min(...d.cy), Y1 = Math.max(...d.cy);
  d.box = [X0, X1, Y0, Y1];
  const ground = land(d, d.box);
  g.add(ground.mesh);
  const wl = (i) => d.wl[i], wr = (i) => -d.wr[i];
  // how sharp the corner is nearby, so kerbs and run-off appear only at corners
  const sharp = d.k.map((_, i) => { let m = 0; for (let o = -12; o <= 12; o += 3) { const v = d.k[(i + o + n) % n]; if (Math.abs(v) > Math.abs(m)) m = v; } return m; });
  const run = sharp.map((k) => Math.min(16, Math.abs(k) * 900));
  const runS = run.map((_, i) => { let s = 0; for (let o = -20; o <= 20; o += 2) s += run[(i + o + n) % n]; return s / 21; });
  // where another part of the circuit passes close by (or underneath), the verge must not cover it
  const tight = d.cx.map((x, i) => { for (let j = 0; j < n; j += 4) { const o = Math.abs(((i - j + n * 1.5) % n) - n / 2); if (o > 60 && (d.cx[j] - x) ** 2 + (d.cy[j] - d.cy[i]) ** 2 < 2500) return 0; } return 1; });
  const verge = tight.map((_, i) => { let m = 1; for (let o = -10; o <= 10; o++) m = Math.min(m, tight[(i + o + n) % n]); return m; });
  const L1 = (i) => wl(i) + 1.5 + runS[i] * verge[i], R1 = (i) => wr(i) - 1.5 - runS[i] * verge[i], grass = () => new THREE.MeshStandardMaterial({ color: "#6b8a4e", roughness: 1 });
  g.add(strip(d, L1, R1, -0.05, std("#8e9387")));
  // the verge narrows on the inside of tight bends, where it would fold over itself, and where roads cross
  const width = (base, side) => { const w = d.k.map((k, i) => verge[i] * Math.min(16, k * side > 0 ? Math.max(0, 0.8 / Math.abs(k) - base(i) * side) : 16)); return w.map((_, i) => { let m = 16; for (let o = -14; o <= 14; o++) m = Math.min(m, w[(i + o + n) % n] + Math.abs(o) * 0.5); return m; }); };
  const wL = width(L1, 1), wR = width(R1, -1);
  g.add(strip(d, (i) => L1(i) + wL[i], L1, -0.06, grass(), null, (i) => wL[i] * 0.2), strip(d, (i) => R1(i) - wR[i], R1, -0.06, grass(), null, (i) => wR[i] * 0.2));
  const side = () => std("#7c8177");                                       // the sides of the road, seen at a bridge
  g.add(strip(d, (i) => L1(i) + 0.01, L1, -0.07, side(), null, 1.1), strip(d, (i) => R1(i) - 0.01, R1, -0.07, side(), null, 1.1));
  g.add(strip(d, wl, wr, 0, std("#3f4347", { roughness: 0.85 })));
  g.add(strip(d, wl, (i) => wl(i) - 0.22, 0.012, std("#f1f1ea")), strip(d, (i) => wr(i) + 0.22, wr, 0.012, std("#f1f1ea")));
  const kerb = (i) => (Math.abs(sharp[i]) > 1 / 220 ? 1.3 : 0), paint = (i) => (Math.floor(i / 2) % 2 ? "#f3f1ea" : "#c8321f");
  g.add(strip(d, (i) => wl(i) + kerb(i), wl, 0.02, std("#fff"), paint), strip(d, wr, (i) => wr(i) - kerb(i), 0.02, std("#fff"), paint));
  // DRS zones: a green line along both edges, and a board where the wing may open
  for (const [, a, m] of d.zones ?? []) {
    const ds = d.L / n, inside = (i) => (((i * ds - a) % d.L) + d.L) % d.L < m, w2 = (i) => (inside(i) ? 0.3 : 0);
    g.add(strip(d, (i) => wl(i) - 0.3, (i) => wl(i) - 0.3 - w2(i), 0.016, std("#17a34a")), strip(d, (i) => wr(i) + 0.3 + w2(i), (i) => wr(i) + 0.3, 0.016, std("#17a34a")));
    const i = Math.floor(a / ds) % n, c = document.createElement("canvas"); c.width = 256; c.height = 128;
    const x = c.getContext("2d"); x.fillStyle = "#128a52"; x.fillRect(0, 0, 256, 128); x.fillStyle = "#fff"; x.font = "bold 92px Segoe UI, sans-serif"; x.textAlign = "center"; x.fillText("DRS", 128, 97);
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
    const o = d.wr[i] + 4, b = new THREE.Mesh(new THREE.PlaneGeometry(3, 1.5), new THREE.MeshBasicMaterial({ map: t, side: THREE.DoubleSide }));
    b.position.copy(P(d.cx[i] + Math.sin(d.psi[i]) * o, d.cy[i] - Math.cos(d.psi[i]) * o, d.z[i] + 1.9)); b.rotation.y = d.psi[i] - Math.PI / 2; g.add(b);
    const post = new THREE.Mesh(new THREE.BoxGeometry(0.12, 2.4, 0.12), std("#20342a")); post.position.copy(b.position).setY(d.z[i] + 0.4); g.add(post);
  }
  // start line and gantry
  const s0 = new THREE.Group();
  const w = d.wl[0] + d.wr[0];
  for (let r = 0; r < 2; r++) for (let c = 0; c < 14; c++) {
    const q = new THREE.Mesh(new THREE.PlaneGeometry(0.7, w / 14), std((r + c) % 2 ? "#16181a" : "#f4f4f0"));
    q.rotation.x = -Math.PI / 2; q.position.set(r * 0.7, 0.02, (c + 0.5) * w / 14 - d.wl[0]); s0.add(q);
  }
  const steel = std("#20342a", { roughness: 0.5 });
  for (const z of [-d.wl[0] - 2, d.wr[0] + 2]) { const p = new THREE.Mesh(new THREE.BoxGeometry(0.5, 7, 0.5), steel); p.position.set(0, 3.5, z); p.castShadow = true; s0.add(p); }
  const beam = new THREE.Mesh(new THREE.BoxGeometry(0.8, 1.3, w + 4.5), steel); beam.position.set(0, 7, (d.wr[0] - d.wl[0]) / 2); beam.castShadow = true; s0.add(beam);
  // five start lights under the beam, and the places on the grid (two columns, 8 m apart)
  d.lamps = [-2, -1, 0, 1, 2].map((k) => { const b = new THREE.Mesh(new THREE.SphereGeometry(0.3, 14, 10), new THREE.MeshStandardMaterial({ color: "#2a0d0b", emissive: "#ff1a0a", emissiveIntensity: 0 })); b.position.set(-0.5, 5.9, (d.wr[0] - d.wl[0]) / 2 + k * 0.95); s0.add(b); return b; });
  s0.position.copy(P(d.cx[0], d.cy[0], d.z ? d.z[0] : 0)); s0.rotation.order = "YZX"; s0.rotation.y = d.psi[0];
  if (d.zones) for (let k = 0; k < 10; k++) {
    const back = 8 * (k + 1) - 0.2, i = (n - Math.round(back / (d.L / n))) % n, e = (k % 2 ? -1 : 1) * Math.min(3, 0.5 * Math.min(d.wl[i], d.wr[i])), white = std("#f1f1ea"), slot = new THREE.Group();
    for (const [x, z, a, b] of [[0, 0, 0.16, 2.6], [-0.7, 1.22, 1.5, 0.16], [-0.7, -1.22, 1.5, 0.16]]) { const q = new THREE.Mesh(new THREE.PlaneGeometry(a, b), white); q.rotation.x = -Math.PI / 2; q.position.set(x, 0.022, z); slot.add(q); }
    slot.position.copy(P(d.cx[i] - Math.sin(d.psi[i]) * e, d.cy[i] + Math.cos(d.psi[i]) * e, d.z[i])); slot.rotation.order = "YZX"; slot.rotation.y = d.psi[i]; slot.rotation.z = Math.atan(climb(i * d.L / n)); g.add(slot);
  }
  g.add(s0);
  // trees, kept clear of every part of the track
  const cell = 40, near = new Set();
  for (let i = 0; i < n; i += 4) for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) near.add(`${Math.floor(d.cx[i] / cell) + a},${Math.floor(d.cy[i] / cell) + b}`);
  const r = rng(91), spots = [];
  for (let tries = 0; spots.length < 2600 && tries < 30000; tries++) {
    const i = Math.floor(r() * n), side = r() < 0.5 ? 1 : -1, off = 45 + 260 * r() ** 1.8;
    const x = d.cx[i] - Math.sin(d.psi[i]) * off * side + (r() - 0.5) * 30, y = d.cy[i] + Math.cos(d.psi[i]) * off * side + (r() - 0.5) * 30;
    if (!near.has(`${Math.floor(x / cell)},${Math.floor(y / cell)}`)) spots.push([x, y, 0.7 + r() * 0.9, r(), ground.height(x, y)]);
  }
  const crown = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(3.6, 1), new THREE.MeshStandardMaterial({ roughness: 1, flatShading: true }), spots.length);
  const trunk = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.35, 0.5, 4, 5), std("#5b4632"), spots.length);
  const o = new THREE.Object3D(), c = new THREE.Color();
  spots.forEach(([x, y, s, h, z], i) => {
    o.position.copy(P(x, y, z + 5.6 * s)); o.scale.set(s, s * (1.1 + h * 0.5), s); o.rotation.y = h * 6; o.updateMatrix(); crown.setMatrixAt(i, o.matrix);
    crown.setColorAt(i, c.setHSL(0.25 + h * 0.07, 0.34, 0.24 + h * 0.1));
    o.position.y = z + 2 * s; o.updateMatrix(); trunk.setMatrixAt(i, o.matrix);
  });
  g.add(crown, trunk);
  return g;
}

// an original single-seater, about 5.4 m long, nose towards +x
function buildCar(color) {
  const car = new THREE.Group(), body = new THREE.Group();
  const paint = new THREE.MeshStandardMaterial({ color, roughness: 0.35, metalness: 0.15 }), carbon = std("#17191c", { roughness: 0.55 });
  const add = (geo, mat, x, y, z, parent = body) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = true; parent.add(m); return m; };
  const box = (x, y, z) => new THREE.BoxGeometry(x, y, z);
  // hull: outline seen from the side, extruded
  const s = new THREE.Shape();
  s.moveTo(-2.5, 0.2); s.lineTo(2.55, 0.2); s.quadraticCurveTo(2.7, 0.32, 2.5, 0.4); s.lineTo(0.9, 0.62); s.lineTo(0.55, 0.62); s.lineTo(0.1, 0.55); s.lineTo(-0.35, 0.95);
  s.quadraticCurveTo(-0.6, 1.02, -0.9, 0.92); s.lineTo(-2.5, 0.42);
  const hull = new THREE.ExtrudeGeometry(s, { depth: 0.46, bevelEnabled: true, bevelSize: 0.1, bevelThickness: 0.1, bevelSegments: 3 });
  add(hull, paint, 0, 0, -0.23);
  add(box(3.5, 0.06, 1.5), carbon, -0.5, 0.11, 0);
  for (const z of [-0.58, 0.58]) { const p = add(box(1.9, 0.42, 0.5), paint, -0.75, 0.36, z); p.rotation.z = 0.05; add(box(0.06, 0.3, 0.42), carbon, 0.22, 0.4, z); }
  add(box(0.5, 0.05, 1.95), paint, 2.55, 0.16, 0); add(box(0.28, 0.04, 1.9), carbon, 2.35, 0.27, 0);
  for (const z of [-0.97, 0.97]) { add(box(0.62, 0.3, 0.04), paint, 2.5, 0.26, z); }
  const flap = new THREE.Group(); flap.position.set(-2.72, 1.0, 0); body.add(flap);          // turns flat when DRS is open
  const blade = add(box(0.42, 0.04, 1.08), paint, 0.2, 0, 0, flap); add(box(0.25, 0.04, 1.1), carbon, -2.5, 0.8, 0);
  for (const z of [-0.56, 0.56]) add(box(0.62, 0.62, 0.04), carbon, -2.52, 0.72, z);
  const helmet = add(new THREE.SphereGeometry(0.15, 16, 12), std("#f2efe4", { roughness: 0.3 }), 0.28, 0.78, 0);
  const halo = add(new THREE.TorusGeometry(0.32, 0.035, 8, 20, Math.PI), carbon, 0.3, 0.84, 0); halo.rotation.set(Math.PI / 2, 0, -Math.PI / 2);
  add(box(0.04, 0.26, 0.05), carbon, 0.63, 0.72, 0);
  const lamp = add(box(0.05, 0.12, 0.16), new THREE.MeshStandardMaterial({ color: "#400", emissive: "#ff2a12", emissiveIntensity: 0 }), -2.68, 0.45, 0);
  car.add(body);
  const wheels = [], tyre = std("#1b1c1e"), rim = std(color, { roughness: 0.4 });
  for (const [x, z, w] of [[1.65, 0.78, 0.31], [1.65, -0.78, 0.31], [-1.75, 0.75, 0.4], [-1.75, -0.75, 0.4]]) {
    const hub = new THREE.Group(), spin = new THREE.Group();
    const t = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.36, w, 24), tyre); t.rotation.x = Math.PI / 2; t.castShadow = true;
    const r = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, w + 0.015, 6), rim); r.rotation.x = Math.PI / 2;
    spin.add(t, r); hub.add(spin); hub.position.set(x, 0.36, z); car.add(hub);
    const arm = add(box(0.06, 0.04, 0.7), carbon, x, 0.4, z * 0.5);
    wheels.push({ hub, spin, front: x > 0 });
  }
  car.rotation.order = "YZX";
  return { car, body, wheels, lamp, helmet, flap };
}

const TRAIL = 90;
function buildTrail() {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(TRAIL * 6), 3));
  g.setAttribute("color", new THREE.Float32BufferAttribute(new Float32Array(TRAIL * 6), 3));
  const idx = []; for (let i = 0; i < TRAIL - 1; i++) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
  g.setIndex(idx);
  const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.6, side: THREE.DoubleSide, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 }));
  m.frustumCulled = false;
  return m;
}
const trail = buildTrail();
scene.add(trail);

// state of a car at time t. After it leaves the track the recording ends; the short slide to a stop is drawn, not simulated.
function at(c, t) {
  const dt = st.doc.dt, last = c.x.length - 1, f = Math.min(Math.max(t, 0) / dt, last), i = Math.min(Math.floor(f), last - 1), u = f - i;
  const mix = (a) => a[i] + (a[i + 1] - a[i]) * u;
  const s = { x: mix(c.x), y: mix(c.y), h: mix(c.h), v: mix(c.v), a: c.a[Math.min(i + 1, last)], q: mix(c.q), d: mix(c.d), w: c.w ? c.w[i] : 0, off: false };
  const over = t - last * dt;
  if (over > 0 && c.off) {
    const T = 1.8, k = Math.min(over, T), go = Math.min(s.v, 45) * (k - k * k / (2 * T));
    s.x += Math.cos(s.h) * go; s.y += Math.sin(s.h) * go; s.h += 2.4 * (1 - (1 - k / T) ** 2) * (c.q[last] >= 0 ? 1 : -1);
    s.v = Math.min(s.v, 45) * (1 - k / T); s.a = 0; s.q = 0; s.w = 0; s.off = true;
  }
  return s;
}

const getJson = async (path) => { const r = await fetch(`data/${path}`, { cache: "no-store" }); if (!r.ok) throw new Error(`${path}: ${r.status}`); return r.json(); };
const tint = (i, n) => (st.race ? ["#2f6fd0", "#e0701a", "#0fa36b", "#c42f5c", "#e3b51c", "#7a5cc9"][i] : COLORS[COLORS.length - n + i]);      // the newest driver is always green
const raceDir = () => (st.field > 2 ? `grid${st.field}${st.nlap > 1 ? `_${st.nlap}` : ""}` : "duel");      // six cars: one lap or three
const lapOf = (c) => (st.live ? c.cross[0] : c.cross.length > 1 ? c.cross[1] - c.cross[0] : undefined);
const doneAt = (c) => (st.live ? c.cross[0] : c.cross[1]);

// put a set of recordings on the start line
function setCars(cars) {
  st.cars.forEach((c) => { scene.remove(c.m.car); c.m.car.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); }); });
  st.cars = cars.map((c, i) => { const m = buildCar(tint(i, cars.length)); scene.add(m.car); return { ...c, color: tint(i, cars.length), m }; });
  st.end = Math.max(...cars.map((c) => (c.x.length - 1) * st.doc.dt)) + 1;
  st.t = 0; st.sel = cars.length - 1; st.snap = true;
  const top = st.live ? "Newest version" : "Fully trained";
  $("tower").innerHTML = st.cars.map((c, i) => `<button class="row" data-i="${i}"><i style="background:${c.color}"></i><span>${c.name ?? (i === st.cars.length - 1 ? top : `After ${c.msteps} M steps`)}<small></small></span><output></output></button>`).join("");
  $("tower").querySelectorAll(".row").forEach((b) => (b.onclick = () => { st.sel = +b.dataset.i; st.snap = true; }));
}

// live mode: live.py writes a new set of recordings for each version the trainer saves
function showStatus() {
  const s = st.status, p = $("progress");
  p.hidden = !st.live;
  if (!st.live) return;
  if (!s) { $("note").textContent = "No training run to follow. Start live.py beside the trainer."; p.hidden = true; return; }
  const idle = Date.now() / 1000 - s.saved > 420, done = s.iter >= s.iters;
  p.querySelector("u").style.width = `${(s.iter / s.iters) * 100}%`;
  p.querySelector("span").textContent = `${s.msteps} M of ${Math.round((s.msteps / s.iter) * s.iters)} M practice steps`;
  const lap = st.history?.filter((h) => h[1]), first = lap?.[0], now = lap?.at(-1);
  const gain = first && now && first[0] !== now[0] ? ` First lap here: ${fmt(first[1])} at ${Math.round((first[0] * s.msteps) / s.iter)} M steps, ${fmt(now[1])} now.` : "";
  const where = s.practice.includes($("track").value) ? "It never trains on this circuit." : "This is one of its training circuits.";
  $("note").textContent = `${done ? "Training finished." : idle ? "Training is paused." : `Training now, ${Math.round(s.minutes)} minutes in.`} ${where}${gain}`;
  $("tower").classList.toggle("next", s.iter > (st.shown ?? s.iter));
}
async function poll() {
  if (!st.live) return;
  try { st.status = await getJson("live/status.json"); } catch { st.status = null; }
  showStatus();
}
setInterval(poll, 4000);

async function liveCars(name) {
  const d = await getJson(`live/${name}.json`);
  st.shown = d.iter; st.history = d.history;
  return d.cars;
}
let swapping = false;
async function nextVersion() {       // between races: bring in the newest version if there is one
  if (swapping || !st.live || !st.status || st.status.iter <= st.shown) return;
  swapping = true;
  try { setCars(await liveCars(st.doc.name)); showStatus(); } finally { swapping = false; }
}

// Overtakes mode: two columns at each corner (share of real and of simulated passes) and a dot for every pass
function label(text, size, w = 640) {
  const c = document.createElement("canvas"); c.width = w; c.height = 96;
  const x = c.getContext("2d"); x.fillStyle = "rgba(244,246,240,.92)"; x.beginPath(); x.roundRect(0, 8, w, 80, 14); x.fill();
  x.fillStyle = "#14211b"; x.font = "600 44px Segoe UI, sans-serif"; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(text, w / 2, 50);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false })); s.scale.set(size * 0.2, size * 0.2 * 96 / w, 1); s.renderOrder = 5;
  return s;
}
function buildMarks(d, c) {
  const g = new THREE.Group(), n = d.cx.length, at = (s) => Math.floor((((s % d.L) + d.L) % d.L) / d.L * n) % n;
  const top = Math.max(...c.corners.map((k) => Math.max(k.real, k.sim)), 0.01), [a0, a1, b0, b1] = d.box, size = Math.max(a1 - a0, b1 - b0);
  const W = size * 0.014, H = size * 0.16, high = (v) => W / 3 + H * v / top;
  c.corners.forEach((k, j) => {
    const i = at(k.apex), side = d.k[i] > 0 ? 1 : -1, o = (side > 0 ? d.wl[i] : d.wr[i]) + W * 1.6;       // on the inside of the corner
    const nx = -Math.sin(d.psi[i]) * side, ny = Math.cos(d.psi[i]) * side, z = d.z ? d.z[i] : 0;
    [[k.real, REAL, -W * 0.55], [k.sim, AI, W * 0.55]].forEach(([v, col, along]) => {
      const h = high(v), m = new THREE.Mesh(new THREE.BoxGeometry(W, h, W), new THREE.MeshStandardMaterial({ color: col, roughness: 0.6 }));
      m.position.copy(P(d.cx[i] + nx * o + Math.cos(d.psi[i]) * along, d.cy[i] + ny * o + Math.sin(d.psi[i]) * along, z + h / 2)); m.rotation.y = d.psi[i]; m.castShadow = true; g.add(m);
    });
    const l = label(`${j + 1}: real ${Math.round(k.real * 100)}%, AI ${Math.round(k.sim * 100)}%`, size);
    l.position.copy(P(d.cx[i] + nx * o, d.cy[i] + ny * o, z + high(Math.max(k.real, k.sim)) + size * 0.03)); g.add(l);
  });
  // every pass where the cars drew level: real ones beside the left edge of the road, simulated ones beside the right
  const R = size * 0.0035, dot = new THREE.CylinderGeometry(R, R, 0.3, 14);
  for (const [list, col, off] of [[c.real, REAL, 1], [c.sim, AI, -1]]) {
    const im = new THREE.InstancedMesh(dot, new THREE.MeshBasicMaterial({ color: col }), list.length), o = new THREE.Object3D();
    list.forEach((s, q) => { const i = at(s), e = off * ((off > 0 ? d.wl[i] : d.wr[i]) + R * 1.3 + (q % 3) * R * 1.6); o.position.copy(P(d.cx[i] - Math.sin(d.psi[i]) * e, d.cy[i] + Math.cos(d.psi[i]) * e, (d.z ? d.z[i] : 0) + 0.3 + (q % 5) * 0.02)); o.updateMatrix(); im.setMatrixAt(q, o.matrix); });
    g.add(im);
  }
  return g;
}
function showCompare(c) {
  const name = c.name.replace(/([a-z])([A-Z])/g, "$1 $2"), most = c.corners.reduce((b, k, j) => (k.real > c.corners[b].real ? j : b), 0);
  $("note").textContent = `Where overtakes happen at ${name}: ${c.real.length} real passes from ${c.races} races of 2023 to 2025 (dry, after the first lap), against ${c.sim.length} by the AI drivers. Each pass counts at the next corner.`;
  const score = c.changed ? "This circuit was rebuilt after our map was drawn, so it is not part of the main result." : !c.main ? "Too few real passes here for the main result." : "";
  $("tower").innerHTML = `<div class="cmp-key"><span><i style="background:${REAL}"></i>Real F1</span><span><i style="background:${AI}"></i>AI drivers</span></div>
    <table class="cmp-table"><tr><th>Corner</th><th>Real</th><th>AI</th></tr>
    ${c.corners.map((k, j) => `<tr class="${j === most ? "top" : ""}"><td>${j + 1}</td><td>${Math.round(k.real * 100)}%</td><td>${Math.round(k.sim * 100)}%</td></tr>`).join("")}
    <tr><td>Long straight</td><td>${Math.round(c.straight.real * 100)}%</td><td>${Math.round(c.straight.sim * 100)}%</td></tr></table>
    <p class="cmp-score">Difference from the real shares (0 = the same, 1 = no overlap): AI <b>${c.dist.sim.toFixed(2)}</b>; rules of thumb ${c.dist.straights.toFixed(2)} (longest straight) and ${c.dist.even.toFixed(2)} (every corner the same). ${score}</p>`;
}
function overview(d) {
  const [a, b, c, e] = d.box, size = Math.max(b - a, e - c), mid = P((a + b) / 2, (c + e) / 2, d.z ? d.z.reduce((s, v) => s + v, 0) / d.z.length : 0);
  scene.fog.near = size * 3; scene.fog.far = size * 8;          // seen from high up: no haze over the circuit
  orbit.enabled = true; orbit.target.copy(mid); camera.position.copy(mid).add(new THREE.Vector3(-size * 0.2, size * 1.3, size * 0.6)); camera.fov = 45; camera.updateProjectionMatrix(); orbit.update();
  sun.target.position.copy(mid); sun.position.copy(mid).add(new THREE.Vector3(300, 500, 200));
  Object.assign(sun.shadow.camera, { left: -size, right: size, top: size, bottom: -size, far: 2000 }); sun.shadow.camera.updateProjectionMatrix();
}

async function load(name) {
  $("loading").classList.remove("gone");
  if (st.cmp) {
    const [d, c] = await Promise.all([getJson(`${name}.json`), getJson(`compare/${name}.json`)]);
    if (world) { scene.remove(world); world.traverse((o) => { o.geometry?.dispose(); if (o.material) { o.material.map?.dispose(); o.material.dispose(); } }); }
    st.doc = d; st.lights = 0; st.laps = 0;
    world = buildWorld(d); world.add(buildMarks(d, c)); scene.add(world);
    st.cars.forEach((k) => scene.remove(k.m.car)); st.cars = []; trail.visible = false;
    showCompare(c); overview(d);
    $("loading").classList.add("gone");
    return;
  }
  trail.visible = true; scene.fog.near = 500; scene.fog.far = 3200;
  Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70, far: 500 }); sun.shadow.camera.updateProjectionMatrix();
  const d = await getJson(`${name}.json`), race = st.race ? await getJson(`${raceDir()}/${name}.json`) : null, cars = race ? race.cars : st.live ? await liveCars(name) : d.cars;
  if (world) { scene.remove(world); world.traverse((o) => { o.geometry?.dispose(); if (o.material) { o.material.map?.dispose(); o.material.dispose(); } }); }
  st.doc = d; st.lights = race?.lights ?? 0; st.laps = race?.laps ?? 0;
  world = buildWorld(d); scene.add(world);
  setCars(cars);
  $("note").textContent = d.held_out
    ? "This circuit was kept out of training: the driver has never seen it."
    : "The same driver at five points of its training. Nobody showed it how to drive.";
  if (race?.field) $("note").textContent = `${race.laps === 1 ? "One lap" : `${race.laps} laps`} from the grid, equal drivers in cars up to 3% better or worse. ${race.passes} overtakes${race.out ? `, ${race.out} out` : ""}. Picked as the liveliest of ${race.starts} races here.`;
  else if (race) $("note").textContent = `${race.passed_at ? `The chasing car gets past after ${Math.round(race.passed_at)} seconds.` : "No pass in this one."} From ${race.starts} starts here, it got past in ${race.passes}.`;
  showStatus();
  drawMap();
  $("loading").classList.add("gone");
}

let mapBase = null;
function mapXY(x, y) { const [a, b, c, e] = st.doc.box, k = Math.min(330 / (b - a), 270 / (e - c)); return [180 + (x - (a + b) / 2) * k, 150 - (y - (c + e) / 2) * k]; }
function drawMap() {
  mapBase = document.createElement("canvas"); mapBase.width = 360; mapBase.height = 300;
  const x = mapBase.getContext("2d"); x.lineWidth = 7; x.lineJoin = "round"; x.strokeStyle = "rgba(20,33,27,.28)"; x.beginPath();
  st.doc.cx.forEach((v, i) => x.lineTo(...mapXY(v, st.doc.cy[i]))); x.closePath(); x.stroke();
}

function drawHill(states) {
  const c = $("hill"), z = st.doc.z, x = c.getContext("2d"), n = z?.length, W = c.width, H = c.height;
  c.hidden = $("hilltext").hidden = !z; if (!z) return;
  const lo = Math.min(...z), hi = Math.max(...z), top = Math.max(hi - lo, 25), at = (d) => H - 10 - ((road(d) - lo) / top) * (H - 26);
  if (st.hillOf !== st.doc) { st.hillOf = st.doc; $("hilltext").textContent = `Height over the lap: ${Math.round(hi - lo)} m from lowest to highest`; }
  x.clearRect(0, 0, W, H); x.beginPath(); x.moveTo(0, H);
  for (let i = 0; i <= W; i += 2) x.lineTo(i, at((i / W) * st.doc.L));
  x.lineTo(W, H); x.closePath(); x.fillStyle = "rgba(20,33,27,.22)"; x.fill();
  states.forEach((s, i) => { if (s.off && i !== st.sel) return; const u = ((s.d % st.doc.L) + st.doc.L) % st.doc.L; x.beginPath(); x.arc((u / st.doc.L) * W, at(u), i === st.sel ? 9 : 5, 0, 7); x.fillStyle = st.cars[i].color; x.fill(); x.lineWidth = 2; x.strokeStyle = "#f4f6f0"; x.stroke(); });
}

const look = new THREE.Vector3(), eye = new THREE.Vector3();
let spot = -1;
function moveCamera(s, dt) {
  const p = P(s.x, s.y, road(s.d)), f = new THREE.Vector3(Math.cos(s.h), 0, -Math.sin(s.h));
  const ease = (r) => (st.snap ? 1 : 1 - Math.exp(-r * dt));
  orbit.enabled = st.cam === "free";
  let fov = 50;
  if (st.cam === "free") { if (st.snap) { camera.position.copy(p).add(new THREE.Vector3(-60, 45, 60)); } const mv = p.clone().sub(orbit.target); orbit.target.copy(p); camera.position.add(mv); orbit.update(); }
  else if (st.cam === "chase") {
    eye.lerp(p.clone().addScaledVector(f, -8.6).setY(road(s.d - 8.6) + 2.9), ease(9)); look.lerp(p.clone().addScaledVector(f, 7).setY(road(s.d + 7) + 0.9), ease(14));
    fov = 52 + s.v * 0.16;
  } else if (st.cam === "onboard") {
    eye.copy(p).addScaledVector(f, 0.1).setY(p.y + 1.12); look.copy(p).addScaledVector(f, 18).setY(p.y + 0.7 + 18 * climb(s.d)); fov = 68;
  } else if (st.cam === "heli") {
    eye.lerp(p.clone().add(new THREE.Vector3(-70, 95, 75)), ease(2.2)); look.lerp(p, ease(5)); fov = 42;
  } else {
    const d = st.doc, L = d.L, step = 240, k = Math.floor((((s.d % L) + L) % L) / step);
    if (k !== spot || st.snap) { spot = k; const i = Math.floor(Math.min(k * step + step * 0.6, L - 5) / L * d.cx.length), side = d.k[i] > 0 ? -1 : 1, o = (side > 0 ? d.wl[i] : d.wr[i]) + 9;
      eye.copy(P(d.cx[i] - Math.sin(d.psi[i]) * o * side, d.cy[i] + Math.cos(d.psi[i]) * o * side, (d.z ? d.z[i] : 0) + 3.2)); }
    look.copy(p).setY(p.y + 0.6); fov = Math.min(60, Math.max(9, 900 / Math.max(eye.distanceTo(p), 1)));
  }
  if (st.cam !== "free") { camera.position.copy(eye); camera.lookAt(look); }
  camera.fov += (fov - camera.fov) * (st.snap || st.cam === "side" ? 1 : ease(5)); camera.updateProjectionMatrix();
  st.snap = false;
  sun.target.position.copy(p); sun.position.copy(p).add(new THREE.Vector3(110, 170, 70));
}

function drawTrail(c) {
  const p = trail.geometry.attributes.position, k = trail.geometry.attributes.color, dt = 0.06, col = new THREE.Color();
  for (let i = 0; i < TRAIL; i++) {
    const s = at(c, Math.max(0, Math.min(st.t, (c.x.length - 1) * st.doc.dt) - i * dt)), w = 0.28, nx = -Math.sin(s.h) * w, ny = Math.cos(s.h) * w;
    const z = road(s.d) + 0.03; p.setXYZ(2 * i, s.x + nx, z, -(s.y + ny)); p.setXYZ(2 * i + 1, s.x - nx, z, -(s.y - ny));
    col.set(s.a > 0.05 ? "#1fbf74" : "#ee4a30"); k.setXYZ(2 * i, col.r, col.g, col.b); k.setXYZ(2 * i + 1, col.r, col.g, col.b);
  }
  p.needsUpdate = k.needsUpdate = true;
}

const fmt = (s) => (s >= 60 ? `${Math.floor(s / 60)}:${(s % 60).toFixed(2).padStart(5, "0")}` : s.toFixed(2));
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - (frame.last ?? now)) / 1000, 0.1); frame.last = now;
  if (st.cmp && st.doc) { orbit.update(); renderer.render(scene, camera); return; }
  if (st.doc && !st.manual && st.cars.length) draw(dt);      // a video recorder sets manual and calls draw itself
}
function draw(dt) {
  if (st.play) { st.t += dt * st.rate; if (st.t >= st.end) { st.t = 0; st.snap = true; nextVersion(); } }
  const states = st.cars.map((c) => at(c, st.t));
  st.cars.forEach((c, i) => {
    const s = states[i], m = c.m;
    m.car.position.copy(P(s.x, s.y, road(s.d))); m.car.rotation.y = s.h; m.car.rotation.z = Math.atan(climb(s.d));
    m.flapAt = (m.flapAt ?? 0) + ((s.w ? 1 : 0) - (m.flapAt ?? 0)) * Math.min(1, dt * st.rate * 12 || 1); m.flap.rotation.z = -0.62 * (1 - m.flapAt);
    m.body.rotation.x = s.q * 0.025; m.body.rotation.z = -s.a * 0.012;
    m.lamp.material.emissiveIntensity = s.a < -0.1 ? 3 : 0;
    m.wheels.forEach((w) => { w.spin.rotation.z = -(s.d / 0.36) % 6.283; if (w.front) w.hub.rotation.y = s.q * Math.min(0.35, 9 / Math.max(s.v, 12)); });
    m.helmet.visible = !(st.cam === "onboard" && i === st.sel);
    m.car.visible = !(st.cam === "onboard" && i !== st.sel && Math.hypot(s.x - states[st.sel].x, s.y - states[st.sel].y) < 4);
  });
  const me = states[st.sel], mine = st.cars[st.sel];
  drawTrail(mine); moveCamera(me, dt);
  renderer.render(scene, camera);

  const running = states.filter((s) => !s.off), speed = running.reduce((v, s) => v + s.v, 0) / Math.max(running.length, 1);      // one speed for all, so gaps stay in order
  const front = st.race ? Math.max(...states.map((s) => (s.off ? -1 : s.d))) : 0;
  [...$("tower").children].forEach((b, i) => {
    if (st.race) {
      const c = st.cars[i], s = states[i], gone = c.off && st.t > (c.x.length - 1) * st.doc.dt;
      const place = gone ? states.length : 1 + states.filter((o, j) => j !== i && !o.off && o.d > s.d).length;
      b.classList.toggle("drs", !!s.w && !gone);
      const pace = c.pace === undefined ? "" : `, car ${c.pace >= 0 ? "+" : ""}${c.pace.toFixed(1)}%`;
      b.classList.toggle("on", i === st.sel); b.classList.toggle("out", gone);
      b.querySelector("output").textContent = gone ? "Out" : st.t < (st.lights ?? 0) ? `P${place}` : place === 1 ? "1st" : `+${((front - s.d) / Math.max(speed, 10)).toFixed(2)} s`;
      b.querySelector("small").textContent = (gone ? "out of the race" : place === 1 ? "leading" : `${(front - s.d).toFixed(0)} m behind`) + pace;
      b.style.order = gone ? 9 : place;
      return;
    }
    const c = st.cars[i], s = states[i], L = st.doc.L, lap = st.t >= doneAt(c) ? lapOf(c) : null;
    b.classList.toggle("on", i === st.sel); b.classList.toggle("out", s.off);
    b.querySelector("output").textContent = s.off ? "Off" : lap ? fmt(lap) : `${Math.round((s.d % L) / L * 100)}%`;
    b.querySelector("small").textContent = s.off ? `left the track after ${(c.d[c.d.length - 1] / 1000).toFixed(1)} km` : lap ? (st.live ? "first lap done" : `flying lap; computed line ${fmt(st.doc.ref)}`) : s.d >= L ? "flying lap" : "first lap";
  });
  $("spd").textContent = Math.round(me.v * 3.6);
  $("thr").style.width = `${Math.max(0, me.a) * 100}%`; $("brk").style.width = `${Math.max(0, -me.a) * 100}%`;
  const g = $("grp").style; g.left = `${me.q < 0 ? 50 : 50 - me.q * 50}%`; g.width = `${Math.abs(me.q) * 50}%`;
  const x = $("map").getContext("2d"); x.clearRect(0, 0, 360, 300); x.drawImage(mapBase, 0, 0);
  states.forEach((s, i) => { const [a, b] = mapXY(s.x, s.y); x.fillStyle = st.cars[i].color; x.strokeStyle = "#f4f6f0"; x.lineWidth = 3; x.beginPath(); x.arc(a, b, i === st.sel ? 11 : 7, 0, 7); x.fill(); x.stroke(); });
  if (document.activeElement !== $("scrub") || st.play) $("scrub").value = (st.t / st.end) * 1000;
  const go = st.lights ?? 0, lit = go && st.t < go ? Math.min(5, Math.floor(st.t / go * 6)) : 0;
  $("lights").hidden = !(go && st.t < go + 1.2); [...$("lights").children].forEach((l, i) => l.classList.toggle("on", i < lit));
  st.doc.lamps?.forEach((l, i) => (l.material.emissiveIntensity = i < lit ? 4 : 0));
  $("clock").textContent = st.laps ? `Lap ${Math.min(st.laps, Math.max(1, Math.floor(front / st.doc.L) + 1))}/${st.laps}` : `${st.t.toFixed(1)} s`;
  drawHill(states);
}

function size() { renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }
addEventListener("resize", size); size();
const toggle = () => { st.play = !st.play; $("play").textContent = st.play ? "Pause" : "Play"; };
$("play").onclick = toggle;
$("scrub").oninput = (e) => { st.t = (e.target.value / 1000) * st.end; st.snap = true; };
for (const id of ["rate", "cam"]) $(id).onclick = (e) => { const b = e.target.closest("button"); if (!b) return; [...$(id).children].forEach((x) => x.classList.toggle("on", x === b)); if (id === "rate") st.rate = +b.dataset.v; else { st.cam = b.dataset.v; st.snap = true; } };
addEventListener("keydown", (e) => { if (e.code === "Space" && !/BUTTON|SELECT/.test(e.target.tagName)) { e.preventDefault(); toggle(); } });
const list = await getJson("index.json"), q = new URLSearchParams(location.search);
// Live follows a training run on this computer; on the public site there is none, so the button is hidden
const liveHere = await getJson("live/status.json").then(() => true, () => false);
$("mode").querySelector('[data-v="live"]').hidden = !liveHere;
const threeLaps = await getJson("grid6_3/index.json").then(() => true, () => false);      // three-lap races, where they have been recorded
async function mode(kind, want) {
  const live = kind === "live";
  st.live = live; st.race = kind === "race"; st.cmp = kind === "cmp";
  const cmp = st.cmp ? await getJson("compare/index.json").catch(() => null) : null;
  if (st.cmp && !cmp) st.cmp = false;
  document.body.classList.toggle("cmp", st.cmp);
  const races = st.race ? await getJson(`${raceDir()}/index.json`).catch(() => null) : null;
  if (st.race && !races) st.race = false;
  $("field").hidden = !st.race;
  [...$("field").children].forEach((b) => b.classList.toggle("on", +b.dataset.v === st.field));
  $("laps").hidden = !(st.race && st.field > 2 && threeLaps);
  [...$("laps").children].forEach((b) => b.classList.toggle("on", +b.dataset.v === st.nlap));
  if (live) { try { st.status = await getJson("live/status.json"); } catch { st.status = null; } }
  if (live && !st.status) { st.live = false; $("loading").classList.add("gone"); }
  [...$("mode").children].forEach((b) => b.classList.toggle("on", b.dataset.v === (st.live ? "live" : st.race ? "race" : st.cmp ? "cmp" : "replay")));
  // test circuits are missing from live mode: a driver still in training has not been tested on them yet
  const ok = list.filter((t) => (st.cmp ? cmp.circuits.some((r) => r.name === t.name) : st.live ? st.status.tracks.includes(t.name) : !st.race || races.some((r) => r.name === t.name)));
  const tag = (t) => (t.held_out ? " (never seen in training)" : st.live && st.status.practice.includes(t.name) ? " (not trained on)" : "");
  $("track").innerHTML = ok.map((t) => `<option value="${t.name}">${t.name.replace(/([a-z])([A-Z])/g, "$1 $2")}${tag(t)}</option>`).join("");
  $("track").value = ok.some((t) => t.name === want) ? want : st.live ? st.status.practice[0] : "Monza";
  await load($("track").value);
  if (live && !st.live) $("note").textContent = "No live run found. Start live.py beside the trainer, then press Live again.";
}
$("track").onchange = (e) => load(e.target.value);
$("field").onclick = (e) => { const b = e.target.closest("button"); if (b) { st.field = +b.dataset.v; mode("race", $("track").value); } };
$("laps").onclick = (e) => { const b = e.target.closest("button"); if (b) { st.nlap = +b.dataset.v; mode("race", $("track").value); } };
$("mode").onclick = (e) => { const b = e.target.closest("button"); if (b) mode(b.dataset.v, $("track").value); };
if (q.get("race") === "6") st.field = 6;
if (q.get("laps") === "3" && threeLaps) st.nlap = 3;
await mode(q.has("live") ? "live" : q.has("race") ? "race" : q.has("overtakes") ? "cmp" : "replay", q.get("track") ?? (q.has("live") ? "" : "Monza"));
Object.assign(st, { draw, load, setCars, mode });
window.racecraft = st;
requestAnimationFrame(frame);
