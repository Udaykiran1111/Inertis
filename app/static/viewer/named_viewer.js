// Inertis 3D viewer. Extends the ReplayViewer (app/static/viewer/viewer.js) without changing it: placement,
// timing, Match-CCTV camera, presence rules and paths are the base code (so the self-check numbers still hold).
// adds, display only: named vehicles (A, B) with identity colours, labels with thumbnails, free-licence GLB bodies
// painted with the measured colour, rolling/steering wheels, speed arrows, ghost trails, Follow A / Follow B, and
// optional cosmetic impact effects (body wobble, contact flash, slow-down) that are NOT evidence.
// The vehicle group's transform is never touched: effects move an inner node only.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { ReplayViewer } from './viewer.js';

const FX = { wobble_s: 0.9, roll_deg: 2.2, pitch_deg: 1.6, yaw_deg: 1.4, freq_hz: 6.5, decay: 4.0,
             flash_s: 0.35, slow_rate: 0.35, ghost_n: 4, ghost_dt_s: 0.4, arrow_s_per_mps: 0.3,
             arrow_min_mps: 0.8, steer_max_rad: 0.5, wheelbase_frac: 0.6 };
const MANIFEST_URL = '/static/models/vehicles/manifest.json';
const MODEL_URL = (m) => `/static/models/vehicles/${m}.glb`;
let manifestP = null;
const gltfCache = new Map();

function manifest() {
  manifestP = manifestP || fetch(MANIFEST_URL).then((r) => (r.ok ? r.json() : { models: {} })).catch(() => ({ models: {} }));
  return manifestP;
}
function loadModel(name) {
  if (!gltfCache.has(name)) gltfCache.set(name, new GLTFLoader().loadAsync(MODEL_URL(name)).then((g) => g.scene).catch(() => null));
  return gltfCache.get(name);
}
function rgbToHsv(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  let h = 0;
  if (d > 0) h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return [((h * 60) + 360) % 360, mx ? d / mx : 0, mx];
}
const hueDist = (a, b) => Math.abs(((a - b + 540) % 360) - 180);

// Fallback mapping in the browser (used only when the job has no identity.json, e.g. in the self-check harness)
function modelForClass(cls, dims, have) {
  const L = dims ? dims.L : 0, H = dims ? dims.H : 0;
  let m = { car: 'sedan', truck: 'truck', bus: 'bus', van: 'van' }[cls] || 'sedan';
  if (cls === 'car' && dims) { if (H >= 1.62) m = 'suv'; else if (L <= 4.0) m = 'hatchback'; }
  if (cls === 'truck' && dims && L < 5.6) m = 'pickup';
  return have.has(m) ? m : null;
}

// Paint split for texture-atlas models (Kenney): faces whose texel hue matches the manifest paint hue become a
// separate mesh with the measured colour (userData.paint, as the base procedural bodies); other faces keep the atlas.
// Paint finish = the base procedural bodies' paint (app/static/viewer/vehicles.js), so the rendered colour matches
// the measured colour as closely as validated in (a glossier clearcoat lifted dark paints by reflecting the sky).
const PAINT = { metalness: 0.0, roughness: 0.55, clearcoat: 0.15, clearcoatRoughness: 0.3 };
function paintMaterial(hex) {
  return Object.assign(new THREE.MeshPhysicalMaterial({ color: new THREE.Color(hex), ...PAINT }), { userData: { paint: true } });
}

function splitPaint(mesh, paint, hex) {
  const geo = mesh.geometry, mat = mesh.material, map = mat && mat.map;
  if (!map || !map.image || !geo.attributes.uv) return null;
  const img = map.image, c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  const px = g.getImageData(0, 0, c.width, c.height).data, uv = geo.attributes.uv;
  const idx = geo.index ? geo.index.array : [...Array(geo.attributes.position.count).keys()];
  const isPaint = (vi) => {
    let u = uv.getX(vi) % 1, v = uv.getY(vi) % 1; if (u < 0) u += 1; if (v < 0) v += 1;
    const x = Math.min(c.width - 1, Math.floor(u * c.width)), y = Math.min(c.height - 1, Math.floor(v * c.height));  // glTF uv: v down
    const o = (y * c.width + x) * 4, [h, s] = rgbToHsv(px[o] / 255, px[o + 1] / 255, px[o + 2] / 255);
    return s > paint.sat_min && hueDist(h, paint.hue_deg) <= paint.hue_tol_deg;
  };
  const pIdx = [], oIdx = [];
  for (let f = 0; f < idx.length; f += 3) {
    const n = isPaint(idx[f]) + isPaint(idx[f + 1]) + isPaint(idx[f + 2]);
    (n >= 2 ? pIdx : oIdx).push(idx[f], idx[f + 1], idx[f + 2]);
  }
  if (!pIdx.length) return null;
  const pg = geo.clone(); pg.setIndex(pIdx); pg.computeVertexNormals();
  const og = geo.clone(); og.setIndex(oIdx);
  const paintMat = paintMaterial(hex);
  const other = mat.clone();
  other.roughness = Math.min(other.roughness ?? 0.6, 0.6);
  return [new THREE.Mesh(pg, paintMat), new THREE.Mesh(og, other)];
}

// Build a display body from a packed GLB, fitted to the class box (L x H x W) that the base sizeBody then scales
// to the replay's display size. Body is scaled non-uniformly (real proportions); wheels are re-attached unscaled in
// their own pivots so they stay round when they roll and steer.
function buildFromGlb(src, entry, dims, hex) {
  const model = src.clone(true);
  const fwd = entry.forward_axis || [0, 0, 1];
  const rot = new THREE.Group();
  rot.rotation.y = Math.atan2(fwd[2], fwd[0]);              // model forward axis -> viewer +X (forward)
  rot.add(model);
  rot.updateMatrixWorld(true);                              // rot is a root here: matrixWorld = model frame, rotated
  const box = new THREE.Box3().setFromObject(rot), size = box.getSize(new THREE.Vector3()), ctr = box.getCenter(new THREE.Vector3());
  const s = new THREE.Vector3(dims.L / size.x, dims.H / size.y, dims.W / size.z);
  const wheelNodes = [];
  model.traverse((o) => { if (/^wheel-/.test(o.name) && o.parent && !/^wheel-/.test(o.parent.name)) wheelNodes.push(o); });
  const wheelInfo = wheelNodes.map((w) => {                 // measured BEFORE the body is scaled
    const wb = new THREE.Box3().setFromObject(w), wq = new THREE.Quaternion(), wp = new THREE.Vector3(), wsc = new THREE.Vector3();
    w.matrixWorld.decompose(wp, wq, wsc);
    return { w, wc: wb.getCenter(new THREE.Vector3()), ws: wb.getSize(new THREE.Vector3()), wq, wsc };
  });
  const out = new THREE.Group(), body = new THREE.Group();
  body.scale.copy(s);
  body.position.set(-ctr.x * s.x, -box.min.y * s.y, -ctr.z * s.z);
  body.add(rot);
  out.add(body);
  const materials = [], wheels = [];
  for (const { w, wc, ws, wq, wsc } of wheelInfo) {
    const pivotPos = new THREE.Vector3((wc.x - ctr.x) * s.x, (wc.y - box.min.y) * s.y, (wc.z - ctr.z) * s.z);
    const rWheel = (ws.y / 2) * s.y;
    w.parent.remove(w);
    const steer = new THREE.Group(), roll = new THREE.Group(), holder = new THREE.Group();
    steer.position.copy(pivotPos);
    holder.quaternion.copy(wq);
    holder.scale.set(wsc.x * s.y, wsc.y * s.y, wsc.z * s.y);  // round wheel: radius follows the body height scale
    w.position.set(0, 0, 0); w.quaternion.identity(); w.scale.set(1, 1, 1);
    const inner = new THREE.Group(); inner.add(w);
    const wb2 = new THREE.Box3().setFromObject(inner), off = wb2.getCenter(new THREE.Vector3());
    w.position.sub(off);                                      // spin about the wheel's own centre
    holder.add(inner); roll.add(holder); steer.add(roll);
    out.add(steer);
    wheels.push({ steer, roll, front: /front/.test(w.name), r: Math.max(0.05, rWheel) });
  }
  const meshes = [];
  out.traverse((o) => { if (o.isMesh) meshes.push(o); });
  for (const m of meshes) {
    m.castShadow = m.receiveShadow = true;
    const inWheel = wheels.some((w) => { let p = m; while (p) { if (p === w.steer) return true; p = p.parent; } return false; });
    if (!inWheel && entry.paint && entry.paint.mode === 'texel_hue') {
      const parts = splitPaint(m, entry.paint, hex);
      if (parts) {
        for (const p of parts) { p.position.copy(m.position); p.quaternion.copy(m.quaternion); p.scale.copy(m.scale); p.castShadow = p.receiveShadow = true; m.parent.add(p); materials.push(p.material); }
        m.parent.remove(m);
        continue;
      }
    }
    if (!inWheel && entry.paint && entry.paint.mode === 'material' && /body/i.test(m.material.name || '')) {
      m.material = paintMaterial(hex);
    } else m.material = m.material.clone();
    materials.push(m.material);
  }
  return { group: out, materials, wheels };
}

function flashTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), gr = g.createRadialGradient(64, 64, 2, 64, 64, 64);
  gr.addColorStop(0, 'rgba(255,255,240,1)'); gr.addColorStop(0.25, 'rgba(255,210,120,0.85)'); gr.addColorStop(1, 'rgba(255,120,40,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

function asphaltTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = '#9aa0a6'; g.fillRect(0, 0, 256, 256);
  let s = 12345;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);   // fixed seed: identical every load
  for (let i = 0; i < 9000; i++) { const v = 140 + Math.floor(rnd() * 40); g.fillStyle = `rgb(${v},${v + 2},${v + 5})`; g.fillRect(rnd() * 256, rnd() * 256, 1.5, 1.5); }
  g.strokeStyle = 'rgba(255,255,255,0.10)'; g.lineWidth = 2; g.strokeRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class NamedViewer extends ReplayViewer {
  constructor(container, opts = {}) {
    super(container);
    this.opts = opts;
    this.effects = opts.effects !== undefined ? !!opts.effects : true;
    this.showArrows = true; this.showGhosts = true;
    this.followIdx = 0;
    this._ready = false;
  }

  async load(rep, identity = null) {
    const info = await super.load(rep);
    await this._upgrade(rep, identity);
    this._ready = true;
    this.setTime(this.t);
    return { ...info, names: this.names() };
  }

  names() {
    return this.vehicles.map((x, i) => ({ index: i, track_id: x.v.id, name: x.name, letter: x.letter, colour: x.idColour,
      body: x.bodyHex, model: x.modelName || `procedural ${x.cls}`, thumb: x.thumbUrl || null }));
  }

  async _upgrade(rep, identity) {
    const man = await manifest(), have = new Set(Object.keys(man.models || {}));
    const ids = new Map(((identity && identity.vehicles) || []).map((v) => [v.track_id, v]));
    const order = [...this.vehicles].sort((a, b) => (a.v.points[0]?.t ?? 0) - (b.v.points[0]?.t ?? 0) || a.v.id - b.v.id);
    const palette = ['#2563eb', '#ea580c', '#16a34a', '#9333ea'];
    // ground: clean asphalt beyond the road photo (replaces the base grid texture; same mesh, display only)
    if (this.ground) { const t = asphaltTexture(); t.repeat.set(40, 40); this.ground.material.map = t; this.ground.material.color.set('#ffffff'); this.ground.material.needsUpdate = true; }
    this.scene.background = new THREE.Color(0xe9eef3);
    for (const x of this.vehicles) {
      const id = ids.get(x.v.id);
      const k = order.indexOf(x);
      x.letter = id ? id.letter : 'ABCDEFGH'[k];
      x.name = id ? id.name : `Vehicle ${x.letter}`;
      x.idColour = id ? id.identity_colour : palette[k % palette.length];
      x.bodyHex = (id && id.body_colour) || x.hex;
      x.thumbUrl = id && id.thumbnail && this.opts.thumbUrl ? this.opts.thumbUrl(x.v.id, id.thumbnail.file) : null;
      const mname = id ? (id.model && id.model.model) : modelForClass(x.cls, x.v.display_dims_m, have);
      x.modelName = null;
      if (mname && have.has(mname)) {
        const src = await loadModel(mname);
        if (src) {
          const built = buildFromGlb(src, man.models[mname], x.dims0 || this._classDims(x), x.bodyHex);
          const keep = x.group.children.filter((c) => c === x.label || (c.isMesh && c.material && c.material.isMeshBasicMaterial));
          for (const c of [...x.group.children]) if (!keep.includes(c)) x.group.remove(c);
          x.fx = new THREE.Group(); x.fx.add(built.group); x.group.add(x.fx);
          x.materials = built.materials; x.wheels = built.wheels; x.lamps = null; x.modelName = mname;
        }
      }
      if (!x.fx) {                                 // procedural body kept: wrap it so effects never move the group
        x.fx = new THREE.Group();
        for (const c of [...x.group.children]) if (c !== x.label && !(c.isMesh && c.material && c.material.isMeshBasicMaterial)) { x.group.remove(c); x.fx.add(c); }
        x.group.add(x.fx); x.wheels = [];
      }
      this._label(x);
      this._arcs(x);
      x.arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, new THREE.Color(x.idColour), 0.6, 0.45);
      x.arrow.line.material.linewidth = 2; x.arrow.visible = false; this.scene.add(x.arrow);
      x.ghosts = [];
      for (let i = 0; i < FX.ghost_n; i++) {
        const gm = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({ color: x.idColour, transparent: true,
          opacity: 0.14 * (1 - i / FX.ghost_n), depthWrite: false }));
        gm.renderOrder = 2; gm.visible = false; this.scene.add(gm); x.ghosts.push(gm);
      }
    }
    const reg = rep.contact_window && rep.contact_window.region;
    if (reg) {
      this.flash = new THREE.Sprite(new THREE.SpriteMaterial({ map: flashTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
      this.flash.position.set(reg.road_xy_m[0], 1.0, reg.road_xy_m[1]); this.flash.visible = false; this.scene.add(this.flash);
    }
    const ts = new Set();
    for (const x of this.vehicles) for (const p of x.v.points) ts.add(+p.t.toFixed(4));
    this.frameTimes = [...ts].sort((a, b) => a - b);
  }

  _classDims(x) {           // base buildVehicle dims before sizeBody (class default) = display dims / group scale
    const d = x.dims, s = x.group.scale;
    return { L: d.L / s.x, H: d.H / s.y, W: d.W / s.z };
  }

  _label(x) {
    const el = x.label.element;
    el.className = 'v3d-label named-label';
    el.innerHTML = '';
    if (x.thumbUrl) { const im = document.createElement('img'); im.src = x.thumbUrl; im.alt = ''; el.appendChild(im); }
    const chip = document.createElement('span'); chip.className = 'chip'; chip.style.background = x.idColour; el.appendChild(chip);
    const t = document.createElement('span'); t.textContent = x.name; el.appendChild(t);
    el.style.borderColor = x.idColour;
  }

  _arcs(x) {                // cumulative path length on the smoothed path (wheel roll angle, deterministic when scrubbing)
    const S = x.v.smooth, a = [0];
    for (let i = 1; i < S.length; i++) a.push(a[i - 1] + Math.hypot(S[i].x - S[i - 1].x, S[i].y - S[i - 1].y));
    x.arc = a;
  }

  _interp(x, arr, t) {
    const P = x.v.points, n = P.length;
    if (!n) return 0;
    if (t <= P[0].t) return arr[0];
    if (t >= P[n - 1].t) return arr[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (P[m].t <= t) lo = m; else hi = m; }
    const u = P[hi].t > P[lo].t ? (t - P[lo].t) / (P[hi].t - P[lo].t) : 0;
    return arr[lo] + u * (arr[hi] - arr[lo]);
  }

  speedAt(x, t) {           // display-only path speed (m/s) for the arrow length; never shown as a number
    const h = 0.25, a = this._interp(x, x.arc, t - h), b = this._interp(x, x.arc, t + h);
    return Math.max(0, (b - a) / (2 * h));
  }

  impactMid() { return this.impact ? (this.impact[0] + this.impact[1]) / 2 : null; }

  // playback rate multiplier (brief slow-down around the impact when effects are on)
  rateAt(t) { return this.effects && this.impact && t >= this.impact[0] - 0.15 && t <= this.impact[1] + 0.4 ? FX.slow_rate : 1; }

  setEffects(on) { this.effects = !!on; this.setTime(this.t); }
  setArrows(on) { this.showArrows = !!on; this.setTime(this.t); }
  setGhosts(on) { this.showGhosts = !!on; this.setTime(this.t); }

  setTime(t) {
    super.setTime(t);
    if (!this._ready) return;
    const t0 = this.impact ? this.impact[0] : null;
    for (const x of this.vehicles) {
      const vis = x.group.visible;
      // wheels: roll from path length, steer from heading rate (display only)
      if (vis && x.wheels.length) {
        const sp = this.speedAt(x, t), s = this._interp(x, x.arc, t);
        const Hd = this.showRaw ? x.v.hRaw : x.v.hSmooth;
        const yaw = (this._interp(x, Hd, t + 0.1) - this._interp(x, Hd, t - 0.1)) / 0.2;
        const wb = x.dims.L * FX.wheelbase_frac;
        const steer = Math.max(-FX.steer_max_rad, Math.min(FX.steer_max_rad, Math.atan2(wb * yaw, Math.max(sp, 1.0))));
        for (const w of x.wheels) { w.roll.rotation.z = -s / w.r; w.steer.rotation.y = w.front ? -steer : 0; }
      }
      // impact wobble: inner node only (group transform = the base, measured placement)
      x.fx.rotation.set(0, 0, 0); x.fx.position.set(0, 0, 0);
      if (vis && this.effects && t0 !== null && t >= t0 && t <= t0 + FX.wobble_s) {
        const u = t - t0, e = Math.exp(-FX.decay * u), w = 2 * Math.PI * FX.freq_hz * u, d = Math.PI / 180;
        x.fx.rotation.set(FX.roll_deg * d * e * Math.sin(w), FX.yaw_deg * d * e * Math.sin(w * 0.7 + 1), FX.pitch_deg * d * e * Math.sin(w * 1.3 + 2));
        x.fx.position.y = 0.03 * e * Math.abs(Math.sin(w));
      }
      // speed arrow
      const p = vis ? this.poseAt(x, t) : null;
      const sp = p ? this.speedAt(x, t) : 0;
      x.arrow.visible = !!(p && this.showArrows && sp >= FX.arrow_min_mps);
      if (x.arrow.visible) {
        const dir = new THREE.Vector3(Math.cos(p.heading), 0, Math.sin(p.heading));
        x.arrow.position.copy(x.group.position).setY(x.dims.H + 0.25).addScaledVector(dir, x.dims.L * 0.5);
        x.arrow.setDirection(dir);
        x.arrow.setLength(0.8 + sp * FX.arrow_s_per_mps, 0.6, 0.45);   // length ~ distance covered in arrow_s
      }
      // ghost trail: earlier poses (translucent identity-coloured boxes)
      x.ghosts.forEach((g, i) => {
        const tg = t - (i + 1) * FX.ghost_dt_s, q = this.showGhosts && vis ? this.poseAt(x, tg) : null;
        g.visible = !!(q && q.measured);
        if (g.visible) { g.position.set(q.x, 0.04, q.y); g.rotation.set(0, -q.heading, 0); g.scale.set(x.dims.L, 0.04, x.dims.W); }   // flat footprint
      });
    }
    if (this.flash) {
      const tm = this.impactMid(), u = tm === null ? 1e9 : t - tm;
      this.flash.visible = this.effects && u >= -0.05 && u <= FX.flash_s;
      if (this.flash.visible) { const k = 1 - Math.max(0, u) / FX.flash_s; this.flash.scale.setScalar(2.5 + 3.5 * (1 - k)); this.flash.material.opacity = 0.9 * k; }
    }
  }

  setPreset(name) {
    if (name === 'followA' || name === 'followB') {
      const want = name === 'followA' ? 'A' : 'B';
      const i = this.vehicles.findIndex((x) => x.letter === want);
      this.followIdx = i >= 0 ? i : 0;
      return super.setPreset('follow');
    }
    return super.setPreset(name === 'free' ? 'orbit' : name);
  }

  _chase() {
    const x = this.vehicles[this.followIdx || 0];
    if (!x || !x.group.visible) return null;
    const h = -x.group.rotation.y, back = new THREE.Vector3(-Math.cos(h), 0, -Math.sin(h));
    return { pos: x.group.position.clone().addScaledVector(back, 12).setY(5), target: x.group.position.clone().setY(1) };
  }

  stepFrame(dir) {
    const F = this.frameTimes || [];
    if (!F.length) return this.t;
    let i = F.findIndex((f) => f > this.t + 1e-6);
    if (dir < 0) { i = -1; for (let k = F.length - 1; k >= 0; k--) if (F[k] < this.t - 1e-6) { i = k; break; } }
    const t = i < 0 ? this.t : F[i];
    this.setTime(t);
    return t;
  }
}
