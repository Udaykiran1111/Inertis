// Viewer: extends the base viewer for display only.
//  A. Representative class models: one consistent CC0 fleet, split into named parts. Only the 'paint' part is tinted with
//     the colour sampled from the video; glass, tyres, rims, trim and lights have their own fixed materials. The body is
//     drawn at the size the viewer already gives it, wheels on the ground. Softer sun, sky light, contact shadows.
//  B. Optional scene context (estimated, not measured) from src/inertis/display/scene_context.py.
// Placement, timing, paths, cameras and the size guard are the base code: never writes a point, a pose, a time
// or the transform of a vehicle group. Only children INSIDE the group are replaced.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { CaseViewer } from '/static/viewer/case_viewer.js';

const LIGHT = { sky: 0xe4eefc, earth: 0x8d867b, hemi: 1.25, sun: 0xfff0dc, sun_i: 1.65, shadow_radius: 5, shadow_map: 2048,
                contact: 0.62, contact_est: 0.22, contact_pad: 1.16 };
const MODELS = '/static/models/fleet/';
// Paint keeps the exact finish (same as the base procedural bodies); glass is dark and glossy.
const PART = {
  paint: () => new THREE.MeshPhysicalMaterial({ metalness: 0, roughness: 0.55, clearcoat: 0.15, clearcoatRoughness: 0.3 }),
  glass: () => new THREE.MeshPhysicalMaterial({ color: 0x141b22, metalness: 0, roughness: 0.08, clearcoat: 1, clearcoatRoughness: 0.04, envMapIntensity: 1.5 }),
  tyre: () => new THREE.MeshStandardMaterial({ color: 0x17181a, roughness: 0.95 }),
  rim: () => new THREE.MeshStandardMaterial({ color: 0xa9adb3, metalness: 0.75, roughness: 0.35 }),
  trim: () => new THREE.MeshStandardMaterial({ color: 0x2c2f34, roughness: 0.8 }),
  plate: () => new THREE.MeshStandardMaterial({ color: 0xcfd2d6, roughness: 0.6 }),
  light_front: () => new THREE.MeshPhysicalMaterial({ color: 0xf6f3e6, roughness: 0.12, clearcoat: 1, emissive: 0xfff4d6, emissiveIntensity: 0.25 }),
  light_rear: () => new THREE.MeshPhysicalMaterial({ color: 0xa3131a, roughness: 0.18, clearcoat: 1, emissive: 0x7a0a0e, emissiveIntensity: 0.3 }),
};
const cache = new Map();
const loadModel = (file) => {
  if (!cache.has(file)) cache.set(file, new GLTFLoader().loadAsync(MODELS + file).then((g) => g.scene));
  return cache.get(file);
};

// Body fitted to L x H x W (forward = +X, wheels on y = 0). Wheels keep one scale in radius, so they stay round.
export function buildBody(src, dims, hex) {
  const model = src.clone(true);
  model.rotation.y = Math.PI / 2;                                  // packed models face +Z; the viewer's forward is +X
  const root = new THREE.Group(); root.add(model); root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root), size = box.getSize(new THREE.Vector3()), c = box.getCenter(new THREE.Vector3());
  const s = new THREE.Vector3(dims.L / size.x, dims.H / size.y, dims.W / size.z);
  const out = new THREE.Group(), body = new THREE.Group(), wheels = [], materials = [], byPart = {};
  body.scale.copy(s);
  body.position.set(-c.x * s.x, -box.min.y * s.y, -c.z * s.z);
  out.add(body);
  const nodes = [...model.children];
  for (const n of nodes) {
    if (!/^wheel-(front|back)-(left|right)$/.test(n.name)) continue;
    const wb = new THREE.Box3().setFromObject(n), wc = wb.getCenter(new THREE.Vector3()), r = (wb.max.y - wb.min.y) / 2;
    const steer = new THREE.Group(), roll = new THREE.Group(), q = new THREE.Group();
    steer.position.set((wc.x - c.x) * s.x, (wc.y - box.min.y) * s.y, (wc.z - c.z) * s.z);
    q.rotation.y = Math.PI / 2; q.scale.set(s.z, s.y, s.y);         // model axes: x = axle (width), y and z = radius
    model.remove(n); n.position.set(0, 0, 0); q.add(n); roll.add(q); steer.add(roll); out.add(steer);
    wheels.push({ steer, roll, front: n.name.startsWith('wheel-front'), r: Math.max(0.05, r * s.y) });
  }
  body.add(root);
  out.traverse((m) => {
    if (!m.isMesh) return;
    const part = PART[m.material.name] ? m.material.name : 'trim';
    if (!byPart[part]) {
      byPart[part] = PART[part]();
      byPart[part].name = part;
      if (part === 'paint') { byPart[part].color.set(hex); byPart[part].userData.paint = true; }
      materials.push(byPart[part]);
    }
    m.material = byPart[part]; m.castShadow = m.receiveShadow = true;
  });
  return { group: out, materials, wheels };
}

let shadowTex = null;
function contactTexture() {                                        // soft rounded-rectangle footprint shadow
  if (shadowTex) return shadowTex;
  const n = 128, c = document.createElement('canvas'); c.width = c.height = n;
  const g = c.getContext('2d'), im = g.createImageData(n, n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const u = Math.abs((x + 0.5) / n * 2 - 1), v = Math.abs((y + 0.5) / n * 2 - 1);
    const e = (a) => { const k = Math.min(1, Math.max(0, (1 - a) / 0.34)); return k * k * (3 - 2 * k); };
    im.data[(y * n + x) * 4 + 3] = Math.round(255 * e(u) * e(v));
  }
  g.putImageData(im, 0, 0);
  return (shadowTex = new THREE.CanvasTexture(c));
}

export class FleetViewer extends CaseViewer {
  constructor(container, opts = {}) {
    super(container, opts);
    this.contextOn = false; this.sceneCtx = null;
    const hemi = this.scene.children.find((o) => o.isHemisphereLight);
    if (hemi) { hemi.color.set(LIGHT.sky); hemi.groundColor.set(LIGHT.earth); hemi.intensity = LIGHT.hemi; }
    this.sun.color.set(LIGHT.sun); this.sun.intensity = LIGHT.sun_i;
    this.sun.shadow.radius = LIGHT.shadow_radius; this.sun.shadow.mapSize.set(LIGHT.shadow_map, LIGHT.shadow_map);
    this.renderer.shadowMap.type = THREE.PCFShadowMap;              // soft, uses shadow.radius
  }

  async load(rep, identity = null, motion = null, fleet = null) {
    const info = await super.load(rep, identity, motion);
    if (fleet) await this._fleet(fleet);
    this.setTime(this.t);
    return { ...info, names: this.names() };
  }

  async _fleet(fleet) {
    const man = await (await fetch(MODELS + 'manifest.json')).json();
    for (const x of [...this.vehicles, ...this.context]) {
      const f = fleet.vehicles[String(x.v.id)], m = f && man.models[f.model];
      if (!m) continue;
      const pair = this.vehicles.includes(x), s = x.group.scale;
      const local = { L: x.dims.L / s.x, H: x.dims.H / s.y, W: x.dims.W / s.z };    // the group keeps its measured scale
      const b = buildBody(await loadModel(m.file), local, pair ? x.bodyHex || f.body_colour : x.hex);
      if (pair) {
        x.fx.clear(); x.fx.add(b.group); x.wheels = b.wheels; x.modelName = f.model;
      } else {
        for (const ch of [...x.group.children]) if (ch !== x.label) x.group.remove(ch);
        x.group.add(b.group);
        b.group.traverse((o) => { if (o.isMesh) o.castShadow = false; });
        for (const q of b.materials) { q.color.set(x.hex); q.transparent = true; q.depthWrite = false; if (q.emissive) q.emissiveIntensity = 0; }
        x.wheels = [];
      }
      x.materials = b.materials; x.lamps = null; x.fleetModel = f.model;
      if (pair) this._contactShadow(x, local);
    }
  }

  _contactShadow(x, local) {
    for (const ch of [...x.group.children]) if (ch.isMesh && ch.material.isMeshBasicMaterial) x.group.remove(ch);   // base flat blob
    const m = new THREE.Mesh(new THREE.PlaneGeometry(local.L * LIGHT.contact_pad, local.W * LIGHT.contact_pad * 1.12),
      new THREE.MeshBasicMaterial({ map: contactTexture(), color: 0x000000, transparent: true, opacity: LIGHT.contact, depthWrite: false, toneMapped: false }));
    m.rotation.x = -Math.PI / 2; m.position.y = 0.018; m.renderOrder = 1;
    x.group.add(m); x.contact = m;
  }

  setTime(t) {
    super.setTime(t);
    for (const x of this.vehicles) {
      if (!x.contact || !x.group.visible) continue;
      const p = this.poseAt(x, t);
      x.contact.material.opacity = p && p.measured ? LIGHT.contact : LIGHT.contact_est * (p ? p.fade : 0);
    }
  }

  // ---------------------------------------------------------------- B. scene context (estimated, not measured)
  async loadContext(doc, base) {
    const load = (f) => new THREE.TextureLoader().loadAsync(base + f);
    const [bin, tex, gtex] = await Promise.all([fetch(base + 'scene.bin').then((r) => r.arrayBuffer()), load('background.jpg'), load('ground.png')]);
    const n = doc.n_vertices, f = new Float32Array(bin, 0, n * 6), pos = new Float32Array(n * 3), uv = new Float32Array(n * 2), col = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      pos.set([f[i * 6], f[i * 6 + 1], f[i * 6 + 2]], i * 3); uv.set([f[i * 6 + 3], 1 - f[i * 6 + 4]], i * 2); col.set([1, 1, 1, f[i * 6 + 5]], i * 4);
    }
    for (const x of [tex, gtex]) { x.colorSpace = THREE.SRGBColorSpace; x.anisotropy = this.renderer.capabilities.getMaxAnisotropy(); }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); g.setAttribute('color', new THREE.BufferAttribute(col, 4));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(bin, n * 24, doc.n_mesh_index), 1));
    const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: tex, vertexColors: true, transparent: true, side: THREE.DoubleSide, toneMapped: false }));
    mesh.renderOrder = -1;
    gtex.flipY = false;                                            // row 0 = smallest y = smallest world Z
    const R = doc.max_range_m, gg = new THREE.PlaneGeometry(2 * R, 2 * R);
    gg.rotateX(-Math.PI / 2);                                      // plane uv v runs from +Z (0) to -Z (1)
    for (let i = 0, a = gg.attributes.uv; i < a.count; i++) a.setY(i, 1 - a.getY(i));
    const ground = new THREE.Mesh(gg, new THREE.MeshBasicMaterial({ map: gtex, transparent: true, depthWrite: false, toneMapped: false }));
    ground.position.set(doc.focus_xy_m[0], 0.006, doc.focus_xy_m[1]); ground.renderOrder = -2;
    const G = new THREE.Group(); G.add(ground, mesh); G.visible = false; this.scene.add(G);
    this.sceneCtx = { doc, group: G, ground, mesh };
  }

  contextInfo() {
    const c = this.sceneCtx;
    return c && { vertices: c.doc.n_vertices, mesh_triangles: c.doc.n_mesh_index / 3, on: this.contextOn, mesh_visible: c.group.visible && c.mesh.visible };
  }

  setContext(on) {
    this.contextOn = !!on && !!this.sceneCtx;
    if (this.sceneCtx) this.sceneCtx.group.visible = this.contextOn;
    if (this.road) this.road.visible = !this.contextOn;            // the masked ground image replaces the plain road photo
    this._limitOrbit();
    if (this.preset === 'orbit' && !this.cinematic) this.setPreset('free');
  }

  // Orbit limits while the context is on: only for the free and cinematic cameras; every other view keeps its own camera
  _limitOrbit() {
    const c = this.controls, d = this.sceneCtx && this.sceneCtx.doc, az = this.contextOn && this.preset === 'orbit' ? this._cctvAzimuth() : null;
    const lim = az !== null;
    c.minAzimuthAngle = lim ? az - THREE.MathUtils.degToRad(d.orbit_azimuth_deg) : -Infinity;
    c.maxAzimuthAngle = lim ? az + THREE.MathUtils.degToRad(d.orbit_azimuth_deg) : Infinity;
    c.minPolarAngle = lim ? THREE.MathUtils.degToRad(d.orbit_polar_deg[0]) : 0;
    c.maxPolarAngle = lim ? THREE.MathUtils.degToRad(d.orbit_polar_deg[1]) : Math.PI * 0.495;
    c.maxDistance = lim ? d.max_range_m : 400;
  }

  // Azimuth (OrbitControls convention) of the CCTV camera as seen from the focus point
  _cctvAzimuth() {
    const k = this.rep && this.rep.camera;
    if (!k || !this.focus) return null;
    const p = [0, 1].map((j) => -(k.R[0][j] * k.t[0] + k.R[1][j] * k.t[1] + k.R[2][j] * k.t[2]));
    return Math.atan2(p[0] - this.focus.x, p[1] - this.focus.z);
  }

  setPreset(name) {
    const was = this.preset;
    this.preset = name === 'free' || name === 'cinematic' ? 'orbit' : name;
    this._limitOrbit();                                            // limits first: the base class updates the controls
    this.preset = was;
    super.setPreset(name);
    if (this.contextOn && this.preset === 'orbit' && !this.cinematic) {           // free view starts from the CCTV side
      const az = this._cctvAzimuth();
      if (az === null) return;
      const s = this.span, el = 28 * Math.PI / 180;
      this.camera.position.set(this.focus.x + s * Math.cos(el) * Math.sin(az), s * Math.sin(el), this.focus.z + s * Math.cos(el) * Math.cos(az));
      this.controls.target.copy(this.focus); this.controls.update();
    }
  }

  // The background was seen from one side only: away from the CCTV direction its mesh is hidden, so stretching never shows
  _gateContext() {
    const c = this.sceneCtx;
    if (!c || !this.contextOn) return;
    const az = this._cctvAzimuth(), d = new THREE.Vector3(); this.camera.getWorldDirection(d);
    const view = Math.atan2(-d.x, -d.z), steep = Math.asin(Math.min(1, Math.abs(d.y))) * 180 / Math.PI;
    let off = az === null ? 180 : Math.abs(((view - az) * 180 / Math.PI + 540) % 360 - 180);
    if (this.preset === 'cctv') off = 0;
    c.mesh.visible = off <= c.doc.hide_mesh_beyond_deg && (this.preset === 'cctv' || steep <= 90 - c.doc.orbit_polar_deg[0] + 1);
  }

  render() { this._gateContext(); super.render(); }
}
