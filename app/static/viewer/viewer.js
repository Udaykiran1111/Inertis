// Inertis console 3D viewer (INERTIS_3D_VIEWER_UPGRADE.md + SPEC_CORRECTIONS item 8). Rendering only: reads
// replay.json (schemas/replay.json) unchanged. Objective kinematics only; no fault or liability anywhere.
// Rules kept from viewer/: solid = measured, translucent = estimated; vehicles are NEVER moved to fake contact
// (the gap at contact is reported instead); path smoothing is display-only with a Raw / Smoothed toggle.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { buildVehicle, NEUTRAL_GREY } from './vehicleFactory.js';

const DISPLAY = {                // display settings (ASSUMPTION; same values as viewer/config.json)
  smooth_window_s: 0.5, heading_min_speed_mps: 1.0, max_turn_rate_deg_s: 90, fade_after_track_end_s: 1.0,
  estimated_alpha: 0.32, gap_flag_lengths: 1.0, gap_factor: 2.5, chevron_step_m: 3.0, feather_frac: 0.08, black_cut: 6,
  brake_decel_mps2: 3.5, tail_on: 1.8, tail_off: 0.5,      // taillight cue from the DISPLAY-smoothed path (spec 2C)
  follow_back_m: 12, follow_up_m: 5, follow_rate_hz: 3.0, low_clear_m: 5,  // chase camera; damping is frame-rate independent
  context_hex: '#d6dbe1', context_alpha: 0.38,             // A3: other traffic, translucent light grey
  env_intensity: 0.6, hemi: 1.15, sun: 1.5, exposure: 0.9, // A6: brighter, truer shading (neutral tone mapping + room light)
  anchor_near_edge: true, size_from_boxes: true,                                  // A7 option: tracked point = near edge of the body (see setAnchor)
};
const W = (x, y) => new THREE.Vector3(x, 0, y);   // replay ground (x_m, y_m) -> world (X, Z), Y up

function windowIdx(points, i, half) {
  let j0 = i, j1 = i;
  while (j0 > 0 && points[i].t - points[j0 - 1].t <= half) j0--;
  while (j1 < points.length - 1 && points[j1 + 1].t - points[i].t <= half) j1++;
  return [j0, j1];
}
function smoothPath(points) {
  const half = DISPLAY.smooth_window_s / 2;
  return points.map((_, i) => {
    const [j0, j1] = windowIdx(points, i, half);
    let sx = 0, sy = 0;
    for (let j = j0; j <= j1; j++) { sx += points[j].x_m; sy += points[j].y_m; }
    return { x: sx / (j1 - j0 + 1), y: sy / (j1 - j0 + 1) };
  });
}
function angDiff(a, b) { let d = b - a; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return d; }
function headings(points, path) {
  const half = DISPLAY.smooth_window_s / 2, n = points.length, raw = new Array(n).fill(null);
  let last = null;
  for (let i = 0; i < n; i++) {
    const [j0, j1] = windowIdx(points, i, half);
    const dx = path[j1].x - path[j0].x, dy = path[j1].y - path[j0].y, dt = points[j1].t - points[j0].t;
    if (dt > 0 && Math.hypot(dx, dy) / dt >= DISPLAY.heading_min_speed_mps) last = Math.atan2(dy, dx);
    raw[i] = last;
  }
  const first = raw.find((x) => x !== null) ?? 0, un = [];
  for (let i = 0; i < n; i++) { const h = raw[i] === null ? first : raw[i]; un.push(i === 0 ? h : un[i - 1] + angDiff(un[i - 1], h)); }
  const avg = un.map((_, i) => { const [j0, j1] = windowIdx(points, i, half); let s = 0; for (let j = j0; j <= j1; j++) s += un[j]; return s / (j1 - j0 + 1); });
  const wmax = (DISPLAY.max_turn_rate_deg_s * Math.PI) / 180;
  for (let i = 1; i < n; i++) { const lim = wmax * Math.max(0, points[i].t - points[i - 1].t); avg[i] = avg[i - 1] + Math.max(-lim, Math.min(lim, avg[i] - avg[i - 1])); }
  return avg;
}
// Longitudinal acceleration (m/s^2) along the display-smoothed path: windowed speed, then windowed rate of change.
// Display cue only (taillights); never a physics output.
function accelerations(points, path) {
  const half = DISPLAY.smooth_window_s / 2, n = points.length;
  const sp = points.map((_, i) => {
    const [j0, j1] = windowIdx(points, i, half), dt = points[j1].t - points[j0].t;
    return dt > 0 ? Math.hypot(path[j1].x - path[j0].x, path[j1].y - path[j0].y) / dt : 0;
  });
  return points.map((_, i) => {
    const [j0, j1] = windowIdx(points, i, half), dt = points[j1].t - points[j0].t;
    return dt > 0 ? (sp[j1] - sp[j0]) / dt : 0;
  });
}
function footprint(p, L, Wd) {
  const c = Math.cos(p.heading), s = Math.sin(p.heading);
  return [[L / 2, Wd / 2], [L / 2, -Wd / 2], [-L / 2, -Wd / 2], [-L / 2, Wd / 2]].map(([a, b]) => [p.x + a * c - b * s, p.y + a * s + b * c]);
}
function segDist(p, a, b) {
  const vx = b[0] - a[0], vy = b[1] - a[1];
  const u = Math.max(0, Math.min(1, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / (vx * vx + vy * vy || 1)));
  return Math.hypot(p[0] - a[0] - u * vx, p[1] - a[1] - u * vy);
}
function inside(p, poly) {
  let sgn = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const c = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    if (c !== 0) { if (sgn && Math.sign(c) !== sgn) return false; sgn = Math.sign(c); }
  }
  return true;
}
function footprintGap(A, B) {
  if (A.some((p) => inside(p, B)) || B.some((p) => inside(p, A))) return 0;
  let d = Infinity;
  for (const [P, Q] of [[A, B], [B, A]]) for (const p of P) for (let i = 0; i < Q.length; i++) d = Math.min(d, segDist(p, Q[i], Q[(i + 1) % Q.length]));
  return d;
}

// A4: body size per track (replay display_dims_m); the procedural / glb body is scaled from its class size.
function sizeBody(veh, D) {
  if (!D || !DISPLAY.size_from_boxes) return;
  const d = veh.dims;
  veh.group.scale.set(D.L / d.L, D.H / d.H, D.W / d.W);
  veh.dims = { ...d, L: D.L, W: D.W, H: D.H };
}

// Grid texture: 1 m minor lines, 5 m major lines (one 5 m tile; repeated).
function gridTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 500;
  const g = c.getContext('2d');
  g.fillStyle = '#ececec'; g.fillRect(0, 0, 500, 500);
  g.strokeStyle = '#d4d4d4'; g.lineWidth = 2;
  for (let i = 1; i < 5; i++) { g.beginPath(); g.moveTo(i * 100, 0); g.lineTo(i * 100, 500); g.moveTo(0, i * 100); g.lineTo(500, i * 100); g.stroke(); }
  g.strokeStyle = '#a8a8a8'; g.lineWidth = 4;
  g.strokeRect(0, 0, 500, 500);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// Feather the outer DISPLAY.feather_frac of the road photo into transparency (canvas alpha mask).
function featherImage(img) {
  const c = document.createElement('canvas');
  c.width = img.naturalWidth || img.width; c.height = img.naturalHeight || img.height;
  const g = c.getContext('2d');
  g.drawImage(img, 0, 0);
  // pixels outside the warped road photo are pure black in ground_texture.png: make them transparent (display only)
  const id = g.getImageData(0, 0, c.width, c.height), px = id.data;
  for (let i = 0; i < px.length; i += 4) if (px[i] + px[i + 1] + px[i + 2] <= DISPLAY.black_cut) px[i + 3] = 0;
  g.putImageData(id, 0, 0);
  const f = DISPLAY.feather_frac, fw = c.width * f, fh = c.height * f;
  g.globalCompositeOperation = 'destination-in';
  const mask = document.createElement('canvas');
  mask.width = c.width; mask.height = c.height;
  const m = mask.getContext('2d');
  m.fillStyle = '#fff'; m.fillRect(0, 0, c.width, c.height);
  m.globalCompositeOperation = 'destination-out';
  const edges = [[0, 0, fw, 0, 0, 0, fw, c.height], [c.width, 0, c.width - fw, 0, c.width - fw, 0, fw, c.height],
                 [0, 0, 0, fh, 0, 0, c.width, fh], [0, c.height, 0, c.height - fh, 0, c.height - fh, c.width, fh]];
  for (const [x0, y0, x1, y1, rx, ry, rw, rh] of edges) {
    const gr = m.createLinearGradient(x0, y0, x1, y1);
    gr.addColorStop(0, 'rgba(0,0,0,1)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
    m.fillStyle = gr; m.fillRect(rx, ry, rw, rh);
  }
  g.drawImage(mask, 0, 0);
  return c;
}

export class ReplayViewer {
  constructor(container) {
    this.el = container;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'v3d-canvas';
    container.appendChild(this.canvas);
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = DISPLAY.exposure;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.labels = new CSS2DRenderer();
    this.labels.domElement.className = 'v3d-labels';
    container.appendChild(this.labels.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xf2f2f2);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 1500);
    this.controls = new OrbitControls(this.camera, this.labels.domElement);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 2; this.controls.maxDistance = 400;
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = DISPLAY.env_intensity;
    pmrem.dispose();
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xb8b8b8, DISPLAY.hemi));
    this.sun = new THREE.DirectionalLight(0xffffff, DISPLAY.sun);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 0.02;
    this.scene.add(this.sun, this.sun.target);
    this.t = 0; this.preset = 'orbit'; this.showRaw = false; this.showLabels = true;
    this.vehicles = []; this.context = []; this.anchor = DISPLAY.anchor_near_edge; this.pathGroups = { smooth: new THREE.Group(), raw: new THREE.Group() };
    this.scene.add(this.pathGroups.smooth, this.pathGroups.raw);
    this.pathGroups.raw.visible = false;
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(container);
    this._alive = true;
    const loop = () => { if (!this._alive) return; this.render(); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  dispose() {
    this._alive = false;
    this._ro.disconnect();
    this.renderer.dispose();
    this.el.innerHTML = '';
  }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.labels.setSize(w, h);
    this.camera.aspect = w / h;
    if (this.preset === 'cctv' && this.rep && this.rep.camera) this._cctvProjection();
    else this.camera.updateProjectionMatrix();
  }

  async load(rep) {
    this.rep = rep;
    const cw = rep.contact_window || {};
    this.tc = cw.t_range_s ? (cw.t_range_s[0] + cw.t_range_s[1]) / 2 : null;
    this.impact = rep.impact_time_range_s || cw.t_range_s || null;
    // ground: neutral plane with metric grid, then the feathered road photo, then a shadow receiver over it
    const grid = gridTexture();
    grid.repeat.set(40, 40);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.MeshStandardMaterial({ map: grid, roughness: 1 }));
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    this.scene.add(ground);
    this.ground = ground;
    const gt = rep.scene && rep.scene.ground_texture;
    if (gt && rep._texture_url) {
      const [x0, y0, x1, y1] = gt.extent_xy_m;
      const img = await new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = rep._texture_url; });
      const fcan = featherImage(img);
      this._alpha = { data: fcan.getContext('2d').getImageData(0, 0, fcan.width, fcan.height).data, w: fcan.width, h: fcan.height, ext: [x0, y0, x1, y1] };
      const tex = new THREE.CanvasTexture(fcan);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      const road = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, y1 - y0),
        new THREE.MeshStandardMaterial({ map: tex, transparent: true, roughness: 0.92, depthWrite: false }));
      road.rotation.x = -Math.PI / 2;
      road.position.set((x0 + x1) / 2, 0.005, (y0 + y1) / 2);
      this.scene.add(road);
      this.road = road;            // kept for the reprojection test (texture registration raycast)
      const recv = new THREE.Mesh(new THREE.PlaneGeometry(x1 - x0, y1 - y0), new THREE.ShadowMaterial({ opacity: 0.32 }));
      recv.rotation.x = -Math.PI / 2;
      recv.position.set((x0 + x1) / 2, 0.01, (y0 + y1) / 2);
      recv.receiveShadow = true;
      this.scene.add(recv);
      ground.position.set((x0 + x1) / 2, 0, (y0 + y1) / 2);
    }
    // vehicles
    const all = [];
    for (const v of rep.vehicles) {
      v.points.sort((a, b) => a.t - b.t);
      v.smooth = smoothPath(v.points);
      v.rawPath = v.points.map((p) => ({ x: p.x_m, y: p.y_m }));
      v.hSmooth = headings(v.points, v.smooth);
      v.hRaw = headings(v.points, v.rawPath);
      v.accel = accelerations(v.points, v.smooth);
      const dts = v.points.slice(1).map((p, i) => p.t - v.points[i].t).filter((d) => d > 0).sort((a, b) => a - b);
      v.maxGap = DISPLAY.gap_factor * (dts.length ? dts[dts.length >> 1] : 0.1);
      const measuredColour = v.colour && v.colour.source && v.colour.source !== 'class_default';
      const hex = measuredColour ? v.colour.rgb_hex : NEUTRAL_GREY;
      const veh = await buildVehicle(v.display_class || v.class, hex);
      sizeBody(veh, v.display_dims_m);
      this.scene.add(veh.group);
      const div = document.createElement('div');
      div.className = 'v3d-label';
      div.textContent = `V${v.id} · ${(veh.cls || v.class).toUpperCase()}`;
      const lab = new CSS2DObject(div);
      lab.position.set(0, veh.dims.H + 0.8, 0);
      veh.group.add(lab);
      veh.label = lab;
      this.vehicles.push({ v, ...veh, hex });
      this._paths(v, hex);
      for (const p of v.points) all.push(W(p.x_m, p.y_m));
    }
    // A3: context traffic (every other tracked vehicle), translucent light grey, never part of the physics
    for (const c of rep.context_vehicles || []) {
      const v = { id: c.id, class: c.display_class, points: c.points.map((p) => ({ ...p, source: 'measured' })).sort((a, b) => a.t - b.t) };
      v.smooth = smoothPath(v.points); v.rawPath = v.points.map((p) => ({ x: p.x_m, y: p.y_m }));
      v.hSmooth = headings(v.points, v.smooth); v.hRaw = headings(v.points, v.rawPath);
      const dts = v.points.slice(1).map((p, i) => p.t - v.points[i].t).filter((d) => d > 0).sort((a, b) => a - b);
      v.maxGap = DISPLAY.gap_factor * (dts.length ? dts[dts.length >> 1] : 0.1);
      const veh = await buildVehicle(c.display_class, DISPLAY.context_hex);
      sizeBody(veh, c.display_dims_m);
      veh.group.traverse((m) => { if (m.isMesh) m.castShadow = false; });
      for (const m of veh.materials) { m.transparent = true; m.depthWrite = false; m.opacity = DISPLAY.context_alpha; }
      this.scene.add(veh.group);
      this.context.push({ v, ...veh, hex: DISPLAY.context_hex });
    }
    this.reticle = this._reticle(cw.region);
    const box = new THREE.Box3().setFromPoints(all.length ? all : [new THREE.Vector3()]);
    const reg = cw.region;
    this.focus = reg ? W(reg.road_xy_m[0], reg.road_xy_m[1]) : box.getCenter(new THREE.Vector3());
    this.span = Math.min(80, Math.max(14, box.getSize(new THREE.Vector3()).length() * 0.45));
    this.sun.position.set(this.focus.x + 40, 40 * Math.SQRT2, this.focus.z + 40);   // ~45 deg elevation
    this.sun.target.position.copy(this.focus);
    const sc = this.sun.shadow.camera;
    sc.left = sc.bottom = -this.span * 1.6; sc.right = sc.top = this.span * 1.6; sc.near = 1; sc.far = 300;
    sc.updateProjectionMatrix();
    this.gap = this._contactGap();
    this.resize();
    this.setPreset(rep.camera ? 'cctv' : 'orbit');                   // A5: Match CCTV is the default when a camera exists
    this.setTime(rep.time_range_s ? rep.time_range_s[0] : 0);
    return { gap: this.gap, mode: rep.mode || 'measured', banner: rep.banner || null, preset: this.preset,
             n_context: this.context.length,
             vehicles: this.vehicles.map((x) => ({ id: x.v.id, cls: x.cls, source: x.source, colour: x.hex })) };
  }

  _paths(v, hex) {
    const col = new THREE.Color(hex === NEUTRAL_GREY ? '#222222' : hex);
    for (const [kind, path] of [['smooth', v.smooth], ['raw', v.rawPath]]) {
      const segs = [];
      let cur = null;
      path.forEach((s, i) => {
        const post = this.tc !== null && v.points[i].t > this.tc;
        const brk = i > 0 && v.points[i].t - v.points[i - 1].t > v.maxGap;
        if (!cur || brk || cur.post !== post) { cur = { post, pts: [] }; segs.push(cur); }
        cur.pts.push(W(s.x, s.y).setY(0.05));
      });
      for (let k = 1; k < segs.length; k++) {                         // A1: dashed connector across a gap (not measured)
        const a = segs[k - 1].pts[segs[k - 1].pts.length - 1], b = segs[k].pts[0];
        const g = new THREE.BufferGeometry().setFromPoints([a, b]);
        const ln = new THREE.Line(g, new THREE.LineDashedMaterial({ color: col, dashSize: 0.35, gapSize: 0.45, transparent: true, opacity: 0.55 }));
        ln.computeLineDistances();
        this.pathGroups[kind].add(ln);
      }
      for (const sg of segs.filter((s) => s.pts.length > 1)) {
        let geo;
        if (kind === 'smooth' && sg.pts.length > 3) {
          geo = new THREE.BufferGeometry().setFromPoints(new THREE.CatmullRomCurve3(sg.pts, false, 'centripetal').getPoints(sg.pts.length * 4));
        } else geo = new THREE.BufferGeometry().setFromPoints(sg.pts);
        const mat = sg.post ? new THREE.LineDashedMaterial({ color: col, dashSize: 0.8, gapSize: 0.5 })
                            : new THREE.LineBasicMaterial({ color: col });
        const line = new THREE.Line(geo, mat);
        if (sg.post) line.computeLineDistances();
        this.pathGroups[kind].add(line);
        if (kind === 'smooth') this._chevrons(sg.pts, col);
      }
      if (kind === 'raw') this.pathGroups.raw.add(new THREE.Points(new THREE.BufferGeometry().setFromPoints(v.points.map((p) => W(p.x_m, p.y_m).setY(0.04))),
        new THREE.PointsMaterial({ color: col, size: 3, sizeAttenuation: false })));
    }
  }

  _chevrons(pts, col) {
    let acc = 0;
    const mat = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.7 });
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i], d = a.distanceTo(b);
      acc += d;
      if (acc < DISPLAY.chevron_step_m || d === 0) continue;
      acc = 0;
      const dir = b.clone().sub(a).normalize(), nrm = new THREE.Vector3(-dir.z, 0, dir.x);
      const tip = b.clone().setY(0.06), s = 0.35;
      const g = new THREE.BufferGeometry().setFromPoints([tip.clone().addScaledVector(dir, -s).addScaledVector(nrm, s), tip,
        tip.clone().addScaledVector(dir, -s).addScaledVector(nrm, -s)]);
      this.pathGroups.smooth.add(new THREE.Line(g, mat));
    }
  }

  _reticle(reg) {
    if (!reg) return null;
    const r = Math.max(0.8, Math.min(reg.radius_m || 2, 15));
    const g = new THREE.Group();
    const mat = new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.75 });
    for (const rr of [r, r * 0.5]) {
      const pts = [];
      for (let i = 0; i <= 96; i++) { const a = (i / 96) * Math.PI * 2; pts.push(new THREE.Vector3(Math.cos(a) * rr, 0, Math.sin(a) * rr)); }
      g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat));
    }
    const tk = [];
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      tk.push(new THREE.Vector3(dx * r * 0.85, 0, dz * r * 0.85), new THREE.Vector3(dx * r * 1.15, 0, dz * r * 1.15));
      tk.push(new THREE.Vector3(dx * r * 0.08, 0, dz * r * 0.08), new THREE.Vector3(dx * r * 0.22, 0, dz * r * 0.22));
    }
    g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(tk), mat));
    g.position.copy(W(reg.road_xy_m[0], reg.road_xy_m[1])).setY(0.07);
    g.renderOrder = 3;
    this.scene.add(g);
    return { group: g, mat, radius: r };
  }

  poseAt(x, t) {
    const v = x.v, P = v.points, n = P.length;
    const S = this.showRaw ? v.rawPath : v.smooth, Hd = this.showRaw ? v.hRaw : v.hSmooth;
    if (!n || t < P[0].t) return null;
    if (t > P[n - 1].t) {
      const age = t - P[n - 1].t;
      if (age > DISPLAY.fade_after_track_end_s) return null;
      return { x: S[n - 1].x, y: S[n - 1].y, heading: Hd[n - 1], measured: false, fade: 1 - age / DISPLAY.fade_after_track_end_s };
    }
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (P[m].t <= t) lo = m; else hi = m; }
    const a = P[lo], b = P[hi], u = b.t > a.t ? (t - a.t) / (b.t - a.t) : 0;
    return { x: S[lo].x + u * (S[hi].x - S[lo].x), y: S[lo].y + u * (S[hi].y - S[lo].y), heading: Hd[lo] + u * (Hd[hi] - Hd[lo]),
             measured: (b.t - a.t) <= v.maxGap && a.source === 'measured' && b.source === 'measured', fade: 1 };
  }

  _contactGap() {
    if (this.vehicles.length < 2 || this.tc === null) return null;
    const [a, b] = this.vehicles, pa = this.poseAt(a, this.tc), pb = this.poseAt(b, this.tc);
    if (!pa || !pb) return { t: this.tc, gap: null, flagged: false, reason: 'a vehicle has no pose at the contact time' };
    const gap = footprintGap(footprint(pa, a.dims.L, a.dims.W), footprint(pb, b.dims.L, b.dims.W));
    const ref = Math.min(a.dims.L, b.dims.L) * DISPLAY.gap_flag_lengths;
    return { t: this.tc, gap, flagged: gap > ref, ref };
  }

  // On-screen length in px of `m` metres lying on the road at the focus point, along the screen horizontal.
  metresToPx(m) {
    if (!this.focus) return null;
    const w = this.el.clientWidth, h = this.el.clientHeight;
    const right = new THREE.Vector3().setFromMatrixColumn(this.camera.matrixWorld, 0).setY(0);
    if (right.lengthSq() < 1e-9) return null;
    right.normalize();
    const a = this.focus.clone().project(this.camera), b = this.focus.clone().addScaledVector(right, m).project(this.camera);
    return Math.hypot((b.x - a.x) * w / 2, (b.y - a.y) * h / 2);
  }

  setRaw(raw) { this.showRaw = raw; this.pathGroups.raw.visible = raw; this.pathGroups.smooth.visible = !raw; this.setTime(this.t); }
  setLabels(on) { this.showLabels = on; for (const x of this.vehicles) x.label.visible = on; this.labels.domElement.classList.toggle('off', !on); }

  // A5 "Match CCTV": the calibration camera. rep.camera maps road (x, y, 0) to the image: x_img ~ K (R g + t).
  // three world (X, Y, Z) = road (x, -z, y) i.e. g = (X, Z, -Y) (a proper rotation; camera above the road, checked),
  // three camera axes = OpenCV axes with y and z flipped. The projection keeps K exactly and letterboxes the image.
  _cctvSetup() {
    const c = this.rep && this.rep.camera;
    if (!c) return false;
    const R = c.R, t = c.t, D = [1, -1, -1];
    const A = [[1, 0, 0], [0, 0, 1], [0, -1, 0]];
    const M = new THREE.Matrix4(), e = [];
    for (let i = 0; i < 3; i++) {
      const row = [0, 1, 2].map((j) => D[i] * (R[i][0] * A[0][j] + R[i][1] * A[1][j] + R[i][2] * A[2][j]));
      e.push([...row, D[i] * t[i]]);
    }
    M.set(...e[0], ...e[1], ...e[2], 0, 0, 0, 1);
    const world = M.clone().invert();
    world.decompose(this.camera.position, this.camera.quaternion, this.camera.scale);
    this.camera.updateMatrixWorld(true);
    this._cctvProjection();
    return true;
  }

  _cctvProjection() {
    const c = this.rep.camera, [Wi, Hi] = c.image_wh, K = c.K_px;
    const w = this.el.clientWidth || Wi, h = this.el.clientHeight || Hi, ca = w / h, ia = Wi / Hi;
    const sx = ca > ia ? ia / ca : 1, sy = ca > ia ? 1 : ca / ia, n = this.camera.near, f = this.camera.far;
    const P = new THREE.Matrix4().set(
      sx * 2 * K[0][0] / Wi, 0, -sx * (2 * K[0][2] / Wi - 1), 0,
      0, sy * 2 * K[1][1] / Hi, -sy * (1 - 2 * K[1][2] / Hi), 0,
      0, 0, -(f + n) / (f - n), -2 * f * n / (f - n),
      0, 0, -1, 0);
    this.camera.projectionMatrix.copy(P);
    this.camera.projectionMatrixInverse.copy(P).invert();
    this._cctv = { sx, sy, Wi, Hi };
  }

  // image pixel of a world point under the Match CCTV camera (for the self-check; inverse of the letterbox)
  toImagePx(p) {
    const q = p.clone().project(this.camera), c = this._cctv;
    return [((q.x / c.sx) + 1) / 2 * c.Wi, (1 - q.y / c.sy) / 2 * c.Hi, q.z];
  }

  setAnchor(on) { this.anchor = on; this.setTime(this.t); }

  setPreset(name) {
    if (this.preset === 'cctv' && name !== 'cctv') this.camera.updateProjectionMatrix();
    if (name === 'cctv' && !this._cctvSetup()) name = 'orbit';
    this.preset = name;
    const f = this.focus || new THREE.Vector3(), s = this.span || 20;
    this.controls.enabled = name === 'orbit' || name === 'top';
    if (name === 'cctv') return;
    if (name === 'orbit') {
      const az = 35 * Math.PI / 180, el = 32 * Math.PI / 180;
      this.camera.up.set(0, 1, 0);
      this.camera.position.set(f.x + s * Math.cos(el) * Math.cos(az), s * Math.sin(el), f.z + s * Math.cos(el) * Math.sin(az));
      this.controls.target.copy(f);
    } else if (name === 'top') {
      this.camera.position.set(f.x, s * 1.6, f.z + 0.001);
      this.controls.target.copy(f);
    } else if (name === 'follow') {
      const p = this._chase();
      if (p) { this.camera.position.copy(p.pos); this.controls.target.copy(p.target); }
    } else if (name === 'low') {
      const az = this._lowAzimuth(f, s * 0.6);                        // stand over the road photo, not the bare grid
      this.camera.position.set(f.x + s * 0.6 * Math.cos(az), 1.6, f.z + s * 0.6 * Math.sin(az));
      this.controls.target.copy(f).setY(0.2);                         // eye height, aimed slightly down at the road
      this.controls.enabled = true;
    }
    this.controls.update();
  }

  setTime(t) {
    this.t = t;
    for (const x of this.vehicles) {
      const p = this.poseAt(x, t);
      x.group.visible = !!p;
      if (!p) continue;
      this._place(x, p);
      x.group.rotation.y = -p.heading;
      const est = !p.measured;
      if (x.lamps && x.lamps.tail) {
        const P = x.v.points;
        let k = 0;
        while (k < P.length - 1 && P[k + 1].t <= t) k++;
        x.lamps.tail.emissiveIntensity = p.measured && x.v.accel[k] < -DISPLAY.brake_decel_mps2 ? DISPLAY.tail_on : DISPLAY.tail_off;
      }
      for (const m of x.materials) {
        if (m.transparent !== est) { m.transparent = est; m.depthWrite = !est; m.needsUpdate = true; }
        m.opacity = est ? DISPLAY.estimated_alpha * p.fade : 1;
      }
    }
    for (const x of this.context) {
      const p = this.poseAt(x, t);
      x.group.visible = !!p;
      if (!p) continue;
      this._place(x, p);
      x.group.rotation.y = -p.heading;
      const a = DISPLAY.context_alpha * p.fade * (p.measured ? 1 : 0.6);
      for (const m of x.materials) m.opacity = a;
    }
    if (this.reticle && this.impact) {
      const on = t >= this.impact[0] - 0.4 && t <= this.impact[1] + 0.4;
      this.reticle.mat.opacity = on ? 0.9 : 0.35;
    }
  }

  // Body placement. Default: body centre = tracked road point. Anchor option (A7 test): the tracked point is the box
  // bottom-centre, i.e. the body edge nearest the camera, so the body is moved away from the camera foot by its
  // half-extent along that direction (display only; the replay points are unchanged).
  _place(x, p) {
    let px = p.x, py = p.y;
    if (this.anchor && this.rep && this.rep.camera) {
      if (!this._foot) { const R = this.rep.camera.R, t = this.rep.camera.t; this._foot = [0, 1].map((j) => -(R[0][j] * t[0] + R[1][j] * t[1] + R[2][j] * t[2])); }
      const dx = px - this._foot[0], dy = py - this._foot[1], d = Math.hypot(dx, dy) || 1, ux = dx / d, uy = dy / d;
      const th = Math.atan2(uy, ux) - p.heading;
      const ext = Math.abs((x.dims.L / 2) * Math.cos(th)) + Math.abs((x.dims.W / 2) * Math.sin(th));
      px += ux * ext; py += uy * ext;
    }
    x.group.position.copy(W(px, py));
  }

  // Low-angle azimuth: of 16 directions around the focus, the one whose ground segment (focus -> camera foot) lies most
  // on opaque road-photo pixels, excluding feet within low_clear_m of any vehicle path; ties keep the first. Without a road photo: the fixed default direction.
  _lowAzimuth(f, d) {
    const A = this._alpha, def = Math.atan2(0.35, 0.55);
    if (!A) return def;
    const [x0, y0, x1, y1] = A.ext;
    const opaque = (x, y) => {
      const c = Math.floor(((x - x0) / (x1 - x0)) * A.w), r = Math.floor(((y - y0) / (y1 - y0)) * A.h);
      return c >= 0 && r >= 0 && c < A.w && r < A.h && A.data[(r * A.w + c) * 4 + 3] > 127;
    };
    let best = def, bestN = -1;
    for (let k = 0; k < 16; k++) {
      const az = def + (k * Math.PI) / 8;
      let n = 0;
      for (let i = 1; i <= 12; i++) { const u = (i / 12) * d * 1.15; if (opaque(f.x + u * Math.cos(az), f.z + u * Math.sin(az))) n++; }
      const cx = f.x + d * Math.cos(az), cz = f.z + d * Math.sin(az);   // never stand on a vehicle path (camera inside a body)
      if (this.vehicles.some((x) => x.v.points.some((q) => Math.hypot(q.x_m - cx, q.y_m - cz) < DISPLAY.low_clear_m))) n -= 100;
      if (n > bestN) { best = az; bestN = n; }
    }
    return best;
  }

  // Chase pose behind vehicle A (the first replay vehicle), or null when it is not shown at the current time.
  _chase() {
    const x = this.vehicles[0];
    if (!x || !x.group.visible) return null;
    const h = -x.group.rotation.y, back = new THREE.Vector3(-Math.cos(h), 0, -Math.sin(h));
    return { pos: x.group.position.clone().addScaledVector(back, DISPLAY.follow_back_m).setY(DISPLAY.follow_up_m),
             target: x.group.position.clone().setY(1) };
  }

  render() {
    const now = performance.now(), dt = Math.min(0.25, ((now - (this._last || now)) / 1000));
    this._last = now;
    if (this.preset === 'follow') {
      const p = this._chase();
      if (p) {
        const a = 1 - Math.exp(-DISPLAY.follow_rate_hz * dt);
        this.camera.position.lerp(p.pos, a);
        this.controls.target.lerp(p.target, Math.min(1, 2 * a));
      }
    }
    if (this.preset !== 'cctv') this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
  }
}
