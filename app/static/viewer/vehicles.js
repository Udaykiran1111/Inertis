// Procedural PBR vehicles (no third-party model files; see ASSETS.md). Five body types built from side profiles:
// sedan, suv, van, truck, bus. Local frame: +X = forward, +Y = up, +Z = left; origin on the ground at the centre.
import * as THREE from 'three';

// Side profiles in fractions of (length, height); x from rear (0) to front (1).
const P = {
  sedan: {
    body: [[0, .20], [0, .50], [.03, .55], [.25, .57], [.72, .57], [.80, .55], [.97, .50], [1, .42], [1, .22], [.97, .17], [.03, .17]],
    glass: [[.20, .56], [.31, .93], [.61, .95], [.77, .56]], glassW: .86,
    roof: [.30, .62, .92, 1.0], wheels: [.17, .80], r: .31, lights: .44,
  },
  suv: {
    body: [[0, .22], [0, .60], [.03, .63], [.79, .63], [.96, .58], [1, .50], [1, .25], [.97, .19], [.03, .19]],
    glass: [[.04, .62], [.07, .93], [.66, .95], [.80, .62]], glassW: .9,
    roof: [.06, .67, .93, 1.0], wheels: [.17, .80], r: .37, lights: .52,
  },
  van: {
    body: [[0, .18], [0, .96], [.02, .99], [.76, .99], [.80, .96], [.94, .60], [1, .52], [1, .22], [.97, .17], [.03, .17]],
    glass: [[.66, .60], [.66, .93], [.785, .955], [.935, .62]], glassW: 1.004,
    roof: null, wheels: [.15, .82], r: .34, lights: .48,
  },
  truck: {
    body: [[.77, .14], [.77, .93], [.79, .96], [.93, .96], [.985, .72], [1, .58], [1, .16], [.98, .12]],
    glass: [[.80, .62], [.80, .91], [.925, .925], [.98, .66]], glassW: 1.004,
    cargo: [0, .755, .16, 1.0], wheels: [.12, .25, .87], r: .50, lights: .40,
  },
  bus: {
    body: [[0, .11], [0, .95], [.015, 1], [.985, 1], [1, .95], [1, .11], [.985, .08], [.015, .08]],
    glass: [[.025, .52], [.025, .90], [.992, .90], [1.003, .52]], glassW: 1.004,
    roof: null, wheels: [.19, .81], r: .50, lights: .25,
  },
};

export const KIND_OF_CLASS = { car: 'sedan', truck: 'truck', bus: 'bus' };

function mats(hex) {
  return {
    // A6: low metalness so the body shows its own colour (metallic paint without a sky reflection reads as black)
    paint: Object.assign(new THREE.MeshPhysicalMaterial({ color: new THREE.Color(hex), metalness: 0.0, roughness: 0.55, clearcoat: 0.15, clearcoatRoughness: 0.3 }), { userData: { paint: true } }),
    glass: new THREE.MeshPhysicalMaterial({ color: 0x0d1319, metalness: 0.2, roughness: 0.04, clearcoat: 1.0, clearcoatRoughness: 0.02 }),
    trim: new THREE.MeshStandardMaterial({ color: 0x1b1d20, metalness: 0.2, roughness: 0.7 }),
    rubber: new THREE.MeshStandardMaterial({ color: 0x121212, metalness: 0.0, roughness: 0.92 }),
    rim: new THREE.MeshStandardMaterial({ color: 0xb9bdc3, metalness: 1.0, roughness: 0.28 }),
    head: new THREE.MeshStandardMaterial({ color: 0xf4f1e6, emissive: 0xfff5d8, emissiveIntensity: 0.6, roughness: 0.2 }),
    tail: new THREE.MeshStandardMaterial({ color: 0x7a1010, emissive: 0x9a1212, emissiveIntensity: 0.5, roughness: 0.3 }),
  };
}

// Rounded side profile: each corner of the polygon is replaced by a quadratic curve (corner radius = `round` x the
// shorter adjacent edge), so bodies read as pressed panels rather than boxes.
function roundedShape(pts, L, H, round) {
  const P = pts.map(([x, y]) => [(x - 0.5) * L, y * H]);
  const n = P.length, s = new THREE.Shape();
  const lerp = (a, b, u) => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
  for (let i = 0; i < n; i++) {
    const a = P[(i - 1 + n) % n], b = P[i], c = P[(i + 1) % n];
    const la = Math.hypot(b[0] - a[0], b[1] - a[1]), lc = Math.hypot(c[0] - b[0], c[1] - b[1]);
    const r = Math.min(la, lc) * round;
    const p0 = lerp(b, a, r / la), p1 = lerp(b, c, r / lc);
    if (i === 0) s.moveTo(p0[0], p0[1]); else s.lineTo(p0[0], p0[1]);
    s.quadraticCurveTo(b[0], b[1], p1[0], p1[1]);
  }
  s.closePath();
  return s;
}

function extrude(pts, L, H, width, bevel, round = 0.35) {
  const g = new THREE.ExtrudeGeometry(roundedShape(pts, L, H, round), { depth: width - 2 * bevel, bevelEnabled: bevel > 0,
    bevelThickness: bevel, bevelSize: bevel, bevelSegments: 6, steps: 1, curveSegments: 10 });
  g.translate(0, 0, -(width - 2 * bevel) / 2);
  g.computeVertexNormals();
  return g;
}

function mesh(geo, mat) {
  const m = new THREE.Mesh(geo, mat);
  m.castShadow = true;
  m.receiveShadow = true;
  return m;
}

function wheel(r, w, M) {
  // rounded tyre (torus sidewalls + tread), alloy rim with five spokes, hub cap
  const g = new THREE.Group();
  const tread = mesh(new THREE.CylinderGeometry(r * 0.97, r * 0.97, w * 0.7, 40, 1), M.rubber);
  tread.rotation.x = Math.PI / 2;
  g.add(tread);
  for (const side of [-1, 1]) {
    const wall = mesh(new THREE.TorusGeometry(r * 0.8, r * 0.18, 12, 40), M.rubber);
    wall.position.z = side * w * 0.32;
    g.add(wall);
  }
  const rim = mesh(new THREE.CylinderGeometry(r * 0.6, r * 0.6, w * 0.82, 32, 1), M.rim);
  rim.rotation.x = Math.PI / 2;
  g.add(rim);
  for (const side of [-1, 1]) {
    const face = mesh(new THREE.CircleGeometry(r * 0.56, 32), M.rim);
    face.position.z = side * w * 0.415;
    if (side < 0) face.rotation.y = Math.PI;
    g.add(face);
    for (let k = 0; k < 5; k++) {
      const sp = mesh(new THREE.BoxGeometry(r * 0.5, r * 0.11, 0.012), M.rim);
      const a = (k * 2 * Math.PI) / 5;
      sp.position.set(Math.cos(a) * r * 0.27, Math.sin(a) * r * 0.27, side * w * 0.425);
      sp.rotation.z = a;
      g.add(sp);
    }
    const hub = mesh(new THREE.CylinderGeometry(r * 0.12, r * 0.12, 0.03, 16), M.rim);
    hub.rotation.x = Math.PI / 2;
    hub.position.z = side * w * 0.43;
    g.add(hub);
  }
  return g;
}

/** Build a vehicle group. dims {L, W, H} metres; hex body colour. Returns {group, materials}. */
export function makeVehicle(kind, dims, hex) {
  const p = P[kind] || P.sedan;
  const { L, W, H } = dims;
  const M = mats(hex);
  const G = new THREE.Group();
  const bev = Math.min(0.09, 0.045 * W);
  G.add(mesh(extrude(p.body, L, H, W, bev), M.paint));
  G.add(mesh(extrude(p.glass, L, H, W * p.glassW, bev * 0.5), M.glass));
  if (p.roof) {
    const [x0, x1, y0, y1] = p.roof;
    const roof = mesh(new THREE.BoxGeometry((x1 - x0) * L, (y1 - y0) * H, W * p.glassW * 1.01), M.paint);
    roof.position.set(((x0 + x1) / 2 - 0.5) * L, ((y0 + y1) / 2) * H, 0);
    G.add(roof);
  }
  if (p.cargo) {
    const [x0, x1, y0, y1] = p.cargo;
    const box = mesh(new THREE.BoxGeometry((x1 - x0) * L, (y1 - y0) * H, W), M.paint);
    box.position.set(((x0 + x1) / 2 - 0.5) * L, ((y0 + y1) / 2) * H, 0);
    G.add(box);
    const chassis = mesh(new THREE.BoxGeometry(0.98 * L, 0.06 * H, 0.8 * W), M.trim);
    chassis.position.set(0, 0.12 * H, 0);
    G.add(chassis);
  }
  if (kind === 'bus') {                     // door and pillars on the right side
    const door = mesh(new THREE.BoxGeometry(0.05 * L, 0.78 * H, 0.01), M.glass);
    door.position.set(0.40 * L, 0.48 * H, -W / 2 - 0.005);
    G.add(door);
    for (let k = 1; k < 9; k++) {
      const pil = mesh(new THREE.BoxGeometry(0.012 * L, 0.38 * H, W * 1.01), M.paint);
      pil.position.set((k / 9 - 0.5) * L * 0.97, 0.71 * H, 0);
      G.add(pil);
    }
  }
  // B-pillar (cars) for a cleaner greenhouse
  if (kind === 'sedan' || kind === 'suv') {
    const xb = kind === 'sedan' ? .47 : .42;
    const b = mesh(new THREE.BoxGeometry(0.03 * L, 0.36 * H, W * p.glassW * 1.012), M.trim);
    b.position.set((xb - 0.5) * L, 0.76 * H, 0);
    G.add(b);
  }
  const tw = Math.min(0.32, 0.14 * W);
  for (const fx of p.wheels) {
    for (const side of [-1, 1]) {
      const wh = wheel(p.r, tw, M);
      wh.position.set((fx - 0.5) * L, p.r, side * (W / 2 - tw * 0.45));
      G.add(wh);
      // dark wheel arch: upper half-disc in the body side plane (local XY), facing outward, just behind the tyre
      const arch = mesh(new THREE.CircleGeometry(p.r * 1.14, 32, 0, Math.PI), M.trim);
      if (side < 0) arch.rotation.y = Math.PI;
      arch.position.set((fx - 0.5) * L, p.r * 0.98, side * (W / 2 + 0.003));
      G.add(arch);
    }
  }
  if (kind === 'sedan' || kind === 'suv' || kind === 'van' || kind === 'truck') {   // door mirrors
    const mx = kind === 'van' ? 0.68 : kind === 'truck' ? 0.83 : kind === 'suv' ? 0.66 : 0.72;
    for (const side of [-1, 1]) {
      const mir = mesh(new THREE.BoxGeometry(0.035 * L, 0.05 * H, 0.09 * W), M.paint);
      mir.position.set((mx - 0.5) * L, (kind === 'truck' ? 0.62 : 0.6) * H, side * (W / 2 + 0.045 * W));
      G.add(mir);
    }
  }
  for (const side of [-1, 1]) {             // lamps
    const hl = mesh(new THREE.BoxGeometry(0.02 * L, 0.06 * H, 0.18 * W), M.head);
    hl.position.set(0.5 * L + 0.005, p.lights * H, side * 0.33 * W);
    const tl = mesh(new THREE.BoxGeometry(0.02 * L, 0.06 * H, 0.16 * W), M.tail);
    tl.position.set(-0.5 * L - 0.005, (p.lights + 0.04) * H, side * 0.34 * W);
    G.add(hl, tl);
  }
  const all = Object.values(M);
  return { group: G, materials: all, lamps: { tail: M.tail } };
}

/** Solid (measured) or translucent (estimated) rendering. */
export function setEstimated(materials, estimated, alpha = 0.32) {
  for (const m of materials) {
    const want = estimated ? alpha : 1.0;
    if (m.transparent !== estimated) {          // program change only when transparency toggles
      m.transparent = estimated;
      m.depthWrite = !estimated;
      m.needsUpdate = true;
    }
    m.opacity = want;                            // per-frame fade (held pose after a track ends) is uniform-only
  }
}
