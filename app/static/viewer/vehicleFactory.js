// Vehicle factory (INERTIS_3D_VIEWER_UPGRADE.md section 2 with SPEC_CORRECTIONS item 8): car, van, truck, bus only
// (two-wheelers are unsupported by the pipeline). Primary path: a local app/static/models/<class>.glb if present
// (normalised to metric size, wheels on y = 0, front +X). Fallback: the procedural PBR bodies from vehicles.js.
// Display only: sizes are class defaults, never measurements.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { makeVehicle } from './vehicles.js';

export const DIMS = {            // metres (length, width, height), display defaults
  car: { L: 4.50, W: 1.85, H: 1.45, kind: 'sedan' },
  van: { L: 5.10, W: 2.00, H: 2.05, kind: 'van' },
  truck: { L: 7.50, W: 2.45, H: 2.95, kind: 'truck' },
  bus: { L: 11.00, W: 2.50, H: 3.10, kind: 'bus' },
};
export const NEUTRAL_GREY = '#8c8c8c';

const glbCache = new Map();      // class -> Promise<THREE.Group|null>
let available = null;            // /api/models lists the .glb files present (avoids 404 probes)
function loadGlb(cls) {
  available = available || fetch('/api/models').then((r) => (r.ok ? r.json() : { available: [] }))
    .then((j) => new Set(j.available || [])).catch(() => new Set());
  if (!glbCache.has(cls)) {
    glbCache.set(cls, available.then((set) => (set.has(cls)
      ? new GLTFLoader().loadAsync(`/static/models/${cls}.glb`).then((g) => g.scene).catch(() => null) : null)));
  }
  return glbCache.get(cls);
}

function contactShadow(L, W) {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grd = g.createRadialGradient(64, 64, 8, 64, 64, 64);
  grd.addColorStop(0, 'rgba(0,0,0,0.55)');
  grd.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grd;
  g.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(L * 1.25, W * 1.6),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, opacity: 0.8 }));
  m.rotation.x = -Math.PI / 2;
  m.position.y = 0.015;
  m.renderOrder = 1;
  return m;
}

function normaliseGlb(src, d, hex) {
  const obj = src.clone(true);
  const box = new THREE.Box3().setFromObject(obj);
  const size = box.getSize(new THREE.Vector3());
  const s = d.L / Math.max(size.x, size.z, 1e-6);
  obj.scale.setScalar(s);
  const b2 = new THREE.Box3().setFromObject(obj);
  const c = b2.getCenter(new THREE.Vector3());
  obj.position.set(-c.x, -b2.min.y, -c.z);
  const materials = [];
  obj.traverse((m) => {
    if (!m.isMesh) return;
    m.castShadow = m.receiveShadow = true;
    m.material = m.material.clone();
    if (/paint|body/i.test(m.material.name || m.name || '')) {
      m.material = new THREE.MeshPhysicalMaterial({ color: new THREE.Color(hex), roughness: 0.45, metalness: 0.1, clearcoat: 0.4 });
      m.material.userData.paint = true;
    }
    materials.push(m.material);
  });
  const g = new THREE.Group();
  g.add(obj);
  return { group: g, materials };
}

// Returns {group, materials, dims, label}; group local frame: +X forward, y = 0 on the ground.
export async function buildVehicle(cls, hex) {
  const key = DIMS[cls] ? cls : 'car';
  const d = DIMS[key];
  const colour = hex || NEUTRAL_GREY;
  const glb = await loadGlb(key);
  const v = glb ? normaliseGlb(glb, d, colour) : makeVehicle(d.kind, { L: d.L, W: d.W, H: d.H }, colour);
  v.group.traverse((m) => { if (m.isMesh) { m.castShadow = true; m.receiveShadow = true; } });
  v.group.add(contactShadow(d.L, d.W));
  return { ...v, dims: d, source: glb ? 'glb' : 'procedural', cls: key };
}
