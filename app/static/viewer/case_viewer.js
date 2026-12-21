// Viewer: extends the base viewer for display only.
//  * Only Vehicle A and Vehicle B by default; other traffic behind "Show other traffic" (default off).
//  * Post-impact motion from <job>/report_files/motion.json (src/inertis/report/postimpact.py): where a collision vehicle's track
//    ends before it stops, its later motion is APPENDED after the last measured sample, applied relative to the
//    viewer's own display-smoothed end pose, so the join is exact (no jump). Measured samples are never changed.
//    The extrapolated part is drawn dashed with the label "extrapolated, not measured", plus a translucent band for
//    the range of stopping positions. Extrapolated poses are 'estimated' (translucent), like every estimated pose.
//  * "Cinematic" camera preset: smoothly frames both vehicles through the impact.
//  * Dark scene chrome.
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { NamedViewer } from './named_viewer.js';

const CIN_DEFAULT = { min_dist_m: 14.0, dist_per_sep: 1.6, height_frac: 0.55, orbit_deg_per_s: 6.0, smooth: 0.08 };

export class CaseViewer extends NamedViewer {
  constructor(container, opts = {}) {
    super(container, opts);
    this.showOther = !!opts.showOther;
    this.cin = { ...CIN_DEFAULT, ...(opts.cinematic || {}) };
    this.extLabel = opts.extLabel || 'extrapolated, not measured';
    this.extGroup = new THREE.Group();
    this.cinematic = false;
  }

  async load(rep, identity = null, motion = null) {
    this.motion = motion;
    const info = await super.load(rep, identity);
    this._sizeGuard(identity);
    this._extend(rep);
    this.scene.add(this.extGroup);
    this.scene.background = new THREE.Color(this.opts.background || 0x1b1b1f);
    this.setTime(this.t);
    return { ...info, names: this.names(), extrapolated: this.vehicles.filter((x) => x.ext).map((x) => x.letter) };
  }

  // At the exact time of the last measured sample the base rule pairs it with the NEXT sample, which is now an
  // extrapolated one; give that instant the verdict the viewer gives it (last two measured samples).
  poseAt(x, t) {
    const p = super.poseAt(x, t);
    if (p && x.ext && x.ext.nMeas >= 2 && Math.abs(t - x.ext.t0) < 1e-9) {
      const P = x.v.points, a = P[x.ext.nMeas - 2], b = P[x.ext.nMeas - 1];
      p.measured = (b.t - a.t) <= x.v.maxGap && a.source === 'measured' && b.source === 'measured';
    }
    return p;
  }

  timeRange() {
    const tr = this.rep.time_range_s;
    let t1 = tr[1];
    for (const x of this.vehicles) if (x.ext) t1 = Math.max(t1, x.ext.t1);
    return [tr[0], t1];
  }

  // E: an implausible estimated size keeps the class-default body (identity says size_reliable false)
  _sizeGuard(identity) {
    const ids = new Map(((identity && identity.vehicles) || []).map((v) => [v.track_id, v]));
    for (const x of this.vehicles) {
      const id = ids.get(x.v.id);
      if (id && id.model && id.model.size_reliable === false) {
        const s = x.group.scale;
        x.dims = { L: x.dims.L / s.x, H: x.dims.H / s.y, W: x.dims.W / s.z };
        x.group.scale.set(1, 1, 1);
        x.sizeNote = 'size not reliable';
      }
    }
  }

  _extend(rep) {
    const M = (this.motion && this.motion.vehicles) || {};
    const clipEnd = rep.time_range_s[1];
    for (const x of this.vehicles) {
      const e = M[String(x.v.id)];
      if (!e || !e.extrapolated || !e.rel || e.rel.length < 2) continue;
      const v = x.v, n = v.points.length, tEnd = v.points[n - 1].t;
      const S0 = v.smooth[n - 1], h0 = v.hSmooth[n - 1], R0 = v.rawPath[n - 1], hr = v.hRaw[n - 1];
      const line = [new THREE.Vector3(S0.x, 0.07, S0.y)];
      let last = null;
      for (const [tau, s, yaw, ox, oy] of e.rel) {
        if (tau <= 0) continue;
        const sx = S0.x + s * Math.cos(h0) + ox, sy = S0.y + s * Math.sin(h0) + oy;
        last = { t: tEnd + tau, sx, sy, h: h0 + yaw, rx: R0.x + s * Math.cos(hr) + ox, ry: R0.y + s * Math.sin(hr) + oy, hr: hr + yaw };
        this._push(v, last);
        line.push(new THREE.Vector3(sx, 0.07, sy));
      }
      if (!last) continue;
      const hold = Math.max(clipEnd, last.t);
      if (hold > last.t + 1e-3) this._push(v, { ...last, t: hold });      // stopped: stays at its final pose
      this._arcs(x);
      x.ext = { t0: tEnd, t1: hold, stop_t: last.t, nMeas: n };
      // dashed extrapolated path + label
      const g = new THREE.BufferGeometry().setFromPoints(line);
      const ln = new THREE.Line(g, new THREE.LineDashedMaterial({ color: x.idColour, dashSize: 0.55, gapSize: 0.35, transparent: true, opacity: 0.95 }));
      ln.computeLineDistances(); ln.renderOrder = 3; this.extGroup.add(ln);
      const el = document.createElement('div'); el.className = 'ext-label'; el.textContent = this.extLabel;
      el.style.borderColor = x.idColour;
      const lab = new CSS2DObject(el); const mid = line[Math.floor(line.length / 2)];
      lab.position.set(mid.x, 0.6, mid.z); this.extGroup.add(lab); x.extLabelObj = lab;
      // stop-range band (Python absolute fan, shifted to the viewer's own end pose)
      if (e.fan_xy && e.start_xy) {
        const dx = S0.x - e.start_xy[0], dy = S0.y - e.start_xy[1];
        const P = e.fan_xy.map(([a, b]) => new THREE.Vector3(a + dx, 0.035, b + dy));
        const fg = new THREE.BufferGeometry().setFromPoints([P[0], P[1], P[2], P[0], P[2], P[3]]);
        const fan = new THREE.Mesh(fg, new THREE.MeshBasicMaterial({ color: x.idColour, transparent: true, opacity: 0.2, depthWrite: false, side: THREE.DoubleSide }));
        fan.renderOrder = 2; this.extGroup.add(fan);
      }
    }
  }

  _push(v, p) {
    v.points.push({ t: p.t, x_m: p.rx, y_m: p.ry, source: 'extrapolated' });
    v.smooth.push({ x: p.sx, y: p.sy }); v.hSmooth.push(p.h);
    v.rawPath.push({ x: p.rx, y: p.ry }); v.hRaw.push(p.hr);
    if (v.accel) v.accel.push(0);
  }

  setShowOther(on) { this.showOther = !!on; this.setTime(this.t); }

  setTime(t) {
    super.setTime(t);
    if (!this.showOther) for (const c of this.context || []) c.group.visible = false;
    if (this.cinematic) this._cinematicTarget();
  }

  setPreset(name) {
    this.cinematic = name === 'cinematic';
    if (this.cinematic) {
      super.setPreset('orbit');
      this.controls.enabled = false;
      this._cinematicTarget(true);
      return;
    }
    return super.setPreset(name);
  }

  // Framing of A and B: centre between them, distance from their separation, a slow orbit tied to scene time
  _cinematicTarget(snap = false) {
    const vis = this.vehicles.filter((x) => x.group.visible);
    if (!vis.length) return;
    const c = new THREE.Vector3();
    for (const x of vis) c.add(x.group.position);
    c.multiplyScalar(1 / vis.length);
    let sep = 0;
    for (const a of vis) for (const b of vis) sep = Math.max(sep, a.group.position.distanceTo(b.group.position));
    const d = Math.max(this.cin.min_dist_m, sep * this.cin.dist_per_sep + 6);
    const tm = this.impactMid() ?? this.t;
    const az = Math.PI / 4 + ((this.t - tm) * this.cin.orbit_deg_per_s * Math.PI) / 180;
    this._cinGoal = { pos: new THREE.Vector3(c.x + d * Math.cos(az), d * this.cin.height_frac, c.z + d * Math.sin(az)), target: c.clone().setY(0.8) };
    if (snap) { this.camera.position.copy(this._cinGoal.pos); this.controls.target.copy(this._cinGoal.target); this.controls.update(); }
  }

  render() {
    if (this.cinematic && this._cinGoal) {
      const a = this.cin.smooth;
      this.camera.position.lerp(this._cinGoal.pos, a);
      this.controls.target.lerp(this._cinGoal.target, a);
      this.camera.lookAt(this.controls.target);
    }
    super.render();
  }
}
