// Viewer used by the app (app/static/app/app.js): the fleet viewer plus the case's display data, the model label and the
// optional scene context switch.
import { FleetViewer } from '/static/viewer/fleet_viewer.js';

const json = async (u) => { const r = await fetch(u); return r.ok ? r.json() : null; };

export class AppViewer extends FleetViewer {
  async load(rep, identity = null, motion = null) {
    const m = /\/cases\/([^/]+)\//.exec(rep._texture_url || ''), jid = m && m[1];
    const disp = jid ? await json(`/api/cases/${jid}/display.json`) : null;
    const info = await super.load(rep, identity, motion, disp && disp.fleet);
    if (disp) { this._labels(disp); this._contextToggle(disp.scene_context, `/api/cases/${jid}/scene/`); }
    return info;
  }

  _labels(disp) {
    const tag = document.createElement('div');
    tag.className = 'view-tag'; tag.id = 'fleetlabel'; tag.textContent = disp.fleet.label;
    this.el.parentElement.appendChild(tag);
  }

  _contextToggle(sc, base) {
    if (!sc || !sc.available) return;
    const row = document.querySelector('.controls');
    if (!row) return;
    const grp = document.createElement('div'); grp.className = 'grp'; grp.id = 'scenectx';
    const lab = document.createElement('label'); lab.className = 'toggle';
    const box = document.createElement('input'); box.type = 'checkbox'; box.id = 'ctx';
    const txt = document.createElement('span'); txt.textContent = sc.label;
    const msg = document.createElement('span'); msg.className = 'small muted'; msg.id = 'ctxmsg';
    lab.append(box, txt); grp.append(lab, msg); row.appendChild(grp);
    const note = document.createElement('div'); note.className = 'view-tag view-ctx'; note.textContent = sc.label; note.hidden = true;
    this.el.parentElement.appendChild(note);
    const set = async () => {
      try {
        if (box.checked && !this.sceneCtx) {
          box.disabled = true; msg.textContent = 'Preparing...';
          const doc = await json(base + 'scene.json');
          if (!doc) throw new Error('not available for this case');
          if (!this._alive) return;
          await this.loadContext(doc, base);
        }
        msg.textContent = ''; this.setContext(box.checked); note.hidden = !this.contextOn;
      } catch (e) { box.checked = false; msg.textContent = String(e.message || e); }
      box.disabled = false;
    };
    box.onchange = set;
    if (sc.default_on) { box.checked = true; set(); }
  }
}
