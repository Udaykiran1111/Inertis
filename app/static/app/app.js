// Inertis single-page app. Local only: every request goes to this computer's own server (127.0.0.1).
// User text (case details) is always escaped before display. No fault or liability is shown or computed.
import { AppViewer } from '/static/viewer/app_viewer.js';

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const api = async (url, opt) => { const r = await fetch(url, opt); const j = await r.json().catch(() => ({})); if (!r.ok) throw Object.assign(new Error(j.detail || r.statusText), { status: r.status, body: j }); return j; };
const kmh = (lo, hi) => (lo == null || hi == null ? 'not available' : `${Math.round(lo * 3.6)} to ${Math.round(hi * 3.6)} km/h`);
const fmtS = (s) => (s == null ? '' : s >= 90 ? `about ${Math.round(s / 60)} min` : `about ${Math.max(5, Math.round(s / 5) * 5)} s`);
let CFG = null, viewer = null, timer = null, cleanup = [];

function tierBadge(t, label) { return t ? `<span class="badge t${t}">${esc(label || CFG.tiers[t].label)}</span>` : '<span class="badge pending">IN PROGRESS</span>'; }
function stopAll() { clearInterval(timer); timer = null; if (viewer) { viewer.dispose(); viewer = null; } cleanup.forEach((f) => f()); cleanup = []; }
function setNav(k) { document.querySelectorAll('[data-nav]').forEach((a) => a.classList.toggle('on', a.dataset.nav === k)); }
function caseMeta(c) {
  const bits = [c.case_number && `Case no. ${esc(c.case_number)}`, c.investigator && esc(c.investigator), c.location && esc(c.location), c.incident_date && esc(c.incident_date)].filter(Boolean);
  return bits.map((b) => `<span>${b}</span>`).join('');
}

// ------------------------------------------------------------------------------------------ router
async function route() {
  stopAll();
  const [, page, id, tab] = (location.hash || '#/').split('/');
  const m = $('#main');
  try {
    if (!page) return newCase(m);
    if (page === 'cases') return cases(m);
    if (page === 'about') return about(m);
    if (page === 'processing') return processing(m, id);
    if (page === 'case') return casePage(m, id, tab || 'summary');
    m.innerHTML = '<p>Page not found.</p>';
  } catch (e) { m.innerHTML = `<div class="card"><p class="err">${esc(e.message)}</p></div>`; }
}

// ------------------------------------------------------------------------------------------ new case
function newCase(m) {
  setNav('new');
  const f = CFG.case_fields;
  const inp = (k, type = 'text') => `<label for="f_${k}">${esc(f[k].label)}${f[k].required ? ' <span class="req">*</span>' : ''}</label>
    <input id="f_${k}" name="${k}" type="${type}" maxlength="${f[k].max_len}" ${f[k].required ? 'required' : ''}>`;
  m.innerHTML = `
  <h1>New case</h1><p class="muted">Reconstruct a road collision from one video. Everything runs automatically on this computer.</p>
  <div class="grid2" style="margin-top:22px">
    <form class="card" id="form" autocomplete="off">
      <h2>Case details</h2>
      ${inp('case_name')}
      <div class="row2"><div>${inp('case_number')}</div><div>${inp('investigator')}</div></div>
      <div class="row2"><div>${inp('location')}</div><div>${inp('incident_date', 'date')}</div></div>
      <label for="f_notes">${esc(f.notes.label)}</label><textarea id="f_notes" name="notes" maxlength="${f.notes.max_len}"></textarea>
      <div class="drop" id="drop"><input type="file" id="file" accept="video/mp4,.mp4" hidden>
        <b>Choose a video</b> or drop it here<br><span class="small muted">.mp4, up to ${CFG.max_duration_s} s and ${CFG.max_upload_mb} MB. Cars, trucks and buses only.</span>
        <div id="fname" class="small" style="margin-top:8px"></div></div>
      <div style="margin-top:18px;display:flex;gap:10px"><button class="btn primary" id="check" type="submit">Upload and check video</button></div>
      <div class="err" id="ferr"></div>
    </form>
    <div class="card" id="pf"><h2>Pre-flight check</h2>
      <p class="muted">After upload, the video is checked before any processing: length, frame timing, sharpness and camera movement.</p>
      <div id="pfbody"></div></div>
  </div>`;
  const file = $('#file'), drop = $('#drop');
  drop.onclick = () => file.click();
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) { file.files = e.dataTransfer.files; showName(); } };
  const showName = () => { $('#fname').textContent = file.files[0] ? `${file.files[0].name} (${(file.files[0].size / 1048576).toFixed(1)} MB)` : ''; };
  file.onchange = showName;
  $('#form').onsubmit = async (e) => {
    e.preventDefault();
    $('#ferr').textContent = '';
    if (!$('#f_case_name').value.trim()) { $('#ferr').textContent = 'Case name is required.'; return; }
    if (!file.files[0]) { $('#ferr').textContent = 'Choose a video file.'; return; }
    const fd = new FormData($('#form'));
    fd.append('file', file.files[0]);
    $('#check').disabled = true; $('#check').textContent = 'Uploading and checking...';
    let j;
    try { j = await api('/api/preflight', { method: 'POST', body: fd }); } catch (err) { j = err.body && err.body.preflight ? err.body : null; if (!j) { $('#ferr').textContent = err.message; $('#check').disabled = false; $('#check').textContent = 'Upload and check video'; return; } }
    $('#check').textContent = 'Checked';
    preflightCard(j);
  };
}

function preflightCard(j) {
  const p = j.preflight, ok = p.accepted, cam = p.camera || {};
  const row = (good, txt) => `<div class="check"><span class="dot" style="background:${good ? 'var(--t1)' : 'var(--t2)'}"></span><div>${txt}</div></div>`;
  $('#pfbody').innerHTML = `
    ${ok ? '' : `<p class="err">${esc(p.reason || 'The video was rejected.')}</p>`}
    ${p.duration_s != null ? row(ok, `Length ${esc(p.duration_s)} s`) : ''}
    ${p.width ? row(true, `Picture ${esc(p.width)} x ${esc(p.height)} px`) : ''}
    ${p.fps_effective ? row(true, `${esc(p.fps_effective)} frames per second (measured)`) : ''}
    ${p.max_pts_gap_s != null ? row(p.max_pts_gap_s <= 0.2, `Largest gap between frames ${esc(p.max_pts_gap_s)} s`) : ''}
    ${p.blur_median != null ? row(p.blur_median >= 50, `Sharpness ${esc(p.blur_median)} ${p.blur_median >= 50 ? '(fine)' : '(blurry)'}`) : ''}
    ${cam.verdict ? row(!p.camera_motion_fail, `Camera: ${esc(cam.verdict)}`) : ''}
    ${p.camera_motion_fail ? '<p class="small muted">A moving camera or a scene cut means road distances cannot be measured. The case will most likely be NOT RECONSTRUCTED.</p>' : ''}
    <div style="margin-top:16px">${ok ? '<button class="btn primary" id="start">Start reconstruction</button>' : ''}</div><div class="err" id="serr"></div>`;
  if (ok) $('#start').onclick = async () => {
    $('#start').disabled = true;
    try { await api('/api/reconstruct', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ job_id: j.job_id }) }); location.hash = `#/processing/${j.job_id}`; }
    catch (e) { $('#serr').textContent = e.message; $('#start').disabled = false; }
  };
}

// ------------------------------------------------------------------------------------------ processing
async function processing(m, id) {
  setNav('cases');
  const c = await api(`/api/cases/${id}`);
  m.innerHTML = `<div class="casehead"><div><p class="muted" style="margin:0">Processing</p><h1>${esc(c.case.case_name)}</h1><div class="meta">${caseMeta(c.case)}</div></div></div>
    <div class="card" style="max-width:760px"><h2>Reconstruction in progress</h2>
    <p class="muted small">You can leave this page; the work continues and the case appears under Cases.</p>
    <div class="progress"><div id="bar" style="width:0%"></div></div>
    <p id="eta" class="small" style="margin-top:8px"></p><ol class="stepper" id="steps"></ol><p class="err" id="perr"></p></div>`;
  const tick = async () => {
    const s = await api(`/api/jobs/${id}/status`);
    $('#steps').innerHTML = s.steps.map((x) => `<li class="${x.state === 'done' ? 'done' : x.state === 'running' ? 'run' : x.state === 'error' ? 'err' : ''}">
      <span class="n">${x.state === 'done' ? '&#10003;' : x.n}</span><span>${esc(x.label)}</span>
      <span class="small muted">${x.state === 'running' ? 'running' : x.state === 'done' ? 'done' : x.state === 'error' ? 'stopped' : ''}</span></li>`).join('');
    const nd = s.steps.filter((x) => x.state === 'done').length;
    $('#bar').style.width = `${Math.round((nd / s.steps.length) * 100)}%`;
    $('#eta').textContent = s.time_left_s != null ? `Time left: ${fmtS(s.time_left_s)} (${s.time_left_basis})` : '';
    if (s.state === 'error') { $('#perr').textContent = `The reconstruction stopped: ${s.error || 'unknown error'}`; clearInterval(timer); }
    if (s.state === 'done') { clearInterval(timer); location.hash = `#/case/${id}/summary`; }
  };
  await tick();
  timer = setInterval(() => tick().catch(() => {}), 1500);
}

// ------------------------------------------------------------------------------------------ cases list
async function cases(m) {
  setNav('cases');
  const j = await api('/api/cases');
  const rows = j.cases;
  m.innerHTML = `<h1>Cases</h1><p class="muted">${rows.length} case${rows.length === 1 ? '' : 's'} on this computer.</p>
    <div class="cases" style="margin-top:20px">${rows.map((r) => {
      const href = r.state === 'done' ? `#/case/${r.job_id}/summary` : r.state === 'running' || r.state === 'queued' ? `#/processing/${r.job_id}` : `#/case/${r.job_id}/summary`;
      const badge = r.tier ? tierBadge(r.tier, r.tier_label) : `<span class="badge pending">${esc((r.state || '').toUpperCase())}</span>`;
      return `<a class="casecard" href="${href}">${badge}<div class="t">${esc(r.case.case_name)}</div>
        <div class="m">${r.case.case_number ? `Case no. ${esc(r.case.case_number)} · ` : ''}${esc((r.created || '').replace('T', ' '))}</div>
        <div class="m">${esc(r.filename || '')}${r.has_report ? ' · report ready' : ''}</div></a>`;
    }).join('') || '<p class="muted">No cases yet. Start with New case.</p>'}</div>`;
}

// ------------------------------------------------------------------------------------------ case page
async function casePage(m, id, tab) {
  setNav('cases');
  const c = await api(`/api/cases/${id}`);
  if (!c.triage) { location.hash = `#/processing/${id}`; return; }
  const T = CFG.tiers[c.tier];
  const tabs = [['summary', 'Summary'], ['replay', '3D Replay'], ['report', 'Report'], ['technical', 'Technical']];
  m.innerHTML = `<div class="casehead"><div>${tierBadge(c.tier)}<h1 style="margin-top:8px">${esc(c.case.case_name)}</h1>
      <div class="meta">${caseMeta(c.case)}<span>${esc(c.preflight && c.preflight.filename)}</span></div></div>
      <div style="display:flex;gap:8px">${c.report_pdf ? `<a class="btn" href="${c.report_pdf}" target="_blank" rel="noopener">Open PDF report</a>` : ''}</div></div>
    <nav class="tabs">${tabs.map(([k, l]) => `<a href="#/case/${id}/${k}" class="${k === tab ? 'on' : ''}">${l}</a>`).join('')}</nav>
    <div id="tab"></div>`;
  const el = $('#tab');
  if (tab === 'summary') return summaryTab(el, c, T, id);
  if (tab === 'replay') return replayTab(el, c, id);
  if (tab === 'report') return reportTab(el, c, id);
  return technicalTab(el, c);
}

function needReport(el, c, id) {
  el.innerHTML = `<div class="card"><p>This case was processed before the report step existed. Build its report now from the saved results (about half a minute).</p>
    <button class="btn primary" id="mk">Build report</button> <span class="err" id="mkerr"></span></div>`;
  $('#mk').onclick = async () => { $('#mk').disabled = true; $('#mk').textContent = 'Building...'; try { await api(`/api/cases/${id}/report`, { method: 'POST' }); route(); } catch (e) { $('#mkerr').textContent = e.message; } };
}

function summaryTab(el, c, T, id) {
  const v = c.report;
  if (!v) return needReport(el, c, id);
  const s = v.summary, ids = new Map((v.identity.vehicles || []).map((x) => [x.track_id, x]));
  const est = (r) => (r.estimated && !r.hidden && !/^not available/.test(r.text || '') ? '<span class="est">ESTIMATED</span>' : '');
  el.innerHTML = `
    <div class="tierbox t${c.tier}">${tierBadge(c.tier)}<p style="margin-top:8px">${esc(T.explain)}</p>
      ${s.reasons.length ? `<ul>${s.reasons.map((r) => `<li>${esc(r)}</li>`).join('')}</ul>` : ''}</div>
    ${s.reconstructed ? `
    <div class="facts">
      <div class="fact"><div class="k">Result</div><div class="v">${esc(s.status)}</div></div>
      <div class="fact"><div class="k">Estimated impact time window</div><div class="v">${esc(s.impact ? s.impact.text : 'not available')}</div></div>
      <div class="fact"><div class="k">Point of contact</div><div class="v" style="font-size:15px">${esc(s.contact ? s.contact.text : 'not available')}</div></div>
    </div>
    <div class="card" style="margin-top:18px"><h2>Vehicles</h2>
      ${s.speeds.map((r) => { const x = ids.get(r.track_id) || {}; const th = x.thumbnail ? `/api/cases/${id}/report_files/thumbs/${x.thumbnail.file}` : '';
        return `<div class="vrow">${th ? `<img src="${th}" alt="">` : '<span></span>'}<div><b><span class="chip" style="background:${esc(r.identity_colour)}"></span>${esc(r.name)}</b>
          <span class="muted small"> · ${esc(r.class || '')}</span><br>
          Before impact: <b>${esc(r.pre.text)}</b>${est(r.pre)} &nbsp; After impact: <b>${esc(r.post.text)}</b>${est(r.post)}</div></div>`; }).join('')}
      ${s.estimated_mode ? '<p class="small muted" style="margin-top:10px">ESTIMATED: speeds come from the vehicle paths alone; a full physics solution was not possible for this video.</p>' : ''}
    </div>` : `<div class="card"><p><b>${esc(s.status)}.</b> No replay, impact time, point of contact or speeds are given for this video.</p></div>`}
    ${s.flag_notes.length ? `<div class="card" style="margin-top:18px"><h2>Quality notes</h2><ul>${s.flag_notes.map((f) => `<li>${esc(f)}</li>`).join('')}</ul></div>` : ''}
    ${v.images.length ? `<div class="card" style="margin-top:18px"><h2>Key frames</h2><div class="imggrid">${v.images.map((im) => `<figure><img src="/api/cases/${id}/${esc(im.file)}" alt=""><figcaption>${esc(im.caption)}</figcaption></figure>`).join('')}</div></div>` : ''}
    <p class="small muted" style="margin-top:18px">${esc(CFG.disclaimer)}</p>`;
}

function reportTab(el, c, id) {
  if (!c.report_html) return needReport(el, c, id);
  el.innerHTML = `<div style="display:flex;gap:10px;margin-bottom:14px"><a class="btn primary" href="${c.report_pdf}" target="_blank" rel="noopener">Open PDF</a>
    <a class="btn" href="${c.report_pdf}" download>Download PDF</a><a class="btn" href="${c.report_html}" target="_blank" rel="noopener">Open HTML</a>
    <span class="small muted" style="align-self:center">${esc(c.report ? `Generated ${c.report.generated} · PDF by ${c.report.report.pdf_method}` : '')}</span></div>
    <iframe class="report" src="${c.report_html}" title="Report"></iframe>`;
}

function technicalTab(el, c) {
  const t = c.technical, cs = t.case, v4 = cs.v4 || {}, s9 = cs.stage9 || {}, v = c.report;
  const tr = (k, val) => `<tr><td>${esc(k)}</td><td class="mono">${esc(typeof val === 'object' ? JSON.stringify(val) : val)}</td></tr>`;
  el.innerHTML = `<div class="card"><h2>Technical detail</h2><p class="small muted">Technical names, kept here and in the report appendix only.</p>
    <h3>Pipeline</h3><table class="t">${tr('Stage 8 status', v4.status)}${tr('pair (track ids)', v4.pair)}${tr('t_range_s', v4.t_range_s)}${tr('Stage 1 gate', v4.gate)}
      ${tr('Stage 9 mode', s9.status)}${tr('tier', `${c.triage.tier} ${c.triage.badge}`)}${tr('tier 3 codes', c.triage.tier3_reasons)}${tr('tier 2 codes', c.triage.tier2_reasons)}
      ${tr('flag codes', c.triage.flag_codes)}${tr('pipeline wall time (s)', t.pipeline_wall_s)}</table>
    <h3>Flags (verbatim)</h3><table class="t">${[...(v4.gate_reasons || []), ...(v4.calib_flags || []), ...(s9.flags || [])].map((f) => `<tr><td class="mono">${esc(f)}</td></tr>`).join('') || '<tr><td>none</td></tr>'}</table>
    <h3>Stage 9 speed rows (m/s, raw)</h3><table class="t"><tr><th>vehicle</th><th>quantity</th><th>kind</th><th>lo</th><th>hi</th></tr>
      ${(s9.speeds || []).map((s) => `<tr><td>${esc(s.vehicle)}</td><td>${esc(s.quantity)}</td><td>${esc(s.kind)}</td><td>${esc(s.lo?.toFixed?.(3))}</td><td>${esc(s.hi?.toFixed?.(3))}</td></tr>`).join('')}</table>
    <h3>Stage timings</h3><table class="t">${(t.stages || []).map((s) => `<tr><td>${esc(s.name)}</td><td class="mono">${esc(s.elapsed_s)} s</td></tr>`).join('')}</table>
    <h3>Pre-flight</h3><table class="t">${Object.entries(c.preflight || {}).map(([k, val]) => tr(k, val)).join('')}</table>
    ${v ? `<h3>Vehicles: identity, colour, display model</h3><p class="small mono">${esc(v.identity.rule)}</p><table class="t"><tr><th>name</th><th>track</th><th>class</th><th>colour (source)</th><th>model (source)</th></tr>
      ${v.identity.vehicles.filter((x) => x.role === 'collision').map((x) => `<tr><td>${esc(x.name)}</td><td>${esc(x.track_id)}</td><td>${esc(x.class)}</td><td>${esc(x.body_colour)} (${esc(x.body_colour_source)})</td><td>${esc(x.model.model || x.model.procedural_class)} (${esc(x.model.source)})</td></tr>`).join('')}</table>
      <h3>Configuration</h3><table class="t">${tr('software', v.software_version)}${tr('config hash', v.config_hash.sha256)}${v.config_hash.files.map((f) => tr(f.path, f.sha256)).join('')}${tr('video sha256', v.video.sha256)}</table>` : ''}
    <p class="small muted">${esc(c.tier_note)}</p></div>`;
}

// ------------------------------------------------------------------------------------------ 3D replay
async function replayTab(el, c, id) {
  if (!c.replay_url) { el.innerHTML = `<div class="card withheld"><h2>No 3D replay</h2><p>${esc(CFG.tiers[3].explain)}</p></div>`; return; }
  const V = CFG.viewer;
  el.innerHTML = `
  <div class="stage" id="stage">
    <div class="viewport" id="vp3"><div class="v3d" id="v3d"></div><div class="hud" id="hud"></div>
      <div class="vbanner" id="vban"></div><div class="legend" id="legend"></div></div>
    <div class="viewport" id="vpv" hidden><video id="vid" src="${c.video_url}" muted playsinline preload="auto"></video></div>
  </div>
  <div class="timeline"><div class="imp" id="imp"></div><input type="range" id="scrub" min="0" max="1" step="0.001" value="0"><div class="lab"><span id="tnow">0.00 s</span><span id="tend"></span></div></div>
  <div class="controls">
    <div class="grp"><button class="btn sm" id="back" title="Previous frame (left arrow)">&#9664;&#9664;</button><button class="btn sm primary" id="play" title="Play / pause (space)">Play</button><button class="btn sm" id="fwd" title="Next frame (right arrow)">&#9654;&#9654;</button>
      <select id="rate" title="Playback speed">${V.slow_motion_rates.map((r) => `<option value="${r}" ${r === 1 ? 'selected' : ''}>${r}x</option>`).join('')}</select>
      <button class="btn sm" id="toimp">Go to impact</button></div>
    <div class="grp" id="presets">${[['cinematic', 'Cinematic'], ['cctv', 'CCTV view'], ['top', 'Top'], ['followA', 'Follow A'], ['followB', 'Follow B'], ['free', 'Free']].map(([k, l]) => `<button class="btn sm" data-p="${k}">${l}</button>`).join('')}</div>
    <div class="grp"><label class="toggle"><input type="checkbox" id="fx" ${V.impact_effects_default ? 'checked' : ''}> ${esc(V.impact_effects_label)}</label>
      <label class="toggle"><input type="checkbox" id="oth" ${V.show_other_traffic_default ? 'checked' : ''}> ${esc(V.show_other_traffic_label)}</label></div>
    <div class="grp"><label class="toggle"><input type="checkbox" id="arr" checked> Speed arrows</label><label class="toggle"><input type="checkbox" id="gh" checked> Ghost trails</label><label class="toggle"><input type="checkbox" id="lab" checked> Labels</label></div>
    <div class="grp"><button class="btn sm" id="side">Side by side</button><button class="btn sm" id="fs" title="Full screen (F); Esc exits">Full screen</button></div>
  </div>
  <p class="small muted" id="vnote"></p>`;
  const [rep, ident, motion] = await Promise.all([api(c.replay_url), c.report ? api(`/api/cases/${id}/report_files/identity.json`).catch(() => null) : null,
    c.report ? api(`/api/cases/${id}/report_files/motion.json`).catch(() => null) : null]);
  viewer = new AppViewer($('#v3d'), { effects: V.impact_effects_default, showOther: V.show_other_traffic_default, cinematic: V.cinematic,
    extLabel: CFG.extrapolated_label, thumbUrl: (tid, f) => `/api/cases/${id}/report_files/thumbs/${f}` });
  const info = await viewer.load(rep, ident, motion);
  const [t0, t1] = viewer.timeRange(), scrub = $('#scrub');
  scrub.min = t0; scrub.max = t1; $('#tend').textContent = `${t1.toFixed(2)} s`;
  if (viewer.impact) { const a = (viewer.impact[0] - t0) / (t1 - t0), b = (viewer.impact[1] - t0) / (t1 - t0); Object.assign($('#imp').style, { left: `${a * 100}%`, width: `${Math.max(0.4, (b - a) * 100)}%` }); $('#imp').title = 'Estimated impact time window'; }
  const sm = c.report && c.report.summary, speedBy = new Map(((sm && sm.speeds) || []).map((r) => [r.track_id, r]));
  const estMode = rep.mode === 'estimated' || (sm && sm.estimated_mode);
  $('#vban').innerHTML = `${estMode ? '<span class="estlabel">ESTIMATED MODE: positions at contact are estimated, not measured</span>' : ''}<span class="fxlabel" id="fxl">${esc(V.impact_effects_label)}</span><span>Solid = measured · translucent = estimated</span>`;
  $('#legend').innerHTML = info.names.map((n) => `<div><span class="chip" style="background:${esc(n.colour)}"></span>${esc(n.name)} <span class="muted">(${esc(n.model)})</span></div>`).join('') +
    (info.extrapolated.length ? `<div><span class="dash"></span>${esc(CFG.extrapolated_label)} (${info.extrapolated.map((l) => `Vehicle ${esc(l)}`).join(', ')})</div>` : '') +
    '<div id="othleg" hidden><span class="chip" style="background:#d6dbe1"></span>Other traffic</div><div><span class="chip" style="background:#dc2626"></span>Point of contact (estimated area)</div>';
  const hud = (t) => {
    const imp = viewer.impact, phase = imp ? (t < imp[0] ? 'pre' : t > imp[1] ? 'post' : 'imp') : 'pre';
    $('#hud').innerHTML = info.names.map((n) => { const r = speedBy.get(n.track_id); if (!r) return '';
      const e = (q) => (q.estimated && !q.hidden && !/^not available/.test(q.text || '') ? ' <span class="est">ESTIMATED</span>' : '');
      return `<div class="h" style="border-left-color:${esc(n.colour)}"><b>${esc(n.name)}</b><br>
        <span class="ph ${phase === 'pre' ? 'on' : ''}">Before impact: ${esc(r.pre.text)}${e(r.pre)}</span><br>
        <span class="ph ${phase === 'post' ? 'on' : ''}">After impact: ${esc(r.post.text)}${e(r.post)}</span></div>`; }).join('') +
      (phase === 'imp' ? '<div class="h" style="border-left-color:#dc2626"><b>Impact window</b></div>' : '');
  };
  const vid = $('#vid');
  let playing = false, side = false, last = 0, lastHud = '';
  const setT = (t, fromVideo = false) => {
    t = Math.max(t0, Math.min(t1, t)); viewer.setTime(t); scrub.value = t; $('#tnow').textContent = `${t.toFixed(2)} s`;
    const key = viewer.impact ? (t < viewer.impact[0] ? 'pre' : t > viewer.impact[1] ? 'post' : 'imp') : 'x';
    if (key !== lastHud) { hud(t); lastHud = key; }
    if (side && !fromVideo && Math.abs(vid.currentTime - t) > 0.05) vid.currentTime = t;
  };
  const rate = () => parseFloat($('#rate').value);
  const loop = (now) => {
    if (!viewer) return;
    if (playing) {
      if (side) { vid.playbackRate = Math.max(0.0625, rate() * viewer.rateAt(vid.currentTime)); setT(vid.currentTime, true); if (vid.ended || vid.currentTime >= t1) stop(); }
      else { const dt = Math.min(0.1, (now - last) / 1000); setT(viewer.t + dt * rate() * viewer.rateAt(viewer.t)); if (viewer.t >= t1) stop(); }
    }
    last = now; requestAnimationFrame(loop);
  };
  const start = () => { if (viewer.t >= t1 - 1e-3) setT(t0); playing = true; $('#play').textContent = 'Pause'; if (side) { vid.currentTime = viewer.t; vid.play(); } };
  const stop = () => { playing = false; $('#play').textContent = 'Play'; vid.pause(); };
  requestAnimationFrame((n) => { last = n; loop(n); });
  scrub.oninput = () => { stop(); setT(parseFloat(scrub.value)); };
  $('#play').onclick = () => (playing ? stop() : start());
  $('#back').onclick = () => { stop(); setT(viewer.stepFrame(-1)); };
  $('#fwd').onclick = () => { stop(); setT(viewer.stepFrame(1)); };
  $('#toimp').onclick = () => { stop(); if (viewer.impact) setT(viewer.impact[0] - 1.0); };
  const presetBtns = [...document.querySelectorAll('#presets [data-p]')];
  const markPreset = (p) => presetBtns.forEach((b) => b.classList.toggle('on', b.dataset.p === p));
  presetBtns.forEach((b) => { b.onclick = () => { viewer.setPreset(b.dataset.p); markPreset(b.dataset.p); }; if (!info.names.some((n) => `follow${n.letter}` === b.dataset.p) && b.dataset.p.startsWith('follow')) b.disabled = true; });
  markPreset(viewer.preset === 'cctv' ? 'cctv' : 'free');
  $('#fx').onchange = () => { viewer.setEffects($('#fx').checked); $('#fxl').style.display = $('#fx').checked ? '' : 'none'; };
  $('#arr').onchange = () => viewer.setArrows($('#arr').checked);
  $('#oth').onchange = () => { viewer.setShowOther($('#oth').checked); $('#othleg').hidden = !$('#oth').checked; };
  $('#othleg').hidden = !$('#oth').checked;
  $('#gh').onchange = () => viewer.setGhosts($('#gh').checked);
  $('#lab').onchange = () => viewer.setLabels($('#lab').checked);
  $('#side').onclick = () => { side = !side; $('#vpv').hidden = !side; $('#stage').classList.toggle('side', side); $('#side').classList.toggle('on', side); stop(); vid.currentTime = viewer.t; viewer.resize(); };
  const fs = () => { const s = $('#stage'); if (document.fullscreenElement) document.exitFullscreen(); else s.requestFullscreen && s.requestFullscreen(); };
  $('#fs').onclick = fs;
  const key = (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName) && e.target.type !== 'checkbox' && e.target.type !== 'range') return;
    if (e.key === 'f' || e.key === 'F') { e.preventDefault(); fs(); }
    else if (e.key === ' ') { e.preventDefault(); playing ? stop() : start(); }
    else if (e.key === 'ArrowRight') { stop(); setT(viewer.stepFrame(1)); }
    else if (e.key === 'ArrowLeft') { stop(); setT(viewer.stepFrame(-1)); }
  };
  document.addEventListener('keydown', key);
  const onfs = () => setTimeout(() => viewer && viewer.resize(), 50);
  document.addEventListener('fullscreenchange', onfs);
  cleanup.push(() => { document.removeEventListener('keydown', key); document.removeEventListener('fullscreenchange', onfs); playing = false; });
  $('#vnote').textContent = `${info.extrapolated.length ? `Dashed: ${CFG.extrapolated_label}. ` : ''}Display only: vehicle models, colours, wheel motion, arrows, trails and impact effects are a visual aid; the numbers are in the Summary. ${info.gap && info.gap.flagged ? 'Note: at the contact time the two bodies are drawn apart; vehicles are never moved to fake contact.' : ''}`;
  setT(viewer.impact ? Math.max(t0, viewer.impact[0] - 1.0) : t0);
  if (window.innerWidth >= 1100) $('#side').onclick();          // video and replay side by side by default on wide screens
  window.__viewer = viewer;
}

// ------------------------------------------------------------------------------------------ about
async function about(m) {
  setNav('about');
  const a = await api('/api/about');
  m.innerHTML = `<h1>About Inertis</h1><p class="muted">${esc(a.software_version)}</p>
    <div class="grid2" style="margin-top:20px"><div class="card"><h2>What it does</h2>
      <p>Inertis rebuilds a road collision from one video (CCTV, dashcam or phone) as a 3D replay. It estimates when and where the vehicles touched and how fast they moved, always as ranges.</p>
      <p>It reports objective movement facts only. <b>No fault or liability is assigned.</b></p>
      <h3>Quality labels</h3>${[1, 2, 3].map((t) => `<p>${tierBadge(t)} ${esc(CFG.tiers[t].explain)}</p>`).join('')}
      <p class="small muted">${esc(CFG.tier_note)}</p>
      <h3>Offline</h3><p>${esc(a.offline)}</p><div class="card" style="margin-top:14px;background:var(--bg)"><b>${esc(a.disclaimer)}</b></div></div>
    <div class="card"><h2>Third-party assets</h2><table class="t"><tr><th>model</th><th>author</th><th>licence</th></tr>
      ${a.models.map((x) => `<tr><td>${esc(x.name)}</td><td>${esc(x.author)}</td><td>${esc(x.licence)}</td></tr>`).join('')}</table>
      <p class="small muted">Full list with links and attribution text: app/static/models/fleet/LICENSES.md</p>
      ${Object.entries(a.not_available || {}).map(([k, v]) => `<p class="small"><b>${esc(k)}:</b> ${esc(v)}</p>`).join('')}
      <h3>Fonts and libraries</h3><ul>${a.fonts.map((f) => `<li>${esc(f.name)}: ${esc(f.licence)}</li>`).join('')}<li>${esc(a.three)}</li></ul>
      <p class="small muted">${esc(a.logo)}</p></div></div>`;
}

// ------------------------------------------------------------------------------------------ start
(async () => {
  CFG = await api('/api/config');
  $('#ver').textContent = CFG.software_version;
  $('#footnote').textContent = CFG.disclaimer;
  window.addEventListener('hashchange', route);
  route();
})();
