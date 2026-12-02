/* x2u-calib's page: photos -> composite -> clicks -> save. Coordinates are the full-resolution photo's pixels. */
'use strict';

// ------------------------------------------------------------------ the clicks (no DOM: tests/calib_steps.test.cjs)
const STEPS = [
  { key: 'crop_l', group: 'crop' }, { key: 'crop_r', group: 'crop' },
  { key: 'near_left', group: 'quad' }, { key: 'near_right', group: 'quad' },
  { key: 'far_right', group: 'quad' }, { key: 'far_left', group: 'quad' },
  { key: 'marker_1', group: 'marker' }, { key: 'marker_2', group: 'marker' },
  { key: 'marker_3', group: 'marker' }, { key: 'marker_4', group: 'marker' },
  { key: 'origin', group: 'origin' },
];
const OPTIONAL = ['marker', 'origin'];
const QUAD = ['near_left', 'near_right', 'far_right', 'far_left'];
const keysOf = (group) => STEPS.filter((s) => s.group === group).map((s) => s.key);

class Picker {
  constructor() { this.reset(); }
  reset() { this.points = {}; this.skipped = {}; this.history = []; }
  next() { return STEPS.find((s) => !this.points[s.key] && !this.skipped[s.group]) || null; }
  click(x, y) {
    const step = this.next();
    if (!step) return null;
    this.points[step.key] = [x, y];
    this.history.push({ key: step.key });
    return step.key;
  }
  canSkip() { const step = this.next(); return !!step && OPTIONAL.includes(step.group); }
  skip() {
    if (!this.canSkip()) return;
    const group = this.next().group, removed = {};
    for (const key of keysOf(group)) if (this.points[key]) { removed[key] = this.points[key]; delete this.points[key]; }
    this.skipped[group] = true;
    this.history.push({ group, removed });
  }
  undo() {
    const last = this.history.pop();
    if (!last) return;
    if (last.key) delete this.points[last.key];
    else { delete this.skipped[last.group]; Object.assign(this.points, last.removed); }
  }
  move(key, x, y) { if (this.points[key]) this.points[key] = [x, y]; }
  /** The point nearest (x, y) within r (a line is held where it was clicked). */
  hit(x, y, r) {
    let best = null, at = r;
    for (const [key, [px, py]] of Object.entries(this.points)) {
      const d = Math.hypot(px - x, py - y);
      if (d <= at) { best = key; at = d; }
    }
    return best;
  }
  /** Start from a saved zone ({image_size, crop_x, floor_quad}) for an image of w x h. */
  load(zone, w, h) {
    this.reset();
    const sx = w / zone.image_size[0], sy = h / zone.image_size[1];
    this.points.crop_l = [zone.crop_x[0] * sx, h / 2];
    this.points.crop_r = [zone.crop_x[1] * sx, h / 2];
    QUAD.forEach((key, i) => { this.points[key] = [zone.floor_quad[i][0] * sx, zone.floor_quad[i][1] * sy]; });
  }
  /** Points clicked earlier (a snap's meta.json). */
  restore(marker, origin) {
    if (marker?.length === 4 && !this.skipped.marker) marker.forEach((p, i) => { this.points['marker_' + (i + 1)] = [...p]; });
    if (origin && !this.skipped.origin) this.points.origin = [...origin];
  }
  full(group) { return keysOf(group).every((key) => this.points[key]); }
  get zoneReady() { return this.full('crop') && this.full('quad'); }
  /** A marker half clicked is neither given nor skipped. */
  get groundReady() { return this.full('marker') || !keysOf('marker').some((key) => this.points[key]); }
  ground() {
    return { marker_px: this.full('marker') ? keysOf('marker').map((key) => this.points[key]) : null,
      origin_px: this.points.origin || null };
  }
  /** The ground alone; ``image_wh``: the clicked image's size (the server scales to the calibration's). */
  groundBody(w, h) { return { image_wh: [w, h], ...this.ground() }; }
  body(w, h) {
    return { image_wh: [w, h], crop_x: [this.points.crop_l[0], this.points.crop_r[0]],
      quad: QUAD.map((key) => this.points[key]), ...this.ground() };
  }
}

if (typeof module !== 'undefined') module.exports = { Picker, STEPS };

// ------------------------------------------------------------------ the page
function main() {
  const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
  const TEXT = {
    title: ['站位标定', 'Zone calibration'], open_show: ['实时演示', 'Live show'], camera: ['相机', 'camera'],
    view_live: ['实时', 'Live'], view_composite: ['叠图', 'Composite'], view_empty: ['空场', 'Empty floor'], view_frozen: ['定格', 'Freeze'],
    view_frozen_title: ['把现在的实时画面停住，在上面点（不用照片）', 'Freeze the live image and click on it (no photos needed)'],
    show_zone: ['现在的框', 'Current zone'], show_grid: ['地面网格 0.5 m', 'Floor grid 0.5 m'],
    show_poles: ['人高杆 {h} m', '{h} m poles'], show_poles_title: ['在叠图上每个脚点立一根这么高的竖杆：地面标得对，人就正好站在杆上、头顶到杆顶', 'A vertical pole of this height at each foot on the composite: with the ground right, each person fills their pole from feet to head'],
    s_photos: ['1. 拍照', '1. Photos'], s_points: ['2. 在图上点', '2. Click on the image'], s_save: ['3. 保存', '3. Save'],
    s_check: ['4. 核对', '4. Check'], s_dirs: ['照片', 'Photos'],
    photos_about: ['共 {n} 张，约 {s} 秒：空场 {e} 张，再在近左、近右、远右、远左、中间各站一会儿，各 {h} 张。尺度按本人身高算：每个站位都站直、平视前方，穿建身高档案时那双鞋。', '{n} photos in about {s} s: {e} of the empty floor, then {h} with a person at near left, near right, far right, far left and the centre. The scale comes from the person\'s own height: at each spot stand upright, look straight ahead, wear the shoes of the person file.'],
    snap_start: ['开始拍照', 'Take the photos'], cancel: ['取消', 'Cancel'],
    undo: ['撤销', 'Undo'], reset: ['重来', 'Reset'], skip: ['跳过', 'Skip'], load: ['从现在的框改', 'Edit the current zone'],
    load_title: ['把现在的框载入，拖动修改', 'Load the current zone and drag its points'],
    drag_note: ['点好的点可以拖动。', 'Points already clicked can be dragged.'],
    delete_after: ['都成功后删除照片（有人脸）', 'Delete the photos when all succeeded (faces)'],
    save: ['保存', 'Save'], save_ground: ['只更新地面', 'Ground only'],
    save_ground_title: ['不动站位框：用照片重新拟合地面；没有照片就只改标尺和原点', 'The zone stays: fit the ground again from the photos, or without photos move only its scale and origin'],
    check_note: ['切到实时画面，站到区域里：锁定后框变绿。不满意就退回上一个备份。', 'On the live image, stand in the zone: the box turns green when locked. Roll back if it is not right.'],
    rollback: ['退回站位框', 'Roll back zone'], rollback_ground: ['退回地面', 'Roll back ground'],
    p_empty: ['保持空场，把标尺零件平放在地上（区域中间：定原点、核对尺度）', 'Keep the floor empty; lay the scale marker flat at the zone centre (the origin, a check of the scale)'],
    p_near_left: ['站到【近左角】', 'Stand at NEAR LEFT'], p_near_right: ['站到【近右角】', 'Stand at NEAR RIGHT'],
    p_far_right: ['站到【远右角】', 'Stand at FAR RIGHT'], p_far_left: ['站到【远左角】', 'Stand at FAR LEFT'], p_centre: ['站到【中间】', 'Stand at the CENTRE'],
    crop_l: ['左线（只取左右位置）', 'Left line (x only)'], crop_r: ['右线（只取左右位置）', 'Right line (x only)'],
    near_left: ['近左角', 'Near left corner'], near_right: ['近右角', 'Near right corner'], far_right: ['远右角', 'Far right corner'], far_left: ['远左角', 'Far left corner'],
    centre: ['中间', 'Centre'],
    marker_1: ['标尺外角 1（可跳过）', 'Scale marker corner 1 (optional)'], marker_2: ['标尺外角 2', 'Scale marker corner 2'],
    marker_3: ['标尺外角 3', 'Scale marker corner 3'], marker_4: ['标尺外角 4', 'Scale marker corner 4'], origin: ['原点（可跳过）', 'Origin (optional)'],
    h_next: ['点：{what}', 'Click: {what}'], h_done: ['点完了，保存', 'All clicked: save'], h_live: ['先拍照，或者切到「定格」，再在图上点', 'Take the photos, or switch to Freeze, then click on the image'],
    h_snap: ['正在拍照', 'Taking the photos'], h_composing: ['正在叠图…', 'Composing…'], h_saving: ['正在保存、拟合地面…（几秒到几十秒）', 'Saving and fitting the ground… (seconds to tens of seconds)'],
    h_sending: ['正在发到计算端…', 'Sending to the compute end…'],
    cam_ok: ['相机 {w}×{h}', 'Camera {w}×{h}'], cam_wait: ['等相机画面…', 'Waiting for the camera…'], cam_none: ['没开相机，只看照片', 'No camera: photos only'],
    snap_cancelled: ['已取消，照片还在', 'Cancelled, the photos stay'], snap_error: ['拍照出错：', 'Photos failed: '],
    feet_miss: ['这些照片里没看到人：', 'Nobody seen in: '],
    saved: ['站位框已保存', 'Zone saved'], backup_kept: ['旧框备份 ', 'old zone kept as '], ground_ok: ['地面已更新（重启演示后生效）', 'Ground updated (takes effect when the show restarts)'], ground_bad: ['地面没更新：', 'Ground not updated: '],
    deliver_ok: ['已发到计算端：', 'Sent to the compute end:'], deliver_bad: ['没发到计算端：', 'Not sent to the compute end: '],
    deliver_kept: ['（那边的文件没动，可以「再发一次」）', ' (its files are as they were; Send again)'], deliver_again: ['再发一次', 'Send again'],
    delivered: ['计算端', 'Compute end'],
    deleted: ['照片已删除', 'Photos deleted'], not_deleted: ['照片还在，用完请删除', 'The photos stay; delete them when done'], rolled: ['已退回：', 'Rolled back to '],
    zone: ['站位框', 'Zone'], ground: ['地面', 'Ground'], none: ['还没有', 'none yet'], note: ['备注', 'Note'], file: ['文件', 'File'],
    photos_used: ['用了几张', 'Photos used'], poles_off: ['（脚点在地平线以上，没画杆：{n} 个）', ' (feet above the horizon, no pole: {n})'],
    pitch: ['俯角', 'Pitch'], roll: ['滚转', 'Roll'], height: ['相机高', 'Camera height'], scale: ['尺度', 'Scale'], rms: ['残差', 'Residual'],
    scale_marker: ['标尺', 'marker'], scale_assumed_height: ['按身高估计', 'assumed height'], scale_person: ['本人身高', 'person height'],
    warning: ['注意', 'Warning'],
    open: ['打开', 'Open'], delete: ['删除', 'Delete'], photos_n: ['{n} 张', '{n} photos'], no_snaps: ['没有照片', 'No photos'], no_backup: ['没有备份', 'no backup'],
    confirm_delete: ['删除 {n} 的照片？不能恢复。', 'Delete the photos of {n}? This cannot be undone.'],
    confirm_rollback: ['退回到 {n}？现在的会留作备份。', 'Roll back to {n}? The current file becomes a backup.'],
    confirm_small: ['标尺只点了一部分，点完或跳过', 'The scale marker is only partly clicked: finish or skip it'],
    lock_LOCKED: ['已锁定', 'Locked'], lock_ACQUIRING: ['正在锁定…', 'Locking…'], lock_GRACE: ['暂时丢失', 'Briefly lost'], lock_HOLD: ['等待', 'Hold'], lock_IDLE: ['区域里没有人', 'Nobody in the zone'],
    lock_none: ['演示没开，看不到锁定', 'Show not running: no lock state'], lock_uncal: ['演示里还没有框', 'The show has no zone yet'], offline: ['标定程序没有响应', 'x2u-calib does not answer'],
  };
  const COLOR = { crop: '#ffd400', quad: '#36e07f', marker: '#ff5fd2', origin: '#4db5ff' };
  const POLE = { near_left: '#ff8a3d', near_right: '#ffd400', far_right: '#36e07f', far_left: '#4db5ff', centre: '#ff5fd2' };
  const AXIS = { x: '#ff5a4f', y: '#36e07f', z: '#4db5ff' };
  let lang = 'zh';
  try { lang = localStorage.getItem('calib-lang') === 'en' ? 'en' : 'zh'; } catch { /* storage blocked */ }
  const t = (key, values = {}) => Object.entries(values).reduce((s, [k, v]) => s.replaceAll('{' + k + '}', v), TEXT[key]?.[lang === 'en' ? 1 : 0] ?? key);

  const picker = new Picker();
  const canvas = $('#canvas'), context = canvas.getContext('2d');
  const images = { live: null, composite: null, empty: null, frozen: null };
  let view = 'live', state = null, online = true, snap = null, feet = [], grid = null, poles = null, lock = null, busy = '';
  let lastSnap = null, cursor = null, drag = null, flashed = 0, openedOnce = false;

  // ---------------------------------------------------------------- server
  async function get(path) {
    const r = await fetch(path, { cache: 'no-store' });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    return data;
  }
  async function post(path, body = {}) {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    return data;
  }
  const loadImage = (url) => new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(url));
    img.src = url;
  });
  async function pollState() {
    try { state = await get('/api/state'); online = true; } catch { online = false; }
    onState();
    setTimeout(pollState, state?.snap?.state === 'running' ? 150 : 600);
  }
  const noCamera = () => state?.camera?.source === 'none';
  async function pollFrame() {
    if (view === 'live' && !document.hidden && state && !noCamera()) {
      try { images.live = await loadImage('/api/frame.jpg?' + Date.now()); draw(); } catch { /* the status says why */ }
    }
    setTimeout(pollFrame, images.live ? 60 : 500);
  }
  async function pollLock() {
    if (view === 'live' && state?.show) { try { lock = await get('/api/lock'); } catch { lock = null; } renderLock(); draw(); }
    setTimeout(pollLock, 400);
  }
  async function loadGrid() {
    try { grid = await get('/api/grid'); } catch { grid = null; }
    draw();
  }
  /** The check poles at the composite's feet (the ground may change under them: asked again with the grid). */
  async function loadPoles() {
    const at = feet.filter((f) => f.foot), img = images.composite;
    poles = null;
    if (state?.pole_m && at.length && img) {
      try {
        const got = await post('/api/poles', { feet: at.map((f) => f.foot), image_wh: [img.naturalWidth, img.naturalHeight] });
        if (got) poles = { ...got, poles: got.poles.map((p, i) => ({ ...p, position: at[i].position })) };
      } catch { poles = null; }
    }
    render();
    draw();
  }

  // ---------------------------------------------------------------- state -> page
  function onState() {
    const s = state?.snap;
    if (s?.state === 'running' && s.taken !== lastSnap?.taken && lastSnap?.state === 'running') flashed = Date.now();
    if (s && lastSnap?.state === 'running' && lastSnap.name === s.name && s.state === 'done') openSnap(s.name);
    if (s?.state === 'running' && view !== 'live') setView('live');
    const ground = JSON.stringify(state?.ground ?? null);
    if (ground !== onState.ground) { onState.ground = ground; loadGrid(); loadPoles(); }
    lastSnap = s ? { ...s } : null;
    if (state?.opened && !openedOnce) {  // --snap: straight to its composite, with the check on
      openedOnce = true;
      $('#show-grid').checked = true;
      openSnap(state.opened);
    }
    render();
  }
  async function openSnap(name) {
    busy = 'h_composing';
    render();
    try {
      const got = await post('/api/compose', { name });
      const at = '/api/snap/' + encodeURIComponent(name) + '/';
      [images.composite, images.empty] = await Promise.all([loadImage(at + 'composite.jpg?' + Date.now()), loadImage(at + 'empty.jpg?' + Date.now())]);
      feet = got.feet;
      snap = name;
      picker.reset();
      picker.restore(got.marker_px, got.origin_px);
      setView('composite');
      loadPoles();
      const miss = feet.filter((f) => !f.foot).map((f) => f.file);
      say('#snap-result', miss.length ? t('feet_miss') + miss.join(', ') : '');
    } catch (e) { say('#snap-result', e.message); }
    busy = '';
    render();
  }
  function closeSnap() {
    snap = null; feet = []; poles = null; images.composite = images.empty = null;
    if (view === 'composite' || view === 'empty') setView('live');
  }
  async function setView(name) {
    if (name === 'frozen') {
      try { images.frozen = await loadImage('/api/frame.jpg?' + Date.now()); } catch { return; }
    }
    if ((name === 'composite' || name === 'empty') && !images[name]) return;
    view = name;
    render();
    draw();
  }
  const pickable = () => view !== 'live' && !!images[view] && !busy;
  /** The marker lies on the empty floor; people hide it on the composite. */
  function followStep() {
    if (view !== 'composite' && view !== 'empty') return;
    const step = picker.next();
    if (step?.group === 'marker') setView('empty');
    else if (step) setView('composite');
  }

  // ---------------------------------------------------------------- texts
  function say(selector, text, level = '') { const el = $(selector); el.textContent = text; el.dataset.level = level; }
  function render() {
    const s = state?.snap, running = s?.state === 'running', cam = state?.camera;
    const pill = $('#camera-status');
    pill.textContent = !online ? t('offline') : !cam ? '' : cam.source === 'none' ? t('cam_none') : cam.ok ? t('cam_ok', { w: cam.image_wh[0], h: cam.image_wh[1] }) : cam.error || t('cam_wait');
    pill.dataset.level = online && cam?.ok ? 'good' : cam?.source === 'none' ? '' : 'bad';
    $('#poles-check').hidden = !state?.pole_m;
    $('#poles-label').textContent = t('show_poles', { h: state?.pole_m ?? '' });
    if (state?.show) $('#show-link').href = new URL(state.show).protocol + '//' + (location.hostname || '127.0.0.1') + ':' + (new URL(state.show).port || 80) + '/';
    for (const b of $$('[data-view]')) {
      const v = b.dataset.view;
      b.setAttribute('aria-pressed', String(v === view));
      b.disabled = running || ((v === 'composite' || v === 'empty') && !images[v]) || (v === 'frozen' && !cam?.ok);
    }
    const p = state?.plan;
    if (p) {
      const people = p.positions.length - 1;
      $('#photos-about').textContent = t('photos_about', { n: p.empty + people * p.hold, e: p.empty, h: p.hold,
        s: Math.round((people + 1) * p.move_s + (p.empty - 1 + people * (p.hold - 1)) * p.every_s) });
    }
    $('#snap-start').disabled = running || !cam?.ok || !!busy;
    renderPrompt(s, running);
    if (s && !running && s.state !== 'done') say('#snap-result', s.state === 'error' ? t('snap_error') + s.error : t('snap_cancelled'));
    const next = picker.next();
    $('#steps').replaceChildren(...STEPS.map((step) => {
      const li = document.createElement('li');
      li.textContent = t(step.key);
      li.dataset.state = picker.points[step.key] ? 'done' : picker.skipped[step.group] ? 'skipped' : step === next && pickable() ? 'next' : '';
      return li;
    }));
    $('#hint').textContent = busy ? t(busy) : running ? t('h_snap') : !pickable() ? t('h_live') : next ? t('h_next', { what: t(next.key) }) : t('h_done');
    $('#undo').disabled = !picker.history.length || !!busy;
    $('#reset').disabled = !!busy;
    $('#skip').disabled = !picker.canSkip() || !pickable();
    $('#load').disabled = !state?.zone?.floor_quad || !pickable();
    $('#save').disabled = !!busy || running || !picker.zoneReady || !pickable();
    $('#save-ground').disabled = !!busy || running || !pickable() || !(snap && view !== 'frozen' || picker.full('marker') || picker.points.origin);
    $('#deliver-row').hidden = !state?.deliver;
    $('#deliver-again').disabled = !!busy;
    renderFacts();
    renderBackups('#backup', '#rollback', state?.backups);
    renderBackups('#ground-backup', '#ground-rollback', state?.ground_backups);
    renderSnaps(running);
  }
  function renderPrompt(s, running) {
    const box = $('#prompt');
    box.hidden = !running;
    if (!running) return;
    $('#prompt-text').textContent = t('p_' + s.position);
    $('#prompt-count').textContent = s.taken + ' / ' + s.count;
    $('#prompt-due').textContent = Math.ceil(s.due_in_s ?? 0);
    box.toggleAttribute('data-flash', Date.now() - flashed < 250);
    for (const el of $$('.floor [data-spot]')) el.toggleAttribute('data-on', el.dataset.spot === s.position);
  }
  function renderLock() {
    const pill = $('#lock');
    if (view !== 'live' || !lock) { pill.textContent = ''; return; }
    const z = lock.zone;
    pill.textContent = !lock.ok ? t('lock_none') : !z?.calibrated ? t('lock_uncal') : t('lock_' + z.state);
    pill.dataset.level = z?.state === 'LOCKED' ? 'good' : z?.state === 'GRACE' || z?.state === 'ACQUIRING' ? 'warn' : '';
  }
  function renderFacts() {
    const z = state?.zone, g = state?.ground, rows = [];
    const fixed = (v, n, unit) => (typeof v === 'number' ? v.toFixed(n) + unit : '—');
    rows.push([t('zone'), !z ? t('none') : z.error ? z.error : new Date(z.mtime * 1000).toLocaleString()]);
    if (z?.note) rows.push([t('note'), z.note]);
    rows.push([t('ground'), !g ? t('none') : g.error ? g.error : g.created ?? '']);
    if (state?.calib_file) rows.push([t('file'), state.calib_file]);
    const d = state?.deliver;
    if (d) rows.push([t('delivered'), !d.last ? d.to : d.last.at + ' ' + (d.last.ok ? (d.last.host + ' ' + d.last.files.map((f) => f.name + ' ' + f.sha256.slice(0, 12) + (f.match ? ' ✓' : ' ✗')).join(' · ')) : '✗ ' + d.last.error)]);
    if (g && !g.error) {
      rows.push([t('pitch') + ' / ' + t('roll'), fixed(g.pitch_down_deg, 1, '°') + ' / ' + fixed(g.roll_deg, 1, '°')]);
      rows.push([t('height'), fixed(g.camera_height_m, 2, ' m') + (g.scale ? '（' + t('scale_' + g.scale) + (g.person ? ' ' + g.person : '') + '）' : '')]);
      rows.push([t('rms'), fixed(g.rms_px, 1, ' px') + (g.photos_used != null ? ' · ' + t('photos_used') + ' ' + g.photos_used : '')]);
      for (const w of g.warnings ?? []) rows.push([t('warning'), w]);
    }
    const off = poles?.poles.filter((p) => !p.line).length;
    if (off) rows.push(['', t('poles_off', { n: off })]);
    $('#facts').replaceChildren(...rows.flatMap(([k, v]) => {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = k;
      dd.textContent = v;
      return [dt, dd];
    }));
  }
  function renderBackups(select, button, names = []) {
    const el = $(select), key = lang + names.join();
    $(button).disabled = !names.length || !!busy;
    if (el.dataset.key === key) return;
    el.dataset.key = key;
    el.disabled = !names.length;
    el.replaceChildren(...(names.length ? names : ['']).map((n) => new Option(n || t('no_backup'), n)));
  }
  function renderSnaps(running) {
    const list = state?.snaps ?? [], key = [lang, running, busy, snap, ...list.map((s) => s.name + s.photos)].join();
    const el = $('#snaps');
    if (el.dataset.key === key) return;
    el.dataset.key = key;
    el.replaceChildren(...(list.length ? list.map((s) => {
      const li = document.createElement('li'), name = document.createElement('span');
      const open = document.createElement('button'), del = document.createElement('button');
      const taking = running && state.snap.name === s.name;
      name.textContent = (s.label || s.name) + ' · ' + t('photos_n', { n: s.photos }) + (s.name === snap ? ' ●' : '');
      open.textContent = t('open');
      del.textContent = t('delete');
      del.className = 'danger';
      open.disabled = running || !!busy;
      del.disabled = taking || !!busy;
      del.hidden = s.deletable === false;
      open.onclick = () => openSnap(s.name);
      del.onclick = async () => {
        if (!confirm(t('confirm_delete', { n: s.name }))) return;
        try { await post('/api/delete', { name: s.name }); if (snap === s.name) closeSnap(); } catch (e) { say('#save-result', e.message, 'bad'); }
      };
      li.append(name, open, del);
      return li;
    }) : [Object.assign(document.createElement('li'), { textContent: t('no_snaps') })]));
  }
  function applyLanguage() {
    document.documentElement.lang = lang === 'en' ? 'en' : 'zh-CN';
    document.title = t('title');
    for (const el of $$('[data-i18n]')) el.textContent = t(el.dataset.i18n);
    for (const el of $$('[data-i18n-title]')) el.title = t(el.dataset.i18nTitle);
    for (const b of $$('[data-language]')) b.setAttribute('aria-pressed', String(b.dataset.language === lang));
    render();
    renderLock();
    draw();
  }

  // ---------------------------------------------------------------- canvas
  /** The image's placement in the canvas (CSS px): image pixel (u, v) is drawn at (x + u k, y + v k). */
  function place(img) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const k = Math.min(w / img.naturalWidth, h / img.naturalHeight);
    return { k, x: (w - img.naturalWidth * k) / 2, y: (h - img.naturalHeight * k) / 2 };
  }
  function draw() {
    const ratio = window.devicePixelRatio || 1, img = images[view];
    const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    if (!img) return;
    const at = place(img), iw = img.naturalWidth, ih = img.naturalHeight;
    const X = (u) => at.x + u * at.k, Y = (v) => at.y + v * at.k;
    context.drawImage(img, at.x, at.y, iw * at.k, ih * at.k);
    context.save();
    context.beginPath();
    context.rect(at.x, at.y, iw * at.k, ih * at.k);
    context.clip();
    if ($('#show-grid').checked && grid) drawGrid(X, Y, iw / grid.image_wh[0], ih / grid.image_wh[1]);
    const z = state?.zone;
    if ($('#show-zone').checked && z?.floor_quad) {
      const sx = iw / z.image_size[0], sy = ih / z.image_size[1];
      const locked = view === 'live' && lock?.ok ? lock.zone?.state : '';
      const color = { LOCKED: '#4cc38a', GRACE: '#e8a33a' }[locked] || '#ffffff';
      drawZone(X, Y, ih, z.crop_x.map((x) => x * sx), z.floor_quad.map(([x, y]) => [x * sx, y * sy]), color, color, [6, 5]);
      const box = locked && lock.zone.present && lock.zone.bbox;
      if (box) {
        context.setLineDash([]);
        context.strokeStyle = color;
        context.lineWidth = 3;
        context.strokeRect(X(box[0] * iw), Y(box[1] * ih), (box[2] - box[0]) * iw * at.k, (box[3] - box[1]) * ih * at.k);
      }
    }
    if (view === 'composite' && $('#show-poles').checked && poles && grid) drawPoles(X, Y, iw / poles.image_wh[0], ih / poles.image_wh[1]);
    if (view === 'composite') for (const f of feet) if (f.foot) dot(X(f.foot[0]), Y(f.foot[1]), '#ff5a4f', 3.5, t(f.position));
    if (view !== 'live') {
      const p = picker.points, crop = ['crop_l', 'crop_r'].filter((k) => p[k]).map((k) => p[k][0]);
      drawZone(X, Y, ih, crop, QUAD.filter((k) => p[k]).map((k) => p[k]), COLOR.crop, COLOR.quad, []);
      const marker = keysOf('marker').filter((k) => p[k]).map((k) => p[k]);
      for (const k of ['crop_l', 'crop_r']) if (p[k]) dot(X(p[k][0]), Y(p[k][1]), COLOR.crop, 5);
      for (const q of marker) dot(X(q[0]), Y(q[1]), COLOR.marker, 4);
      for (const k of QUAD) if (p[k]) dot(X(p[k][0]), Y(p[k][1]), COLOR.quad, 5, t(k));
      if (p.origin) dot(X(p.origin[0]), Y(p.origin[1]), COLOR.origin, 5, 'O');
    }
    context.restore();
    if (view !== 'live' && cursor && pickable()) drawLoupe(img, at);
  }
  function drawZone(X, Y, ih, crop, quad, lineColor, quadColor, dash) {
    context.setLineDash(dash);
    context.lineWidth = 2;
    context.strokeStyle = lineColor;
    for (const x of crop) { context.beginPath(); context.moveTo(X(x), Y(0)); context.lineTo(X(x), Y(ih)); context.stroke(); }
    if (quad.length > 1) {
      context.strokeStyle = quadColor;
      context.beginPath();
      quad.forEach(([x, y], i) => (i ? context.lineTo(X(x), Y(y)) : context.moveTo(X(x), Y(y))));
      if (quad.length === 4) context.closePath();
      context.stroke();
    }
    context.setLineDash([]);
  }
  function drawGrid(X, Y, sx, sy) {
    context.lineWidth = 1;
    context.strokeStyle = 'rgba(77, 181, 255, .7)';
    const path = (line) => {
      context.beginPath();
      let pen = false;
      for (const p of line) {
        if (!p) { pen = false; continue; }
        if (pen) context.lineTo(X(p[0] * sx), Y(p[1] * sy)); else context.moveTo(X(p[0] * sx), Y(p[1] * sy));
        pen = true;
      }
      context.stroke();
    };
    grid.lines.forEach(path);
    for (const axis of ['x', 'y', 'z']) {
      const line = grid[axis + '_axis_px']?.filter(Boolean);
      if (!line?.length) continue;
      context.lineWidth = 4;
      context.strokeStyle = AXIS[axis];
      path(line);
      const end = line[line.length - 1];
      label(X(end[0] * sx) + 4, Y(end[1] * sy) - 4, axis, AXIS[axis]);
    }
    if (grid.origin_px) dot(X(grid.origin_px[0] * sx), Y(grid.origin_px[1] * sy), COLOR.origin, 5);
  }
  function drawPoles(X, Y, sx, sy) {
    context.lineCap = 'round';
    for (const p of poles.poles) {
      const line = p.line?.filter(Boolean);
      if (!line || line.length < 2) continue;
      for (const [width, color] of [[4, 'rgba(0, 0, 0, .55)'], [2, POLE[p.position] || '#fff']]) {
        context.lineWidth = width;
        context.strokeStyle = color;
        context.beginPath();
        line.forEach(([u, v], i) => (i ? context.lineTo(X(u * sx), Y(v * sy)) : context.moveTo(X(u * sx), Y(v * sy))));
        context.stroke();
      }
      const top = line[line.length - 1];
      context.fillStyle = POLE[p.position] || '#fff';
      context.fillRect(X(top[0] * sx) - 5, Y(top[1] * sy) - 1.5, 10, 3);
    }
    context.lineCap = 'butt';
  }
  function label(x, y, text, color) {
    context.font = '700 14px sans-serif';
    context.lineWidth = 3;
    context.strokeStyle = '#000';
    context.strokeText(text, x, y);
    context.fillStyle = color;
    context.fillText(text, x, y);
  }
  function dot(x, y, color, r, label = '') {
    context.beginPath();
    context.arc(x, y, r, 0, 2 * Math.PI);
    context.fillStyle = color;
    context.fill();
    context.lineWidth = 1.5;
    context.strokeStyle = '#000';
    context.stroke();
    if (!label) return;
    context.font = '600 13px sans-serif';
    context.lineWidth = 3;
    context.strokeText(label, x + 8, y - 6);
    context.fillStyle = '#fff';
    context.fillText(label, x + 8, y - 6);
  }
  /** 4x around the cursor, in the corner away from it. */
  function drawLoupe(img, at) {
    const size = 150, zoom = 4, src = size / zoom / at.k;
    const u = (cursor[0] - at.x) / at.k, v = (cursor[1] - at.y) / at.k;
    const x = cursor[0] < canvas.clientWidth / 2 ? canvas.clientWidth - size - 8 : 8, y = 8;
    context.fillStyle = '#000';
    context.fillRect(x, y, size, size);
    context.save();
    context.beginPath();
    context.rect(x, y, size, size);
    context.clip();
    const k = at.k * zoom;
    context.imageSmoothingEnabled = false;
    context.drawImage(img, x - (u - src / 2) * k, y - (v - src / 2) * k, img.naturalWidth * k, img.naturalHeight * k);
    context.restore();
    context.strokeStyle = '#ff5fd2';
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(x + size / 2, y); context.lineTo(x + size / 2, y + size);
    context.moveTo(x, y + size / 2); context.lineTo(x + size, y + size / 2);
    context.stroke();
    context.strokeStyle = '#fff';
    context.strokeRect(x, y, size, size);
  }
  function pixel(event) {
    const img = images[view], box = canvas.getBoundingClientRect(), at = place(img);
    cursor = [event.clientX - box.left, event.clientY - box.top];
    const u = (cursor[0] - at.x) / at.k, v = (cursor[1] - at.y) / at.k;
    const inside = u >= 0 && v >= 0 && u <= img.naturalWidth && v <= img.naturalHeight;
    return { u: Math.min(Math.max(u, 0), img.naturalWidth - 1), v: Math.min(Math.max(v, 0), img.naturalHeight - 1), inside, k: at.k };
  }
  canvas.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || !pickable()) return;
    const p = pixel(event);
    if (!p.inside) return;
    drag = picker.hit(p.u, p.v, 10 / p.k);
    if (!drag) { picker.click(p.u, p.v); followStep(); }
    else canvas.setPointerCapture(event.pointerId);
    render();
    draw();
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!pickable()) return;
    const p = pixel(event);
    if (drag) picker.move(drag, p.u, p.v);
    draw();
  });
  canvas.addEventListener('pointerup', () => { drag = null; });
  canvas.addEventListener('pointercancel', () => { drag = null; });
  canvas.addEventListener('pointerleave', () => { cursor = null; draw(); });

  // ---------------------------------------------------------------- buttons
  function groundText(g) {
    if (!g) return { text: '', bad: false };
    return g.ok ? { text: '\n' + t('ground_ok'), bad: false } : { text: '\n' + t('ground_bad') + g.error, bad: true };
  }
  function deliveryText(d) {
    if (!d) return { text: '', bad: false };
    if (!d.ok) return { text: '\n' + t('deliver_bad') + d.error + t('deliver_kept'), bad: true };
    const files = d.files.map((f) => d.host + ':' + f.path + '  sha256 ' + f.sha256.slice(0, 12) + (f.match ? ' ✓' : ' ≠ ' + f.local_sha256.slice(0, 12)));
    return { text: '\n' + t('deliver_ok') + '\n' + files.join('\n') + (d.applied ? '\n' + d.applied : ''), bad: d.files.some((f) => !f.match) };
  }
  async function save(path) {
    if (!picker.groundReady) { say('#save-result', t('confirm_small'), 'bad'); return; }
    const img = images[view], from = view === 'frozen' ? null : snap;
    const w = img.naturalWidth, h = img.naturalHeight;
    const body = path === '/api/ground' ? picker.groundBody(w, h) : picker.body(w, h);
    busy = 'h_saving';
    render();
    try {
      const got = await post(path, { ...body, snap: from, delete_photos: $('#delete-photos').checked });
      const d = deliveryText(got.delivery);
      if (path === '/api/ground') { const g = groundText(got); say('#save-result', (g.text + d.text).trim(), g.bad || d.bad ? 'bad' : 'good'); }
      else {
        const g = groundText(got.ground);
        const text = t('saved') + (got.zone.backup ? '（' + t('backup_kept') + got.zone.backup + '）' : '') + g.text
          + (got.deleted ? '\n' + t('deleted') : from ? '\n' + t('not_deleted') : '') + d.text;
        say('#save-result', text, g.bad || d.bad ? 'bad' : 'good');
        if (got.deleted) closeSnap();
        if (!g.bad) { picker.reset(); $('#show-grid').checked = $('#show-grid').checked || !!got.ground; busy = ''; setView('live'); }
      }
    } catch (e) { say('#save-result', e.message, 'bad'); }
    busy = '';
    state = await get('/api/state').catch(() => state);
    onState();
    draw();
  }
  async function rollback(file, select) {
    const name = $(select).value;
    if (!name || !confirm(t('confirm_rollback', { n: name }))) return;
    try {
      const got = await post('/api/rollback', { file, name }), d = deliveryText(got.delivery);
      say('#save-result', t('rolled') + got.restored + d.text, d.bad ? 'bad' : 'good');
    } catch (e) { say('#save-result', e.message, 'bad'); }
  }
  async function deliverAgain() {
    busy = 'h_sending';
    render();
    try { const d = deliveryText((await post('/api/deliver')).delivery); say('#save-result', d.text.trim(), d.bad ? 'bad' : 'good'); } catch (e) { say('#save-result', e.message, 'bad'); }
    busy = '';
    state = await get('/api/state').catch(() => state);
    onState();
  }
  $('#snap-start').onclick = async () => {
    closeSnap();
    picker.reset();
    say('#snap-result', '');
    setView('live');
    try { await post('/api/snap/start'); } catch (e) { say('#snap-result', e.message); }
  };
  $('#snap-cancel').onclick = () => post('/api/snap/cancel').catch(() => {});
  $('#undo').onclick = () => { picker.undo(); followStep(); render(); draw(); };
  $('#reset').onclick = () => { picker.reset(); followStep(); render(); draw(); };
  $('#skip').onclick = () => { picker.skip(); followStep(); render(); draw(); };
  $('#load').onclick = () => { const img = images[view]; picker.load(state.zone, img.naturalWidth, img.naturalHeight); render(); draw(); };
  $('#save').onclick = () => save('/api/save');
  $('#save-ground').onclick = () => save('/api/ground');
  $('#rollback').onclick = () => rollback('zone', '#backup');
  $('#ground-rollback').onclick = () => rollback('ground', '#ground-backup');
  $('#deliver-again').onclick = deliverAgain;
  for (const b of $$('[data-view]')) b.onclick = () => setView(b.dataset.view);
  for (const b of $$('[data-language]')) b.onclick = () => {
    lang = b.dataset.language;
    try { localStorage.setItem('calib-lang', lang); } catch { /* storage blocked */ }
    applyLanguage();
  };
  for (const id of ['#show-zone', '#show-grid', '#show-poles']) $(id).onchange = draw;
  window.addEventListener('resize', draw);
  applyLanguage();
  pollState();
  pollFrame();
  pollLock();
}

if (typeof document !== 'undefined') main();
