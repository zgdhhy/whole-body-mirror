/** Live Show page interaction tests without a running server, WebGL or a camera.
 * Run with jsdom available via NODE_PATH, like the other page tests:
 *   NODE_PATH=/tmp/pa-ui-qa/node_modules node tests/show_client.test.cjs
 */
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require('jsdom');
const root = path.join(__dirname, '../src/policy_arena');
const kit = fs.readFileSync(path.join(root, 'core/ui/static/kit.js'), 'utf8');
const source = fs.readFileSync(path.join(root, 'show/static/show.js'), 'utf8');
const page = fs.readFileSync(path.join(root, 'show/static/show.html'), 'utf8');

function agent(patch = {}) {
  return {
    id: 'a1', name: 'morphmimic_x2_all_A', robot: 'agibot_x2_ultra_morphmimic', kind: 'plugin', color: '#d97333', visible: true,
    state: 'tracking', error: null, episode: 2, steps: 300, frame: 301, frames: 312, duration: 6.24, control_dt: .02, physics_dt: .005,
    decimation: 4, fall_at: null, scores: { recent: .72, mean: .7, return: .7, instant: .69 },
    errors: { body_pos_err: .057, anchor_ori_err: .1, joint_pos_err: .14 }, stability: { height_error: .011, height_threshold: .25, tilt_error: .01, tilt_threshold: .8, height_ratio: .04, tilt_ratio: .01 },
    inference: { last: 2.8, mean: 2.9, p95: 3.4, samples: 300 }, warnings: [],
    history: { time: [5.9, 6.0], reward: [.7, .72], body_error: [.05, .057], joint_error: [.1, .14] },
    joints: [{ name: 'left_elbow_joint', unit: 'rad', position: -.6, reference: -.55, error: .05, velocity: .2, target: -.5, torque: 3, effort_limit: 24, load: .12, lower: -2, upper: 0, violation: 0 }],
    ...patch,
  };
}

function setup(patch = {}, prepare = () => {}) {
  const dom = new JSDOM(page, { url: 'http://localhost', runScripts: 'outside-only', pretendToBeVisual: true });
  const w = dom.window;
  w.HTMLCanvasElement.prototype.getContext = () => null;
  w.HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', ''); };
  w.HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); };
  const commands = [];
  let reply = { ok: true, message: 'webcam:1' };
  let state = {
    schema_version: 1, timestamp: Date.now() / 1000, time: 6, config: { lang: 'en', native_picker: false },
    playback: { paused: false, follow: true, ghost: true, extra_buffer: 2, smoothing: 2, lookahead: 11 },
    runtime: { realtime_factor: 1, render_hz: 30, update_hz: 4, busy: false },
    agent: agent(),
    session: { mode: 'live', lost: false, valid: true, falls: 1, underruns: 3, jumps: 0, resets: 2, lookahead: 11, lookahead_max: 46, extra_buffer: 2,
      smoothing: 2, smoothing_frames: 7, lag_frames: 9, buffer_ms: 380, capture_to_pose_ms: 16, sample_age_ms: 20, transport_ms: 1,
      total_ms: 417, camera_fps: 30, accepted_ratio: .97, ik_ms: 2, frame_hz: 50, seq: 1200, control_dt: .02 },
    bridge: { state: 'running', generation: 1, pid: 4242, options: { source: 'webcam:0', perception: 'mediapipe', root_translation: false },
      error: null, returncode: null, hello: {}, stats: {}, eos: null, busy: false, log_tail: ['ready'] },
    cameras: [{ source: 'webcam:0', name: 'USB Camera', device: '/dev/video0' }, { source: 'webcam:1', name: 'Other', device: '/dev/video2' }],
    perceptions: ['mediapipe', 'pear'], history: { time: [5, 6], latency_ms: [400, 417] }, max_extra_buffer: 25,
    smoothing_levels: [0, 1, 2, 3], episodes: [{ episode: 1, reason: 'fell', steps: 120, mean_reward: .5, mean_body_pos_err: .08 }],
    messages: [], events: [{ timestamp: Date.now() / 1000, kind: 'warning', message: 'person lost: holding the last pose' }],
    ...patch,
  };
  w.fetch = async (url, options) => {
    if (url === '/api/command') commands.push(JSON.parse(options.body));
    return { ok: true, json: async () => reply };
  };
  const sockets = [];
  w.WebSocket = class { constructor(url) { this.url = url; sockets.push(this); } close() {} };
  w.createImageBitmap = async () => ({ width: 64, height: 48, close() {} });
  w.TextDecoder = TextDecoder;  // browsers have it; jsdom does not
  prepare(w);
  w.eval(kit);
  w.eval(source);
  const live = () => sockets.find((s) => s.url.endsWith('/api/live'));
  function update(change = {}) {
    state = { ...state, ...change };
    live().onmessage({ data: JSON.stringify(state) });
  }
  update();
  return {
    w, dom, commands, update, sockets, get state() { return state; }, get: (s) => w.document.querySelector(s),
    all: (s) => Array.from(w.document.querySelectorAll(s)), reply(value) { reply = value; },
    key(target, key) { target.dispatchEvent(new w.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })); },
  };
}
const tick = () => new Promise(setImmediate);

test('station calibration shows progress and opens after the service responds', async () => {
  let finish, count = 0;
  const tab = { document: { body: {} }, location: { replace(url) { tab.url = url; } } };
  const t = setup({}, (w) => {
    w.open = () => tab;
    const fetch = w.fetch;
    w.fetch = (url, options) => {
      if (url !== '/api/calibration') return fetch(url, options);
      assert.equal(options.method, 'POST');
      count++;
      return new Promise((resolve) => { finish = resolve; });
    };
  });
  try {
    const button = t.get('#calib-link');
    button.click();
    button.click();
    assert.equal(count, 1);
    assert.equal(button.getAttribute('aria-busy'), 'true');
    assert.equal(button.textContent, 'Preparing calibration…');
    assert.equal(tab.document.body.textContent, 'Preparing calibration…');
    assert.equal(tab.opener, null);
    assert.equal(tab.url, undefined);
    finish({ ok: true, json: async () => ({ ok: true, port: 8091, started: true }) });
    await tick();
    assert.equal(tab.url, 'http://localhost:8091/');
    assert.equal(t.get('#toast').textContent, 'Calibration service started');
    assert.equal(button.textContent, 'Zone calibration');
    assert.equal(button.disabled, false);
  } finally { t.dom.window.close(); }
});

test('station calibration reports startup errors in the dashboard and allows retry', async () => {
  const tab = { document: { body: {} }, close() { tab.closed = true; } };
  const t = setup({ config: { lang: 'zh' } }, (w) => {
    w.open = () => tab;
    const fetch = w.fetch;
    w.fetch = (url, options) => url === '/api/calibration'
      ? Promise.resolve({ ok: false, json: async () => ({ error: 'Port 8091 is already in use.' }) })
      : fetch(url, options);
  });
  try {
    t.get('#calib-link').click();
    await tick();
    assert.equal(tab.closed, true);
    assert.equal(t.get('#toast').dataset.kind, 'error');
    assert.equal(t.get('#toast').textContent, '无法打开站位标定 · Port 8091 is already in use.');
    assert.equal(t.get('#calib-link').disabled, false);
  } finally { t.dom.window.close(); }
});

test('station calibration explains a missing route on an older server', async () => {
  const tab = { document: { body: {} }, close() { tab.closed = true; } };
  const t = setup({ config: { lang: 'zh' } }, (w) => {
    w.open = () => tab;
    const fetch = w.fetch;
    w.fetch = (url, options) => url === '/api/calibration'
      ? Promise.resolve(new Response('404: Not Found', { status: 404, statusText: 'Not Found' }))
      : fetch(url, options);
  });
  try {
    t.get('#calib-link').click();
    await tick();
    assert.equal(tab.closed, true);
    assert.equal(t.get('#toast').dataset.kind, 'error');
    assert.equal(t.get('#toast').textContent, '当前演示后台未加载标定接口。请重启演示服务后重试。');
    assert.equal(t.get('#calib-link').disabled, false);
  } finally { t.dom.window.close(); }
});

function cameraPacket(metadata) {
  const meta = new TextEncoder().encode(JSON.stringify(metadata));
  const buffer = new ArrayBuffer(12 + meta.length + 4);
  new DataView(buffer).setUint32(8, meta.length, true);
  new Uint8Array(buffer, 12).set(meta);
  return buffer;
}

test('the session, mode and latency are shown', async () => {
  const t = setup();
  try {
    assert.equal(t.get('#mode-pill').dataset.mode, 'live');
    assert.equal(t.get('#mode-pill').textContent, 'Live');
    assert.equal(t.get('#mean-latency').textContent, '409 ms');
    assert.equal(t.get('#latency-retarget').textContent, '36 ms');
    assert.equal(t.get('#latency-transport').textContent, '1 ms');
    assert.equal(t.get('#latency-buffer').textContent, '380 ms');
    const fills = t.all('.latency-stack > span').map((item) => parseFloat(item.style.flexBasis));
    assert.ok(Math.abs(fills.reduce((sum, value) => sum + value, 0) - 100) < .01);
    assert.equal(t.get('#mean-error').textContent, '5.4 cm');
    assert.ok(t.get('#video-progress').hidden);
    assert.ok(t.get('#library #camera-scroll .session'));
    assert.equal(t.get('#inspector .session'), null);
    assert.equal(t.get('.session h2'), null);
    const groups = t.all('.session details');
    assert.equal(groups.length, 5);
    assert.ok(groups.every((group) => !group.open));
    assert.equal(groups[0].querySelector('summary').textContent, 'Control options');
    groups[1].querySelector('summary').click();
    groups[2].querySelector('summary').click();
    assert.deepEqual(groups.map((group) => group.open), [false, true, true, false, false]);
    assert.match(t.get('#session-input').textContent, /Running · pid 4242/);
    assert.match(t.get('#session-latency').textContent, /Medium smoothing · 140 ms/);
    assert.match(t.get('#session-latency').textContent, /Smoothing modeStandard smoothing/);
    assert.match(t.get('#session-calibration').textContent, /Gravity levelling/);
    assert.match(t.get('#session-diagnostics').textContent, /Buffer underruns3/);
    assert.equal(t.get('#source-select').value, 'webcam:0');
    assert.equal(t.get('[aria-controls="source-select-listbox"] .dropdown-label').textContent, 'Camera 0');
    assert.equal(t.get('#dock-title').textContent, 'Camera 0');
    assert.equal(t.get('[data-perception="mediapipe"]').getAttribute('aria-pressed'), 'true');
    assert.equal(t.get('#extra-buffer').value, '2');
    assert.equal(t.get('#extra-buffer-value').textContent, '2 fr · 40 ms');
    assert.equal(t.get('#smoothing').value, '2');
    assert.match(t.get('#key-metrics').textContent, /1-second reward72 %/);
    assert.equal(t.get('#selected-name').textContent, 'morphmimic_x2_all_A');
  } finally { await tick(); t.dom.window.close(); }
});

test('the side panel indicators grow from zero to full as each panel scrolls', async () => {
  const t = setup();
  try {
    for (const panel of ['camera', 'inspector']) {
      const scroll = t.get('#' + panel + '-scroll'), rail = t.get('#' + panel + '-rail');
      assert.equal(scroll.tabIndex, 0);
      assert.equal(rail.getAttribute('aria-hidden'), 'true');
      assert.ok(rail.hidden);
      Object.defineProperties(scroll, { clientHeight: { value: 300 }, scrollHeight: { value: 600 } });
      for (const [top, expected] of [[0, '0%'], [150, '50%'], [300, '100%'], [0, '0%']]) {
        scroll.scrollTop = top;
        scroll.dispatchEvent(new t.w.Event('scroll'));
        assert.ok(!rail.hidden);
        assert.equal(rail.style.getPropertyValue('--scroll-progress'), expected);
      }
    }
  } finally { await tick(); t.dom.window.close(); }
});

test('the tracking controls show their values and send settings; recenter resets the robot', async () => {
  const t = setup();
  try {
    assert.equal(t.get('#lookahead').max, '46');
    assert.equal(t.get('#lookahead').value, '11');
    assert.equal(t.get('#lookahead-value').textContent, '11 fr · 220 ms');
    assert.equal(t.get('#lookahead').getAttribute('aria-valuetext'), '11 fr · 220 ms');
    assert.equal(t.get('#smoothing option:checked').textContent, 'Medium smoothing');
    assert.equal(t.get('#smoothing-value').textContent, '+140 ms');
    assert.equal(t.get('[data-fold="controls"]').dataset.open, 'false');
    t.get('[data-fold-toggle="controls"]').click();
    assert.equal(t.get('[data-fold="controls"]').dataset.open, 'true');
    const lookahead = t.get('#lookahead');
    lookahead.value = '46';
    lookahead.dispatchEvent(new t.w.Event('input', { bubbles: true }));
    assert.equal(t.get('#lookahead-value').textContent, 'Full · 920 ms');  // the preview of a drag
    lookahead.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    await tick();
    lookahead.value = '6';
    lookahead.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    await tick();
    t.get('[data-command="recenter"]').click();
    await tick();
    t.key(t.w.document.body, 'c');
    await tick();
    assert.deepEqual(t.commands, [
      { command: 'settings', lookahead: 0 }, { command: 'settings', lookahead: 6 }, { command: 'recenter' }, { command: 'recenter' },
    ]);
  } finally { await tick(); t.dom.window.close(); }
});

test('a lost person and a fall are shown as states with a hint', async () => {
  const t = setup();
  try {
    t.update({ session: { ...t.state.session, lost: true } });
    assert.equal(t.get('#mode-pill').dataset.mode, 'lost');
    assert.ok(!t.get('#stage-hint').hidden);
    assert.match(t.get('#stage-hint').textContent, /holds the last pose/);
    t.update({ session: { ...t.state.session, lost: false, mode: 'fallen' } });
    assert.equal(t.get('#mode-pill').dataset.mode, 'fallen');
    t.update({ session: { ...t.state.session, mode: 'live' } });
    assert.ok(t.get('#stage-hint').hidden);
  } finally { await tick(); t.dom.window.close(); }
});

test('the title uses one status for both the show mode and connection', async () => {
  const t = setup();
  try {
    const status = t.get('.topbar [role="status"]');
    assert.equal(t.all('.topbar [role="status"]').length, 1);
    t.update({ session: { ...t.state.session, mode: 'stand' } });
    t.get('[data-language="zh"]').click();
    assert.equal(status.textContent, '等待入镜');
    const runtime = t.state.runtime;
    t.update({ runtime: { ...runtime, busy: true } });
    assert.equal(status.textContent, '处理中');
    t.sockets.find((socket) => socket.url.endsWith('/api/live')).onclose();
    assert.equal(status.textContent, '重连中');
    t.update({ runtime });
    assert.equal(status.textContent, '等待入镜');
  } finally { await tick(); t.dom.window.close(); }
});

test('the split show: the transport in the session facts, a lost compute end as a state with a hint', async () => {
  const split = { compute: 'connected', lockstep: false, steps: 500, held: 3, rtt_ms_p50: 2.84, rtt_ms_p95: 4.71 };
  const t = setup({ split });
  try {
    assert.match(t.get('#session-diagnostics').textContent, /State → command2\.8 ms \/ p95 4\.7 ms/);
    assert.match(t.get('#session-diagnostics').textContent, /Late commands3 \/ 500/);
    t.update({ split: { ...split, compute: 'disconnected' } });
    assert.equal(t.get('#mode-pill').dataset.mode, 'compute_lost');
    assert.equal(t.w.document.body.dataset.mode, 'compute_lost');
    assert.equal(t.get('#stage-hint').dataset.level, 'error');
    assert.match(t.get('#stage-hint').textContent, /stands at its spawn point/);
    t.update({ agent: null, session: null, split: { compute: 'disconnected', steps: 0, held: 0, rtt_ms_p50: null } });  // before the compute end
    assert.equal(t.get('#mode-pill').dataset.mode, 'compute_lost');
    t.update({ agent: agent(), session: { ...t.state.session, mode: 'live' }, split });
    assert.equal(t.get('#mode-pill').dataset.mode, 'live');
    assert.ok(t.get('#stage-hint').hidden);
  } finally { await tick(); t.dom.window.close(); }
});

test('controls send the session commands', async () => {
  const t = setup();
  try {
    assert.equal(t.get('[data-command="rezero"]'), null);
    assert.equal(t.get('[data-command="restart"]'), null);
    t.get('#dock [data-command="camera"]').click();
    t.get('#play').click();
    await tick();
    t.get('[data-perception="pear"]').click();
    await tick();
    const sourceButton = t.get('[aria-controls="source-select-listbox"]');
    sourceButton.click();
    assert.equal(t.get('#source-select-listbox [aria-selected="true"] small').textContent, 'USB Camera · /dev/video0');
    t.get('#source-select-listbox [data-value="webcam:1"]').click();
    await tick();
    t.get('#camera-options summary').click();
    const root = t.get('#root-translation');
    root.checked = true;
    root.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    await tick();
    const slider = t.get('#extra-buffer');
    slider.value = '5';
    slider.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    t.get('[data-fold-toggle="controls"]').click();
    const smoothing = t.get('[aria-controls="smoothing-listbox"]');
    t.key(smoothing, 'ArrowDown');
    t.key(t.w.document.activeElement, 'Escape');
    assert.equal(t.w.document.activeElement, smoothing);
    assert.ok(t.get('#smoothing-listbox').hidden);
    t.key(smoothing, 'ArrowDown');
    t.key(t.w.document.activeElement, 'End');
    t.key(t.w.document.activeElement, 'Enter');
    await tick();
    t.key(t.w.document.body, 'h');
    t.key(t.w.document.body, 'r');
    t.key(t.w.document.body, 'g');
    await tick();
    assert.deepEqual(t.commands, [
      { command: 'camera' }, { command: 'play' },
      { command: 'bridge', perception: 'pear' }, { command: 'bridge', source: 'webcam:1' }, { command: 'bridge', root_translation: true },
      { command: 'settings', extra_buffer: 5 }, { command: 'settings', smoothing: 3 }, { command: 'ghost' },
    ]);
  } finally { await tick(); t.dom.window.close(); }
});

test('choosing a video file opens the picker and imports it', async () => {
  const t = setup();
  try {
    t.get('[aria-controls="source-select-listbox"]').click();
    t.get('#source-select-listbox [data-value="__video__"]').click();
    assert.ok(t.get('#video-dialog').hasAttribute('open'));
    t.get('#video-path').value = '/videos/dance.mp4';
    t.reply({ ok: true, message: 'dance.mp4' });
    t.get('#video-dialog form').dispatchEvent(new t.w.Event('submit', { bubbles: true, cancelable: true }));
    await tick();
    assert.deepEqual(t.commands, [{ command: 'import', kind: 'video', reference: '/videos/dance.mp4' }]);
  } finally { await tick(); t.dom.window.close(); }
});

test('a failed bridge shows its error and can be restarted', async () => {
  const t = setup();
  try {
    t.update({ bridge: { ...t.state.bridge, state: 'error', error: 'cannot open webcam 0', log_tail: ['Traceback', 'RuntimeError: cannot open webcam 0'] } });
    assert.ok(!t.get('#bridge-error').hidden);
    assert.match(t.get('#bridge-error').textContent, /cannot open webcam 0/);
    assert.equal(t.get('#bridge-log'), null);
    assert.doesNotMatch(t.get('#library').textContent, /Traceback/);
    assert.equal(t.get('#mode-pill').dataset.mode, 'error');
    t.get('#bridge-retry').click();
    await tick();
    assert.deepEqual(t.commands, [{ command: 'bridge' }]);
  } finally { await tick(); t.dom.window.close(); }
});

test('camera messages are parsed; overlay toggles are remembered', async () => {
  const t = setup();
  try {
    const toggles = t.get('#camera-box + .overlay-toggles');
    assert.equal(toggles.querySelectorAll('input').length, 3);
    assert.equal(toggles.closest('details'), null);
    const boxes = [], transforms = [], joints = [];
    t.get('#camera').getContext = () => ({
      drawImage() {}, save() {}, restore() {}, setLineDash() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {},
      translate(x, y) { transforms.push([x, y]); }, scale(x, y) { transforms.push([x, y]); },
      strokeRect(...rect) { boxes.push(rect); }, arc(x, y) { joints.push([x, y]); }, fill() {},
    });
    t.update({ bridge: { ...t.state.bridge, zone: { calibrated: true, state: 'LOCKED', present: true,
      crop_x: [.1, .9], bbox: [.25, .25, .75, .75] } } });
    const buffer = cameraPacket({ tracking: true, valid: true, landmarks: null, bbox: [0, 0, 1, 1], width: 64, height: 48 });
    const parsed = t.w.LiveShow.parseCamera(buffer);
    assert.deepEqual([...parsed.meta.bbox], [0, 0, 1, 1]);
    assert.equal(parsed.jpeg.length, 4);
    const camera = t.sockets.find((s) => s.url.endsWith('/api/camera'));
    camera.onmessage({ data: buffer });
    await tick(); await tick();
    assert.equal(t.get('#camera-box').dataset.state, 'tracking');
    assert.equal(t.get('#camera-badge').textContent, 'Tracking');
    assert.deepEqual(transforms, [[64, 0], [-1, 1]]);
    assert.deepEqual(boxes, [[16, 12, 32, 24]]);
    assert.equal(joints.length, 0);
    // MediaPipe: the same switch draws its skeleton, no box.
    const landmarks = Array.from({ length: 33 }, (_, i) => [0.3 + i / 100, 0.5, 1]);
    camera.onmessage({ data: cameraPacket({ tracking: true, valid: true, perception: 'mediapipe', landmarks,
      bbox: null, width: 64, height: 48 }) });
    await tick(); await tick();
    assert.equal(boxes.length, 1);
    assert.equal(joints.length, 33);
    const person = t.get('#overlay-person');
    person.checked = false;
    person.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    assert.equal(joints.length, 33);
    assert.equal(t.w.LiveShow.overlay.person, false);
    assert.equal(t.w.localStorage.getItem('live-show-overlay-person'), 'off');
    const status = t.get('#overlay-status');
    status.checked = false;
    status.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    assert.equal(t.w.document.body.dataset.overlayStatus, 'off');
  } finally { await tick(); t.dom.window.close(); }
});

test('camera recording is opt-in and saves a separate timestamped clip on pause and round end', async () => {
  const recorders = [], uploads = [];
  const savedPath = '/project/recordings/camera-2026-11-25.mp4';
  const t = setup({}, (w) => {
    w.document.getElementById('camera').getContext = () => ({ save() {}, restore() {}, translate() {}, scale() {}, drawImage() {} });
    w.HTMLCanvasElement.prototype.captureStream = () => ({ getTracks: () => [{ stop() {} }] });
    w.MediaRecorder = class extends w.EventTarget {
      constructor() {
        super();
        this.mimeType = 'video/webm';
        this.state = 'inactive';
        recorders.push(this);
      }
      start() { this.state = 'recording'; }
      stop() {
        this.state = 'inactive';
        w.queueMicrotask(() => {
          const data = new w.Blob(['sample'], { type: this.mimeType });
          this.dispatchEvent(Object.assign(new w.Event('dataavailable'), { data }));
          this.dispatchEvent(new w.Event('stop'));
        });
      }
    };
    const fetch = w.fetch;
    w.fetch = async (url, options) => {
      if (!url.startsWith('/api/recordings?')) return fetch(url, options);
      uploads.push([new URL(url, w.location).searchParams.get('started'), options.body]);
      if (uploads.length === 2) return { ok: false, json: async () => ({ error: 'Write failed' }) };
      return { ok: true, json: async () => ({ ok: true, path: savedPath }) };
    };
  });
  try {
    const option = t.get('#record-camera'), indicator = t.get('#recording-indicator');
    const options = t.get('#camera-options');
    const summary = options.querySelector('summary');
    assert.ok(options.contains(option) && options.contains(t.get('#root-translation')));
    summary.click();
    const round = { trigger: 'button', state: 'idle' };
    t.update({ session: { ...t.state.session, round } });
    const camera = t.sockets.find((s) => s.url.endsWith('/api/camera'));
    camera.onmessage({ data: cameraPacket({ tracking: true, valid: true }) });
    await tick();
    assert.ok(!option.checked && indicator.hidden);
    option.click();
    assert.equal(recorders.length, 0);
    t.get('#play').click();
    await tick();
    t.update({ session: { ...t.state.session, round: { ...round, state: 'running' } } });
    assert.equal(recorders.length, 1);
    assert.ok(!indicator.hidden);
    summary.click();
    assert.equal(options.open, false);
    assert.equal(recorders[0].state, 'recording');
    t.get('#play').click();
    await tick();
    t.update({ playback: { ...t.state.playback, paused: true } });
    await tick();
    assert.ok(indicator.hidden);
    assert.equal(uploads.length, 1);
    assert.match(uploads[0][0], /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/);
    assert.equal(uploads[0][1].type, 'video/webm');
    assert.equal(t.get('#record-feedback').title, savedPath);
    t.get('#play').click();
    await tick();
    t.update({ playback: { ...t.state.playback, paused: false } });
    assert.equal(recorders.length, 2);
    t.get('#round-stop').click();
    await tick();
    t.update({ session: { ...t.state.session, round } });
    await tick();
    assert.equal(uploads.length, 2);
    assert.ok(indicator.hidden);
    summary.click();
    assert.ok(!t.get('#record-retry').hidden);
    t.get('#record-retry').click();
    await tick();
    assert.equal(uploads.length, 3);
    assert.deepEqual(uploads[1], uploads[2]);
    assert.ok(t.get('#record-retry').hidden);
    assert.equal(t.get('#record-feedback').textContent, 'MP4 saved');
    t.update({ bridge: { ...t.state.bridge, options: { ...t.state.bridge.options, source: 'video:/dance.mp4' } } });
    assert.ok(option.disabled);
  } finally { await tick(); t.dom.window.close(); }
});

test('the language switches to Chinese', async () => {
  const t = setup();
  try {
    t.get('#tab-events').click();
    assert.match(t.get('#events').textContent, /person lost: holding the last pose/);
    t.get('[data-language="zh"]').click();
    assert.equal(t.get('h1').textContent, '实时演示');
    assert.equal(t.get('#mode-pill').textContent, '实时跟踪');
    assert.equal(t.get('#camera-options summary').textContent, '控制选项');
    assert.equal(t.get('[data-i18n="root_translation"]').textContent, '解锁根节点');
    assert.equal(t.get('[data-i18n="record_camera"]').textContent, '摄像头录制');
    assert.equal(t.get('[data-i18n="session_input"]').textContent, '输入与重定向');
    assert.match(t.get('#session-latency').textContent, /中度平滑/);
    assert.equal(t.get('#dock-title').textContent, '摄像头 0');
    assert.match(t.get('#events').textContent, /跟踪目标丢失，保持最后姿态/);
    t.update({
      bridge: { ...t.state.bridge, options: { ...t.state.bridge.options, source: 'ros:/x2u/camera/image_raw/compressed' } },
      session: { ...t.state.session, latency_mode: 'preview', rewrites: 12 },
      events: [...t.state.events, { message: 'latency mode preview: 4 frames buffered past the lookahead' }],
    });
    assert.equal(t.get('#dock-title').textContent, 'ROS2');
    assert.match(t.get('#session-latency').textContent, /平滑模式低时延平滑/);
    assert.match(t.get('#session-diagnostics').textContent, /平滑重算帧数12/);
    assert.match(t.get('#events').textContent, /已切换为低时延平滑，额外缓冲 4 帧/);
    t.get('[data-language="en"]').click();
    assert.equal(t.get('#dock-title').textContent, 'ROS2');
    assert.match(t.get('#events').textContent, /Switched to Low-latency smoothing with 4 extra buffered frames/);
    assert.match(t.get('#events').textContent, /person lost: holding the last pose/);
  } finally { await tick(); t.dom.window.close(); }
});

test('the main playback button starts, pauses and resumes a round', async () => {
  const t = setup();
  try {
    const round = { trigger: 'button', state: 'idle', count: 0, starting: null };
    t.update({ session: { ...t.state.session, round } });
    assert.equal(t.get('#play-label').textContent, 'Start show');
    assert.ok(t.get('#round-stop').hidden);
    t.key(t.w.document.body, ' ');
    await tick();
    t.update({ session: { ...t.state.session, round: { ...round, count: 1, state: 'running', remaining: 52.7 } } });
    assert.equal(t.get('#play-label').textContent, 'Playing · round 1');
    assert.equal(t.get('#round-time').textContent, '0:53');
    t.get('#play').click();
    await tick();
    t.update({ playback: { ...t.state.playback, paused: true } });
    assert.equal(t.get('#play-label').textContent, 'Resume show');
    t.get('#play').click();
    t.get('#round-stop').click();
    await tick();
    assert.deepEqual(t.commands, [{ command: 'round_start' }, { command: 'play' }, { command: 'play' }, { command: 'round_stop' }]);
  } finally { await tick(); t.dom.window.close(); }
});

test('full screen retains the previous panel state', async () => {
  const t = setup();
  try {
    const body = t.w.document.body;
    t.get('.topbar [data-panel-toggle="drawer"]').click();
    t.get('#fullscreen').click();
    assert.ok(body.hasAttribute('data-stage-fullscreen'));
    assert.equal(t.get('#fullscreen').getAttribute('aria-label'), 'Exit full screen');
    t.key(body, 'Escape');
    assert.ok(!body.hasAttribute('data-stage-fullscreen'));
    assert.equal(body.dataset.library, 'open');
    assert.equal(body.dataset.drawer, 'closed');
    assert.equal(body.dataset.inspector, 'open');
  } finally { await tick(); t.dom.window.close(); }
});

test('video progress follows consumed frames and resets on a loop', async () => {
  const t = setup();
  try {
    const bridge = { ...t.state.bridge, options: { ...t.state.bridge.options, source: 'video:/recordings/session/dance.mp4' } };
    const progress = t.get('#video-progress');
    t.update({ bridge: { ...bridge, stats: { video_frame: 44, video_frames: 50 } } });
    assert.equal(t.get('#dock-title').textContent, 'dance.mp4');
    assert.equal(t.get('[aria-controls="source-select-listbox"] .dropdown-label').textContent, 'dance.mp4');
    assert.ok(!progress.hidden);
    assert.equal(progress.position, .88);
    const camera = t.sockets.find((s) => s.url.endsWith('/api/camera'));
    camera.onmessage({ data: cameraPacket({ video_frame: 49, video_frames: 50, video_pid: bridge.pid }) });
    await tick();
    assert.equal(progress.position, .98);
    t.update({ bridge: { ...bridge, eos: { reason: 'video_end', looping: true }, stats: { video_frame: 1, video_frames: 50 } } });
    camera.onmessage({ data: cameraPacket({ video_frame: 1, video_frames: 50, video_pid: bridge.pid }) });
    await tick();
    assert.equal(progress.position, .02);
    t.update({ bridge: { ...bridge, eos: { reason: 'video_end', looping: false }, stats: { video_frame: 44, video_frames: 50 } } });
    assert.equal(progress.position, 1);
  } finally { await tick(); t.dom.window.close(); }
});
