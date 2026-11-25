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

function setup(patch = {}) {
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

test('the session, mode and latency are shown', async () => {
  const t = setup();
  try {
    assert.equal(t.get('#mode-pill').dataset.mode, 'live');
    assert.equal(t.get('#mode-pill').textContent, 'Live');
    assert.equal(t.get('#latency').textContent, '417 ms');
    assert.match(t.get('#session-facts').textContent, /Running · pid 4242/);
    assert.match(t.get('#session-facts').textContent, /Medium smoothing · 140 ms/);
    assert.equal(t.get('#source-select').value, 'webcam:0');
    assert.equal(t.get('[data-perception="mediapipe"]').getAttribute('aria-pressed'), 'true');
    assert.equal(t.get('#extra-buffer').value, '2');
    assert.equal(t.get('#extra-buffer-value').textContent, '40 ms');
    assert.equal(t.get('#smoothing').value, '2');
    assert.equal(t.get('[data-metric="reward"] .metric-value').textContent, '72');
    assert.equal(t.get('#selected-name').textContent, 'morphmimic_x2_all_A');
  } finally { await tick(); t.dom.window.close(); }
});

test('the tracking controls show their values and send settings; recenter resets the robot', async () => {
  const t = setup();
  try {
    assert.equal(t.get('#lookahead').max, '46');
    assert.equal(t.get('#lookahead').value, '11');
    assert.equal(t.get('#lookahead-value').textContent, '11 fr · 220 ms');
    assert.equal(t.get('#smoothing-value').textContent, 'Medium smoothing · +140 ms');
    assert.match(t.get('#dock-summary').textContent, /Preview 220 ms · Medium smoothing · Buffer 40 ms/);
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

test('the split show: the transport in the session facts, a lost compute end as a state with a hint', async () => {
  const split = { compute: 'connected', lockstep: false, steps: 500, held: 3, rtt_ms_p50: 2.84, rtt_ms_p95: 4.71 };
  const t = setup({ split });
  try {
    assert.match(t.get('#session-facts').textContent, /State → command2\.8 ms \/ p95 4\.7 ms/);
    assert.match(t.get('#session-facts').textContent, /Late commands3 \/ 500/);
    t.update({ split: { ...split, compute: 'disconnected' } });
    assert.equal(t.get('#mode-pill').dataset.mode, 'compute_lost');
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
    t.get('[data-command="rezero"]').click();
    t.get('[data-command="restart"]').click();
    t.get('#play').click();
    await tick();
    t.get('[data-perception="pear"]').click();
    await tick();
    const select = t.get('#source-select');
    select.value = 'webcam:1';
    select.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    await tick();
    const root = t.get('#root-translation');
    root.checked = true;
    root.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    await tick();
    const slider = t.get('#extra-buffer');
    slider.value = '5';
    slider.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    const smoothing = t.get('#smoothing');
    smoothing.value = '3';
    smoothing.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    await tick();
    t.key(t.w.document.body, 'h');
    t.key(t.w.document.body, 'g');
    await tick();
    assert.deepEqual(t.commands, [
      { command: 'rezero' }, { command: 'restart' }, { command: 'play' },
      { command: 'bridge', perception: 'pear' }, { command: 'bridge', source: 'webcam:1' }, { command: 'bridge', root_translation: true },
      { command: 'settings', extra_buffer: 5 }, { command: 'settings', smoothing: 3 }, { command: 'rezero' }, { command: 'ghost' },
    ]);
  } finally { await tick(); t.dom.window.close(); }
});

test('choosing a video file opens the picker and imports it', async () => {
  const t = setup();
  try {
    const select = t.get('#source-select');
    select.value = '__video__';
    select.dispatchEvent(new t.w.Event('change', { bubbles: true }));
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
    assert.match(t.get('#bridge-log').textContent, /RuntimeError/);
    assert.equal(t.get('#mode-pill').dataset.mode, 'error');
    t.get('#bridge-retry').click();
    await tick();
    assert.deepEqual(t.commands, [{ command: 'bridge' }]);
  } finally { await tick(); t.dom.window.close(); }
});

test('camera messages are parsed; overlay toggles are remembered', async () => {
  const t = setup();
  try {
    const meta = new TextEncoder().encode(JSON.stringify({ tracking: true, valid: true, landmarks: null, bbox: [0, 0, 1, 1], width: 64, height: 48 }));
    const buffer = new ArrayBuffer(12 + meta.length + 4);
    const view = new DataView(buffer);
    view.setUint32(8, meta.length, true);
    new Uint8Array(buffer, 12).set(meta);
    const parsed = t.w.LiveShow.parseCamera(buffer);
    assert.deepEqual([...parsed.meta.bbox], [0, 0, 1, 1]);
    assert.equal(parsed.jpeg.length, 4);
    const camera = t.sockets.find((s) => s.url.endsWith('/api/camera'));
    camera.onmessage({ data: buffer });
    await tick(); await tick();
    assert.equal(t.get('#camera-box').dataset.state, 'tracking');
    assert.equal(t.get('#camera-badge').textContent, 'Tracking');
    const box = t.get('#overlay-box');
    box.checked = false;
    box.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    assert.equal(t.w.LiveShow.overlay.box, false);
    assert.equal(t.w.localStorage.getItem('live-show-overlay-box'), 'off');
    const status = t.get('#overlay-status');
    status.checked = false;
    status.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    assert.equal(t.w.document.body.dataset.overlayStatus, 'off');
  } finally { await tick(); t.dom.window.close(); }
});

test('the language switches to Chinese', async () => {
  const t = setup();
  try {
    t.get('[data-language="zh"]').click();
    assert.equal(t.get('h1').textContent, '实时演示');
    assert.equal(t.get('#mode-pill').textContent, '实时跟踪');
    assert.match(t.get('#session-facts').textContent, /中度平滑/);
  } finally { await tick(); t.dom.window.close(); }
});
