/** Motion Replay page interaction tests without a running server or WebGL.
 * Run with jsdom available via NODE_PATH, like web_client.test.cjs:
 *   NODE_PATH=/tmp/policy-arena-ui-qa/node_modules node tests/replay_client.test.cjs
 */
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require('jsdom');
const root = path.join(__dirname, '../src/policy_arena');
const kit = fs.readFileSync(path.join(root, 'core/ui/static/kit.js'), 'utf8');
const source = fs.readFileSync(path.join(root, 'replay/static/replay.js'), 'utf8');
const page = fs.readFileSync(path.join(root, 'replay/static/replay.html'), 'utf8');
const stylesheet = ['core/ui/static/base.css', 'replay/static/replay.css'].map((file) => fs.readFileSync(path.join(root, file), 'utf8')).join('\n');

function robot(patch = {}) {
  return {
    id: 'robot-one', name: 'g1', robot: 'g1', variant: null, mjcf: '/assets/g1/scene.xml', color: '#d97333', visible: true,
    error: null, episode: 1, frame: 46, frames: 132, fps: 50, duration: 2.62, joint_count: 2, mass: 35.2,
    check: { joints_over: 1, joint_excess: .7, worst_joint: 'left_elbow_joint', floor_penetration: .12, self_penetration: 0, self_pairs: 0, root_height: .6 },
    summary: { frames: 132, duration: 2.62, joint_frames: 132, max_joint_excess: .71, max_joint: 'left_elbow_joint', floor_frames: 40,
      max_floor_penetration: .129, self_frames: 0, max_self_penetration: 0, min_root_height: .58, max_root_height: .68 },
    timeline: { frames: 132, bins: 4, start: [0, 33, 66, 99], joint: [.7, .7, .7, .71], floor: [0, .1, .12, 0], self: [0, 0, 0, 0], self_depth: [0, 0, 0, 0], height: [.6, .6, .59, .6] },
    segments: [{ check: 'joint', start: 0, end: 131, peak: .71 }, { check: 'floor', start: 40, end: 79, peak: .129 }],
    joints: [
      { name: 'left_elbow_joint', unit: 'rad', position: 2.8, lower: -1, upper: 2.1, velocity: 0, excess: .7 },
      { name: 'left_knee_joint', unit: 'rad', position: .3, lower: 0, upper: 2.5, velocity: .5, excess: 0 },
    ],
    ...patch,
  };
}

function setup() {
  const dom = new JSDOM(page, { url: 'http://localhost', runScripts: 'outside-only', pretendToBeVisual: true });
  const w = dom.window;
  w.HTMLCanvasElement.prototype.getContext = () => null;
  w.HTMLDialogElement.prototype.showModal = function () { this.previousFocus = w.document.activeElement; this.setAttribute('open', ''); };
  w.HTMLDialogElement.prototype.close = function () { this.removeAttribute('open'); this.previousFocus?.focus(); };
  const commands = [];
  const requests = [];
  let reply = { ok: true, message: 'g1' };
  let state = {
    schema_version: 1, timestamp: Date.now() / 1000, config: { lang: 'en', native_picker: false },
    clip: { name: 'walk', source: 'motions', source_index: 0, index: 0, count: 2, time: .92, duration: 2.62 },
    playback: { paused: false, speed: 1, follow: true, layout: 'side', on_end: 'loop', fps: null },
    sources: [{ name: 'motions', clips: ['walk', 'dance'] }], robots: [robot()],
    runtime: { realtime_factor: 1, render_hz: 30, update_hz: 4, busy: false }, events: [], messages: [],
    rates: [null, 30, 50], speeds: [.1, .25, .5, 1, 2, 4, 8], units: { distance: 'm', angle: 'rad' },
  };
  w.fetch = async (url, options) => {
    requests.push(url);
    if (url === '/api/command') commands.push(JSON.parse(options.body));
    return { ok: true, json: async () => reply };
  };
  let socket;
  w.WebSocket = class { constructor() { socket = this; } close() {} };
  function update(patch = {}) {
    state = { ...state, ...patch };
    socket.onmessage({ data: JSON.stringify(state) });
  }
  w.eval(kit);
  w.eval(source);
  update();
  return {
    w, dom, commands, requests, update, get state() { return state; }, get: (s) => w.document.querySelector(s),
    all: (s) => Array.from(w.document.querySelectorAll(s)), reply(value) { reply = value; },
    key(target, key, opts = {}) { target.dispatchEvent(new w.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...opts })); },
  };
}
const tick = () => new Promise(setImmediate);

test('transport shows the clip, frame and playback state; the play button toggles', async () => {
  const t = setup();
  try {
    assert.equal(t.get('#clip-title').textContent, 'walk');
    assert.equal(t.get('#frame-label').textContent, 'Frame 47 / 132');
    assert.match(t.get('#clip-time').textContent, /0\.92 \/ 2\.62 s/);
    assert.equal(t.get('#scrub').value, '0.92');
    assert.equal(t.get('#play').getAttribute('aria-label'), 'Pause');
    t.get('#play').click();
    assert.deepEqual(t.commands, [{ command: 'play' }]);
    t.update({ playback: { ...t.state.playback, paused: true } });
    assert.equal(t.get('#playback-state').textContent, 'Paused');
    assert.equal(t.w.document.body.dataset.phase, 'ready');
  } finally { await tick(); t.dom.window.close(); }
});

test('dragging the timeline pauses once and seeks; frame keys step', async () => {
  const t = setup();
  try {
    const scrub = t.get('#scrub');
    scrub.value = '1.5';
    scrub.dispatchEvent(new t.w.Event('input', { bubbles: true }));
    t.update({ clip: { ...t.state.clip, time: .95 } });
    assert.equal(scrub.value, '1.5');  // the server does not move the thumb while it is held
    scrub.dispatchEvent(new t.w.Event('change', { bubbles: true }));
    await tick();
    assert.deepEqual(t.commands, [{ command: 'pause' }, { command: 'seek', time: 1.5 }]);
    t.update({ clip: { ...t.state.clip, time: 1.5 }, playback: { ...t.state.playback, paused: true } });
    assert.equal(scrub.value, '1.5');
    t.key(t.w.document.body, '.');
    t.key(t.w.document.body, ',');
    t.key(t.get('#clip-search'), '.');
    assert.deepEqual(t.commands.slice(2), [{ command: 'step' }, { command: 'back' }]);
  } finally { await tick(); t.dom.window.close(); }
});

test('problem navigation: N and Shift+N, buttons and spans jump; a miss is reported', async () => {
  const t = setup();
  try {
    t.reply({ ok: true, found: false });
    t.key(t.w.document.body, 'n');
    await tick();
    assert.match(t.get('#toast').textContent, /No more problem spans/);
    t.reply({ ok: true, found: true, time: .8 });
    t.key(t.w.document.body, 'N', { shiftKey: true });
    t.get('[data-problem="1"]').click();
    await tick();
    assert.deepEqual(t.commands.map((c) => [c.command, c.direction]), [['problem', 1], ['problem', -1], ['problem', 1]]);
    const items = t.all('#problem-list .problem-item');
    assert.equal(items.length, 2);
    assert.equal(items[1].getAttribute('aria-current'), 'true');  // frame 46 is inside the floor span 40-79
    items[1].click();
    await tick();
    assert.deepEqual(t.commands.at(-1), { command: 'seek', time: .8 });
  } finally { await tick(); t.dom.window.close(); }
});

test('inspector reports the frame checks, the whole clip and degrees for hinges', async () => {
  const t = setup();
  try {
    assert.equal(t.get('#status-line').dataset.level, 'warning');
    assert.match(t.get('#status-text').textContent, /1 joints over range, worst left_elbow_joint \+40\.1°/);
    assert.equal(t.get('#status-more').textContent, '+1');
    assert.match(t.get('[data-metric="joint"] .metric-value').textContent, /\+40\.1°/);
    assert.match(t.get('[data-metric="floor"] .metric-value').textContent, /12\.0 cm/);
    assert.equal(t.get('[data-metric="self"] .metric-value').textContent, '0');
    assert.match(t.get('#clip-bars').textContent, /132 \/ 132 frames · max \+40\.7°/);
    assert.match(t.get('#clip-bars').textContent, /40 \/ 132 frames · max 12\.9 cm/);
    assert.equal(t.get('[data-issues="robot-one"] .issue-badge').textContent, '2');
    assert.equal(t.get('.state-tag').dataset.state, 'issue');
    t.update({ robots: [robot({ check: { ...robot().check, joints_over: 0, joint_excess: 0, worst_joint: null, floor_penetration: 0 } })] });
    assert.equal(t.get('#status-line').dataset.level, 'ok');
    assert.equal(t.get('.state-tag').dataset.state, 'ok');
  } finally { await tick(); t.dom.window.close(); }
});

test('joint table marks joints over range and filters them', async () => {
  const t = setup();
  try {
    t.get('[data-tab="joints"]').click();
    const names = () => t.all('#joints-body td:first-child').map((cell) => cell.textContent);
    assert.deepEqual(names(), ['left_elbow_joint', 'left_knee_joint']);
    assert.ok(t.get('#joints-body tr').classList.contains('over'));
    assert.match(t.get('#joints-body tr').textContent, /40\.1° over/);
    t.get('#joint-sort').click();
    assert.deepEqual(names(), ['left_elbow_joint']);
    t.get('[data-language="zh"]').click();
    assert.equal(t.get('#joints-body td').textContent, '左肘关节');
    assert.equal(t.get('#joints-body td').title, 'left_elbow_joint');
  } finally { await tick(); t.dom.window.close(); }
});

test('problem spans of every robot are listed in time order and jump', async () => {
  const t = setup();
  try {
    t.update({ robots: [robot(), robot({ id: 'robot-two', name: 'g1:heavy', segments: [{ check: 'self', start: 10, end: 12, peak: .02 }] })] });
    t.get('[data-tab="segments"]').click();
    const rows = t.all('#segments-body tr').map((row) => row.querySelector('td:nth-child(2)').textContent);
    assert.deepEqual(rows, ['Over joint range', 'Self collision', 'Floor penetration']);
    t.all('#segments-body [data-seek]')[1].click();
    await tick();
    assert.deepEqual(t.commands, [{ command: 'seek', time: .2 }]);
  } finally { await tick(); t.dom.window.close(); }
});

test('robots: select, hide, and remove after confirmation', async () => {
  const t = setup();
  try {
    t.update({ robots: [robot(), robot({ id: 'robot-two', name: 'g1:heavy', variant: 'heavy', check: { ...robot().check, joints_over: 0, floor_penetration: 0 } })] });
    t.get('[data-select-robot="robot-two"]').click();
    assert.equal(t.get('#selected-name').textContent, 'g1:heavy');
    assert.match(t.w.location.search, /robot=robot-two/);
    t.get('[data-visibility="robot-two"]').click();
    await tick();
    assert.deepEqual(t.commands[0], { command: 'visibility', robot: 'robot-two', visible: false });
    t.get('[data-remove="robot-one"]').click();
    assert.equal(t.commands.length, 1);
    assert.equal(t.get('#remove-name').textContent, 'g1');
    t.get('#confirm-remove').click();
    await tick();
    assert.deepEqual(t.commands[1], { command: 'remove', robot: 'robot-one' });
  } finally { await tick(); t.dom.window.close(); }
});

test('empty state asks for motions then a robot; robots and motions have their own dialogs', async () => {
  const t = setup();
  try {
    t.update({ sources: [], robots: [] });
    assert.equal(t.w.document.body.dataset.phase, 'empty');
    assert.equal(t.get('#stage-empty').hidden, false);
    assert.equal(t.get('#play').disabled, true);
    t.update({ sources: t.state.sources.length ? t.state.sources : [{ name: 'motions', clips: ['walk'] }] });
    assert.equal(t.w.document.body.dataset.phase, 'norobot');
    assert.equal(t.get('#step-motions').dataset.done, 'true');
    assert.equal(t.get('#step-robot').dataset.done, 'false');
    t.reply({ ok: true, robot: 'robot-one', message: 'g1' });
    t.get('#step-robot button').click();
    assert.equal(t.get('#robot-dialog').open, true);
    t.get('#robot-path').value = '/assets/g1:heavy';
    t.get('#robot-submit').click();
    await tick();
    assert.deepEqual(t.commands[0], { command: 'import', kind: 'robot', reference: '/assets/g1:heavy' });
    assert.equal(t.get('#robot-dialog').open, false);
    assert.deepEqual(JSON.parse(t.w.localStorage.getItem('motion-replay-recent-robot')), ['/assets/g1:heavy']);
    assert.match(t.get('#toast').textContent, /Added · g1/);
  } finally { await tick(); t.dom.window.close(); }
});

test('settings: playback rate, speed and layout go through the custom dropdowns', async () => {
  const t = setup();
  try {
    assert.deepEqual(Array.from(t.get('#fps').options, (option) => option.textContent), ['Clip rate', '30 Hz', '50 Hz']);
    const button = t.get('#fps').parentElement.querySelector('.dropdown-button');
    button.click();
    Array.from(t.w.document.querySelectorAll('#fps-listbox [role="option"]')).find((option) => option.dataset.value === '50').click();
    await tick();
    const speed = t.get('#speed').parentElement.querySelector('.dropdown-button');
    speed.click();
    Array.from(t.w.document.querySelectorAll('#speed-listbox [role="option"]')).find((option) => option.dataset.value === '4').click();
    await tick();
    assert.deepEqual(t.commands, [{ command: 'settings', fps: 50 }, { command: 'settings', speed: 4 }]);
    t.update({ playback: { ...t.state.playback, fps: 50 } });
    assert.match(button.textContent, /50 Hz/);
  } finally { await tick(); t.dom.window.close(); }
});

test('language, panels and shortcut help; untrusted names are escaped', async () => {
  const t = setup();
  try {
    t.update({ robots: [robot({ name: '<img src=x onerror=alert(1)>' })] });
    assert.equal(t.get('#roster img'), null);
    assert.match(t.get('#roster').textContent, /<img src=x/);
    t.get('[data-language="zh"]').click();
    assert.equal(t.w.document.documentElement.lang, 'zh-CN');
    assert.equal(t.get('.brand h1').textContent, '动作回放');
    assert.match(t.get('#shortcuts').textContent, /下一处 \/ 上一处问题/);
    t.get('.topbar [data-panel-toggle="inspector"]').click();
    assert.equal(t.w.document.body.dataset.inspector, 'closed');
    assert.equal(t.w.localStorage.getItem('motion-replay-panel-inspector'), 'closed');
    t.key(t.w.document.body, '?');
    assert.equal(t.get('#help-dialog').open, true);
  } finally { await tick(); t.dom.window.close(); }
});

test('replay stylesheet parses with the shared design system', () => {
  const t = setup();
  try {
    const style = t.w.document.createElement('style');
    style.textContent = stylesheet;
    t.w.document.head.appendChild(style);
    assert.ok(style.sheet.cssRules.length > 120);
  } finally { t.dom.window.close(); }
});
