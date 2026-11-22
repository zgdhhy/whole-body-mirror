/** Browser-client interaction regressions without a running simulation or WebGL.
 * Run with jsdom available via NODE_PATH (node:test prints TAP results directly).
 * Example: NODE_PATH=/tmp/policy-arena-ui-qa/node_modules node tests/web_client.test.cjs
 */
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require('jsdom');
const kit = fs.readFileSync(path.join(__dirname, '../src/policy_arena/core/ui/static/kit.js'), 'utf8');
const source = fs.readFileSync(path.join(__dirname, '../src/policy_arena/ui/client.js'), 'utf8');
const stylesheet = ['../src/policy_arena/core/ui/static/base.css', '../src/policy_arena/ui/web.css']
  .map((file) => fs.readFileSync(path.join(__dirname, file), 'utf8')).join('\n');
const page = fs.readFileSync(path.join(__dirname, '../src/policy_arena/ui/dashboard.html'), 'utf8');

function setup() {
  const dom = new JSDOM(page, { url: 'http://localhost', runScripts: 'outside-only' });
  const w = dom.window;
  w.HTMLCanvasElement.prototype.getContext = () => null;
  w.HTMLDialogElement.prototype.showModal = function () {
    this.previousFocus = w.document.activeElement;
    this.setAttribute('open', '');
  };
  w.HTMLDialogElement.prototype.close = function () {
    this.removeAttribute('open');
    this.previousFocus?.focus();
  };
  const commands = [];
  const requests = [];
  const agent = {
    id: 'agent-one', name: 'policy-one', robot: 'robot', kind: 'onnx', visible: true, state: 'tracking', steps: 3,
    control_dt: .02, physics_dt: .005, decimation: 4, fall_at: null, warnings: [],
    scores: { recent: .9, mean: .8, return: .2, instant: .85 },
    errors: { body_pos_err: .025 }, mean_errors: { body_pos_err: .02 },
    inference: { p95: .3, samples: 3 }, step_timing: { p95: 1 }, max_load: .7, saturated_count: 0,
    stability: { height_error: .02, height_threshold: .25, height_ratio: .08, tilt_error: .1, tilt_threshold: .8, tilt_ratio: .125 },
    terms: { anchor_pos: { value: .9, weight: .5 } }, penalties: { action_rate: -.01, joint_limit: 0 },
    observations: [], contacts: null, action_delta: .1, action_clipped_fraction: null,
    history: { time: [.02, .04], reward: [.8, .9], body_error: [.02, .025] },
    bodies: [{ name: 'base', error: .025 }],
    joints: [{ name: 'hip', unit: 'rad', position: .2, reference: .1, target: .15, error: .1, velocity: 0, torque: 3, load: .1, violation: 0 }],
  };
  let state = {
    schema_version: 2, timestamp: Date.now() / 1000, config: { lang: 'en' },
    clip: { name: 'walk', source: 'motions', source_index: 0, index: 0, count: 2, time: 0, duration: 5 },
    playback: { paused: false, speed: 1, ghost: true, follow: true, layout: 'side', on_end: 'loop', reset_on_fall: false },
    sources: [{ name: 'motions', clips: ['walk', 'dance'] }], agents: [agent], episodes: [], messages: [],
    runtime: { realtime_factor: 1, render_hz: 30, update_hz: 4 },
  };
  w.fetch = async (url, options) => {
    requests.push(url);
    if (url === '/api/command') commands.push(JSON.parse(options.body));
    if (url === '/api/pick') return { ok: true, json: async () => ({ path: '/models/walk.onnx' }) };
    return { ok: true, json: async () => ({ ok: true, message: 'walk' }) };
  };
  let socket;
  w.WebSocket = class {
    constructor() { socket = this; }
    close() {}
  };
  function update(patch = {}) {
    state = { ...state, ...patch };
    socket.onmessage({ data: JSON.stringify(state) });
  }
  w.eval(kit);
  w.eval(source);
  update();
  return { w, dom, commands, requests, update, state, get: (s) => w.document.querySelector(s),
    key(target, key, opts = {}) { target.dispatchEvent(new w.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...opts })); } };
}

test('transport reflects server state, toggles and playback limits', async () => {
  const t = setup();
  try {
    assert.equal(t.get('#clip-title').textContent, 'walk');
    assert.equal(t.get('#play').getAttribute('aria-label'), 'Pause');
    t.get('#play').click();
    assert.equal(t.commands[0].command, 'play');
    t.update({ playback: { ...t.state.playback, paused: true, speed: .1 }, clip: { ...t.state.clip, time: 2.5 } });
    assert.equal(t.get('#play').getAttribute('aria-label'), 'Play');
    assert.equal(t.get('#playback-state').textContent, 'Paused');
    assert.equal(t.get('#progress').value, .5);
    assert.equal(t.get('#ghost').checked, true);
    t.update({ playback: { ...t.state.playback, ghost: false, speed: 8 } });
    assert.equal(t.get('#ghost').checked, false);
    assert.equal(t.get('#speed').value, '8');
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('global shortcuts respect focused controls and repeated toggle keys', async () => {
  const t = setup();
  try {
    t.key(t.w.document.body, ' ');
    t.key(t.get('#clip-search'), 'g');
    t.key(t.get('#play'), ' ');
    t.key(t.get('summary'), ' ');
    t.key(t.get('[role="tab"]'), 'g');
    t.key(t.w.document.body, 'g', { repeat: true });
    t.key(t.w.document.body, 'g', { ctrlKey: true });
    assert.deepEqual(t.commands.map((item) => item.command), ['play']);
    t.key(t.w.document.body, 'g');
    assert.deepEqual(t.commands.map((item) => item.command), ['play', 'ghost']);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('empty state walks through motions then policies and disables transport', async () => {
  const t = setup();
  try {
    t.update({ sources: [], agents: [] });
    assert.equal(t.get('#stage-empty').hidden, false);
    assert.equal(t.w.document.body.dataset.phase, 'empty');
    assert.equal(t.get('#step-motions').dataset.done, 'false');
    assert.equal(t.get('#step-policy').dataset.done, 'false');
    assert.equal(t.get('#play').disabled, true);
    t.get('#stage-empty button').click();
    assert.equal(t.get('#motions-dialog').open, true);
    t.key(t.w.document.body, ' ');
    assert.deepEqual(t.commands, []);
    t.update({ sources: t.state.sources, agents: t.state.agents });
    assert.equal(t.get('#stage-empty').hidden, true);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('policies and motions use separate dialogs with their own paths and recent lists', async () => {
  const t = setup();
  try {
    t.get('[data-open-add="motions"]').click();
    assert.equal(t.get('#motions-dialog').open, true);
    assert.equal(t.get('#policy-dialog').open, false);
    t.get('#motions-path').value = '/data/lafan1';
    t.get('#motions-submit').click();
    await new Promise(setImmediate);
    assert.deepEqual(t.commands[0], { command: 'import', kind: 'motions', reference: '/data/lafan1' });
    assert.equal(t.get('#motions-dialog').open, false);
    t.get('[data-open-add="policy"]').click();
    assert.equal(t.get('#policy-dialog').open, true);
    assert.equal(t.get('#policy-path').value, '');
    assert.equal(t.get('#policy-recent-wrap').hidden, true);
    t.get('#policy-path').value = '/models/walk.onnx';
    t.get('#policy-robot').value = ':heavy';
    t.get('#policy-submit').click();
    await new Promise(setImmediate);
    assert.deepEqual(t.commands[1], { command: 'import', kind: 'policy', reference: '/models/walk.onnx', robot: ':heavy' });
    assert.match(t.get('#toast').textContent, /Added · walk/);
    assert.equal(t.get('#policy-dialog').open, false);
    assert.deepEqual(JSON.parse(t.w.localStorage.getItem('policy-arena-recent-policy')), ['/models/walk.onnx']);
    assert.deepEqual(JSON.parse(t.w.localStorage.getItem('policy-arena-recent-motions')), ['/data/lafan1']);
    t.get('[data-open-add="policy"]').click();
    assert.equal(t.get('#policy-recent-wrap').hidden, false);
    t.get('[data-recent="policy"]').click();
    assert.equal(t.get('#policy-path').value, '/models/walk.onnx');
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('native file picker availability comes from the state configuration', async () => {
  const t = setup();
  try {
    t.update({ config: { ...t.state.config, native_picker: true } });
    t.get('[data-open-add="policy"]').click();
    t.get('[data-browse="policy"]').click();
    await new Promise(setImmediate);
    await new Promise(setImmediate);
    assert.deepEqual(t.requests, ['/api/pick', '/api/command']);
    assert.equal(t.commands[0].kind, 'policy');
    assert.equal(t.commands[0].reference, '/models/walk.onnx');
    assert.equal(t.get('#file-dialog').open, false);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('help, language and panel visibility survive telemetry updates', async () => {
  const t = setup();
  try {
    assert.equal(t.get('#font-up'), null);
    t.get('#help-open').focus();
    t.get('#help-open').click();
    assert.equal(t.get('#help-dialog').open, true);
    t.get('[data-close-dialog="help-dialog"]').click();
    assert.equal(t.get('#help-dialog').open, false);
    assert.equal(t.w.document.activeElement, t.get('#help-open'));
    t.get('[data-language="zh"]').click();
    t.update();
    assert.equal(t.w.document.documentElement.lang, 'zh-CN');
    assert.equal(t.get('[data-language="zh"]').getAttribute('aria-pressed'), 'true');
    t.get('.topbar [data-panel-toggle="library"]').click();
    t.update();
    assert.equal(t.w.document.body.dataset.library, 'closed');
    assert.equal(t.w.localStorage.getItem('policy-arena-panel-library'), 'closed');
    assert.deepEqual(Array.from(t.w.document.querySelectorAll('[data-fold]'), (fold) => fold.dataset.fold + ':' + fold.dataset.open),
      ['overview:true', 'stability:true', 'terms:false', 'bodies:false', 'runtime:false']);
    t.get('[data-fold-toggle="bodies"]').click();
    assert.equal(t.get('[data-fold="bodies"]').dataset.open, 'true');
    t.get('[data-language="en"]').click();
    t.get('#play').click();
    assert.deepEqual(t.commands.map((item) => item.command), ['play']);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('agent deletion requires confirmation naming the selected agent', async () => {
  const t = setup();
  try {
    t.get('[data-remove]').click();
    assert.equal(t.commands.length, 0);
    assert.equal(t.get('#remove-dialog').open, true);
    assert.equal(t.get('#remove-name').textContent, 'policy-one');
    t.get('#confirm-remove').click();
    assert.deepEqual(t.commands[0], { command: 'remove', agent: 'agent-one' });
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('theme stylesheet parses without errors', () => {
  const t = setup();
  try {
    const style = t.w.document.createElement('style');
    style.textContent = stylesheet;
    t.w.document.head.appendChild(style);
    assert.ok(style.sheet.cssRules.length > 80);
  } finally { t.dom.window.close(); }
});

test('custom dropdowns mirror the native select and send its change', async () => {
  const t = setup();
  try {
    const button = t.get('#speed').parentElement.querySelector('.dropdown-button');
    assert.match(button.textContent, /1×/);
    button.click();
    const options = t.w.document.querySelectorAll('#speed-listbox [role="option"]');
    assert.equal(options.length, 7);
    Array.from(options).find((option) => option.dataset.value === '4').click();
    await new Promise(setImmediate);
    assert.deepEqual(t.commands, [{ command: 'settings', speed: 4 }]);
    t.update({ playback: { ...t.state.playback, speed: 2 } });
    assert.match(button.textContent, /2×/);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('clip library marks the playing clip, filters without switching and selects on click', async () => {
  const t = setup();
  try {
    const items = () => Array.from(t.w.document.querySelectorAll('.clip-item'), (item) => item.dataset.clip);
    assert.deepEqual(items(), ['walk', 'dance']);
    assert.equal(t.get('.clip-item[aria-current="true"]').dataset.clip, 'walk');
    assert.equal(t.get('#clip-count').textContent, '2');
    t.get('.clip-item[data-clip="walk"]').click();
    assert.equal(t.commands.length, 0);
    const filter = t.get('#clip-search');
    filter.value = 'DANCE';
    filter.dispatchEvent(new t.w.Event('input', { bubbles: true }));
    assert.deepEqual(items(), ['dance']);
    assert.match(t.get('#clip-count').textContent, /1 \/ 2/);
    filter.value = 'missing';
    filter.dispatchEvent(new t.w.Event('input', { bubbles: true }));
    assert.match(t.get('#clip-count').textContent, /No matching clips/);
    assert.equal(t.commands.length, 0);
    filter.value = '';
    filter.dispatchEvent(new t.w.Event('input', { bubbles: true }));
    t.get('.clip-item[data-clip="dance"]').click();
    await new Promise(setImmediate);
    assert.deepEqual(t.commands, [{ command: 'select', source: 0, clip: 'dance' }]);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('clips that follow a category scheme are grouped and groups collapse', async () => {
  const t = setup();
  try {
    const clips = ['dance1_subject1', 'dance1_subject2', 'walk1_subject1', 'walk1_subject2'];
    t.update({ sources: [{ name: 'lafan1', clips }], clip: { ...t.state.clip, name: 'walk1_subject1', count: 4, index: 2 } });
    assert.deepEqual(Array.from(t.w.document.querySelectorAll('.group-head'), (head) => head.dataset.groupToggle), ['dance', 'walk']);
    assert.ok(t.get('.clip-group[data-group="walk"]').classList.contains('has-current'));
    t.get('[data-group-toggle="dance"]').click();
    assert.deepEqual(Array.from(t.w.document.querySelectorAll('.clip-item'), (item) => item.dataset.clip), ['walk1_subject1', 'walk1_subject2']);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('diagnostics keep steady rows, units, unavailable values and escaped runtime errors', async () => {
  const t = setup();
  try {
    assert.match(t.get('#key-metrics').textContent, /2\.25cm/);
    assert.equal(t.w.document.querySelectorAll('#key-metrics .metric').length, 5);
    assert.match(t.get('#body-errors').textContent, /2\.50 cm/);
    t.get('[data-tab="joints"]').click();
    assert.match(t.get('#joints-body').textContent, /5\.73 °/);
    const agent = t.state.agents[0];
    t.update({ agents: [{ ...agent, kind: 'plugin', inference: { p95: null, samples: 0 }, max_load: null,
      warnings: [{ kind: 'error', code: 'runtime_error', detail: '<img src=x onerror=alert(1)>' }] }] });
    assert.equal(t.get('#alerts img'), null);
    assert.match(t.get('#alerts').textContent, /<img src=x/);
    assert.match(t.get('#status-text').textContent, /<img src=x/);
    assert.equal(t.get('#status-line').dataset.level, 'error');
    assert.match(t.get('#key-metrics').textContent, /—ms/);
    assert.equal(t.w.document.querySelectorAll('#key-metrics .metric').length, 5);
    t.get('[data-tab="episodes"]').click();
    assert.equal(t.get('#detail-joints').hidden, true);
    assert.equal(t.get('#detail-episodes').hidden, false);
    assert.match(t.w.location.search, /detail=episodes/);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('joint table keeps a fixed order until sorting is requested', async () => {
  const t = setup();
  try {
    const agent = t.state.agents[0];
    const joints = [
      { ...agent.joints[0], name: 'hip', error: .1 },
      { ...agent.joints[0], name: 'knee', error: .3 },
    ];
    t.update({ agents: [{ ...agent, joints }] });
    t.get('[data-tab="joints"]').click();
    const names = () => Array.from(t.w.document.querySelectorAll('#joints-body td:first-child'), (cell) => cell.textContent);
    assert.deepEqual(names(), ['hip', 'knee']);
    t.get('#joint-sort').click();
    assert.deepEqual(names(), ['knee', 'hip']);
    t.update({ agents: [{ ...agent, joints: [{ ...joints[0], error: .9 }, joints[1]] }] });
    assert.deepEqual(names(), ['knee', 'hip']);
    t.get('#joint-sort').click();
    assert.deepEqual(names(), ['hip', 'knee']);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('layout lives in the more menu next to the clip-end setting', () => {
  const t = setup();
  try {
    const menu = t.get('#view-options .popover-panel');
    assert.ok(menu.contains(t.get('#layout')));
    assert.ok(menu.contains(t.get('#on-end')));
    assert.equal(t.get('.scene-tools > .select-chip'), null);
  } finally { t.dom.window.close(); }
});

test('Chinese UI names robot bodies and joints in Chinese, keeping the original as a tooltip', async () => {
  const t = setup();
  try {
    const agent = t.state.agents[0];
    t.update({ agents: [{ ...agent, bodies: [{ name: 'left_knee_link', error: .02 }, { name: 'torso_link', error: .01 }],
      joints: [{ ...agent.joints[0], name: 'left_hip_pitch_joint' }] }] });
    t.get('[data-language="zh"]').click();
    t.get('[data-tab="joints"]').click();
    assert.match(t.get('#body-errors').textContent, /左膝/);
    assert.match(t.get('#body-errors').textContent, /躯干/);
    assert.equal(t.get('#joints-body td').textContent, '左髋俯仰关节');
    assert.equal(t.get('#joints-body td').title, 'left_hip_pitch_joint');
    const filter = t.get('#joint-search');
    filter.value = '髋';
    filter.dispatchEvent(new t.w.Event('input', { bubbles: true }));
    assert.equal(t.get('#joints-body td').textContent, '左髋俯仰关节');
    filter.value = '';
    t.get('[data-language="en"]').click();
    assert.equal(t.get('#joints-body td').textContent, 'left_hip_pitch_joint');
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('a new clip clears smoothing so the overview starts from the new run', async () => {
  const t = setup();
  try {
    const agent = t.state.agents[0];
    const withTerm = (value) => [{ ...agent, terms: { anchor_pos: { value, weight: .5 } } }];
    const term = () => t.get('#reward-terms .bar-value').textContent;
    assert.equal(term(), '90.0%');
    t.update({ timestamp: Date.now() / 1000 + 1, agents: withTerm(.1) });
    assert.notEqual(term(), '10.0%');
    t.update({ timestamp: Date.now() / 1000 + 2, agents: withTerm(.1), clip: { ...t.state.clip, name: 'dance', time: 0 } });
    assert.equal(term(), '10.0%');
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});

test('reset view is a scene button and the V shortcut', async () => {
  const t = setup();
  try {
    t.get('.scene-tools [data-command="camera"]').click();
    await new Promise(setImmediate);
    t.key(t.w.document.body, 'v');
    assert.deepEqual(t.commands.map((item) => item.command), ['camera', 'camera']);
    assert.match(t.get('#shortcuts').textContent, /Reset view/);
  } finally { await new Promise(setImmediate); t.dom.window.close(); }
});
