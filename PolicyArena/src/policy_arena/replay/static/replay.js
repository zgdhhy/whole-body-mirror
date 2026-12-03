/* Motion Replay page. All values come from /api/live (schema 1); commands go to /api/command.
   Same layout and components as the policy dashboard (ArenaKit, base.css): clip library | scene + drawer |
   inspector. The robots own the colours; the three checks have fixed colours (joint range, floor, self collision). */
(function () {
  'use strict';
  const kit = window.ArenaKit;
  const { $, $$, escapeHTML, text, html, notify, request, rootScale, niceStep, cssColor } = kit;
  const translations = {  // shared strings come from ArenaKit.translations
    brand: ['动作回放', 'Motion Replay'], export: ['导出检查', 'Export checks'], help: ['键盘与相机', 'Keyboard and camera'],
    details: ['详细检查', 'Details'], timeline: ['时间轴', 'Timeline'], rate: ['播放帧率', 'Playback rate'], clip_rate: ['按片段帧率', 'Clip rate'],
    back: ['后退一帧', 'Back one frame'], step: ['前进一帧', 'Forward one frame'], frame_of: ['帧 {frame} / {frames}', 'Frame {frame} / {frames}'],
    empty_title: ['回放一段参考动作', 'Replay a reference motion'],
    empty_lead: ['不需要策略：逐帧摆出动作，检查关节限位、穿地和自碰撞。', 'No policy needed: pose the motion frame by frame and check joint ranges, the floor and self collision.'],
    step_motions: ['参考动作', 'Reference motions'], step_robot: ['机器人', 'Robot'],
    step_motions_hint: ['.npz、.pkl、.csv 文件或整个目录', '.npz, .pkl or .csv files, or a whole folder'],
    step_robot_hint: ['动作上级目录有 robot.yaml 时会自动加载；也可以添加多个并排比较', 'Loaded automatically from a robot.yaml above the motions; add several to compare'],
    step_motions_done: ['{name}，{count} 个片段', '{name}, {count} clips'], step_robot_done: ['已添加 {count} 个', '{count} added'],
    timeline_tab: ['检查时间线', 'Check timeline'], joints_tab: ['关节', 'Joints'], segments_tab: ['问题片段', 'Problem spans'],
    only_over: ['只看超限', 'Over range only'], all_joints: ['显示全部', 'Show all'], joint_search: ['筛选关节', 'Filter joints'],
    c_joint: ['超关节限位', 'Over joint range'], c_floor: ['穿地', 'Floor penetration'], c_self: ['自碰撞', 'Self collision'],
    c_height: ['根高度', 'Root height'],
    robots: ['机器人', 'Robots'], frame_short: ['帧', 'Frame'], issues_short: ['问题', 'Issues'], add_robot: ['添加机器人', 'Add robot'],
    remove: ['移除机器人', 'Remove robot'], remove_note: ['移除后，可以通过机器人路径重新添加。', 'You can add this robot again using its path.'],
    robot_hint: ['含 robot.yaml 的目录、robot.yaml 或 MJCF 文件', 'A folder with robot.yaml, a robot.yaml or an MJCF file'],
    variant_hint: ['物理变体写在路径后面，例如 assets/agibot-x2-ultra:heavy', 'Append a physics variant to the path, e.g. assets/agibot-x2-ultra:heavy'],
    auto_robot_hint: ['还没有机器人时，会使用动作上级目录里的 robot.yaml。', 'Without a robot yet, the robot.yaml above the motions is used.'],
    browse_robot: ['选择机器人', 'Choose a robot'],
    s_ok: ['本帧通过', 'Frame OK'], s_issue: ['本帧有问题', 'Issues in frame'], s_error: ['无法回放', 'Cannot replay'], s_idle: ['等待片段', 'Awaiting a clip'],
    this_frame: ['当前帧', 'This frame'], whole_clip: ['整段检查', 'Whole clip'], model: ['模型与运行', 'Model and runtime'],
    frame_good: ['本帧的关节、地面和自碰撞检查都通过', 'Joint range, floor and self-collision checks pass in this frame'],
    w_joint: ['{count} 个关节超出限位，最多 {joint} {value}', '{count} joints over range, worst {joint} {value}'],
    w_floor: ['穿入地面 {value}', '{value} into the floor'], w_self: ['{count} 对几何体自碰撞，最深 {value}', '{count} self-colliding pairs, deepest {value}'],
    more_count: ['+{count}', '+{count}'], joints_n: ['{count} 个关节', '{count} joints'], pairs_n: ['{count} 对', '{count} pairs'],
    frames_n: ['{count} / {total} 帧', '{count} / {total} frames'], max_value: ['最大 {value}', 'max {value}'],
    duration: ['时长', 'Duration'], frames: ['帧数', 'Frames'], height_range: ['根高度范围', 'Root height range'],
    prev_problem: ['上一处', 'Previous'], next_problem: ['下一处', 'Next'], no_problems: ['整段没有问题片段', 'No problem spans in this clip'],
    no_more: ['这个方向没有更多问题片段', 'No more problem spans in this direction'],
    more_spans: ['还有 {count} 处，见底部「问题片段」', '{count} more in the Problem spans tab'],
    robot: ['机器人', 'Robot'], check: ['检查项', 'Check'], start: ['开始 s', 'Start s'], end: ['结束 s', 'End s'], peak: ['最大值', 'Peak'],
    jump: ['跳转', 'Jump'], position: ['当前位置', 'Position'], lower: ['下限', 'Lower'], upper: ['上限', 'Upper'],
    range: ['范围内位置', 'Within range'], margin: ['离限位', 'To limit'], velocity: ['速度', 'Velocity'], outside: ['超出 {value}', '{value} over'],
    no_joints: ['没有匹配的关节', 'No matching joints'], none_over: ['本帧没有超出限位的关节', 'No joint is over its range in this frame'], no_selection: ['选择一个机器人', 'Select a robot'],
    variant: ['物理变体', 'Variant'], mjcf: ['MJCF', 'MJCF'], joint_count: ['关节数', 'Joints'], mass: ['总质量', 'Total mass'],
    measured_rtf: ['实际播放倍率', 'Actual playback rate'], render_rate: ['场景更新频率', 'Scene update rate'], telemetry_rate: ['数据刷新频率', 'Data rate'],
    no_data: ['等待片段数据', 'Waiting for clip data'], base: ['基础版', 'Base'],
    play_pause: ['播放 / 暂停', 'Play / pause'], frame_keys: ['后退 / 前进一帧', 'Back / forward one frame'], problem_keys: ['下一处 / 上一处问题', 'Next / previous problem'],
  };
  const CHECKS = ['joint', 'floor', 'self'];
  const CHECK_COLOR = { joint: ['--check-joint', '#d1912a'], floor: ['--check-floor', '#c2412d'], self: ['--check-self', '#7a5fc0'] };
  const storage = kit.storage('motion-replay-');
  let language = storage.get('language') || 'zh';
  let state = null;
  let selected = new URLSearchParams(location.search).get('robot');
  let rosterKey = '';
  let optionsKey = '';
  let pendingRemoval = null;
  let onlyOver = false;
  let scrubbing = false;
  let seekTimer = null;
  let timelineChart = null;
  let marksChart = null;

  kit.installChrome();
  const t = kit.translator(translations, () => language);
  const format = (value, digits = 2, factor = 1) => kit.formatNumber(value, digits, factor, language);
  const partName = (name) => kit.partName(name, language);
  const dropdowns = kit.Dropdowns();
  const layout = kit.Panels({ store: storage, t, foldKey: 'folded', foldDefaults: ['model'], changed: panelChanged });
  const panels = layout.open;
  const live = kit.Live('/api/live', { schema: 1, message: receive, change: connectionStatus });
  const library = kit.ClipLibrary({
    t, language: () => language,
    select: (clip) => command({ command: 'select', source: state.clip.source_index, clip }),
    selectSource: (source, trigger) => command({ command: 'select', source }, trigger),
  });
  const importer = kit.Importer({
    t, store: storage, nativePicker: () => !!state?.config?.native_picker,
    async submit(kind, reference, trigger) {
      const result = await command({ command: 'import', kind, reference }, trigger);
      if (result?.robot) { selected = result.robot; rosterKey = ''; }
      return result;
    },
  });

  // ---------------------------------------------------------------- helpers
  const color = (check) => cssColor(...CHECK_COLOR[check]);
  function currentRobot() { return state?.robots.find((robot) => robot.id === selected) || null; }
  function unitOf(robot, joint) { return robot?.joints.find((item) => item.name === joint)?.unit || 'rad'; }
  // Hinges in degrees, slides in centimetres.
  function jointValue(value, unit, digits = 1) { return unit === 'm' ? format(value, digits, 100) + ' cm' : format(value, digits, 180 / Math.PI) + '°'; }
  function cm(value, digits = 1) { return format(value, digits, 100) + ' cm'; }
  function shortPath(path) {
    const parts = path.split('/').filter(Boolean);
    return parts.length > 2 ? '…/' + parts.slice(-2).join('/') : path;
  }
  function issues(robot) {
    const c = robot.check;
    return c ? (c.joints_over > 0) + (c.floor_penetration > 0) + (c.self_pairs > 0) : 0;
  }
  function robotState(robot) {
    if (robot.error) return 'error';
    if (!robot.check) return 'idle';
    return issues(robot) ? 'issue' : 'ok';
  }
  function frameWarnings(robot) {
    const c = robot?.check;
    if (!c) return [];
    const out = [];
    if (c.joints_over) out.push(t('w_joint', { count: c.joints_over, joint: partName(c.worst_joint), value: '+' + jointValue(c.joint_excess, unitOf(robot, c.worst_joint)) }));
    if (c.floor_penetration) out.push(t('w_floor', { value: cm(c.floor_penetration) }));
    if (c.self_pairs) out.push(t('w_self', { count: c.self_pairs, value: cm(c.self_penetration) }));
    return out;
  }
  function binAt(timeline, frame) {
    let index = 0;
    for (let i = 0; i < timeline.start.length && timeline.start[i] <= frame; i++) index = i;
    return index;
  }

  // ---------------------------------------------------------- language etc.
  function applyLanguage() {
    kit.applyI18n(t, language);
    $('#scene').title = t('brand');
    html('#shortcuts', kit.shortcutList(t, [['Space', 'play_pause'], ['[ / ]', 'switch_clip'], [', / .', 'frame_keys'], ['N / Shift+N', 'problem_keys'],
      ['R', 'restart'], ['− / =', 'speed'], ['F', 'follow'], ['V', 'reset_view'], ['L', 'layout'], ['C', 'on_end'], ['/', 'find_clip'], ['?', 'help_key']]));
    rosterKey = '';
    optionsKey = '';
    library.reset();
    layout.apply();
    text('#joint-sort', t(onlyOver ? 'all_joints' : 'only_over'));
    if (state) render();
    dropdowns.sync();
    connectionStatus();
  }
  function panelChanged(name) {
    if (name === 'drawer') switchDetail($('[data-tab][aria-selected="true"]').dataset.tab);
    if (state) render();
  }
  async function command(payload, trigger) {
    if (controlsUnavailable()) { notify(t('network_error'), 'error'); return null; }
    if (trigger) { trigger.disabled = true; trigger.dataset.pending = 'true'; }
    try {
      return await request('/api/command', payload);
    } catch (error) {
      notify(error.message, 'error');
      return null;
    } finally {
      if (trigger) { trigger.disabled = false; delete trigger.dataset.pending; }
      updateControls();
    }
  }
  function controlsUnavailable() { return live.unavailable() || state?.runtime.busy; }
  function connectionStatus() {
    kit.showConnection(t, live.status(state?.runtime.busy));
    updateControls();
  }
  function receive(incoming) {
    if (!state && !storage.get('language')) { language = incoming.config?.lang || 'zh'; applyLanguage(); }
    state = incoming;
    if (!state.robots.some((robot) => robot.id === selected)) selected = state.robots[0]?.id || null;
    render();
  }
  function selectRobot(id) {
    selected = id;
    const url = new URL(location.href);
    url.searchParams.set('robot', id);
    history.replaceState(null, '', url);
    rosterKey = '';
    render();
  }
  async function seek(time) {
    await command({ command: 'seek', time: Math.max(0, time) });
  }
  async function jumpProblem(direction) {
    const result = await command({ command: 'problem', direction });
    if (result && !result.found) notify(t('no_more'));
  }

  // ------------------------------------------------------------------ render
  function render() {
    if (!state) return;
    document.body.dataset.phase = !state.sources.length && !state.robots.length ? 'empty' : !state.sources.length ? 'nomotion' :
      !state.robots.length ? 'norobot' : 'ready';
    library.render({ sources: state.sources, clip: state.clip, playing: !state.playback.paused && !!state.robots.length, enabled: live.connected });
    renderOptions();
    renderRoster();
    renderTransport();
    renderInspector();
    renderDetails();
    drawMarks();
    updateControls();
  }
  function renderOptions() {
    const key = JSON.stringify([language, state.speeds, state.rates]);
    if (key === optionsKey) return;
    optionsKey = key;
    $('#speed').replaceChildren(...state.speeds.map((speed) => new Option(speed + '×', String(speed))));
    $('#fps').replaceChildren(...state.rates.map((rate) => new Option(rate === null ? t('clip_rate') : rate + ' Hz', rate === null ? '' : String(rate))));
  }
  function updateControls() {
    const unavailable = controlsUnavailable();
    const ready = !!state?.sources.length && !!state?.robots.length;
    $$('[data-command], [data-problem]').forEach((button) => {
      if (!button.dataset.pending) button.disabled = unavailable || !ready;
    });
    ['#source', '#speed', '#follow', '#layout', '#on-end', '#fps', '#export'].forEach((selector) => {
      const element = $(selector);
      if (element && !element.dataset.pending) element.disabled = unavailable || (selector === '#source' && !state?.sources.length);
    });
    $('#scrub').disabled = unavailable || !ready;
    dropdowns.sync();
  }
  function renderTransport() {
    const clip = state.clip;
    const playing = !state.playback.paused;
    const robot = currentRobot() || state.robots.find((item) => item.frame !== null);
    text('#clip-title', clip.name || '—');
    $('#clip-title').title = clip.name;
    text('#clip-index', clip.count ? (clip.index + 1) + ' / ' + clip.count : '');
    text('#frame-label', robot?.frame !== null && robot?.frame !== undefined ? t('frame_of', { frame: robot.frame + 1, frames: robot.frames }) : '');
    text('#clip-time', format(clip.time, 2) + ' / ' + format(clip.duration, 2) + ' s');
    const scrub = $('#scrub');
    scrub.max = String(Math.max(clip.duration, .001));
    scrub.step = String(robot?.fps ? 1 / robot.fps : .02);
    if (!scrubbing) scrub.value = String(clip.time);
    scrub.style.setProperty('--fill', (clip.duration > 0 ? Math.min(1, clip.time / clip.duration) * 100 : 0).toFixed(2) + '%');
    scrub.setAttribute('aria-valuetext', format(clip.time, 2) + ' s');
    text('#playback-state', t(!ready() ? 'ready' : playing ? 'playing' : 'paused'));
    $('#play').dataset.playing = String(playing);
    $('#play').setAttribute('aria-label', t(playing ? 'pause' : 'play'));
    $('[data-command="prev"]').setAttribute('aria-label', t('prev'));
    $('[data-command="next"]').setAttribute('aria-label', t('next_clip'));
    $('#speed').value = String(state.playback.speed);
    $('#fps').value = state.playback.fps === null ? '' : String(state.playback.fps);
    $('#follow').checked = state.playback.follow;
    $('#layout').value = state.playback.layout;
    $('#on-end').value = state.playback.on_end;
    $('#stage-empty').hidden = ready();
    const source = state.sources[state.clip.source_index] || state.sources[0];
    $('#step-motions').dataset.done = String(!!source);
    $('#step-robot').dataset.done = String(!!state.robots.length);
    text('#step-motions-text', source ? t('step_motions_done', { name: source.name, count: source.clips.length }) : t('step_motions_hint'));
    text('#step-robot-text', state.robots.length ? t('step_robot_done', { count: state.robots.length }) : t('step_robot_hint'));
  }
  function ready() { return !!state?.sources.length && !!state?.robots.length; }

  function renderRoster() {
    const key = JSON.stringify([language, selected, state.robots.map((robot) => [robot.id, robot.name, robot.visible, robotState(robot), robot.variant])]);
    if (key !== rosterKey) {
      rosterKey = key;
      html('#roster', state.robots.map((robot) => {
        const status = robotState(robot);
        return '<div class="agent-row' + (robot.id === selected ? ' selected' : '') + (!robot.visible ? ' off' : '') + '" style="--agent-color:' + robot.color + '" data-robot="' + robot.id + '">' +
          '<button class="agent-select" data-select-robot="' + robot.id + '" aria-pressed="' + (robot.id === selected) + '">' +
          '<span class="agent-title"><strong title="' + escapeHTML(robot.name) + '">' + escapeHTML(robot.name) + '</strong>' +
          '<small><span>' + escapeHTML(robot.variant || t('base')) + '</span><span class="state-tag" data-state="' + status + '">' + t('s_' + status) + '</span></small></span>' +
          '<span class="agent-figure numeric" data-frame="' + robot.id + '"></span><span class="agent-figure" data-issues="' + robot.id + '"></span></button>' +
          '<div class="agent-actions"><button class="icon-button" data-visibility="' + robot.id + '" aria-pressed="' + !robot.visible + '" aria-label="' + t(robot.visible ? 'hide' : 'show') + ' ' + escapeHTML(robot.name) + '" title="' + t(robot.visible ? 'hide' : 'show') + '"><svg><use href="#' + (robot.visible ? 'i-eye' : 'i-eye-off') + '"/></svg></button>' +
          '<button class="icon-button" data-remove="' + robot.id + '" aria-label="' + t('remove') + ' ' + escapeHTML(robot.name) + '" title="' + t('remove') + '"><svg><use href="#i-close"/></svg></button></div></div>';
      }).join(''));
    }
    for (const robot of state.robots) {
      text('[data-frame="' + robot.id + '"]', robot.frame === null ? '—' : String(robot.frame + 1));
      const count = issues(robot);
      const cell = $('[data-issues="' + robot.id + '"]');
      html(cell, !robot.check ? '<span class="issue-badge">—</span>' : count ? '<span class="issue-badge" data-level="warning">' + count + '</span>' :
        '<span class="issue-badge" data-level="ok"><svg aria-hidden="true"><use href="#i-check"/></svg></span>');
      cell.title = frameWarnings(robot).join('\n') || t('frame_good');
    }
  }

  // --------------------------------------------------------------- inspector
  const FRAME_METRICS = [
    { key: 'joint', label: 'c_joint' }, { key: 'floor', label: 'c_floor' }, { key: 'self', label: 'c_self' }, { key: 'height', label: 'c_height' },
  ];
  function renderInspector() {
    const robot = currentRobot();
    const status = robot ? robotState(robot) : 'idle';
    text('#selected-name', robot?.name || '—');
    text('#selected-model', robot ? (robot.mjcf || robot.robot) : t('no_selection'));
    $('#selected-model').title = robot?.mjcf || '';
    text('#selected-state', robot ? t('s_' + status) : '');
    $('#selected-state').dataset.state = status;
    $('#selected-bar').style.setProperty('--agent-color', robot?.color || 'var(--line-strong)');
    const warnings = frameWarnings(robot);
    const line = $('#status-line');
    line.dataset.level = robot?.error ? 'error' : warnings.length ? 'warning' : 'ok';
    text('#status-text', robot?.error || warnings[0] || (robot?.check ? t('frame_good') : t('no_data')));
    text('#status-more', warnings.length > 1 ? t('more_count', { count: warnings.length - 1 }) : '');
    line.disabled = warnings.length < 2;
    if (warnings.length < 2) { $('#alerts').hidden = true; line.setAttribute('aria-expanded', 'false'); }
    html('#alerts', warnings.map((warning) => '<p class="alert warning">' + escapeHTML(warning) + '</p>').join(''));
    const metrics = $('#frame-metrics');
    if (metrics.dataset.key !== language) {
      metrics.dataset.key = language;
      html(metrics, FRAME_METRICS.map((metric) => '<div class="metric" data-metric="' + metric.key + '"><dt><span>' + t(metric.label) + '</span><small></small></dt>' +
        '<canvas class="spark" aria-hidden="true"></canvas><dd><span class="metric-value"></span></dd></div>').join(''));
    }
    const c = robot?.check;
    for (const metric of FRAME_METRICS) {
      const row = $('[data-metric="' + metric.key + '"]', metrics);
      let value = '—', note = '', bad = false;
      if (c) {
        if (metric.key === 'joint') { bad = c.joints_over > 0; value = bad ? '+' + jointValue(c.joint_excess, unitOf(robot, c.worst_joint)) : '0'; note = bad ? partName(c.worst_joint) + ' · ' + t('joints_n', { count: c.joints_over }) : ''; }
        else if (metric.key === 'floor') { bad = c.floor_penetration > 0; value = bad ? cm(c.floor_penetration) : '0'; }
        else if (metric.key === 'self') { bad = c.self_pairs > 0; value = bad ? t('pairs_n', { count: c.self_pairs }) : '0'; note = bad ? cm(c.self_penetration) : ''; }
        else value = format(c.root_height, 3) + ' m';
      }
      text($('.metric-value', row), value);
      text($('dt small', row), note);
      row.dataset.bad = String(bad);
      drawTrack($('canvas', row), robot, metric.key);
    }
    // Whole clip
    const s = robot?.summary;
    const bars = $('#clip-bars');
    const rows = CHECKS.map((check) => {
      const count = s ? s[check + '_frames'] : null;
      const peak = !s ? null : check === 'joint' ? '+' + jointValue(s.max_joint_excess, unitOf(robot, s.max_joint)) : cm(check === 'floor' ? s.max_floor_penetration : s.max_self_penetration);
      return { id: check, label: '<i class="check-dot" data-check="' + check + '"></i>' + t('c_' + check) + (check === 'joint' && s?.max_joint ? ' <small>' + escapeHTML(partName(s.max_joint)) + '</small>' : ''),
        ratio: s ? count / Math.max(1, s.frames) : 0, kind: 'check-' + check,
        value: s ? t('frames_n', { count, total: s.frames }) + (count ? ' · ' + t('max_value', { value: peak }) : '') : '—' };
    });
    if (bars.dataset.key !== language) {
      bars.dataset.key = language;
      bars.innerHTML = rows.map((row) => '<div class="bar-row" data-row="' + row.id + '"><div class="bar-heading"><span></span><span class="numeric bar-value"></span></div><div class="meter"><i></i></div></div>').join('');
    }
    rows.forEach((row, index) => {
      const node = bars.children[index];
      html($('.bar-heading span', node), row.label);
      text($('.bar-value', node), row.value);
      const fill = $('.meter i', node);
      fill.style.width = (Math.min(1, Math.max(0, row.ratio)) * 100).toFixed(2) + '%';
      fill.className = row.kind;
    });
    html('#clip-facts', facts(s ? [
      ['duration', format(s.duration, 2) + ' s'], ['frames', s.frames + ' · ' + format(robot.fps, 0) + ' Hz'],
      ['height_range', format(s.min_root_height, 2) + ' – ' + format(s.max_root_height, 2) + ' m'],
    ] : []));
    renderProblems(robot);
    html('#model-facts', facts(robot ? [
      ['robot', robot.robot], ['variant', robot.variant || t('base')], ['joint_count', String(robot.joint_count)],
      ['mass', format(robot.mass, 1) + ' kg'], ['mjcf', robot.mjcf ? shortPath(robot.mjcf) : '—'],
    ] : []));
    if (robot?.mjcf) $('#model-facts dd:last-of-type').title = robot.mjcf;
    html('#runtime', facts([
      ['measured_rtf', format(state.runtime.realtime_factor, 2) + '×'],
      ['render_rate', format(state.runtime.render_hz, 1) + ' Hz'],
      ['telemetry_rate', state.runtime.update_hz + ' Hz'],
    ]));
    text('#updated-at', t('updated', { time: kit.clock(state.timestamp, language) }));
  }
  function facts(entries) {
    return entries.map(([key, value]) => '<dt>' + escapeHTML(t(key)) + '</dt><dd title="' + escapeHTML(value) + '">' + escapeHTML(value) + '</dd>').join('');
  }
  function segmentLabel(robot, segment) {
    const dt = 1 / (robot.fps || 50);
    return format(segment.start * dt, 2) + '–' + format(segment.end * dt, 2) + ' s';
  }
  function segmentPeak(robot, segment) {
    return segment.check === 'joint' ? '+' + jointValue(segment.peak, 'rad') : cm(segment.peak);
  }
  function renderProblems(robot) {
    const segments = robot?.segments || [];
    const frame = robot?.frame ?? -1;
    const shown = segments.slice(0, 8);
    html('#problem-list', !robot?.summary ? '' : !segments.length ? '<li class="empty-note">' + t('no_problems') + '</li>' :
      shown.map((segment) => '<li><button class="problem-item" data-seek="' + (segment.start / (robot.fps || 50)) + '" aria-current="' + (frame >= segment.start && frame <= segment.end) + '">' +
        '<i class="check-dot" data-check="' + segment.check + '"></i><span>' + t('c_' + segment.check) + '</span><span class="numeric">' + segmentLabel(robot, segment) + '</span>' +
        '<b class="numeric">' + segmentPeak(robot, segment) + '</b></button></li>').join('') +
      (segments.length > shown.length ? '<li class="empty-note">' + t('more_spans', { count: segments.length - shown.length }) + '</li>' : ''));
  }
  // A whole-clip sparkline of one check with the playhead.
  function drawTrack(canvas, robot, key) {
    const context = canvas.getContext?.('2d');
    if (!context) return;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    if (canvas.width !== Math.round(width * ratio)) { canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio); }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.fillStyle = cssColor('--chart-grid', '#eef0f2');
    context.fillRect(0, height - 1, width, 1);
    const timeline = robot?.timeline;
    if (!timeline || !timeline.bins) return;
    const values = timeline[key];
    const finiteValues = values.filter(Number.isFinite);
    const low = key === 'height' ? Math.min(...finiteValues) : 0;
    const high = Math.max(low + 1e-6, ...finiteValues);
    const stroke = key === 'height' ? (robot.color || cssColor('--ink-2', '#5a626c')) : color(key);
    const n = values.length;
    const x = (index) => index / Math.max(1, n - 1) * (width - 2) + 1;
    const y = (value) => height - 2 - (value - low) / (high - low) * (height - 5);
    if (key === 'height') {
      context.strokeStyle = stroke;
      context.lineWidth = 1.3 * rootScale();
      context.beginPath();
      values.forEach((value, index) => (index ? context.lineTo(x(index), y(value)) : context.moveTo(x(index), y(value))));
      context.stroke();
    } else {
      context.fillStyle = stroke;
      const w = Math.max(1, (width - 2) / n);
      values.forEach((value, index) => { if (value > 0) context.fillRect(x(index) - w / 2, y(value), w, height - 1 - y(value)); });
    }
    const head = x(binAt(timeline, robot.frame ?? 0));
    context.fillStyle = cssColor('--ink', '#1b1f24');
    context.fillRect(Math.round(head) - .5, 0, 1.5, height);
  }

  // --------------------------------------------------------------- scrubber
  // Problem marks behind the timeline slider: one thin row per check, union over the visible robots.
  function drawMarks() {
    if (!marksChart || !state) return;
    const { context, width, height } = marksChart;
    context.clearRect(0, 0, width, height);
    const duration = state.clip.duration;
    if (!width || !(duration > 0)) return;
    const row = Math.max(2, height / 3 - 1);
    CHECKS.forEach((check, index) => {
      context.fillStyle = color(check);
      for (const robot of state.robots) {
        if (!robot.visible || !robot.segments?.length) continue;
        const dt = 1 / (robot.fps || 50);
        for (const segment of robot.segments) {
          if (segment.check !== check) continue;
          const x0 = segment.start * dt / duration * width, x1 = (segment.end + 1) * dt / duration * width;
          context.fillRect(x0, index * (row + 1), Math.max(1.5, x1 - x0), row);
        }
      }
    });
  }
  function scrubTo(value, final) {
    clearTimeout(seekTimer);
    if (final) { seek(value); return; }
    seekTimer = setTimeout(() => seek(value), 60);
  }

  // ------------------------------------------------------------------ drawer
  function renderDetails() {
    const tab = $('[data-tab][aria-selected="true"]')?.dataset.tab;
    $('#timeline-legend').hidden = tab !== 'timeline' || !panels.drawer;
    if (!panels.drawer) return;
    const robot = currentRobot();
    if (tab === 'timeline') drawTimeline();
    else if (tab === 'joints') {
      html('#joints-head', '<tr>' + ['joint', 'position', 'range', 'lower', 'upper', 'margin', 'velocity'].map((key) => '<th scope="col">' + t(key) + '</th>').join('') + '</tr>');
      const query = $('#joint-search').value.toLocaleLowerCase();
      const joints = (robot?.joints || []).filter((joint) => (!onlyOver || joint.excess > 0) &&
        (joint.name.toLocaleLowerCase().includes(query) || partName(joint.name).includes(query)));
      html('#joints-body', joints.length ? joints.map((joint) => {
        const span = joint.upper - joint.lower;
        const bounded = Number.isFinite(span) && span > 0;
        const where = bounded ? Math.min(1, Math.max(0, (joint.position - joint.lower) / span)) : .5;
        const margin = bounded ? Math.min(joint.position - joint.lower, joint.upper - joint.position) : null;
        const over = joint.excess > 0;
        return '<tr' + (over ? ' class="over"' : '') + '><td title="' + escapeHTML(joint.name) + '">' + escapeHTML(partName(joint.name)) + '</td>' +
          '<td>' + jointValue(joint.position, joint.unit) + '</td>' +
          '<td><span class="range-cell' + (over ? ' over' : '') + '" aria-hidden="true"><i style="left:' + (where * 100).toFixed(1) + '%"></i></span></td>' +
          '<td>' + (bounded ? jointValue(joint.lower, joint.unit) : '—') + '</td><td>' + (bounded ? jointValue(joint.upper, joint.unit) : '—') + '</td>' +
          '<td class="' + (over ? 'warning' : '') + '">' + (over ? t('outside', { value: jointValue(joint.excess, joint.unit) }) : margin === null ? '—' : jointValue(margin, joint.unit)) + '</td>' +
          '<td>' + (joint.unit === 'm' ? format(joint.velocity, 2, 100) + ' cm/s' : format(joint.velocity, 1, 180 / Math.PI) + '°/s') + '</td></tr>';
      }).join('') : '<tr><td colspan="7" class="empty-note">' + t(!robot ? 'no_selection' : onlyOver && !query ? 'none_over' : 'no_joints') + '</td></tr>');
    } else if (tab === 'segments') {
      html('#segments-head', '<tr>' + ['robot', 'check', 'start', 'end', 'frames', 'peak', ''].map((key) => '<th scope="col">' + (key ? t(key) : '') + '</th>').join('') + '</tr>');
      const rows = state.robots.flatMap((item) => (item.segments || []).map((segment) => ({ robot: item, segment })))
        .sort((a, b) => a.segment.start / (a.robot.fps || 50) - b.segment.start / (b.robot.fps || 50));
      html('#segments-body', rows.length ? rows.map(({ robot: item, segment }) => {
        const dt = 1 / (item.fps || 50);
        return '<tr><td><span class="robot-cell"><i style="background:' + item.color + '"></i>' + escapeHTML(item.name) + '</span></td>' +
          '<td><span class="check-cell"><i class="check-dot" data-check="' + segment.check + '"></i>' + t('c_' + segment.check) + '</span></td>' +
          '<td>' + format(segment.start * dt, 2) + '</td><td>' + format(segment.end * dt, 2) + '</td><td>' + (segment.end - segment.start + 1) + '</td>' +
          '<td>' + segmentPeak(item, segment) + '</td><td><button class="quiet small" data-seek="' + segment.start * dt + '"><svg aria-hidden="true"><use href="#i-jump"/></svg>' + t('jump') + '</button></td></tr>';
      }).join('') : '<tr><td colspan="7" class="empty-note">' + t('no_problems') + '</td></tr>');
    } else if (tab === 'events') {
      const events = state.events || [];
      html('#events', events.length ? [...events].reverse().map((event) => '<li class="' + (event.kind === 'warning' || event.kind === 'error' ? 'event-warning' : '') + '">' +
        (event.timestamp ? '<time>' + kit.clock(event.timestamp, language) + '</time>' : '') + escapeHTML(event.message) + '</li>').join('') : '<li>' + t('no_events') + '</li>');
    }
  }
  // One lane per robot with a row per check over the whole clip; the playhead follows the clip time.
  function timelineLayout() {
    const { width, height } = timelineChart;
    const k = rootScale();
    const robots = state.robots.filter((robot) => robot.timeline?.bins);
    const padding = { left: 132 * k, right: 16 * k, top: 8 * k, bottom: 24 * k };
    const laneGap = 8 * k;
    const lane = robots.length ? Math.min(84 * k, (height - padding.top - padding.bottom - laneGap * (robots.length - 1)) / robots.length) : 0;
    return { robots, padding, lane, laneGap, k, plotWidth: width - padding.left - padding.right };
  }
  function drawTimeline() {
    if (!timelineChart || !state) return;
    const { context, width, height, pointer } = timelineChart;
    context.clearRect(0, 0, width, height);
    const { robots, padding, lane, laneGap, k, plotWidth } = timelineLayout();
    const duration = state.clip.duration;
    const ink3 = cssColor('--ink-3', '#8b939c'), grid = cssColor('--chart-grid', '#eef0f2'), ink = cssColor('--ink', '#1b1f24');
    context.font = Math.round(11 * k) + 'px Barlow, sans-serif';
    if (!robots.length || !(duration > 0) || plotWidth <= 0) {
      context.fillStyle = ink3;
      context.textAlign = 'center';
      context.fillText(t('no_data'), width / 2, height / 2);
      timelineChart.tip.hidden = true;
      return;
    }
    const x = (time) => padding.left + time / duration * plotWidth;
    const step = niceStep(duration, Math.max(2, Math.floor(plotWidth / (90 * k))));
    const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    context.textAlign = 'center';
    for (let time = 0; time <= duration + 1e-9; time += step) {
      const px = Math.round(x(time)) + .5;
      context.fillStyle = grid;
      context.fillRect(px, padding.top, 1, height - padding.top - padding.bottom);
      context.fillStyle = ink3;
      context.fillText(format(time, digits) + ' s', px, height - 6 * k);
    }
    const rowHeight = (lane - 6 * k) / 3;
    robots.forEach((robot, index) => {
      const top = padding.top + index * (lane + laneGap);
      context.fillStyle = robot.color;
      context.fillRect(12 * k, top + 4 * k, 3 * k, lane - 8 * k);
      context.fillStyle = robot.visible ? ink : ink3;
      context.textAlign = 'left';
      context.font = '600 ' + Math.round(12 * k) + 'px Barlow, sans-serif';
      const name = robot.name.length > 16 ? robot.name.slice(0, 15) + '…' : robot.name;
      context.fillText(name, 22 * k, top + lane / 2 - 2 * k);
      context.font = Math.round(11 * k) + 'px Barlow, sans-serif';
      context.fillStyle = ink3;
      context.fillText(robot.variant || t('base'), 22 * k, top + lane / 2 + 12 * k);
      const timeline = robot.timeline;
      const dt = 1 / (robot.fps || 50);
      CHECKS.forEach((check, row) => {
        const y0 = top + 3 * k + row * rowHeight;
        context.fillStyle = grid;
        context.fillRect(padding.left, y0 + rowHeight - 1, plotWidth, 1);
        const values = timeline[check];
        const peak = Math.max(1e-9, ...values);
        context.fillStyle = color(check);
        context.globalAlpha = robot.visible ? 1 : .35;
        for (let bin = 0; bin < timeline.bins; bin++) {
          const value = values[bin];
          if (!(value > 0)) continue;
          const startFrame = timeline.start[bin], endFrame = bin + 1 < timeline.bins ? timeline.start[bin + 1] : timeline.frames;
          const x0 = x(startFrame * dt), x1 = x(endFrame * dt);
          const h = Math.max(2 * k, (rowHeight - 3 * k) * (.35 + .65 * value / peak));
          context.fillRect(x0, y0 + rowHeight - 1 - h, Math.max(1, x1 - x0), h);
        }
        context.globalAlpha = 1;
      });
    });
    const head = Math.round(x(state.clip.time)) + .5;
    context.fillStyle = ink;
    context.fillRect(head - .75, padding.top - 2, 1.5, height - padding.top - padding.bottom + 2);
    context.beginPath(); context.arc(head, padding.top - 1, 3 * k, 0, Math.PI * 2); context.fill();
    // hover: time and every robot's checks there
    const tip = timelineChart.tip;
    if (pointer === null || pointer < padding.left || pointer > width - padding.right) { tip.hidden = true; return; }
    const time = (pointer - padding.left) / plotWidth * duration;
    context.strokeStyle = ink3;
    context.setLineDash([3, 3]);
    context.lineWidth = 1;
    context.beginPath(); context.moveTo(pointer + .5, padding.top); context.lineTo(pointer + .5, height - padding.bottom); context.stroke();
    context.setLineDash([]);
    html(tip, '<div class="tip-time">' + format(time, 2) + ' s</div>' + robots.map((robot) => {
      const bin = binAt(robot.timeline, Math.round(time * (robot.fps || 50)));
      const values = CHECKS.map((check) => robot.timeline[check][bin]);
      const label = [values[0] > 0 ? '+' + jointValue(values[0], 'rad') : '', values[1] > 0 ? cm(values[1]) : '', values[2] > 0 ? t('pairs_n', { count: values[2] }) : ''].filter(Boolean).join(' · ') || '✓';
      return '<div class="tip-row"><i style="background:' + robot.color + '"></i><span>' + escapeHTML(robot.name) + '</span><b>' + escapeHTML(label) + '</b></div>';
    }).join(''));
    tip.hidden = false;
    const tipWidth = tip.offsetWidth || 200;
    const left = pointer + 14 * k + tipWidth > width ? pointer - 14 * k - tipWidth : pointer + 14 * k;
    tip.style.transform = 'translate(' + Math.max(4, left) + 'px, ' + (padding.top + 6 * k) + 'px)';
  }
  function timelineTime(event) {
    const { padding, plotWidth } = timelineLayout();
    if (plotWidth <= 0 || event.offsetX < padding.left - 4) return null;
    return Math.min(1, Math.max(0, (event.offsetX - padding.left) / plotWidth)) * state.clip.duration;
  }

  // ------------------------------------------------------------- interaction
  function switchDetail(tab) {
    $$('[data-tab]').forEach((button) => {
      const active = button.dataset.tab === tab;
      button.setAttribute('aria-selected', String(active));
      button.tabIndex = active ? 0 : -1;
      $('#detail-' + button.dataset.tab).hidden = !active;
    });
    $('.joint-tools').hidden = tab !== 'joints' || !panels.drawer;
    const url = new URL(location.href);
    url.searchParams.set('detail', tab);
    history.replaceState(null, '', url);
    if (state) renderDetails();
  }
  function shortcut(event) {
    if (kit.ignoreShortcut(event)) return;
    if (event.key === '?') { event.preventDefault(); $('#help-dialog').showModal(); return; }
    if (event.key === '/') { event.preventDefault(); if (!panels.library) layout.toggle('library'); library.focusSearch(); return; }
    if (!ready()) return;
    if (event.key === 'n' || event.key === 'N') { event.preventDefault(); event.stopPropagation(); jumpProblem(event.key === 'n' ? 1 : -1); return; }
    const commands = { ' ': 'play', '[': 'prev', ']': 'next', ',': 'back', '.': 'step', r: 'restart', '-': 'slower', '=': 'faster', '+': 'faster', f: 'follow', v: 'camera', l: 'layout', c: 'onend' };
    const name = commands[event.key.toLowerCase()];
    if (name) {
      event.preventDefault();
      event.stopPropagation();
      command({ command: name });
    }
  }

  document.addEventListener('click', async (event) => {
    $$('details.popover[open]').forEach((popover) => { if (!popover.contains(event.target)) popover.open = false; });
    dropdowns.closeOutside(event.target);
    const button = event.target.closest('button');
    if (!button || button.disabled || button.closest('#clip-list .clip-item, #clip-list .group-head')) return;
    const data = button.dataset;
    if (layout.click(button) || importer.click(button)) return;
    if (data.language) {
      language = data.language;
      storage.set('language', language);
      applyLanguage();
    } else if (data.command) {
      await command({ command: data.command }, button);
    } else if (data.problem) {
      await jumpProblem(Number(data.problem));
    } else if (data.seek !== undefined) {
      await seek(Number(data.seek));
    } else if (data.closeDialog) {
      $('#' + data.closeDialog).close();
    } else if (data.selectRobot) {
      selectRobot(data.selectRobot);
    } else if (data.visibility) {
      const robot = state.robots.find((item) => item.id === data.visibility);
      if (robot) await command({ command: 'visibility', robot: robot.id, visible: !robot.visible }, button);
    } else if (data.remove) {
      pendingRemoval = data.remove;
      text('#remove-name', state.robots.find((robot) => robot.id === pendingRemoval)?.name || '');
      $('#remove-dialog').showModal();
    } else if (data.tab) {
      if (!panels.drawer) layout.toggle('drawer');
      switchDetail(data.tab);
    } else if (button.id === 'status-line') {
      const open = $('#alerts').hidden;
      $('#alerts').hidden = !open;
      button.setAttribute('aria-expanded', String(open));
    } else if (button.id === 'joint-sort') {
      onlyOver = !onlyOver;
      button.setAttribute('aria-pressed', String(onlyOver));
      text(button, t(onlyOver ? 'all_joints' : 'only_over'));
      renderDetails();
    }
  });
  $('#joint-search').addEventListener('input', () => state && renderDetails());
  for (const [id, setting] of [['speed', 'speed'], ['follow', 'follow'], ['layout', 'layout'], ['on-end', 'on_end'], ['fps', 'fps']]) {
    $('#' + id).addEventListener('change', (event) => {
      const target = event.target;
      const value = target.type === 'checkbox' ? target.checked : setting === 'speed' ? Number(target.value) :
        setting === 'fps' ? (target.value ? Number(target.value) : null) : target.value;
      command({ command: 'settings', [setting]: value }, target);
    });
  }
  const scrub = $('#scrub');
  scrub.addEventListener('input', () => {
    if (!scrubbing && state && !state.playback.paused) command({ command: 'pause' });
    scrubbing = true;
    scrub.style.setProperty('--fill', (Number(scrub.value) / Math.max(.001, Number(scrub.max)) * 100).toFixed(2) + '%');
    scrubTo(Number(scrub.value), false);
  });
  scrub.addEventListener('change', () => { scrubTo(Number(scrub.value), true); scrubbing = false; });
  $('#confirm-remove').addEventListener('click', async (event) => {
    const result = await command({ command: 'remove', robot: pendingRemoval }, event.target);
    if (result) $('#remove-dialog').close();
  });
  $('#help-open').addEventListener('click', () => $('#help-dialog').showModal());
  $('#export').addEventListener('click', async (event) => {
    event.currentTarget.disabled = true;
    try {
      kit.download('motion-replay-' + (state.clip.name || 'session').replace(/[^a-z0-9_-]/gi, '_') + '.json', await request('/api/report'));
    } catch (error) { notify(error.message, 'error'); }
    finally { updateControls(); }
  });
  $('.detail-tabs').addEventListener('keydown', (event) => {
    const tabs = $$('[data-tab]');
    const index = tabs.indexOf(document.activeElement);
    if (index < 0 || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
    switchDetail(tabs[next].dataset.tab);
    tabs[next].focus();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') dropdowns.closeAll();
    shortcut(event);
  });
  $('#scene').addEventListener('load', () => {
    try { $('#scene').contentDocument.addEventListener('keydown', shortcut, true); } catch {}
  });
  const timelineCanvas = $('#timeline-chart');
  timelineChart = kit.attachCanvas(timelineCanvas, () => state && renderDetails(), $('.chart-tip', timelineCanvas.parentElement));
  marksChart = kit.attachCanvas($('#scrub-marks'), drawMarks);
  // Click or drag on the timeline seeks.
  let dragging = false;
  timelineCanvas.addEventListener('pointerdown', (event) => {
    if (!ready()) return;
    const time = timelineTime(event);
    if (time === null) return;
    dragging = true;
    timelineCanvas.setPointerCapture?.(event.pointerId);
    if (!state.playback.paused) command({ command: 'pause' });
    scrubTo(time, false);
  });
  timelineCanvas.addEventListener('pointermove', (event) => { if (dragging) { const time = timelineTime(event); if (time !== null) scrubTo(time, false); } });
  timelineCanvas.addEventListener('pointerup', (event) => { if (dragging) { dragging = false; const time = timelineTime(event); if (time !== null) scrubTo(time, true); } });

  dropdowns.enhance($('#source'));
  dropdowns.enhance($('#layout'));
  dropdowns.enhance($('#on-end'));
  dropdowns.enhance($('#fps'));
  dropdowns.enhance($('#speed'), 'up');
  applyLanguage();
  const detail = new URLSearchParams(location.search).get('detail');
  switchDetail(['timeline', 'joints', 'segments', 'events'].includes(detail) ? detail : 'timeline');
  live.connect();
})();
