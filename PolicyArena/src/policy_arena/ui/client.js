/* Policy Arena diagnostic dashboard. All measurements come from /api/live.
   Layout: clip library | scene + drawer | inspector, every panel collapsible.
   Displayed values are kept steady: fixed rows, ~1 s smoothing, sticky chart axes.
   Page-independent parts (dropdowns, panels, live socket, clip library, add dialogs, file browser,
   chart helpers) come from the shared ArenaKit (core/ui/static/kit.js). */
(function () {
  'use strict';
  const kit = window.ArenaKit;
  const { $, $$, escapeHTML, text, html, notify, request, drawSpark, rootScale, niceStep, stickyRange } = kit;
  const translations = {  // shared strings come from ArenaKit.translations
    export: ['导出诊断', 'Export report'],
    help: ['键盘与相机', 'Keyboard and camera'],
    add_policy: ['添加策略', 'Add policy'],
    agents: ['策略', 'Policies'], reward_short: ['奖励', 'Reward'], error_short: ['误差 cm', 'Error cm'],
    remove: ['移除策略', 'Remove agent'],
    remove_note: ['移除后，可以通过策略路径重新添加。', 'You can add this policy again using its path.'],
    ghost: ['参考鬼影', 'Ghost'],
    reset_on_fall: ['跌倒即结束本次运行', 'End the run on a fall'],
    step: ['单步', 'Step'],
    empty_title: ['准备一次对比', 'Set up a comparison'], step_motions: ['参考动作', 'Reference motions'], step_policy: ['策略', 'Policies'],
    step_motions_hint: ['.npz、.pkl、.csv 文件或整个目录', '.npz, .pkl or .csv files, or a whole folder'],
    step_policy_hint: ['.onnx、.pt 或 policy.yaml，可添加多个并排对比', '.onnx, .pt or policy.yaml. Add several to compare them'],
    step_motions_done: ['{name}，{count} 个片段', '{name}, {count} clips'], step_policy_done: ['已添加 {count} 个', '{count} added'],
    tracking: ['跟踪中', 'Tracking'], fell: ['本次曾跌倒', 'Fall recorded'], done: ['已结束', 'Finished'], idle: ['待动作', 'Awaiting motion'],
    error: ['运行异常', 'Runtime error'],
    overview: ['概况', 'Overview'], stability: ['距跌倒阈值', 'Distance to fall threshold'],
    stability_note: ['70% 起提示接近阈值，超过 100% 表示本步达到跌倒条件。', 'Warnings start at 70%. Above 100% meets the fall condition.'],
    reward_terms: ['奖励分解', 'Reward terms'], body_errors: ['身体误差', 'Body errors'], runtime_params: ['运行参数', 'Runtime'],
    m_reward: ['跟踪奖励', 'Reward'], m_error: ['身体误差', 'Body error'], m_return: ['归一化回报', 'Return'],
    m_inference: ['推理耗时 p95', 'Inference p95'], m_load: ['最大关节负载', 'Peak load'],
    m_reward_note: ['最近 1 秒平均，占每步最大奖励的比例', 'Mean over the last 1 s, as a fraction of the per-step maximum'],
    m_error_note: ['最近 1 秒平均，已对齐锚点平移与航向', 'Mean over the last 1 s, aligned to anchor XY and heading'],
    m_return_note: ['按整段动作长度归一化', 'Normalized over the full clip'],
    m_inference_note: ['曲线纵轴上限为控制周期 {budget} ms', 'Plot ceiling is the {budget} ms control period'],
    m_load_note: ['关节力矩 / 已定义的力矩上限', 'Joint torque / defined effort limit'],
    mean_body: ['累计平均误差', 'Mean error so far'], first_fall: ['首次跌倒', 'First fall'], saturated: ['达到 95% 上限的关节', 'Joints at 95% of limit'],
    good: ['本步无诊断提示', 'No warnings on this step'], no_data: ['等待控制步数据', 'Waiting for control-step data'],
    more_count: ['+{count}', '+{count}'],
    fall_threshold: ['本步已超过跌倒阈值', 'This step exceeds a fall threshold'],
    fall_margin: ['当前偏差接近跌倒阈值', 'Deviation is approaching a fall threshold'],
    effort_limit: ['{count} 个关节接近力矩上限', '{count} joints are near their effort limits'],
    joint_limit: ['{count} 个关节超出软限位', '{count} joints exceed their soft limits'],
    inference_budget: ['推理耗时 p95 超出控制周期', 'Inference p95 exceeds the control period'],
    action_clipped: ['策略输出发生动作裁剪', 'Policy outputs are being clipped'],
    reference_below_ground: ['参考动作整体低于地面约 {depth} cm，可能不是为该机器人重定向的动作{robot}',
    'The reference sits ~{depth} cm below the floor; the clip may not be retargeted to this robot{robot}'],
    height: ['根部高度偏差', 'Root height deviation'], tilt: ['重力投影偏差', 'Projected-gravity deviation'],
    smoothed_note: ['约 1 秒平滑', 'Smoothed over ~1 s'],
    anchor_pos: ['锚点位置', 'Anchor position'], anchor_ori: ['锚点姿态', 'Anchor orientation'],
    body_pos: ['身体位置', 'Body position'], body_ori: ['身体姿态', 'Body orientation'],
    body_lin_vel: ['身体线速度', 'Body linear velocity'], body_ang_vel: ['身体角速度', 'Body angular velocity'],
    action_rate: ['动作变化惩罚', 'Action-change penalty'], joint_limit_penalty: ['关节越界惩罚', 'Joint-limit penalty'],
    instantaneous: ['当前总奖励', 'Instantaneous total reward'],
    control_rate: ['控制频率', 'Control rate'], physics_rate: ['物理步长 / 降采样', 'Physics step / decimation'],
    measured_rtf: ['实际仿真倍率', 'Actual simulation rate'], render_rate: ['场景更新频率', 'Scene update rate'], telemetry_rate: ['诊断刷新频率', 'Telemetry rate'],
    step_p95: ['控制步耗时 p95', 'Control-step p95'], contacts: ['环境接触 / 自接触', 'Environment / self contacts'],
    force: ['环境法向力合计', 'Environment normal force'], action_delta: ['动作变化 RMS', 'Action-change RMS'],
    clipped: ['动作裁剪比例', 'Clipped actions'], observation: ['观测维度', 'Observation sizes'],
    charts: ['曲线', 'Charts'], reward_history: ['跟踪奖励', 'Tracking reward'], error_history: ['身体误差', 'Body error'],
    aligned_error: ['已对齐锚点水平位置与航向', 'Aligned to anchor XY and heading'],
    joint_diagnostics: ['关节', 'Joints'], episodes: ['运行记录', 'Run history'],
    joint_search: ['筛选关节', 'Filter joints'], sort_error: ['按误差排序', 'Sort by error'], sort_default: ['恢复默认顺序', 'Default order'],
    actual: ['实际位置', 'Actual'], target: ['参考位置', 'Reference'], policy_target: ['策略目标', 'Policy target'],
    joint_error: ['跟踪误差', 'Error'], velocity: ['速度', 'Velocity'], torque: ['执行器输出', 'Effort'],
    load_label: ['负载', 'Load'], soft_limit: ['软限位', 'Soft limit'], within: ['', ''],
    outside: ['越界 {value}', '{value} outside'], no_joints: ['没有匹配的关节', 'No matching joints'],
    policy: ['策略', 'Policy'], outcome: ['结束原因', 'Outcome'], run: ['运行', 'Run'], fall_time: ['首次跌倒 s', 'First fall s'],
    mean_reward: ['平均奖励', 'Mean reward'], normalized_return: ['归一化回报', 'Normalized return'],
    completed: ['完整结束', 'Completed'], restarted: ['手动重置', 'Restarted'], clip_changed: ['切换片段', 'Clip changed'], removed: ['已移除', 'Removed'],
    no_episodes: ['运行结束、切换或重置后，结果会保留在这里。', 'Results appear here after a run ends, changes or restarts.'],
    policy_hint: ['.onnx、.pt、policy.yaml，或包含它们的目录', '.onnx, .pt, policy.yaml, or a folder containing them'],
    override: ['换用机器人或变体（可选）', 'Robot or variant override (optional)'],
    override_hint: ['例如 :heavy 换成同一机器人的物理变体，或 机器人路径:变体', 'For example :heavy for a physics variant of the same robot, or robot-path:variant'],
    browse_policy: ['选择策略', 'Choose a policy'],
  };
  const storage = kit.storage('policy-arena-');
  let language = storage.get('language') || 'zh';
  let state = null;
  let selected = new URLSearchParams(location.search).get('agent');
  let rosterKey = '';
  let metricsKey = '';
  let pendingRemoval = null;
  let jointOrder = null;
  const charts = new Map();
  const smoothed = new Map();
  const buffers = new Map();

  kit.installChrome();
  const translate = kit.translator(translations, () => language);
  const format = (value, digits = 2, factor = 1) => kit.formatNumber(value, digits, factor, language);
  const partName = (name) => kit.partName(name, language);
  const dropdowns = kit.Dropdowns();
  // Only the overview and fall thresholds start open; the rest is one click away.
  const layout = kit.Panels({ store: storage, t: translate, foldKey: 'folded-v2', foldDefaults: ['terms', 'bodies', 'runtime'], changed: panelChanged });
  const panels = layout.open;
  const live = kit.Live('/api/live', { schema: 2, message: receive, change: connectionStatus });
  const library = kit.ClipLibrary({
    t: translate, language: () => language,
    select: (clip) => command({ command: 'select', source: state.clip.source_index, clip }),
    selectSource: (source, trigger) => command({ command: 'select', source }, trigger),
  });
  const importer = kit.Importer({
    t: translate, store: storage, nativePicker: () => !!state?.config?.native_picker,
    async submit(kind, reference, trigger) {
      const payload = { command: 'import', kind, reference };
      if (kind === 'policy') payload.robot = $('#policy-robot').value.trim();
      const result = await command(payload, trigger);
      if (result?.agent) { selected = result.agent; metricsKey = ''; rosterKey = ''; }
      return result;
    },
  });

  function currentAgent() { return state?.agents.find((agent) => agent.id === selected) || null; }
  // Exponential smoothing (~1 s at the 4 Hz telemetry rate); the first sample is shown as is.
  function smooth(key, value, alpha = .35) {
    if (!Number.isFinite(value)) { smoothed.delete(key); return value; }
    const previous = smoothed.get(key);
    const next = Number.isFinite(previous) ? previous + alpha * (value - previous) : value;
    smoothed.set(key, next);
    return next;
  }
  function recentMean(agent, key, window = 1) {
    const times = agent.history?.time || [];
    const values = agent.history?.[key] || [];
    if (!times.length) return null;
    const end = times.at(-1);
    const recent = values.filter((value, index) => times[index] >= end - window && Number.isFinite(value));
    return recent.length ? recent.reduce((sum, value) => sum + value, 0) / recent.length : null;
  }

  // --------------------------------------------------------- language etc.
  function applyLanguage() {
    kit.applyI18n(translate, language);
    for (const [selector, key] of [['#progress', 'clip'], ['#joint-search', 'joint_search'],
      ['[data-command="restart"]', 'restart'], ['[data-command="step"]', 'step']]) {
      $(selector).setAttribute('aria-label', translate(key));
    }
    $('#clip-search').placeholder = translate('find_clip') + '…';
    $('#joint-search').placeholder = translate('joint_search') + '…';
    $('#file-filter').placeholder = translate('filter') + '…';
    $('#reward-chart').setAttribute('aria-label', translate('reward_history'));
    $('#error-chart').setAttribute('aria-label', translate('error_history') + ' (cm)');
    html('#shortcuts', kit.shortcutList(translate, [['Space', 'play_pause'], ['[ / ]', 'switch_clip'], ['R', 'restart'], ['.', 'step'], ['− / =', 'speed'],
      ['G', 'ghost'], ['F', 'follow'], ['V', 'reset_view'], ['L', 'layout'], ['C', 'on_end'], ['/', 'find_clip'], ['?', 'help_key']]));
    rosterKey = '';
    metricsKey = '';
    library.reset();
    layout.apply();
    renderJointSort();
    if (state) render();
    dropdowns.sync();
    connectionStatus();
  }
  function panelChanged(name) {
    if (name === 'drawer') switchDetail($('[data-tab][aria-selected="true"]').dataset.tab);
    if (name.startsWith('fold:')) { if (state) render(); return; }
    window.requestAnimationFrame?.(redrawCharts);
  }
  async function command(payload, trigger) {
    if (controlsUnavailable()) { notify(translate('network_error'), 'error'); return null; }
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
  function connectionStatus() {
    kit.showConnection(translate, live.status(state?.runtime.busy));
    updateControls();
  }
  function resetRun(agentId) {
    buffers.delete(agentId);
    for (const key of [...smoothed.keys()]) if (key.startsWith(agentId + ':')) smoothed.delete(key);
    charts.forEach((chart) => { chart.range = null; });
  }
  function sample(incoming) {
    // Client-side history for metrics the server only reports as a current value.
    // A new run (another clip, a restart or loop) starts the overview plots afresh.
    const now = incoming.timestamp;
    const clip = incoming.clip;
    for (const agent of incoming.agents) {
      const run = clip.source_index + '|' + clip.name + '|' + (agent.episode ?? '');
      const previous = buffers.get(agent.id);
      if (previous && (previous.run !== run || clip.time + 1e-6 < previous.clipTime)) resetRun(agent.id);
      const buffer = buffers.get(agent.id) || { time: [], return: [], inference: [], load: [], run };
      buffer.run = run;
      buffer.clipTime = clip.time;
      buffer.time.push(now);
      buffer.return.push(agent.scores.return);
      buffer.inference.push(agent.inference.p95);
      buffer.load.push(agent.max_load);
      while (buffer.time.length && buffer.time[0] < now - 20) for (const series of [buffer.time, buffer.return, buffer.inference, buffer.load]) series.shift();
      buffers.set(agent.id, buffer);
    }
    for (const id of buffers.keys()) if (!incoming.agents.some((agent) => agent.id === id)) buffers.delete(id);
  }
  function receive(incoming, fresh) {
    if (!state && !storage.get('language')) { language = incoming.config?.lang || 'zh'; applyLanguage(); }
    if (fresh) sample(incoming);
    state = incoming;
    if (!state.agents.some((agent) => agent.id === selected)) selected = state.agents[0]?.id || null;
    render();
  }
  function selectAgent(id) {
    selected = id;
    const url = new URL(location.href);
    if (id) url.searchParams.set('agent', id);
    else url.searchParams.delete('agent');
    history.replaceState(null, '', url);
    rosterKey = '';
    metricsKey = '';
    render();
  }

  // --------------------------------------------------------------- roster
  function renderRoster() {
    const key = JSON.stringify([language, selected, state.agents.map((agent) => [agent.id, agent.name, agent.visible, agent.state, agent.kind])]);
    if (key !== rosterKey) {
      rosterKey = key;
      html('#roster', state.agents.map((agent) =>
        '<div class="agent-row' + (agent.id === selected ? ' selected' : '') + (!agent.visible ? ' off' : '') + '" style="--agent-color:' + agent.color + '" data-agent="' + agent.id + '">' +
        '<button class="agent-select" data-select-agent="' + agent.id + '" aria-pressed="' + (agent.id === selected) + '">' +
        '<span class="agent-title"><strong title="' + escapeHTML(agent.name) + '">' + escapeHTML(agent.name) + '</strong>' +
        '<small><span>' + escapeHTML(agent.kind) + '</span><span class="state-tag" data-state="' + agent.state + '">' + translate(agent.state) + '</span></small></span>' +
        '<span class="agent-figure numeric" data-reward="' + agent.id + '"></span><span class="agent-figure numeric" data-error="' + agent.id + '"></span></button>' +
        '<div class="agent-actions"><button class="icon-button" data-visibility="' + agent.id + '" aria-pressed="' + !agent.visible + '" aria-label="' + translate(agent.visible ? 'hide' : 'show') + ' ' + escapeHTML(agent.name) + '" title="' + translate(agent.visible ? 'hide' : 'show') + '"><svg><use href="#' + (agent.visible ? 'i-eye' : 'i-eye-off') + '"/></svg></button>' +
        '<button class="icon-button" data-remove="' + agent.id + '" aria-label="' + translate('remove') + ' ' + escapeHTML(agent.name) + '" title="' + translate('remove') + '"><svg><use href="#i-close"/></svg></button></div></div>'
      ).join(''));
    }
    for (const agent of state.agents) {
      text('[data-reward="' + agent.id + '"]', format(agent.scores.recent, 3));
      text('[data-error="' + agent.id + '"]', format(recentMean(agent, 'body_error') ?? agent.errors.body_pos_err, 1, 100));
    }
  }

  // ------------------------------------------------------------ inspector
  const METRICS = [
    { key: 'reward', label: 'm_reward', note: 'm_reward_note', unit: '', digits: 3, scale: 1 },
    { key: 'error', label: 'm_error', note: 'm_error_note', unit: 'cm', digits: 2, scale: 100 },
    { key: 'return', label: 'm_return', note: 'm_return_note', unit: '', digits: 3, scale: 1 },
    { key: 'inference', label: 'm_inference', note: 'm_inference_note', unit: 'ms', digits: 2, scale: 1 },
    { key: 'load', label: 'm_load', note: 'm_load_note', unit: '%', digits: 0, scale: 100 },
  ];
  function metricSeries(agent, key) {
    const buffer = buffers.get(agent.id) || { time: [], return: [], inference: [], load: [] };
    if (key === 'reward') return { x: agent.history.time || [], y: agent.history.reward || [], low: 0, high: 1 };
    if (key === 'error') {
      const y = agent.history.body_error || [];
      const peak = Math.max(.1, ...y.filter(Number.isFinite));
      const high = smooth(agent.id + ':spark-error', Math.ceil(peak * 20) / 20, .2);
      return { x: agent.history.time || [], y, low: 0, high: Math.max(high, peak) };
    }
    if (key === 'return') return { x: buffer.time, y: buffer.return, low: Math.min(0, ...buffer.return.filter(Number.isFinite)), high: Math.max(1, ...buffer.return.filter(Number.isFinite)) };
    if (key === 'inference') return { x: buffer.time, y: buffer.inference, low: 0, high: Math.max(agent.control_dt * 1000, ...buffer.inference.filter(Number.isFinite)) };
    return { x: buffer.time, y: buffer.load, low: 0, high: 1 };
  }
  function metricValue(agent, key) {
    if (key === 'reward') return agent.scores.recent;
    if (key === 'error') return recentMean(agent, 'body_error') ?? agent.errors.body_pos_err;
    if (key === 'return') return agent.scores.return;
    if (key === 'inference') return agent.inference.p95;
    return agent.max_load;
  }
  function meter(ratio, kind = '') {
    const fraction = ratio === null || ratio === undefined || !Number.isFinite(ratio) ? 0 : Math.min(1, Math.max(0, ratio));
    return '<div class="meter"><i class="' + kind + '" style="width:' + (fraction * 100).toFixed(2) + '%"></i></div>';
  }
  // Bar rows are built once and then only their text and width change, so nothing reflows.
  function bars(container, rows) {
    const element = $(container);
    const key = rows.map((row) => row.id).join('|') + language;
    if (element.dataset.key !== key) {
      element.dataset.key = key;
      element.innerHTML = rows.map((row) => '<div class="bar-row" data-row="' + escapeHTML(row.id) + '"><div class="bar-heading"><span title="' + escapeHTML(row.title || row.label) + '">' + row.label + '</span><span class="numeric bar-value"></span></div>' + meter(0) + '</div>').join('');
    }
    rows.forEach((row, index) => {
      const node = element.children[index];
      text($('.bar-value', node), row.value);
      const fill = $('.meter i', node);
      fill.style.width = (Math.min(1, Math.max(0, Number.isFinite(row.ratio) ? row.ratio : 0)) * 100).toFixed(2) + '%';
      fill.className = row.kind || '';
    });
  }
  function renderInspector() {
    const agent = currentAgent();
    text('#selected-name', agent?.name || '—');
    text('#selected-model', agent ? agent.robot + ' / ' + agent.kind : translate('no_data'));
    text('#selected-state', agent ? translate(agent.state) : '');
    $('#selected-state').dataset.state = agent?.state || 'idle';
    $('#selected-bar').style.setProperty('--agent-color', agent?.color || 'var(--line-strong)');
    if (!agent) {
      ['#alerts', '#key-metrics', '#metric-facts', '#stability', '#selected-runtime', '#reward-terms', '#penalties', '#body-errors'].forEach((selector) => { html(selector, ''); $(selector).dataset.key = ''; });
      text('#status-text', translate('no_data'));
      metricsKey = '';
      return;
    }
    // Status: one fixed-height line; the full list opens on demand.
    const warnings = agent.warnings.map((warning) => warning.detail || translate(warning.code, { count: warning.count ?? '', depth: warning.depth ?? '', robot: warning.robot ? (language === 'zh' ? '（' + warning.robot + '）' : ' (' + warning.robot + ')') : '' }));
    const line = $('#status-line');
    line.dataset.level = agent.warnings.some((warning) => warning.kind === 'error') ? 'error' : warnings.length ? 'warning' : 'ok';
    text('#status-text', warnings[0] || (agent.steps ? translate('good') : translate('no_data')));
    text('#status-more', warnings.length > 1 ? translate('more_count', { count: warnings.length - 1 }) : '');
    line.disabled = warnings.length < 2;
    if (warnings.length < 2) { $('#alerts').hidden = true; line.setAttribute('aria-expanded', 'false'); }
    html('#alerts', agent.warnings.map((warning, index) => '<p class="alert ' + warning.kind + '">' + escapeHTML(warnings[index]) + '</p>').join(''));
    // Metrics: a fixed grid of label / sparkline / value rows.
    const key = agent.id + language;
    if (metricsKey !== key) {
      metricsKey = key;
      html('#key-metrics', METRICS.map((metric) => '<div class="metric" data-metric="' + metric.key + '"><dt title="' +
        escapeHTML(translate(metric.note, { budget: format(agent.control_dt * 1000, 1) })) + '">' + translate(metric.label) + '</dt>' +
        '<canvas class="spark" aria-hidden="true"></canvas><dd><span class="metric-value"></span><small>' + metric.unit + '</small></dd></div>').join(''));
    }
    for (const metric of METRICS) {
      const row = $('[data-metric="' + metric.key + '"]', $('#key-metrics'));
      text($('.metric-value', row), format(metricValue(agent, metric.key), metric.digits, metric.scale));
      const series = metricSeries(agent, metric.key);
      drawSpark($('canvas', row), series, agent.color);
    }
    html('#metric-facts', [
      ['mean_body', format(agent.mean_errors.body_pos_err, 2, 100) + ' cm'],
      ['first_fall', agent.fall_at === null ? '—' : format(agent.fall_at, 2) + ' s'],
      ['saturated', agent.saturated_count === null || agent.saturated_count === undefined ? '—' : String(agent.saturated_count)],
    ].map(([label, value]) => '<dt>' + translate(label) + '</dt><dd' + (label === 'first_fall' && agent.fall_at !== null ? ' class="bad"' : '') + '>' + escapeHTML(value) + '</dd>').join(''));
    bars('#stability', ['height', 'tilt'].map((axis) => {
      const ratio = agent.stability[axis + '_ratio'];
      const error = agent.stability[axis + '_error'];
      const threshold = agent.stability[axis + '_threshold'];
      return { id: axis, label: translate(axis), title: translate('stability_note'), ratio,
        kind: ratio > 1 ? 'error' : ratio >= .7 ? 'warning' : '',
        value: axis === 'height' ? format(error, 1, 100) + ' / ' + format(threshold, 1, 100) + ' cm' : format(error, 3) + ' / ' + format(threshold, 3) };
    }));
    {
      bars('#reward-terms', Object.entries(agent.terms).map(([name, term]) => {
        const value = smooth(agent.id + ':term:' + name, term.value);
        return { id: name, label: translate(name) + ' <small>×' + term.weight + '</small>', title: translate(name) + ' (' + translate('smoothed_note') + ')', ratio: value, value: format(value, 1, 100) + '%' };
      }));
      html('#penalties', [['action_rate', format(agent.penalties.action_rate, 4)], ['joint_limit_penalty', format(agent.penalties.joint_limit, 4)],
        ['instantaneous', format(agent.scores.instant, 3)]].map(([label, value]) => '<dt>' + translate(label) + '</dt><dd>' + value + '</dd>').join(''));
    }
    {
      const values = agent.bodies.map((body) => smooth(agent.id + ':body:' + body.name, body.error));
      const peak = Math.max(.05, ...values.filter(Number.isFinite));
      const scale = Math.max(peak, smooth(agent.id + ':body-scale', peak, .05));
      bars('#body-errors', agent.bodies.map((body, index) => ({ id: body.name, label: escapeHTML(partName(body.name)), title: body.name + ' (' + translate('smoothed_note') + ')',
        ratio: values[index] / scale, value: format(values[index], 2, 100) + ' cm' })));
    }
    {
      html('#selected-runtime', facts([
        ['control_rate', format(1 / agent.control_dt, 0) + ' Hz'],
        ['physics_rate', format(agent.physics_dt, 1, 1000) + ' ms / ' + agent.decimation],
        ['step_p95', format(agent.step_timing.p95, 2) + ' ms'],
        ['contacts', agent.contacts ? agent.contacts.environment + ' / ' + agent.contacts.self : '—'],
        ['force', format(agent.contacts?.normal_force, 1) + ' N'],
        ['action_delta', format(agent.action_delta, 3)],
        ['clipped', format(agent.action_clipped_fraction, 1, 100) + '%'],
        ['observation', agent.observations.map((item) => item.name + ' ' + item.shape.join('×')).join(', ') || '—'],
      ]));
    }
  }
  function facts(entries) {
    return entries.map(([key, value]) => '<dt>' + escapeHTML(translate(key)) + '</dt><dd>' + escapeHTML(value) + '</dd>').join('');
  }

  // -------------------------------------------------------------- controls
  function controlsUnavailable() {
    return live.unavailable() || state?.runtime.busy;
  }
  function updateControls() {
    const unavailable = controlsUnavailable();
    $$('[data-command]').forEach((button) => {
      if (button.dataset.pending) return;
      button.disabled = unavailable || !state?.sources.length || !state?.agents.length;
    });
    ['#source', '#speed', '#ghost', '#follow', '#layout', '#on-end', '#reset-on-fall', '#export'].forEach((selector) => {
      const element = $(selector);
      if (element && !element.dataset.pending) element.disabled = unavailable || (selector === '#source' && !state?.sources.length);
    });
    dropdowns.sync();
  }
  function renderTransport() {
    const clip = state.clip;
    const playing = !state.playback.paused;
    text('#clip-title', clip.name || '—');
    $('#clip-title').title = clip.name;
    text('#clip-index', clip.count ? (clip.index + 1) + ' / ' + clip.count : '');
    text('#clip-time', format(clip.time, 2) + ' / ' + format(clip.duration, 2) + ' s');
    $('#progress').value = clip.duration > 0 ? Math.min(1, clip.time / clip.duration) : 0;
    text('#playback-state', translate(!state.agents.length || !state.sources.length ? 'ready' : playing ? 'playing' : 'paused'));
    $('#play').dataset.playing = String(playing);
    $('#play').setAttribute('aria-label', translate(playing ? 'pause' : 'play'));
    $('[data-command="prev"]').setAttribute('aria-label', translate('prev'));
    $('[data-command="next"]').setAttribute('aria-label', translate('next_clip'));
    $('#speed').value = String(state.playback.speed);
    $('#ghost').checked = state.playback.ghost;
    $('#follow').checked = state.playback.follow;
    $('#layout').value = state.playback.layout;
    $('#on-end').value = state.playback.on_end;
    $('#reset-on-fall').checked = state.playback.reset_on_fall;
    $('#stage-empty').hidden = !!state.agents.length && !!state.sources.length;
    const source = state.sources[state.clip.source_index] || state.sources[0];
    $('#step-motions').dataset.done = String(!!source);
    $('#step-policy').dataset.done = String(!!state.agents.length);
    text('#step-motions-text', source ? translate('step_motions_done', { name: source.name, count: source.clips.length }) : translate('step_motions_hint'));
    text('#step-policy-text', state.agents.length ? translate('step_policy_done', { count: state.agents.length }) : translate('step_policy_hint'));
  }

  // --------------------------------------------------------------- drawer
  function tableHead(selector, columns) {
    html(selector, '<tr>' + columns.map((key) => '<th scope="col">' + translate(key) + '</th>').join('') + '</tr>');
  }
  function renderJointSort() {
    $('#joint-sort').setAttribute('aria-pressed', String(!!jointOrder));
    text('#joint-sort', translate(jointOrder ? 'sort_default' : 'sort_error'));
  }
  function renderDetails() {
    const agent = currentAgent();
    const tab = $('[data-tab][aria-selected="true"]')?.dataset.tab;
    if (!panels.drawer) return;
    if (tab === 'joints') {
      tableHead('#joints-head', ['joint', 'actual', 'target', 'policy_target', 'joint_error', 'velocity', 'torque', 'load_label', 'soft_limit']);
      const query = $('#joint-search').value.toLocaleLowerCase();
      let joints = (agent?.joints || []).filter((joint) => joint.name.toLocaleLowerCase().includes(query) || partName(joint.name).includes(query));
      // Rows keep a fixed order; "sort by error" takes a snapshot instead of re-sorting every update.
      if (jointOrder) joints = [...joints].sort((left, right) => jointOrder.indexOf(left.name) - jointOrder.indexOf(right.name));
      html('#joints-body', joints.length ? joints.map((joint) => {
        const linear = joint.unit === 'm';
        const errorUnit = linear ? 'cm' : '°';
        const errorScale = linear ? 100 : 180 / Math.PI;
        const violation = joint.violation > .000001;
        const load = Math.min(1, Math.max(0, joint.load || 0)) * 100;
        return '<tr><td title="' + escapeHTML(joint.name) + '">' + escapeHTML(partName(joint.name)) + '</td>' +
          '<td>' + format(joint.position, 3) + ' ' + joint.unit + '</td><td>' + format(joint.reference, 3) + ' ' + joint.unit + '</td>' +
          '<td>' + format(joint.target, 3) + ' ' + joint.unit + '</td><td>' + format(joint.error, 2, errorScale) + ' ' + errorUnit + '</td>' +
          '<td>' + format(joint.velocity, 2) + ' ' + joint.unit + '/s</td><td>' + format(joint.torque, 2) + (linear ? ' N' : ' N·m') + '</td>' +
          '<td class="' + (joint.load >= .95 ? 'warning' : '') + '"><span class="load-cell">' + format(joint.load, 0, 100) + '%<span class="mini-load"><i style="width:' + load + '%"></i></span></span></td>' +
          '<td class="' + (violation ? 'warning' : '') + '">' + (violation ? translate('outside', { value: format(joint.violation, 2, errorScale) + ' ' + errorUnit }) : translate('within')) + '</td></tr>';
      }).join('') : '<tr><td colspan="9" class="empty-note">' + translate('no_joints') + '</td></tr>');
    } else if (tab === 'episodes') {
      tableHead('#episodes-head', ['policy', 'clip', 'run', 'outcome', 'mean_reward', 'normalized_return', 'fall_time']);
      html('#episodes-body', state.episodes.length ? state.episodes.map((episode) => '<tr><td>' + escapeHTML(episode.agent) + '</td><td>' + escapeHTML(episode.clip) + '</td><td>' + episode.episode + '</td><td>' + translate(episode.reason) + '</td><td>' + format(episode.mean_reward, 3) + '</td><td>' + format(episode.normalized_return, 3) + '</td><td>' + format(episode.fell_at, 2) + '</td></tr>').join('') : '<tr><td colspan="7" class="empty-note">' + translate('no_episodes') + '</td></tr>');
    } else if (tab === 'events') {
      const events = state.events || state.messages.map((message) => ({ message }));
      html('#events', events.length ? [...events].reverse().map((event) => '<li class="' + (event.kind === 'warning' || event.kind === 'error' ? 'event-warning' : '') + '">' + (event.timestamp ? '<time>' + new Intl.DateTimeFormat(language, { hour: '2-digit', minute: '2-digit', second: '2-digit' }).format(event.timestamp * 1000) + '</time>' : '') + escapeHTML(event.message) + '</li>').join('') : '<li>' + translate('no_events') + '</li>');
    }
  }
  function render() {
    if (!state) return;
    document.body.dataset.phase = !state.agents.length ? 'empty' : !state.sources.length ? 'nomotion' : 'ready';
    library.render({ sources: state.sources, clip: state.clip, playing: !state.playback.paused && !!state.agents.length, enabled: live.connected });
    renderRoster();
    renderTransport();
    renderInspector();
    renderDetails();
    html('#runtime', facts([
      ['measured_rtf', format(state.runtime.realtime_factor, 2) + '×'],
      ['render_rate', format(state.runtime.render_hz, 1) + ' Hz'],
      ['telemetry_rate', state.runtime.update_hz + ' Hz'],
    ]));
    text('#updated-at', translate('updated', { time: kit.clock(state.timestamp, language) }));
    redrawCharts();
    updateControls();
  }

  // ---------------------------------------------------------------- charts
  function drawChart(canvas, key, scale, unit, fixedHigh) {
    const chart = charts.get(canvas);
    if (!chart || !state) return;
    const { width, height, context } = chart;
    const k = rootScale();
    const padding = { left: 40 * k, top: 10 * k, right: 14 * k, bottom: 22 * k };
    const plotWidth = width - padding.left - padding.right;
    const plotHeight = height - padding.top - padding.bottom;
    if (plotWidth <= 0 || plotHeight <= 0) return;
    context.clearRect(0, 0, width, height);
    const css = getComputedStyle(document.documentElement);
    const color = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
    const gridColor = color('--chart-grid', '#eef0f2'), labelColor = color('--ink-3', '#8b939c');
    context.font = Math.round(11 * k) + 'px Barlow, sans-serif';
    const agents = state.agents.filter((agent) => agent.history.time?.length && agent.visible);
    const values = agents.flatMap((agent) => (agent.history[key] || []).filter(Number.isFinite).map((value) => value * scale));
    if (!values.length) {
      context.fillStyle = labelColor;
      context.textAlign = 'center';
      context.fillText(translate('no_data'), width / 2, height / 2);
      chart.tip.hidden = true;
      return;
    }
    const timeEnd = Math.max(state.clip.time, ...agents.map((agent) => agent.history.time.at(-1)));
    const timeStart = Math.max(0, timeEnd - 6);
    const span = Math.max(.1, timeEnd - timeStart);
    const rawLow = Math.min(0, ...values);
    const rawHigh = fixedHigh ?? Math.max(.01, ...values);
    const step0 = niceStep(Math.max(.01, rawHigh - rawLow), 4);
    const range = stickyRange(chart, Math.floor(rawLow / step0) * step0, fixedHigh ?? Math.ceil(rawHigh / step0 - 1e-9) * step0);
    const low = range.low, high = range.high;
    const yStep = niceStep(Math.max(.01, high - low), 4);
    const ySpan = Math.max(.01, high - low);
    const x = (time) => padding.left + (time - timeStart) / span * plotWidth;
    const y = (value) => padding.top + (1 - (value - low) / ySpan) * plotHeight;
    const yDigits = Math.max(0, -Math.floor(Math.log10(yStep) + 1e-9));
    context.lineWidth = 1;
    context.fillStyle = labelColor;
    for (let value = low; value <= high + yStep / 2; value += yStep) {
      const position = Math.round(y(value)) + .5;
      context.strokeStyle = gridColor;
      context.beginPath(); context.moveTo(padding.left, position); context.lineTo(width - padding.right, position); context.stroke();
      context.textAlign = 'right';
      context.fillText(format(Math.abs(value) < yStep / 1e6 ? 0 : value, yDigits), padding.left - 8 * k, position + 4 * k);
    }
    const tStep = niceStep(span, Math.max(2, Math.floor(plotWidth / (90 * k))));
    const tDigits = Math.max(0, -Math.floor(Math.log10(tStep) + 1e-9));
    context.textAlign = 'center';
    for (let time = Math.ceil(timeStart / tStep - 1e-9) * tStep; time <= timeEnd + 1e-9; time += tStep) {
      context.fillText(format(Math.abs(time) < tStep / 1e6 ? 0 : time, tDigits) + ' s', x(time), height - 5 * k);
    }
    context.save();
    context.beginPath(); context.rect(padding.left, padding.top - 2, plotWidth, plotHeight + 4); context.clip();
    for (const agent of agents) {
      context.strokeStyle = agent.color;
      context.lineWidth = (agent.id === selected ? 2.2 : 1.4) * k;
      context.globalAlpha = agent.id === selected ? 1 : .7;
      context.lineJoin = 'round';
      context.beginPath();
      let drawing = false;
      const times = agent.history.time;
      const samples = agent.history[key] || [];
      for (let index = 0; index < times.length; index++) {
        const value = samples[index];
        if (!Number.isFinite(value)) { drawing = false; continue; }
        if (drawing) context.lineTo(x(times[index]), y(value * scale));
        else context.moveTo(x(times[index]), y(value * scale));
        drawing = true;
      }
      context.stroke();
    }
    context.restore();
    context.globalAlpha = 1;
    const tip = chart.tip;
    if (chart.pointer === null || chart.pointer < padding.left || chart.pointer > width - padding.right) { tip.hidden = true; return; }
    const time = timeStart + (chart.pointer - padding.left) / plotWidth * span;
    const rows = [];
    for (const agent of agents) {
      const times = agent.history.time;
      let best = 0;
      for (let index = 1; index < times.length; index++) if (Math.abs(times[index] - time) < Math.abs(times[best] - time)) best = index;
      const value = agent.history[key]?.[best];
      if (Math.abs(times[best] - time) > .15 || !Number.isFinite(value)) continue;
      rows.push({ agent, value: value * scale });
      context.fillStyle = '#fff';
      context.strokeStyle = agent.color;
      context.lineWidth = 2;
      context.beginPath(); context.arc(x(times[best]), y(value * scale), 3.5 * k, 0, Math.PI * 2); context.fill(); context.stroke();
    }
    context.strokeStyle = color('--ink-3', '#8b939c');
    context.setLineDash([3, 3]);
    context.lineWidth = 1;
    context.beginPath(); context.moveTo(chart.pointer + .5, padding.top); context.lineTo(chart.pointer + .5, height - padding.bottom); context.stroke();
    context.setLineDash([]);
    html(tip, '<div class="tip-time">' + format(time, 2) + ' s</div>' + rows.map((row) =>
      '<div class="tip-row"><i style="background:' + row.agent.color + '"></i><span>' + escapeHTML(row.agent.name) + '</span><b>' + format(row.value, unit === 'cm' ? 2 : 3) + (unit ? ' ' + unit : '') + '</b></div>').join(''));
    tip.hidden = !rows.length;
    const tipWidth = tip.offsetWidth || 180;
    const left = chart.pointer + 14 * k + tipWidth > width ? chart.pointer - 14 * k - tipWidth : chart.pointer + 14 * k;
    tip.style.transform = 'translate(' + Math.max(4, left) + 'px, ' + (padding.top + 18 * k) + 'px)';
  }
  function redrawCharts() {
    if (!state || !panels.drawer || $('#detail-charts').hidden) return;
    drawChart($('#reward-chart'), 'reward', 1, '', 1);
    drawChart($('#error-chart'), 'body_error', 100, 'cm', null);
  }
  function initCharts() {
    for (const canvas of [$('#reward-chart'), $('#error-chart')]) {
      const chart = kit.attachCanvas(canvas, redrawCharts, $('.chart-tip', canvas.parentElement));
      if (chart) charts.set(canvas, chart);
    }
  }

  // ------------------------------------------------------------ interaction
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
    if (state) { renderDetails(); redrawCharts(); }
  }
  function shortcut(event) {
    if (kit.ignoreShortcut(event)) return;
    if (event.key === '?') { event.preventDefault(); $('#help-dialog').showModal(); return; }
    if (event.key === '/') { event.preventDefault(); if (!panels.library) layout.toggle('library'); library.focusSearch(); return; }
    const commands = { ' ': 'play', '[': 'prev', ']': 'next', '.': 'step', r: 'restart', '-': 'slower', '=': 'faster', '+': 'faster', g: 'ghost', f: 'follow', v: 'camera', l: 'layout', c: 'onend' };
    const name = commands[event.key.toLowerCase()];
    if (name && state?.sources.length && state?.agents.length) {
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
    } else if (data.closeDialog) {
      $('#' + data.closeDialog).close();
    } else if (data.selectAgent) {
      selectAgent(data.selectAgent);
    } else if (data.visibility) {
      const agent = state.agents.find((item) => item.id === data.visibility);
      if (agent) await command({ command: 'visibility', agent: agent.id, visible: !agent.visible }, button);
    } else if (data.remove) {
      pendingRemoval = data.remove;
      text('#remove-name', state.agents.find((agent) => agent.id === pendingRemoval)?.name || '');
      $('#remove-dialog').showModal();
    } else if (data.tab) {
      if (!panels.drawer) layout.toggle('drawer');
      switchDetail(data.tab);
    } else if (button.id === 'status-line') {
      const open = $('#alerts').hidden;
      $('#alerts').hidden = !open;
      button.setAttribute('aria-expanded', String(open));
    } else if (button.id === 'joint-sort') {
      const agent = currentAgent();
      jointOrder = jointOrder ? null : [...(agent?.joints || [])].sort((left, right) => (right.error ?? -1) - (left.error ?? -1)).map((joint) => joint.name);
      renderJointSort();
      renderDetails();
    }
  });
  $('#joint-search').addEventListener('input', () => state && renderDetails());
  for (const [id, setting] of [['speed', 'speed'], ['ghost', 'ghost'], ['follow', 'follow'], ['layout', 'layout'], ['on-end', 'on_end'], ['reset-on-fall', 'reset_on_fall']]) {
    $('#' + id).addEventListener('change', (event) => {
      const value = event.target.type === 'checkbox' ? event.target.checked : setting === 'speed' ? Number(event.target.value) : event.target.value;
      command({ command: 'settings', [setting]: value }, event.target);
    });
  }
  $('#confirm-remove').addEventListener('click', async (event) => {
    const result = await command({ command: 'remove', agent: pendingRemoval }, event.target);
    if (result) $('#remove-dialog').close();
  });
  $('#help-open').addEventListener('click', () => $('#help-dialog').showModal());
  $('#export').addEventListener('click', async (event) => {
    event.currentTarget.disabled = true;
    try {
      kit.download('policy-arena-' + (state.clip.name || 'session').replace(/[^a-z0-9_-]/gi, '_') + '.json', await request('/api/report'));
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
  dropdowns.enhance($('#source'));
  dropdowns.enhance($('#layout'));
  dropdowns.enhance($('#on-end'));
  dropdowns.enhance($('#speed'), 'up');
  applyLanguage();
  initCharts();
  const detail = new URLSearchParams(location.search).get('detail');
  switchDetail(['charts', 'joints', 'episodes', 'events'].includes(detail) ? detail : 'charts');
  live.connect();
})();
