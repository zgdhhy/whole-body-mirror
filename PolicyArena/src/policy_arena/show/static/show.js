/* Live Show page. State comes from /api/live (schema 1), camera images from /api/camera (binary: u64 stamp, u32 meta
   length, meta JSON, JPEG); commands go to /api/command. Same layout and components as the policy dashboard and the
   motion replay (ArenaKit, base.css): camera | scene + drawer | inspector. The robot owns the page colour. */
(function () {
  'use strict';
  const kit = window.ArenaKit;
  const { $, $$, escapeHTML, text, html, notify, request, rootScale, niceStep, stickyRange, cssColor } = kit;
  const translations = {  // shared strings come from ArenaKit.translations
    brand: ['实时演示', 'Live Show'], export: ['导出诊断', 'Export diagnostics'], help: ['键盘与相机', 'Keyboard and camera'],
    toggle_camera: ['摄像头', 'Camera'], camera_head: ['摄像头', 'Camera'], camera_image: ['摄像头画面', 'Camera image'],
    no_camera: ['没有画面', 'No image'], overlay: ['叠加显示', 'Overlay'], skeleton: ['骨架', 'Skeleton'], box: ['人物框', 'Box'], status: ['状态', 'Status'],
    source: ['输入源', 'Source'], perception: ['姿态估计', 'Pose model'], root_translation: ['跟随人的走动', 'Follow walking (root translation)'],
    video_file: ['视频文件…', 'Video file…'], replay_clip: ['动作片段', 'Clip'], camera_n: ['摄像头 {n}', 'Camera {n}'],
    bridge_failed: ['重定向进程未运行', 'The retargeting process is not running'], retry: ['重新启动', 'Restart'],
    session: ['会话', 'Session'], bridge_log: ['重定向日志', 'Retargeting log'],
    ghost: ['重定向鬼影', 'Retarget ghost'], details: ['详细诊断', 'Details'],
    extra_buffer: ['抗抖缓冲', 'Jitter buffer'], smoothing: ['参考平滑', 'Smoothing'],
    smoothing_title: ['参考平滑：抑制重定向的抖动，越强越稳、延迟越大', 'Smoothing: calms the retargeting jitter; stronger is steadier but later'],
    smooth_0: ['不平滑', 'No smoothing'], smooth_1: ['轻度平滑', 'Light smoothing'], smooth_2: ['中度平滑', 'Medium smoothing'], smooth_3: ['强平滑', 'Strong smoothing'],
    f_smoothing: ['参考平滑', 'Smoothing'],
    latency_preview: ['预览尾部免平滑（新方案）', 'Unsmoothed preview tail (new)'],
    latency_preview_title: ['新方案：最新帧立即进入策略预览（用已到帧平滑），未来帧到齐后原地重平滑，机器人执行前已是完整平滑，省掉平滑的 3σ+1 帧延迟；关：老方案，等平滑窗口到齐再给策略',
      'New: the newest frame enters the preview at once (smoothed with what has arrived) and is re-smoothed in place once its future arrives, before the robot tracks it: no smoothing delay. Off: legacy, wait for the smoothing window'],
    f_latency_mode: ['延迟方案', 'Latency mode'], mode_legacy: ['老方案（等平滑）', 'Legacy (wait)'], mode_preview: ['新方案（尾部免平滑）', 'Preview (re-smooth)'],
    f_level: ['重力校准', 'Gravity levelling'], f_floor: ['地面高度', 'Floor height'], f_balance: ['平衡倾转', 'Balance tilt'],
    lv_off: ['关闭', 'Off'], lv_waiting: ['等待站稳 {p}/{n}', 'Stand still {p}/{n}'], lv_calibrating: ['校准中 {p}/{n}', 'Calibrating {p}/{n}'],
    lv_done: ['前倾 {pitch} · 侧倾 {roll}', 'Lean {pitch} · roll {roll}'],
    lv_tracking: ['持续微调 · 前倾 {pitch} · 侧倾 {roll}', 'Tracking · lean {pitch} · roll {roll}'],
    fl_ankle: ['逐帧贴地', 'Lowest ankle on the floor'], fl_calibrating: ['标定中 {p}/{n}', 'Calibrating {p}/{n}'],
    fl_done: ['已标定 · 腾空 {rise}', 'Calibrated · airborne {rise}'],
    bl_off: ['关闭', 'Off'], bl_none: ['未锁脚', 'No foot locked'], bl_double: ['双脚 · 前 {pitch} · 侧 {roll}', 'Both feet · fwd {pitch} · side {roll}'],
    bl_single: ['单脚 · 前 {pitch} · 侧 {roll}', 'One foot · fwd {pitch} · side {roll}'],
    bl_stagger: ['前后差 {cm} cm', 'stagger {cm} cm'],
    rezero: ['对齐朝向', 'Re-zero heading'],
    rezero_title: ['对齐朝向：把人此刻的朝向设为机器人的前方', 'Re-zero heading: the way the person faces now becomes the robot forward'],
    restart_stand: ['回到站姿', 'Back to the stand'], play_pause: ['暂停 / 继续', 'Pause / resume'],
    charts: ['曲线', 'Charts'], joint_diagnostics: ['关节', 'Joints'], episodes: ['运行记录', 'Runs'], joint_search: ['筛选关节', 'Filter joints'],
    error_history: ['身体误差', 'Body error'], latency_history: ['端到端延迟', 'End-to-end latency'],
    overview: ['概况', 'Overview'], latency_breakdown: ['延迟构成', 'Latency'], stability: ['距跌倒阈值', 'Fall margin'], runtime_params: ['运行参数', 'Runtime'],
    open_video: ['播放视频文件', 'Play a video file'], video_hint: ['.mp4、.avi、.mov、.mkv、.webm：按视频自身帧率播放，结束后循环', '.mp4, .avi, .mov, .mkv or .webm, played at its own rate and looped'],
    play_video: ['播放视频', 'Play video'], browse_video: ['选择视频', 'Choose a video'],
    m_waiting: ['等待重定向进程', 'Waiting for retargeting'], m_stand: ['等待画面中的人', 'Waiting for a person'],
    m_entering: ['正在进入跟踪', 'Entering'], m_live: ['实时跟踪', 'Live'], m_lost: ['人已丢失 · 保持姿态', 'Person lost · holding'],
    m_compute_lost: ['计算端断开', 'Compute end disconnected'],
    h_compute_lost: ['计算端断开：机器人回到出生点站立等待，计算端连上后继续', 'The compute end is disconnected: the robot stands at its spawn point until it is back'],
    f_split: ['状态→指令', 'State → command'], f_held: ['未及时的指令', 'Late commands'],
    m_fallen: ['跌倒 · 即将重置', 'Fell · resetting'], m_error: ['重定向出错', 'Retargeting failed'], m_paused: ['已暂停', 'Paused'],
    h_waiting: ['正在启动重定向进程…', 'Starting the retargeting process…'],
    h_stand: ['机器人站立待命：走进画面，全身可见即开始跟踪', 'Standing by: step into the camera view, whole body visible'],
    h_lost: ['画面里的人丢失了：机器人保持最后的姿态', 'The person is lost: the robot holds the last pose'],
    h_fallen: ['机器人跌倒了，{s} 秒后回到站姿', 'The robot fell; back to the stand in {s} s'],
    h_error: ['重定向进程出错，见左侧日志', 'The retargeting process failed; see the log on the left'],
    h_paused: ['已暂停：继续后从实时画面接上', 'Paused: resuming joins the live stream again'],
    tracking: ['跟踪中', 'Tracking'], lost: ['丢失', 'Lost'], no_person: ['未检测到人', 'No person'],
    f_mode: ['状态', 'State'], f_bridge: ['重定向进程', 'Retargeting'], f_camera_fps: ['相机帧率', 'Camera rate'],
    f_accept: ['姿态接受率', 'Poses accepted'], f_retarget: ['捕获到姿态', 'Capture to pose'], f_ik: ['逆解耗时', 'IK time'],
    f_frames: ['参考帧率', 'Reference rate'], f_lookahead: ['策略前瞻', 'Policy lookahead'], f_underruns: ['缓冲欠载', 'Buffer underruns'],
    f_falls: ['跌倒次数', 'Falls'], f_jumps: ['追帧跳转', 'Catch-up jumps'],
    b_starting: ['启动中', 'Starting'], b_running: ['运行中', 'Running'], b_stalled: ['无响应', 'Not responding'], b_exited: ['已退出', 'Exited'],
    b_error: ['出错', 'Failed'], b_stopped: ['已停止', 'Stopped'],
    l_retarget: ['捕获到重定向', 'Capture to retarget'], l_transport: ['传输', 'Transport'], l_buffer: ['前瞻与缓冲', 'Lookahead and buffer'], l_total: ['合计 {v}', 'Total {v}'],
    k_reward: ['近 1 秒奖励', 'Reward (1 s)'], k_body: ['身体误差', 'Body error'], k_anchor: ['躯干朝向误差', 'Torso orientation error'], k_joint: ['关节误差', 'Joint error'],
    s_height: ['高度偏差', 'Height deviation'], s_tilt: ['倾斜偏差', 'Tilt deviation'],
    r_kind: ['策略格式', 'Policy format'], r_control: ['控制周期', 'Control period'], r_physics: ['物理步长 × 抽取', 'Physics step × decimation'],
    r_inference: ['推理 p95', 'Inference p95'], measured_rtf: ['实际仿真倍率', 'Real-time factor'], render_rate: ['场景更新频率', 'Scene update rate'],
    telemetry_rate: ['数据刷新频率', 'Data rate'],
    w_runtime_error: ['运行错误：{detail}', 'Runtime error: {detail}'], w_fall_threshold: ['偏离参考超过跌倒阈值', 'Beyond the fall threshold'],
    w_fall_margin: ['接近跌倒阈值', 'Close to the fall threshold'], w_effort_limit: ['{count} 个关节接近力矩上限', '{count} joints near the torque limit'],
    w_joint_limit: ['{count} 个关节超出限位', '{count} joints beyond their range'], w_inference_budget: ['推理超出控制周期', 'Inference exceeds the control period'],
    ok: ['跟踪正常', 'Tracking normally'], idle: ['等待参考', 'Waiting for a reference'],
    position: ['位置', 'Position'], reference: ['参考', 'Reference'], error: ['误差', 'Error'], torque: ['力矩', 'Torque'], load: ['负载', 'Load'], velocity: ['速度', 'Velocity'],
    episode: ['次', 'Run'], reason: ['结束原因', 'Ended'], steps: ['步数', 'Steps'], mean_reward: ['平均奖励', 'Mean reward'], body_err: ['身体误差', 'Body error'],
    no_episodes: ['还没有结束的运行（跌倒或重置后记录）', 'No finished runs yet (recorded at a fall or reset)'],
    e_fell: ['跌倒', 'Fell'], e_reset: ['重置', 'Reset'], e_start: ['开始', 'Start'], e_error: ['错误', 'Error'],
    help_rezero: ['对齐朝向', 'Re-zero heading'], ghost_key: ['重定向鬼影', 'Retarget ghost'], switching: ['正在切换到', 'Switching to'],
    lookahead: ['前瞻', 'Preview'], lookahead_value: ['{n} 帧 · {ms}', '{n} fr · {ms}'], lookahead_full: ['全部 · {ms}', 'Full · {ms}'],
    tracking_controls: ['跟踪控制', 'Tracking'], dock_lookahead: ['前瞻 {ms}', 'Preview {ms}'], dock_buffer: ['缓冲 {ms}', 'Buffer {ms}'],
    extra_buffer_title: ['抗抖缓冲：在前瞻之外多等几帧，网络或重定向卡顿时更稳，延迟也更大', 'Jitter buffer: frames waited on top of the preview; steadier under stalls, but later'],
    lookahead_title: ['前瞻：机器人等待这么多帧的真实未来参考，越少延迟越低；看不到的远端帧用最新一帧顶替', 'Preview: the robot waits for this many real future frames; fewer is faster, later frames repeat the newest one'],
    recenter: ['重置到中心', 'Recenter'], recenter_title: ['重置到中心：机器人回到场景中心的站姿，重新入场', 'Recenter: the robot goes back to its stand at the centre of the scene and enters again'],
    policy_switch: ['切换策略', 'Policy'], loading_policy: ['正在加载策略', 'Loading policy'], policy_switched: ['已切换到策略', 'Switched to policy'],
    zone: ['站位区域', 'Standing zone'], round_start: ['开始', 'Start'], round_stop: ['结束', 'Stop'], round_key: ['开始 / 结束一轮', 'Start / stop a round'],
    r_idle: ['待机', 'Standing by'], r_running: ['表演中 · 第 {n} 轮', 'Round {n}'],
    r_wait_zone: ['站进地上的区域约 3.5 秒自动开始，或点开始', 'Stand in the marked zone for about 3.5 s, or press Start'],
    r_wait_button: ['点开始进入新的一轮', 'Press Start for a new round'],
    r_uncalibrated: ['站位区域未标定：点开始进入新的一轮', 'The standing zone is not calibrated: press Start for a round'],
    r_starting: ['正在确认站位…', 'Checking the stand…'], r_over_time: ['上一轮时间到', 'The last round ran out of time'],
    r_over_button: ['上一轮已结束', 'The last round was stopped'], r_respawns: ['复活 {n} 次', '{n} respawns'],
    r_unlimited: ['不限时，点结束收尾', 'No time limit: press Stop to end'],
    calib: ['站位标定', 'Zone calibration'],
    calib_title: ['x2u-calib：在相机画面上画站位区域（另开一页）', 'x2u-calib: draw the standing zone on the camera image (another page)'],
  };
  const CALIB_PORT = 8091;  // x2u-calib's page, on the machine of this page
  const POSE_CONNECTIONS = [[0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10], [11, 12], [11, 13], [13, 15],
    [15, 17], [15, 19], [15, 21], [17, 19], [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20], [11, 23], [12, 24], [23, 24],
    [23, 25], [24, 26], [25, 27], [26, 28], [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32]];
  const storage = kit.storage('live-show-');
  let language = storage.get('language') || 'zh';
  let state = null;
  let sourceKey = '';
  let policyKey = '';

  let errorChart = null, latencyChart = null;
  const overlay = { skeleton: storage.get('overlay-skeleton') !== 'off', box: storage.get('overlay-box') !== 'off', status: storage.get('overlay-status') !== 'off',
    zone: storage.get('overlay-zone') !== 'off' };
  const camera = { socket: null, closed: false, delay: 500, image: null, meta: null, receivedAt: 0, frames: [], fps: 0, decoding: false };

  kit.installChrome();
  const t = kit.translator(translations, () => language);
  const format = (value, digits = 2, factor = 1) => kit.formatNumber(value, digits, factor, language);
  const partName = (name) => kit.partName(name, language);
  const dropdowns = kit.Dropdowns();
  const layout = kit.Panels({ store: storage, t, foldKey: 'folded', foldDefaults: ['runtime'], changed: panelChanged });
  const panels = layout.open;
  const live = kit.Live('/api/live', { schema: 1, message: receive, change: connectionStatus });
  const importer = kit.Importer({
    t, store: storage, nativePicker: () => !!state?.config?.native_picker,
    submit: (kind, reference, trigger) => command({ command: 'import', kind, reference }, trigger),
  });

  // ---------------------------------------------------------------- helpers
  const ms = (value, digits = 0) => format(value, digits) + ' ms';
  const deg = (value, digits = 1) => format(value, digits, 180 / Math.PI) + '°';
  const cm = (value, digits = 1) => format(value, digits, 100) + ' cm';
  function facts(entries) {
    return entries.map(([key, value, cls]) => '<dt>' + escapeHTML(t(key)) + '</dt><dd' + (cls ? ' class="' + cls + '"' : '') + ' title="' +
      escapeHTML(value) + '">' + escapeHTML(value) + '</dd>').join('');
  }
  const degText = (value) => format(value, 1) + '°';
  function levelFact(level) {
    if (!level) return ['f_level', t('lv_off')];
    const n = { p: level.progress ?? 0, n: level.frames ?? 0 };
    if (level.state === 'done' || level.state === 'tracking') {
      return ['f_level', t('lv_' + level.state, { pitch: degText(level.pitch_deg), roll: degText(level.roll_deg) }), 'good'];
    }
    return ['f_level', t(level.state === 'waiting' ? 'lv_waiting' : 'lv_calibrating', n), 'warn'];
  }
  function floorFact(floor) {
    if (!floor) return ['f_floor', t('fl_ankle')];
    if (floor.state === 'done') return ['f_floor', t('fl_done', { rise: format(floor.rise_cm, 1) + ' cm' }), 'good'];
    return ['f_floor', t('fl_calibrating', { p: floor.progress ?? 0, n: floor.frames ?? 0 }), 'warn'];
  }
  function balanceFact(b) {
    if (!b || !b.on) return ['f_balance', t('bl_off')];
    const locked = (b.locked || []).filter(Boolean).length;
    const v = { pitch: degText(b.pitch_deg), roll: degText(b.roll_deg) };
    const text = locked === 2 ? t('bl_double', v) : locked === 1 ? t('bl_single', v) : t('bl_none');
    const stagger = b.square && locked === 2 && b.stagger_cm !== null && b.stagger_cm !== undefined
      ? ' · ' + t('bl_stagger', { cm: format(b.stagger_cm, 1) }) : '';
    return ['f_balance', text + stagger];
  }
  function mode() {
    if (!state?.session) return 'waiting';
    const bridge = state.bridge?.state;
    if (bridge === 'error' || (bridge === 'exited' && state.bridge.returncode)) return 'error';
    const s = state.session;
    if (s.mode === 'live' && s.lost) return 'lost';
    return s.mode;
  }
  function sourceLabel(source) {
    if (!source) return '—';
    if (source.startsWith('webcam:')) {
      const found = (state?.cameras || []).find((item) => item.source === source);
      return found ? found.name + ' (' + found.device + ')' : t('camera_n', { n: source.slice(7) });
    }
    if (source.startsWith('ros:')) return 'ROS2 (' + source.slice(4) + ')';
    const name = source.slice(source.indexOf(':') + 1).split('/').pop();
    return (source.startsWith('replay:') ? t('replay_clip') + ' · ' : '') + name;
  }

  // ---------------------------------------------------------- language etc.
  function applyLanguage() {
    kit.applyI18n(t, language);
    $('#scene').title = t('brand');
    html('#shortcuts', kit.shortcutList(t, [['Space', 'play_pause'], ['R', 'restart_stand'], ['H', 'help_rezero'], ['G', 'ghost_key'],
      ['F', 'follow'], ['C', 'recenter'], ['V', 'reset_view'], ['S', 'round_key'], ['?', 'help_key']]));
    sourceKey = '';
    policyKey = '';

    $('#key-metrics').dataset.key = '';
    layout.apply();
    if (state) render();
    dropdowns.sync();
    connectionStatus();
  }
  function panelChanged() { if (state) render(); }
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
    render();
  }

  // ------------------------------------------------------------------ render
  function render() {
    if (!state) return;
    document.body.dataset.phase = 'ready';
    renderMode();
    renderRound();
    renderCameraPanel();
    renderDock();
    renderInspector();
    renderDetails();
    updateControls();
  }
  function renderMode() {
    const m = state.split?.compute === 'disconnected' ? 'compute_lost' : state.playback.paused ? 'paused' : mode();
    const pill = $('#mode-pill');
    pill.dataset.mode = m;
    text(pill, t('m_' + m));
    const hint = $('#stage-hint');
    const s = state.session;
    const between = s?.round && s.round.trigger !== 'auto' && s.round.state !== 'running';  // the round bar says what to do
    const key = { waiting: 'h_waiting', stand: between ? '' : 'h_stand', lost: 'h_lost', fallen: 'h_fallen', error: 'h_error', paused: 'h_paused', compute_lost: 'h_compute_lost' }[m];
    hint.hidden = !key;
    if (key) { text(hint, t(key, { s: '1' })); hint.title = hint.textContent; }
    hint.dataset.level = m === 'error' || m === 'fallen' || m === 'compute_lost' ? 'error' : m === 'lost' ? 'warning' : 'info';
    if (s) document.body.dataset.mode = m;
  }
  // a round of the show (not with --trigger auto): state, countdown, start / stop
  function renderRound() {
    const r = state.session?.round, bar = $('#round-bar');
    bar.hidden = !r || r.trigger === 'auto';
    if (bar.hidden) return;
    const running = r.state === 'running';
    const starting = !running && r.starting !== null && r.starting !== undefined;
    bar.dataset.state = r.state;
    text('#round-state', running ? t('r_running', { n: r.count }) : t('r_idle'));
    let detail;
    if (running) detail = [r.round_s ? '' : t('r_unlimited'), r.respawns ? t('r_respawns', { n: r.respawns }) : ''].filter(Boolean).join(' · ');
    else if (starting) detail = t('r_starting');
    else detail = [r.last_stop ? t(r.last_stop === 'time' ? 'r_over_time' : 'r_over_button') : '',
      r.zone_trigger ? t('r_wait_zone') : r.trigger === 'zone' ? t('r_uncalibrated') : t('r_wait_button')].filter(Boolean).join(' · ');
    text('#round-detail', detail);
    const left = running && r.remaining !== null && r.remaining !== undefined ? Math.ceil(r.remaining) : null;
    text('#round-time', left === null ? '' : Math.floor(left / 60) + ':' + String(left % 60).padStart(2, '0'));
    bar.dataset.ending = String(left !== null && left <= 10);
    $('#round-start').hidden = running;
    $('#round-stop').hidden = !running;
    if (starting) {
      bar.dataset.starting = '';
      bar.style.setProperty('--starting', (r.starting * 100).toFixed(0) + '%');
    } else delete bar.dataset.starting;
  }
  function renderCameraPanel() {
    const b = state.bridge || {}, s = state.session || {};
    // sources: cameras, the current file, a video picker
    const current = b.options?.source || '';
    const options = (state.cameras || []).map((item) => [item.source, item.name + ' (' + item.device + ')']);
    if (current && !options.some(([value]) => value === current)) options.push([current, sourceLabel(current)]);
    options.push(['__video__', t('video_file')]);
    const key = JSON.stringify([language, options, current]);
    if (key !== sourceKey) {
      sourceKey = key;
      $('#source-select').replaceChildren(...options.map(([value, label]) => new Option(label, value)));
      $('#source-select').value = current;
    }
    $$('[data-perception]').forEach((button) => button.setAttribute('aria-pressed', String(button.dataset.perception === b.options?.perception)));
    $('#root-translation').checked = !!b.options?.root_translation;
    const failed = b.state === 'error' || b.state === 'exited' || b.state === 'stalled';
    $('#bridge-error').hidden = !failed;
    text('#bridge-error-text', b.error || (b.state === 'stalled' ? t('b_stalled') : b.state === 'exited' ? t('b_exited') + (b.returncode !== null ? ' (' + b.returncode + ')' : '') : ''));
    const log = $('#bridge-log');
    const tail = (b.log_tail || []).join('\n');
    if (log.textContent !== tail) { const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4; log.textContent = tail; if (atEnd) log.scrollTop = log.scrollHeight; }
    const bridgeState = t('b_' + (b.state || 'stopped')) + (b.pid ? ' · pid ' + b.pid : '');
    const m = mode();
    html('#session-facts', facts([
      ['f_mode', t('m_' + m), m === 'live' ? 'good' : m === 'lost' ? 'warn' : m === 'error' || m === 'fallen' ? 'bad' : ''],
      ['f_bridge', bridgeState, b.state === 'running' ? '' : failed ? 'bad' : 'warn'],
      ['f_camera_fps', format(s.camera_fps, 1) + ' fps'],
      ['f_accept', s.accepted_ratio === null || s.accepted_ratio === undefined ? '—' : format(s.accepted_ratio, 0, 100) + ' %'],
      ['f_retarget', s.capture_to_pose_ms === null || s.capture_to_pose_ms === undefined ? '—' : ms(s.capture_to_pose_ms)],
      ['f_ik', s.ik_ms === null || s.ik_ms === undefined ? '—' : ms(s.ik_ms, 1)],
      ['f_frames', format(s.frame_hz, 0) + ' Hz'],
      ['f_lookahead', (s.lookahead ?? '—') + ' · ' + ms((s.lookahead || 0) * (s.control_dt || .02) * 1000)],
      ['f_smoothing', s.smoothing ? t('smooth_' + s.smoothing) + ' · ' + ms((s.smoothing_frames || 0) * (s.control_dt || .02) * 1000) : t('smooth_0')],
      ['f_latency_mode', t('mode_' + (s.latency_mode || 'legacy')) + (s.latency_mode === 'preview' ? ' · ' + (s.rewrites ?? 0) : '')],
      levelFact(s.level),
      floorFact(s.floor),
      balanceFact(s.balance),
      ['f_underruns', String(s.underruns ?? 0), s.underruns ? 'warn' : ''],
      ['f_jumps', String(s.jumps ?? 0)],
      ['f_falls', String(s.falls ?? 0), s.falls ? 'bad' : ''],
      ...splitFacts(),
    ]));
  }
  // the split show (F3): the sim end serves this page, the compute end answers its states over ROS2
  function splitFacts() {
    const p = state.split;
    if (!p || p.compute === undefined) return [];
    const rtt = p.rtt_ms_p50 === null || p.rtt_ms_p50 === undefined ? '—' : ms(p.rtt_ms_p50, 1) + ' / p95 ' + ms(p.rtt_ms_p95, 1);
    return [['f_split', rtt, p.compute === 'connected' ? '' : 'bad'],
      ['f_held', p.lockstep ? '—' : (p.held ?? 0) + ' / ' + (p.steps ?? 0), p.held ? 'warn' : '']];
  }
  function renderDock() {
    const s = state.session || {}, a = state.agent;
    const playing = !state.playback.paused;
    $('#play').dataset.playing = String(playing);
    $('#play').setAttribute('aria-label', t(playing ? 'pause' : 'play'));
    text('#playback-state', t(playing ? 'playing' : 'paused'));
    text('#dock-title', sourceLabel(state.bridge?.options?.source));
    text('#dock-sub', (state.bridge?.options?.perception || '') === 'pear' ? 'PEAR' : 'MediaPipe');
    text('#latency', s.total_ms === null || s.total_ms === undefined ? ms(s.buffer_ms) : ms(s.total_ms));
    $('#latency').title = t('latency_history');
    const dt = s.control_dt || .02, p = state.playback;
    text('#dock-summary', [t('dock_lookahead', { ms: ms((p.lookahead || 0) * dt * 1000) }),
      p.smoothing ? t('smooth_' + p.smoothing) : t('smooth_0'), t('dock_buffer', { ms: ms((p.extra_buffer || 0) * dt * 1000) })].join(' · '));
    renderControls();
    $('#ghost').checked = state.playback.ghost;
    if (!$('#latency-preview').dataset.pending) $('#latency-preview').checked = state.playback.latency_mode === 'preview';
    $('#follow').checked = state.playback.follow;
    void a;
  }
  // ------------------------------------------------------- tracking controls
  const CONTROLS = {
    lookahead: { max: () => state.session?.lookahead_max || 1, value: () => state.playback.lookahead || state.session?.lookahead_max || 1 },
    smoothing: { max: () => (state.smoothing_levels || [0, 1, 2, 3]).length - 1, value: () => Math.max(0, (state.smoothing_levels || [0, 1, 2, 3]).indexOf(state.playback.smoothing)) },
    'extra-buffer': { max: () => state.max_extra_buffer || 25, value: () => state.playback.extra_buffer || 0 },
  };
  function controlLabel(id, v) {
    const dt = state?.session?.control_dt || .02;
    if (id === 'lookahead') {
      const max = state?.session?.lookahead_max || 0;
      return v >= max ? t('lookahead_full', { ms: ms(v * dt * 1000) }) : t('lookahead_value', { n: v, ms: ms(v * dt * 1000) });
    }
    if (id === 'smoothing') {
      const level = (state?.smoothing_levels || [0, 1, 2, 3])[v] ?? 0;
      const r1 = Math.ceil(3 * level) + 1;
      // preview: the target frame is read K - 1 steps after it was appended (session.smoothing_wait)
      const extra = state?.playback?.latency_mode === 'preview' ? Math.max(0, r1 + 1 - (state.playback.lookahead || 0)) : r1;
      return t('smooth_' + level) + (level ? ' · +' + ms(extra * dt * 1000) : '');
    }
    return ms(v * dt * 1000);
  }
  function controlFill(input) {
    const lo = Number(input.min), hi = Number(input.max);
    input.style.setProperty('--fill', ((Number(input.value) - lo) / Math.max(1, hi - lo) * 100).toFixed(1) + '%');
    text('#' + input.id + '-value', controlLabel(input.id, Number(input.value)));
  }
  function renderControls() {
    for (const [id, c] of Object.entries(CONTROLS)) {
      const input = $('#' + id);
      input.max = String(c.max());
      if (document.activeElement !== input && !input.dataset.pending) input.value = String(c.value());
      controlFill(input);
    }
  }
  function updateControls() {
    const unavailable = controlsUnavailable();
    $$('[data-command]').forEach((button) => { if (!button.dataset.pending) button.disabled = unavailable; });
    const bridgeBusy = !!state?.bridge?.busy;
    ['#source-select', '#root-translation', '#extra-buffer', '#smoothing', '#ghost', '#follow', '#export', '#bridge-retry', '#policy-select', '#lookahead', '#latency-preview'].forEach((selector) => {
      const element = $(selector);
      if (element && !element.dataset.pending) element.disabled = unavailable || (bridgeBusy && ['#source-select', '#root-translation', '#bridge-retry'].includes(selector));
    });
    $$('[data-perception]').forEach((button) => { button.disabled = unavailable || bridgeBusy; });
    const rezero = $('[data-command="rezero"]');
    if (rezero && !rezero.dataset.pending) rezero.disabled = unavailable || state?.bridge?.state !== 'running';
    dropdowns.sync();
  }

  // --------------------------------------------------------------- inspector
  const KEY_METRICS = [
    { key: 'reward', label: 'k_reward', history: 'reward', scale: 100, unit: '%', digits: 0, value: (a) => a.scores.recent },
    { key: 'body', label: 'k_body', history: 'body_error', scale: 100, unit: 'cm', digits: 1, value: (a) => a.errors.body_pos_err },
    { key: 'anchor', label: 'k_anchor', history: null, scale: 180 / Math.PI, unit: '°', digits: 1, value: (a) => a.errors.anchor_ori_err },
    { key: 'joint', label: 'k_joint', history: 'joint_error', scale: 180 / Math.PI, unit: '°', digits: 1, value: (a) => a.errors.joint_pos_err },
  ];
  function agentStatus(a) {
    if (!a) return 'idle';
    if (a.error) return 'error';
    if (mode() === 'fallen') return 'fell';
    return a.frame === null ? 'idle' : 'tracking';
  }
  function renderPolicies() {
    const policies = state.policies || [], current = state.policy || '';
    const key = JSON.stringify([language, policies, current]);
    if (key === policyKey) return;
    policyKey = key;
    $('#policy-select').replaceChildren(...policies.map((p) => Object.assign(new Option(p.name, p.path), { title: p.robot })));
    $('#policy-select').value = current;
  }
  function renderInspector() {
    const a = state.agent;
    renderPolicies();
    text('#selected-name', a?.name || '—');
    text('#selected-model', a ? a.robot + ' · ' + a.kind : '—');
    const status = agentStatus(a);
    text('#selected-state', t(status === 'tracking' ? 'm_' + mode() : status === 'fell' ? 'm_fallen' : status === 'error' ? 'e_error' : 'idle'));
    $('#selected-state').dataset.state = status;
    $('#selected-bar').style.setProperty('--agent-color', a?.color || 'var(--line-strong)');
    const warnings = (a?.warnings || []).filter((w) => translations['w_' + w.code]).map((w) => ({ kind: w.kind, text: t('w_' + w.code, w) }));
    const line = $('#status-line');
    line.dataset.level = warnings.some((w) => w.kind === 'error') ? 'error' : warnings.length ? 'warning' : 'ok';
    text('#status-text', warnings[0]?.text || t(a && a.frame !== null ? 'ok' : 'idle'));
    text('#status-more', warnings.length > 1 ? '+' + (warnings.length - 1) : '');
    line.disabled = warnings.length < 2;
    if (warnings.length < 2) { $('#alerts').hidden = true; line.setAttribute('aria-expanded', 'false'); }
    html('#alerts', warnings.map((w) => '<p class="alert ' + (w.kind === 'error' ? 'error' : 'warning') + '">' + escapeHTML(w.text) + '</p>').join(''));
    const metrics = $('#key-metrics');
    if (metrics.dataset.key !== language) {
      metrics.dataset.key = language;
      html(metrics, KEY_METRICS.map((m) => '<div class="metric" data-metric="' + m.key + '"><dt>' + t(m.label) + '</dt>' +
        '<canvas class="spark" aria-hidden="true"></canvas><dd><span class="metric-value"></span><small>' + m.unit + '</small></dd></div>').join(''));
    }
    for (const m of KEY_METRICS) {
      const row = $('[data-metric="' + m.key + '"]', metrics);
      const value = a ? m.value(a) : null;
      text($('.metric-value', row), value === null || value === undefined ? '—' : format(value, m.digits, m.scale));
      const series = m.history && a?.history?.time ? { x: a.history.time, y: (a.history[m.history] || []).map((v) => v * m.scale) } : null;
      if (series) {
        const ys = series.y.filter(Number.isFinite);
        kit.drawSpark($('canvas', row), { ...series, low: m.key === 'reward' ? 0 : 0, high: m.key === 'reward' ? 100 : Math.max(1e-6, ...ys) }, a.color);
      }
    }
    // latency
    const s = state.session || {};
    const retarget = (s.capture_to_pose_ms || 0) + (s.sample_age_ms || 0);
    const parts = [['l_retarget', retarget, 'part-retarget'], ['l_transport', s.transport_ms || 0, 'part-transport'], ['l_buffer', s.buffer_ms || 0, 'part-buffer']];
    const total = parts.reduce((sum, part) => sum + part[1], 0);
    bars('#latency-bars', parts.map(([label, value, cls]) => ({ id: label, label: t(label), value: ms(value), ratio: total > 0 ? value / total : 0, kind: cls })));
    // stability
    const st = a?.stability || {};
    bars('#stability', [
      { id: 'height', label: t('s_height'), value: st.height_error === undefined ? '—' : cm(st.height_error) + ' / ' + cm(st.height_threshold, 0), ratio: st.height_ratio || 0,
        kind: st.height_exceeded ? 'error' : (st.height_ratio || 0) >= .7 ? 'warning' : '' },
      { id: 'tilt', label: t('s_tilt'), value: st.tilt_error === undefined ? '—' : format(st.tilt_error, 2) + ' / ' + format(st.tilt_threshold, 1), ratio: st.tilt_ratio || 0,
        kind: st.tilt_exceeded ? 'error' : (st.tilt_ratio || 0) >= .7 ? 'warning' : '' },
    ]);
    html('#selected-runtime', facts(a ? [
      ['r_kind', a.kind], ['r_control', ms(a.control_dt * 1000)], ['r_physics', ms(a.physics_dt * 1000, 1) + ' × ' + a.decimation],
      ['r_inference', a.inference?.p95 === null || a.inference?.p95 === undefined ? '—' : ms(a.inference.p95, 2)],
    ] : []));
    html('#runtime', facts([
      ['measured_rtf', format(state.runtime.realtime_factor, 2) + '×'], ['render_rate', format(state.runtime.render_hz, 1) + ' Hz'],
      ['telemetry_rate', state.runtime.update_hz + ' Hz'],
    ]));
    text('#updated-at', t('updated', { time: kit.clock(state.timestamp, language) }));
  }
  function bars(selector, rows) {
    const node = $(selector);
    const key = rows.map((row) => row.id).join(',') + language;
    if (node.dataset.key !== key) {
      node.dataset.key = key;
      node.innerHTML = rows.map((row) => '<div class="bar-row" data-row="' + row.id + '"><div class="bar-heading"><span></span><span class="numeric bar-value"></span></div><div class="meter"><i></i></div></div>').join('');
    }
    rows.forEach((row, index) => {
      const item = node.children[index];
      text($('.bar-heading span', item), row.label);
      text($('.bar-value', item), row.value);
      const fill = $('.meter i', item);
      fill.style.width = (Math.min(1, Math.max(0, row.ratio)) * 100).toFixed(2) + '%';
      fill.className = row.kind || '';
    });
  }

  // ------------------------------------------------------------------ drawer
  function renderDetails() {
    if (!panels.drawer) return;
    const tab = $('[data-tab][aria-selected="true"]')?.dataset.tab;
    const a = state.agent;
    if (tab === 'charts') { drawErrorChart(); drawLatencyChart(); }
    else if (tab === 'joints') {
      html('#joints-head', '<tr>' + ['joint', 'position', 'reference', 'error', 'velocity', 'torque', 'load'].map((key) => '<th scope="col">' + t(key) + '</th>').join('') + '</tr>');
      const query = $('#joint-search').value.toLocaleLowerCase();
      const joints = (a?.joints || []).filter((joint) => joint.name.toLocaleLowerCase().includes(query) || partName(joint.name).includes(query));
      html('#joints-body', joints.length ? joints.map((joint) => {
        const over = joint.violation > 0;
        return '<tr><td title="' + escapeHTML(joint.name) + '">' + escapeHTML(partName(joint.name)) + '</td><td>' + deg(joint.position) + '</td>' +
          '<td>' + (joint.reference === null ? '—' : deg(joint.reference)) + '</td><td' + (over ? ' class="warning"' : '') + '>' + (joint.error === null ? '—' : deg(joint.error)) + '</td>' +
          '<td>' + format(joint.velocity, 1, 180 / Math.PI) + '°/s</td><td>' + (joint.torque === null ? '—' : format(joint.torque, 1) + ' N·m') + '</td>' +
          '<td' + (joint.load >= .95 ? ' class="warning"' : '') + '><span class="load-cell">' + (joint.load === null ? '—' : format(joint.load, 0, 100) + ' %') +
          '<span class="mini-load"><i style="width:' + (Math.min(1, joint.load || 0) * 100).toFixed(0) + '%"></i></span></span></td></tr>';
      }).join('') : '<tr><td colspan="7" class="empty-note">' + t('no_data') + '</td></tr>');
    } else if (tab === 'episodes') {
      html('#episodes-head', '<tr>' + ['episode', 'reason', 'steps', 'mean_reward', 'body_err'].map((key) => '<th scope="col">' + t(key) + '</th>').join('') + '</tr>');
      const rows = state.episodes || [];
      html('#episodes-body', rows.length ? rows.map((row) => '<tr><td>' + row.episode + '</td><td>' + escapeHTML(t('e_' + row.reason) || row.reason) + '</td>' +
        '<td>' + row.steps + '</td><td>' + format(row.mean_reward, 0, 100) + ' %</td><td>' + (row.mean_body_pos_err === undefined ? '—' : cm(row.mean_body_pos_err)) + '</td></tr>').join('') :
        '<tr><td colspan="5" class="empty-note">' + t('no_episodes') + '</td></tr>');
    } else if (tab === 'events') {
      const events = state.events || [];
      html('#events', events.length ? [...events].reverse().map((event) => '<li class="' + (event.kind === 'warning' || event.kind === 'error' ? 'event-warning' : '') + '">' +
        (event.timestamp ? '<time>' + kit.clock(event.timestamp, language) + '</time>' : '') + escapeHTML(event.message) + '</li>').join('') : '<li>' + t('no_events') + '</li>');
    }
  }
  // A time series over the last 6 s: x (s) and y, in the robot's colour.
  function drawSeries(chart, xs, ys, color, digits, fixedLow = 0) {
    if (!chart || !state) return;
    const { width, height, context } = chart;
    const k = rootScale();
    const padding = { left: 40 * k, top: 10 * k, right: 14 * k, bottom: 22 * k };
    const plotWidth = width - padding.left - padding.right, plotHeight = height - padding.top - padding.bottom;
    if (plotWidth <= 0 || plotHeight <= 0) return;
    context.clearRect(0, 0, width, height);
    const grid = cssColor('--chart-grid', '#eef0f2'), label = cssColor('--ink-3', '#8b939c');
    context.font = Math.round(11 * k) + 'px Barlow, sans-serif';
    const points = xs.map((x, i) => [x, ys[i]]).filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
    if (points.length < 2) {
      context.fillStyle = label; context.textAlign = 'center'; context.fillText(t('no_data'), width / 2, height / 2);
      if (chart.tip) chart.tip.hidden = true;
      return;
    }
    const end = points.at(-1)[0], start = Math.max(points[0][0], end - 6), span = Math.max(.1, end - start);
    const visible = points.filter(([x]) => x >= start);
    const raw = Math.max(1e-3, ...visible.map(([, y]) => y));
    const step0 = niceStep(raw - fixedLow, 4);
    const range = stickyRange(chart, fixedLow, Math.ceil(raw / step0 - 1e-9) * step0);
    const low = range.low, high = Math.max(range.high, low + 1e-6), yStep = niceStep(high - low, 4);
    const x = (v) => padding.left + (v - start) / span * plotWidth;
    const y = (v) => padding.top + (1 - (v - low) / (high - low)) * plotHeight;
    const yDigits = Math.max(0, -Math.floor(Math.log10(yStep) + 1e-9));
    context.lineWidth = 1;
    for (let v = low; v <= high + yStep / 2; v += yStep) {
      const p = Math.round(y(v)) + .5;
      context.strokeStyle = grid; context.beginPath(); context.moveTo(padding.left, p); context.lineTo(width - padding.right, p); context.stroke();
      context.fillStyle = label; context.textAlign = 'right'; context.fillText(format(v, yDigits), padding.left - 8 * k, p + 4 * k);
    }
    const tStep = niceStep(span, Math.max(2, Math.floor(plotWidth / (90 * k))));
    const tDigits = Math.max(0, -Math.floor(Math.log10(tStep) + 1e-9));
    context.textAlign = 'center';
    for (let v = Math.ceil(start / tStep - 1e-9) * tStep; v <= end + 1e-9; v += tStep) context.fillText(format(v, tDigits) + ' s', x(v), height - 5 * k);
    context.save();
    context.beginPath(); context.rect(padding.left, padding.top - 2, plotWidth, plotHeight + 4); context.clip();
    context.strokeStyle = color; context.lineWidth = 2 * k; context.lineJoin = 'round';
    context.beginPath();
    visible.forEach(([px, py], i) => (i ? context.lineTo(x(px), y(py)) : context.moveTo(x(px), y(py))));
    context.stroke();
    context.restore();
    const tip = chart.tip;
    if (!tip) return;
    if (chart.pointer === null || chart.pointer < padding.left || chart.pointer > width - padding.right) { tip.hidden = true; return; }
    const at = start + (chart.pointer - padding.left) / plotWidth * span;
    const nearest = visible.reduce((best, point) => (Math.abs(point[0] - at) < Math.abs(best[0] - at) ? point : best), visible[0]);
    html(tip, '<div class="tip-time">' + format(nearest[0], 2) + ' s</div><div class="tip-row"><i style="background:' + color + '"></i><span></span><b>' + format(nearest[1], digits) + '</b></div>');
    tip.hidden = false;
    const left = chart.pointer + 14 * k + (tip.offsetWidth || 160) > width ? chart.pointer - 14 * k - (tip.offsetWidth || 160) : chart.pointer + 14 * k;
    tip.style.transform = 'translate(' + Math.max(4, left) + 'px, ' + (padding.top + 6 * k) + 'px)';
  }
  function drawErrorChart() {
    const a = state?.agent;
    drawSeries(errorChart, a?.history?.time || [], (a?.history?.body_error || []).map((v) => v * 100), a?.color || cssColor('--ink', '#1b1f24'), 1);
  }
  function drawLatencyChart() {
    const h = state?.history || {};
    drawSeries(latencyChart, h.time || [], h.latency_ms || [], cssColor('--ink-2', '#5a626c'), 0);
  }

  // ------------------------------------------------------------------ camera
  function connectCamera() {
    if (camera.closed || (camera.socket && camera.socket.readyState <= 1)) return;
    const socket = camera.socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/api/camera');
    socket.binaryType = 'arraybuffer';
    socket.onmessage = (event) => { camera.delay = 500; receiveCamera(event.data); };
    socket.onclose = () => {
      if (!camera.closed) setTimeout(connectCamera, camera.delay);
      camera.delay = Math.min(camera.delay * 1.6, 5000);
    };
    socket.onerror = () => socket.close();
  }
  // payload: u64 capture stamp (ns), u32 meta length, meta JSON, JPEG
  function parseCamera(buffer) {
    const view = new DataView(buffer);
    const length = view.getUint32(8, true);
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 12, length)));
    return { meta, jpeg: new Uint8Array(buffer, 12 + length) };
  }
  async function receiveCamera(buffer) {
    let parsed;
    try { parsed = parseCamera(buffer); } catch { return; }
    if (camera.decoding) return;  // the newest wins: skip while the previous image decodes
    camera.decoding = true;
    try {
      const bitmap = typeof createImageBitmap === 'function' ? await createImageBitmap(new Blob([parsed.jpeg], { type: 'image/jpeg' })) : null;
      camera.image?.close?.();
      camera.image = bitmap;
      camera.meta = parsed.meta;
      camera.receivedAt = Date.now();
      camera.frames = [...camera.frames.filter((time) => camera.receivedAt - time < 1000), camera.receivedAt];
      camera.fps = camera.frames.length;
      drawCamera();
    } catch { /* a broken image is skipped */ }
    finally { camera.decoding = false; }
  }
  function drawCamera() {
    const box = $('#camera-box');
    const fresh = camera.meta && Date.now() - camera.receivedAt < 1500;
    box.dataset.state = !fresh ? 'none' : camera.meta.tracking ? 'tracking' : 'lost';
    const badge = $('#camera-badge');
    badge.dataset.state = !fresh ? '' : camera.meta.tracking ? 'tracking' : 'lost';
    text(badge, !fresh ? '' : camera.meta.tracking ? t('tracking') : camera.meta.valid ? t('lost') : t('no_person'));
    text('#camera-rate', fresh ? format(camera.fps, 0) + ' fps' : '');
    const canvas = $('#camera');
    const context = canvas.getContext?.('2d');
    if (!fresh || !context || !camera.image) return;
    const { width, height } = camera.image;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width; canvas.height = height;
      box.style.setProperty('--camera-aspect', String(width / height));  // the box follows the video's shape
    }
    context.drawImage(camera.image, 0, 0);
    const meta = camera.meta;
    const accent = meta.tracking ? '#4cc38a' : '#e8a33a';
    const line = Math.max(1.5, width / 320);
    if (overlay.zone) drawZone(context, width, height, line);
    if (overlay.box && meta.bbox) {
      const [x0, y0, x1, y1] = meta.bbox;
      context.strokeStyle = accent; context.lineWidth = line * 1.4;
      context.strokeRect(x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height);
    }
    if (overlay.skeleton && meta.landmarks) {
      const points = meta.landmarks;
      context.lineCap = 'round';
      context.strokeStyle = 'rgba(255, 255, 255, .85)'; context.lineWidth = line * 1.3;
      context.beginPath();
      for (const [a, b] of POSE_CONNECTIONS) {
        const p = points[a], q = points[b];
        if (!p || !q || p[2] < .5 || q[2] < .5) continue;
        context.moveTo(p[0] * width, p[1] * height); context.lineTo(q[0] * width, q[1] * height);
      }
      context.stroke();
      context.fillStyle = accent;
      for (const p of points) {
        if (p[2] < .5) continue;
        context.beginPath(); context.arc(p[0] * width, p[1] * height, line * 1.6, 0, Math.PI * 2); context.fill();
      }
    }
  }
  // the standing zone (x2u-calib): the two lines a person is searched between, the floor quad, the locked person
  function drawZone(context, width, height, line) {
    const zone = state?.bridge?.zone;
    if (!zone?.calibrated || !zone.crop_x) return;
    const color = { LOCKED: '#4cc38a', GRACE: '#e8a33a' }[zone.state] || '#ffffff';
    const present = color !== '#ffffff';
    context.save();
    context.setLineDash([line * 4, line * 3]);
    context.strokeStyle = 'rgba(255, 255, 255, .6)'; context.lineWidth = line;
    context.beginPath();
    for (const x of zone.crop_x) { context.moveTo(x * width, 0); context.lineTo(x * width, height); }
    context.stroke();
    context.setLineDash([]);
    if (zone.quad?.length === 4) {
      context.beginPath();
      zone.quad.forEach(([x, y], i) => (i ? context.lineTo(x * width, y * height) : context.moveTo(x * width, y * height)));
      context.closePath();
      context.globalAlpha = present ? .22 : .1;
      context.fillStyle = color; context.fill();
      context.globalAlpha = 1;
      context.strokeStyle = color; context.lineWidth = line * 1.2; context.stroke();
    }
    if (present && zone.bbox) {
      const [x0, y0, x1, y1] = zone.bbox, pad = line * 3;
      context.setLineDash([line * 2, line * 2]);
      context.strokeStyle = color; context.lineWidth = line;
      context.strokeRect(x0 * width - pad, y0 * height - pad, (x1 - x0) * width + 2 * pad, (y1 - y0) * height + 2 * pad);
    }
    context.restore();
  }
  function applyOverlay() {
    for (const key of Object.keys(overlay)) $('#overlay-' + key).checked = overlay[key];
    document.body.dataset.overlayStatus = overlay.status ? 'on' : 'off';
    drawCamera();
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
    if (state) renderDetails();
  }
  function shortcut(event) {
    if (kit.ignoreShortcut(event)) return;
    if (event.key === '?') { event.preventDefault(); $('#help-dialog').showModal(); return; }
    if (!state) return;
    const commands = { ' ': 'play', r: 'restart', h: 'rezero', g: 'ghost', f: 'follow', c: 'recenter', v: 'camera' };
    const round = state.session?.round;
    if (round && round.trigger !== 'auto') commands.s = round.state === 'running' ? 'round_stop' : 'round_start';
    const name = commands[event.key.toLowerCase()];
    if (name) { event.preventDefault(); event.stopPropagation(); command({ command: name }); }
  }
  async function restartBridge(changes, trigger) {
    const result = await command({ command: 'bridge', ...changes }, trigger);
    if (result) notify(t('switching') + ' ' + sourceLabel(result.message));
    sourceKey = '';
    return result;
  }

  document.addEventListener('click', async (event) => {
    dropdowns.closeOutside(event.target);
    const button = event.target.closest('button');
    if (!button || button.disabled) return;
    const data = button.dataset;
    if (layout.click(button) || importer.click(button)) return;
    if (data.language) {
      language = data.language;
      storage.set('language', language);
      applyLanguage();
    } else if (data.command) {
      await command({ command: data.command }, button);
    } else if (data.perception) {
      if (data.perception !== state?.bridge?.options?.perception) await restartBridge({ perception: data.perception }, button);
    } else if (data.closeDialog) {
      $('#' + data.closeDialog).close();
    } else if (data.tab) {
      if (!panels.drawer) layout.toggle('drawer');
      switchDetail(data.tab);
    } else if (button.id === 'bridge-retry') {
      await restartBridge({}, button);
    } else if (button.id === 'status-line') {
      const open = $('#alerts').hidden;
      $('#alerts').hidden = !open;
      button.setAttribute('aria-expanded', String(open));
    }
  });
  $('#source-select').addEventListener('change', async (event) => {
    const value = event.target.value;
    sourceKey = '';
    if (value === '__video__') { importer.open('video'); render(); return; }
    await restartBridge({ source: value }, event.target);
  });
  $('#policy-select').addEventListener('change', async (event) => {
    const path = event.target.value;
    const choice = (state?.policies || []).find((p) => p.path === path);
    policyKey = '';
    if (!choice || path === state?.policy) { render(); return; }
    notify(t('loading_policy') + ' ' + choice.name);
    const result = await command({ command: 'policy', path }, event.target);
    if (result) notify(t('policy_switched') + ' ' + result.message);
    else render();
  });
  $('#root-translation').addEventListener('change', (event) => restartBridge({ root_translation: event.target.checked }, event.target));
  for (const id of ['ghost', 'follow']) {
    $('#' + id).addEventListener('change', (event) => command({ command: 'settings', [id]: event.target.checked }, event.target));
  }
  for (const id of Object.keys(CONTROLS)) $('#' + id).addEventListener('input', (event) => controlFill(event.target));
  $('#lookahead').addEventListener('change', (event) => {
    const n = Number(event.target.value), max = state?.session?.lookahead_max || 0;
    command({ command: 'settings', lookahead: n >= max ? 0 : n }, event.target);
  });
  $('#smoothing').addEventListener('change', (event) => {
    const levels = state?.smoothing_levels || [0, 1, 2, 3];
    command({ command: 'settings', smoothing: levels[Number(event.target.value)] ?? 0 }, event.target);
  });
  $('#extra-buffer').addEventListener('change', (event) => command({ command: 'settings', extra_buffer: Number(event.target.value) }, event.target));
  $('#latency-preview').addEventListener('change', (event) => command({ command: 'settings', latency_mode: event.target.checked ? 'preview' : 'legacy' }, event.target));
  $$('[data-overlay]').forEach((input) => input.addEventListener('change', () => {
    overlay[input.dataset.overlay] = input.checked;
    storage.set('overlay-' + input.dataset.overlay, input.checked ? 'on' : 'off');
    applyOverlay();
  }));
  $('#joint-search').addEventListener('input', () => state && renderDetails());
  $('#help-open').addEventListener('click', () => $('#help-dialog').showModal());
  $('#export').addEventListener('click', async (event) => {
    event.currentTarget.disabled = true;
    try { kit.download('live-show-' + new Date().toISOString().replace(/[:.]/g, '-') + '.json', await request('/api/report')); }
    catch (error) { notify(error.message, 'error'); }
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
  window.addEventListener('pagehide', () => { camera.closed = true; camera.socket?.close(); });
  window.addEventListener('pageshow', (event) => { if (event.persisted) { camera.closed = false; connectCamera(); } });
  setInterval(drawCamera, 500);  // shows "no image" when the stream stops

  errorChart = kit.attachCanvas($('#error-chart'), () => state && drawErrorChart(), $('#error-chart').parentElement.querySelector('.chart-tip'));
  latencyChart = kit.attachCanvas($('#latency-chart'), () => state && drawLatencyChart(), $('#latency-chart').parentElement.querySelector('.chart-tip'));
  dropdowns.enhance($('#source-select'));
  dropdowns.enhance($('#policy-select'));
  $('#calib-link').href = location.protocol + '//' + (location.hostname || '127.0.0.1') + ':' + CALIB_PORT + '/';
  applyLanguage();
  applyOverlay();
  switchDetail('charts');
  live.connect();
  connectCamera();
  window.LiveShow = { parseCamera, overlay, camera };  // for tests
})();
