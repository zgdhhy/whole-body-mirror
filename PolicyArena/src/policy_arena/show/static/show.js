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
    camera_and_session: ['摄像头与会话状态', 'Camera and session status'], inspector_details: ['策略诊断', 'Policy diagnostics'],
    no_camera: ['没有画面', 'No image'], overlay: ['画面叠加', 'Camera overlays'], person: ['人体识别', 'Person'],
    person_hint_mediapipe: ['MediaPipe：画出识别到的骨架', 'MediaPipe: the detected skeleton'],
    person_hint_pear: ['PEAR：画出识别到的人物框', 'PEAR: the detected person box'],
    record_camera: ['摄像头录制', 'Record camera'], recording: ['录像中', 'Recording'],
    record_unavailable: ['当前浏览器不支持摄像头录像', 'Camera recording is unavailable in this browser'],
    record_live_only: ['使用实时摄像头时可录像', 'Recording is available with a live camera'],
    record_failed: ['摄像头录像失败', 'Camera recording failed'],
    record_target: ['MP4 保存到 recordings 文件夹', 'Save MP4 files to the recordings folder'],
    record_saving: ['正在保存 MP4…', 'Saving MP4…'], record_saved: ['MP4 已保存', 'MP4 saved'],
    record_save_failed: ['录像保存失败', 'Could not save the recording'], record_retry: ['重试保存', 'Retry save'],
    record_dropped: ['未保存的录像太多，已丢弃最早的 {count} 段', 'Too many unsaved recordings: dropped the oldest {count}'],
    source: ['输入源', 'Source'], perception: ['姿态估计', 'Pose model'], root_translation: ['解锁根节点', 'Unlock root node'],
    video_file: ['打开视频…', 'Open video…'], camera_n: ['摄像头 {n}', 'Camera {n}'],
    bridge_failed: ['重定向进程未运行', 'The retargeting process is not running'], retry: ['重新启动', 'Restart'],
    session: ['采集、动捕与重定向状态', 'Capture, mocap and retargeting status'], shaping_head: ['参考整形', 'Reference shaping'],
    session_input: ['采集与重定向', 'Capture and retargeting'], session_latency: ['跟踪时延', 'Tracking latency'],
    config_tab: ['控制面板', 'Control panel'], config_open_title: ['查看和调整实时管线的配置', 'See and tune the live pipeline\'s settings'],
    config_summary: ['实时管线的配置。选中一项查看它做什么、修改后有什么效果；保存后 arena show 与 arena play 都以它启动。',
      'The live pipeline\'s settings. Pick one for what it does and what a change does; once saved, arena show and arena play start with them.'], cfg_pipeline: ['实时管线', 'Live pipeline'], cfg_loading: ['正在读取配置…', 'Reading the settings…'],
    cfg_unavailable: ['配置暂不可用：{m}', 'Settings unavailable: {m}'],
    cfg_apply: ['应用并重启', 'Apply and restart'], cfg_discard: ['放弃', 'Discard'], cfg_revert: ['恢复已保存', 'Revert to saved'],
    cfg_revert_title: ['把所有项恢复为配置文件里保存的值（需要重启的项会进入待应用）', 'Set every item back to the saved file (restart items are staged)'],
    cfg_defaults: ['恢复出厂', 'Factory defaults'], cfg_defaults_title: ['把所有项恢复为内置默认值（需要重启的项会进入待应用；保存后才写入文件）',
      'Set every item to the built-in default (restart items are staged; saving writes the file)'],
    cfg_save: ['保存为默认', 'Save as default'], cfg_saved: ['已保存为默认配置', 'Saved as the default settings'],
    cfg_save_title: ['写入 {path}；arena show 与 arena play 下次启动都用它', 'Writes {path}; arena show and arena play start from it'],
    cfg_status_clean: ['与已保存的配置一致', 'Same as the saved settings'], cfg_status_dirty: ['{n} 项与已保存不同', '{n} differ from the saved settings'],
    cfg_status_pending: ['{n} 项待重启应用', '{n} waiting for a restart'], cfg_status_restarting: ['重定向进程重启中…', 'Retargeting process restarting…'],
    cfg_record: ['画面与记录', 'Image and recording'], cfg_record_summary: ['只作用于这个页面，不写入配置文件。', 'This page only; not saved in the settings.'],
    cfg_on: ['开', 'On'], cfg_off: ['关', 'Off'], cfg_frames: ['{n} 帧 · {ms}', '{n} fr · {ms}'], cfg_full: ['全部 · {ms}', 'Full · {ms}'],
    cfg_stage_of: ['作用于 · {stage}', 'Acts in · {stage}'], cfg_restart_short: ['需重启', 'Restart'], cfg_live_short: ['立即生效', 'Live'],
    cfg_now: ['当前', 'Now'], cfg_staged: ['待应用', 'Staged'], cfg_saved_value: ['已保存', 'Saved'], cfg_default: ['出厂默认', 'Factory default'],
    cfg_effect_of: ['设为 {v}', 'At {v}'], cfg_change_to: ['改为 {v}', 'Changing to {v}'], cfg_up: ['调大', 'Higher'], cfg_down: ['调小', 'Lower'],
    cfg_vs_saved: ['（相对已保存的 {v}）', ' (against the saved {v})'], cfg_unsaved: ['未保存', 'Unsaved'], cfg_scope_show: ['仅 arena show，arena play 用自己的', 'arena show only; arena play keeps its own'],
    cfg_select: ['点选一项查看介绍与修改效果', 'Pick an item for what it does and what a change does'],
    cfg_groups: ['配置分组', 'Setting groups'], cfg_pending_tag: ['待重启', 'Restart'],
    cfg_record_detail: ['摄像头录制把左栏的摄像头画面录成视频，回合结束或暂停时保存到 recordings/。只作用于这个页面，不写入配置文件。',
      'Records the camera image of the left panel; a clip is saved to recordings/ when a round ends or pauses. This page only; not in the settings.'],
    cfg_pending_note: ['修改已暂存。点击下方“应用并重启”后生效，表演会中断几秒。', 'Staged. It takes effect with "Apply and restart" below; the show pauses for a few seconds.'],
    cfg_stage_filter: ['查看作用于这个阶段的配置', 'See the settings acting here'],
    st_policy: ['{name} · 前瞻 {ms}', '{name} · lookahead {ms}'], st_ik: ['IK {ms}', 'IK {ms}'], st_lock_off: ['脚锁关', 'Foot lock off'],
    session_calibration: ['姿态校准', 'Pose calibration'], session_diagnostics: ['运行诊断', 'Run diagnostics'],
    ghost: ['重定向鬼影', 'Retarget ghost'], follow: ['相机跟随', 'Follow camera'], details: ['详细诊断', 'Details'],
    extra_buffer: ['抗抖缓冲', 'Jitter buffer'], smoothing: ['参考平滑', 'Smoothing'],
    smoothing_title: ['提高平滑档位可减少抖动。额外时延取决于平滑模式。', 'Higher levels reduce jitter. Added latency depends on the smoothing mode.'],
    smooth_0: ['不平滑', 'No smoothing'], smooth_1: ['轻度平滑', 'Light smoothing'], smooth_2: ['中度平滑', 'Medium smoothing'], smooth_3: ['强平滑', 'Strong smoothing'],
    latency_preview: ['低时延平滑', 'Low-latency smoothing'],
    latency_preview_title: ['先用已到帧平滑，后续帧到达后在执行前补算，减少等待时间。关闭时等待完整平滑窗口。',
      'Smooth with the available frames and refine them before playback to reduce waiting. When off, wait for the full smoothing window.'],
    smoothing_mode: ['平滑模式', 'Smoothing mode'], smoothing_standard: ['标准平滑', 'Standard smoothing'],
    smoothing_rewrites: ['平滑重算帧数', 'Re-smoothed frames'],
    event_smoothing_mode: ['已切换为{mode}，额外缓冲 {n} 帧', 'Switched to {mode} with {n} extra buffered frames'],
    f_level: ['重力校准', 'Gravity levelling'], f_floor: ['地面高度', 'Floor height'], f_balance: ['重心平衡', 'Balance'],
    lv_off: ['关闭', 'Off'], lv_waiting: ['等待站稳 {p}/{n}', 'Stand still {p}/{n}'], lv_calibrating: ['校准中 {p}/{n}', 'Calibrating {p}/{n}'],
    lv_done: ['前倾 {pitch} · 侧倾 {roll}', 'Lean {pitch} · roll {roll}'],
    lv_tracking: ['持续微调 · 前倾 {pitch} · 侧倾 {roll}', 'Tracking · lean {pitch} · roll {roll}'],
    fl_ankle: ['逐帧贴地', 'Lowest ankle on the floor'], fl_calibrating: ['标定中 {p}/{n}', 'Calibrating {p}/{n}'],
    fl_done: ['已标定 · 腾空 {rise}', 'Calibrated · airborne {rise}'],
    bl_off: ['关闭', 'Off'], bl_none: ['未锁脚', 'No foot locked'],
    ph_double: ['双脚站立', 'Both feet'], ph_gate: ['移重心', 'Weight over'], ph_single: ['单脚站立', 'One foot'], ph_none: ['未锁脚', 'No foot locked'],
    bl_double: ['双脚 · 平移 {shift} · 倾 {lean}', 'Both feet · shift {shift} · lean {lean}'],
    bl_gate: ['移重心 · 平移 {shift} · 倾 {lean}', 'Weight over · shift {shift} · lean {lean}'],
    bl_single: ['单脚 · 平移 {shift} · 倾 {lean}', 'One foot · shift {shift} · lean {lean}'],
    bl_stagger: ['前后差 {cm} cm', 'stagger {cm} cm'],
    play_pause: ['开始 / 暂停 / 继续', 'Start / pause / resume'],
    fullscreen: ['全屏', 'Full screen'], exit_fullscreen: ['退出全屏', 'Exit full screen'], video_progress: ['视频进度', 'Video progress'],
    charts: ['曲线', 'Charts'], joint_diagnostics: ['关节', 'Joints'], episodes: ['运行记录', 'Runs'], joint_search: ['筛选关节', 'Filter joints'],
    error_history: ['身体误差', 'Body error'],
    overview: ['概览', 'Overview'], latency_breakdown: ['时延构成', 'Latency breakdown'], stability: ['跌倒阈值', 'Fall thresholds'], runtime_params: ['运行参数', 'Runtime'],
    mean_error: ['平均身体误差', 'Mean body error'], mean_error_title: ['身体误差的 1 秒移动平均', '1-second moving average of body error'],
    mean_latency: ['平均总体时延', 'Mean total latency'], mean_latency_title: ['最近 6 秒的总体时延平均值', 'Mean total latency over the last 6 seconds'],
    last_six_seconds: ['最近 6 秒', 'Last 6 seconds'],
    open_video: ['播放视频文件', 'Play a video file'], video_hint: ['.mp4、.avi、.mov、.mkv、.webm：按视频自身帧率播放，结束后循环', '.mp4, .avi, .mov, .mkv or .webm, played at its own rate and looped'],
    play_video: ['播放视频', 'Play video'], browse_video: ['选择视频', 'Choose a video'],
    m_waiting: ['等待重定向', 'Waiting for retargeting'], m_stand: ['等待入镜', 'Waiting for a person'],
    header_connecting: ['连接中', 'Connecting'], header_offline: ['重连中', 'Reconnecting'],
    header_stale: ['数据未更新', 'Data stale'], header_loading: ['处理中', 'Working'],
    m_entering: ['正在进入跟踪', 'Entering'], m_live: ['实时跟踪', 'Live'], m_lost: ['人已丢失 · 保持姿态', 'Person lost · holding'],
    m_compute_lost: ['计算端断开', 'Compute end disconnected'],
    h_compute_lost: ['计算端断开：机器人回到出生点站立等待，计算端连上后继续', 'The compute end is disconnected: the robot stands at its spawn point until it is back'],
    f_split: ['状态→指令', 'State → command'], f_held: ['未及时的指令', 'Late commands'],
    m_fallen: ['跌倒 · 即将重置', 'Fell · resetting'], m_error: ['重定向出错', 'Retargeting failed'], m_paused: ['已暂停', 'Paused'],
    h_waiting: ['正在启动重定向进程…', 'Starting the retargeting process…'],
    h_stand: ['机器人站立待命：走进画面，全身可见即开始跟踪', 'Standing by: step into the camera view, whole body visible'],
    h_lost: ['画面里的人丢失了：机器人保持最后的姿态', 'The person is lost: the robot holds the last pose'],
    h_fallen: ['机器人跌倒了，{s} 秒后回到站姿', 'The robot fell; back to the stand in {s} s'],
    h_error: ['重定向进程出错，可在左栏查看原因并重启', 'Retargeting failed. Check the error and restart from the left panel.'],
    tracking: ['跟踪中', 'Tracking'], lost: ['丢失', 'Lost'], no_person: ['未检测到人', 'No person'],
    f_mode: ['状态', 'State'], f_bridge: ['重定向进程', 'Retargeting'], f_camera_fps: ['相机帧率', 'Camera rate'],
    f_accept: ['姿态接受率', 'Poses accepted'], f_retarget: ['采集到姿态', 'Capture to pose'], f_ik: ['逆解耗时', 'IK time'],
    f_frames: ['参考帧率', 'Reference rate'], f_underruns: ['缓冲欠载', 'Buffer underruns'],
    total_latency: ['总体时延', 'Total latency'],
    f_falls: ['跌倒次数', 'Falls'], f_jumps: ['追帧跳转', 'Catch-up jumps'],
    b_camera_wait: ['等待相机 {s} s', 'Waiting for the camera {s} s'],
    b_starting: ['启动中', 'Starting'], b_running: ['运行中', 'Running'], b_stalled: ['无响应', 'Not responding'], b_exited: ['已退出', 'Exited'],
    b_error: ['出错', 'Failed'], b_stopped: ['已停止', 'Stopped'],
    l_retarget: ['采集与重定向', 'Capture and retargeting'], l_transport: ['传输', 'Transport'], l_buffer: ['前瞻与缓冲', 'Lookahead and buffer'],
    k_reward: ['近 1 秒奖励', '1-second reward'], k_anchor: ['躯干朝向误差', 'Torso orientation error'], k_joint: ['关节误差', 'Joint error'],
    s_height: ['高度偏差', 'Height deviation'], s_tilt: ['倾斜偏差', 'Tilt deviation'],
    r_kind: ['策略格式', 'Policy format'], r_control: ['控制周期', 'Control period'], r_physics: ['物理步长 × 抽取', 'Physics step × decimation'],
    r_inference: ['推理 p95', 'Inference p95'], measured_rtf: ['实际仿真倍率', 'Real-time factor'], render_rate: ['场景更新频率', 'Scene update rate'],
    telemetry_rate: ['数据刷新频率', 'Data rate'],
    w_runtime_error: ['运行错误：{detail}', 'Runtime error: {detail}'], w_fall_threshold: ['偏离参考超过跌倒阈值', 'Beyond the fall threshold'],
    w_fall_margin: ['接近跌倒阈值', 'Close to the fall threshold'], w_effort_limit: ['{count} 个关节接近力矩上限', '{count} joints near the torque limit'],
    w_joint_limit: ['{count} 个关节超出限位', '{count} joints beyond their range'], w_inference_budget: ['推理超出控制周期', 'Inference exceeds the control period'],
    ok: ['跟踪正常', 'Tracking normally'], idle: ['等待参考', 'Waiting for a reference'],
    position: ['位置', 'Position'], reference: ['参考', 'Reference'], error: ['误差', 'Error'], torque: ['力矩', 'Torque'], load: ['负载', 'Load'], velocity: ['速度', 'Velocity'],
    episode: ['次', 'Run'], reason: ['结束原因', 'Ended'], steps: ['步数', 'Steps'], mean_reward: ['平均奖励', 'Mean reward'],
    no_episodes: ['还没有运行记录。跌倒或重置后会生成记录。', 'Run records appear after a fall or reset.'],
    // why a run ended (the stage's record_episode reasons)
    e_fell: ['跌倒', 'Fell'], e_reset: ['重置', 'Reset'], e_start: ['开始', 'Start'], e_error: ['错误', 'Error'],
    e_completed: ['完成', 'Completed'], e_recenter: ['回正', 'Recentred'], 'e_round start': ['回合开始', 'Round start'],
    e_removed: ['移除', 'Removed'], e_clip_changed: ['切换片段', 'Clip changed'], e_restarted: ['重新开始', 'Restarted'],
    policy: ['策略', 'Policy'],
    switching: ['正在切换到', 'Switching to'],
    lookahead: ['前瞻', 'Lookahead'], lookahead_value: ['{n} 帧 · {ms}', '{n} fr · {ms}'], lookahead_full: ['全部 · {ms}', 'Full · {ms}'],

    extra_buffer_title: ['在前瞻之外增加等待帧数，减少卡顿时的抖动。', 'Wait for extra frames beyond the lookahead to reduce jitter during stalls.'],
    lookahead_title: ['等待未来参考帧的数量。尚未收到的远端帧用最新一帧填补。', 'Number of future reference frames to wait for. The latest frame fills in for frames still missing.'],
    recenter: ['重置到中心', 'Recenter'], recenter_title: ['重置到中心：机器人回到场景中心的站姿，重新入场', 'Recenter: the robot goes back to its stand at the centre of the scene and enters again'],
    policy_switch: ['切换策略', 'Policy'], loading_policy: ['正在加载策略', 'Loading policy'], policy_switched: ['已切换到策略', 'Switched to policy'],
    zone: ['站位区域', 'Standing zone'], round_start: ['开始表演', 'Start show'], round_stop: ['结束表演', 'End show'], round_key: ['开始 / 结束一轮', 'Start / end a round'],
    r_running: ['表演中 · 第 {n} 轮', 'Playing · round {n}'], r_paused: ['继续表演', 'Resume show'], resume: ['继续', 'Resume'],
    r_wait_zone: ['进入站位区后自动开始', 'Starts automatically in the standing zone'],
    r_uncalibrated: ['站位区待标定', 'Standing zone needs calibration'],
    r_starting: ['正在确认站位…', 'Checking the stand…'], r_over_time: ['上一轮时间到', 'The last round ran out of time'],
    r_over_button: ['上一轮已结束', 'The last round was stopped'], r_respawns: ['复活 {n} 次', '{n} respawns'],
    calib: ['站位标定', 'Zone calibration'],
    calib_title: ['打开站位标定页面', 'Open the zone calibration page'],
    calib_preparing: ['标定服务准备中…', 'Preparing calibration…'],
    calib_ready: ['标定服务已启动', 'Calibration service started'],
    calib_failed: ['无法打开站位标定', 'Could not open zone calibration'],
    calib_route_missing: ['当前演示后台未加载标定接口。请重启演示服务后重试。', 'The Live Show server is missing the calibration endpoint. Restart Live Show and try again.'],
  };
  const POSE_CONNECTIONS = [[0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10], [11, 12], [11, 13], [13, 15],
    [15, 17], [15, 19], [15, 21], [17, 19], [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20], [11, 23], [12, 24], [23, 24],
    [23, 25], [24, 26], [25, 27], [26, 28], [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32]];
  const storage = kit.storage('live-show-');
  let language = storage.get('language') || 'zh';
  let state = null;
  let sourceKey = '';
  let policyKey = '';

  let errorChart = null, latencyChart = null;
  // One person overlay whatever the pose model: MediaPipe gives a skeleton, PEAR a box. The older separate skeleton /
  // box switches: off only if both were off.
  const savedPerson = storage.get('overlay-person');
  const overlay = { person: savedPerson ? savedPerson !== 'off'
    : storage.get('overlay-skeleton') !== 'off' || storage.get('overlay-box') !== 'off',
  zone: storage.get('overlay-zone') !== 'off' };  // the tracking badge is always shown
  const camera = { socket: null, closed: false, delay: 500, image: null, meta: null, receivedAt: 0, frames: [], fps: 0, decoding: false,
    source: null, generation: null, drawn: false };
  const cameraCanvas = $('#camera'), recordOption = $('#record-camera');
  const recordingSupported = typeof MediaRecorder === 'function' && typeof cameraCanvas.captureStream === 'function';
  let recording = null;  // { recorder, source, generation, chunks, flushed }
  let savingRecordings = 0, savedRecordingPath = '';
  /* Clips whose save failed, kept for 重试保存: at most MAX_UNSAVED and about MAX_UNSAVED_BYTES (the oldest dropped,
     with a notice), each tried again by itself after RECORD_RETRY_MS. */
  const unsavedRecordings = [];  // { started, blob, retries, timer }
  const MAX_UNSAVED = 3, MAX_UNSAVED_BYTES = 300 * 1024 * 1024, RECORD_RETRY_MS = [15000, 60000];
  const KEEPALIVE_MAX = 60 * 1024;  // browsers cap keepalive request bodies at 64 KB
  let pageHidden = null;  // 'cached' (bfcache) | 'gone' between pagehide and pageshow
  const heldClips = [];  // clips finished while the page sat in the bfcache: sent on pageshow

  kit.installChrome();
  const t = kit.translator(translations, () => language);
  const smoothingMode = (mode) => t(mode === 'preview' ? 'latency_preview' : 'smoothing_standard');
  const format = (value, digits = 2, factor = 1) => kit.formatNumber(value, digits, factor, language);
  const partName = (name) => kit.partName(name, language);
  const dropdowns = kit.Dropdowns({ floating: true });
  const layout = kit.Panels({ store: storage, t, foldKey: 'folded', foldDefaults: ['latency', 'balance', 'diagnostics', 'stability', 'runtime'], changed: panelChanged });
  const panels = layout.open;
  const live = kit.Live('/api/live', { schema: 1, message: receive, change: connectionStatus });
  const importer = kit.Importer({
    t, store: storage, nativePicker: () => !!state?.config?.native_picker,
    submit: (kind, reference, trigger) => command({ command: 'import', kind, reference }, trigger),
  });

  // ---------------------------------------------------------------- helpers
  const ms = (value, digits = 0) => Number.isFinite(value) ? format(value, digits) + ' ms' : '—';
  const deg = (value, digits = 1) => format(value, digits, 180 / Math.PI) + '°';
  const cm = (value, digits = 1) => format(value, digits, 100) + ' cm';
  function facts(entries) {
    // A long value wraps only between its ' · ' parts.
    const parts = (value) => String(value).split(' · ').map((part) => '<span class="part">' + escapeHTML(part) + '</span>')
      .join('<span class="sep"> · </span>');
    return entries.map(([key, value, cls]) => '<dt>' + escapeHTML(t(key)) + '</dt><dd' + (cls ? ' class="' + cls + '"' : '') + ' title="' +
      escapeHTML(value) + '">' + parts(value) + '</dd>').join('');
  }
  const degText = (value) => format(Math.abs(value ?? 0) < 0.05 ? 0 : value, 1) + '°';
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
    const phase = b.phase || (locked === 2 ? 'double' : locked === 1 ? 'single' : 'none');
    if (phase === 'none') return ['f_balance', t('bl_none')];
    const one = (x) => format(Math.abs(x ?? 0) < 0.05 ? 0 : x, 1);  // no "-0.0"
    const pair = (a, c) => one(a) + ' / ' + one(c);
    const v = { shift: pair(b.fwd_cm, b.side_cm) + ' cm', lean: pair(b.pitch_deg, b.roll_deg) + '°' };
    const stagger = b.square && locked === 2 && Math.abs(b.stagger_cm ?? 0) >= 0.5
      ? ' · ' + t('bl_stagger', { cm: format(b.stagger_cm, 1) }) : '';
    return ['f_balance', t('bl_' + phase, v) + stagger];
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
    if (source === 'ros' || source.startsWith('ros:')) return 'ROS2';
    if (source === 'webcam') return t('camera_n', { n: 0 });
    const value = source.slice(source.indexOf(':') + 1);
    if (source.startsWith('webcam:')) {
      const number = /^(?:\/dev\/video)?(\d+)$/.exec(value)?.[1];
      return number === undefined ? t('camera_head') : t('camera_n', { n: number });
    }
    return value.split('/').pop() || '—';
  }

  // ---------------------------------------------------------- language etc.
  function applyLanguage() {
    kit.applyI18n(t, language);
    $('#scene').title = t('brand');
    html('#shortcuts', kit.shortcutList(t, [['Space', 'play_pause'], ['G', 'ghost'],
      ['F', 'follow'], ['C', 'recenter'], ['V', 'reset_view'], ['S', 'round_key'], ['M', 'fullscreen'], ['?', 'help_key']]));
    sourceKey = '';
    policyKey = '';

    layout.apply();
    renderFullscreen();
    if (state) render();
    drawCamera();
    renderRecordingFeedback();
    dropdowns.sync();
    connectionStatus();
  }
  function panelChanged() { if (state) render(); }
  async function openCalibration(event) {
    const button = event.currentTarget;
    const label = button.querySelector('span');
    const tab = window.open('about:blank', '_blank');
    if (tab) {
      tab.opener = null;
      tab.document.title = t('calib');
      tab.document.body.textContent = t('calib_preparing');
    }
    button.disabled = true;
    button.setAttribute('aria-busy', 'true');
    label.dataset.i18n = 'calib_preparing';
    label.textContent = t('calib_preparing');
    notify(t('calib_preparing'));
    try {
      const { port, started } = await request('/api/calibration', {});
      const url = new URL(`http://${location.hostname}:${port}/`);
      if (started) notify(t('calib_ready'));
      if (!tab) location.assign(url.href);
      else if (!tab.closed) tab.location.replace(url.href);
    } catch (error) {
      tab?.close();
      const message = [404, 405].includes(error.status) ? t('calib_route_missing') : t('calib_failed') + ' · ' + error.message;
      notify(message, 'error');
    } finally {
      label.dataset.i18n = 'calib';
      label.textContent = t('calib');
      button.removeAttribute('aria-busy');
      button.disabled = false;
    }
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
    const status = live.status(!live.unavailable() && state?.runtime.busy);
    const pill = $('#mode-pill');
    pill.dataset.status = status;
    text(pill, t(status === 'live' ? 'm_' + pill.dataset.mode : 'header_' + status));
    updateControls();
    syncRecording();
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
    renderCameraPanel();
    renderSession();
    renderDock();
    renderInspector();
    renderDetails();
    renderConfig();
    updateControls();
    syncRecording();
  }
  function renderMode() {
    const m = state.split?.compute === 'disconnected' ? 'compute_lost' : state.playback.paused ? 'paused' : mode();
    $('#mode-pill').dataset.mode = m;
    const hint = $('#stage-hint');
    const between = manualRound()?.state === 'idle';
    const key = { waiting: 'h_waiting', stand: between ? '' : 'h_stand', lost: 'h_lost', fallen: 'h_fallen', error: 'h_error', compute_lost: 'h_compute_lost' }[m];
    hint.hidden = !key;
    if (key) { text(hint, t(key, { s: '1' })); hint.title = hint.textContent; }
    hint.dataset.level = m === 'error' || m === 'fallen' || m === 'compute_lost' ? 'error' : m === 'lost' ? 'warning' : 'info';
    document.body.dataset.mode = m;
  }
  function manualRound() {
    const round = state?.session?.round;
    return round?.trigger && round.trigger !== 'auto' ? round : null;
  }
  function showPlaying() {
    return state && !state.playback.paused && manualRound()?.state !== 'idle';
  }
  function isLiveCamera(source) {
    return /^(webcam|ros)(:|$)/.test(source || '');
  }
  function renderCameraPanel() {
    const b = state.bridge || {};
    // sources: cameras, the current file, a video picker
    const current = b.options?.source || '';
    recordOption.disabled = !recordingSupported || !isLiveCamera(current);
    recordOption.parentElement.title = t(!recordingSupported ? 'record_unavailable' : recordOption.disabled ? 'record_live_only' : 'record_target');
    const options = (state.cameras || []).map(({ source, name, device }) => [
      source, sourceLabel(source), source.startsWith('ros:') ? device : [name, device].filter(Boolean).join(' · '),
    ]);
    if (current && !options.some(([value]) => value === current)) {
      options.push([current, sourceLabel(current), current.slice(current.indexOf(':') + 1)]);
    }
    options.push(['__video__', t('video_file')]);
    const key = JSON.stringify([language, options, current]);
    if (key !== sourceKey) {
      sourceKey = key;
      $('#source-select').replaceChildren(...options.map(([value, label, detail]) => {
        const option = new Option(label, value);
        if (detail && detail !== label) option.dataset.detail = detail;
        return option;
      }));
      $('#source-select').value = current;
    }
    $$('[data-perception]').forEach((button) => button.setAttribute('aria-pressed', String(button.dataset.perception === b.options?.perception)));
    const personHint = t(b.options?.perception === 'mediapipe' ? 'person_hint_mediapipe' : 'person_hint_pear');
    $('#overlay-person-toggle')?.setAttribute('title', personHint);
    const failed = b.state === 'error' || b.state === 'exited' || b.state === 'stalled';
    $('#bridge-error').hidden = !failed;
    text('#bridge-error-text', b.error || (b.state === 'stalled' ? t('b_stalled') : b.state === 'exited' ? t('b_exited') + (b.returncode !== null ? ' (' + b.returncode + ')' : '') : ''));
  }
  function renderSession() {
    const b = state.bridge || {}, s = state.session || {};
    const cameraWait = b.state === 'running' && b.stats?.camera === 'waiting';  // a live camera's gap: the bridge waits for it
    const bridgeState = (cameraWait ? t('b_camera_wait', { s: Math.round(b.stats.camera_wait_s || 0) }) : t('b_' + (b.state || 'stopped'))) +
      (b.pid ? ' · pid ' + b.pid : '');
    const failed = ['error', 'exited', 'stalled'].includes(b.state);
    const frameMs = (s.control_dt || .02) * 1000;
    const m = mode();
    html('#session-input', facts([
      ['f_mode', t('m_' + m), m === 'live' ? 'good' : m === 'lost' ? 'warn' : m === 'error' || m === 'fallen' ? 'bad' : ''],
      ['f_bridge', bridgeState, b.state === 'running' && !cameraWait ? '' : failed ? 'bad' : 'warn'],
      ['f_camera_fps', format(s.camera_fps, 1) + ' fps'],
      ['f_accept', s.accepted_ratio === null || s.accepted_ratio === undefined ? '—' : format(s.accepted_ratio, 0, 100) + ' %'],
      ['f_retarget', s.capture_to_pose_ms === null || s.capture_to_pose_ms === undefined ? '—' : ms(s.capture_to_pose_ms)],
      ['f_ik', s.ik_ms === null || s.ik_ms === undefined ? '—' : ms(s.ik_ms, 1)],
      ['f_frames', format(s.frame_hz, 0) + ' Hz'],
    ]));
    html('#session-latency', facts([
      ['lookahead', Number.isFinite(s.lookahead) ? t('lookahead_value', { n: s.lookahead, ms: ms(s.lookahead * frameMs) }) : '—'],
      ['smoothing', s.smoothing ? t('smooth_' + s.smoothing) + ' · ' + ms((s.smoothing_frames || 0) * frameMs) : t('smooth_0')],
      ['extra_buffer', ms((s.extra_buffer || 0) * frameMs)],
      ['total_latency', ms(s.total_ms)],
      ['smoothing_mode', smoothingMode(s.latency_mode)],
    ]));
    html('#session-calibration', facts([levelFact(s.level), floorFact(s.floor)]));
    html('#session-balance', facts([balanceFact(s.balance)]));
    html('#session-diagnostics', facts([
      ['f_underruns', String(s.underruns ?? 0), s.underruns ? 'warn' : ''],
      ['f_jumps', String(s.jumps ?? 0)],
      ['f_falls', String(s.falls ?? 0), s.falls ? 'bad' : ''],
      ...(s.latency_mode === 'preview' ? [['smoothing_rewrites', format(s.rewrites, 0)]] : []),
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
    const r = manualRound(), p = state.playback, bridge = state.bridge;
    const idle = r?.state === 'idle';
    const running = r?.state === 'running';
    const playing = showPlaying();
    const action = idle ? 'round_start' : playing ? 'pause' : running ? 'r_paused' : 'resume';
    const play = $('#play');
    play.dataset.command = idle ? 'round_start' : 'play';
    play.dataset.playing = String(playing);
    play.setAttribute('aria-label', t(action));
    play.title = t(action) + ' (Space)';
    play.style.setProperty('--starting', (idle ? Math.round((r.starting || 0) * 100) : 0) + '%');
    text('#play-label', running && playing ? t('r_running', { n: r.count }) : t(action));
    $('#round-stop').hidden = !running;

    const detail = r?.starting != null ? t('r_starting') :
      idle ? (r.zone_trigger ? t('r_wait_zone') : r.trigger === 'zone' ? t('r_uncalibrated') : '') :
      r?.respawns ? t('r_respawns', { n: r.respawns }) : '';
    text('#round-detail', detail || (idle && r.last_stop ? t(r.last_stop === 'time' ? 'r_over_time' : 'r_over_button') : ''));
    const countdown = $('#round-time');
    const left = running && Number.isFinite(r.remaining) ? Math.ceil(r.remaining) : null;
    text(countdown, left === null ? '' : Math.floor(left / 60) + ':' + String(left % 60).padStart(2, '0'));
    countdown.dataset.ending = String(left !== null && left <= 10);
    const source = bridge?.options?.source;
    const title = $('#dock-title');
    text(title, sourceLabel(source));
    title.title = title.textContent;
    renderVideoProgress();
    $('#ghost').checked = p.ghost;
    $('#follow').checked = p.follow;
  }
  function renderVideoProgress() {
    const bridge = state?.bridge;
    const source = bridge?.options?.source;
    const progress = $('#video-progress');
    const preview = camera.meta?.video_pid && camera.meta.video_pid === bridge?.pid && Date.now() - camera.receivedAt < 500;
    const { video_frame, video_frames } = (preview ? camera.meta : bridge?.stats) || {};
    progress.hidden = !(source?.startsWith('video:') && video_frames > 0 && Number.isFinite(video_frame));
    if (!progress.hidden) {
      progress.max = video_frames;
      progress.value = bridge.eos?.reason === 'video_end' && !bridge.eos.looping ? video_frames : video_frame;
    }
  }
  function renderFullscreen() {
    const active = document.body.hasAttribute('data-stage-fullscreen');
    const button = $('#fullscreen');
    const key = active ? 'exit_fullscreen' : 'fullscreen';
    button.setAttribute('aria-pressed', String(active));
    button.setAttribute('aria-label', t(key));
    button.title = t(key) + ' (M)';
    $('use', button).setAttribute('href', active ? '#i-contract' : '#i-expand');
  }
  function setFullscreen(active) {
    document.body.toggleAttribute('data-stage-fullscreen', active);
    renderFullscreen();
    if (state) render();
  }
  async function toggleFullscreen() {
    if (document.fullscreenElement === document.documentElement) {
      await document.exitFullscreen();
    } else if (document.body.hasAttribute('data-stage-fullscreen')) {
      setFullscreen(false);
    } else {
      setFullscreen(true);
      // Keep the scene expanded when the browser cannot enter native full screen.
      try { await document.documentElement.requestFullscreen?.(); } catch {}
    }
  }
  function updateControls() {
    const unavailable = controlsUnavailable();
    $$('[data-command]').forEach((button) => { if (!button.dataset.pending) button.disabled = unavailable; });
    const bridgeBusy = !!state?.bridge?.busy;
    ['#source-select', '#ghost', '#follow', '#export', '#bridge-retry', '#policy-select'].forEach((selector) => {
      const element = $(selector);
      if (element && !element.dataset.pending) element.disabled = unavailable || (bridgeBusy && ['#source-select', '#bridge-retry'].includes(selector));
    });
    updateConfigControls(unavailable);
    $$('[data-perception]').forEach((button) => { button.disabled = unavailable || bridgeBusy; });
    dropdowns.sync();
  }

  // --------------------------------------------------------------- inspector
  function renderOverview(a) {
    const { time: xs = [], body_error: samples = [] } = a?.history || {};
    const ys = [];
    let first = 0, sum = 0, count = 0;
    xs.forEach((x, index) => {
      const sample = samples[index];
      if (Number.isFinite(sample)) { sum += sample; count += 1; }
      while (xs[first] < x - 1) {
        const expired = samples[first++];
        if (Number.isFinite(expired)) { sum -= expired; count -= 1; }
      }
      ys.push(count ? sum / count : null);
    });
    const latest = ys.at(-1);
    text('#mean-error', Number.isFinite(latest) ? cm(latest) : '—');
    const trendStart = xs.findIndex((x) => x >= xs.at(-1) - 6);
    const trend = ys.slice(trendStart).map((v) => Number.isFinite(v) ? v * 100 : null);
    kit.drawSpark($('#mean-error-chart'), { x: xs.slice(trendStart), y: trend, low: 0,
      high: Math.max(1e-6, ...trend.filter(Number.isFinite)) }, a?.color || cssColor('--ink', '#1b1f24'));
    const h = state.history || {};
    const latency = (h.latency_ms || []).filter((value, index) => Number.isFinite(value) && h.time?.[index] >= state.time - 6);
    text('#mean-latency', latency.length ? ms(latency.reduce((sum, value) => sum + value, 0) / latency.length) : '—');
    html('#key-metrics', facts([
      ['k_reward', Number.isFinite(a?.scores.recent) ? format(a.scores.recent, 0, 100) + ' %' : '—'],
      ['k_anchor', Number.isFinite(a?.errors.anchor_ori_err) ? deg(a.errors.anchor_ori_err) : '—'],
      ['k_joint', Number.isFinite(a?.errors.joint_pos_err) ? deg(a.errors.joint_pos_err) : '—'],
    ]));
  }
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
    $('#policy-select').replaceChildren(...policies.map((p) => {
      const option = new Option(p.name, p.path);
      if (p.robot) option.dataset.detail = p.robot;
      return option;
    }));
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
    renderOverview(a);
    const s = state.session || {};
    renderLatency(s);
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
  function renderLatency(session) {
    const parts = {
      retarget: (session.capture_to_pose_ms || 0) + (session.sample_age_ms || 0),
      transport: session.transport_ms || 0,
      buffer: session.buffer_ms || 0,
    };
    const total = parts.retarget + parts.transport + parts.buffer;
    for (const [name, value] of Object.entries(parts)) {
      text('#latency-' + name, ms(value));
      $('.latency-stack > .part-' + name).style.flexBasis = (total > 0 ? 100 * value / total : 0) + '%';
    }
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

  // The event stream and exported report retain the original diagnostics.
  const EVENT_LABELS_ZH = [
    [/^added (.+) (?:agent|actor) '(.+)' on robot '(.+)'$/, (_, kind, name, robot) => '已加载策略 ' + name + '（' + kind + '），机器人 ' + robot],
    [/^added (.+)$/, (_, actor) => '已加载 ' + actor],
    [/^removed '(.+)'$/, (_, actor) => '已移除 ' + actor],
    [/^bridge started \(pid (\d+)\): (.*), (.*)$/, (_, pid, source, model) => '重定向已启动（PID ' + pid + '）· ' + sourceLabel(source) + ' · ' + model],
    [/^bridge ready: (\d+) joints, (.+)$/, (_, count, model) => '重定向已就绪 · ' + count + ' 个关节 · ' + model],
    [/^bridge ended \((-?\d+)\)(.*)$/s, (_, code, detail) => '重定向已退出（代码 ' + code + '）' + detail.replace(/^: /, ' · ')],
    [/^bridge: (?:\[x2u\] camera: )(.+)$/, (_, detail) => '相机配置 · ' + detail],
    [/^bridge: (.+)$/s, (_, detail) => '重定向 · ' + detail],
    [/^round (\d+) started \((button|zone)(?:, (.+) s)?\)$/, (_, n, source, seconds) =>
      '第 ' + n + ' 轮开始 · ' + (source === 'zone' ? '站位触发' : '手动开始') + (seconds ? ' · ' + seconds + ' 秒' : '')],
    [/^round (\d+) over: (time|button)$/, (_, n, reason) => '第 ' + n + ' 轮结束 · ' + (reason === 'time' ? '时间到' : '手动结束')],
    [/^round over \((time|button)\): back to the stand$/, (_, reason) => (reason === 'time' ? '时间到' : '手动结束') + '，机器人回到站姿'],
    [/^person detected: following the stream$/, () => '已检测到人体，开始跟踪'],
    [/^person lost(?: or out of the zone)?: holding the last pose$/, () => '跟踪目标丢失，保持最后姿态'],
    [/^person lost or out of the zone: back to the stand$/, () => '人体丢失或离开站位区，机器人回到站姿'],
    [/^person found again$/, () => '重新检测到人体'],
    [/^the bridge restarted: back to the stand$/, () => '重定向已重启，机器人回到站姿'],
    [/^the bridge is (\w+): back to the stand$/, (_, status) => '重定向' + (status === 'gone' ? '已断开' : t('b_' + status)) + '，机器人回到站姿'],
    [/^recentered: the robot is back on its stand at the centre$/, () => '机器人已回到场景中心'],
    [/^heading re-zeroed$/, () => '朝向已重新校准'],
    [/^lookahead (\d+) frames \((\d+) ms\)/, (_, frames, duration) => '前瞻设为 ' + frames + ' 帧（' + duration + ' ms）'],
    [/^(\d+) frames behind the stream: jumping to it$/, (_, frames) => '落后 ' + frames + ' 帧，已跳转到最新进度'],
    [/^the robot fell \(pelvis (.+) m, tilt (.+)°\): resetting in (.+) s$/, (_, height, tilt, seconds) =>
      '机器人跌倒（骨盆 ' + height + ' m，倾斜 ' + tilt + '°），' + seconds + ' 秒后重置'],
    [/^(.+): fall threshold exceeded at (.+)s in (.+)$/, (_, model, seconds, clip) =>
      model + ' 在 ' + clip + ' 的第 ' + seconds + ' 秒超出跌倒阈值'],
    [/^foot lock off: (.+) has no X2 legs$/, (_, robot) => robot + ' 缺少 X2 腿部配置，已关闭锁脚'],
    [/^switching to (.+) failed: (.+)$/s, (_, name, detail) => '切换到 ' + name + ' 失败 · ' + detail],
    [/^connected to the sim end \((.+), (.+) control\)$/, (_, robot, control) => '仿真端已连接（' + robot + '，' + control + '）'],
    [/^the sim end refused the connection: (.+)$/s, (_, detail) => '仿真端拒绝连接 · ' + detail],
    [/^the sim end was lost and is back: the robot starts again from the origin$/, () => '仿真端已重新连接，机器人从原点开始'],
  ];
  function eventLabel(event) {
    const smoothing = /^latency mode (legacy|preview): (\d+) frames buffered past the lookahead$/.exec(event.message);
    if (smoothing) return t('event_smoothing_mode', { mode: smoothingMode(smoothing[1]), n: smoothing[2] });
    if (language !== 'zh') return event.message;
    for (const [pattern, label] of EVENT_LABELS_ZH) {
      const fields = pattern.exec(event.message);
      if (fields) return label(...fields);
    }
    return ({ error: '运行错误', warning: '运行警告' }[event.kind] || '运行信息') + ' · ' + event.message;
  }
  // ------------------------------------------------- control panel (livecfg: the pipeline's saved settings)
  // The items, their texts and stages come from the server (command config / schema); the values from each state
  // (state.settings: values in effect, staged ones that wait for a restart, saved ones).
  const cfg = { schema: null, loading: false, error: '', built: '', selected: null, preview: null, group: null };
  const L = (text) => (text && (text[language] ?? text.zh)) || '';
  const colon = () => (language === 'zh' ? '：' : ': ');
  const cfgItems = () => cfg.schema?.items || [];
  const cfgItem = (key) => cfgItems().find((item) => item.key === key);
  const cfgSame = (a, b) => (typeof a === 'number' && typeof b === 'number' ? Math.abs(a - b) < 1e-6 : a === b);
  function cfgShown(key) {
    const st = state?.settings;
    if (!st) return undefined;
    return key in st.pending ? st.pending[key] : st.values[key];
  }
  function cfgDirtyKeys() {
    const st = state?.settings;
    return st ? Object.keys(st.saved).filter((key) => key in st.values && !cfgSame(cfgShown(key), st.saved[key])) : [];
  }
  function cfgFormat(item, v) {
    if (v === undefined || v === null) return '—';
    if (item.kind === 'bool') return t(v ? 'cfg_on' : 'cfg_off');
    if (item.kind === 'choice') {
      const choice = item.choices.find((c) => c.value === v);
      return choice ? L(choice.label) : String(v).split('/').pop();
    }
    const frame = (state?.session?.control_dt || .02) * 1000;
    if (item.key === 'lookahead') {
      const max = state?.session?.lookahead_max || item.max;
      return v === 0 || v >= max ? t('cfg_full', { ms: ms(max * frame) }) : t('cfg_frames', { n: v, ms: ms(v * frame) });
    }
    if (v === 0 && item.zero) return L(item.zero);
    if (item.unit === 'frames') return t('cfg_frames', { n: v, ms: ms(v * frame) });
    const scale = item.scale || 1;
    const digits = item.unit === '×' ? 2 : Math.round(item.step * scale * 100) % 100 ? 1 : 0;
    const value = format(v * scale, digits);
    return item.unit === '×' ? '×' + value : item.unit === '°' ? value + '°' : value + ' ' + item.unit;
  }
  // What a value does: bool / choice their own text; a number its direction from ``ref`` (null: at it).
  function cfgEffect(item, v, ref) {
    const e = item.effects || {};
    if (item.kind === 'bool') return L(e[v ? 'on' : 'off']);
    if (item.kind === 'choice') return L(e[String(v)]);
    if (v === 0 && e.zero) return L(e.zero);
    if (ref === undefined || ref === null || cfgSame(v, ref)) return null;
    const up = v > ref;
    return '<b>' + escapeHTML(t(up ? 'cfg_up' : 'cfg_down')) + '</b>' + colon() + escapeHTML(L(e[up ? 'up' : 'down']));
  }
  async function loadConfigSchema(retry = false) {
    if (cfg.loading || cfg.schema || (cfg.error && !retry)) return;  // after a failure: only when the tab is opened again
    cfg.loading = true;
    try {
      const result = await request('/api/command', { command: 'config', action: 'schema' });
      if (!result?.schema?.items) throw new Error(t('no_data'));
      cfg.schema = result.schema;
      if (state && result.state) state.settings = result.state;
      cfg.error = '';
    } catch (error) {
      cfg.error = error.message;
    } finally {
      cfg.loading = false;
      if (state) renderConfig();
    }
  }
  function cfgRow(item) {
    const label = escapeHTML(L(item.label)), id = 'cfg-' + item.key;
    let control;
    if (item.kind === 'bool') {
      control = '<input type="checkbox" role="switch" class="cfg-switch" id="' + id + '" data-cfg="' + item.key + '" aria-label="' + label + '">';
    } else if (item.kind === 'choice') {
      control = '<div class="segmented cfg-seg" role="group" aria-label="' + label + '">' + item.choices.map((c) =>
        '<button type="button" data-cfg="' + item.key + '" data-value="' + escapeHTML(JSON.stringify(c.value)) + '" aria-pressed="false">' +
        escapeHTML(L(c.label)) + '</button>').join('') + '</div>';
    } else {
      control = '<div class="cfg-range"><input type="range" class="range" id="' + id + '" data-cfg="' + item.key + '" min="' + item.min +
        '" max="' + item.max + '" step="' + item.step + '" aria-label="' + label + '"><output for="' + id + '" class="numeric"></output></div>';
    }
    return '<div class="cfg-row" data-key="' + item.key + '" data-stage="' + item.stage + '" data-apply="' + item.apply + '">' +
      '<button type="button" class="cfg-name" data-cfg-select="' + item.key + '"><span>' + label + '</span>' +
      '<i class="cfg-dot" title="' + escapeHTML(t('cfg_unsaved')) + '"></i><i class="cfg-tag">' + escapeHTML(t('cfg_pending_tag')) + '</i></button>' +
      '<div class="cfg-control">' + control + '</div></div>';
  }
  function buildConfig() {
    const key = language + '|' + cfgItems().length;
    if (!cfg.schema || cfg.built === key) return;
    cfg.built = key;
    const groups = cfg.schema.groups;
    if (!cfg.group) cfg.group = groups[0]?.key || null;
    // One group at a time, its items by subgroup.
    html('#cfg-groups', groups.map((group) => {
      const items = cfgItems().filter((item) => item.group === group.key);
      const rows = group.subs.length ? group.subs.map((sub) => {
        const subItems = items.filter((item) => item.sub === sub.key);
        return subItems.length ? '<h4 class="cfg-sub">' + escapeHTML(L(sub.label)) + '</h4>' + subItems.map(cfgRow).join('') : '';
      }).join('') : items.map(cfgRow).join('');
      return '<section class="cfg-group" data-group="' + group.key + '" hidden><header><h3>' + escapeHTML(L(group.label)) + '</h3><p>' +
        escapeHTML(L(group.summary)) + '</p></header>' + rows + '</section>';
    }).join(''));
    const nav = [...groups.map((group) => [group.key, L(group.label)]), ['record', t('cfg_record')]];
    html('#cfg-nav', nav.map(([k, label]) => '<button type="button" data-cfg-group="' + k + '"><span>' + escapeHTML(label) +
      '</span><i class="cfg-nav-count" hidden></i></button>').join(''));
    html('#cfg-flow', cfg.schema.stages.map((stage) => '<li class="cfg-stage" data-stage="' + stage.key + '"><button type="button" data-cfg-stage="' +
      stage.key + '" title="' + escapeHTML(L(stage.summary) + ' · ' + t('cfg_stage_filter')) + '"><b>' + escapeHTML(L(stage.label)) +
      '</b><small id="cfg-st-' + stage.key + '"></small><span class="cfg-count" hidden></span></button></li>').join(''));
    if (!cfgItem(cfg.selected)) cfg.selected = cfgItems().find((item) => item.group === cfg.group)?.key || null;
  }
  function stageStatus(key) {
    const b = state.bridge || {}, s = state.session || {};
    const frame = (s.control_dt || .02) * 1000;
    if (key === 'camera') return sourceLabel(b.options?.source) + (Number.isFinite(s.camera_fps) ? ' · ' + format(s.camera_fps, 0) + ' fps' : '');
    if (key === 'mocap') {
      const model = { pear: 'PEAR', mediapipe: 'MediaPipe' }[b.options?.perception] || '—';
      return model + (Number.isFinite(s.accepted_ratio) ? ' · ' + format(s.accepted_ratio, 0, 100) + ' %' : '');
    }
    if (key === 'retarget') return Number.isFinite(s.ik_ms) ? t('st_ik', { ms: ms(s.ik_ms, 1) }) : '—';
    if (key === 'shaping') {
      const balance = s.balance;
      return !balance ? t('st_lock_off') : t('ph_' + (balance.phase || 'none'));
    }
    return t('cfg_frames', { n: s.lookahead ?? '—', ms: ms((s.lookahead || 0) * frame) });
  }
  function renderConfig() {
    const st = state?.settings;
    const dirty = cfgDirtyKeys();
    const badge = $('#config-badge');
    badge.hidden = !dirty.length;
    text(badge, dirty.length ? String(dirty.length) : '');
    if (!cfg.schema) {
      const empty = $('#cfg-empty');
      if (empty) text(empty, cfg.error ? t('cfg_unavailable', { m: cfg.error }) : t('cfg_loading'));
      if ($('#config-dialog').open) loadConfigSchema();
      return;
    }
    if (!$('#config-dialog').open) return;  // the badge only while the panel is closed
    buildConfig();
    if (!st) return;
    const selected = cfgItem(cfg.selected);
    for (const row of $$('#cfg-groups .cfg-row')) {
      const item = cfgItem(row.dataset.key), value = cfgShown(item.key);
      row.dataset.dirty = String(dirty.includes(item.key));
      row.dataset.pending = String(item.key in st.pending);
      row.dataset.selected = String(item.key === cfg.selected);
      if (item.kind === 'bool') {
        const input = row.querySelector('input');
        if (!input.dataset.pending) input.checked = !!value;
      } else if (item.kind === 'choice') {
        row.querySelectorAll('[data-value]').forEach((button) => button.setAttribute('aria-pressed', String(cfgSame(JSON.parse(button.dataset.value), value))));
      } else {
        const input = row.querySelector('input');
        if (item.key === 'lookahead') input.max = String(state.session?.lookahead_max || item.max);
        if (!input.dataset.pending && !input.dataset.dragging) input.value = String(item.key === 'lookahead' && !value ? input.max : value);
        cfgFill(input, item);
      }
    }
    const counts = {}, pending = {};
    const side = cfg.schema.side || [];  // the side panels' choices (pose model, policy): saved too
    const entry = (key) => cfgItem(key) || side.find((x) => x.key === key);
    for (const key of dirty) { const item = entry(key); if (item) counts[item.stage] = (counts[item.stage] || 0) + 1; }
    for (const key of Object.keys(st.pending)) { const item = cfgItem(key); if (item) pending[item.stage] = true; }
    const record = cfg.group === 'record';
    for (const section of $$('#cfg-groups .cfg-group')) section.hidden = section.dataset.group !== cfg.group;
    $('#cfg-record').hidden = !record;
    const groupCounts = {};
    for (const key of dirty) { const item = cfgItem(key); if (item) groupCounts[item.group] = (groupCounts[item.group] || 0) + 1; }
    for (const button of $$('#cfg-nav [data-cfg-group]')) {
      const key = button.dataset.cfgGroup;
      if (key === cfg.group) button.setAttribute('aria-current', 'true'); else button.removeAttribute('aria-current');
      const count = button.querySelector('.cfg-nav-count');
      count.hidden = !groupCounts[key];
      text(count, String(groupCounts[key] || ''));
    }
    for (const node of $$('#cfg-flow .cfg-stage')) {
      const key = node.dataset.stage;
      node.dataset.active = String(!record && selected?.stage === key);
      node.dataset.pending = String(!!pending[key]);
      const count = node.querySelector('.cfg-count');
      count.hidden = !counts[key];
      text(count, String(counts[key] || ''));
      text('#cfg-st-' + key, stageStatus(key));
    }
    const staged = Object.keys(st.pending).length;
    $('#cfg-apply').hidden = !staged;
    $('#cfg-save').classList.toggle('primary', dirty.length > 0);
    $('#cfg-save').title = t('cfg_save_title', { path: st.path || '' });
    text('#cfg-status', st.restarting ? t('cfg_status_restarting') : [dirty.length ? t('cfg_status_dirty', { n: dirty.length }) : t('cfg_status_clean'),
      staged ? t('cfg_status_pending', { n: staged }) : ''].filter(Boolean).join(' · '));
    $('#cfg-status').dataset.state = st.restarting || staged ? 'pending' : dirty.length ? 'dirty' : 'clean';
    $('#cfg-status').title = dirty.map((key) => L(entry(key)?.label) || key).join(language === 'zh' ? '、' : ', ');
    renderConfigDetail();
  }
  function cfgFill(input, item) {
    const lo = Number(input.min), hi = Number(input.max);
    input.style.setProperty('--fill', ((Number(input.value) - lo) / Math.max(1e-9, hi - lo) * 100).toFixed(1) + '%');
    const output = input.parentElement.querySelector('output');
    const value = cfgSliderValue(input, item);
    text(output, cfgFormat(item, value));
    input.setAttribute('aria-valuetext', output.textContent);
  }
  function cfgSliderValue(input, item) {
    const v = Number(input.value);
    return item.key === 'lookahead' && v >= Number(input.max) ? 0 : v;
  }
  function renderConfigDetail() {
    if (cfg.group === 'record') {
      html('#cfg-detail', '<h3>' + escapeHTML(t('cfg_record')) + '</h3><p class="cfg-intro">' + escapeHTML(t('cfg_record_detail')) + '</p>');
      return;
    }
    const item = cfgItem(cfg.selected), st = state?.settings;
    if (!item || !st) { html('#cfg-detail', '<p class="empty-note">' + escapeHTML(t('cfg_select')) + '</p>'); return; }
    const now = st.values[item.key], saved = st.saved[item.key];
    const staged = item.key in st.pending ? st.pending[item.key] : undefined;
    const preview = cfg.preview?.key === item.key ? cfg.preview.value : undefined;
    const target = preview ?? staged ?? now;
    const stage = cfg.schema.stages.find((x) => x.key === item.stage);
    const changing = preview !== undefined || staged !== undefined;
    let effect = cfgEffect(item, target, saved);
    let head = t(changing ? 'cfg_change_to' : 'cfg_effect_of', { v: cfgFormat(item, target) });
    if (item.kind === 'number' && effect && !(target === 0 && item.effects.zero)) head += t('cfg_vs_saved', { v: cfgFormat(item, saved) });
    if (item.kind !== 'number' || (target === 0 && item.effects.zero)) effect = escapeHTML(effect || '');
    const line = (label, body) => '<p class="cfg-effect"><b>' + escapeHTML(label) + '</b>' + colon() + body + '</p>';
    const effects = effect ? line(head, effect) : line(t('cfg_up'), escapeHTML(L(item.effects.up))) + line(t('cfg_down'), escapeHTML(L(item.effects.down))) +
      (item.effects.zero ? line(cfgFormat(item, 0), escapeHTML(L(item.effects.zero))) : '');
    const values = [['cfg_now', now], ...(staged !== undefined ? [['cfg_staged', staged]] : []), ['cfg_saved_value', saved], ['cfg_default', item.default]];
    html('#cfg-detail', '<h3>' + escapeHTML(L(item.label)) + '</h3>' +
      '<p class="cfg-meta"><span>' + escapeHTML(t('cfg_stage_of', { stage: L(stage?.label) })) + '</span><span class="cfg-apply" data-apply="' +
      item.apply + '">' + escapeHTML(L(cfg.schema.apply[item.apply])) + '</span></p>' +
      '<p class="cfg-intro">' + escapeHTML(L(item.intro)) + '</p>' + effects +
      (staged !== undefined ? '<p class="cfg-note">' + escapeHTML(t('cfg_pending_note')) + '</p>' : '') +
      (item.scope === 'show' ? '<p class="cfg-note quiet">' + escapeHTML(t('cfg_scope_show')) + '</p>' : '') +
      '<dl class="cfg-values">' + values.map(([k, v]) => '<div' + (k === 'cfg_staged' ? ' class="warn"' : '') + '><dt>' + escapeHTML(t(k)) +
        '</dt><dd>' + escapeHTML(cfgFormat(item, v)) + '</dd></div>').join('') + '</dl>');
  }
  function updateConfigControls(unavailable) {
    const restarting = !!state?.settings?.restarting;
    $$('#detail-config [data-cfg], #detail-config [data-cfg-action]').forEach((element) => {
      if (element.dataset.pending) return;
      element.disabled = unavailable || !state?.settings || (restarting && (element.dataset.cfgAction === 'apply' ||
        cfgItem(element.dataset.cfg)?.apply === 'bridge'));
    });
  }
  async function configCommand(payload, trigger) {
    const result = await command({ command: 'config', ...payload }, trigger);
    if (result?.state && state) {
      state.settings = result.state;
      renderConfig();
    }
    return result;
  }
  function cfgSelect(key) {
    const item = cfgItem(key);
    if (!item || (cfg.selected === key && cfg.group === item.group)) return;
    cfg.selected = key;
    cfg.group = item.group;
    cfg.preview = null;
    renderConfig();
  }
  async function cfgSet(key, value, trigger) {
    cfg.preview = null;
    const item = cfgItem(key);
    const result = await configCommand({ action: 'set', key, value }, trigger);
    if (result && item?.apply === 'live') notify(L(item.label) + ' · ' + cfgFormat(item, value));
    if (!result) renderConfig();  // refused: the controls go back to what runs
  }
  const configPanel = $('#detail-config');
  $('#config-open').addEventListener('click', () => {
    const dialog = $('#config-dialog');
    if (!dialog.open) dialog.showModal();
    loadConfigSchema(true);
    if (state) renderConfig();
  });
  configPanel.addEventListener('click', async (event) => {
    const button = event.target.closest('button');
    if (!button) {  // anywhere else on a setting's row (its blank middle, the slider's value) selects it
      const row = event.target.closest('.cfg-row');
      if (row) cfgSelect(row.dataset.key);
      return;
    }
    if (button.disabled) return;
    const data = button.dataset;
    if (data.cfgSelect) cfgSelect(data.cfgSelect);
    else if (data.cfgGroup) {
      cfg.group = data.cfgGroup;
      const first = cfgItems().find((item) => item.group === data.cfgGroup);
      if (first) cfg.selected = first.key;
      cfg.preview = null;
      renderConfig();
    } else if (data.cfgStage) {  // the stage's first setting
      const pick = cfgItems().find((item) => item.stage === data.cfgStage);
      if (pick) cfgSelect(pick.key);
    }
    else if (data.cfg && data.value !== undefined) {
      cfgSelect(data.cfg);
      const value = JSON.parse(data.value);
      if (!cfgSame(value, cfgShown(data.cfg))) await cfgSet(data.cfg, value, button);
    } else if (data.cfgAction) {
      const result = await configCommand({ action: data.cfgAction }, button);
      if (result && data.cfgAction === 'save') notify(t('cfg_saved'));
      if (result && data.cfgAction === 'apply') notify(t('cfg_status_restarting'));
    }
  });
  configPanel.addEventListener('focusin', (event) => {
    const key = event.target.closest('.cfg-row')?.dataset.key;
    if (key) cfgSelect(key);
  });
  configPanel.addEventListener('input', (event) => {
    const input = event.target;
    const item = input.matches('input[type="range"][data-cfg]') && cfgItem(input.dataset.cfg);
    if (!item) return;
    input.dataset.dragging = 'true';
    cfgSelect(item.key);
    cfg.preview = { key: item.key, value: cfgSliderValue(input, item) };
    cfgFill(input, item);
    renderConfigDetail();
  });
  configPanel.addEventListener('change', async (event) => {
    const input = event.target, item = input.dataset?.cfg && cfgItem(input.dataset.cfg);
    if (!item) return;
    delete input.dataset.dragging;
    const value = item.kind === 'bool' ? input.checked : cfgSliderValue(input, item);
    if (!cfgSame(value, cfgShown(item.key))) await cfgSet(item.key, value, input);
    else { cfg.preview = null; renderConfig(); }
  });

  // ------------------------------------------------------------------ drawer
  function renderDetails() {
    if (!panels.drawer || document.body.hasAttribute('data-stage-fullscreen')) return;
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
      html('#episodes-head', '<tr>' + ['episode', 'reason', 'steps', 'mean_reward', 'mean_error'].map((key) => '<th scope="col">' + t(key) + '</th>').join('') + '</tr>');
      const rows = state.episodes || [];
      html('#episodes-body', rows.length ? rows.map((row) => '<tr><td>' + row.episode + '</td><td>' + escapeHTML(reasonLabel(row.reason)) + '</td>' +
        '<td>' + row.steps + '</td><td>' + format(row.mean_reward, 0, 100) + ' %</td><td>' + (row.mean_body_pos_err === undefined ? '—' : cm(row.mean_body_pos_err)) + '</td></tr>').join('') :
        '<tr><td colspan="5" class="empty-note">' + t('no_episodes') + '</td></tr>');
    } else if (tab === 'events') {
      const events = state.events || [];
      html('#events', events.length ? [...events].reverse().map((event) => '<li class="' + (event.kind === 'warning' || event.kind === 'error' ? 'event-warning' : '') + '">' +
        (event.timestamp ? '<time>' + kit.clock(event.timestamp, language) + '</time>' : '') + '<span>' + escapeHTML(eventLabel(event)) + '</span></li>').join('') : '<li>' + t('no_events') + '</li>');
    }
  }
  function reasonLabel(reason) {  // the translator returns the key itself when it has no entry: show the raw reason
    const label = t('e_' + reason);
    return label === 'e_' + reason ? String(reason ?? '') : label;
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
  function renderRecordingFeedback() {
    const feedback = $('#record-feedback');
    const key = savingRecordings ? 'record_saving' : unsavedRecordings.length ? 'record_save_failed' : savedRecordingPath ? 'record_saved' : '';
    feedback.hidden = !key;
    text(feedback, key ? t(key) : '');
    feedback.title = key === 'record_saved' ? savedRecordingPath : '';
    $('#record-retry').hidden = !unsavedRecordings.length;
  }
  async function saveRecording(clip) {
    savingRecordings++;
    renderRecordingFeedback();
    try {
      const params = new URLSearchParams({ started: clip.started });
      const response = await fetch('/api/recordings?' + params, { method: 'POST', body: clip.blob });
      const result = await response.json();
      if (!response.ok || !result.ok) throw new Error(result.error || response.statusText);
      savedRecordingPath = result.path;
    } catch (error) {
      clip.retries ??= 0;
      if (!clip.retries || clip.retries >= RECORD_RETRY_MS.length) notify(t('record_save_failed') + ' · ' + error.message, 'error');
      keepUnsaved(clip);
    } finally {
      savingRecordings--;
      renderRecordingFeedback();
    }
  }
  function keepUnsaved(clip) {
    unsavedRecordings.push(clip);
    let dropped = 0;
    const bytes = () => unsavedRecordings.reduce((sum, item) => sum + item.blob.size, 0);
    while (unsavedRecordings.length > MAX_UNSAVED || (unsavedRecordings.length > 1 && bytes() > MAX_UNSAVED_BYTES)) {
      clearTimeout(unsavedRecordings.shift().timer);
      dropped++;
    }
    if (dropped) notify(t('record_dropped', { count: dropped }), 'error');
    if (unsavedRecordings.includes(clip) && clip.retries < RECORD_RETRY_MS.length) {
      clip.timer = setTimeout(() => retryRecording(clip), RECORD_RETRY_MS[clip.retries++]);
    }
  }
  function retryRecording(clip) {
    const index = unsavedRecordings.indexOf(clip);
    if (index < 0) return;
    unsavedRecordings.splice(index, 1);
    clearTimeout(clip.timer);
    saveRecording(clip);
  }
  function syncRecording() {
    const bridge = state?.bridge, source = bridge?.options?.source, generation = bridge?.generation;
    const active = recordingSupported && recordOption.checked && !camera.closed && isLiveCamera(source) &&
      showPlaying() && bridge.state === 'running' && !bridge.busy && state.split?.compute !== 'disconnected' && !live.unavailable();
    if (recording && (!active || recording.source !== source || recording.generation !== generation)) stopRecording();
    if (active && !recording && camera.drawn && camera.source === source && camera.generation === generation &&
        Date.now() - camera.receivedAt < 1500) startRecording(source, generation);
  }
  function stopRecording() {
    if (!recording) return null;
    const current = recording;
    recording = null;
    $('#recording-indicator').hidden = true;
    if (current.recorder.state !== 'inactive') current.recorder.stop();  // its stop event saves it
    return current;
  }
  /* Leaving the page: the stop event would come too late for an unloaded page, so what the recording has so far is
     sent at once with a keepalive request. Browsers cap those at 64 KB, about a second of video, so in practice a clip
     (and any unsaved one) is lost when the page closes mid-recording. Into the bfcache, the clip is kept and sent on
     pageshow. */
  function leaveRecording(persisted) {
    const current = stopRecording();
    if (!current || persisted || !current.chunks.length) return;
    const blob = new Blob(current.chunks, { type: current.recorder.mimeType || current.chunks[0].type || 'video/webm' });
    if (blob.size > KEEPALIVE_MAX) { console.warn('recording lost on unload:', blob.size, 'bytes'); return; }
    current.flushed = true;  // a stop event that still comes does not send it again
    try {
      fetch('/api/recordings?' + new URLSearchParams({ started: current.started }), { method: 'POST', body: blob, keepalive: true }).catch(() => {});
    } catch { /* gone */ }
  }
  function startRecording(source, generation) {
    let stream;
    try {
      stream = cameraCanvas.captureStream(30);
      const recorder = new MediaRecorder(stream);
      const chunks = [];
      const started = new Date().toISOString();
      const current = { recorder, source, generation, started, chunks, flushed: false };
      recorder.addEventListener('dataavailable', (event) => { if (event.data.size) chunks.push(event.data); });
      recorder.addEventListener('stop', () => {
        if (recording === current) stopRecording();
        stream.getTracks().forEach((track) => track.stop());
        if (current.flushed || !chunks.length) return;
        const type = recorder.mimeType || chunks[0].type || 'video/webm';
        const clip = { started, blob: new Blob(chunks, { type }) };
        if (pageHidden === 'cached') heldClips.push(clip); else saveRecording(clip);
      }, { once: true });
      recorder.addEventListener('error', () => {
        if (recording?.recorder === recorder) {
          recordOption.checked = false;
          stopRecording();
        }
        notify(t('record_failed'), 'error');
      }, { once: true });
      recorder.start(1000);
      recording = current;
      $('#recording-indicator').hidden = false;
    } catch {
      stream?.getTracks().forEach((track) => track.stop());
      recordOption.checked = false;
      notify(t('record_failed'), 'error');
    }
  }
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
    const bridge = state?.bridge;
    try {
      const bitmap = typeof createImageBitmap === 'function' ? await createImageBitmap(new Blob([parsed.jpeg], { type: 'image/jpeg' })) : null;
      camera.image?.close?.();
      camera.image = bitmap;
      camera.meta = parsed.meta;
      camera.source = bridge?.options?.source;
      camera.generation = bridge?.generation;
      camera.drawn = false;
      camera.receivedAt = Date.now();
      camera.frames = [...camera.frames.filter((time) => camera.receivedAt - time < 1000), camera.receivedAt];
      camera.fps = camera.frames.length;
      renderVideoProgress();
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
    const canvas = cameraCanvas;
    const context = canvas.getContext?.('2d');
    if (!fresh || !context || !camera.image) return;
    const { width, height } = camera.image;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width; canvas.height = height;
      box.style.setProperty('--camera-aspect', String(width / height));  // the box follows the video's shape
    }
    const mirror = isLiveCamera(camera.source);
    if (mirror) {
      context.save();
      context.translate(width, 0);
      context.scale(-1, 1);
    }
    context.drawImage(camera.image, 0, 0);
    const meta = camera.meta;
    const accent = meta.tracking ? '#4cc38a' : '#e8a33a';
    const line = Math.max(1.5, width / 320);
    const zone = state?.bridge?.zone;
    const zoneColor = zone?.state === 'LOCKED' ? '#4cc38a' : zone?.state === 'GRACE' ? '#e8a33a' : '';
    if (overlay.zone && zone?.calibrated) drawZone(context, width, height, line, zone, zoneColor);
    const lockedBox = zone?.calibrated && zone.present && zoneColor && zone.bbox;
    const personBox = lockedBox || meta.bbox;
    const skeleton = meta.perception === 'mediapipe' && meta.landmarks;  // else PEAR's (or the zone's) box
    if (overlay.person && !skeleton && personBox) {
      const [x0, y0, x1, y1] = personBox;
      context.strokeStyle = lockedBox ? zoneColor : accent;
      context.lineWidth = line * 1.4;
      context.strokeRect(x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height);
    }
    if (overlay.person && skeleton) {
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
    if (mirror) context.restore();
    camera.drawn = true;
    syncRecording();
  }
  // Standing zone: search limits and floor outline.
  function drawZone(context, width, height, line, zone, zoneColor) {
    if (!zone.crop_x) return;
    const color = zoneColor || '#ffffff';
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
      context.globalAlpha = zoneColor ? .22 : .1;
      context.fillStyle = color; context.fill();
      context.globalAlpha = 1;
      context.strokeStyle = color; context.lineWidth = line * 1.2; context.stroke();
    }
    context.restore();
  }
  function applyOverlay() {
    for (const key of Object.keys(overlay)) $('#overlay-' + key).checked = overlay[key];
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
    if (event.key === 'Escape' && !document.fullscreenElement && document.body.hasAttribute('data-stage-fullscreen')) {
      setFullscreen(false);
      $('#fullscreen').focus({ preventScroll: true });
      return;
    }
    if (kit.ignoreShortcut(event)) return;
    if (event.key === '?') { event.preventDefault(); $('#help-dialog').showModal(); return; }
    if (!state) return;
    if (event.key.toLowerCase() === 'm') { event.preventDefault(); toggleFullscreen(); return; }
    if (event.key === ' ') { event.preventDefault(); event.stopPropagation(); $('#play').click(); return; }
    const commands = { g: 'ghost', f: 'follow', c: 'recenter', v: 'camera' };
    const round = manualRound();
    if (round) commands.s = round.state === 'running' ? 'round_stop' : 'round_start';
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
  recordOption.addEventListener('change', syncRecording);
  $('#record-retry').addEventListener('click', () => [...unsavedRecordings].forEach(retryRecording));
  for (const id of ['ghost', 'follow']) {
    $('#' + id).addEventListener('change', (event) => command({ command: 'settings', [id]: event.target.checked }, event.target));
  }
  $$('[data-overlay]').forEach((input) => input.addEventListener('change', () => {
    overlay[input.dataset.overlay] = input.checked;
    storage.set('overlay-' + input.dataset.overlay, input.checked ? 'on' : 'off');
    applyOverlay();
  }));
  $('#joint-search').addEventListener('input', () => state && renderDetails());
  $('#help-open').addEventListener('click', () => $('#help-dialog').showModal());
  $('#fullscreen').addEventListener('click', toggleFullscreen);
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement && document.body.hasAttribute('data-stage-fullscreen')) setFullscreen(false);
  });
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
    try {
      const sceneDocument = $('#scene').contentDocument;
      sceneDocument.addEventListener('keydown', shortcut, true);
      sceneDocument.addEventListener('pointerdown', dropdowns.closeAll, true);
    } catch {}
  });
  for (const rail of $$('[data-scroll-progress]')) {
    const panel = $('#' + rail.dataset.scrollProgress);
    const updateProgress = () => {
      const range = panel.scrollHeight - panel.clientHeight;
      rail.hidden = panel.clientHeight === 0 || range <= 0;
      const ratio = rail.hidden ? 0 : Math.min(1, Math.max(0, panel.scrollTop / range));
      rail.style.setProperty('--scroll-progress', (ratio * 100) + '%');
    };
    panel.addEventListener('scroll', updateProgress, { passive: true });
    if (typeof ResizeObserver !== 'undefined') {
      const observer = new ResizeObserver(updateProgress);
      observer.observe(panel);
      observer.observe(panel.firstElementChild);
    }
    updateProgress();
  }
  window.addEventListener('pagehide', (event) => {
    pageHidden = event.persisted ? 'cached' : 'gone';
    camera.closed = true;
    leaveRecording(event.persisted);
    camera.socket?.close();
  });
  window.addEventListener('pageshow', (event) => {
    pageHidden = null;
    heldClips.splice(0).forEach(saveRecording);
    if (event.persisted) { camera.closed = false; connectCamera(); }
  });
  setInterval(drawCamera, 500);  // shows "no image" when the stream stops

  errorChart = kit.attachCanvas($('#error-chart'), () => state && drawErrorChart(), $('#error-chart').parentElement.querySelector('.chart-tip'));
  latencyChart = kit.attachCanvas($('#latency-chart'), () => state && drawLatencyChart(), $('#latency-chart').parentElement.querySelector('.chart-tip'));
  dropdowns.enhance($('#source-select'));
  dropdowns.enhance($('#policy-select'), 'right');
  $('#calib-link').addEventListener('click', openCalibration);
  applyLanguage();
  applyOverlay();
  switchDetail('charts');
  live.connect();
  connectCamera();
  window.LiveShow = { parseCamera, overlay, camera };  // for tests
})();
