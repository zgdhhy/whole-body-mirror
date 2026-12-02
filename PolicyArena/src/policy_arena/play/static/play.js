/* Wall game page ("墙来了").
   State: /api/live (4 Hz). Camera: /api/camera (binary, as the show). The robot's outline on the wall: /api/play/view
   (25 Hz). Rendering rule: the DOM is built once; every state tick only changes what changed. Lists are rebuilt only
   when their data key changes (focus restored by data-key); popovers and menus live on <body> and survive ticks. */
(function () {
  'use strict';
  const kit = window.ArenaKit;
  const { $, $$, escapeHTML, text, notify } = kit;
  const store = kit.storage('wall-game-');

  const LEVELS = { all: '全部', easy: '简单', normal: '普通', hard: '困难' };
  const SPEED_NAMES = { slow: '慢', normal: '中', fast: '快' };
  const GRADES = { perfect: '完美', great: '很好', pass: '通过', crash: '撞墙' };
  const MODES = { waiting: '等待重定向', stand: '等待玩家入画', entering: '进入跟踪', live: '正在跟踪', fallen: '机器人摔倒' };
  const POSE = [[0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10], [11, 12], [11, 13], [13, 15], [15, 17], [15, 19],
    [15, 21], [17, 19], [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20], [11, 23], [12, 24], [23, 24], [23, 25], [24, 26],
    [25, 27], [26, 28], [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32]];  // MediaPipe's 33 landmarks (the show's)
  const MAX_DILATE = 20;
  const PANEL_MS = 800;  // the panel opens / folds in this long
  const CAMERA_MS = 2200;  // the camera turns round the robot in this long (slow: a fast half circle makes one dizzy)
  const STARS = { perfect: 3, great: 2, pass: 1, crash: 0 };  // the report's stars per grade
  const PART_NAMES = { head: '头', torso: '躯干', left_arm: '左臂', right_arm: '右臂', left_leg: '左腿', right_leg: '右腿' };
  const VERDICTS = { perfect: '金牌！每一面墙都干净利落。', great: '银牌！离金牌只差一点点。', pass: '铜牌到手，姿势再贴合一点就能升银牌。',
    crash: '别灰心：看到空隙先摆好姿势，再等墙过来。' };
  const TABS = ['mocap', 'play', 'capture'];  // warm up, play; making walls last
  // each page's own logo, name and colour (the brand, the tab title, the favicon)
  const PAGES = { mocap: { name: '跟我动', logo: 'p-warm', color: '#2f9467' }, play: { name: '墙来了', logo: 'p-wall', color: '#e27440' },
    capture: { name: '造墙', logo: 'p-make', color: '#c8423a' } };

  let state = null;
  const ui = {
    tab: TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : TABS.includes(store.get('tab')) ? store.get('tab') : 'mocap',
    pick: store.get('pick') === 'hole' ? 'hole' : 'random',
    mocapAuto: store.get('mocap-auto') === true,  // the warm-up's auto start (站定开始)
    level: LEVELS[store.get('level')] ? store.get('level') : 'all',
    libFilter: LEVELS[store.get('lib-filter')] ? store.get('lib-filter') : 'all',
    speed: SPEED_NAMES[store.get('speed')] ? store.get('speed') : 'normal',
    count: Math.min(20, Math.max(1, Number(store.get('count')) || 5)),
    hole: store.get('hole') || null,
    dilate: Math.min(MAX_DILATE, Math.max(0, Number(store.get('dilate') ?? 5))),
    pickLevel: ['easy', 'normal', 'hard'].includes(store.get('pick-level')) ? store.get('pick-level') : 'normal',
    picks: [], review: 0, captureKey: undefined,
    splashFor: null, gameWas: null,
    fresh: new Map(),  // hole id -> time saved (marked "新" for a while)
    pip: store.get('pip') === 'large' ? 'large' : 'small',
    recordArmed: store.get('record-armed') === 'on',
    kind: store.get('kind') === 'ranked' ? 'ranked' : 'match',  // the next round: a match or a ranked one
    player: store.get('player') || '',
    applied: undefined, moving: false,  // the panel as shown (open / folded), a fold or a camera move running
    panel: store.get('panel') !== 'closed', flow: null,  // red dot: a game or a capture records the camera by itself
    // One person overlay whatever the pose model (MediaPipe: a skeleton, PEAR: a box); the older separate skeleton / box
    // switches: off only if both were off.
    overlay: { person: store.get('overlay-person') ? store.get('overlay-person') !== 'off'
      : store.get('overlay-skeleton') !== 'off' || store.get('overlay-box') !== 'off', zone: store.get('overlay-zone') !== 'off' },
  };

  kit.installChrome();
  const SCHEMA = 5;  // web.py SCHEMA_VERSION: a page newer or older than the server says so instead of misbehaving
  const live = kit.Live('/api/live', { message: receive, change: renderLink });

  // =================================================================== helpers
  const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : '—');
  const lvName = (l) => LEVELS[l] || l;
  const levelOf = (id) => String(id || '').split('/')[0];
  const holes = () => state?.holes || [];
  const holeById = (id) => holes().find((h) => h.id === id);
  const holeUrl = (id) => {
    const h = holeById(id);
    return '/api/play/hole/' + String(id).split('/').map(encodeURIComponent).join('/') + '.png' + (h ? '?v=' + Math.round(h.mtime || 0) : '');
  };
  function pretty(name) {  // pose-20261125-210848-0100 -> 11/25 21:08 · 第 100 帧
    const m = /^pose-\d{4}(\d{2})(\d{2})-(\d{2})(\d{2})\d{2}-0*(\d+)(?:-(\d+))?$/.exec(name || '');
    return m ? `${m[1]}/${m[2]} ${m[3]}:${m[4]} · 第 ${m[5]} 帧${m[6] ? ' (' + m[6] + ')' : ''}` : (name || '—');
  }
  const prettyId = (id) => pretty(holeById(id)?.name || String(id).split('/')[1]);
  function short(name) {  // for tiles: 22:19 · #220
    const m = /^pose-\d{8}-(\d{2})(\d{2})\d{2}-0*(\d+)/.exec(name || '');
    return m ? m[1] + ':' + m[2] + ' · #' + m[3] : (name || '—');
  }
  function gradeOf(score) {
    for (const g of state?.game?.grades || []) if (score >= g.min) return g.grade;
    return 'crash';
  }
  /* The warm-up's auto start is armed on the server while the switch is on and the warm-up page is shown (another page
     must not start a warm-up when someone stands in the zone); told again when the server forgot (a restart). */
  let autoSent = null;
  function syncAuto() {
    const want = ui.mocapAuto && ui.tab === 'mocap';
    const has = (state?.mocap?.auto?.state || 'off') !== 'off';
    if (!state || want === has) { autoSent = null; return; }
    if (autoSent && autoSent.want === want && performance.now() - autoSent.at < 2000) return;  // asked, the answer on its way
    autoSent = { want, at: performance.now() };
    command({ command: 'mocap_auto', on: want });
  }
  function renderGradeTicks() {  // the fit bar's lines where the grades begin (the server's thresholds)
    for (const g of state?.game?.grades || []) {
      const tick = document.querySelector('.fit-bar [data-tick="' + g.grade + '"]');
      if (tick) tick.style.setProperty('--at', g.min + '%');
    }
  }
  const isLiveCamera = (s) => /^(webcam|ros)(:|$)/.test(s || '');
  function sourceName(s) {
    if (!s) return '—';
    if (s.startsWith('ros')) return 'ROS2 相机';
    const v = s.slice(s.indexOf(':') + 1);
    if (s.startsWith('webcam:')) return '摄像头 ' + (/(\d+)$/.exec(v)?.[1] ?? v);
    if (s.startsWith('replay:')) return '回放 · ' + v.split('/').pop();
    if (s.startsWith('video:')) return '视频 · ' + v.split('/').pop();
    return s;
  }
  function attr(el, name, value) {
    const v = String(value);
    if (el.getAttribute(name) !== v) el.setAttribute(name, v);
  }
  function show(el, visible) { if (el.hidden === visible) el.hidden = !visible; }
  function disable(el, off) {  // a button with a request in flight stays disabled
    const want = !!off || el.dataset.pending === 'true';
    if (el.disabled !== want) el.disabled = want;
  }
  /* Rebuild ``container`` only when ``key`` changed; keeps the focused element (by data-key) focused. */
  function patch(container, key, build) {
    if (container.dataset.renderKey === key) return false;
    const focused = container.contains(document.activeElement) ? document.activeElement.closest('[data-key]')?.dataset.key : null;
    container.innerHTML = build();
    container.dataset.renderKey = key;
    if (focused != null) container.querySelector('[data-key="' + CSS.escape(focused) + '"]')?.focus({ preventScroll: true });
    return true;
  }
  /* Swap an image without a blank frame: load the new one first, keep only the newest request. */
  function swapImage(img, url) {
    if (!url) { img.removeAttribute('src'); delete img.dataset.want; return; }
    if (img.dataset.want === url) return;
    img.dataset.want = url;
    const next = new Image();
    next.onload = () => { if (img.dataset.want === url) img.src = url; };
    next.onerror = () => { if (img.dataset.want === url) img.removeAttribute('src'); };
    next.src = url;
  }
  async function command(payload, trigger) {
    if (trigger) { trigger.dataset.pending = 'true'; trigger.disabled = true; trigger.setAttribute('aria-busy', 'true'); }
    try { return await kit.request('/api/command', payload); }
    catch (error) { notify(error.message, 'error'); return null; }
    finally {
      if (trigger) { delete trigger.dataset.pending; trigger.disabled = false; trigger.removeAttribute('aria-busy'); }
      render();
    }
  }
  function confirmDialog({ title, body, ok = '确定', danger = false }) {
    const dialog = $('#confirm-dialog');
    text('#confirm-title', title);
    text('#confirm-text', body || '');
    const button = $('#confirm-ok');
    text(button, ok);
    button.classList.toggle('danger', danger);
    dialog.returnValue = '';
    dialog.showModal();
    button.focus();
    return new Promise((resolve) => dialog.addEventListener('close', () => resolve(dialog.returnValue === 'ok'), { once: true }));
  }

  // ----------------------------------------------------- floating layers
  /* Place ``layer`` (position: fixed) under ``anchor``, flipped above when there is no room, inside the viewport. */
  function place(layer, anchor, align = 'left') {
    const r = anchor.getBoundingClientRect(), vw = document.documentElement.clientWidth, vh = document.documentElement.clientHeight;
    const margin = 8, gap = 6;
    layer.style.maxHeight = '';
    const width = layer.offsetWidth, height = layer.offsetHeight;
    let left = align === 'right' ? r.right - width : r.left;
    left = Math.max(margin, Math.min(left, vw - width - margin));
    const below = vh - r.bottom - gap - margin, above = r.top - gap - margin;
    const up = height > below && above > below;
    layer.style.left = left + 'px';
    layer.style.top = (up ? Math.max(margin, r.top - gap - Math.min(height, above)) : r.bottom + gap) + 'px';
    layer.style.maxHeight = Math.max(120, up ? above : below) + 'px';
  }
  const layers = [];  // open layers, newest last: Escape / outside clicks close the newest
  function Layer(el, anchor, { align = 'left', onClose = () => {} } = {}) {
    const layer = {
      el, anchor,
      get open() { return !el.hidden; },
      show() {
        if (!el.hidden) return;
        el.hidden = false;
        attr(anchor, 'aria-expanded', true);
        place(el, anchor, align);
        layers.push(layer);
      },
      hide(focusAnchor = false) {
        if (el.hidden) return;
        el.hidden = true;
        attr(anchor, 'aria-expanded', false);
        layers.splice(layers.indexOf(layer), 1);
        onClose();
        if (focusAnchor) anchor.focus({ preventScroll: true });
      },
      toggle() { layer.open ? layer.hide() : layer.show(); },
      reposition() { if (!el.hidden) place(el, anchor, align); },
    };
    return layer;
  }
  document.addEventListener('pointerdown', (event) => {
    for (const layer of [...layers].reverse()) {
      if (layer.el.contains(event.target) || layer.anchor.contains(event.target)) break;
      layer.hide();
    }
  }, true);
  window.addEventListener('resize', () => layers.forEach((l) => l.reposition()));
  document.addEventListener('scroll', (event) => {
    for (const layer of [...layers]) if (!layer.el.contains(event.target) && event.target.contains?.(layer.anchor)) layer.reposition();
  }, { capture: true, passive: true });

  /* A listbox menu on a button. ``items()`` -> [{value, label, detail?, disabled?}]; refresh() while open keeps it
     open and keeps the focused option (state ticks never close it). */
  function Menu(button, { items, value, choose, align = 'left' }) {
    const list = document.createElement('ul');
    list.className = 'menu';
    list.setAttribute('role', 'listbox');
    list.hidden = true;
    document.body.appendChild(list);
    const layer = Layer(list, button, { align });
    function build() {
      const all = items(), current = value();
      const key = JSON.stringify([all, current]);
      if (list.dataset.renderKey === key) return;
      const focused = list.contains(document.activeElement) ? document.activeElement.dataset.value : null;
      list.innerHTML = all.length ? all.map((it) => '<li role="option" tabindex="-1" data-value="' + escapeHTML(it.value) + '" aria-selected="' +
        (it.value === current) + '"' + (it.disabled ? ' aria-disabled="true"' : '') + '><span>' + escapeHTML(it.label) + '</span>' +
        (it.detail ? '<small>' + escapeHTML(it.detail) + '</small>' : '') + '</li>').join('') : '<li aria-disabled="true">没有可选项</li>';
      list.dataset.renderKey = key;
      list.style.minWidth = button.offsetWidth + 'px';
      if (focused != null) list.querySelector('[data-value="' + CSS.escape(focused) + '"]')?.focus({ preventScroll: true });
      layer.reposition();
    }
    function pick(li) {
      if (!li || li.getAttribute('aria-disabled') === 'true') return;
      layer.hide(true);
      if (li.dataset.value !== value()) choose(li.dataset.value);
    }
    button.addEventListener('click', () => {
      if (layer.open) { layer.hide(); return; }
      build();
      layer.show();
      (list.querySelector('[aria-selected="true"]') || list.querySelector('[role="option"]'))?.focus({ preventScroll: true });
    });
    button.addEventListener('keydown', (event) => {
      if (['ArrowDown', 'ArrowUp'].includes(event.key) && !layer.open) { event.preventDefault(); button.click(); }
    });
    list.addEventListener('click', (event) => pick(event.target.closest('li')));
    list.addEventListener('keydown', (event) => {
      const options = $$('[role="option"]:not([aria-disabled="true"])', list);
      const i = options.indexOf(document.activeElement);
      if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) {
        event.preventDefault();
        const next = event.key === 'Home' ? 0 : event.key === 'End' ? options.length - 1 : Math.max(0, Math.min(options.length - 1, i + (event.key === 'ArrowDown' ? 1 : -1)));
        options[next]?.focus();
      } else if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); pick(document.activeElement.closest('li')); }
      else if (event.key === 'Tab') layer.hide();
      else if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); layer.hide(true); }
    });
    return { refresh() { if (layer.open) build(); }, layer };
  }

  // ===================================================================== state
  function receive(incoming) {
    state = incoming;
    ui.stale = incoming.schema_version !== SCHEMA;
    render();
    if (!ui.framed) {  // a server (re)connected: tell it where the robot goes and from which side
      ui.framed = true;
      frameSent = null;
      scheduleFrame(0);
    }
  }
  function render() {
    attr(document.body, 'data-tab', ui.tab);
    renderPageName();
    if (!state) return;
    document.body.dataset.phase = 'ready';
    attr(document.body, 'data-pick', ui.pick);
    renderGradeTicks();
    syncAuto();
    attr(document.body, 'data-kind', ui.kind);
    attr(document.body, 'data-recording', state.capture.state === 'recording');
    for (const tab of $$('.mode-switch [data-tab]')) attr(tab, 'aria-selected', tab.dataset.tab === ui.tab);
    for (const id of [...ui.fresh.keys()]) if (Date.now() - ui.fresh.get(id) > 15000) ui.fresh.delete(id);
    renderLink();
    renderStage();
    renderPlay();
    renderCapture();
    renderPanel();
    renderDock();
    renderOverlays();
    syncRecording();
  }

  let pageShown = null;
  function renderPageName() {
    if (pageShown === ui.tab) return;
    pageShown = ui.tab;
    const page = PAGES[ui.tab];
    text('#brand-name', page.name);
    $('#brand-logo').setAttribute('href', '#' + page.logo);
    document.title = page.name;
    // the favicon: the page's logo in white on its colour
    const art = document.getElementById(page.logo).innerHTML.replaceAll('currentColor', '#fff');
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect width="24" height="24" rx="5.5" fill="' + page.color +
      '"/><g transform="translate(2.4 2.4) scale(.8)">' + art + '</g></svg>';
    let icon = document.querySelector('link[rel="icon"]');
    if (!icon) { icon = document.createElement('link'); icon.rel = 'icon'; document.head.appendChild(icon); }
    icon.href = 'data:image/svg+xml,' + encodeURIComponent(svg);
  }

  // ---------------------------------------------------------- link (top bar)
  function tracking() {
    const b = state?.bridge, s = state?.session;
    if (!b || !s) return ['连接中', 'wait'];
    if (b.state === 'error' || (b.state === 'exited' && b.returncode)) return ['重定向出错', 'bad'];
    if (b.busy || b.state === 'starting') return ['重定向启动中', 'wait'];
    if (b.state === 'stalled') return ['重定向无响应', 'bad'];
    if (b.state === 'running' && b.stats?.camera === 'waiting') return ['等待相机 ' + Math.round(b.stats.camera_wait_s || 0) + ' 秒', 'bad'];  // unplugged / restarting
    if (state.agent?.error) return ['策略出错', 'bad'];
    if (s.round !== 'running' && s.mode !== 'fallen') return ['待命', 'idle'];  // between rounds the robot stands still
    if (s.mode === 'live' && s.lost) return ['看不到玩家', 'wait'];
    return [MODES[s.mode] || s.mode, s.mode === 'live' ? 'live' : s.mode === 'fallen' ? 'bad' : 'wait'];
  }
  const sourceMenu = Menu($('#source-button'), {
    items: () => {
      const current = state?.bridge?.options?.source || '';
      const list = (state?.cameras || []).map((c) => ({ value: c.source, label: c.source.startsWith('ros') ? 'ROS2 相机' : c.name, detail: c.device }));
      if (current && !list.some((c) => c.value === current)) list.unshift({ value: current, label: sourceName(current), detail: '当前输入（命令行指定）' });
      return list;
    },
    value: () => state?.bridge?.options?.source || '',
    choose: async (source) => {
      const r = await command({ command: 'bridge', source }, $('#source-button'));
      if (r) notify('正在切换到 ' + sourceName(source) + '，重定向进程重启中…');
    },
  });
  const linkLayer = Layer($('#link-popover'), $('#link-button'), { align: 'right', onClose: () => sourceMenu.layer.hide() });
  function renderLink() {
    const chip = $('#link-button');
    if (live.unavailable()) {
      ui.framed = false;
      frameSent = null;
      attr(chip, 'data-tone', live.receivedAt ? 'bad' : 'wait');
      text('#link-text', live.receivedAt ? '与服务器断开' : '连接中');
      return;
    }
    if (!state) return;
    const [label, level] = tracking();
    const b = state.bridge, s = state.session || {};
    attr(chip, 'data-tone', level);
    text('#link-text', label);
    // popover content (updated in place: an open popover and its menu stay open)
    text('#source-label', sourceName(b.options?.source));
    disable($('#source-button'), b.busy);
    for (const btn of $$('[data-perception]')) { attr(btn, 'aria-pressed', btn.dataset.perception === b.options?.perception); disable(btn, b.busy); }
    const rows = [
      ['跟踪', label, level],
      ['重定向进程', { running: '运行中', starting: '启动中', stalled: '无响应', stopped: '已停止', exited: '已退出', error: '出错' }[b.state] || b.state],
      ['相机帧率', fmt(b.stats?.camera_fps, 1) + ' fps'],
      ['跟踪时延', fmt(s.delay_ms, 0) + ' ms'],
      ['跌倒次数', String(s.falls ?? 0)],
      ['策略', state.agent?.name || '—'],
    ];
    const factsKey = JSON.stringify(rows);
    patch($('#link-facts'), factsKey, () => rows.map(([k, v, lv]) => '<dt>' + escapeHTML(k) + '</dt><dd' + (lv ? ' data-level="' + lv + '"' : '') + '>' + escapeHTML(v) + '</dd>').join(''));
    const failed = b.state === 'error' || (b.state === 'exited' && b.returncode);
    show($('#bridge-error'), !!failed);
    text('#bridge-error-text', failed ? (b.error || '进程已退出') : '');
    sourceMenu.refresh();
  }

  // -------------------------------------------------------------------- stage
  function renderStage() {
    const g = state.game, c = state.capture;
    for (const id of ['ghost', 'follow']) attr($('#' + id), 'aria-pressed', !!state.playback[id]);
    for (const b of $$('.bar-tools [data-view]')) {
      const key = b.dataset.view;
      if (key === 'play') { attr(b, 'data-playing', !state.playback.paused); text($('span', b), state.playback.paused ? '恢复' : '定格'); }  // the whole scene (rounds pause on their own)
      else if (key in state.playback) attr(b, 'aria-pressed', !!state.playback[key]);
    }
    text($('#fullscreen span'), document.body.hasAttribute('data-stage-fullscreen') ? '退出' : '全屏');
    // round progress
    const running = g.state === 'running';
    show($('#round-pill'), running);
    renderHint();
    renderSplash();
  }
  /* What the player should know or do right now: shown in the control bar's second line (the scene stays clear for
     the robot). */
  function renderHint() {
    const b = state.bridge, s = state.session || {};
    let message = '', level = '';
    if (ui.stale) { message = '页面和服务端版本不一致：请重启 arena play，再刷新这个页面'; level = 'bad'; }
    else if (b.state === 'error' || (b.state === 'exited' && b.returncode)) { message = '重定向进程没有运行：点右上角的状态查看原因并重启'; level = 'bad'; }
    else if (b.busy || b.state === 'starting') message = '正在启动重定向…（PEAR 第一次加载需要一些时间）';
    else if (b.state === 'stalled') { message = '重定向进程没有响应'; level = 'bad'; }
    else if (state.playback.paused) message = '画面已定格 · 按空格恢复';
    else if (state.knocked) { message = '墙被撞碎了！机器人被撞飞，马上回到中心'; level = 'bad'; }
    else if (state.held === 'graze') { message = '擦到墙了！被撞得往后退'; level = 'warn'; }
    else if (state.held === 'shatter') {  // the last wall: no next one to promise
      const g = state.game, more = g?.state === 'running' && (g.results?.length || 0) < g.count;
      message = more ? '墙碎了，等碎片散去就来下一面' : '墙碎了！这一局的墙都打完了'; level = 'bad';
    }
    else if (state.held) message = '穿过去了！';
    else if (s.mode === 'fallen') { message = '机器人摔倒了，马上复位'; level = 'bad'; }
    else if (s.round !== 'running') {  // between rounds: say what starts one
      const m = state.mocap || {};  // only what the buttons do not say already
      if (ui.tab === 'mocap' && m.state !== 'paused' && m.last === 'time') message = '时间到！';
    } else if (s.mode === 'stand' || s.mode === 'waiting') {
      message = state.game.state === 'running' && state.game.results.length ? '机器人已回到中心：回到画面里，跟上后下一面墙就来'
        : '走进摄像头画面，全身可见后机器人开始跟着你动';
    } else if (s.mode === 'entering') message = '机器人正在跟上你…';
    else if (s.lost) message = '看不到你了，回到摄像头画面里';
    else if (state.capture.state === 'recording') message = '每摆好一个姿势保持一秒，可以连续做好几个';
    ui.hint = { message, level };
  }
  let splashTimer = null;
  function splash({ image, score, grade, title, detail, ms }) {
    const el = $('#splash');
    swapImage($('#splash-image'), '');  // never the previous wall's picture
    swapImage($('#splash-image'), image || '');
    show($('#splash-image'), !!image);
    attr(el, 'data-grade', grade);
    text('#splash-grade', title);
    text('#splash-detail', detail || '');
    kit.html('#splash-stars', grade ? miniStars(grade) : '');
    el.hidden = false;
    el.style.animation = 'none';
    void el.offsetWidth;  // restart the pop-in
    el.style.animation = '';
    const target = Math.round(score), start = performance.now();
    const step = (now) => {
      const t = Math.min(1, (now - start) / 550);
      text('#splash-score', String(Math.round(target * (1 - Math.pow(1 - t, 3)))));
      if (t < 1 && !el.hidden) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
    clearTimeout(splashTimer);
    splashTimer = setTimeout(hideSplash, ms);
    renderHint();
  }
  /* The scene shakes when a wall shatters (the camera is the server's: the page shakes the frame around it). */
  function quake() {
    const stage = $('#stage');
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    stage.classList.remove('quake');
    void stage.offsetWidth;
    stage.classList.add('quake');
    setTimeout(() => stage.classList.remove('quake'), 700);
  }
  function hideSplash() {
    clearTimeout(splashTimer);
    $('#splash').hidden = true;
    if (state) { renderHint(); renderDock(); }
  }
  function renderSplash() {
    const g = state.game, serial = state.game_serial;
    const last = g.results[g.results.length - 1];
    if (last && g.phase === 'result') {
      const key = serial + ':' + last.n;
      if (ui.splashFor !== key) {
        ui.splashFor = key;
        splash({ image: '/api/play/result/' + last.n + '.png?g=' + serial, score: last.score, grade: last.grade,
          title: last.shattered ? '撞碎了！' : GRADES[last.grade],
          detail: last.shattered ? '超过四分之一没进空隙，墙被撞碎了' : '', ms: 2300 });
        if (last.shattered) quake();
      }
    }
    const was = ui.gameWas;
    ui.gameWas = g.state + ':' + serial;
    // the round ended here: its report, only on the game page (a capture or a warm-up started elsewhere ends a round
    // too; its report waits behind the 总结 button there)
    if (g.state === 'done' && was === 'running:' + serial && g.report && ui.tab === 'play') {
      setTimeout(() => {
        if (ui.tab === 'play' && state.game.state === 'done' && state.game_serial === serial) openReport();
      }, $('#splash').hidden ? 250 : 2300);
    }
  }

  // ------------------------------------------------------------------ play columns
  function levelCounts() {
    const items = holes(), counts = { all: items.length };
    for (const l of state.levels) counts[l] = items.filter((h) => h.level === l).length;
    return counts;
  }
  /* Why the round as set cannot start ('' when it can). */
  function startProblem(counts) {
    if (state.capture.state === 'recording') return '正在采集，先停止采集';
    if (ui.kind === 'ranked') {
      if (!state.ranked?.holes.length) return '还没有排位关卡：在空隙库里选中空隙，点「加入排位」';
      if (!ui.player.trim()) return '填写玩家名字，成绩才能进排位榜';
      return '';
    }
    if (!holes().length) return '还没有空隙：先去「采集」里做几个';
    if (ui.pick === 'hole' && !ui.hole) return '先在空隙库里选一个空隙';
    if (ui.pick === 'random' && !counts[ui.level]) return lvName(ui.level) + '等级还没有空隙';
    if (state.capture.state === 'recording') return '正在采集，先停止采集';
    return '';
  }
  function roundSummary() {
    if (ui.kind === 'ranked') {
      const r = state.ranked || { holes: [], speed: 'normal' };
      return '排位 · ' + r.holes.length + ' 面墙 · ' + SPEED_NAMES[r.speed] + '速' + (ui.player.trim() ? ' · ' + ui.player.trim() : '');
    }
    return ui.pick === 'hole' ? '单面挑战 · ' + SPEED_NAMES[ui.speed] + '速' : ui.count + ' 面墙 · ' + lvName(ui.level) + ' · ' + SPEED_NAMES[ui.speed] + '速';
  }
  function renderPlay() {
    const g = state.game, counts = levelCounts();
    if (ui.hole && !holeById(ui.hole)) ui.hole = null;
    renderRanked();
    if (g.state === 'running') {
      text('#round-count', g.results.length + ' / ' + g.count);
      const queue = $('#queue');
      if (patch(queue, JSON.stringify([g.queue, g.index, g.results, holes().map((h) => [h.id, h.mtime])]), () => g.queue.map((id, i) => {
        const r = g.results[i];
        const st = r ? 'done' : i === g.index ? 'current' : 'pending';
        return '<li data-state="' + st + '"><img src="' + holeUrl(id) + '" alt="' + escapeHTML(lvName(levelOf(id)) + ' · ' + prettyId(id)) + '">' +
          '<div class="row"><span class="n">' + (i + 1) + '</span><span class="score"' + (r ? ' data-grade="' + r.grade + '">' + fmt(r.score, 0) + ' · ' + GRADES[r.grade] : '>') +
          '</span></div></li>';
      }).join(''))) queue.querySelector('[data-state="current"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
    for (const b of $$('#pick-mode [data-pick]')) attr(b, 'aria-checked', b.dataset.pick === ui.pick);
    patch($('#levels'), JSON.stringify([counts, ui.level]), () => ['all', ...state.levels].map((l) =>
      '<button role="radio" data-key="lv-' + l + '" data-choose-level="' + l + '" data-lv="' + l + '" aria-checked="' + (l === ui.level) + '"' +
      (counts[l] ? '' : ' disabled') + '><b>' + lvName(l) + '</b></button>').join(''));
    text('#count', String(ui.count));
    disable($('#count-down'), ui.count <= 1);
    disable($('#count-up'), ui.count >= (g.max_count || 20));
    for (const b of $$('#speed [data-speed]')) attr(b, 'aria-pressed', b.dataset.speed === ui.speed);
    patch($('#picked'), JSON.stringify([ui.hole, ui.hole && holeById(ui.hole)?.mtime]), () => {
      $('#picked').classList.toggle('empty', !ui.hole);
      return ui.hole ? '<img src="' + holeUrl(ui.hole) + '" alt=""><div><b>' + lvName(levelOf(ui.hole)) + '</b><small>' + escapeHTML(prettyId(ui.hole)) +
        '</small></div>' : '在空隙库里点一个空隙';
    });
    renderLibrary(counts);
  }
  function renderLibrary(counts) {
    const items = holes();
    if (!counts[ui.libFilter]) ui.libFilter = 'all';
    patch($('#lib-filter'), JSON.stringify([counts, ui.libFilter]), () => ['all', ...state.levels].map((l) =>
      '<button role="radio" data-key="f-' + l + '" data-filter="' + l + '" aria-checked="' + (l === ui.libFilter) + '"' + (l !== 'all' && !counts[l] ? ' disabled' : '') +
      '>' + lvName(l) + '<small class="numeric">' + counts[l] + '</small></button>').join(''));
    const shown = items.filter((h) => ui.libFilter === 'all' || h.level === ui.libFilter).sort((a, b) => b.mtime - a.mtime);
    patch($('#hole-grid'), JSON.stringify([shown.map((h) => [h.id, h.mtime]), ui.hole, [...ui.fresh.keys()]]), () => shown.length ?
      shown.map((h) => '<button class="hole-tile' + (ui.fresh.has(h.id) ? ' is-new' : '') + '" data-key="' + escapeHTML(h.id) + '" data-hole="' + escapeHTML(h.id) +
        '" data-lv="' + h.level + '" aria-pressed="' + (h.id === ui.hole) + '" aria-label="' + escapeHTML(lvName(h.level) + ' · ' + pretty(h.name)) + '"><img loading="lazy" src="' +
        holeUrl(h.id) + '" alt=""><span aria-hidden="true"></span></button>').join('')
      : '<div class="empty" style="grid-column:1/-1">还没有空隙<button class="small" data-goto-tab="capture">去采集</button></div>');
    const sel = $('#selected-hole');
    show(sel, !!ui.hole);
    if (ui.hole) {
      const inRanked = !!state.ranked?.holes.includes(ui.hole);
      patch(sel, JSON.stringify([ui.hole, holeById(ui.hole)?.mtime, state.game.state, inRanked]), () => '<img src="' + holeUrl(ui.hole) + '" alt=""><div class="info"><b>' +
        escapeHTML(prettyId(ui.hole)) + '</b><div class="segmented" role="group" aria-label="移到等级">' + state.levels.map((l) =>
          '<button data-key="mv-' + l + '" data-move="' + l + '" aria-pressed="' + (l === levelOf(ui.hole)) + '">' + lvName(l) + '</button>').join('') +
        '</div><div class="row"><button class="small primary" data-key="solo" data-solo' + (state.game.state === 'running' ? ' disabled' : '') + '>单独挑战</button>' +
        '<button class="small rank-toggle" data-key="rk" data-rank-toggle aria-pressed="' + inRanked + '">' + (inRanked ? '移出排位' : '加入排位') + '</button>' +
        '<button class="small danger-quiet" data-key="del" data-delete><svg aria-hidden="true"><use href="#p-trash"/></svg>删除</button></div></div>');
    }
  }

  /* The ranked set (in order), its speed, the player and the set's board. */
  function renderRanked() {
    const r = state.ranked || { holes: [], speed: 'normal', board: [] };
    for (const b of $$('#kind-switch [data-round-kind]')) attr(b, 'aria-selected', b.dataset.roundKind === ui.kind);
    const set = $('#ranked-set');
    set.dataset.empty = '在空隙库里选中空隙，点「加入排位」';
    patch(set, JSON.stringify([r.holes, holes().map((h) => [h.id, h.mtime])]), () => r.holes.map((id, i) =>
      '<li><img src="' + holeUrl(id) + '" alt="' + escapeHTML(lvName(levelOf(id)) + ' · ' + prettyId(id)) + '"><span class="n">' + (i + 1) +
      '</span><button data-key="ur-' + escapeHTML(id) + '" data-unrank="' + escapeHTML(id) + '" aria-label="移出排位"><svg aria-hidden="true"><use href="#i-close"/></svg></button></li>').join(''));
    for (const b of $$('#ranked-speed [data-ranked-speed]')) attr(b, 'aria-pressed', b.dataset.rankedSpeed === r.speed);
    const input = $('#player');
    if (document.activeElement !== input && input.value !== ui.player) input.value = ui.player;
    patch($('#board-list'), JSON.stringify([r.board, ui.player.trim()]), () => boardRows(r.board, ui.player.trim()) ||
      '<p class="empty-note">还没有成绩，来做第一个上榜的人</p>');
  }
  function boardRows(board, me) {
    return board.map((e) => '<li' + (me && e.name === me ? ' class="me"' : '') + '><span>' + escapeHTML(e.name) + '</span><b>' + fmt(e.total, 1) + '</b></li>').join('');
  }
  async function setRanked(list, speed, trigger) {
    const r = state.ranked;
    if (r.board.length && !await confirmDialog({ title: '修改排位关卡？', body: '排位关卡或速度一变，就会开始一张新的排位榜（之前的成绩仍保存在文件里，改回原来的关卡还能看到）。', ok: '修改' })) return null;
    const result = await command({ command: 'ranked_set', holes: list, speed }, trigger);
    return result;
  }

  // --------------------------------------------------------------- capture columns
  function renderCapture() {
    const c = state.capture;
    if (c.state !== 'review') {
      if (ui.captureKey !== undefined) { ui.captureKey = undefined; ui.picks = []; }
      return;
    }
    if (ui.captureKey !== c.started) {  // a new capture to review
      ui.captureKey = c.started;
      ui.picks = [];
      ui.review = 0;
      const slider = $('#review-slider');
      slider.max = String(Math.max(0, Math.ceil(c.frames / c.stride) - 1));
      slider.value = '0';
      drawStrip();
      showFrame();
    }
    renderPicks();
  }
  const frameIndex = (stop = ui.review) => Math.min(stop * state.capture.stride, state.capture.frames - 1);
  const captureQuery = () => 'c=' + encodeURIComponent(state.capture.started);
  const poseUrl = (i, cm) => '/api/play/capture/' + i + '/pose.png?dilate=' + cm + '&' + captureQuery();
  let frameTimer = null;
  function showFrame() {
    const c = state?.capture;
    if (!c || c.state !== 'review') return;
    const i = frameIndex(), isLive = c.live[ui.review] === '1';
    $('#review-slider').value = String(ui.review);
    text('#review-time', fmt(i * c.dt, 1) + ' s');
    const st = $('#review-state');
    text(st, isLive ? '' : '这一帧机器人没在跟踪，姿势可能不准');
    attr(st, 'data-live', isLive);
    const picked = ui.picks.some((p) => p.index === i);
    attr($('#review-pick'), 'aria-pressed', picked);
    text($('#review-pick').querySelector('span'), picked ? '已选中' : '选中这一帧');
    for (const li of $$('#picks li')) li.classList.toggle('current', Number(li.dataset.key) === i);
    clearTimeout(frameTimer);
    frameTimer = setTimeout(() => {
      swapImage($('#review-camera'), '/api/play/capture/' + i + '/camera.jpg?' + captureQuery());
      $('#review-camera').dataset.mirror = String(isLiveCamera(state.bridge.options?.source));
      swapImage($('#review-pose'), poseUrl(i, ui.dilate));
    }, 40);
  }
  function drawStrip() {
    const canvas = $('#review-strip'), bits = state.capture.live || '';
    canvas.width = Math.max(1, bits.length);
    canvas.height = 1;
    const ctx = canvas.getContext?.('2d');
    if (!ctx) return;
    for (let k = 0; k < bits.length; k++) {
      ctx.fillStyle = bits[k] === '1' ? '#9fcfb5' : '#e3e6ea';
      ctx.fillRect(k, 0, 1, 1);
    }
  }
  function stepFrame(delta) {
    const max = Number($('#review-slider').max);
    ui.review = Math.min(max, Math.max(0, ui.review + delta));
    showFrame();
  }
  function togglePick() {
    const i = frameIndex();
    const at = ui.picks.findIndex((p) => p.index === i);
    if (at >= 0) ui.picks.splice(at, 1);
    else ui.picks.push({ index: i, level: ui.pickLevel, dilate: ui.dilate });
    ui.picks.sort((a, b) => a.index - b.index);
    renderPicks();
    showFrame();
  }
  function renderPicks() {
    const c = state.capture;
    const max = Math.max(1, c.frames - 1);
    patch($('#review-marks'), JSON.stringify([ui.picks.map((p) => p.index), c.started]), () =>
      ui.picks.map((p) => '<i style="--at:' + (100 * p.index / max) + '%"></i>').join(''));
    // the list is keyed by the picked frames only: level and dilation change in place, never rebuilding it
    patch($('#picks'), JSON.stringify([ui.picks.map((p) => p.index), c.started]), () => ui.picks.map((p) =>
      '<li data-key="' + p.index + '"><img src="' + poseUrl(p.index, p.dilate) + '" alt="回到这一帧" data-goto="' + p.index + '">' +
      '<div class="pick-body"><div class="pick-top"><b class="numeric">' + fmt(p.index * c.dt, 1) + ' s</b>' +
      '<button class="icon-button remove" data-unpick aria-label="移除这个候选"><svg aria-hidden="true"><use href="#i-close"/></svg></button></div>' +
      '<div class="segmented pick-levels" role="group" aria-label="等级">' +
      ['easy', 'normal', 'hard'].map((l) => '<button data-lv="' + l + '" data-pick-level="' + l + '" aria-pressed="' + (l === p.level) + '">' + lvName(l) + '</button>').join('') +
      '</div><div class="slider-row"><input class="slider" type="range" min="0" max="' + MAX_DILATE + '" step="1" value="' + p.dilate + '" data-pick-dilate aria-label="膨胀量" style="--fill:' +
      (100 * p.dilate / MAX_DILATE) + '%"><output class="numeric">' + p.dilate + ' cm</output></div></div></li>').join(''));
    renderPanel();
    renderDock();
  }

  // ------------------------------------------------------------ panel and dock
  /* Which columns the panel shows; it folds away by itself when a game or a capture starts (room for the robot) and
     comes back when there is something to look at (a round's summary, a capture to pick from). */
  function renderPanel() {
    const g = state.game, c = state.capture, play = ui.tab === 'play', capture = ui.tab === 'capture', running = g.state === 'running';
    const columns = {  // the mocap mode has no panel (only the camera floats on the scene)
      'round-col': play && running,
      setup: play && !running,
      review: capture && c.state === 'review',
      'picks-card': capture && c.state === 'review' && ui.picks.length > 0,
      board: play && !running && ui.kind === 'ranked',
      library: (play && !running) || (capture && c.state === 'idle'),
    };
    for (const [id, on] of Object.entries(columns)) show($('#' + id), on);
    const empty = !Object.values(columns).some(Boolean);
    const flow = ui.tab + ':' + g.state + ':' + c.state;
    if (flow !== ui.flow) {
      const busy = (play && running) || (capture && c.state === 'recording');
      if (busy) ui.panel = false;  // also on opening the page in the middle of one
      else if (ui.flow !== null && ((play && g.state === 'done') || (capture && c.state === 'review'))) ui.panel = true;
      ui.flow = flow;
    }
    const open = ui.panel && !empty;
    if (open !== ui.applied) applyPanel(open, empty, ui.applied !== undefined);
    else attr($('#dock'), 'data-empty', empty);
    const toggle = $('#panel-toggle');
    attr(toggle, 'aria-expanded', open);
    text('#panel-label', play ? (running ? '本局' : '设置') : capture ? (c.state === 'review' ? '挑选' : '空隙库') : '');
  }
  /* Show the panel open or folded. Animated: the dock grows / shrinks over PANEL_MS from behind the control bar while
     the camera moves (the same time) to the view that puts the robot in the middle of what stays free above it. The
     scene takes no drags while that runs, nor while the panel is open. */
  /* The open panel stays under the corner cards. Its height is what is left between them and the action bar, at most
     the usual 48 % of the window. When that leaves less than CROWDED_PX (a low window), the panel takes its usual
     height and the corner cards make room while it is open: the outline card fades out (no wall while setting up) and
     the camera shrinks; folded, both come back. */
  const CROWDED_PX = 300;
  function fitPanel() {
    const stage = $('#stage'), dock = $('#dock'), box = stage.getBoundingClientRect();
    if (!box.height) return;
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
    const bar = $('.dock-bar').getBoundingClientRect().height || 72;
    const most = Math.min(innerHeight * 0.48, 26 * rem);
    const room = (cards) => {
      const bottoms = cards.filter((el) => el.offsetParent !== null).map((el) => el.getBoundingClientRect().bottom);
      return box.bottom - (bottoms.length ? Math.max(...bottoms) : box.top) - 0.875 * rem * 2 - bar;
    };
    attr(stage, 'data-crowded', false);
    let free = room($$('.corner'));
    if (ui.applied && free < CROWDED_PX) {
      attr(stage, 'data-crowded', true);
      // the camera's size once shrunk (it is still animating there): 10rem wide, the picture alone
      const pip = $('#pip').getBoundingClientRect(), view = $('#camera-box');
      const aspect = parseFloat(view.style.getPropertyValue('--camera-aspect')) || 4 / 3;
      const bottom = pip.top + Math.min(pip.width, 10 * rem) / aspect;
      free = Math.max(free, box.bottom - bottom - 0.875 * rem * 2 - bar);
    }
    dock.style.setProperty('--panel-max', Math.round(Math.max(200, Math.min(most, free))) + 'px');
  }
  function applyPanel(open, empty, animate) {
    const dock = $('#dock');
    const first = dock.getBoundingClientRect();
    ui.applied = open;
    fitPanel();
    attr(dock, 'data-open', open);
    attr(dock, 'data-empty', empty);
    $('#panel').inert = !open;
    const last = dock.getBoundingClientRect();
    aim(last.top, animate ? CAMERA_MS : 0);
    if (animate && first.height && (Math.abs(first.height - last.height) > 2 || Math.abs(first.width - last.width) > 2)) {
      dock.getAnimations().forEach((a) => a.cancel());
      if (!open) dock.dataset.closing = 'true';
      const run = dock.animate([{ width: first.width + 'px', height: first.height + 'px' }, { width: last.width + 'px', height: last.height + 'px' }],
        { duration: PANEL_MS, easing: 'cubic-bezier(.3, .7, .2, 1)' });
      const done = () => { if (dock.dataset.closing && ui.applied === open) delete dock.dataset.closing; };
      run.onfinish = done;
      run.oncancel = done;
    }
    if (animate) setMoving(CAMERA_MS);
    renderStill();
  }
  /* No drags on the scene while the camera moves (``ms``; a later move extends it). */
  let movingTimer = null;
  function setMoving(ms) {
    clearTimeout(movingTimer);
    ui.moving = ms > 0;
    attr($('#stage'), 'data-moving', ui.moving);
    if (ui.moving) movingTimer = setTimeout(() => setMoving(0), ms);
  }
  /* The scene takes drags only with the panel folded and no report over it. */
  function renderStill() {
    attr($('#stage'), 'data-still', !!ui.applied || !$('#report').hidden);
  }
  function togglePanel() {
    ui.panel = !ui.panel;
    store.set('panel', ui.panel ? 'open' : 'closed');
    renderPanel();
  }
  /* The bar: its badge (the page's logo in a progress ring), its title, the picture in the middle and its main button. */
  const PRIMARY_ICONS = { start: '#i-play', pause: '#i-pause', stop: '#p-stop', record: '#p-rec', save: '#i-check', again: '#i-restart' };
  function renderDock() {
    const g = state.game, c = state.capture, primary = $('#primary');
    let title, label, kind = 'start', icon = null, problem = '', ring = null, sub = '', grade = null, live = false, rec = false;
    let meter = { key: '', html: () => '' }, ticks = null, autoWarn = '';
    if (ui.tab === 'play') {
      if (g.state === 'running') {
        title = (g.mode?.kind === 'ranked' ? '排位 · ' : '') + '第 ' + Math.min(g.index + 1, g.count) + ' / ' + g.count + ' 面' +
          (g.phase === 'ready' ? ' · 等你入画' : '');
        label = '结束本局'; kind = 'stop';
        ring = g.results.length / Math.max(1, g.count);
        live = true;
      } else {
        problem = startProblem(levelCounts());
        if (g.state === 'done' && g.results.length) {
          grade = gradeOf(g.total);
          title = fmt(g.total, 0) + ' 分 · ' + GRADES[grade];
          sub = '下一局：' + roundSummary();
          ring = 1; label = '再来一局'; icon = 'again';
        } else {
          title = roundSummary();
          label = '开始';
        }
      }
      meter = wallsMeter(g);
    } else if (ui.tab === 'mocap') {
      const m = state.mocap || { state: 'idle', left: 60, duration: 60 };
      const unlimited = !(m.duration > 0);  // the show's round length 0: until stopped, the clock counts up
      title = (m.state === 'paused' ? '已暂停 ' : '') + (unlimited ? timeLeft(m.elapsed || 0) : timeLeft(m.state === 'idle' ? m.duration : m.left));
      label = m.state === 'running' ? '暂停' : m.state === 'paused' ? '继续' : '开始';
      kind = m.state === 'running' ? 'pause' : 'start';
      ring = m.state === 'idle' || unlimited ? null : 1 - m.left / m.duration;
      live = m.state === 'running';
      ticks = unlimited ? null : { n: m.duration <= 120 ? Math.round(m.duration) : Math.ceil(m.duration / 10), p: ring || 0, head: m.state !== 'idle' };  // a tick a second (ten, when long)
      if (m.state === 'idle' && ui.mocapAuto) {  // the auto start: what it waits for, the standing still as the ring
        const auto = m.auto || { state: 'off' };
        if (auto.state === 'steady') {
          ring = auto.progress; live = true;
          sub = '双脚站稳，' + Math.max(1, Math.ceil((1 - auto.progress) * (auto.need_s || 1.5))) + ' 秒后开始';
        } else if (auto.state === 'empty') sub = '走进站位区站好，自动开始';
        else if (auto.state === 'again') sub = '离开站位区再回来，可以再来一轮';
        autoWarn = auto.state === 'unavailable' ? '自动开始不可用：' + (auto.reason || '需要 PEAR 和站位区标定') : '';
      }
    } else if (c.state === 'recording') {
      title = fmt(c.duration, 1) + ' / ' + fmt(c.max_s, 0) + ' s';
      ring = c.duration / c.max_s;
      label = '停止采集'; kind = 'stop';
      live = rec = true;
      ticks = { n: Math.round(c.max_s), p: ring, head: true, color: 'var(--bad)' };
    } else if (c.state === 'review') {
      const n = ui.picks.length;
      title = '回看 ' + fmt(c.duration, 1) + ' s' + (n ? ' · 已选 ' + n + ' 帧' : '');
      label = n ? '保存 ' + n + ' 个空隙' : '保存'; icon = 'save';
      if (!n) problem = ' ';  // nothing picked: disabled, no words needed
      meter = picksMeter();
    } else {
      title = '最长 ' + fmt(c.max_s, 0) + ' 秒';
      label = '开始采集'; kind = 'record';
      ticks = { n: Math.round(c.max_s), p: 0, head: false };
    }
    if (ticks) meter = { key: 'ticks', html: () => '<div class="ticks"></div>' };
    patch($('#dock-meter'), meter.key, meter.html);
    if (ticks) {
      const el = $('#dock-meter .ticks');
      el.style.setProperty('--n', String(Math.max(1, ticks.n)));
      el.style.setProperty('--p', (100 * Math.min(1, Math.max(0, ticks.p))).toFixed(2) + '%');
      el.style.setProperty('--head', ticks.head ? '1' : '0');
      el.style.setProperty('--tick-on', ticks.color || 'var(--page)');
    }
    const titleEl = $('#dock-title');
    text(titleEl, title);
    attr(titleEl, 'data-clock', ui.tab === 'mocap');  // the warm-up's clock, big
    if (grade) { titleEl.dataset.grade = grade; titleEl.style.setProperty('--g', 'var(--' + grade + ')'); } else delete titleEl.dataset.grade;
    const detail = $('#dock-detail'), hint = ui.hint || {};
    text(detail, problem.trim() || hint.message || autoWarn || sub);
    attr(detail, 'data-level', problem.trim() || (!hint.message && autoWarn) ? 'warn' : hint.message ? hint.level || '' : '');
    const badge = $('#dock-badge');
    $('#dock-logo').setAttribute('href', '#' + PAGES[ui.tab].logo);
    attr(badge, 'data-ring', ring !== null);
    attr(badge, 'data-live', live);
    attr(badge, 'data-rec', rec);
    badge.style.setProperty('--ring', grade ? 'var(--' + grade + ')' : rec ? 'var(--bad)' : 'var(--page)');
    if (ring !== null) badge.style.setProperty('--p', (100 * Math.min(1, Math.max(0, ring))).toFixed(1));
    text('#primary-label', label);
    $('#primary-icon').setAttribute('href', PRIMARY_ICONS[icon || kind]);
    attr(primary, 'data-kind', kind);
    disable(primary, !!problem);
    show($('#secondary'), ui.tab === 'mocap' && !!state.mocap?.on);
    show($('#mocap-auto'), ui.tab === 'mocap' && !state.mocap?.on);
    attr($('#mocap-auto'), 'aria-checked', ui.mocapAuto);
    show($('#report-open'), ui.tab === 'play' && g.state === 'done' && !!g.report);  // the last round's summary, again
  }
  /* The round's walls as little cards: played ones in their grade's colour with the score, the next one lifted; before a
     round, the walls it will bring (random ones as dashed cards of the level, a picked hole, the ranked set). */
  function wallsMeter(g) {
    const MAX = 12;
    const tiles = [];
    if ((g.state === 'running' || g.state === 'done') && g.queue?.length) {
      g.queue.forEach((id, i) => {
        const r = g.results[i];
        tiles.push(r ? { s: 'done', id, grade: r.grade, score: fmt(r.score, 0) } : { s: g.state === 'running' && i === g.index ? 'current' : 'pending', id });
      });
    } else if (ui.kind === 'ranked') {
      for (const id of state.ranked?.holes || []) tiles.push({ s: 'idle', id });
      if (!tiles.length) tiles.push({ s: 'empty' });
    } else if (ui.pick === 'hole') {
      tiles.push(ui.hole ? { s: 'idle', id: ui.hole } : { s: 'empty' });
    } else {
      for (let i = 0; i < ui.count; i++) tiles.push({ s: 'unknown' });
    }
    const shown = tiles.length > MAX ? tiles.slice(0, MAX) : tiles;
    const lv = ui.level === 'all' ? 'var(--ink-3)' : 'var(--' + ui.level + ')';
    return {
      key: JSON.stringify([shown, tiles.length, lv]),
      html: () => '<div class="walls">' + shown.map((t) => '<i data-s="' + t.s + '"' + (t.grade ? ' style="--g:var(--' + t.grade + ')"' : t.s === 'unknown' ? ' style="--lv:' + lv + '"' : '') + '>' +
        (t.id ? '<img src="' + holeUrl(t.id) + '" alt="">' : '') + (t.score ? '<b>' + t.score + '</b>' : t.s === 'unknown' ? '<b>?</b>' : '') + '</i>').join('') +
        (tiles.length > MAX ? '<span class="more">+' + (tiles.length - MAX) + '</span>' : '') + '</div>',
    };
  }
  /* The capture review: the picked frames as cards, an empty slot after them for the next one. */
  function picksMeter() {
    const MAX = 6, picks = ui.picks.slice(0, MAX);
    const slots = Math.max(3, Math.min(MAX, picks.length + 1));
    return {
      key: JSON.stringify(['picks', picks.map((p) => [p.index, p.dilate]), slots, ui.picks.length]),
      html: () => '<div class="walls">' + Array.from({ length: slots }, (_, i) => picks[i]
        ? '<i data-s="idle"><img src="' + poseUrl(picks[i].index, picks[i].dilate) + '" alt=""></i>' : '<i data-s="empty"></i>').join('') +
        (ui.picks.length > MAX ? '<span class="more">+' + (ui.picks.length - MAX) + '</span>' : '') + '</div>',
    };
  }
  function timeLeft(seconds) {  // 0:42
    const whole = Math.max(0, Math.ceil(seconds));
    return Math.floor(whole / 60) + ':' + String(whole % 60).padStart(2, '0');
  }
  async function primaryAction() {
    const button = $('#primary');
    if (button.disabled) return;
    if (ui.tab === 'play') { await toggleGame(); return; }
    if (ui.tab === 'mocap') {
      const m = state.mocap?.state;
      if (m === 'running') await command({ command: 'mocap_pause' }, button);
      else if (m === 'paused') await command({ command: 'mocap_start' }, button);
      else await startWarmup(button);
      return;
    }
    const c = state.capture.state;
    if (c === 'recording') await command({ command: 'capture_stop' }, button);
    else if (c === 'review') await saveCapture();
    else await startCapture();
  }

  // ================================================================ wall view
  const wallCanvas = $('#wall-canvas'), wallCtx = wallCanvas.getContext?.('2d');
  const scratch = document.createElement('canvas');
  scratch.width = wallCanvas.width; scratch.height = wallCanvas.height;
  const scratchCtx = scratch.getContext?.('2d');
  const images = new Map();
  let view = null, viewSocket = null, viewDelay = 500;
  function image(url) {
    if (!images.has(url)) {
      const img = new Image();
      img.onload = drawWall;
      img.src = url;
      images.set(url, img);
      if (images.size > 48) images.delete(images.keys().next().value);
    }
    const img = images.get(url);
    return img.complete && img.naturalWidth ? img : null;
  }
  function polyPath(ctx, polys) {
    ctx.beginPath();
    for (const p of polys || []) {
      for (let k = 0; k < p.length; k += 2) (k ? ctx.lineTo(p[k], p[k + 1]) : ctx.moveTo(p[k], p[k + 1]));
      ctx.closePath();
    }
  }
  function drawWall() {
    if (!wallCtx || !scratchCtx) return;
    const W = wallCanvas.width, H = wallCanvas.height, ctx = wallCtx;
    ctx.clearRect(0, 0, W, H);
    const wall = view?.wall, hole = wall ? image(holeUrl(wall)) : null;
    if (hole) ctx.drawImage(hole, 0, 0, W, H);
    else {
      ctx.strokeStyle = '#d8d3c8'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(0, H - 1); ctx.lineTo(W, H - 1); ctx.stroke();
    }
    if (view?.polys) {
      polyPath(ctx, view.polys);
      ctx.fillStyle = hole ? 'rgba(40, 44, 52, .5)' : 'rgba(40, 44, 52, .72)';
      ctx.fill('nonzero');
      if (hole) {  // the robot over the solid wall, red
        scratchCtx.globalCompositeOperation = 'source-over';
        scratchCtx.clearRect(0, 0, W, H);
        polyPath(scratchCtx, view.polys);
        scratchCtx.fillStyle = '#d62828';
        scratchCtx.fill('nonzero');
        scratchCtx.globalCompositeOperation = 'destination-in';
        scratchCtx.drawImage(hole, 0, 0, W, H);
        ctx.drawImage(scratch, 0, 0);
      }
    }
    text('#target-title', wall ? '' : '你的轮廓');  // a wall: its level tag says it
    const tag = $('#target-tag');
    show(tag, !!wall);
    if (wall) { attr(tag, 'data-lv', levelOf(wall)); text(tag, lvName(levelOf(wall))); }
    const has = !!wall && Number.isFinite(view?.fit);
    show($('#fit'), has);
    if (has) {
      const pct = Math.max(0, Math.min(100, view.fit * 100));
      const fit = $('#fit');
      fit.style.setProperty('--fit', pct + '%');
      fit.style.setProperty('--fit-color', 'var(--' + gradeOf(pct) + ')');
      text('#fit-value', Math.round(pct) + '%');
    }
  }
  function connectView() {
    if (viewSocket && viewSocket.readyState <= 1) return;
    const socket = viewSocket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/api/play/view');
    socket.onmessage = (event) => {
      viewDelay = 500;
      try { view = JSON.parse(event.data); } catch { return; }
      drawWall();
      const near = Number.isFinite(view.dist) ? Math.max(0, view.dist) : null;
      text('#distance', near === null ? (state?.game?.phase === 'ready' ? '等你入画' : '') : fmt(near, 1) + ' m');
      $('#distance').classList.toggle('waiting', near === null);
      $('#approach-fill').parentElement.style.setProperty('--p', near === null ? '100%' : Math.min(100, Math.max(0, 100 * (1 - near / 7.6))) + '%');
    };
    socket.onclose = () => { setTimeout(connectView, viewDelay); viewDelay = Math.min(viewDelay * 1.6, 5000); };
    socket.onerror = () => socket.close();
  }

  // ======================================================= camera (as the show)
  const camera = { socket: null, closed: false, delay: 500, image: null, meta: null, receivedAt: 0, frames: [], fps: 0, decoding: false,
    source: null, generation: null, drawn: false };
  const cameraCanvas = $('#camera');
  const recordDot = $('#record-dot'), recordLabel = $('#record-label');
  const recordingSupported = typeof MediaRecorder === 'function' && typeof cameraCanvas.captureStream === 'function';
  /* Automatic recording. The switch on the camera picture arms it (录像 关 / 录像 开) and shows it running (录像中 and the
     time). Armed, a game (from its start to its end or its stop), a capture (from its start to its stop) and a warm-up
     record the camera picture by themselves; the MP4 is saved silently to PolicyArena/recordings/<page>/, named by its
     start time. A recording runs on through short stalls (retargeting, a gap in /api/live) and ends with its game /
     capture / warm-up, a change of input, the switch turned off or the camera silent for RECORD_STALL_MS; a long one is
     saved in pieces of RECORD_SEGMENT_MS (memory), each its own file. */
  const RECORD_STALL_MS = 10000, RECORD_SEGMENT_MS = 15 * 60 * 1000;
  const KEEPALIVE_MAX = 60 * 1024;  // browsers cap keepalive request bodies at 64 KB
  let recording = null;  // { recorder, key, source, generation, startedAt, runMs, runSince, segmentMs, clip, chunks, stopping }
  const recordFailures = new Map();  // key -> { until, delay, told }: no retry before ``until``, one toast per key
  let pageHidden = null;  // 'cached' (bfcache) | 'gone' between pagehide and pageshow
  const heldClips = [];  // clips finished while the page sat in the bfcache: sent on pageshow

  function clipId() {  // the server's idempotency key for one clip: [A-Za-z0-9_-], at most 64 characters
    try { if (crypto.randomUUID) return crypto.randomUUID().replaceAll('-', ''); } catch { /* insecure context */ }
    try { return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join(''); }
    catch { return Date.now().toString(36) + Math.random().toString(36).slice(2, 14); }
  }
  function recordFailed(key, message) {  // back off 10 s, 20 s, 40 s, then 60 s; tell once per key
    const failure = recordFailures.get(key) || { delay: 5000, told: false };
    failure.delay = Math.min(failure.delay * 2, 60000);
    failure.until = Date.now() + failure.delay;
    recordFailures.set(key, failure);
    if (message) tellRecordFailure(key, message);
  }
  function tellRecordFailure(key, message) {
    const failure = recordFailures.get(key);
    if (failure?.told) return;
    if (failure) failure.told = true;
    notify(message, 'error');
  }

  function recordProblem() {
    if (!recordingSupported) return '当前浏览器不支持录像';
    if (!isLiveCamera(state?.bridge?.options?.source)) return '用实时摄像头时才能录像（视频和回放输入不录）';
    return '';
  }
  function recordKey() {  // what is being recorded right now, if anything
    if (state?.game?.state === 'running') return 'game-' + state.game_serial;
    if (state?.capture?.state === 'recording') return 'capture-' + state.capture.started;
    if (state?.mocap?.on) return 'mocap-' + state.mocap.serial;  // paused too: the recording pauses with it
    return null;
  }
  function recordElapsed() {  // seconds recorded (pauses excluded)
    if (!recording) return 0;
    return (recording.runMs + (recording.runSince ? Date.now() - recording.runSince : 0)) / 1000;
  }
  function renderRecord() {
    const paused = recording?.recorder.state === 'paused';
    let mode, label;
    if (recording) {
      const s = Math.floor(recordElapsed());
      mode = paused ? 'paused' : 'recording';
      label = (paused ? '录像暂停 ' : '录像中 ') + Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
    } else if (ui.recordArmed && recordProblem()) [mode, label] = ['unavailable', '录像 开 · 无法录'];
    else if (ui.recordArmed) [mode, label] = ['on', '录像 开'];
    else if (recordProblem()) [mode, label] = ['unavailable', '录像 关'];
    else [mode, label] = ['off', '录像 关'];
    attr(recordDot, 'data-rec', mode);
    attr(recordDot, 'aria-pressed', ui.recordArmed);
    attr(recordDot, 'aria-label', '自动录像：' + (ui.recordArmed ? '开' : '关') + (recording ? '，正在录像' : ''));
    text(recordLabel, label);
  }
  /* Saved silently; a failed save is tried again a few times, silently too (then left: the console says so). Every
     attempt carries the clip's id, so a retry after a lost response does not save it twice. */
  function recordingURL(clip) {
    return '/api/play/recordings?' + new URLSearchParams({ started: clip.started, kind: clip.kind, clip: clip.id });
  }
  async function saveRecording(clip, attempt = 1, busy = 0) {
    try {
      const response = await fetch(recordingURL(clip), { method: 'POST', body: clip.blob });
      // 409: an earlier attempt of this clip is still being saved; ask again later without using up an attempt
      if (response.status === 409 && busy < 30) { setTimeout(() => saveRecording(clip, attempt, busy + 1), 5000); return; }
      const result = await response.json();
      if (!response.ok || !result.ok) throw new Error(result.error || response.statusText);
    } catch (error) {
      if (attempt < 4) setTimeout(() => saveRecording(clip, attempt + 1, busy), 8000 * attempt);
      else console.warn('recording not saved:', clip.started, error.message);
    }
  }
  function syncRecording() {
    if (!state) return;
    const bridge = state.bridge, source = bridge?.options?.source, generation = bridge?.generation, key = recordKey();
    for (const old of recordFailures.keys()) if (old !== key) recordFailures.delete(old);
    const keep = ui.recordArmed && !!key && !recordProblem() && !camera.closed;
    let carry = 0;  // a new piece of a long recording continues its time
    if (recording) {
      if (!keep || recording.key !== key || recording.source !== source || recording.generation !== generation ||
          Date.now() - camera.receivedAt > RECORD_STALL_MS) stopRecording();
      else if (recordElapsed() * 1000 - recording.segmentMs > RECORD_SEGMENT_MS) { carry = recordElapsed() * 1000; stopRecording(); }
    }
    // a recording starts only on a healthy camera and bridge, and not while a failure backs off
    const healthy = bridge?.state === 'running' && !bridge.busy && !live.unavailable() && camera.drawn &&
      camera.source === source && camera.generation === generation && Date.now() - camera.receivedAt < 1500;
    if (keep && !recording && healthy && !(Date.now() < (recordFailures.get(key)?.until || 0))) startRecording(key, source, generation, carry);
    const recorder = recording?.recorder, held = state.mocap?.state === 'paused' && key?.startsWith('mocap-');
    try {
      if (recorder?.state === 'recording' && held) {
        recorder.pause();
        recording.runMs += Date.now() - recording.runSince; recording.runSince = 0;
      } else if (recorder?.state === 'paused' && !held) {
        recorder.resume();
        recording.runSince = Date.now();
      }
    } catch { /* an old recorder: it records on */ }
    renderRecord();
  }
  function stopRecording() {
    if (!recording) return null;
    const current = recording;
    recording = null;
    current.stopping = true;
    if (current.recorder.state !== 'inactive') current.recorder.stop();  // its stop event saves it
    return current;
  }
  function startRecording(key, source, generation, carry = 0) {
    let stream;
    try {
      stream = cameraCanvas.captureStream(30);
      const recorder = new MediaRecorder(stream);
      const chunks = [], clip = { id: clipId(), started: new Date().toISOString(), kind: key.split('-')[0] };  // game | capture | mocap: its page's folder
      const current = { recorder, key, source, generation, startedAt: Date.now(), runMs: carry, runSince: Date.now(), segmentMs: carry, clip, chunks, stopping: false };
      let failed = false;
      recorder.addEventListener('dataavailable', (e) => { if (e.data.size) chunks.push(e.data); });
      recorder.addEventListener('stop', () => {
        const unexpected = !current.stopping;  // it stopped by itself: do not restart at once
        if (recording === current) stopRecording();
        stream.getTracks().forEach((t) => t.stop());
        if (unexpected && !failed) recordFailed(key);
        if (failed) tellRecordFailure(key, chunks.length ? '摄像头录像出错，已保存出错前的部分' : '摄像头录像出错，这一段没有录下来');
        if (current.flushed || !chunks.length) return;
        const done = { ...clip, blob: new Blob(chunks, { type: recorder.mimeType || chunks[0].type || 'video/webm' }) };
        if (pageHidden === 'cached') heldClips.push(done); else saveRecording(done);
      }, { once: true });
      recorder.addEventListener('error', () => {  // a stop event follows: what was recorded so far is still saved
        failed = true;
        recordFailed(key);
        if (recording === current) stopRecording();
      }, { once: true });
      recorder.start(1000);
      recording = current;
    } catch {
      stream?.getTracks().forEach((t) => t.stop());
      recordFailed(key, '摄像头录像无法开始');
    }
  }
  /* Leaving the page: the stop event of the recording would come too late for an unloaded page, so what it has so far
     is sent at once with a keepalive request. Browsers cap those at 64 KB, about a second of video, so in practice a
     clip is lost when the page closes mid-recording (the beforeunload prompt warns). Into the bfcache, the clip is kept
     and sent on pageshow. */
  function leaveRecording(persisted) {
    const current = stopRecording();
    if (!current || persisted || !current.chunks.length) return;
    const blob = new Blob(current.chunks, { type: current.recorder.mimeType || current.chunks[0].type || 'video/webm' });
    if (blob.size > KEEPALIVE_MAX) { console.warn('recording lost on unload:', current.clip.started, blob.size, 'bytes'); return; }
    current.flushed = true;  // a stop event that still comes does not send it again
    try { fetch(recordingURL(current.clip), { method: 'POST', body: blob, keepalive: true }).catch(() => {}); } catch { /* gone */ }
  }
  function clickRecordDot() {
    const problem = recordProblem();
    if (problem && !ui.recordArmed) { notify(problem); return; }  // it can always be turned off
    const was = !!recording;
    ui.recordArmed = !ui.recordArmed;  // turning it off while recording ends the recording: it is saved
    store.set('record-armed', ui.recordArmed ? 'on' : 'off');
    syncRecording();
    if (ui.recordArmed) notify(recording ? '自动录像已开启，正在录这一段' : '自动录像已开启：开始热身、开局或开始采集时自动录下摄像头画面，结束时保存');
    else notify(was ? '自动录像已关闭，刚才这一段已保存' : '自动录像已关闭');
  }
  function connectCamera() {
    if (camera.closed || (camera.socket && camera.socket.readyState <= 1)) return;
    const socket = camera.socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/api/camera');
    socket.binaryType = 'arraybuffer';
    socket.onmessage = (event) => { camera.delay = 500; receiveCamera(event.data); };
    socket.onclose = () => { if (!camera.closed) setTimeout(connectCamera, camera.delay); camera.delay = Math.min(camera.delay * 1.6, 5000); };
    socket.onerror = () => socket.close();
  }
  function parseCamera(buffer) {  // u64 capture stamp (ns), u32 meta length, meta JSON, JPEG
    const length = new DataView(buffer).getUint32(8, true);
    return { meta: JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 12, length))), jpeg: new Uint8Array(buffer, 12 + length) };
  }
  async function receiveCamera(buffer) {
    let parsed;
    try { parsed = parseCamera(buffer); } catch { return; }
    if (camera.decoding) return;  // the newest wins
    camera.decoding = true;
    const bridge = state?.bridge;
    try {
      const bitmap = typeof createImageBitmap === 'function' ? await createImageBitmap(new Blob([parsed.jpeg], { type: 'image/jpeg' })) : null;
      camera.image?.close?.();
      Object.assign(camera, { image: bitmap, meta: parsed.meta, source: bridge?.options?.source, generation: bridge?.generation, drawn: false, receivedAt: Date.now() });
      camera.frames = [...camera.frames.filter((t) => camera.receivedAt - t < 1000), camera.receivedAt];
      camera.fps = camera.frames.length;
      drawCamera();
    } catch { /* a broken image is skipped */ } finally { camera.decoding = false; }
  }
  function drawCamera() {
    const box = $('#camera-box');
    const fresh = camera.meta && Date.now() - camera.receivedAt < 1500;
    attr(box, 'data-state', !fresh ? 'none' : camera.meta.tracking ? 'tracking' : 'lost');
    const ctx = cameraCanvas.getContext?.('2d');
    if (!fresh || !ctx || !camera.image) return;
    const { width, height } = camera.image;
    if (cameraCanvas.width !== width || cameraCanvas.height !== height) {
      cameraCanvas.width = width; cameraCanvas.height = height;
      box.style.setProperty('--camera-aspect', String(width / height));
    }
    ctx.save();
    if (isLiveCamera(camera.source)) { ctx.translate(width, 0); ctx.scale(-1, 1); }  // a mirror, as the show
    ctx.drawImage(camera.image, 0, 0);
    // overlays as the show's camera panel: the standing zone, the person (MediaPipe's skeleton, else PEAR's box)
    const meta = camera.meta;
    const accent = meta.tracking ? '#4cc38a' : '#e8a33a';
    const line = Math.max(1.5, width / 320);
    const zone = state?.bridge?.zone;
    const zoneColor = zone?.state === 'LOCKED' ? '#4cc38a' : zone?.state === 'GRACE' ? '#e8a33a' : '';
    if (ui.overlay.zone && zone?.calibrated) drawZone(ctx, width, height, line, zone, zoneColor);
    const lockedBox = zone?.calibrated && zone.present && zoneColor && zone.bbox;
    const personBox = lockedBox || meta.bbox;
    const pts = meta.perception === 'mediapipe' ? meta.landmarks : null;
    if (ui.overlay.person && !pts && personBox) {
      const [x0, y0, x1, y1] = personBox;
      ctx.strokeStyle = lockedBox ? zoneColor : accent;
      ctx.lineWidth = line * 1.4;
      ctx.strokeRect(x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height);
    }
    if (ui.overlay.person && pts) {
      ctx.lineCap = 'round';
      ctx.strokeStyle = 'rgba(255, 255, 255, .85)';
      ctx.lineWidth = line * 1.3;
      ctx.beginPath();
      for (const [a, b] of POSE) {
        const p = pts[a], q = pts[b];
        if (!p || !q || p[2] < .5 || q[2] < .5) continue;
        ctx.moveTo(p[0] * width, p[1] * height); ctx.lineTo(q[0] * width, q[1] * height);
      }
      ctx.stroke();
      ctx.fillStyle = accent;
      for (const p of pts) {
        if (!p || p[2] < .5) continue;
        ctx.beginPath(); ctx.arc(p[0] * width, p[1] * height, line * 1.6, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.restore();
    camera.drawn = true;
    syncRecording();
  }
  // the standing zone: the search limits (dashed) and its floor outline (filled while someone is locked)
  function drawZone(ctx, width, height, line, zone, zoneColor) {
    ctx.save();
    if (zone.crop_x) {
      ctx.setLineDash([line * 4, line * 3]);
      ctx.strokeStyle = 'rgba(255, 255, 255, .6)';
      ctx.lineWidth = line;
      ctx.beginPath();
      for (const x of zone.crop_x) { ctx.moveTo(x * width, 0); ctx.lineTo(x * width, height); }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (zone.quad?.length === 4) {
      const color = zoneColor || '#ffffff';
      ctx.beginPath();
      zone.quad.forEach(([x, y], i) => (i ? ctx.lineTo(x * width, y * height) : ctx.moveTo(x * width, y * height)));
      ctx.closePath();
      ctx.globalAlpha = zoneColor ? .22 : .1;
      ctx.fillStyle = color; ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = color; ctx.lineWidth = line * 1.2; ctx.stroke();
    }
    ctx.restore();
  }
  /* Why an overlay cannot be drawn right now ('' when it can). The person is drawn with either pose model (MediaPipe
     sends 2D landmarks, PEAR a person box); the standing zone needs PEAR and the zone calibration. */
  function overlayProblem(kind) {
    const b = state?.bridge, zone = b?.zone, perception = b?.options?.perception;
    if (!b) return '还没有连接到服务端';
    if (kind === 'person') return '';
    if (perception !== 'pear') return '站位区域需要 PEAR 姿态估计，可在右上角状态里切换';
    if (b.state !== 'running') return '重定向进程没有在运行';
    if (!b.options?.zone_file) return '服务端没有加载站位标定文件：请重启 arena play';
    if (!zone) return '还没有收到站位区域数据';
    if (zone.error) return '站位区域不可用：' + zone.error;
    if (!zone.calibrated) return '站位区域还没有标定（用 x2u-calib 标定）';
    if (!(zone.quad?.length === 4) && !zone.crop_x) return '站位标定里没有区域轮廓';
    return '';
  }
  function renderOverlays() {
    for (const b of $$('[data-overlay]')) {
      const problem = overlayProblem(b.dataset.overlay);
      attr(b, 'aria-pressed', !!ui.overlay[b.dataset.overlay]);
      attr(b, 'aria-disabled', !!problem);
    }
  }
  function renderPip() {
    attr($('#stage'), 'data-corner', ui.pip);
    $('#pip-size').innerHTML = '<svg aria-hidden="true"><use href="#p-' + (ui.pip === 'large' ? 'shrink' : 'expand') + '"/></svg><span>' +
      (ui.pip === 'large' ? '缩小' : '放大') + '</span>';
  }

  // ================================================================ actions
  /* Leaving the warm-up ends it (the robot stops following); the camera turns to the page's side (the warm-up: in
     front of the robot; the others: behind it, in front with their panel open). */
  async function setTab(tab) {
    if (tab === ui.tab) return;
    const from = ui.tab;
    ui.tab = tab;
    store.set('tab', tab);
    history.replaceState(null, '', '#' + tab);
    render();
    if (!state) return;
    if (from === 'mocap' && state.mocap?.on) await command({ command: 'mocap_stop' });
    aim($('#dock').getBoundingClientRect().top, CAMERA_MS);
    setMoving(CAMERA_MS);
  }
  async function startWarmup(trigger) {
    if (state.game.state === 'running' && !await confirmDialog({ title: '开始热身？', body: '开始热身会结束当前这一局，已经打完的墙会保留成绩。', ok: '结束并开始热身' })) return;
    if (state.capture.state === 'recording' && !await confirmDialog({ title: '开始热身？', body: '开始热身会停止当前采集，录下的内容可以回到「采集」里挑选。', ok: '停止采集并开始热身' })) return;
    await command({ command: 'mocap_start' }, trigger);
  }
  async function startGame(trigger, solo) {
    if (solo) return command({ command: 'game_start', kind: 'match', hole: solo, speed: ui.speed }, trigger);
    const payload = ui.kind === 'ranked' ? { command: 'game_start', kind: 'ranked', player: ui.player.trim() }
      : ui.pick === 'hole' ? { command: 'game_start', kind: 'match', hole: ui.hole, speed: ui.speed }
        : { command: 'game_start', kind: 'match', level: ui.level, count: ui.count, speed: ui.speed };
    const r = await command(payload, trigger);
    if (r) hideSplash();
    return r;
  }
  async function toggleGame() {
    const g = state.game;
    if (g.state === 'running') {
      if (await confirmDialog({ title: '结束本局？', body: '已经打完的墙会保留成绩。', ok: '结束本局', danger: true })) await command({ command: 'game_stop' }, $('#primary'));
      return;
    }
    if (!$('#primary').disabled) await startGame($('#primary'));
  }
  async function startCapture() {
    if (state.game.state === 'running' && !await confirmDialog({ title: '开始采集？', body: '开始采集会结束当前这一局。', ok: '结束并开始采集' })) return;
    if (state.capture.state === 'review' && ui.picks.length &&
        !await confirmDialog({ title: '重新采集？', body: '还有 ' + ui.picks.length + ' 个候选没有保存，重新采集会丢掉它们。', ok: '丢掉并重新采集', danger: true })) return;
    await command({ command: 'capture_start' }, $('#primary'));
  }
  async function saveCapture() {
    const items = ui.picks.map((p) => ({ index: p.index, level: p.level, dilate_cm: p.dilate }));
    const r = await command({ command: 'capture_save', items }, $('#primary'));
    if (!r) return;
    const now = Date.now();
    r.saved.forEach((id) => ui.fresh.set(id, now));
    const by = {};
    r.saved.forEach((id) => { by[levelOf(id)] = (by[levelOf(id)] || 0) + 1; });
    notify('已保存 ' + r.saved.length + ' 个空隙：' + Object.entries(by).map(([l, n]) => lvName(l) + ' ' + n).join('，'));
    ui.picks = [];
    renderPicks();
    showFrame();
  }
  function setFullscreen(on) {
    if (on) document.body.setAttribute('data-stage-fullscreen', '');
    else document.body.removeAttribute('data-stage-fullscreen');
    if (on && !document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
    if (!on && document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
  }

  // ============================================================== framing
  /* The robot goes in the middle of the scene the floating dock leaves free above it (the panel open: higher up;
     closed: just above the control bar). The page measures that, the server pitches the camera from behind the robot
     (``frame``); sent again when the dock or the scene change size. */
  let frameSent = null, aimTimer = null;
  function measureFrame() {
    const stage = $('#stage').getBoundingClientRect(), dock = $('#dock').getBoundingClientRect();
    if (!stage.height || !dock.height) return null;
    return Math.min(0.9, Math.max(0.05, (dock.top - stage.top) / 2 / stage.height));
  }
  function scheduleFrame(delay = 260) {
    clearTimeout(aimTimer);
    aimTimer = setTimeout(() => {
      const y = measureFrame();
      if (y === null || !state || live.unavailable()) return;
      if (frameSent !== null && Math.abs(y - frameSent) < 0.015) return;
      frameSent = y;
      kit.request('/api/command', { command: 'frame', y: Math.round(y * 1000) / 1000, side: viewSide() }).catch(() => { frameSent = null; });
    }, delay);
  }
  function aim(top, ms) {  // the view for a dock top at ``top`` (px), reached in ``ms``
    clearTimeout(aimTimer);
    const stage = $('#stage').getBoundingClientRect();
    if (!stage.height || !state || live.unavailable()) return;
    const y = Math.min(0.9, Math.max(0.05, (top - stage.top) / 2 / stage.height));
    frameSent = y;
    kit.request('/api/command', { command: 'frame', y: Math.round(y * 1000) / 1000, side: viewSide(), ms }).catch(() => { frameSent = null; });
  }
  /* The robot seen from in front (the warm-up; an open panel: it turns to face the player) or from behind. */
  const viewSide = () => (ui.tab === 'mocap' || ui.applied ? 'front' : 'back');
  if (typeof ResizeObserver === 'function') {
    new ResizeObserver(() => fitPanel()).observe($('#target'));  // the corner cards grow with 放大 and with the fit line
    const watch = new ResizeObserver(() => { if (!ui.moving) scheduleFrame(); });
    watch.observe($('#stage'));
    watch.observe($('#dock'));
  }


  // ============================================================== the round's report
  /* The summary when a round ends: the total counted up, then the grade stamped with its tier's effect (perfect:
     a shine and a big burst of confetti; great: a glow and confetti; pass: a pulse and a few sparks; crash: the card
     cracks and shakes), the walls flipping in one by one with how the player got there, where they hit, a few
     findings and, ranked, the place on the board. */
  let reportTimers = [], confettiRun = null;
  const later = (ms, f) => reportTimers.push(setTimeout(f, ms));
  function openReport() {
    const g = state?.game, rep = g?.report;
    if (!rep) return;
    hideSplash();
    reportTimers.forEach(clearTimeout);
    reportTimers = [];
    const box = $('#report'), card = $('#report-card');
    card.classList.remove('landed');
    attr(card, 'data-grade', rep.grade);
    attr(box, 'data-grade', rep.grade);
    const stars = STARS[rep.grade] || 0;
    $$('#report-stars i').forEach((el, k) => { el.classList.toggle('on', k < stars); el.style.setProperty('--k', String(k)); });
    $$('#report-stars :is(b, u, s)').forEach((el) => el.remove());  // the last report's stars and sparks
    $('#report-gauge').style.setProperty('--p', '0');
    renderNextStar(rep.total);
    const kind = $('#report-kind');
    attr(kind, 'data-kind', rep.kind);
    kind.innerHTML = rep.kind === 'ranked' ? '<svg aria-hidden="true"><use href="#p-ranked"/></svg>排位 · ' + escapeHTML(rep.player || '') : '匹配';
    text('#report-score', '0');
    text('#report-grade', GRADES[rep.grade]);
    text('#report-verdict', rep.complete ? VERDICTS[rep.grade] : '中途结束：打了 ' + rep.walls + ' / ' + rep.planned + ' 面墙。');
    renderReportRank(rep);
    renderReportWalls(g, rep);
    renderReportParts(rep);
    renderReportInsights(g, rep);
    const boardWrap = $('#report-board-wrap');
    show(boardWrap, rep.kind === 'ranked');
    if (rep.kind === 'ranked') kit.html('#report-board', boardRows(rep.ranked?.board || [], rep.player) || '<p class="empty-note">还没有成绩</p>');
    attr(card, 'data-ranked', rep.kind === 'ranked');
    card.scrollTop = 0;
    box.hidden = false;
    for (const el of [box, card]) { el.style.animation = 'none'; void el.offsetWidth; el.style.animation = ''; }  // replay the entrance
    placeRail();
    renderStill();
    $('#report-again').focus({ preventScroll: true });
    // the total counts up, then lands
    const start = performance.now(), target = rep.total, digits = target % 1 ? 1 : 0;
    const count = (now) => {
      if (box.hidden) return;
      const t = Math.min(1, (now - start - 250) / 1100);
      const k = t > 0 ? 1 - Math.pow(1 - t, 4) : 0;
      if (t > 0) text('#report-score', fmt(target * k, t < 1 ? 0 : digits));
      $('#report-gauge').style.setProperty('--p', (target * k).toFixed(2));  // the ring fills with the count
      $('#report-next').style.setProperty('--p', nextAt(target * k).toFixed(2));  // and the next-star bar
      for (const m of $$('#report-next [data-mark]')) m.classList.toggle('got', target * k >= Number(m.dataset.min));
      if (t < 1) requestAnimationFrame(count);
      else {
        card.classList.add('landed');
        slamStars(stars, () => {  // the stars, then the party (bronze: the card settles with a bounce first)
          if (rep.grade === 'pass') card.animate([{ translate: '0 0' }, { translate: '0 -14px' }, { translate: '0 0' }, { translate: '0 -5px' }, { translate: '0 0' }],
            { duration: 700, easing: 'ease-out' });
          celebrate(rep.grade);
        });
      }
    };
    requestAnimationFrame(count);
    $$('#report-walls li').forEach((li, i) => later(450 + i * 140, () => li.classList.add('in')));
    later(900, () => $$('#report-parts .part').forEach((p) => p.style.setProperty('--w', p.dataset.w)));
    $$('#report-insights li').forEach((li, i) => later(1300 + i * 160, () => li.classList.add('in')));
  }
  /* The report's scroll rail (only when it does not fit): beside the card, its tone, longer as it scrolls (the show's). */
  function placeRail() {
    const box = $('#report'), card = $('#report-card'), rail = $('#report-rail');
    if (box.hidden) return;
    const range = card.scrollHeight - card.clientHeight;
    show(rail, range > 4);
    if (range <= 4) return;
    const b = box.getBoundingClientRect(), r = card.getBoundingClientRect();
    rail.style.left = (r.right - b.left + 8) + 'px';
    rail.style.top = (r.top - b.top + 14) + 'px';
    rail.style.height = (r.height - 28) + 'px';
    rail.style.setProperty('--p', (100 * card.scrollTop / range).toFixed(1) + '%');
    rail.style.setProperty('--rail', getComputedStyle(card).getPropertyValue('--tone').trim() || '#e27440');
  }
  $('#report-card').addEventListener('scroll', placeRail, { passive: true });
  window.addEventListener('resize', placeRail);
  window.addEventListener('resize', fitPanel);
  function closeReport() {
    if ($('#report').hidden) return;
    reportTimers.forEach(clearTimeout);
    reportTimers = [];
    if (confettiRun) cancelAnimationFrame(confettiRun);
    confettiRun = null;
    const canvas = $('#confetti');
    canvas.getContext?.('2d')?.clearRect(0, 0, canvas.width, canvas.height);
    $('#report').hidden = true;
    renderStill();
  }
  function renderReportRank(rep) {
    const el = $('#report-rank'), r = rep.ranked;
    show(el, !!r);
    if (!r) return;
    if (r.void) { el.innerHTML = '<span class="void">中途结束的排位不计入排位榜</span>'; return; }
    let delta = '';
    if (r.best_before !== null && r.best_before !== undefined) {
      const d = rep.total - r.best_before;
      delta = d > 0 ? '<span class="delta">比之前最好 +' + fmt(d, 1) + '</span>' : '<span class="delta" data-down="true">之前最好 ' + fmt(r.best_before, 1) + '</span>';
    }
    el.innerHTML = '<span class="place">第 ' + r.rank + ' 名</span><span class="muted">共 ' + r.of + ' 人</span>' +
      (r.record ? '<span class="record">' + (r.best_before === null || r.best_before === undefined ? '首次上榜' : '个人新纪录') + '</span>' : '') + delta;
  }
  function renderReportWalls(g, rep) {
    const best = rep.best, readyFit = g.ready_fit || 0.9;
    kit.html('#report-walls', g.results.map((r) => {
      const ready = r.ready_s !== null && r.ready_s !== undefined;
      return '<li data-grade="' + r.grade + '"' + (r.n === best && rep.walls > 1 ? ' class="best"' : '') + '>' +
        '<div class="wall-top"><small>第 ' + r.n + ' 面 · ' + lvName(r.level || levelOf(r.hole)) + '</small><b>' + fmt(r.score, 0) + '</b></div>' +
        '<img src="/api/play/result/' + r.n + '.png?g=' + state.game_serial + '" alt="">' +
        '<div class="wall-mid"><span class="wall-grade">' + (r.shattered ? '撞碎' : GRADES[r.grade]) + '</span>' + miniStars(r.grade) + '</div>' +
        (r.n === best && rep.walls > 1 ? '<em class="crown">最佳</em>' : '') +
        readyStrip(r.curve || [], readyFit) +
        '<span class="ready" data-late="' + !ready + '">' + (ready ? '提前 ' + fmt(r.ready_s, 1) + ' 秒摆到位' : '墙到时还没摆到位') + '</span></li>';
    }).join(''));
  }
  /* The last seconds before the wall, left to right up to the wall (the bar at the end): green while in place. Its green
     tail is what "提前 X 秒摆到位" under it says, no axis to read. */
  /* The next star: the marks where the stars begin (the server's grades), and what is left to the next one. */
  const NEXT_FROM = 40;  // the next-star bar shows NEXT_FROM .. 100 (the stars' marks spread out, not crowded at the end)
  const nextAt = (score) => Math.min(100, Math.max(0, (score - NEXT_FROM) / (100 - NEXT_FROM) * 100));
  function renderNextStar(total) {
    const mins = Object.fromEntries((state?.game?.grades || []).map((g) => [g.grade, g.min]));
    const bar = $('#report-next');
    bar.style.setProperty('--p', '0');
    for (const m of $$('[data-mark]', bar)) {
      m.dataset.min = String(mins[m.dataset.mark] ?? 100);
      m.style.setProperty('--at', nextAt(mins[m.dataset.mark] ?? 100) + '%');
      m.classList.remove('got');
    }
    const next = ['pass', 'great', 'perfect'].find((g) => total < (mins[g] ?? 101));
    for (const m of $$('[data-mark]', bar)) m.classList.toggle('next', m.dataset.mark === next);
    const label = $('#report-next-text');
    if (!next) { label.textContent = '满星！'; return; }
    const need = Math.max(0.1, mins[next] - total), stars = STARS[next];
    label.innerHTML = '再 <em class="numeric">' + fmt(need, need < 1 ? 1 : 0) + '</em> 分就是 ' + '★'.repeat(stars) + ' ' + stars + ' 颗星';
  }
  function miniStars(grade) {
    const n = STARS[grade] || 0;
    return '<span class="mini-stars" aria-hidden="true">' + [0, 1, 2].map((k) => '<i' + (k < n ? ' class="on"' : '') + '></i>').join('') + '</span>';
  }
  function readyStrip(values, readyFit) {
    return '<div class="ready-strip" aria-hidden="true">' + values.map((v, i) =>
      '<i data-in="' + (v >= readyFit) + '" style="--i:' + i + '"></i>').join('') + '<em></em></div>';
  }
  function renderReportParts(rep) {
    const parts = Object.entries(rep.parts || {}).sort((a, b) => b[1] - a[1]);
    const most = parts.length ? parts[0][1] : 0;
    kit.html('#report-parts', most <= 0 ? '<p class="clean">每一面都没有哪个部位撞墙，漂亮！</p>' : parts.map(([part, cm2], i) =>
      '<div class="part' + (i === 0 ? ' top' : '') + (cm2 ? '' : ' none') + '" data-w="' + (100 * cm2 / most).toFixed(1) + '%"><span>' +
      (PART_NAMES[part] || part) + '</span><i></i></div>').join(''));  // the bars compare the parts, no numbers needed
  }
  function renderReportInsights(g, rep) {
    const res = g.results, byN = (n) => res.find((r) => r.n === n);
    const items = [];
    const best = byN(rep.best);
    if (best) items.push(['★', '最好的一面：<b>第 ' + best.n + ' 面 · ' + fmt(best.score, 0) + ' 分</b>']);
    const worst = rep.worst ? byN(rep.worst) : null;
    if (worst) {
      const part = Object.entries(worst.parts || {}).sort((a, b) => b[1] - a[1])[0];
      items.push(['↓', '最需要改进：<b>第 ' + worst.n + ' 面 · ' + fmt(worst.score, 0) + ' 分</b>' + (part ? '，主要是' + (PART_NAMES[part[0]] || part[0]) + '撞墙' : '')]);
    }
    if (rep.ready_avg !== null && rep.ready_avg !== undefined) {
      items.push(['⏱', '平均提前 <b>' + fmt(rep.ready_avg, 1) + ' 秒</b>摆到位' +
        (rep.ready_n < rep.walls ? '，其余几面墙到时还在调整' : '')]);
    } else items.push(['⏱', '没有一面在墙到之前摆到位：看到空隙就先摆好姿势，会稳很多']);
    if (rep.clean) items.push(['✓', '<b>' + rep.clean + ' 面</b>完全没有碰到墙']);
    if (rep.shattered) items.push(['✸', '<b>' + rep.shattered + ' 面</b>墙被撞碎']);
    kit.html('#report-insights', items.map(([icon, body]) => '<li><i aria-hidden="true">' + icon + '</i><span>' + body + '</span></li>').join(''));
  }
  /* Confetti over the report: a burst from the top centre (perfect: from both sides too). */
  /* The earned stars slam down one by one, each harder than the one before: dropped from higher and bigger, the card
     jolted further (down, a twist, a squash, bouncing back), more sparks, the score ring thumping; the third flashes
     the whole screen. ``done`` once the last one has hit. */
  const SLAMS = [
    { at: 180, ms: 430, jolt: 5, turn: 0.5, squash: 0.006 },
    { at: 680, ms: 490, jolt: 11, turn: -1.1, squash: 0.013 },
    { at: 1240, ms: 570, jolt: 19, turn: 2.0, squash: 0.024 },
  ];
  const IMPACT = 0.58;  // where in its fall a star hits (star-slam's 58 %)
  function slamStars(n, done) {
    const holder = $('#report-stars'), slots = $$('#report-stars i');
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    for (let k = 0; k < n; k++) {
      const slot = slots[k], s = SLAMS[k];
      later(calm ? 0 : s.at, () => {
        const star = document.createElement('b');
        star.className = 'star-gold';
        star.style.left = slot.offsetLeft + 'px';
        star.style.top = slot.offsetTop + 'px';
        star.style.setProperty('--f', String(k));
        star.style.setProperty('--ms', s.ms + 'ms');
        if (calm) star.style.animation = 'none';
        holder.appendChild(star);
        if (!calm) later(s.ms * IMPACT, () => starImpact(slot, k, s));
      });
    }
    later(n && !calm ? SLAMS[n - 1].at + SLAMS[n - 1].ms * IMPACT + 150 : 0, done);
  }
  function starImpact(slot, k, s) {
    const holder = $('#report-stars'), card = $('#report-card');
    const x = slot.offsetLeft + slot.offsetWidth / 2, y = slot.offsetTop + slot.offsetHeight / 2;
    const ring = document.createElement('u');
    ring.className = 'star-ring';
    ring.style.left = x + 'px'; ring.style.top = y + 'px';
    ring.style.setProperty('--f', String(k));
    ring.addEventListener('animationend', () => ring.remove(), { once: true });
    holder.appendChild(ring);
    for (let i = 0, count = 7 + k * 4; i < count; i++) {
      const spark = document.createElement('s'), a = Math.random() * Math.PI * 2, d = 16 + k * 12 + Math.random() * 18;
      spark.className = 'star-spark';
      spark.style.left = x + 'px'; spark.style.top = y + 'px';
      holder.appendChild(spark);
      spark.animate([{ transform: 'translate(-50%, -50%) scale(1)', opacity: 1 },
        { transform: 'translate(calc(-50% + ' + (Math.cos(a) * d).toFixed(1) + 'px), calc(-50% + ' + (Math.sin(a) * d).toFixed(1) + 'px)) scale(.2)', opacity: 0 }],
      { duration: 380 + k * 90, easing: 'cubic-bezier(.2, .8, .3, 1)' }).onfinish = () => spark.remove();
    }
    const j = s.jolt, t = s.turn, q = s.squash;  // the card takes the blow
    card.animate([
      { translate: '0 0', rotate: '0deg', scale: '1' },
      { translate: '0 ' + j + 'px', rotate: t + 'deg', scale: (1 + q) + ' ' + (1 - q), offset: 0.16 },
      { translate: '0 ' + (-j * 0.45) + 'px', rotate: (-t * 0.5) + 'deg', scale: '1', offset: 0.42 },
      { translate: '0 ' + (j * 0.18) + 'px', rotate: (t * 0.2) + 'deg', scale: '1', offset: 0.68 },
      { translate: '0 0', rotate: '0deg', scale: '1' },
    ], { duration: 420 + k * 110, easing: 'ease-out' });
    $('.report-gauge').animate([{ scale: '1' }, { scale: String(1.04 + k * 0.035) }, { scale: '1' }], { duration: 300 + k * 70, easing: 'ease-out' });
    if (k === 2) $('#report').animate([{ filter: 'brightness(1.4)' }, { filter: 'none' }], { duration: 480, easing: 'ease-out' });
  }
  /* The canvas show after the stars, each tier its own: gold (confetti from three sides, seven fireworks, twinkling
     stars, then gold leaf drifting down), emerald (confetti, three fireworks, orbs of light rising), sky (a light
     shower of blue and white), brick (the wall's pieces dropping across the screen). */
  function celebrate(grade) {
    const canvas = $('#confetti'), ctx = canvas.getContext?.('2d');
    if (!ctx || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    if (confettiRun) cancelAnimationFrame(confettiRun);
    const scale = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = Math.round(w * scale); canvas.height = Math.round(h * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    const palette = { perfect: ['#ffc93c', '#f2b630', '#fff1b8', '#e27440', '#ffffff', '#c48704'], great: ['#ffffff', '#e3e9f2', '#b9c5d4', '#8796a9'],
      pass: ['#e3a46b', '#c97a3d', '#ffe3c6', '#8e4c1f'], crash: ['#e27440', '#b9552a', '#d9784a', '#8a3d1c'] }[grade];
    const parts = [], timers = [];
    const rand = (a, b) => a + Math.random() * (b - a);
    const paper = (x, y, angle, spread, speed, n) => {  // confetti strips
      for (let i = 0; i < n; i++) {
        const a = angle + (Math.random() - 0.5) * spread, v = speed * rand(0.55, 1.15);
        parts.push({ kind: 'paper', x, y, vx: Math.cos(a) * v, vy: Math.sin(a) * v, r: Math.random() * Math.PI, vr: rand(-0.2, 0.2),
          s: rand(5, 11), c: palette[i % palette.length], life: 1, fade: 0.0055, g: 0.32, drag: 0.99 });
      }
    };
    const firework = (x, y, colors) => {  // a burst of glowing sparks with short trails
      const n = 70, base = rand(0, Math.PI * 2);
      for (let i = 0; i < n; i++) {
        const a = base + (i / n) * Math.PI * 2, v = rand(3.2, 6.4);
        parts.push({ kind: 'spark', x, y, px: x, py: y, vx: Math.cos(a) * v, vy: Math.sin(a) * v, s: rand(1.6, 2.8),
          c: colors[i % colors.length], life: 1, fade: rand(0.012, 0.018), g: 0.06, drag: 0.965 });
      }
      parts.push({ kind: 'flash', x, y, life: 1, fade: 0.06, s: 46, c: colors[0] });
    };
    const twinkle = (n, c = '#fff6cf') => {
      for (let i = 0; i < n; i++) {
        parts.push({ kind: 'star', x: rand(0, w), y: rand(0, h * 0.8), s: rand(4, 9), c, life: 1, fade: rand(0.006, 0.012),
          phase: rand(0, Math.PI * 2), delay: rand(0, 120) });
      }
    };
    const leaf = (n, colors = ['#ffd56b', '#f2b630', '#fff1b8']) => {  // metal leaf drifting down, swaying
      for (let i = 0; i < n; i++) {
        parts.push({ kind: 'leaf', x: rand(0, w), y: rand(-h * 0.5, -10), vx: 0, vy: rand(0.6, 1.4), r: rand(0, 6), vr: rand(-0.06, 0.06),
          s: rand(6, 12), c: colors[i % colors.length], life: 1, fade: 0.0022, g: 0, drag: 1, phase: rand(0, 6), delay: rand(0, 90) });
      }
    };
    const orbs = (n) => {  // soft orbs of light rising from the bottom
      for (let i = 0; i < n; i++) {
        parts.push({ kind: 'orb', x: rand(0, w), y: h + rand(10, 160), vx: rand(-0.3, 0.3), vy: rand(-1.6, -0.7), s: rand(6, 18),
          c: palette[i % 3], life: 1, fade: rand(0.003, 0.006), g: -0.004, drag: 1, phase: rand(0, 6), delay: rand(0, 140) });
      }
    };
    const dust = (n) => {  // dust puffing up where the pieces land
      for (let i = 0; i < n; i++) {
        parts.push({ kind: 'orb', x: rand(0, w), y: h + rand(-40, 20), vx: rand(-0.6, 0.6), vy: rand(-1.2, -0.4), s: rand(30, 70),
          c: 'rgba(190, 160, 140, .9)', life: 1, fade: rand(0.006, 0.01), g: 0.004, drag: 0.99, phase: rand(0, 6), delay: rand(20, 90), dull: true });
      }
    };
    const chunks = (n) => {  // the wall's pieces dropping across the screen
      for (let i = 0; i < n; i++) {
        const pts = Array.from({ length: 5 }, (_, k) => { const a = (k / 5) * Math.PI * 2 + rand(-0.4, 0.4), r = rand(0.55, 1); return [Math.cos(a) * r, Math.sin(a) * r]; });
        parts.push({ kind: 'chunk', x: rand(0, w), y: rand(-h * 0.6, -20), vx: rand(-1.2, 1.2), vy: rand(2, 6), r: rand(0, 6), vr: rand(-0.12, 0.12),
          s: rand(10, 30), c: palette[i % palette.length], pts, life: 1, fade: 0.003, g: 0.38, drag: 0.995 });
      }
    };
    if (grade === 'perfect') {
      paper(w / 2, h * 0.3, -Math.PI / 2, Math.PI * 1.1, 13, 140);
      paper(0, h * 0.78, -Math.PI / 3, 0.7, 18, 80);
      paper(w, h * 0.78, -Math.PI * 2 / 3, 0.7, 18, 80);
      twinkle(90);
      const gold = ['#fff1b8', '#ffc93c', '#ffd56b', '#ffffff'], hot = ['#ff9f6b', '#e27440', '#fff1b8'], white = ['#ffffff', '#fff6cf', '#ffc93c'];
      [[0.22, 0.25, gold], [0.78, 0.22, hot], [0.5, 0.14, white], [0.32, 0.4, gold], [0.68, 0.36, hot], [0.15, 0.55, gold], [0.85, 0.5, white]]
        .forEach(([fx, fy, c], k) => timers.push(setTimeout(() => firework(w * fx, h * fy, c), 200 + k * 380)));
      timers.push(setTimeout(() => leaf(70), 1400));
    } else if (grade === 'great') {  // silver: no fireworks (gold's own); silver confetti, glitter drifting down, twinkles
      paper(w / 2, h * 0.3, -Math.PI / 2, Math.PI * 1.0, 11, 90);
      twinkle(50, '#f4f8ff');
      timers.push(setTimeout(() => leaf(80, ['#ffffff', '#dfe6f0', '#b3c0d0']), 500));
    } else if (grade === 'pass') {  // bronze: warm bubbles of light rising, a little confetti
      paper(w / 2, h * 0.25, -Math.PI / 2, Math.PI * 0.9, 8, 40);
      orbs(44);
    } else {  // brick: the pieces drop, dust puffs up
      chunks(46);
      dust(16);
    }
    let last = performance.now();
    const start = last;
    const tick = (now) => {
      const dt = Math.min(2, (now - last) / 16.7);
      last = now;
      ctx.clearRect(0, 0, w, h);
      let alive = 0;
      for (const p of parts) {
        if (p.delay > 0) { p.delay -= dt; alive++; continue; }
        p.life -= p.fade * dt;
        if (p.life <= 0) continue;
        if (p.vx !== undefined) {
          p.px = p.x; p.py = p.y;
          p.vy += p.g * dt; p.vx *= p.drag; p.vy *= p.drag;
          if (p.kind === 'leaf' || p.kind === 'orb') p.x += Math.sin(now / 500 + p.phase) * (p.kind === 'leaf' ? 0.9 : 0.4) * dt;
          p.x += p.vx * dt; p.y += p.vy * dt;
          if (p.r !== undefined) p.r += p.vr * dt;
          if (p.y > h + 40 || p.y < -200) continue;
        }
        alive++;
        ctx.save();
        if (p.kind === 'paper') {
          ctx.globalAlpha = Math.min(1, p.life * 2); ctx.translate(p.x, p.y); ctx.rotate(p.r);
          ctx.fillStyle = p.c; ctx.fillRect(-p.s / 2, -p.s / 4, p.s, p.s / 2);
        } else if (p.kind === 'spark') {
          ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = Math.min(1, p.life * 1.6);
          ctx.strokeStyle = p.c; ctx.lineWidth = p.s; ctx.lineCap = 'round';
          ctx.beginPath(); ctx.moveTo(p.px - p.vx * 2, p.py - p.vy * 2); ctx.lineTo(p.x, p.y); ctx.stroke();
        } else if (p.kind === 'flash') {
          ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = p.life * 0.8;
          const g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, p.s * (2 - p.life));
          g.addColorStop(0, '#ffffff'); g.addColorStop(0.3, p.c); g.addColorStop(1, 'rgba(255,255,255,0)');
          ctx.fillStyle = g; ctx.beginPath(); ctx.arc(p.x, p.y, p.s * (2 - p.life), 0, Math.PI * 2); ctx.fill();
        } else if (p.kind === 'star') {
          const tw = 0.5 + 0.5 * Math.sin(now / 160 + p.phase);
          ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = p.life * tw; ctx.translate(p.x, p.y); ctx.fillStyle = p.c;
          const r = p.s * (0.6 + 0.4 * tw);
          ctx.beginPath();
          for (let k = 0; k < 8; k++) { const a = (k / 8) * Math.PI * 2, rr = k % 2 ? r * 0.22 : r; ctx.lineTo(Math.cos(a) * rr, Math.sin(a) * rr); }
          ctx.fill();
        } else if (p.kind === 'leaf') {
          ctx.globalAlpha = Math.min(1, p.life * 2); ctx.translate(p.x, p.y); ctx.rotate(p.r);
          ctx.scale(1, Math.abs(Math.sin(now / 300 + p.phase)) * 0.8 + 0.2);  // flipping as it falls
          ctx.fillStyle = p.c; ctx.fillRect(-p.s / 2, -p.s / 2, p.s, p.s);
        } else if (p.kind === 'orb') {
          if (!p.dull) ctx.globalCompositeOperation = 'lighter';
          ctx.globalAlpha = Math.min(1, p.life * 1.5) * (p.dull ? 0.35 : 0.7);
          const g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, p.s);
          g.addColorStop(0, p.dull ? p.c : '#ffffff'); g.addColorStop(0.35, p.c); g.addColorStop(1, 'rgba(255,255,255,0)');
          ctx.fillStyle = g; ctx.beginPath(); ctx.arc(p.x, p.y, p.s, 0, Math.PI * 2); ctx.fill();
        } else if (p.kind === 'chunk') {
          ctx.globalAlpha = Math.min(1, p.life * 3); ctx.translate(p.x, p.y); ctx.rotate(p.r); ctx.fillStyle = p.c;
          ctx.beginPath(); p.pts.forEach(([x, y], k) => (k ? ctx.lineTo(x * p.s, y * p.s) : ctx.moveTo(x * p.s, y * p.s))); ctx.closePath(); ctx.fill();
          ctx.fillStyle = 'rgba(255,255,255,.18)'; ctx.fillRect(-p.s * 0.4, -p.s * 0.4, p.s * 0.35, p.s * 0.2);
        }
        ctx.restore();
      }
      const pending = timers.length && performance.now() - start < 4500;
      confettiRun = (alive || pending) && !$('#report').hidden ? requestAnimationFrame(tick) : null;
      if (!confettiRun) { ctx.clearRect(0, 0, w, h); timers.forEach(clearTimeout); }
    };
    confettiRun = requestAnimationFrame(tick);
  }

  // ============================================================== scroll rails
  /* As the show's panels: no scrollbar; a thin rail beside a scrolling area fills (the wall's orange) as it scrolls,
     only while there is something to scroll. ``axis``: y (rail on the right) or x (along the bottom). */
  function railify(scroller, axis = 'y') {
    const host = document.createElement('div');
    host.className = 'rail-host';
    host.dataset.axis = axis;
    scroller.parentNode.insertBefore(host, scroller);
    host.appendChild(scroller);
    scroller.classList.add('rail-scroll');
    const rail = document.createElement('div');
    rail.className = 'scroll-progress';
    rail.dataset.axis = axis;
    rail.setAttribute('aria-hidden', 'true');
    rail.hidden = true;
    host.appendChild(rail);
    let queued = false;
    const update = () => {
      queued = false;
      const range = axis === 'x' ? scroller.scrollWidth - scroller.clientWidth : scroller.scrollHeight - scroller.clientHeight;
      const visible = range > 2 && (axis === 'x' ? scroller.clientWidth : scroller.clientHeight) > 0;
      if (rail.hidden === visible) rail.hidden = !visible;
      const at = axis === 'x' ? scroller.scrollLeft : scroller.scrollTop;
      rail.style.setProperty('--scroll-progress', (visible ? 100 * Math.min(1, Math.max(0, at / range)) : 0).toFixed(1) + '%');
    };
    const later = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
    scroller.addEventListener('scroll', later, { passive: true });
    if (typeof ResizeObserver === 'function') new ResizeObserver(later).observe(scroller);
    if (typeof MutationObserver === 'function') new MutationObserver(later).observe(scroller, { childList: true, subtree: true, attributes: true, attributeFilter: ['hidden'] });
    later();
  }
  /* The panel's columns: a fixed header (their h2), the rest scrolls; the row of columns scrolls sideways. */
  for (const col of $$('.cols > .col')) {
    const body = document.createElement('div');
    body.className = 'col-body';
    for (const child of [...col.children]) if (!(child.tagName === 'H2' && child === col.firstElementChild)) body.appendChild(child);
    col.appendChild(body);
    railify(body, 'y');
  }
  railify($('#cols'), 'x');
  railify($('#queue'), 'x');
  railify($('#ranked-set'), 'x');

  // ============================================================== events
  document.addEventListener('click', async (event) => {
    const t = event.target;
    if (t.closest('#splash')) { hideSplash(); return; }
    if (t === $('#report')) { closeReport(); return; }  // the dimmed scene around the report
    const goto = t.closest('[data-goto]');
    if (goto) { ui.review = Math.round(Number(goto.dataset.goto) / state.capture.stride); showFrame(); return; }
    const b = t.closest('button');
    if (!b || b.disabled || !state) return;
    const d = b.dataset;
    if (d.overlay) {
      if (b.getAttribute('aria-disabled') === 'true') { notify(overlayProblem(d.overlay)); return; }
      ui.overlay[d.overlay] = !ui.overlay[d.overlay];
      store.set('overlay-' + d.overlay, ui.overlay[d.overlay] ? 'on' : 'off');
      renderOverlays();
      drawCamera();
    } else if (d.tab) await setTab(d.tab);
    else if (d.view === 'play' || d.view === 'recenter' || d.view === 'camera') {
      if (d.view === 'camera') frameSent = null;
      await command({ command: d.view }, b);
    } else if (d.view === 'fullscreen') { setFullscreen(!document.body.hasAttribute('data-stage-fullscreen')); render(); }
    else if (d.view) await command({ command: 'settings', [d.view]: !state.playback[d.view] }, b);
    else if (d.gotoTab) setTab(d.gotoTab);
    else if (d.command) await command({ command: d.command }, b);
    else if (d.perception) { if (d.perception !== state.bridge.options?.perception) await command({ command: 'bridge', perception: d.perception }, b); }
    else if (d.pick) { ui.pick = d.pick; store.set('pick', d.pick); render(); }
    else if (d.roundKind) { ui.kind = d.roundKind; store.set('kind', ui.kind); render(); }
    else if (d.rankedSpeed) {
      if (d.rankedSpeed !== state.ranked.speed) await setRanked(state.ranked.holes, d.rankedSpeed, b);
    } else if (d.unrank) await setRanked(state.ranked.holes.filter((h) => h !== d.unrank), state.ranked.speed, b);
    else if (d.rankToggle !== undefined) {
      const list = state.ranked.holes, inRanked = list.includes(ui.hole);
      const r = await setRanked(inRanked ? list.filter((h) => h !== ui.hole) : [...list, ui.hole], state.ranked.speed, b);
      if (r && !inRanked) notify('已加入排位关卡（第 ' + r.ranked.holes.length + ' 面）');
    }
    else if (LEVELS[d.chooseLevel]) { ui.level = d.chooseLevel; store.set('level', d.chooseLevel); render(); }
    else if (d.speed) { ui.speed = d.speed; store.set('speed', d.speed); render(); }
    else if (d.filter) { ui.libFilter = d.filter; store.set('lib-filter', d.filter); render(); }
    else if (d.hole) {
      ui.hole = ui.hole === d.hole ? null : d.hole;
      if (ui.hole) { ui.pick = 'hole'; store.set('pick', 'hole'); }
      store.set('hole', ui.hole || '');
      render();
    } else if (d.move) {
      if (d.move === levelOf(ui.hole)) return;
      const r = await command({ command: 'hole_level', id: ui.hole, level: d.move }, b);
      if (r) { ui.hole = r.id; store.set('hole', r.id); notify('已移到' + lvName(d.move)); render(); }
    } else if (d.solo !== undefined) await startGame(b, ui.hole);
    else if (d.delete !== undefined) {
      if (await confirmDialog({ title: '删除这个空隙？', body: prettyId(ui.hole) + '（' + lvName(levelOf(ui.hole)) + '）的文件会从磁盘上删除，无法恢复。', ok: '删除', danger: true })) {
        if (await command({ command: 'hole_delete', id: ui.hole }, b)) { ui.hole = null; store.set('hole', ''); render(); }
      }
    } else if (d.pickLevel) {
      const li = b.closest('li'), p = ui.picks.find((x) => x.index === Number(li.dataset.key));
      p.level = ui.pickLevel = d.pickLevel;
      store.set('pick-level', p.level);
      for (const x of $$('[data-pick-level]', li)) attr(x, 'aria-pressed', x.dataset.pickLevel === p.level);
    } else if (d.unpick !== undefined) {
      const i = Number(b.closest('li').dataset.key);
      ui.picks = ui.picks.filter((p) => p.index !== i);
      renderPicks(); renderCapture(); showFrame();
    } else if (d.closeDialog) $('#' + d.closeDialog).close();
    else switch (b.id) {
      case 'play': await command({ command: 'play' }, b); break;
      case 'link-button': linkLayer.toggle(); break;
      case 'bridge-retry': await command({ command: 'bridge' }, b); break;
      case 'help-open': $('#help-dialog').showModal(); break;
      case 'mocap-auto':
        ui.mocapAuto = !ui.mocapAuto;
        store.set('mocap-auto', ui.mocapAuto);
        autoSent = null;
        syncAuto();
        renderDock();
        break;
      case 'count-down': case 'count-up':
        ui.count = Math.min(state.game.max_count || 20, Math.max(1, ui.count + (b.id === 'count-up' ? 1 : -1)));
        store.set('count', ui.count); render(); break;
      case 'primary': await primaryAction(); break;
      case 'secondary':
        if (ui.tab === 'mocap') await command({ command: 'mocap_stop' }, b);
        break;
      case 'report-open': openReport(); break;
      case 'report-close': case 'report-dismiss': closeReport(); break;
      case 'report-again': {
        closeReport();
        const kind = state.game.report?.kind || ui.kind;
        if (kind !== ui.kind) { ui.kind = kind; store.set('kind', kind); render(); }
        if (!startProblem(levelCounts())) await startGame($('#primary'));
        else notify(startProblem(levelCounts()), 'error');
        break;
      }
      case 'panel-toggle': togglePanel(); break;
      case 'ghost': case 'follow': await command({ command: 'settings', [b.id]: !state.playback[b.id] }, b); break;
      case 'holes-refresh': if (await command({ command: 'holes_refresh' }, b)) notify('已重新读取空隙文件夹'); break;
      case 'capture-discard':
        if (!ui.picks.length || await confirmDialog({ title: '放弃本次采集？', body: ui.picks.length + ' 个候选还没有保存。', ok: '放弃', danger: true })) {
          await command({ command: 'capture_discard' }, b);
        }
        break;
      case 'review-prev': stepFrame(-1); break;
      case 'review-next': stepFrame(1); break;
      case 'review-pick': togglePick(); break;
      case 'record-dot': clickRecordDot(); break;
      case 'pip-size': ui.pip = ui.pip === 'large' ? 'small' : 'large'; store.set('pip', ui.pip); renderPip(); break;
      default: break;
    }
  });
  $('#player').addEventListener('input', (e) => {
    ui.player = e.target.value;
    store.set('player', ui.player);
    renderDock();
    patch($('#board-list'), JSON.stringify([state?.ranked?.board || [], ui.player.trim()]), () => boardRows(state?.ranked?.board || [], ui.player.trim()) ||
      '<p class="empty-note">还没有成绩，来做第一个上榜的人</p>');
  });
  $('#review-slider').addEventListener('input', (e) => { ui.review = Number(e.target.value); showFrame(); });
  $('#dilate-default').addEventListener('input', (e) => {
    ui.dilate = Number(e.target.value);
    store.set('dilate', ui.dilate);
    text('#dilate-default-value', ui.dilate + ' cm');
    e.target.style.setProperty('--fill', (100 * ui.dilate / MAX_DILATE) + '%');
    showFrame();
  });
  const dilateTimers = new Map();
  $('#picks').addEventListener('input', (e) => {
    if (!e.target.matches('[data-pick-dilate]')) return;
    const li = e.target.closest('li'), p = ui.picks.find((x) => x.index === Number(li.dataset.key));
    p.dilate = Number(e.target.value);
    e.target.style.setProperty('--fill', (100 * p.dilate / MAX_DILATE) + '%');
    text($('output', li), p.dilate + ' cm');
    clearTimeout(dilateTimers.get(p.index));
    dilateTimers.set(p.index, setTimeout(() => swapImage($('img', li), poseUrl(p.index, p.dilate)), 90));
  });

  function shortcut(event) {
    if (event.key === 'Escape') {
      if (layers.length) { event.preventDefault(); layers[layers.length - 1].hide(true); return; }
      if (!$('#report').hidden) { event.preventDefault(); closeReport(); return; }
      if (!$('#splash').hidden) { hideSplash(); return; }
      if (document.body.hasAttribute('data-stage-fullscreen')) { setFullscreen(false); return; }
    }
    if (kit.ignoreShortcut(event) || !state || layers.length || !$('#report').hidden) return;
    const key = event.key.toLowerCase();
    const reviewing = ui.tab === 'capture' && state.capture.state === 'review';
    const action = {
      ' ': () => command({ command: 'play' }, $('#play')),
      enter: primaryAction, p: ui.tab !== 'mocap' && togglePanel,
      g: () => command({ command: 'settings', ghost: !state.playback.ghost }), f: () => command({ command: 'settings', follow: !state.playback.follow }),
      1: () => setTab('mocap'), 2: () => setTab('play'), 3: () => setTab('capture'),
      c: () => command({ command: 'recenter' }), v: () => command({ command: 'camera' }),
      m: () => setFullscreen(!document.body.hasAttribute('data-stage-fullscreen')),
      '?': () => $('#help-dialog').showModal(),
      arrowleft: reviewing && (() => stepFrame(event.shiftKey ? -10 : -1)),
      arrowright: reviewing && (() => stepFrame(event.shiftKey ? 10 : 1)),
      a: reviewing && togglePick,
    }[key];
    if (!action) return;
    event.preventDefault();
    event.stopPropagation();
    action();
  }
  document.addEventListener('keydown', shortcut);
  document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) setFullscreen(false); });
  $('#scene').addEventListener('load', () => {
    try {
      const doc = $('#scene').contentDocument;
      doc.addEventListener('keydown', shortcut, true);
      doc.addEventListener('pointerdown', () => [...layers].forEach((l) => l.hide()), true);
    } catch { /* cross-origin */ }
  });
  window.addEventListener('pagehide', (e) => {
    pageHidden = e.persisted ? 'cached' : 'gone';
    camera.closed = true; leaveRecording(e.persisted); camera.socket?.close();
    // a closed warm-up page stops the robot following
    if (ui.tab === 'mocap' && state?.mocap?.on) navigator.sendBeacon?.('/api/command', new Blob([JSON.stringify({ command: 'mocap_stop' })], { type: 'application/json' }));
  });
  window.addEventListener('pageshow', (e) => {
    pageHidden = null;
    heldClips.splice(0).forEach((clip) => saveRecording(clip));
    if (e.persisted) { camera.closed = false; connectCamera(); }
  });
  window.addEventListener('beforeunload', (e) => {
    if (recording || (state?.capture?.state === 'review' && ui.picks.length)) { e.preventDefault(); e.returnValue = ''; }
  });
  setInterval(drawCamera, 500);
  setInterval(() => (state ? syncRecording() : renderRecord()), 500);  // the recording time; a silent camera ends it

  // initial controls
  $('#dilate-default').value = String(ui.dilate);
  text('#dilate-default-value', ui.dilate + ' cm');
  $('#dilate-default').style.setProperty('--fill', (100 * ui.dilate / MAX_DILATE) + '%');
  attr(document.body, 'data-tab', ui.tab);
  render();
  renderPip();
  live.connect();
  connectCamera();
  connectView();
  drawWall();
  window.WallGame = { ui, state: () => state, parseCamera, receiveCamera, camera, receive, live, openReport, closeReport,
    recordingState: () => (recording ? recording.recorder.state : 'none') };  // for tests
})();
