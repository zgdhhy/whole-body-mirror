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

  let state = null;
  const ui = {
    tab: ['#capture', '#play'].includes(location.hash) ? location.hash.slice(1) : store.get('tab') === 'capture' ? 'capture' : 'play',
    pick: store.get('pick') === 'hole' ? 'hole' : 'random',
    level: LEVELS[store.get('level')] ? store.get('level') : 'all',
    libFilter: LEVELS[store.get('lib-filter')] ? store.get('lib-filter') : 'all',
    speed: SPEED_NAMES[store.get('speed')] ? store.get('speed') : 'normal',
    count: Math.min(20, Math.max(1, Number(store.get('count')) || 5)),
    hole: store.get('hole') || null,
    dilate: Math.min(MAX_DILATE, Math.max(0, Number(store.get('dilate') ?? 5))),
    pickLevel: ['easy', 'normal', 'hard'].includes(store.get('pick-level')) ? store.get('pick-level') : 'normal',
    picks: [], review: 0, captureKey: undefined,
    summaryClosed: null, splashFor: null, gameWas: null,
    fresh: new Map(),  // hole id -> time saved (marked "新" for a while)
    pip: store.get('pip') === 'large' ? 'large' : 'small', pipHidden: store.get('pip-hidden') === 'true',
    overlay: { skeleton: store.get('overlay-skeleton') !== 'off', box: store.get('overlay-box') !== 'off', zone: store.get('overlay-zone') !== 'off' },
  };

  kit.installChrome();
  const SCHEMA = 2;  // web.py SCHEMA_VERSION: a page newer or older than the server says so instead of misbehaving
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
      list.innerHTML = all.length ? all.map((it) => '<li role="option" tabindex="-1" data-value="' + escapeHTML(it.value) + '" title="' + escapeHTML(it.label + (it.detail ? '\n' + it.detail : '')) + '" aria-selected="' +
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
  }
  function render() {
    if (!state) return;
    document.body.dataset.phase = 'ready';
    attr(document.body, 'data-tab', ui.tab);
    attr(document.body, 'data-pick', ui.pick);
    attr(document.body, 'data-recording', state.capture.state === 'recording');
    for (const tab of $$('.mode-switch [data-tab]')) attr(tab, 'aria-selected', tab.dataset.tab === ui.tab);
    show($('#pane-play'), ui.tab === 'play');
    show($('#pane-capture'), ui.tab === 'capture');
    for (const id of [...ui.fresh.keys()]) if (Date.now() - ui.fresh.get(id) > 15000) ui.fresh.delete(id);
    renderLink();
    renderStage();
    renderPlay();
    renderCapture();
    renderEvents();
    renderOverlays();
    syncRecording();
  }

  // ---------------------------------------------------------- link (top bar)
  function tracking() {
    const b = state?.bridge, s = state?.session;
    if (!b || !s) return ['连接中', 'wait'];
    if (b.state === 'error' || (b.state === 'exited' && b.returncode)) return ['重定向出错', 'bad'];
    if (b.busy || b.state === 'starting') return ['重定向启动中', 'wait'];
    if (b.state === 'stalled') return ['重定向无响应', 'bad'];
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
      attr(chip, 'data-tone', live.receivedAt ? 'bad' : 'wait');
      text('#link-text', live.receivedAt ? '与服务器断开' : '连接中');
      text('#link-meta', '');
      return;
    }
    if (!state) return;
    const [label, level] = tracking();
    const b = state.bridge, s = state.session || {};
    attr(chip, 'data-tone', level);
    text('#link-text', label);
    text('#link-meta', b.state === 'running' && Number.isFinite(b.stats?.camera_fps) ? fmt(b.stats.camera_fps, 0) + ' fps' : '');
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
    $('#play').dataset.playing = String(!state.playback.paused);
    attr($('#play'), 'aria-label', state.playback.paused ? '继续' : '暂停');
    // round progress
    const running = g.state === 'running';
    show($('#round-pill'), running);
    if (running) {
      const key = JSON.stringify([g.queue.length, g.index, g.results.map((r) => r.grade)]);
      patch($('#dots'), key, () => g.queue.map((_, i) => {
        const r = g.results[i];
        return r ? '<i data-grade="' + r.grade + '" title="第 ' + (i + 1) + ' 面 · ' + fmt(r.score, 0) + ' 分"></i>'
          : '<i' + (i === g.index ? ' data-state="current"' : '') + '></i>';
      }).join(''));
      text('#round-text', '第 ' + Math.min(g.index + 1, g.count) + ' / ' + g.count + ' 面');
    }
    // capture timer
    const recording = c.state === 'recording';
    show($('#rec-pill'), recording);
    if (recording) {
      text('#rec-time', fmt(c.duration, 1) + ' / ' + fmt(c.max_s, 0) + ' s');
      $('#rec-fill').parentElement.style.setProperty('--p', Math.min(100, 100 * c.duration / c.max_s) + '%');
    }
    renderHint();
    renderSplash();
  }
  function renderHint() {
    const b = state.bridge, s = state.session || {};
    let message = '', level = '';
    if (ui.stale) { message = '页面和服务端版本不一致：请重启 arena play，再刷新这个页面'; level = 'bad'; }
    else if (b.state === 'error' || (b.state === 'exited' && b.returncode)) { message = '重定向进程没有运行：点右上角的状态查看原因并重启'; level = 'bad'; }
    else if (b.busy || b.state === 'starting') message = '正在启动重定向…（PEAR 第一次加载需要一些时间）';
    else if (b.state === 'stalled') { message = '重定向进程没有响应'; level = 'bad'; }
    else if (state.playback.paused) message = '已暂停 · 按空格继续';
    else if (s.mode === 'fallen') { message = '机器人摔倒了，马上复位'; level = 'bad'; }
    else if (s.round !== 'running') {  // between rounds: say what starts one
      if (ui.tab === 'play' && state.game.state === 'idle') message = '机器人待命中：在右侧设置好这一局，点「开始」后才会跟着你动';
      else if (ui.tab === 'capture' && state.capture.state === 'idle') message = '机器人待命中：点「开始采集」后才会跟着你动';
    } else if (s.mode === 'stand' || s.mode === 'waiting') {
      message = state.game.state === 'running' && state.game.results.length ? '机器人已回到中心：回到画面里，跟上后下一面墙就来'
        : '走进摄像头画面，全身可见后机器人开始跟着你动';
    } else if (s.mode === 'entering') message = '机器人正在跟上你…';
    else if (s.lost) message = '看不到你了，回到摄像头画面里';
    const hint = $('#hint');
    text(hint, message);
    attr(hint, 'data-level', level);
    show(hint, !!message && $('#splash').hidden);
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
  function hideSplash() {
    clearTimeout(splashTimer);
    $('#splash').hidden = true;
    if (state) renderHint();
  }
  function renderSplash() {
    const g = state.game, serial = state.game_serial;
    const last = g.results[g.results.length - 1];
    if (last && g.phase === 'result') {
      const key = serial + ':' + last.n;
      if (ui.splashFor !== key) {
        ui.splashFor = key;
        splash({ image: '/api/play/result/' + last.n + '.png?g=' + serial, score: last.score, grade: last.grade, title: GRADES[last.grade],
          detail: last.hit_cm2 ? '撞墙面积 ' + last.hit_cm2 + ' cm²' : '完全穿过', ms: 2300 });
      }
    }
    const was = ui.gameWas;
    ui.gameWas = g.state + ':' + serial;
    if (g.state === 'done' && was === 'running:' + serial && g.results.length) {
      const counts = Object.keys(GRADES).map((k) => [k, g.results.filter((r) => r.grade === k).length]).filter(([, n]) => n);
      setTimeout(() => splash({ score: g.total, grade: gradeOf(g.total), title: '本局完成 · ' + GRADES[gradeOf(g.total)],
        detail: g.results.length + ' 面墙 · ' + counts.map(([k, n]) => GRADES[k] + ' ' + n).join(' · '), ms: 3500 }), $('#splash').hidden ? 0 : 2300);
    }
  }

  // ------------------------------------------------------------------ play pane
  function renderPlay() {
    const g = state.game, items = holes();
    const counts = { all: items.length };
    for (const l of state.levels) counts[l] = items.filter((h) => h.level === l).length;
    if (ui.hole && !holeById(ui.hole)) ui.hole = null;
    const running = g.state === 'running', done = g.state === 'done';
    // summary
    const summaryOn = done && ui.summaryClosed !== state.game_serial && g.results.length > 0;
    show($('#summary'), summaryOn);
    if (summaryOn) {
      text('#summary-score', fmt(g.total, 0));
      const grade = gradeOf(g.total);
      text('#summary-grade', GRADES[grade]);
      $('#summary-grade').style.setProperty('--g', 'var(--' + grade + ')');
      patch($('#grade-counts'), JSON.stringify(g.results.map((r) => r.grade)), () => Object.keys(GRADES).map((k) =>
        '<li style="--g:var(--' + k + ')"><b class="numeric">' + g.results.filter((r) => r.grade === k).length + '</b>' + GRADES[k] + '</li>').join(''));
    }
    // round
    show($('#round-card'), running);
    if (running) {
      text('#round-count', g.results.length + ' / ' + g.count);
      patch($('#queue'), JSON.stringify([g.queue, g.index, g.results, g.phase === 'ready', items.map((h) => h.id)]), () => g.queue.map((id, i) => {
        const r = g.results[i];
        const st = r ? 'done' : i === g.index ? 'current' : 'pending';
        return '<li data-state="' + st + '"><span class="n">' + (i + 1) + '</span><img src="' + holeUrl(id) + '" alt="">' +
          '<span class="what"><span>' + lvName(levelOf(id)) + '</span><small>' + escapeHTML(prettyId(id)) + '</small></span>' +
          '<span class="score"' + (r ? ' data-grade="' + r.grade + '"' : '') + '>' + (r ? fmt(r.score, 0) + ' · ' + GRADES[r.grade] : st === 'current' ? (g.phase === 'ready' ? '等你入画' : '进行中') : '') + '</span></li>';
      }).join(''));
    }
    // setup
    show($('#setup'), !running && !summaryOn);
    for (const b of $$('#pick-mode [data-pick]')) attr(b, 'aria-checked', b.dataset.pick === ui.pick);
    patch($('#levels'), JSON.stringify([counts, ui.level]), () => ['all', ...state.levels].map((l) =>
      '<button role="radio" data-key="lv-' + l + '" data-choose-level="' + l + '" data-lv="' + l + '" aria-checked="' + (l === ui.level) + '"' +
      (counts[l] ? '' : ' disabled') + '><b>' + lvName(l) + '</b><small>' + (counts[l] ? counts[l] + ' 个空隙' : '还没有') + '</small></button>').join(''));
    text('#count', String(ui.count));
    disable($('#count-down'), ui.count <= 1);
    disable($('#count-up'), ui.count >= (g.max_count || 20));
    for (const b of $$('#speed [data-speed]')) attr(b, 'aria-pressed', b.dataset.speed === ui.speed);
    patch($('#picked'), JSON.stringify([ui.hole, ui.hole && holeById(ui.hole)?.mtime]), () => {
      $('#picked').classList.toggle('empty', !ui.hole);
      return ui.hole ? '<img src="' + holeUrl(ui.hole) + '" alt=""><div><b>' + lvName(levelOf(ui.hole)) + '</b><small>' + escapeHTML(prettyId(ui.hole)) +
        '</small></div>' : '在下方空隙库里点一个空隙';
    });
    let reason = '';
    if (!items.length) reason = '还没有空隙：先去「采集」里做几个';
    else if (ui.pick === 'hole' && !ui.hole) reason = '先在空隙库里选一个空隙';
    else if (ui.pick === 'random' && !counts[ui.level]) reason = lvName(ui.level) + '等级还没有空隙';
    else if (state.capture.state === 'recording') reason = '正在采集，先停止采集';
    const start = $('#game-start');
    disable(start, !!reason);
    text(start.querySelector('span'), done ? '再来一局' : '开始');
    text('#start-detail', reason || (ui.pick === 'hole' ? '单面挑战 · ' + SPEED_NAMES[ui.speed] + '速'
      : ui.count + ' 面墙 · ' + lvName(ui.level) + ' · ' + SPEED_NAMES[ui.speed] + '速'));
    renderLibrary(counts);
  }
  function renderLibrary(counts) {
    const items = holes();
    text('#holes-total', items.length ? items.length + ' 个' : '');
    text('#holes-dir', '文件夹：' + state.holes_dir);
    if (!counts[ui.libFilter]) ui.libFilter = 'all';
    patch($('#lib-filter'), JSON.stringify([counts, ui.libFilter]), () => ['all', ...state.levels].map((l) =>
      '<button role="radio" data-key="f-' + l + '" data-filter="' + l + '" aria-checked="' + (l === ui.libFilter) + '"' + (l !== 'all' && !counts[l] ? ' disabled' : '') +
      '>' + lvName(l) + '<small class="numeric">' + counts[l] + '</small></button>').join(''));
    const shown = items.filter((h) => ui.libFilter === 'all' || h.level === ui.libFilter).sort((a, b) => b.mtime - a.mtime);
    patch($('#hole-grid'), JSON.stringify([shown.map((h) => [h.id, h.mtime]), ui.hole, [...ui.fresh.keys()]]), () => shown.length ?
      shown.map((h) => '<button class="hole-tile' + (ui.fresh.has(h.id) ? ' is-new' : '') + '" data-key="' + escapeHTML(h.id) + '" data-hole="' + escapeHTML(h.id) +
        '" data-lv="' + h.level + '" aria-pressed="' + (h.id === ui.hole) + '" title="' + escapeHTML(lvName(h.level) + ' · ' + pretty(h.name)) + '"><img loading="lazy" src="' +
        holeUrl(h.id) + '" alt=""><span>' + escapeHTML(short(h.name)) + '</span></button>').join('')
      : '<div class="empty" style="grid-column:1/-1">还没有空隙<button class="small" data-goto-tab="capture">去采集</button></div>');
    const sel = $('#selected-hole');
    show(sel, !!ui.hole);
    if (ui.hole) {
      patch(sel, JSON.stringify([ui.hole, holeById(ui.hole)?.mtime, state.game.state]), () => '<img src="' + holeUrl(ui.hole) + '" alt=""><div class="info"><b>' +
        escapeHTML(prettyId(ui.hole)) + '</b><div class="segmented" role="group" aria-label="移到等级">' + state.levels.map((l) =>
          '<button data-key="mv-' + l + '" data-move="' + l + '" aria-pressed="' + (l === levelOf(ui.hole)) + '">' + lvName(l) + '</button>').join('') +
        '</div><div class="row"><button class="small primary" data-key="solo" data-solo' + (state.game.state === 'running' ? ' disabled' : '') + '>单独挑战</button>' +
        '<button class="small danger-quiet" data-key="del" data-delete><svg aria-hidden="true"><use href="#p-trash"/></svg>删除</button></div></div>');
    }
  }

  // --------------------------------------------------------------- capture pane
  function renderCapture() {
    const c = state.capture;
    const recording = c.state === 'recording', review = c.state === 'review';
    show($('#capture-idle'), c.state === 'idle');
    show($('#capture-live'), recording);
    show($('#review'), review);
    show($('#picks-card'), review);
    show($('#save-bar'), review);
    if (recording) {
      text('#capture-time', fmt(c.duration, 1));
      $('#capture-fill').parentElement.style.setProperty('--p', Math.min(100, 100 * c.duration / c.max_s) + '%');
    }
    const steps = { record: recording || c.state === 'idle' ? 'now' : 'done', pick: review ? (ui.picks.length ? 'done' : 'now') : '', save: review && ui.picks.length ? 'now' : '' };
    for (const li of $$('#steps li')) attr(li, 'data-state', steps[li.dataset.step] || '');
    if (!review) {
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
    text(st, isLive ? '跟踪中' : '未在跟踪：这一帧可能不准');
    attr(st, 'data-live', isLive);
    text('#review-dilate', ui.dilate + ' cm');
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
    renderCapture();
    showFrame();
  }
  function renderPicks() {
    const c = state.capture, n = ui.picks.length;
    text('#picks-count', n ? n + ' 个' : '');
    show($('#picks-empty'), !n);
    const save = $('#capture-save');
    disable(save, !n);
    text(save, n ? '保存 ' + n + ' 个空隙' : '保存');
    const max = Math.max(1, c.frames - 1);
    patch($('#review-marks'), JSON.stringify([ui.picks.map((p) => p.index), c.started]), () =>
      ui.picks.map((p) => '<i style="--at:' + (100 * p.index / max) + '%"></i>').join(''));
    // the list is keyed by the picked frames only: level and dilation change in place, never rebuilding it
    patch($('#picks'), JSON.stringify([ui.picks.map((p) => p.index), c.started]), () => ui.picks.map((p) =>
      '<li data-key="' + p.index + '"><img src="' + poseUrl(p.index, p.dilate) + '" alt="" title="回到这一帧" data-goto="' + p.index + '">' +
      '<div class="pick-body"><div class="pick-top"><b class="numeric">' + fmt(p.index * c.dt, 1) + ' s</b>' +
      '<button class="icon-button remove" data-unpick aria-label="移除这个候选" title="移除"><svg aria-hidden="true"><use href="#i-close"/></svg></button></div>' +
      '<div class="segmented pick-levels" role="group" aria-label="等级">' +
      ['easy', 'normal', 'hard'].map((l) => '<button data-lv="' + l + '" data-pick-level="' + l + '" aria-pressed="' + (l === p.level) + '">' + lvName(l) + '</button>').join('') +
      '</div><div class="slider-row"><input class="slider" type="range" min="0" max="' + MAX_DILATE + '" step="1" value="' + p.dilate + '" data-pick-dilate aria-label="膨胀量" style="--fill:' +
      (100 * p.dilate / MAX_DILATE) + '%"><output class="numeric">' + p.dilate + ' cm</output></div></div></li>').join(''));
  }

  function renderEvents() {
    const events = (state.events || []).slice().reverse();
    patch($('#events'), JSON.stringify(events.map((e) => e.timestamp + e.message)), () => events.map((e) =>
      '<li data-kind="' + escapeHTML(e.kind) + '"><time>' + new Date(e.timestamp * 1000).toLocaleTimeString('zh-CN', { hour12: false }) + '</time>' + escapeHTML(e.message) + '</li>').join(''));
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
    text('#target-title', wall ? '目标空隙' : '你的轮廓');
    const tag = $('#target-tag');
    show(tag, !!wall);
    if (wall) { attr(tag, 'data-lv', levelOf(wall)); text(tag, lvName(levelOf(wall))); }
    text('#target-note', wall ? '灰色是机器人，红色是会撞墙的部分' : '机器人此刻的轮廓（从身后看）');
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
  const recordButton = $('#record-toggle');
  const recordingSupported = typeof MediaRecorder === 'function' && typeof cameraCanvas.captureStream === 'function';
  let recordWanted = false, recording = null, saving = 0, savedPath = '';
  const unsaved = [];

  function renderRecord() {
    const source = state?.bridge?.options?.source;
    const usable = recordingSupported && isLiveCamera(source);
    disable(recordButton, !usable && !recordWanted);
    attr(recordButton, 'aria-pressed', recordWanted);
    recordButton.title = !recordingSupported ? '当前浏览器不支持录像' : !isLiveCamera(source) ? '使用实时摄像头时才能录像' : '把摄像头画面录成 MP4，保存到 recordings 文件夹';
    text(recordButton.querySelector('span'), recordWanted ? '停止录像' : '录像');
    const note = saving ? '正在保存 MP4…' : unsaved.length ? '保存失败，点这里重试' : savedPath ? '已保存 ' + savedPath.split('/').pop() : '';
    const el = $('#record-feedback');
    text(el, note);
    el.title = savedPath;
    el.style.cursor = unsaved.length ? 'pointer' : '';
    show($('#recording-indicator'), !!recording);
    if (recording) {
      const s = Math.floor((Date.now() - recording.startedAt) / 1000);
      text('#record-time', String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'));
    }
  }
  async function saveRecording(clip) {
    saving++;
    renderRecord();
    try {
      const response = await fetch('/api/recordings?' + new URLSearchParams({ started: clip.started }), { method: 'POST', body: clip.blob });
      const result = await response.json();
      if (!response.ok || !result.ok) throw new Error(result.error || response.statusText);
      savedPath = result.path;
      notify('录像已保存：' + result.path);
    } catch (error) {
      unsaved.push(clip);
      notify('录像保存失败 · ' + error.message, 'error');
    } finally { saving--; renderRecord(); }
  }
  function syncRecording() {
    const bridge = state?.bridge, source = bridge?.options?.source, generation = bridge?.generation;
    const active = recordWanted && recordingSupported && !camera.closed && isLiveCamera(source) && state && !state.playback.paused &&
      bridge.state === 'running' && !bridge.busy && !live.unavailable();
    if (recording && (!active || recording.source !== source || recording.generation !== generation)) stopRecording();
    if (active && !recording && camera.drawn && camera.source === source && camera.generation === generation && Date.now() - camera.receivedAt < 1500) {
      startRecording(source, generation);
    }
    renderRecord();
  }
  function stopRecording() {
    if (!recording) return;
    const recorder = recording.recorder;
    recording = null;
    if (recorder.state !== 'inactive') recorder.stop();
  }
  function startRecording(source, generation) {
    let stream;
    try {
      stream = cameraCanvas.captureStream(30);
      const recorder = new MediaRecorder(stream);
      const chunks = [], started = new Date().toISOString();
      recorder.addEventListener('dataavailable', (e) => { if (e.data.size) chunks.push(e.data); });
      recorder.addEventListener('stop', () => {
        if (recording?.recorder === recorder) stopRecording();
        stream.getTracks().forEach((t) => t.stop());
        if (camera.closed || !chunks.length) return;
        saveRecording({ started, blob: new Blob(chunks, { type: recorder.mimeType || chunks[0].type || 'video/webm' }) });
      }, { once: true });
      recorder.addEventListener('error', () => {
        if (recording?.recorder === recorder) { recordWanted = false; stopRecording(); }
        notify('摄像头录像失败', 'error');
      }, { once: true });
      recorder.start(1000);
      recording = { recorder, source, generation, startedAt: Date.now() };
    } catch {
      stream?.getTracks().forEach((t) => t.stop());
      recordWanted = false;
      notify('摄像头录像失败', 'error');
    }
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
    // overlays as the show's camera panel: the standing zone, the person's box, the skeleton
    const meta = camera.meta;
    const accent = meta.tracking ? '#4cc38a' : '#e8a33a';
    const line = Math.max(1.5, width / 320);
    const zone = state?.bridge?.zone;
    const zoneColor = zone?.state === 'LOCKED' ? '#4cc38a' : zone?.state === 'GRACE' ? '#e8a33a' : '';
    if (ui.overlay.zone && zone?.calibrated) drawZone(ctx, width, height, line, zone, zoneColor);
    const lockedBox = zone?.calibrated && zone.present && zoneColor && zone.bbox;
    const personBox = lockedBox || meta.bbox;
    if (ui.overlay.box && personBox) {
      const [x0, y0, x1, y1] = personBox;
      ctx.strokeStyle = lockedBox ? zoneColor : accent;
      ctx.lineWidth = line * 1.4;
      ctx.strokeRect(x0 * width, y0 * height, (x1 - x0) * width, (y1 - y0) * height);
    }
    const pts = meta.landmarks;
    if (ui.overlay.skeleton && pts) {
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
  /* Why the standing zone cannot be drawn right now ('' when it can). */
  function zoneProblem() {
    const b = state?.bridge, zone = b?.zone;
    if (!b) return '还没有连接到服务端';
    if (b.options?.perception !== 'pear') return '站位区域需要 PEAR 姿态估计（在右上角状态里切换）';
    if (b.state !== 'running') return '重定向进程没有在运行';
    if (!b.options?.zone_file) return '服务端没有加载站位标定文件：请重启 arena play';
    if (!zone) return '还没有收到站位区域数据';
    if (zone.error) return '站位区域不可用：' + zone.error;
    if (!zone.calibrated) return '站位区域还没有标定（用 x2u-calib 标定）';
    if (!(zone.quad?.length === 4) && !zone.crop_x) return '站位标定里没有区域轮廓';
    return '';
  }
  function renderOverlays() {
    for (const b of $$('[data-overlay]')) attr(b, 'aria-pressed', !!ui.overlay[b.dataset.overlay]);
    const zoneButton = $('[data-overlay="zone"]');
    const problem = zoneProblem();
    attr(zoneButton, 'aria-disabled', !!problem);
    zoneButton.title = problem || '在画面上画出标定好的站位区域（虚线是检测范围，四边形是站位区，锁定到人时变绿）';
  }
  function renderPip() {
    const pip = $('#pip');
    attr(pip, 'data-size', ui.pip);
    show(pip, !ui.pipHidden);
    show($('#pip-show'), ui.pipHidden);
    $('#pip-size').innerHTML = '<svg aria-hidden="true"><use href="#p-' + (ui.pip === 'large' ? 'shrink' : 'expand') + '"/></svg>';
    attr($('#pip-size'), 'aria-label', ui.pip === 'large' ? '缩小摄像头画面' : '放大摄像头画面');
  }

  // ================================================================ actions
  function setTab(tab) {
    if (tab === ui.tab) return;
    ui.tab = tab;
    store.set('tab', tab);
    history.replaceState(null, '', '#' + tab);
    render();
  }
  async function startGame(trigger, solo) {
    if (solo) return command({ command: 'game_start', hole: solo, speed: ui.speed }, trigger);
    const payload = ui.pick === 'hole' ? { command: 'game_start', hole: ui.hole, speed: ui.speed }
      : { command: 'game_start', level: ui.level, count: ui.count, speed: ui.speed };
    const r = await command(payload, trigger);
    if (r) hideSplash();
    return r;
  }
  async function toggleGame() {
    const g = state.game;
    if (g.state === 'running') {
      if (await confirmDialog({ title: '结束本局？', body: '已经打完的墙会保留成绩。', ok: '结束本局', danger: true })) await command({ command: 'game_stop' }, $('#game-stop'));
      return;
    }
    if (!$('#game-start').disabled) await startGame($('#game-start'));
  }
  async function startCapture() {
    if (state.game.state === 'running' && !await confirmDialog({ title: '开始采集？', body: '开始采集会结束当前这一局。', ok: '结束并开始采集' })) return;
    if (state.capture.state === 'review' && ui.picks.length &&
        !await confirmDialog({ title: '重新采集？', body: '还有 ' + ui.picks.length + ' 个候选没有保存，重新采集会丢掉它们。', ok: '丢掉并重新采集', danger: true })) return;
    await command({ command: 'capture_start' }, $('#capture-start'));
  }
  async function toggleCapture() {
    const c = state.capture;
    if (c.state === 'recording') await command({ command: 'capture_stop' }, $('#capture-stop'));
    else await startCapture();
  }
  async function saveCapture() {
    const items = ui.picks.map((p) => ({ index: p.index, level: p.level, dilate_cm: p.dilate }));
    const r = await command({ command: 'capture_save', items }, $('#capture-save'));
    if (!r) return;
    const now = Date.now();
    r.saved.forEach((id) => ui.fresh.set(id, now));
    const by = {};
    r.saved.forEach((id) => { by[levelOf(id)] = (by[levelOf(id)] || 0) + 1; });
    notify('已保存 ' + r.saved.length + ' 个空隙：' + Object.entries(by).map(([l, n]) => lvName(l) + ' ' + n).join('，'));
    ui.picks = [];
    renderPicks();
    renderCapture();
    showFrame();
  }
  function setFullscreen(on) {
    if (on) document.body.setAttribute('data-stage-fullscreen', '');
    else document.body.removeAttribute('data-stage-fullscreen');
    if (on && !document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
    if (!on && document.fullscreenElement) document.exitFullscreen?.().catch(() => {});
  }

  // ============================================================== events
  document.addEventListener('click', async (event) => {
    const t = event.target;
    if (t.closest('#splash')) { hideSplash(); return; }
    const goto = t.closest('[data-goto]');
    if (goto) { ui.review = Math.round(Number(goto.dataset.goto) / state.capture.stride); showFrame(); return; }
    if (t.closest('#record-feedback') && unsaved.length) { unsaved.splice(0).forEach(saveRecording); return; }
    const b = t.closest('button');
    if (!b || b.disabled || !state) return;
    const d = b.dataset;
    if (d.overlay) {
      if (b.getAttribute('aria-disabled') === 'true') { notify(zoneProblem()); return; }
      ui.overlay[d.overlay] = !ui.overlay[d.overlay];
      store.set('overlay-' + d.overlay, ui.overlay[d.overlay] ? 'on' : 'off');
      renderOverlays();
      drawCamera();
    } else if (d.tab) setTab(d.tab);
    else if (d.gotoTab) setTab(d.gotoTab);
    else if (d.command) await command({ command: d.command }, b);
    else if (d.perception) { if (d.perception !== state.bridge.options?.perception) await command({ command: 'bridge', perception: d.perception }, b); }
    else if (d.pick) { ui.pick = d.pick; store.set('pick', d.pick); render(); }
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
      case 'fullscreen': setFullscreen(!document.body.hasAttribute('data-stage-fullscreen')); break;
      case 'link-button': linkLayer.toggle(); break;
      case 'bridge-retry': await command({ command: 'bridge' }, b); break;
      case 'help-open': $('#help-dialog').showModal(); break;
      case 'count-down': case 'count-up':
        ui.count = Math.min(state.game.max_count || 20, Math.max(1, ui.count + (b.id === 'count-up' ? 1 : -1)));
        store.set('count', ui.count); render(); break;
      case 'game-start': await startGame(b); break;
      case 'game-stop': await toggleGame(); break;
      case 'summary-again': await startGame(b); break;
      case 'summary-close': ui.summaryClosed = state.game_serial; render(); break;
      case 'holes-refresh': if (await command({ command: 'holes_refresh' }, b)) notify('已重新读取空隙文件夹'); break;
      case 'capture-start': await startCapture(); break;
      case 'capture-stop': case 'rec-stop': await command({ command: 'capture_stop' }, b); break;
      case 'capture-save': await saveCapture(); break;
      case 'capture-discard':
        if (!ui.picks.length || await confirmDialog({ title: '放弃本次采集？', body: ui.picks.length + ' 个候选还没有保存。', ok: '放弃', danger: true })) {
          await command({ command: 'capture_discard' }, b);
        }
        break;
      case 'review-prev': stepFrame(-1); break;
      case 'review-next': stepFrame(1); break;
      case 'review-pick': togglePick(); break;
      case 'record-toggle': recordWanted = !recordWanted; if (!recordWanted) stopRecording(); syncRecording(); break;
      case 'pip-size': ui.pip = ui.pip === 'large' ? 'small' : 'large'; store.set('pip', ui.pip); renderPip(); break;
      case 'pip-hide': ui.pipHidden = true; store.set('pip-hidden', 'true'); renderPip(); break;
      case 'pip-show': ui.pipHidden = false; store.set('pip-hidden', 'false'); renderPip(); break;
      default: break;
    }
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
      if (!$('#splash').hidden) { hideSplash(); return; }
      if (document.body.hasAttribute('data-stage-fullscreen')) { setFullscreen(false); return; }
    }
    if (kit.ignoreShortcut(event) || !state || layers.length) return;
    const key = event.key.toLowerCase();
    const reviewing = ui.tab === 'capture' && state.capture.state === 'review';
    const action = {
      ' ': () => command({ command: 'play' }, $('#play')),
      enter: () => (ui.tab === 'play' ? toggleGame() : toggleCapture()),
      1: () => setTab('play'), 2: () => setTab('capture'),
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
  window.addEventListener('pagehide', () => { camera.closed = true; stopRecording(); camera.socket?.close(); });
  window.addEventListener('pageshow', (e) => { if (e.persisted) { camera.closed = false; connectCamera(); } });
  window.addEventListener('beforeunload', (e) => {
    if (recording || (state?.capture?.state === 'review' && ui.picks.length)) { e.preventDefault(); e.returnValue = ''; }
  });
  setInterval(drawCamera, 500);
  setInterval(() => recording && renderRecord(), 1000);

  // initial controls
  $('#dilate-default').value = String(ui.dilate);
  text('#dilate-default-value', ui.dilate + ' cm');
  $('#dilate-default').style.setProperty('--fill', (100 * ui.dilate / MAX_DILATE) + '%');
  attr(document.body, 'data-tab', ui.tab);
  renderPip();
  live.connect();
  connectCamera();
  connectView();
  drawWall();
  window.WallGame = { ui, parseCamera, receiveCamera, camera };  // for tests
})();
