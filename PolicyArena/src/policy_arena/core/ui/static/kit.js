/* Shared browser toolkit of the Policy Arena web pages (policy diagnostics and motion replay).
   Loaded before the page script; exposes window.ArenaKit. Nothing here knows about policies or replay:
   pages pass in their translations, state and commands. Components:
     i18n        translator over shared + page strings, applyI18n for data-i18n* attributes
     chrome      icon sprite, toast and server file dialog (inserted when the page lacks them)
     Dropdowns   custom listbox over native <select> (the select stays the source of truth)
     Panels      collapsible library / drawer / inspector and fold sections, remembered per browser
     Live        /api/live WebSocket with reconnection and freshness checks
     ClipLibrary motion sources, clip search, grouped clip list with the playing clip marked
     Importer    add dialogs with recent paths, native picker or in-page server file browser
     charts      canvas sizing / pointer tracking, nice axis steps, sticky ranges, sparklines */
(function () {
  'use strict';
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  // ------------------------------------------------------------- basics
  function escapeHTML(value) {
    return String(value ?? '').replace(/[&<>"']/g, (character) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
  }
  function text(selector, value) {
    const element = typeof selector === 'string' ? $(selector) : selector;
    if (element && element.textContent !== value) element.textContent = value;
  }
  function html(selector, value) {
    const element = typeof selector === 'string' ? $(selector) : selector;
    if (element && element.innerHTML !== value) element.innerHTML = value;
  }
  function storage(prefix) {
    return {
      get(key) { try { return localStorage.getItem(prefix + key); } catch { return null; } },
      set(key, value) { try { localStorage.setItem(prefix + key, String(value)); } catch {} },
    };
  }
  function formatNumber(value, digits, factor, language) {
    return value === null || value === undefined || !Number.isFinite(value) ? '—' :
      new Intl.NumberFormat(language === 'zh' ? 'zh-CN' : 'en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value * factor);
  }
  function clock(seconds, language) {
    return new Intl.DateTimeFormat(language, { hour: '2-digit', minute: '2-digit', second: '2-digit' }).format(seconds * 1000);
  }
  async function request(path, body) {
    const options = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
    const response = await fetch(path, options);
    const result = await response.json().catch((error) => {
      if (response.ok) throw error;
      return null;
    });
    if (!response.ok || result?.ok === false) {
      const error = new Error(result?.error || response.statusText || `HTTP ${response.status}`);
      error.status = response.status;
      throw error;
    }
    return result;
  }
  function download(filename, value) {
    const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  let toastTimer;
  function notify(message, kind = 'info') {
    clearTimeout(toastTimer);
    const toast = $('#toast');
    toast.textContent = message;
    toast.dataset.kind = kind;
    toast.hidden = false;
    toastTimer = setTimeout(() => { toast.hidden = true; }, kind === 'error' ? 8000 : 4000);
  }
  // Single-key shortcuts never fire while typing, on focused controls, in dialogs, with modifiers or on key repeat.
  // A button focused by the mouse (not :focus-visible) does not count: it is blurred and the key goes to the page,
  // so Space / Enter cannot re-activate the button that was clicked last.
  const PRESSABLE = 'button,a,summary,[role="tab"],input[type="checkbox"],input[type="radio"]';
  function keyboardFocused(element) {
    try { return element.matches(':focus-visible'); } catch { return true; }
  }
  function ignoreShortcut(event) {
    if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return true;
    if ($('dialog[open]')) return true;
    const control = event.target?.closest?.('input,textarea,select,button,a,summary,[role="tab"],[role="option"],[contenteditable]');
    if (!control) return false;
    if (control === document.activeElement && control.matches(PRESSABLE) && !control.closest('[role="listbox"]') && !keyboardFocused(control)) {
      control.blur();
      return false;
    }
    return true;
  }
  // A mouse / touch click (event.detail > 0) leaves no focus on the button or link it pressed; keyboard activation
  // keeps it. Runs after the click handlers: focus they moved elsewhere (a dialog, a listbox, a report) stays.
  document.addEventListener('click', (event) => {
    const control = event.detail ? event.target?.closest?.(PRESSABLE) : null;
    if (!control) return;
    setTimeout(() => {
      if (document.activeElement === control && !control.closest('dialog[open],[role="listbox"]')) control.blur();
    });
  });

  // --------------------------------------------------------------- i18n
  const translations = {
    skip: ['跳到场景', 'Skip to the scene'], shortcuts: ['快捷键', 'Shortcuts'], panels: ['面板', 'Panels'],
    toggle_library: ['片段库', 'Clip library'], toggle_drawer: ['底部面板', 'Bottom panel'], toggle_inspector: ['检查器', 'Inspector'],
    hide_panel: ['隐藏面板', 'Hide panel'],
    motions_head: ['参考动作', 'Motions'], add_motion: ['添加参考动作', 'Add motions'],
    source: ['动作来源', 'Motion source'], find_clip: ['查找片段', 'Find a clip'], clip: ['动作片段', 'Clip'],
    no_clips: ['还没有参考动作', 'No reference motions yet'], clips_total: ['{count} 个', '{count}'],
    clip_count: ['{count} / {total}', '{count} / {total}'], no_results: ['没有匹配的片段', 'No matching clips'],
    hide: ['隐藏', 'Hide'], show: ['显示', 'Show'], cancel: ['取消', 'Cancel'], close: ['关闭', 'Close'], add: ['添加', 'Add'],
    scene: ['场景', 'Scene'], follow: ['跟随', 'Follow'], layout: ['布局', 'Layout'], side: ['并排', 'Side by side'], overlay: ['重叠', 'Overlaid'],
    view_options: ['更多场景设置', 'More scene options'], on_end: ['片段结束后', 'At clip end'],
    loop: ['循环', 'Loop'], next: ['下一个', 'Next'], stop: ['停止', 'Stop'], reset_view: ['回正视角', 'Reset view'],
    play: ['播放', 'Play'], pause: ['暂停', 'Pause'], prev: ['上一个片段', 'Previous clip'], next_clip: ['下一个片段', 'Next clip'],
    restart: ['重置', 'Restart'], speed: ['倍速', 'Speed'], playing: ['播放中', 'Playing'], paused: ['已暂停', 'Paused'], ready: ['待开始', 'Ready'],
    play_pause: ['播放 / 暂停', 'Play / pause'], switch_clip: ['上一个 / 下一个片段', 'Previous / next clip'], help_key: ['快捷键说明', 'Shortcut help'],
    camera_note: ['在 3D 场景中拖动鼠标旋转视角，滚轮缩放，W A S D Q E 与方向键移动相机。', 'Drag in the 3D scene to orbit, scroll to zoom, and use W A S D Q E or arrow keys to move the camera.'],
    motion_hint: ['.npz、.pkl、.csv 文件，或包含它们的目录', '.npz, .pkl or .csv files, or a folder containing them'],
    path: ['服务器上的路径', 'Path on the server'], browse_file: ['选择文件…', 'Choose file…'], browse_folder: ['选择目录…', 'Choose folder…'],
    import_failed: ['导入失败，原因见页面顶部的提示。', 'Import failed. See the message at the top of the page.'],
    recent: ['最近使用', 'Recent'], loading: ['正在导入…', 'Importing…'], loaded: ['已添加', 'Added'],
    server_files: ['服务器文件', 'Server files'], browse_motions: ['选择参考动作', 'Choose motions'],
    directory: ['当前目录', 'Current directory'], go: ['前往', 'Go'], parent: ['上一级', 'Parent'],
    use_folder: ['选择当前文件夹', 'Use this folder'], filter: ['筛选', 'Filter'], file_count: ['{count} 个条目', '{count} entries'],
    truncated: ['仅显示前 {count} 项，请缩小筛选范围。', 'Showing the first {count}. Narrow the filter to see more.'],
    folder: ['目录', 'Folder'], file: ['文件', 'File'], empty_files: ['没有匹配的文件或文件夹。', 'No matching files or folders.'],
    connecting: ['正在连接…', 'Connecting…'], live: ['实时', 'Live'], offline: ['连接中断，正在重连…', 'Disconnected, reconnecting…'],
    stale: ['数据暂未更新', 'Waiting for fresh telemetry'],
    network_error: ['连接中断，请等待重连后再操作。', 'Connection lost. Wait for reconnection before sending commands.'],
    events: ['事件', 'Events'], no_events: ['暂无事件', 'No events yet'], updated: ['更新于 {time}', 'Updated at {time}'],
    joint: ['关节', 'Joint'], no_data: ['等待数据', 'Waiting for data'],
  };
  function translator(table, getLanguage) {
    const merged = { ...translations, ...table };
    return function translate(key, values = {}) {
      const entry = merged[key];
      let result = entry ? entry[getLanguage() === 'zh' ? 0 : 1] : key;
      for (const [name, value] of Object.entries(values)) result = result.replaceAll('{' + name + '}', String(value));
      return result;
    };
  }
  function applyI18n(t, language) {
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en';
    $$('[data-i18n]').forEach((element) => { element.textContent = t(element.dataset.i18n); });
    $$('[data-language]').forEach((element) => element.setAttribute('aria-pressed', String(element.dataset.language === language)));
    $$('[data-i18n-title]').forEach((element) => { element.title = t(element.dataset.i18nTitle); });
    $$('[data-i18n-label]').forEach((element) => element.setAttribute('aria-label', t(element.dataset.i18nLabel)));
    $$('[data-i18n-placeholder]').forEach((element) => { element.placeholder = t(element.dataset.i18nPlaceholder) + '…'; });
    $$('.icon-button[data-close-dialog]').forEach((element) => element.setAttribute('aria-label', t('close')));
  }
  function shortcutList(t, entries) {
    return entries.map(([key, label]) => '<dt><kbd>' + key + '</kbd></dt><dd>' + t(label) + '</dd>').join('');
  }
  // Robot body / joint names read naturally in Chinese when the UI is Chinese
  // ("left_hip_pitch_joint" -> "左髋俯仰关节"); unknown words stay as they are.
  const PART_NAMES = {
    left: '左', right: '右', hip: '髋', knee: '膝', ankle: '踝', shoulder: '肩', elbow: '肘', wrist: '腕', waist: '腰',
    torso: '躯干', trunk: '躯干', pelvis: '骨盆', base: '基座', root: '根部', head: '头', neck: '颈', chest: '胸', spine: '脊柱',
    arm: '臂', forearm: '前臂', hand: '手', palm: '手掌', finger: '手指', thumb: '拇指', leg: '腿', thigh: '大腿', shin: '小腿',
    calf: '小腿', foot: '脚', toe: '脚趾', heel: '脚跟', upper: '上', lower: '下', front: '前', rear: '后', back: '后',
    pitch: '俯仰', roll: '滚转', yaw: '偏航', joint: '关节', rubber: '橡胶', contour: '轮廓',
  };
  function partName(name, language) {
    if (language !== 'zh' || !name) return name;
    const words = name.split(/[_\s]+/).filter((word) => word && word !== 'link' && word !== 'rev' && !/^\d+$/.test(word));
    if (!words.some((word) => PART_NAMES[word.toLowerCase()])) return name;
    return words.map((word) => PART_NAMES[word.toLowerCase()] || word).join('');
  }

  // ------------------------------------------------------------- chrome
  const ICONS = `<svg id="kit-icons" width="0" height="0" style="position:absolute" aria-hidden="true">
  <symbol id="i-prev" viewBox="0 0 16 16"><path d="M4 3v10M13 3.5 6.5 8 13 12.5Z" fill="currentColor" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></symbol>
  <symbol id="i-next" viewBox="0 0 16 16"><path d="M12 3v10M3 3.5 9.5 8 3 12.5Z" fill="currentColor" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></symbol>
  <symbol id="i-play" viewBox="0 0 16 16"><path d="M4.5 2.8v10.4L13 8Z" fill="currentColor" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/></symbol>
  <symbol id="i-pause" viewBox="0 0 16 16"><path d="M5 3v10M11 3v10" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"/></symbol>
  <symbol id="i-restart" viewBox="0 0 16 16"><path d="M3 8a5 5 0 1 0 1.6-3.7M3 2.5v2.8h2.8" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-step" viewBox="0 0 16 16"><path d="M3 3.5 9 8l-6 4.5ZM12 3v10" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-step-back" viewBox="0 0 16 16"><path d="M13 3.5 7 8l6 4.5ZM4 3v10" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-search" viewBox="0 0 16 16"><circle cx="7" cy="7" r="4.3" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="m10.3 10.3 3.2 3.2" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></symbol>
  <symbol id="i-more" viewBox="0 0 16 16"><circle cx="3.5" cy="8" r="1.3" fill="currentColor"/><circle cx="8" cy="8" r="1.3" fill="currentColor"/><circle cx="12.5" cy="8" r="1.3" fill="currentColor"/></symbol>
  <symbol id="i-plus" viewBox="0 0 16 16"><path d="M8 3v10M3 8h10" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></symbol>
  <symbol id="i-eye" viewBox="0 0 16 16"><path d="M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8Z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><circle cx="8" cy="8" r="2" fill="currentColor"/></symbol>
  <symbol id="i-eye-off" viewBox="0 0 16 16"><path d="M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8Z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="m2.5 13.5 11-11" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></symbol>
  <symbol id="i-close" viewBox="0 0 16 16"><path d="m4 4 8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></symbol>
  <symbol id="i-ghost" viewBox="0 0 16 16"><circle cx="6.5" cy="8" r="4" fill="currentColor"/><circle cx="9.5" cy="8" r="4" fill="none" stroke="currentColor" stroke-width="1.3" stroke-dasharray="1.8 1.5"/></symbol>
  <symbol id="i-follow" viewBox="0 0 16 16"><circle cx="8" cy="8" r="2" fill="currentColor"/><path d="M8 1.5v3M8 11.5v3M1.5 8h3M11.5 8h3" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><circle cx="8" cy="8" r="5" fill="none" stroke="currentColor" stroke-width="1.3"/></symbol>
  <symbol id="i-layout" viewBox="0 0 16 16"><rect x="2" y="3" width="5" height="10" rx="1.2" fill="none" stroke="currentColor" stroke-width="1.4"/><rect x="9" y="3" width="5" height="10" rx="1.2" fill="none" stroke="currentColor" stroke-width="1.4"/></symbol>
  <symbol id="i-view" viewBox="0 0 16 16"><path d="M2 5.5V3a1 1 0 0 1 1-1h2.5M10.5 2H13a1 1 0 0 1 1 1v2.5M14 10.5V13a1 1 0 0 1-1 1h-2.5M5.5 14H3a1 1 0 0 1-1-1v-2.5" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><circle cx="8" cy="8" r="2.2" fill="currentColor"/></symbol>
  <symbol id="i-chevron" viewBox="0 0 16 16"><path d="m4 6 4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-download" viewBox="0 0 16 16"><path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-check" viewBox="0 0 16 16"><path d="m3.5 8.5 3 3 6-7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-warn" viewBox="0 0 16 16"><path d="M8 2.2 14.3 13.3H1.7Z" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M8 6.4v3.2" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><circle cx="8" cy="11.5" r=".9" fill="currentColor"/></symbol>
  <symbol id="i-jump" viewBox="0 0 16 16"><path d="M3 8h8.5M8.5 4.5 12 8l-3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></symbol>
  <symbol id="i-panel-left" viewBox="0 0 16 16"><rect x="1.75" y="2.75" width="12.5" height="10.5" rx="1.8" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M2.4 3.4h3.6v9.2H2.4z" fill="currentColor"/></symbol>
  <symbol id="i-panel-right" viewBox="0 0 16 16"><rect x="1.75" y="2.75" width="12.5" height="10.5" rx="1.8" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M10 3.4h3.6v9.2H10z" fill="currentColor"/></symbol>
  <symbol id="i-panel-bottom" viewBox="0 0 16 16"><rect x="1.75" y="2.75" width="12.5" height="10.5" rx="1.8" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M2.4 9.2h11.2v3.4H2.4z" fill="currentColor"/></symbol>
  <symbol id="i-folder" viewBox="0 0 16 16"><path d="M2 4.5c0-.6.4-1 1-1h3l1.5 1.5H13c.6 0 1 .4 1 1V12c0 .6-.4 1-1 1H3c-.6 0-1-.4-1-1Z" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></symbol>
  <symbol id="i-file" viewBox="0 0 16 16"><path d="M4 2h5l3 3v9H4Z M9 2v3h3" fill="none" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></symbol>
</svg>`;
  const FILE_DIALOG = `<dialog id="file-dialog" aria-labelledby="file-title"><div class="dialog-heading"><h2 id="file-title" data-i18n="server_files">服务器文件</h2><button data-close-dialog="file-dialog" class="icon-button" aria-label="关闭"><svg><use href="#i-close"/></svg></button></div><div class="dialog-body"><form id="file-path-form"><label for="file-path" data-i18n="directory">当前目录</label><div class="path-field"><button type="button" id="file-up" data-i18n="parent">上一级</button><input id="file-path" autocomplete="off" spellcheck="false"><button data-i18n="go">前往</button></div></form><label for="file-filter" class="sr-only" data-i18n="filter">筛选文件</label><input id="file-filter" type="search" autocomplete="off" placeholder="筛选…" data-i18n-placeholder="filter"><div id="file-entries" class="file-entries"></div><p id="file-count" class="field-note" role="status"></p><p id="file-feedback" class="dialog-feedback" role="status"></p><div class="dialog-actions"><button id="use-folder" class="primary" data-i18n="use_folder">选择当前文件夹</button></div></div></dialog>`;
  // Shared pieces every page uses, inserted unless the page already has them.
  function installChrome() {
    if (!$('#kit-icons')) document.body.insertAdjacentHTML('afterbegin', ICONS);
    if (!$('#toast')) document.body.insertAdjacentHTML('beforeend', '<div id="toast" class="toast" role="status" aria-live="polite" hidden></div>');
    if (!$('#file-dialog')) document.body.insertAdjacentHTML('beforeend', FILE_DIALOG);
    $$('input[id], select[id]').forEach((element) => { if (!element.name) element.name = element.id; });
  }

  // ---------------------------------------------------------- dropdowns
  function Dropdowns({ floating = false } = {}) {
    const entries = [];
    function sync(entry) {
      const { select, button, list, wrap } = entry;
      const option = select.options[select.selectedIndex];
      const caption = option ? (floating ? option.label : option.textContent) : '';
      text($('.dropdown-label', button), caption || '—');
      button.disabled = select.disabled;
      wrap.hidden = select.hidden;
      const label = $('label[for="' + select.id + '"]');
      const name = (label && ($('[data-i18n]', label) || label).textContent) || '';
      button.setAttribute('aria-label', [name, caption].filter(Boolean).join(': '));
      if (floating) {
        button.title = caption;
        list.setAttribute('aria-label', name);
        if (button.disabled || wrap.hidden) close(entry);
      }
    }
    function position(entry) {
      const { button, list, wrap } = entry;
      const rect = button.getBoundingClientRect();
      const viewport = document.documentElement;
      const margin = 10, gap = 6;
      const width = Math.min(Math.max(rect.width, 192 * rootScale()), viewport.clientWidth - 2 * margin);
      const left = wrap.classList.contains('right') ? rect.right - width : rect.left;
      list.style.width = width + 'px';
      list.style.left = Math.max(margin, Math.min(left, viewport.clientWidth - width - margin)) + 'px';
      list.style.maxHeight = '';
      const above = rect.top - gap - margin, below = viewport.clientHeight - rect.bottom - gap - margin;
      const up = below < list.offsetHeight && above > below;
      const room = up ? above : below;
      list.style.maxHeight = Math.min(list.offsetHeight, Math.max(0, room)) + 'px';
      list.style.top = (up ? rect.top - gap - list.offsetHeight : rect.bottom + gap) + 'px';
    }
    function open(entry) {
      entries.forEach((other) => other !== entry && close(other));
      const { select, button, list } = entry;
      list.innerHTML = Array.from(select.options).map((option) => {
        const label = escapeHTML(option.textContent), detail = option.dataset.detail;
        return '<li role="option" tabindex="-1" data-value="' + escapeHTML(option.value) +
          '" aria-selected="' + (option.value === select.value) + '">' +
          (floating && detail ? '<span>' + label + '</span><small>' + escapeHTML(detail) + '</small>' : label) + '</li>';
      }).join('');
      list.hidden = false;
      if (floating && document.documentElement.clientWidth) position(entry);
      button.setAttribute('aria-expanded', 'true');
      ($('[aria-selected="true"]', list) || $('[role="option"]', list))?.focus();
    }
    function close(entry, focus = false) {
      if (entry.list.hidden) return;
      entry.list.hidden = true;
      entry.button.setAttribute('aria-expanded', 'false');
      if (focus) entry.button.focus();
    }
    function choose(entry, value) {
      if (value !== entry.select.value) {
        entry.select.value = value;
        entry.select.dispatchEvent(new Event('change', { bubbles: true }));
      }
      sync(entry);
      close(entry, true);
    }
    function key(entry, event) {
      const items = $$('[role="option"]', entry.list);
      const index = items.indexOf(document.activeElement);
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close(entry, true); }
      else if (event.key === 'Tab') close(entry);
      else if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); if (items[index]) choose(entry, items[index].dataset.value); }
      else if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) {
        event.preventDefault();
        const next = event.key === 'Home' ? 0 : event.key === 'End' ? items.length - 1 :
          Math.max(0, Math.min(items.length - 1, index + (event.key === 'ArrowDown' ? 1 : -1)));
        items[next]?.focus();
      }
    }
    if (floating) {
      document.addEventListener('scroll', (event) => {
        entries.forEach((entry) => {
          if (!entry.list.contains(event.target)) close(entry);
        });
      }, { capture: true, passive: true });
      window.addEventListener('resize', () => entries.forEach((entry) => close(entry)));
    }
    return {
      enhance(select, placement = 'down') {
        const wrap = document.createElement('div');
        wrap.className = 'dropdown ' + placement;
        if (floating) wrap.classList.add('floating');
        select.parentNode.insertBefore(wrap, select);
        wrap.appendChild(select);
        select.classList.add('dropdown-native');
        select.tabIndex = -1;
        select.setAttribute('aria-hidden', 'true');
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'dropdown-button';
        button.setAttribute('aria-haspopup', 'listbox');
        button.setAttribute('aria-expanded', 'false');
        button.innerHTML = '<span class="dropdown-label"></span><svg class="dropdown-caret" viewBox="0 0 16 16" aria-hidden="true"><use href="#i-chevron"/></svg>';
        const list = document.createElement('ul');
        list.className = 'dropdown-list';
        list.setAttribute('role', 'listbox');
        list.id = select.id + '-listbox';
        list.hidden = true;
        button.setAttribute('aria-controls', list.id);
        wrap.append(button, list);
        const entry = { select, button, list, wrap };
        entries.push(entry);
        button.addEventListener('click', () => (list.hidden ? open(entry) : close(entry)));
        button.addEventListener('keydown', (event) => {
          if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); open(entry); }
        });
        list.addEventListener('keydown', (event) => key(entry, event));
        list.addEventListener('click', (event) => {
          const option = event.target.closest('[role="option"]');
          if (option) choose(entry, option.dataset.value);
        });
        sync(entry);
      },
      sync() { entries.forEach(sync); },
      closeAll() { entries.forEach((entry) => close(entry)); },
      closeOutside(target) { entries.forEach((entry) => { if (!entry.wrap.contains(target)) close(entry); }); },
    };
  }

  // ------------------------------------------------------------- panels
  // Side panels and the drawer are open / closed per browser; fold sections remember which are collapsed.
  function Panels({ store, t, names = ['library', 'drawer', 'inspector'], foldKey = 'folded', foldDefaults = [], changed = () => {} }) {
    const open = Object.fromEntries(names.map((name) => [name, store.get('panel-' + name) !== 'closed']));
    let folded;
    try { folded = new Set(JSON.parse(store.get(foldKey) || JSON.stringify(foldDefaults))); } catch { folded = new Set(foldDefaults); }
    function apply() {
      for (const name of names) {
        document.body.dataset[name] = open[name] ? 'open' : 'closed';
        $$('.topbar [data-panel-toggle="' + name + '"]').forEach((button) => button.setAttribute('aria-pressed', String(open[name])));
      }
      const fold = $('.drawer-bar [data-panel-toggle="drawer"]');
      if (fold) {
        fold.setAttribute('aria-expanded', String(open.drawer));
        fold.title = t(open.drawer ? 'hide_panel' : 'toggle_drawer');
      }
      for (const section of $$('[data-fold]')) {
        const isOpen = !folded.has(section.dataset.fold);
        section.dataset.open = String(isOpen);
        $('[data-fold-toggle]', section).setAttribute('aria-expanded', String(isOpen));
      }
    }
    function toggle(name) {
      open[name] = !open[name];
      store.set('panel-' + name, open[name] ? 'open' : 'closed');
      apply();
      changed(name);
    }
    function toggleFold(name) {
      if (folded.has(name)) folded.delete(name); else folded.add(name);
      store.set(foldKey, JSON.stringify([...folded]));
      apply();
      changed('fold:' + name);
    }
    return {
      open, apply, toggle, toggleFold,
      click(button) {
        if (button.dataset.panelToggle) { toggle(button.dataset.panelToggle); return true; }
        if (button.dataset.foldToggle) { toggleFold(button.dataset.foldToggle); return true; }
        return false;
      },
    };
  }

  // --------------------------------------------------------------- live
  // ``message(incoming, fresh)`` runs for every accepted snapshot; ``fresh`` is false when the server resent
  // the previous one. Snapshots older than 3 s (or a silent socket) make the controls unavailable.
  function Live(path, { schema, message, change = () => {} }) {
    const live = { connected: false, receivedAt: 0, generatedAt: 0, timestamp: null, socket: null, closed: false, delay: 500 };
    live.stale = () => !!(live.connected && live.receivedAt && (Date.now() - live.receivedAt > 3000 || Date.now() - live.generatedAt > 3000));
    live.unavailable = () => !live.connected || Date.now() - live.receivedAt > 3000 || Date.now() - live.generatedAt > 3000;
    live.status = (busy) => (busy ? 'loading' : live.stale() ? 'stale' : live.connected ? 'live' : live.receivedAt ? 'offline' : 'connecting');
    live.connect = () => {
      if (live.closed || (live.socket && live.socket.readyState <= 1)) return;
      const socket = live.socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + path);
      socket.onmessage = (event) => {
        try {
          const incoming = JSON.parse(event.data);
          if (schema !== undefined && incoming.schema_version !== schema) throw new Error('Unsupported telemetry schema. Reload the page.');
          const fresh = incoming.timestamp !== live.timestamp;
          if (fresh) { live.generatedAt = Date.now(); live.timestamp = incoming.timestamp; }
          live.connected = true;
          live.receivedAt = Date.now();
          live.delay = 500;
          message(incoming, fresh);
          change();
        } catch (error) { notify(error.message, 'error'); }
      };
      socket.onclose = () => {
        live.connected = false;
        change();
        if (!live.closed) setTimeout(live.connect, live.delay);
        live.delay = Math.min(live.delay * 1.6, 5000);
      };
      socket.onerror = () => socket.close();
    };
    window.addEventListener('pagehide', () => { live.closed = true; live.socket?.close(); });
    window.addEventListener('pageshow', (event) => { if (event.persisted) { live.closed = false; live.connect(); } });
    setInterval(change, 1000);
    return live;
  }
  function showConnection(t, status) {
    text('#connection', t(status));
    $('#connection').dataset.status = status === 'stale' ? 'offline' : status;
  }

  // ------------------------------------------------------- clip library
  // ``select(clip)`` / ``selectSource(index, trigger)`` send the commands; ``render(view)`` takes
  // { sources, clip: {name, source_index, time, duration}, playing, enabled }.
  function ClipLibrary({ t, language, select, selectSource }) {
    const list = $('#clip-list');
    const search = $('#clip-search');
    const collapsed = new Set();
    let sourceKey = '';
    let shown = '';
    let last = null;
    const groupOf = (name) => (name.match(/^[A-Za-z]+/) || [''])[0];
    function label(name) {
      const cut = name.lastIndexOf('_');
      return cut > 0 ? '<span>' + escapeHTML(name.slice(0, cut)) + '</span><small>' + escapeHTML(name.slice(cut)) + '</small>' : '<span>' + escapeHTML(name) + '</span>';
    }
    function render(view = last) {
      if (!view) return;
      last = view;
      const signature = JSON.stringify(view.sources.map((source) => [source.name, source.clips.length]));
      if (signature !== sourceKey) {
        sourceKey = signature;
        $('#source').replaceChildren(...view.sources.map((source, index) => new Option(source.name, String(index))));
      }
      $('#source').value = String(view.clip.source_index);
      const source = view.sources[view.clip.source_index];
      $('#source').disabled = !source || !view.enabled;
      $('#source').hidden = view.sources.length < 2;
      search.disabled = !source;
      const query = search.value.trim().toLocaleLowerCase();
      const position = new Map((source?.clips || []).map((name, index) => [name, index]));
      const matches = source ? source.clips.filter((name) => name.toLocaleLowerCase().includes(query)) : [];
      const names = matches.slice(0, 300);
      const groups = [];
      for (const name of names) {
        const group = groupOf(name);
        if (!groups.length || groups.at(-1).name !== group) groups.push({ name: group, items: [] });
        groups.at(-1).items.push(name);
      }
      // Group only when the names follow a "category + number" scheme and grouping actually shortens the list.
      const grouped = !query && groups.length > 1 && groups.length <= names.length / 2 && groups.every((group) => group.name);
      const listKey = JSON.stringify([view.clip.source_index, names, grouped, [...collapsed], language()]);
      const item = (name) => '<button class="clip-item" data-clip="' + escapeHTML(name) + '" title="' + escapeHTML(name) + '">' +
        '<span class="clip-num numeric">' + (position.get(name) + 1) + '</span><span class="clip-name">' + label(name) + '</span>' +
        '<span class="clip-live" aria-hidden="true"><i></i><i></i><i></i></span><i class="clip-progress" aria-hidden="true"></i></button>';
      if (list.dataset.key !== listKey) {
        list.dataset.key = listKey;
        list.innerHTML = !source ? '<div class="clip-empty"><p>' + t('no_clips') + '</p><button data-open-add="motions">' + t('add_motion') + '</button></div>' :
          !names.length ? '<p class="empty-note">' + t('no_results') + '</p>' :
          grouped ? groups.map((group) => {
            const open = !collapsed.has(group.name);
            return '<div class="clip-group" data-group="' + escapeHTML(group.name) + '"><button class="group-head" data-group-toggle="' + escapeHTML(group.name) + '" aria-expanded="' + open + '">' +
              '<svg aria-hidden="true"><use href="#i-chevron"/></svg><span>' + escapeHTML(group.name) + '</span><span class="group-count numeric">' + group.items.length + '</span></button>' +
              (open ? group.items.map(item).join('') : '') + '</div>';
          }).join('') : names.map(item).join('');
      }
      const progress = view.clip.duration > 0 ? Math.min(1, view.clip.time / view.clip.duration) : 0;
      let current = null;
      for (const button of $$('.clip-item', list)) {
        const active = button.dataset.clip === view.clip.name;
        if (active) { button.setAttribute('aria-current', 'true'); current = button; button.style.setProperty('--progress', String(progress)); }
        else button.removeAttribute('aria-current');
        button.dataset.playing = String(active && view.playing);
        button.disabled = !view.enabled;
      }
      $$('.clip-group', list).forEach((group) => group.classList.toggle('has-current', group.dataset.group === groupOf(view.clip.name)));
      // Scroll only the list (scrollIntoView would also scroll the page on narrow screens).
      if (current && shown !== view.clip.name && !list.matches(':hover')) list.scrollTop = current.offsetTop - (list.clientHeight - current.offsetHeight) / 2;
      shown = view.clip.name;
      text('#clip-count', !source ? '' : query ? (matches.length ? t('clip_count', { count: matches.length, total: source.clips.length }) : t('no_results')) :
        t('clips_total', { count: source.clips.length }));
    }
    list.addEventListener('click', (event) => {
      const button = event.target.closest('button');
      if (!button || button.disabled || !last) return;
      if (button.dataset.clip !== undefined) {
        if (button.dataset.clip !== last.clip.name) select(button.dataset.clip);
      } else if (button.dataset.groupToggle !== undefined) {
        const name = button.dataset.groupToggle;
        if (collapsed.has(name)) collapsed.delete(name); else collapsed.add(name);
        render();
      }
    });
    list.addEventListener('keydown', (event) => {
      if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
      const items = $$('.clip-item, .group-head', list);
      if (!items.length) return;
      event.preventDefault();
      const index = items.indexOf(document.activeElement);
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? items.length - 1 :
        Math.max(0, Math.min(items.length - 1, (index < 0 ? 0 : index) + (event.key === 'ArrowDown' ? 1 : -1)));
      items[next].focus();
    });
    search.addEventListener('input', () => render());
    search.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') { $('.clip-item', list)?.click(); }
      if (event.key === 'ArrowDown') { event.preventDefault(); $('.clip-item', list)?.focus(); }
      if (event.key === 'Escape' && event.target.value) { event.preventDefault(); event.target.value = ''; render(); }
    });
    $('#source').addEventListener('change', (event) => {
      search.value = '';
      selectSource(Number(event.target.value), event.target);
    });
    return {
      render,
      reset() { sourceKey = ''; list.dataset.key = ''; },
      focusSearch() { search.focus(); },
    };
  }

  // ----------------------------------------------------------- importer
  // Add dialogs (#<kind>-dialog / -path / -submit / -feedback / -recent) and the server file browser.
  // ``submit(kind, reference, trigger)`` sends the import and resolves to the server result or null.
  function Importer({ t, store, submit, nativePicker }) {
    const browsing = { kind: '', folder: false, parent: '', request: 0 };
    const recent = {
      list(kind) { try { return JSON.parse(store.get('recent-' + kind) || '[]'); } catch { return []; } },
      add(kind, path) { store.set('recent-' + kind, JSON.stringify([path, ...recent.list(kind).filter((item) => item !== path)].slice(0, 5))); },
    };
    function renderRecent(kind) {
      const items = recent.list(kind);
      $('#' + kind + '-recent-wrap').hidden = !items.length;
      html('#' + kind + '-recent', items.map((path) => {
        const parts = path.replace(/\/+$/, '').split('/');
        const folders = parts.slice(0, -1).filter(Boolean);
        return '<button type="button" class="recent-item" data-recent="' + kind + '" data-path="' + escapeHTML(path) + '" title="' + escapeHTML(path) + '"><span>' +
          escapeHTML(parts.at(-1) || path) + '</span><small>' + escapeHTML(folders.length > 3 ? '…/' + folders.slice(-3).join('/') : (path.startsWith('/') ? '/' : '') + folders.join('/')) + '</small></button>';
      }).join(''));
    }
    function feedback(kind, message, level = 'info') {
      text('#' + kind + '-feedback', message);
      $('#' + kind + '-feedback').dataset.kind = level;
    }
    function open(kind) {
      const dialog = $('#' + kind + '-dialog');
      renderRecent(kind);
      feedback(kind, '');
      if (!dialog.open) dialog.showModal();
      $('#' + kind + '-path').focus();
    }
    async function run(kind, reference, trigger = $('#' + kind + '-submit')) {
      reference = reference.trim();
      if (!reference) { $('#' + kind + '-path').focus(); return null; }
      feedback(kind, t('loading'));
      const result = await submit(kind, reference, trigger);
      if (!result) { feedback(kind, t('import_failed'), 'error'); return null; }
      recent.add(kind, reference);
      if (result.warning) { feedback(kind, result.warning, 'error'); notify(result.warning, 'error'); renderRecent(kind); return result; }
      $('#' + kind + '-path').value = '';
      if ($('#' + kind + '-dialog').open) $('#' + kind + '-dialog').close();
      notify(t('loaded') + ' · ' + result.message);
      return result;
    }
    async function list(path) {
      const requestId = ++browsing.request;
      try {
        text('#file-feedback', '');
        const params = new URLSearchParams({ kind: browsing.kind, q: $('#file-filter').value, folder: String(browsing.folder) });
        if (path) params.set('path', path);
        const result = await request('/api/files?' + params);
        if (requestId !== browsing.request) return;
        $('#file-path').value = result.path;
        browsing.parent = result.parent;
        const entries = browsing.folder ? result.entries.filter((entry) => entry.directory) : result.entries;
        text('#file-count', result.total > 200 ? t('truncated', { count: 200 }) : t('file_count', { count: entries.length }));
        html('#file-entries', entries.length ? entries.map((entry) => '<button data-file-path="' + escapeHTML(entry.path) + '" data-directory="' + entry.directory + '">' +
          '<svg aria-hidden="true"><use href="#' + (entry.directory ? 'i-folder' : 'i-file') + '"/></svg><span class="sr-only">' + t(entry.directory ? 'folder' : 'file') + '</span>' + escapeHTML(entry.name) + '</button>').join('') : '<p class="empty-note">' + t('empty_files') + '</p>');
      } catch (error) { text('#file-feedback', error.message); }
    }
    async function browse(kind, folder, trigger) {
      browsing.kind = kind;
      browsing.folder = folder;
      if (nativePicker()) {
        trigger.disabled = true;
        try {
          const result = await request('/api/pick', { kind, folder });
          if (result.path) {
            $('#' + kind + '-path').value = result.path;
            await run(kind, result.path);
          }
        } catch (error) { notify(error.message, 'error'); }
        finally { trigger.disabled = false; }
        return;
      }
      text('#file-title', t('browse_' + kind));
      $('#use-folder').hidden = !folder;
      $('#file-filter').value = '';
      $('#file-dialog').showModal();
      await list();
    }
    function pick(path) {
      $('#' + browsing.kind + '-path').value = path;
      $('#file-dialog').close();
      run(browsing.kind, path);
    }
    $$('.add-form').forEach((form) => form.addEventListener('submit', (event) => {
      event.preventDefault();
      const kind = form.dataset.addForm;
      run(kind, $('#' + kind + '-path').value);
    }));
    $('#file-up').addEventListener('click', () => { $('#file-filter').value = ''; list(browsing.parent); });
    $('#use-folder').addEventListener('click', () => pick($('#file-path').value));
    $('#file-path-form').addEventListener('submit', (event) => { event.preventDefault(); list($('#file-path').value); });
    let filterTimer;
    $('#file-filter').addEventListener('input', () => {
      clearTimeout(filterTimer);
      filterTimer = setTimeout(() => list($('#file-path').value), 200);
    });
    return {
      open, run, browse, feedback,
      // Buttons the importer owns, wherever they are on the page; returns (synchronously) true when handled.
      click(button) {
        const data = button.dataset;
        if (data.openAdd) open(data.openAdd);
        else if (data.browse) browse(data.browse, data.folder === 'true', button);
        else if (data.recent) { $('#' + data.recent + '-path').value = data.path; $('#' + data.recent + '-path').focus(); }
        else if (data.filePath) {
          if (data.directory === 'true') { $('#file-filter').value = ''; list(data.filePath); }
          else pick(data.filePath);
        } else return false;
        return true;
      },
    };
  }

  // ------------------------------------------------------------- charts
  function rootScale() { return (parseFloat(getComputedStyle(document.documentElement).fontSize) || 16) / 16; }
  function niceStep(range, count) {
    const raw = range / count;
    const power = 10 ** Math.floor(Math.log10(raw));
    return [1, 2, 5, 10].map((factor) => factor * power).find((step) => step >= raw) || raw;
  }
  // Axes are sticky: they grow at once but only shrink after the data stays small for 3 s.
  function stickyRange(chart, low, high) {
    const now = Date.now();
    if (!chart.range || low < chart.range.low || high > chart.range.high) { chart.range = { low, high, since: now }; return chart.range; }
    const fits = low <= chart.range.low + (chart.range.high - chart.range.low) * .25 && high >= chart.range.high * .5;
    if (fits) chart.range.since = now;
    else if (now - chart.range.since > 3000) chart.range = { low, high, since: now };
    return chart.range;
  }
  function cssColor(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }
  // A canvas sized to its box at the device pixel ratio, with the pointer's x position (or null).
  // Returns null when the canvas cannot draw (e.g. a test DOM).
  function attachCanvas(canvas, redraw, tip = null) {
    const context = canvas.getContext?.('2d');
    if (!context) return null;
    const chart = { canvas, context, width: 0, height: 0, pointer: null, range: null, tip };
    const resize = (width, height) => {
      const ratio = window.devicePixelRatio || 1;
      chart.width = width; chart.height = height;
      canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      redraw();
    };
    if (typeof ResizeObserver !== 'undefined') {
      new ResizeObserver((entries) => resize(entries[0].contentRect.width, entries[0].contentRect.height)).observe(canvas);
    } else {
      const bounds = canvas.getBoundingClientRect();
      resize(bounds.width, bounds.height);
    }
    canvas.addEventListener('pointermove', (event) => { chart.pointer = event.offsetX; redraw(); });
    canvas.addEventListener('pointerleave', () => { chart.pointer = null; redraw(); });
    return chart;
  }
  // A small trend line: series {x, y, low, high}; the newest point is marked.
  function drawSpark(canvas, series, color) {
    const context = canvas.getContext?.('2d');
    if (!context) return;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    if (canvas.width !== Math.round(width * ratio)) { canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio); }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const points = series.x.map((x, index) => [x, series.y[index]]).filter(([, y]) => Number.isFinite(y));
    context.strokeStyle = cssColor('--chart-grid', '#eef0f2');
    context.lineWidth = 1;
    context.beginPath(); context.moveTo(0, height - .5); context.lineTo(width, height - .5); context.stroke();
    if (points.length < 2) return;
    const x0 = points[0][0], span = Math.max(1e-6, points.at(-1)[0] - x0);
    const ySpan = Math.max(1e-9, series.high - series.low);
    const px = (x) => 1 + (x - x0) / span * (width - 4);
    const py = (y) => 2 + (1 - (Math.min(series.high, Math.max(series.low, y)) - series.low) / ySpan) * (height - 4);
    const k = rootScale();
    context.strokeStyle = color;
    context.lineWidth = 1.5 * k;
    context.lineJoin = 'round';
    context.beginPath();
    points.forEach(([x, y], index) => (index ? context.lineTo(px(x), py(y)) : context.moveTo(px(x), py(y))));
    context.stroke();
    const [lx, ly] = points.at(-1);
    context.fillStyle = color;
    context.beginPath(); context.arc(px(lx), py(ly), 2.2 * k, 0, Math.PI * 2); context.fill();
  }

  window.ArenaKit = {
    $, $$, escapeHTML, text, html, storage, formatNumber, clock, request, download, notify, ignoreShortcut,
    translations, translator, applyI18n, shortcutList, partName, installChrome,
    Dropdowns, Panels, Live, showConnection, ClipLibrary, Importer,
    rootScale, niceStep, stickyRange, cssColor, attachCanvas, drawSpark,
  };
})();
