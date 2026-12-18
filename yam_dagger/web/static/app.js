'use strict';
const $ = id => document.getElementById(id);
const buttons = [...document.querySelectorAll('button[data-action]')];
const primary = {launch: '启动 DAgger', start: '开始录制   A', play: '确认实机回放'};
const shortcuts = {a: 'start', i: 'takeover', p: 'return', ' ': 'pause', s: 'save', f: 'discard'};
const alerts = {
  stop_model: ['退出当前模型', '退出后可以重新选择模型。连接此服务的客户端将停止推理，机械臂后台保持原状态。', '确认退出'],
  hardware: ['确认使能双从臂', '启动会连接并使能双从臂，保持当前姿态。请确认工作区净空、夹爪空载且急停可用。关闭采集台不会给机械臂断电。', '确认使能'],
  home: ['确认双从臂回零', '双从臂将在约 5 秒内移动到各关节 0 rad，两只夹爪都会张开。请确认夹爪空载、路径净空且急停可用。', '确认回零'],
  discard: ['确认丢弃本轮', '本轮采集将立即结束，录制数据会被删除。', '确认丢弃'],
};

let token = location.hash.slice(1);
if (!token) {
  try { token = sessionStorage.getItem('dagger-v2-token') || ''; } catch {}
}
function rememberToken(value) {
  try {
    if (value) sessionStorage.setItem('dagger-v2-token', value);
    else sessionStorage.removeItem('dagger-v2-token');
  } catch {}
}
if (location.hash) history.replaceState(null, '', location.pathname);
window.addEventListener('hashchange', () => { if (location.hash) location.reload(); });

let state, online = false, busy = false, polling = false;
let decision, configVersion, modelDecision, recordingVersion, playDecision;
let lastVersion = -1, logText = '', lastCount = 0;
const emptyLog = '等待启动。初始化后按 A 开始录制，按 S 保存。可在采集设置中选择踏板模式。';

function message(text) {
  $('notice').hidden = !text;
  $('notice').textContent = text;
}

function elapsed(seconds) {
  const ticks = Math.max(0, Math.round(seconds * 10));
  return String(Math.floor(ticks / 600)).padStart(2, '0') + ':' +
         String(Math.floor(ticks / 10) % 60).padStart(2, '0') + '.' + (ticks % 10);
}

function renderTime() {
  const {events, now} = state;
  const begin = events.length ? events[0][1] : now;
  const span = Math.max(0, now - begin);
  const track = $('timeline'), body = $('rows');
  if (track.children.length !== events.length || events.some(([mode], i) => track.children[i].className !== mode)) {
    track.replaceChildren(...events.map(([phase]) => {
      const seg = document.createElement('div');
      seg.className = phase;
      return seg;
    }));
  }
  let count = 0, total = 0;
  events.forEach(([phase, stamp, wall], i) => {
    const next = events[i + 1];
    const duration = Math.max(0, (next ? next[1] : now) - stamp);
    track.children[i].style.width = (100 * duration / (span || 1)) + '%';
    if (phase !== 'human') return;
    total += duration;
    const row = body.rows[count] || body.insertRow();
    const endLabel = next ? next[2] : state.endWall;
    row.className = endLabel ? '' : 'active';
    const values = [++count, wall, elapsed(stamp - begin), endLabel || '接管中', elapsed(duration)];
    values.forEach((text, j) => {
      const cell = row.cells[j] || row.insertCell();
      if (cell.textContent !== String(text)) cell.textContent = text;
    });
  });
  while (body.rows.length > count) body.deleteRow(-1);
  $('empty').hidden = count > 0;
  if (count > lastCount) body.parentNode.parentNode.scrollTop = body.parentNode.offsetHeight;
  lastCount = count;
  $('count').textContent = count;
  $('total').textContent = elapsed(span);
  $('manual').textContent = elapsed(total);
}

function updateButtons() {
  for (const b of buttons) {
    b.disabled = !online || busy || !state?.allowed.includes(b.dataset.action);
  }
}

function render(data) {
  if (state && (data.version < state.version || (data.version === state.version && data.now < state.now))) return;
  state = data;
  if (!online) message('');
  online = true;
  $('network').textContent = '已连接';
  $('network').classList.add('online');
  $('pedal').textContent = state.pedal;
  $('path').textContent = state.path;
  $('path').title = state.path;
  for (const [name, service] of Object.entries(state.services || {})) {
    const badge = $(name + '-state');
    badge.className = service.state;
    badge.textContent = service.label;
    const detail = $(name + '-detail');
    detail.textContent = service.detail + (service.state === 'failed' && service.log ? ' · ' + service.log : '');
    detail.title = service.log;
  }
  const model = state.services?.model;
  const ready = model?.state === 'ready';
  $('modelButton').dataset.action = ready ? 'switch_model' : 'model';
  $('modelButton').textContent = ready ? '切换模型' : '选择并启动模型';
  if (ready && !model.can_stop) $('model-detail').textContent += ' · 外部服务，请在原终端停止';
  if (lastVersion !== state.version) {
    lastVersion = state.version;
    $('title').textContent = state.title;
    $('title').className = state.phase;
    $('pauseAction').textContent = state.pauseAction || '暂停';
    $('hint').textContent = state.job === 'replay' && state.replaySummary
      ? state.replaySummary.split('　')[0] + '　' + state.hint : state.hint;
    const mode = state.settings.pedal_mode;
    $('mode').textContent = state.job === 'home' ? 'HOME · 双从臂'
      : state.job === 'replay' ? '回放 · 双从臂'
      : mode === 'align_on_pause' ? 'DAgger · 双臂 · 主臂保持，暂停对齐'
      : mode === 'pause_then_human' ? 'DAgger · 双臂 · 主臂跟随，三步踏板' : 'DAgger · 双臂 · 踏板直接接管';
    if ($('playback').open && playDecision.version !== state.version) $('playback').close();
    $('task').textContent = '任务　' + state.settings.task;
    $('model').textContent = state.settings.server_url;
  }
  const action = state.job ? state.allowed.find(x => primary[x]) : 'launch';
  $('main').dataset.action = action || '';
  $('main').textContent = primary[action] || state.title;
  if (state.phase === 'idle' && state.services?.hardware) {
    $('hint').textContent = state.allowed.includes('launch')
      ? '后台准备就绪，启动 DAgger 后自动读取夹爪标定。' : '采集需要机械臂后台和模型服务，回放只需机械臂后台。';
  }
  const logs = state.logs.join('\n') || emptyLog;
  if (logs !== logText) {
    const pre = $('logs'), scroll = pre.scrollHeight - pre.clientHeight - pre.scrollTop < 30;
    pre.textContent = logText = logs;
    if (scroll) pre.scrollTop = pre.scrollHeight;
  }
  renderTime();
  updateButtons();
}

function disconnected(error) {
  online = false;
  for (const name of ['hardware', 'model']) {
    $(name + '-state').className = 'unknown';
    $(name + '-state').textContent = '状态未知';
    $(name + '-detail').textContent = '等待重新连接';
  }
  clearViews('连接已中断');
  $('network').textContent = '连接中断';
  $('network').classList.remove('online');
  $('title').textContent = '状态未知';
  $('title').className = 'failed';
  $('hint').textContent = '请在现场确认机械臂状态。连接恢复后请核对当前模式。';
  lastVersion = -1;
  message(error);
  updateButtons();
}

async function request(payload) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 1800);
  const headers = {Authorization: 'Bearer ' + token};
  if (payload) headers['Content-Type'] = 'application/json';
  try {
    const response = await fetch(payload ? '/api/action' : '/api/state', {
      method: payload ? 'POST' : 'GET', headers, signal: controller.signal,
      body: payload ? JSON.stringify(payload) : undefined, cache: 'no-store',
    });
    const data = await response.json();
    if (response.status === 403) {
      token = '';
      state = undefined;
      rememberToken('');
      disconnected(data.error);
      if (!$('login').open) $('login').showModal();
    } else if (!response.ok) {
      message(data.error || '请求失败，请核对工作站状态。');
    } else {
      rememberToken(token);
      render(data);
    }
  } catch {
    disconnected(payload ? '未收到操作结果，请核对状态。指令不会自动重发。' : '无法连接工作站，正在重试。');
  } finally {
    clearTimeout(timeout);
  }
}

async function poll() {
  if (token && !polling && !busy) {
    polling = true;
    try { await request(); } finally { polling = false; }
  }
}

async function send(action, version, extra = {}) {
  if (!online || busy || version !== state.version || !state.allowed.includes(action)) {
    message('控制状态已变化，请重新确认。');
    return;
  }
  busy = true;
  updateButtons();
  message('');
  try { await request({action, version, ...extra}); }
  finally { busy = false; updateButtons(); }
}

function updatePedalHelp(mode) {
  const align = mode === 'align_on_pause';
  $('takeoverHelp').textContent = align
    ? '对齐完成后，托稳双主臂，再踩踏板或按 I 开始录制。静止帧也保留。第三次踩踏交还策略。'
    : '按 I 或点击「人工接管」可直接接管，从人工首帧保存。暂停和切换期间不录制。';
  if (align) {
    $('pedalHelp').textContent = '模型运行时只有从臂跟随模型。踩一次踏板或按暂停，双从臂停稳后，双主臂会自动移动到各自从臂的实测姿态。请保持路径净空。减速、对齐和等待期间不录制。';
    return;
  }
  const gripper = mode === 'joints_or_gripper' ? '，或夹爪目标开度变化达到 2 个百分点' : '';
  $('pedalHelp').textContent = mode === 'pause_then_human'
    ? '第一次减速暂停。等「已暂停」后踩第二次，进入「人工接管中」即保存轨迹和三路图像，静止帧也保留。第三次交还策略。'
    : '踩一次直接接管，再踩一次交还策略。任一从臂关节相对接管首帧偏移达到 1°' + gripper +
      '时开始保存。接管初期若双臂和夹爪停留超过 0.5 秒且衔接平稳，会裁去中间等待帧。';
}

async function choose(action) {
  if (busy || !online || !state.allowed.includes(action)) return;
  if (action === 'settings') {
    configVersion = state.version;
    const form = $('configForm').elements;
    for (const key of ['server_url', 'task', 'output', 'left_stiffness', 'right_stiffness']) {
      form[key].value = state.settings[key];
    }
    const select = form.pedal_mode;
    if (state.pedalModes) {
      select.replaceChildren(...Object.entries(state.pedalModes).map(([k, label]) => new Option(label, k)));
    }
    select.value = state.settings.pedal_mode || 'align_on_pause';
    select.onchange = () => updatePedalHelp(select.value);
    select.onchange();
    $('configuration').showModal();
  } else if (action === 'model' || action === 'switch_model') {
    try {
      const response = await fetch('/api/checkpoints', {headers: {Authorization: 'Bearer ' + token}, cache: 'no-store'});
      const data = await response.json();
      if (!response.ok) return message(data.error || '读取模型列表失败。');
      if (data.version !== state.version || !state.allowed.includes(action)) return message('状态已变化，请重新选择。');
      if (!data.options.length) return message('checkpoints 下没有找到与当前任务匹配的模型。');
      const switching = action === 'switch_model';
      const choices = data.options.filter(key => !switching || key !== data.selected);
      if (!choices.length) return message('没有其他可切换的模型。');
      modelDecision = {action, version: data.version};
      $('modelTitle').textContent = switching ? '切换模型' : '选择模型';
      $('currentModel').hidden = !switching;
      $('currentModel').textContent = '当前模型：' + (data.selected || state.services.model.detail);
      const select = $('checkpoint');
      select.replaceChildren(...choices.map(key => {
        const parts = key.split('/');
        return new Option(parts.pop() + ' · ' + parts.join('/'), key);
      }));
      if (switching) {
        select.prepend(new Option('请选择新模型', ''));
        select.value = '';
      } else if (data.selected) select.value = data.selected;
      $('modelSubmit').textContent = switching ? '确认切换' : '启动模型服务';
      $('modelTarget').textContent = switching
        ? '确认后先退出当前模型，再在 ' + data.url + ' 启动新模型。'
        : '启动后，DAgger 将连接 ' + data.url;
      $('modelPicker').showModal();
    } catch { message('无法获取模型列表。'); }
  } else if (action === 'replay') {
    try {
      const response = await fetch('/api/recordings', {headers: {Authorization: 'Bearer ' + token}, cache: 'no-store'});
      const data = await response.json();
      if (!response.ok) return message(data.error || '读取录制列表失败。');
      if (data.version !== state.version || !state.allowed.includes(action)) return message('状态已变化，请重新选择。');
      if (!data.files.length) return message('保存目录中没有已保存的 MCAP，请先按 S 保存。');
      recordingVersion = data.version;
      $('recordingDir').textContent = data.directory;
      $('recording').replaceChildren(...data.files.map(name => new Option(name, name)));
      $('recordings').showModal();
    } catch { message('无法获取工作站录制列表。'); }
  } else if (action === 'play') {
    playDecision = {version: state.version, path: state.path};
    $('playFile').textContent = state.path;
    $('playSummary').textContent = state.replaySummary;
    $('playText').value = '';
    $('playback').showModal();
  } else if (alerts[action]) {
    decision = {action, version: state.version};
    [$('question').textContent, $('description').textContent, $('accept').textContent] = alerts[action];
    $('confirm').showModal();
  } else {
    send(action, state.version);
  }
}

buttons.forEach(b => b.addEventListener('click', () => choose(b.dataset.action)));
document.querySelectorAll('[data-cancel]').forEach(b => b.onclick = () => b.closest('dialog').close());
$('accept').onclick = () => {
  $('confirm').close();
  send(decision.action, decision.version, {confirmed: true});
};
$('configForm').onsubmit = e => {
  e.preventDefault();
  const f = e.target.elements;
  const settings = {
    server_url: f.server_url.value,
    task: f.task.value,
    output: f.output.value,
    pedal_mode: f.pedal_mode.value,
    left_stiffness: Number(f.left_stiffness.value),
    right_stiffness: Number(f.right_stiffness.value),
  };
  $('configuration').close();
  send('settings', configVersion, {settings});
};
$('modelForm').onsubmit = e => {
  e.preventDefault();
  $('modelPicker').close();
  send(modelDecision.action, modelDecision.version, {checkpoint: $('checkpoint').value, confirmed: true});
};
$('recordingForm').onsubmit = e => {
  e.preventDefault();
  $('recordings').close();
  send('replay', recordingVersion, {recording: $('recording').value});
};
$('playForm').onsubmit = e => {
  e.preventDefault();
  $('playback').close();
  send('play', playDecision.version, {path: playDecision.path, confirmation: $('playText').value});
};
$('loginForm').onsubmit = e => {
  e.preventDefault();
  token = e.target.elements.address.value.trim().split('#').pop();
  e.target.reset();
  if (token) { $('login').close(); poll(); }
};
$('login').oncancel = e => e.preventDefault();

const socketToggle = $('socketToggle');
const alignView = $('alignView');
alignView.onclick = e => {
  const enabled = $('views').classList.toggle('align-view');
  alignView.setAttribute('aria-pressed', String(enabled));
  alignView.textContent = enabled ? '返回三路画面' : '排插对位';
  $('alignHint').hidden = !enabled;
  if (enabled) socketToggle.setAttribute('aria-pressed', 'true');
  if (e.detail) alignView.blur();
};
socketToggle.onclick = e => {
  e.stopPropagation();
  socketToggle.setAttribute('aria-pressed', String(socketToggle.getAttribute('aria-pressed') !== 'true'));
  if (e.detail) socketToggle.blur();
};

document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || document.querySelector('dialog[open]')) return;
  if ((e.target === socketToggle || e.target === alignView) && e.key === ' ') return;
  const action = shortcuts[e.key.toLowerCase()];
  if (action) { e.preventDefault(); choose(action); }
});

const views = ['cam_high', 'cam_left_wrist', 'cam_right_wrist'].map(name => {
  const tile = $(name);
  return {name, tile, image: tile.querySelector('img'), note: tile.querySelector('p'),
          status: tile.querySelector('span'), seen: 0, stamp: null};
});
function unavailable(view, reason) {
  view.image.hidden = true;
  view.note.hidden = false;
  view.note.textContent = reason;
  view.status.textContent = '';
  view.stamp = null;
}
function clearViews(reason) { views.forEach(v => unavailable(v, reason)); }

async function preview() {
  if (!token || !online || document.hidden) return;
  const abort = new AbortController();
  const timeout = setTimeout(() => abort.abort(), 1000);
  try {
    const response = await fetch('/api/preview', {headers: {Authorization: 'Bearer ' + token},
      cache: 'no-store', signal: abort.signal});
    if (!response.ok) throw new Error();
    const frames = await response.json();
    if (!online) return;
    for (const view of views) {
      const frame = frames[view.name];
      if (!frame?.jpeg) {
        unavailable(view, frame?.error || '等待画面');
      } else if (frame.stamp !== view.stamp) {
        view.stamp = frame.stamp;
        view.seen = performance.now();
        view.image.src = 'data:image/jpeg;base64,' + frame.jpeg;
        view.image.hidden = false;
        view.note.hidden = true;
        view.status.textContent = '● 实时';
      }
    }
  } catch {
    clearViews('画面暂时不可用');
  } finally {
    clearTimeout(timeout);
  }
}
async function nextPreview() {
  const start = performance.now();
  await preview();
  setTimeout(nextPreview, Math.max(10, 1000 / 15 - (performance.now() - start)));
}
for (const view of views) {
  view.image.onerror = () => unavailable(view, '图像解码失败');
  view.tile.onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else if (view.tile.requestFullscreen) view.tile.requestFullscreen().catch(() => {});
  };
}
setInterval(() => {
  for (const view of views) {
    if (view.stamp !== null && performance.now() - view.seen > 1000) unavailable(view, '画面已中断');
  }
}, 250);
if (!token) $('login').showModal();
poll();
setInterval(poll, 400);
nextPreview();
