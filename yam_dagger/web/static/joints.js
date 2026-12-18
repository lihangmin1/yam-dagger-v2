'use strict';
// Display-only 10 s follower joint trace polling (never refreshes operator heartbeat).
(() => {
  const colors = ['#1464bb', '#c35412', '#087c70', '#8048c4', '#c22963', '#667314'];
  const badge = $('joint-state');
  let points = [], now = 0, run = '', mode = 'offline';
  const plots = ['left', 'right'].map((side, arm) => {
    const canvas = $('joints-' + side), legend = $('values-' + side);
    const plot = {canvas, arm, selected: -1, labels: []};
    colors.forEach((color, j) => {
      const button = document.createElement('button'), name = document.createElement('b');
      const value = document.createElement('span');
      button.type = 'button';
      name.textContent = 'J' + (j + 1);
      button.style.setProperty('--series', color);
      button.append(name, value);
      button.onclick = () => {
        plot.selected = plot.selected === j ? -1 : j;
        draw(plot);
      };
      legend.append(button);
      plot.labels.push({button, value});
    });
    return plot;
  });

  function draw(plot) {
    const {canvas, arm, selected} = plot;
    const last = mode === 'offline' ? null : points[points.length - 1];
    const channels = [];
    plot.labels.forEach(({button, value}, j) => {
      const index = 1 + arm * 6 + j;
      button.setAttribute('aria-pressed', String(selected === j));
      button.classList.toggle('faded', selected >= 0 && selected !== j);
      value.textContent = last ? last[index].toFixed(1) + '°' : '—';
      if (selected < 0 || selected === j) channels.push({j, index});
    });
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const scale = Math.min(window.devicePixelRatio || 1, 3);
    if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
      canvas.width = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const left = 46, right = w - 16, top = 14, bottom = h - 28;
    let low = Infinity, high = -Infinity;
    for (const p of points) for (const {index} of channels) {
      low = Math.min(low, p[index]); high = Math.max(high, p[index]);
    }
    if (!points.length) { low = -80; high = 80; }
    const span = Math.max(4, (high - low) * 1.2);
    const step = [1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 360].find(v => 4 * v >= span) || Math.ceil(span / 4);
    const center = Math.round((low + high) / step) * step / 2;
    const x = t => right - (now - t) * (right - left) / 10;
    const y = a => (top + bottom) / 2 - (a - center) * (bottom - top) / (4 * step);
    ctx.font = '11px system-ui, sans-serif';
    ctx.fillStyle = '#526a7a'; ctx.lineWidth = 1; ctx.textAlign = 'right';
    for (let i = -2; i <= 2; i++) {
      const v = center + i * step, pos = y(v);
      ctx.strokeStyle = v === 0 ? '#adbfca' : '#e3ebef';
      ctx.beginPath(); ctx.moveTo(left, pos); ctx.lineTo(right, pos); ctx.stroke();
      ctx.fillText(v + '°', left - 6, pos + 4);
    }
    ctx.textAlign = 'center'; ctx.strokeStyle = '#edf2f5';
    for (let s = 10; s >= 0; s -= 2) {
      const pos = x(now - s);
      ctx.beginPath(); ctx.moveTo(pos, top); ctx.lineTo(pos, bottom); ctx.stroke();
      ctx.fillText(s ? '−' + s + 's' : '现在', pos, bottom + 18);
    }
    if (!last) {
      ctx.fillText('等待机械臂实时反馈', (left + right) / 2, (top + bottom) / 2 - 9);
      return;
    }
    for (const {j, index} of channels) {
      ctx.lineWidth = selected === j ? 2.3 : 1.65;
      ctx.lineJoin = 'round'; ctx.fillStyle = ctx.strokeStyle = colors[j];
      ctx.beginPath();
      let prev;
      for (const p of points) {
        const a = x(p[0]), b = y(p[index]);
        if (!prev || p[0] - prev > 0.35) {
          ctx.moveTo(a, b);
          ctx.fillRect(a - 1.5, b - 1.5, 3, 3);
        } else ctx.lineTo(a, b);
        prev = p[0];
      }
      ctx.stroke();
      ctx.beginPath(); ctx.arc(x(last[0]), y(last[index]), 3, 0, 2 * Math.PI); ctx.fill();
    }
  }

  function update(data) {
    if (run !== data.session || data.now < now) points = [];
    run = data.session; now = data.now; mode = data.mode;
    points = points.concat(data.points).filter(p => p[0] >= now - 10);
    if (mode === 'offline') points = [];
    badge.textContent = {live: '● 实时反馈', snapshot: '低频反馈', offline: '暂无有效反馈'}[mode];
    badge.classList.toggle('live', mode === 'live');
    plots.forEach(draw);
  }

  async function pollAngles() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 1100);
    try {
      if (!token || !online) throw new Error('offline');
      const tail = points[points.length - 1];
      const response = await fetch('/api/joints?after=' + (tail ? String(tail[0]) : '0'),
        {headers: {Authorization: 'Bearer ' + token}, cache: 'no-store', signal: controller.signal});
      if (!response.ok) throw new Error('offline');
      update(await response.json());
    } catch {
      update({session: '', now: 0, mode: 'offline', points: []});
    } finally {
      clearTimeout(timer);
      setTimeout(pollAngles, document.hidden ? 600 : 100);
    }
  }
  $('joint-link').onclick = () => $('joint-traces').scrollIntoView({block: 'start'});
  window.addEventListener('resize', () => plots.forEach(draw));
  pollAngles();
})();
