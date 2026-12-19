/* 预览播放器：播放 / 暂停 / 拖动定位 / 逐帧 / 逐场景。
 * URL 参数：?render=1 渲染模式（无界面，供 Playwright 逐帧截图）；&subs=0 不显示字幕；&t=秒 起始时间；
 *           &audio=路径 同步播放录音（如 ../audio/voice.wav）。
 * 键盘：空格 播放/暂停，←/→ ±1 秒，, / . 逐帧，1–9 跳到 S01–S09。 */
(function () {
  const q = new URLSearchParams(location.search);
  const TL = EP.TL;
  const render = q.get('render') === '1';
  if (render) document.body.classList.add('render');
  EP.mount(document.getElementById('stage'), { subs: q.get('subs') !== '0' });
  window.__ready = EP.warmup().then(() => { window.__isReady = true; });
  window.__frames = TL.frames;
  window.__fps = TL.fps;
  window.__render = i => EP.renderFrame(i);
  window.__renderTime = t => EP.renderTime(t);
  if (render) return;

  const stage = document.getElementById('stage');
  const wrap = document.querySelector('.wrap');
  function fit() {
    const s = Math.min(wrap.clientWidth / 1920, wrap.clientHeight / 1080);
    stage.style.transform = `scale(${s})`;
    stage.style.marginRight = (1920 * s - 1920) + 'px';
    stage.style.marginBottom = (1080 * s - 1080) + 'px';
  }
  window.addEventListener('resize', fit); fit();

  let t = parseFloat(q.get('t') || '0') || 0, playing = false, last = 0;
  const audio = q.get('audio') ? new Audio(q.get('audio')) : null;
  const $ = id => document.getElementById(id);
  const fmtT = s => { const m = Math.floor(s / 60); const r = s - m * 60; return String(m).padStart(2, '0') + ':' + r.toFixed(3).padStart(6, '0'); };
  const marks = $('marks');
  TL.scenes.forEach(sc => {
    const sp = document.createElement('span'); sp.style.left = (100 * sc.start / TL.duration) + '%'; marks.appendChild(sp);
    const b = document.createElement('button'); b.textContent = sc.id; b.title = sc.name;
    b.onclick = () => seek(sc.start + 0.001); $('scenes').appendChild(b);
  });
  function draw() {
    const id = EP.renderTime(t);
    const sc = EP.SCENES[id];
    $('time').textContent = `${fmtT(t)} / ${fmtT(TL.duration).slice(0, 5)}  f${Math.round(t * TL.fps)}`;
    $('seek').value = Math.round(1000 * t / TL.duration);
    $('scn').textContent = `${id} ${sc.name}` + (TL.provisional ? '　· 暂定节奏（无录音）' : '');
  }
  function seek(v) { t = Math.max(0, Math.min(TL.duration - 1 / TL.fps, v)); if (audio) audio.currentTime = t; draw(); }
  function loop(now) {
    if (!playing) return;
    if (audio) t = audio.currentTime; else { t += (now - last) / 1000; last = now; }
    if (t >= TL.duration) { t = TL.duration - 1 / TL.fps; toggle(false); }
    draw(); requestAnimationFrame(loop);
  }
  function toggle(on = !playing) {
    playing = on; $('play').textContent = playing ? '暂停' : '播放';
    if (playing) { last = performance.now(); if (audio) { audio.currentTime = t; audio.play(); } requestAnimationFrame(loop); }
    else if (audio) audio.pause();
  }
  $('play').onclick = () => toggle();
  $('prev').onclick = () => seek(t - 1 / TL.fps);
  $('next').onclick = () => seek(t + 1 / TL.fps);
  $('seek').oninput = e => seek(TL.duration * e.target.value / 1000);
  $('subs').onclick = e => { EP.OPTS.subs = !EP.OPTS.subs; e.target.classList.toggle('on', EP.OPTS.subs); draw(); };
  window.addEventListener('keydown', e => {
    if (e.key === ' ') { e.preventDefault(); toggle(); }
    else if (e.key === 'ArrowRight') seek(t + 1); else if (e.key === 'ArrowLeft') seek(t - 1);
    else if (e.key === '.') seek(t + 1 / TL.fps); else if (e.key === ',') seek(t - 1 / TL.fps);
    else if (/^[0-9]$/.test(e.key)) { const sc = TL.scenes.find(s => s.id === '0' + e.key); if (sc) seek(sc.start + 0.001); }
  });
  window.__ready.then(draw);
})();
