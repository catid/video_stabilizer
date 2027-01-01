const el = id => document.getElementById(id);
const original = el('original').getContext('2d', { alpha: false });
const stabilized = el('stabilized').getContext('2d', { alpha: false });
const worker = new Worker(new URL('./vstab_worker.mjs', import.meta.url), { type: 'module' });
let source, workerError, sequence = 0;
const requests = new Map();

function request(data, transfer = []) {
  return new Promise((resolve, reject) => {
    if (workerError) return reject(workerError);
    const id = ++sequence;
    requests.set(id, { resolve, reject });
    worker.postMessage({ ...data, id }, transfer);
  });
}
worker.onmessage = ({ data }) => {
  const call = requests.get(data.id);
  requests.delete(data.id);
  if (data.error) call.reject(Error(data.error));
  else call.resolve(data);
};
worker.onerror = () => {
  workerError = Error('Could not start the stabilization worker.');
  for (const call of requests.values()) call.reject(workerError);
  requests.clear();
};

function message(text = '') {
  el('message').textContent = text;
  el('message').hidden = !text;
}
function pressed(id, value) {
  el(id).setAttribute('aria-pressed', value);
}
function fill(slider) {
  const ratio = (slider.valueAsNumber - +slider.min) / (+slider.max - +slider.min);
  slider.style.setProperty('--fill', ratio * 100 + '%');
}
function clock(time) {
  return Math.floor(time / 60) + ':' + String(Math.floor(time % 60)).padStart(2, '0');
}

const trace = [];
function plot(axis) {
  const canvas = el(axis);
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  const raw = 't' + axis, smooth = 's' + axis;
  const range = Math.max(8, ...trace.map(m => Math.max(Math.abs(m[raw]), Math.abs(m[smooth]))));
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#262d35';
  for (let i = 0; i <= 12; ++i) ctx.fillRect(Math.floor(i * w / 12), 0, 1, h);
  for (let i = 0; i <= 4; ++i) ctx.fillRect(0, Math.floor(i * h / 4), w, 1);
  ctx.lineWidth = 1.6 * devicePixelRatio;
  ctx.lineJoin = 'round';
  for (const key of [raw, smooth]) {
    ctx.strokeStyle = key === raw ? '#ffac76' : '#71efbe';
    ctx.beginPath();
    for (let i = 0; i < trace.length; ++i) {
      ctx.lineTo(w * (1 - (trace.length - i - 1) / 119), h * (.5 - .47 * trace[i][key] / range));
    }
    ctx.stroke();
  }
}
const resize = new ResizeObserver(entries => {
  for (const { target, contentRect } of entries) {
    target.width = Math.round(contentRect.width * devicePixelRatio);
    target.height = Math.round(contentRect.height * devicePixelRatio);
    plot(target.id);
  }
});
for (const axis of ['x', 'y']) resize.observe(el(axis));

const ICON_DOWNLOAD = 'M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4M12 3v13m-5-5 5 5 5-5';
const ICON_RECORD = 'M12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10z';
const ICON_STOP = 'M7 7h10v10H7z';
const ICON_CHECK = 'M5 12.5 9.5 17 19 7.5';
const EXPORT_LOCK_IDS = ['mode', 'crop', 'timeline', 'half', 'full', 'back', 'next', 'play', 'replay'];
const canRecord = typeof window.MediaRecorder === 'function' &&
  typeof stabilized.canvas.captureStream === 'function';
if (!canRecord) el('download').hidden = true;
let recording = null, savedTimer = null;

function pickRecorderMime() {
  const types = [
    'video/mp4;codecs=avc1.42E01E',
    'video/mp4',
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
    ''
  ];
  for (const mime of types) {
    if (!mime || !MediaRecorder.isTypeSupported || MediaRecorder.isTypeSupported(mime)) {
      return { mime, ext: mime.startsWith('video/mp4') ? 'mp4' : 'webm' };
    }
  }
  return { mime: '', ext: 'webm' };
}

function clearSavedTimer() {
  if (savedTimer) {
    clearTimeout(savedTimer);
    savedTimer = null;
  }
}

function setDownloadUI(icon, label, active = false, title = label) {
  clearSavedTimer();
  const btn = el('download');
  el('downloadIcon').setAttribute('d', icon);
  el('downloadLabel').textContent = label;
  btn.classList.toggle('recording', active);
  btn.setAttribute('aria-pressed', active);
  btn.title = title;
}

function resetDownloadUI(camera = source?.camera) {
  setDownloadUI(
    camera ? ICON_RECORD : ICON_DOWNLOAD,
    camera ? 'Record' : 'Download',
    false,
    camera ? 'Record stabilized camera video' : 'Download stabilized video'
  );
}

function setExportLock(locked, current = source) {
  const ids = current?.camera ? ['mode', 'crop'] : EXPORT_LOCK_IDS;
  for (const id of ids) {
    if (locked) {
      el(id).disabled = true;
    } else if (current && current === source && current.session) {
      el(id).disabled = id === 'timeline' ? !Number.isFinite(current.video.duration) : false;
    }
  }
}

function cleanupRecording(rec) {
  rec.canceled = true;
  if (rec.timer) {
    clearInterval(rec.timer);
    rec.timer = null;
  }
  if (rec.recorder) {
    const prevStop = rec.recorder.onstop;
    rec.recorder.ondataavailable = null;
    rec.recorder.onstop = null;
    rec.recorder.onerror = null;
    if (rec.recorder.state !== 'inactive') {
      try { rec.recorder.stop(); } catch {}
    }
    prevStop?.();
  }
  rec.stream?.getTracks().forEach(track => track.stop());
  rec.stream = null;
  rec.recorder = null;
  rec.chunks.length = 0;
}

function abortRecording(restoreControls = false) {
  const rec = recording;
  if (!rec) return;
  recording = null;
  cleanupRecording(rec);
  const current = rec.source;
  if (restoreControls && current && current === source) {
    if (rec.mode === 'export' && !current.camera) current.video.playbackRate = rec.priorRate;
    setExportLock(false, current);
    el('download').disabled = !canRecord || !current.session;
    resetDownloadUI(current.camera);
  }
}

function beginMediaRecorder(rec) {
  if (rec.started || rec.canceled) return;
  const fps = rec.mode === 'camera'
    ? 30
    : Math.max(1, Math.min(120, Math.round(1 / rec.session.interval) || 30));
  const stream = stabilized.canvas.captureStream(fps);
  const { mime, ext } = pickRecorderMime();
  let recorder;
  try {
    recorder = new MediaRecorder(stream, mime
      ? { mimeType: mime, videoBitsPerSecond: 6_000_000 }
      : { videoBitsPerSecond: 6_000_000 });
  } catch {
    recorder = new MediaRecorder(stream);
  }
  const actual = recorder.mimeType || mime;
  rec.fps = fps;
  rec.stream = stream;
  rec.recorder = recorder;
  rec.mime = actual || 'video/webm';
  rec.ext = actual.includes('mp4') ? 'mp4' : (actual ? 'webm' : ext);
  rec.started = true;
  rec.startedAt = performance.now();
  recorder.ondataavailable = event => {
    if (!rec.canceled && event.data && event.data.size > 0) rec.chunks.push(event.data);
  };
  recorder.onerror = () => {
    if (recording !== rec) return;
    abortRecording(true);
    message('Could not record stabilized video in this browser.');
  };
  recorder.start(250);
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.hidden = true;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

async function finalizeRecording(rec) {
  if (recording !== rec || rec.canceled || rec.stopping) return;
  rec.stopping = true;
  if (rec.timer) {
    clearInterval(rec.timer);
    rec.timer = null;
  }
  el('download').disabled = true;
  try {
    if (rec.recorder && rec.recorder.state !== 'inactive') {
      await new Promise(resolve => {
        rec.recorder.onstop = resolve;
        rec.recorder.onerror = resolve;
        rec.recorder.stop();
      });
    }
  } finally {
    rec.stream?.getTracks().forEach(track => track.stop());
    rec.stream = null;
  }
  if (rec.canceled || recording !== rec) return;
  recording = null;
  const blob = new Blob(rec.chunks, { type: rec.mime || 'video/webm' });
  rec.chunks.length = 0;
  const current = rec.source;
  if (current && current === source) {
    if (rec.mode === 'export' && !current.camera) current.video.playbackRate = rec.priorRate;
    setExportLock(false, current);
    el('download').disabled = !canRecord || !current.session;
  }
  if (blob.size > 0) {
    triggerDownload(blob, `${rec.stem}_stabilized.${rec.ext}`);
    const camera = source?.camera;
    setDownloadUI(ICON_CHECK, 'Saved', false, 'Stabilized video downloaded');
    savedTimer = setTimeout(() => {
      if (!recording) resetDownloadUI(source?.camera ?? camera);
    }, 1800);
  } else {
    resetDownloadUI(source?.camera);
  }
}

function draw(session, index, live = false) {
  const frame = session.frames[index];
  if (!frame) return;
  const { width, height, crop } = session.options;
  const w = width - 2 * crop, h = height - 2 * crop;
  if (original.canvas.width !== w || original.canvas.height !== h) {
    for (const ctx of [original, stabilized]) {
      ctx.canvas.width = w;
      ctx.canvas.height = h;
    }
  }
  if (recording && !recording.started && !recording.canceled && recording.session === session) {
    try {
      beginMediaRecorder(recording);
    } catch {
      abortRecording(true);
      message('Could not start video recording in this browser.');
    }
  }
  // Show precisely the same field of view on both sides of the wipe.
  original.putImageData(new ImageData(frame.pixels, width, height), -crop, -crop);
  stabilized.putImageData(new ImageData(frame.output, w, h), 0, 0);
  if (recording && recording.started && !recording.stopping && !recording.canceled && recording.session === session) {
    recording.frames++;
    if (recording.mode === 'export') {
      const duration = session.video.duration;
      const progress = Number.isFinite(duration) && duration > 0
        ? Math.min(99, Math.max(0, Math.round((frame.time / duration) * 100))) + '%'
        : clock(frame.time);
      setDownloadUI(ICON_STOP, `Exporting ${progress} · Cancel`, true);
    }
  }
  session.index = index;
  el('waiting').hidden = true;
  el('size').textContent = width + '×' + height;
  el('size').title = 'Output ' + w + '×' + h;
  if (!session.camera) {
    const hundredths = Math.floor(frame.time * 100) % 100;
    el('elapsed').textContent = clock(frame.time) + '.' + String(hundredths).padStart(2, '0');
    el('timeline').value = frame.time;
    fill(el('timeline'));
  }
  const now = performance.now();
  if (live) {
    session.times.push(now);
    if (session.times.length > 30) session.times.shift();
    const duration = now - session.times[0];
    if (duration > 0) el('fps').value = (1000 * (session.times.length - 1) / duration).toFixed(1);
  }
  session.ms = session.ms ? .9 * session.ms + .1 * frame.ms : frame.ms;
  el('time').value = session.ms.toFixed(2);
  if (trace.at(-1) !== frame.motion) trace.push(frame.motion);
  if (trace.length > 120) trace.shift();
  for (const axis of ['x', 'y']) {
    el('d' + axis).value = 'Correction ' + frame.motion['corr_t' + axis].toFixed(1) + ' px';
    plot(axis);
  }
}

// A small history gives instant backward steps and a steady supply of
// transferable buffers. The worker separately retains the lookahead inputs.
class Session {
  constructor(video, camera) {
    this.video = video;
    this.camera = camera;
    // Reserve room for the largest border even on thumbnail-sized inputs.
    const minimum = 98 / Math.min(video.videoWidth, video.videoHeight);
    const scale = Math.min(Math.max(1, minimum), 854 / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.max(98, (Math.round(video.videoWidth * scale) & ~1) || 98);
    const height = Math.max(98, (Math.round(video.videoHeight * scale) & ~1) || 98);
    const slider = el('crop');
    slider.max = Math.max(16, Math.min(48, Math.floor((Math.min(width, height) - 1) / 2)));
    const crop = slider.valueAsNumber;
    el('pixels').value = crop + ' px';
    fill(slider);
    this.options = { width, height, crop, robust: +el('mode').value };
    this.direct = !!window.VideoFrame && width === video.videoWidth && height === video.videoHeight;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    this.ctx = canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    this.frames = [];
    this.times = [];
    this.index = -1;
    this.last = -1;
    this.interval = source.interval;
    this.ready = request({ options: this.options });
    this.busy = false;
    trace.length = 0;
  }

  async read() {
    const { width, height } = this.options;
    if (this.direct) {
      let frame;
      try {
        frame = new VideoFrame(this.video);
        // copyTo does not apply display rotation or anamorphic scaling.
        if (!frame.rotation && !frame.flip && frame.visibleRect.width === width &&
            frame.visibleRect.height === height) {
          const pixels = this.recycle?.pixels ?? new Uint8ClampedArray(width * height * 4);
          const planes = await frame.copyTo(pixels, { format: 'RGBA' });
          if (planes.length === 1 && planes[0].offset === 0 && planes[0].stride === width * 4) return pixels;
        }
      } catch {
        // Some decoders expose VideoFrame but cannot convert to packed RGBA.
      } finally {
        frame?.close();
      }
      this.direct = false;
    }
    this.ctx.drawImage(this.video, 0, 0, width, height);
    return this.ctx.getImageData(0, 0, width, height).data;
  }

  async push(time) {
    const pixels = time === undefined ? null : await this.read();
    if (source?.session !== this) return;
    if (pixels) this.last = time;
    else this.draining = true;
    const spare = this.recycle?.output;
    this.recycle = null;
    const frame = await request({ pixels, spare, time },
      [pixels, spare].filter(Boolean).map(view => view.buffer));
    if (source?.session !== this || !frame.output) return;
    if (this.frames.length >= 8) {
      this.recycle = this.frames.shift();
      this.index--;
    }
    this.frames.push(frame);
    return frame;
  }
}

function playback(playing) {
  source.playing = playing;
  const label = playing ? 'Pause' : 'Play';
  el('play').ariaLabel = el('play').title = label;
  el('playIcon').setAttribute('d', playing ? 'M6 4h4v16H6zm8 0h4v16h-4z' : 'M6 3v18l15-9z');
  if (!playing) source.video.pause();
  if (source.session) source.session.times.length = 0;
}

function fail(current, error) {
  if (current !== source) return;
  abortRecording(true);
  el('download').disabled = true;
  playback(false);
  current.video.srcObject?.getTracks().forEach(track => track.stop());
  el('waiting').hidden = true;
  message(error.message);
}

async function play(current) {
  if (source !== current) return;
  playback(true);
  try {
    await current.video.play();
  } catch (error) {
    if (source !== current || !current.playing || error.name === 'AbortError') return;
    if (error.name !== 'NotAllowedError') throw error;
    playback(false);
    el('waiting').textContent = 'Press play to start';
  }
}

// Capture once per decoded frame. Slow devices skip input instead of
// building a queue of stale camera frames on the main thread.
function schedule(current) {
  const { video } = current;
  const tick = async (_, info) => {
    if (source !== current) return;
    schedule(current);
    const s = current.session;
    if (!s || s.busy || s.draining || current.queued || !current.playing || video.readyState < 2 || video.seeking) return;
    const time = info?.mediaTime ?? video.currentTime;
    if (time <= s.last || (!info && time - s.last < s.interval * .8)) return;
    if (current.kind === 'file' && info && s.last >= 0) {
      const dt = time - s.last;
      if (dt > .005 && dt < .15) {
        current.deltas.push(dt);
        if (current.deltas.length > 30) current.deltas.shift();
        const sorted = current.deltas.slice().sort((a, b) => a - b);
        current.interval = s.interval = sorted[Math.floor(sorted.length / 2)];
      }
    }
    s.busy = true;
    try {
      const result = await s.push(time);
      if (result && current.playing) draw(s, s.frames.length - 1, true);
    } catch (error) {
      if (source?.session === s) fail(current, error);
    } finally {
      s.busy = false;
    }
  };
  if (video.requestVideoFrameCallback) current.callback = video.requestVideoFrameCallback(tick);
  else current.animation = requestAnimationFrame(tick);
}

async function finish(current) {
  if (current !== source || !current.video.ended) return;
  const s = current.session;
  while (source?.session === s && current.playing) {
    if (!s.busy && !current.queued) {
      s.busy = true;
      let frame;
      try {
        frame = await s.push();
      } finally {
        s.busy = false;
      }
      if (source?.session !== s || !current.playing) return;
      if (!frame) break;
      draw(s, s.frames.length - 1, true);
    }
    await new Promise(resolve => setTimeout(resolve, 1000 * s.interval / current.video.playbackRate));
  }
  if (recording?.mode === 'export' && recording.session === s) {
    await finalizeRecording(recording);
  }
  if (source?.session === s && current.playing) await restart(current);
}

function disconnect() {
  abortRecording();
  clearSavedTimer();
  if (!source) return;
  const { video, url, callback, animation } = source;
  source = null;
  if (callback != null) video.cancelVideoFrameCallback(callback);
  if (animation != null) cancelAnimationFrame(animation);
  video.pause();
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  if (url) URL.revokeObjectURL(url);
}

async function connect(kind, file, device) {
  if (kind === 'camera' && (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia)) {
    message('Camera access needs HTTPS or localhost in a supported browser. You can still open a video here.');
    return;
  }
  disconnect();
  const camera = kind === 'camera';
  const rawName = camera ? 'camera' : (file?.name || 'sample_shaky');
  const stem = rawName.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/^_+|_+$/g, '') || 'video';
  const video = document.createElement('video');
  video.playsInline = video.muted = true;
  const current = source = { video, kind, camera, stem, interval: 1 / 30, deltas: [] };
  for (const id of ['sample', 'open', 'camera']) pressed(id, id === (file ? 'open' : kind));
  el('transport').hidden = camera;
  el('live').hidden = !camera;
  el('devices').hidden = true;
  resetDownloadUI(camera);
  el('download').disabled = true;
  resume = undefined;
  const controls = document.querySelectorAll('#transport button, #timeline, #mode, #crop');
  controls.forEach(control => { control.disabled = true; });
  original.clearRect(0, 0, original.canvas.width, original.canvas.height);
  stabilized.clearRect(0, 0, stabilized.canvas.width, stabilized.canvas.height);
  el('waiting').textContent = camera ? 'Waiting for camera…' : 'Loading video…';
  el('waiting').hidden = false;
  el('source').textContent = file?.name ?? 'Drop a video anywhere · MP4, WebM, MOV';
  el('credits').hidden = kind !== 'sample';
  for (const id of ['time', 'fps', 'size']) el(id).textContent = '—';
  message();
  try {
    if (camera) {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: {
        width: { ideal: 640 }, height: { ideal: 360 }, frameRate: { ideal: 30 },
        ...(device ? { deviceId: { exact: device } } : { facingMode: { ideal: 'environment' } })
      } });
      if (source !== current) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      video.srcObject = stream;
      const [track] = stream.getVideoTracks();
      track.onended = () => fail(current, Error('Camera disconnected. Select a camera to reconnect.'));
      const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
      if (source !== current) return;
      const cameras = devices.filter(item => item.kind === 'videoinput');
      el('devices').replaceChildren(...cameras.map((item, i) =>
        new Option(item.label || 'Camera ' + (i + 1), item.deviceId)));
      el('devices').value = track.getSettings().deviceId;
      el('devices').hidden = !cameras.length;
    } else {
      // A static host limited to text assets can supply the same clip as base64.
      if (!file && document.body.dataset.sampleText) {
        const response = await fetch(document.body.dataset.sampleText);
        if (!response.ok) throw Error('Could not load the sample clip.');
        const bytes = atob(await response.text());
        if (source !== current) return;
        file = new Blob([Uint8Array.from(bytes, c => c.charCodeAt(0))], { type: 'video/mp4' });
      }
      video.src = file ? (current.url = URL.createObjectURL(file)) : './sample_shaky.mp4';
      video.playbackRate = el('half').getAttribute('aria-pressed') === 'true' ? .5 : 1;
    }
    const decodeError = () => fail(current, Error('This video could not be decoded. Try a browser-supported MP4, WebM or MOV file.'));
    video.onerror = decodeError;
    video.onended = () => finish(current).catch(error => fail(current, error));
    if (video.readyState < 1) await new Promise(resolve => { video.onloadedmetadata = resolve; });
    if (source !== current) return;
    if (!video.videoWidth || !video.videoHeight) throw Error('Choose a file containing a video track.');
    const s = current.session = new Session(video, camera);
    await s.ready;
    if (source?.session !== s) return;
    controls.forEach(control => { control.disabled = false; });
    el('download').disabled = !canRecord;
    if (!camera) {
      // Some local recordings only acquire a finite duration after decoding.
      video.ondurationchange = () => {
        if (source !== current) return;
        const known = Number.isFinite(video.duration);
        el('duration').textContent = known ? clock(video.duration) : '–:––';
        el('timeline').disabled = !known || recording?.mode === 'export';
        el('timeline').max = known ? video.duration : 1;
      };
      video.ondurationchange();
    } else {
      video.onresize = () => {
        if (source === current && video.videoWidth && video.videoHeight) configure(true);
      };
    }
    current.queued = 0;
    schedule(current);
    await play(current);
  } catch (error) {
    fail(current, error);
  }
}

function seek(video, time) {
  return new Promise((resolve, reject) => {
    if (video.readyState >= 2 && video.currentTime === time && !video.seeking) return resolve();
    video.onseeked = resolve;
    video.onemptied = () => reject(Error('Video closed.'));
    video.currentTime = time;
  });
}

async function restart(current, time = 0) {
  const { video, camera } = current;
  playback(false);
  const s = current.session = new Session(video, camera);
  await Promise.all([s.ready, camera ? null : seek(video, time)]);
  if (source?.session === s) await play(current);
}

// When a seek leaves the history, refill around the target, including future
// frames. Seeking just inside an interval avoids rounding onto its predecessor.
async function preview(current, time) {
  const { video, interval } = current;
  const s = current.session = new Session(video, false);
  await s.ready;
  const target = Math.min(Math.round(time / interval), Math.ceil(video.duration / interval) - 1);
  for (let i = Math.max(0, target - 5); source?.session === s; i++) {
    const t = i * interval;
    let frame;
    if (t < video.duration) {
      await seek(video, Math.min(video.duration - .0001, t + interval * .2));
      if (source?.session !== s) return;
      frame = await s.push(t);
    } else {
      frame = await s.push();
      if (!frame) return;
    }
    if (frame && frame.time >= target * interval) {
      draw(s, s.frames.length - 1);
      return;
    }
  }
}

async function step(current, direction) {
  playback(false);
  const s = current.session;
  const old = s.frames[s.index];
  if (!old) return preview(current, 0);
  if (s.frames[s.index + direction]) return draw(s, s.index + direction);
  if (direction < 0) return preview(current, Math.max(0, old.time - s.interval));
  const next = s.last + s.interval;
  if (next < current.video.duration - .0001) {
    await seek(current.video, Math.min(next + s.interval * .2, current.video.duration - .0001));
    if (source?.session !== s) return;
    await s.push(next);
  } else {
    await s.push();
  }
  if (source?.session === s) draw(s, s.frames.length - 1);
}

// Serialize commands that seek the decoder. A new source invalidates every
// pending callback before releasing its camera, video element or object URL.
function command(action) {
  const current = source;
  if (current?.queued == null) return;
  current.queued++;
  current.commands = (current.commands || Promise.resolve()).then(async () => {
    while (source === current && current.session.busy) await new Promise(requestAnimationFrame);
    if (source === current) await action(current);
  }).catch(error => fail(current, error)).finally(() => current.queued--);
}

el('play').onclick = () => {
  if (recording?.mode === 'export') return;
  command(current => {
    if (current.playing) return playback(false);
    const s = current.session;
    if (s.draining || s.index < s.frames.length - 1 || current.video.ended) {
      const time = s.frames[s.index]?.time ?? 0;
      return restart(current, time + s.interval >= current.video.duration - .0001 ? 0 : time);
    }
    return play(current);
  });
};
el('replay').onclick = () => {
  if (recording?.mode === 'export') return;
  command(current => restart(current));
};
el('back').onclick = () => {
  if (recording?.mode === 'export') return;
  command(current => step(current, -1));
};
el('next').onclick = () => {
  if (recording?.mode === 'export') return;
  command(current => step(current, 1));
};
for (const id of ['half', 'full']) {
  el(id).onclick = () => {
    if (recording?.mode === 'export') return;
    pressed('half', id === 'half');
    pressed('full', id === 'full');
    if (source && !source.camera) source.video.playbackRate = id === 'half' ? .5 : 1;
  };
}
let resume;
el('timeline').oninput = event => {
  if (source?.queued == null || recording?.mode === 'export') return;
  resume ??= source.playing;
  playback(false);
  el('elapsed').textContent = clock(event.target.valueAsNumber);
  fill(event.target);
};
el('timeline').onchange = event => {
  if (recording?.mode === 'export') return;
  const time = event.target.valueAsNumber;
  const playing = resume;
  resume = undefined;
  command(current => playing ? restart(current, time) : preview(current, time));
};
function configure(fromResize = false) {
  if (recording && !fromResize) return;
  command(async current => {
    if (recording?.source === current) {
      if (recording.started && recording.frames > 0) await finalizeRecording(recording);
      else abortRecording(true);
    }
    const s = current.session;
    const time = s.frames[s.index]?.time ?? 0;
    return current.playing || current.camera ? restart(current, time) : preview(current, time);
  });
}
el('mode').onchange = () => configure();
el('crop').oninput = event => {
  if (recording) return;
  el('pixels').value = event.target.value + ' px';
  fill(event.target);
};
el('crop').onchange = () => configure();
el('download').onclick = () => {
  if (!canRecord || !source?.session) return;
  const current = source;
  if (current.camera) {
    if (recording?.mode === 'camera') {
      if (!recording.stopping) {
        finalizeRecording(recording).catch(error => fail(current, error));
      }
      return;
    }
    abortRecording(true);
    const s = current.session;
    const rec = recording = {
      mode: 'camera',
      source: current,
      session: s,
      stem: current.stem,
      priorRate: 1,
      fps: 30,
      stream: null,
      recorder: null,
      mime: '',
      ext: 'webm',
      chunks: [],
      frames: 0,
      started: false,
      stopping: false,
      canceled: false,
      startedAt: performance.now(),
      timer: null
    };
    setExportLock(true, current);
    if (s.index >= 0) {
      try {
        beginMediaRecorder(rec);
      } catch {
        abortRecording(true);
        message('Could not start camera recording in this browser.');
        return;
      }
    }
    setDownloadUI(ICON_STOP, 'Stop & save 0:00', true);
    rec.timer = setInterval(() => {
      if (recording !== rec || rec.stopping || rec.canceled) return;
      const elapsed = rec.started ? Math.max(0, (performance.now() - rec.startedAt) / 1000) : 0;
      setDownloadUI(ICON_STOP, `Stop & save ${clock(elapsed)}`, true);
    }, 250);
    return;
  }
  if (recording) {
    abortRecording(true);
    if (source === current && !current.camera && (!current.playing || current.session?.draining || current.video.ended)) {
      command(c => c.session?.draining || c.video.ended ? restart(c) : play(c));
    }
    return;
  }
  const priorRate = el('half').getAttribute('aria-pressed') === 'true' ? .5 : 1;
  const rec = recording = {
    mode: 'export',
    source: current,
    session: null,
    stem: current.stem,
    priorRate,
    fps: 30,
    stream: null,
    recorder: null,
    mime: '',
    ext: 'webm',
    chunks: [],
    frames: 0,
    started: false,
    stopping: false,
    canceled: false,
    startedAt: 0,
    timer: null
  };
  setExportLock(true, current);
  const initialProgress = Number.isFinite(current.video.duration) && current.video.duration > 0 ? '0%' : '0:00';
  setDownloadUI(ICON_STOP, `Exporting ${initialProgress} · Cancel`, true);
  command(async c => {
    if (recording !== rec || rec.canceled) return;
    playback(false);
    c.video.playbackRate = 1;
    const s = rec.session = c.session = new Session(c.video, false);
    await Promise.all([s.ready, seek(c.video, 0)]);
    if (source?.session !== s || recording !== rec || rec.canceled) return;
    await play(c);
  });
};
for (const id of ['pair', 'split']) {
  el(id).onclick = () => {
    pressed('pair', id === 'pair');
    pressed('split', id === 'split');
    el('stage').classList.toggle('split', id === 'split');
    el('wipe').hidden = id === 'pair';
  };
}
el('wipe').oninput = event => el('stage').style.setProperty('--wipe', event.target.value + '%');

el('sample').onclick = el('stop').onclick = () => connect('sample');
el('camera').onclick = () => connect('camera');
el('devices').onchange = event => connect('camera', null, event.target.value);
el('open').onclick = () => el('file').click();
el('file').onchange = event => {
  const [file] = event.target.files;
  if (file) connect('file', file);
  event.target.value = '';
};
window.ondragover = event => {
  event.preventDefault();
  if (event.dataTransfer.types.includes('Files')) el('drop').hidden = false;
};
window.ondragleave = event => {
  if (!event.relatedTarget) el('drop').hidden = true;
};
window.ondrop = event => {
  event.preventDefault();
  el('drop').hidden = true;
  const [file] = event.dataTransfer.files;
  if (file) connect('file', file);
};
window.onpagehide = disconnect;
window.onpageshow = event => { if (event.persisted) connect('sample'); };
connect('sample');
