// Run with Node 22+, OpenSSL and a Chromium build with H.264 decoding:
// CHROME=/path/to/chrome node web/test_browser.mjs
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer as http } from 'node:http';
import { createServer as https } from 'node:https';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const read = name => readFileSync(new URL(name, import.meta.url));
const bytes = read('vstab.wasm');
assert(bytes.length <= 160 * 1024);
const module = new WebAssembly.Module(bytes);
assert.deepEqual(WebAssembly.Module.imports(module), []);
assert.equal(new WebAssembly.Instance(module).exports.testCore(), 0);
assert.match(read('index.html').toString(), /Content-Security-Policy" content="default-src 'self'; script-src 'self' 'wasm-unsafe-eval'/);
const core = new WebAssembly.Instance(module).exports;
for (const crop of [32, 16, 48]) {
  const ptr = core.setupRGBA(320, 180, 1, crop);
  assert(ptr);
  let buffer;
  for (let n = 0; n < 96; n++) {
    const rgba = new Uint8Array(core.memory.buffer, ptr, 320 * 180 * 4);
    for (let i = 0; i < rgba.length; ++i) rgba[i] = ((i + n * 4) * 113) ^ (i >> 8);
    assert.equal(!!core.step(0), n >= 10);
    if (n === 15) buffer = core.memory.buffer;
    if (n >= 16) assert.equal(core.memory.buffer, buffer);
  }
  for (let i = 0; i < 10; i++) assert(core.step(1));
  assert.equal(core.step(1), 0);
  assert.equal(core.memory.buffer, buffer);
}
const sample = read('sample_shaky.mp4');
assert(sample.length <= 1800000 && sample.indexOf('moov') >= 0 && sample.indexOf('moov') < sample.indexOf('mdat'));
console.log({ wasm: bytes.length, imports: 0, testCore: 0, sample: sample.length });

const temp = mkdtempSync(join(tmpdir(), 'vstab-'));
const types = { 'index.html': 'text/html', 'style.css': 'text/css', 'favicon.svg': 'image/svg+xml',
  'app.mjs': 'text/javascript', 'vstab_worker.mjs': 'text/javascript',
  'vstab.wasm': 'application/wasm', 'sample_shaky.mp4': 'video/mp4' };
const errors = [];
function serve(req, res) {
  const name = req.url.replace(/^\/vstab\//, '') || 'index.html';
  if (req.socket.encrypted && name === 'sample.txt') {
    res.writeHead(200, { 'Content-Type': 'text/plain' }).end(sample.toString('base64'));
    return;
  }
  if (!Object.hasOwn(types, name) || req.method !== 'GET') {
    errors.push(req.method + ' ' + req.url);
    res.writeHead(404).end();
    return;
  }
  res.setHeader('Content-Security-Policy', "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'self'; img-src 'self' blob:; media-src 'self' blob:; connect-src 'self'");
  res.setHeader('Content-Type', types[name]);
  if (req.socket.encrypted && name === 'index.html') {
    res.end(read(name).toString().replace('<body>', '<body data-sample-text="./sample.txt">'));
  } else if (name === 'vstab.wasm') {
    // Give the startup race test a chance to switch streams during loading.
    setTimeout(() => res.end(bytes), 180);
  } else res.end(read(name));
}

// Chrome DevTools Protocol over private pipes, with no debug listener.
function browser() {
  const chrome = spawn(process.env.CHROME || 'chromium', [
    '--headless', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
    '--disable-background-networking', '--disable-dev-shm-usage', '--remote-debugging-pipe',
    '--user-data-dir=' + join(temp, 'profile'), '--ignore-certificate-errors',
    '--no-proxy-server', '--host-resolver-rules=MAP vstab.test 127.0.0.1',
    '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', 'about:blank'
  ], { stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'] });
  const pending = new Map();
  for (const pipe of chrome.stdio.slice(3)) pipe.on('error', () => {
    // A launch failure closes both pipes. Report Chrome's diagnostic on exit.
  });
  let seq = 0, buffer = '', diagnostics = '';
  chrome.stderr.on('data', chunk => { diagnostics += chunk; });
  chrome.once('error', error => {
    for (const p of pending.values()) p.reject(error);
  });
  chrome.once('exit', () => {
    for (const p of pending.values()) p.reject(Error('Chromium exited. ' + diagnostics));
  });
  chrome.stdio[4].setEncoding('utf8').on('data', chunk => {
    const messages = (buffer + chunk).split('\0');
    buffer = messages.pop();
    for (const msg of messages) {
      const { id, method, params, result, error } = JSON.parse(msg);
      if (id) {
        const call = pending.get(id);
        pending.delete(id);
        if (error) call.reject(Error(error.message));
        else call.resolve(result);
      }
      if (method === 'Runtime.exceptionThrown' ||
          (method === 'Runtime.consoleAPICalled' && params.type === 'error') ||
          (method === 'Log.entryAdded' && params.entry.level === 'error')) errors.push(params);
    }
  });
  const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const id = ++seq;
    pending.set(id, { resolve, reject });
    chrome.stdio[3].write(JSON.stringify({ method, params, sessionId, id }) + '\0');
  });
  return { chrome, send };
}

const observe = () => {
  window.framesSeen = 0;
  window.invalid = 0;
  window.firstAligned = false;
  window.started = 0;
  window.track = null;
  window.Worker = class extends Worker {
    postMessage(message, transfer) {
      if (message.options) {
        window.settings = message.options;
        window.started++;
      }
      super.postMessage(message, transfer);
    }
    constructor(...args) {
      super(...args);
      this.addEventListener('message', ({ data }) => {
        if (!data.output) return;
        if (window.framesSeen++ === 0) {
          const { width, height, crop } = window.settings;
          const row = (width - 2 * crop) * 4;
          window.firstAligned = true;
          for (let y = 0; y < height - 2 * crop; ++y) {
            const offset = ((y + crop) * width + crop) * 4;
            const input = data.pixels.subarray(offset, offset + row);
            if (!input.every((byte, i) => data.output[y * row + i] === byte)) window.firstAligned = false;
          }
        }
        if (!Object.values(data.motion).every(Number.isFinite) || !Number.isFinite(data.ms)) window.invalid++;
        window.frameTime = data.time;
      });
    }
  };
  if (navigator.mediaDevices) {
    const media = navigator.mediaDevices;
    const get = media.getUserMedia.bind(media);
    media.getUserMedia = async options => {
      const stream = await get(options);
      window.track = stream.getVideoTracks()[0];
      return stream;
    };
  }
  window.byId = id => document.getElementById(id);
  window.click = id => byId(id).click();
  window.checksum = id => {
    const canvas = byId(id);
    const { width, height } = canvas;
    const pixels = new Uint32Array(canvas.getContext('2d').getImageData(0, 0, width, height).data.buffer);
    if (pixels.every(pixel => pixel === pixels[0])) return null;
    return pixels.reduce((sum, pixel) => Math.imul(sum ^ pixel, 16777619), 2166136261);
  };
};

async function exercise(send, url, secure) {
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  const call = (method, params) => send(method, params, sessionId);
  for (const api of ['Page', 'Runtime', 'Log']) await call(api + '.enable');
  const run = async expression => {
    const reply = await call('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (reply.exceptionDetails) throw Error(reply.exceptionDetails.exception.description);
    return reply.result.value;
  };
  const until = async test => {
    for (let i = 0; i < 200; ++i) {
      await delay(50);
      if (await run(test)) return;
      if (errors.length) break;
    }
    throw Error('Timed out on ' + test + ' ' + JSON.stringify(errors) + ' ' + await run('document.body.innerText'));
  };
  await call('Page.addScriptToEvaluateOnNewDocument', { source: '(' + observe + ')()' });
  await call('Emulation.setDeviceMetricsOverride', { width: 1360, height: 920, deviceScaleFactor: 1, mobile: false });
  await call('Page.navigate', { url });
  if (!secure) {
    await until('window.started > 0');
    await run("click('sample'); click('next')");
    await until('window.started > 1');
  }
  await until('window.framesSeen >= 30 && +byId("fps").value > 0');
  assert(await run('firstAligned'));
  assert.equal(await run('isSecureContext'), secure);
  const stats = await run(`({framesSeen, invalid, fps: +byId('fps').value, ms: +byId('time').value,
    size: byId('size').textContent, raw: checksum('original'), stable: checksum('stabilized')})`);
  console.log(url, stats);
  assert(stats.raw && stats.stable && stats.raw !== stats.stable);
  assert(stats.fps > 0 && stats.ms > 0 && stats.invalid === 0 && stats.size === '854×480');
  if (process.env.SNAPSHOT) {
    const { data } = await call('Page.captureScreenshot');
    writeFileSync(process.env.SNAPSHOT, Buffer.from(data, 'base64'));
  }
  if (secure) {
    await run("click('camera')");
    await until("window.track && byId('size').textContent !== '—' && byId('waiting').hidden");
    const start = await run('framesSeen');
    await until('framesSeen >= ' + (start + 20));
    assert(await run("track.readyState === 'live' && byId('devices').options.length > 0 && checksum('stabilized') !== null"));
    assert.equal(await run("byId('download').textContent.trim()"), 'Record');
    await run("click('download')");
    assert(await run("byId('download').getAttribute('aria-pressed') === 'true' && byId('download').textContent.startsWith('Stop & save') && byId('mode').disabled && byId('crop').disabled"));
    const recStart = await run('framesSeen');
    await until('framesSeen >= ' + (recStart + 12));
    await run("click('download')");
    await until("byId('download').getAttribute('aria-pressed') === 'false' && !byId('mode').disabled && !byId('crop').disabled");
    console.log('Camera', await run("({frames: framesSeen-" + start + ", resolution: byId('size').textContent, fps: +byId('fps').value})"));
    await run("click('stop')");
    await until("track.readyState === 'ended' && byId('size').textContent === '854×480'");
  } else {
    await run("click('play')");
    await until("byId('play').ariaLabel === 'Play'");
    const position = await run("+byId('timeline').value");
    const frame = await run("checksum('stabilized')");
    await delay(180);
    assert.equal(await run("checksum('stabilized')"), frame);
    await run("click('back')");
    await until("+byId('timeline').value < " + position);
    assert.notEqual(await run("checksum('stabilized')"), frame);
    await run("click('next')");
    await until("+byId('timeline').value === " + position);
    assert.equal(await run("checksum('stabilized')"), frame);
    await run("click('next')");
    await until("+byId('timeline').value > " + position);
    await run("click('split'); byId('wipe').value = 37; byId('wipe').dispatchEvent(new Event('input'))");
    assert(await run("getComputedStyle(byId('stabilized')).clipPath.includes('37%')"));
    await run("click('pair'); click('camera')");
    assert(await run("byId('message').textContent.includes('HTTPS') && !track"));
    await run("click('half'); click('replay')");
    await until("byId('play').ariaLabel === 'Pause' && +byId('timeline').value < .6");
    await until("+byId('timeline').value > .75 && +byId('fps').value < 20");
    assert.equal(await run("byId('mode').value"), '1');
    const change = (id, value) => run(`byId('${id}').value = ${value};
      byId('${id}').dispatchEvent(new Event('input')); byId('${id}').dispatchEvent(new Event('change'))`);
    await run("click('full'); click('play')");
    await until("byId('play').ariaLabel === 'Play'");
    await change('mode', 0);
    await until('window.settings.robust === 0');
    await change('crop', 48);
    await until("byId('original').width === 758 && byId('stabilized').height === 384");
    await change('mode', 1);
    await until('window.settings.robust === 1');
    await change('crop', 16);
    await until("byId('stabilized').width === 822 && byId('original').height === 448");
    await change('timeline', 3);
    await until("Math.abs(+byId('timeline').value - 3) < .02 && Math.abs(frameTime - 3) < .02");
    await change('timeline', 5.36);
    await until("frameTime > 5.3 && +byId('timeline').value > 5.3");
    await run("click('play')");
    await until("frameTime < .5 && +byId('timeline').value < .5 && byId('play').ariaLabel === 'Pause'");
    await until("frameTime > .5 && frameTime < 1.5 && +byId('timeline').value > .5");
    await call('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
    await run(`(async () => {
      const blob = await (await fetch('./sample_shaky.mp4')).blob();
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(new File([blob], 'local.mp4', { type: 'video/mp4' }));
      window.dispatchEvent(new DragEvent('drop', { dataTransfer }));
    })()`);
    await until("byId('source').textContent === 'local.mp4' && +byId('timeline').value < 1 && byId('waiting').hidden");
    const count = await run('framesSeen');
    await until('framesSeen > ' + (count + 15));
    assert(await run("document.documentElement.scrollWidth <= innerWidth && checksum('original') !== checksum('stabilized')"));
    assert.equal(await run("byId('download').textContent.trim()"), 'Download');
    await run("click('download')");
    await until("/Exporting [1-9]\\d*%/.test(byId('download').textContent) && byId('play').disabled && byId('crop').disabled");
    assert(await run("document.documentElement.scrollWidth <= innerWidth"));
    await run("click('download')");
    await until("byId('download').textContent.trim() === 'Download' && !byId('play').disabled && !byId('crop').disabled");
    if (process.env.SNAPSHOT) {
      const { data } = await call('Page.captureScreenshot');
      writeFileSync(process.env.SNAPSHOT + '.mobile.png', Buffer.from(data, 'base64'));
    }
    console.log('Pause, step, replay, rates, modes, crops, split, seek, insecure camera notice and local drop passed.');
  }
  assert.equal(await run('invalid'), 0);
  assert.deepEqual(errors, []);
  await send('Target.closeTarget', { targetId });
}

let child, plain, tls;
try {
  execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1',
    '-subj', '/CN=localhost', '-keyout', join(temp, 'key'), '-out', join(temp, 'cert')], { stdio: 'ignore' });
  plain = http(serve);
  tls = https({ key: readFileSync(join(temp, 'key')), cert: readFileSync(join(temp, 'cert')) }, serve);
  for (const server of [plain, tls]) {
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
  }
  const { chrome, send } = browser();
  child = chrome;
  console.log((await send('Browser.getVersion')).product);
  await exercise(send, 'http://vstab.test:' + plain.address().port + '/vstab/', false);
  await exercise(send, 'https://localhost:' + tls.address().port + '/vstab/', true);
  assert.deepEqual(errors, []);
  console.log('Browser checks passed, zero console or page errors.');
} finally {
  if (child?.pid && child.exitCode === null && !child.signalCode) {
    child.kill();
    await once(child, 'exit');
  }
  plain?.close();
  tls?.close();
  rmSync(temp, { recursive: true, force: true, maxRetries: 3 });
}
