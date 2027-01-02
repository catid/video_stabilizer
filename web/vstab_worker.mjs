// One stream per worker. An input buffer stays in the queue until the core
// emits that exact frame, including the first frame with no motion estimate.
let wasm, input, config, previous, loading;
let pending = [];
let rgba, rendered;
const identity = [1, 0, 0, 0];

async function load() {
  const response = await fetch(new URL('./vstab.wasm', import.meta.url));
  if (!response.ok) throw Error('Could not load vstab.wasm. Serve this folder over HTTP or HTTPS.');
  const bytes = await response.arrayBuffer();
  if (!self.WebAssembly || !WebAssembly.validate(bytes)) {
    throw Error('This demo needs WebAssembly SIMD128. Enable SIMD or open it in a recent browser.');
  }
  const module = await WebAssembly.compile(bytes);
  if (WebAssembly.Module.imports(module).length) throw Error('Unexpected WebAssembly imports.');
  wasm = new WebAssembly.Instance(module).exports;
}

function reset(options) {
  const { width, height, robust, crop } = options;
  pending = [];
  config = null;
  rgba = rendered = null;
  input = 0;
  input = wasm.setupRGBA(width, height, robust, crop) >>> 0;
  if (!input) throw Error('This video is too small for the selected crop.');
  config = options;
  previous = identity;
}

// Similarity matrices [real, imaginary, x, y], evaluated at image center.
// The change between stabilized frames is C(t) R(t) inverse(C(t-1)).
function motion() {
  const [a, b, tx, ty, c, d, cx, cy] = new Float64Array(wasm.memory.buffer, wasm.params(), 8);
  const [u, v, x, y] = previous;
  const scale = u * u + v * v;
  const ix = -(u * x + v * y) / scale;
  const iy = (v * x - u * y) / scale;
  const rx = (1 + a) * ix - b * iy + tx;
  const ry = b * ix + (1 + a) * iy + ty;
  previous = [1 + c, d, cx, cy];
  const values = {
    tx, ty, da: Math.atan2(b, 1 + a),
    corr_tx: cx, corr_ty: cy, corr_da: Math.atan2(d, 1 + c),
    sx: (1 + c) * rx - d * ry + cx, sy: d * rx + (1 + c) * ry + cy
  };
  if (!Object.values(values).every(Number.isFinite)) throw Error('Invalid motion estimate.');
  return values;
}

function processFrame({ pixels, time, spare }) {
  if (!input || !config) throw Error('Choose a valid video size and crop first.');
  if (pixels) {
    if (pixels.byteLength !== config.width * config.height * 4) throw Error('Video dimensions changed.');
    // A growing memory detaches borrowed views during warm-up.
    if (rgba?.buffer !== wasm.memory.buffer)
      rgba = new Uint8Array(wasm.memory.buffer, input, pixels.byteLength);
    rgba.set(pixels);
    pending.push({ pixels, time });
  }
  const start = performance.now();
  const status = wasm.step(pixels ? 0 : 1);
  const ms = performance.now() - start;
  if (!status) return { empty: !pixels };
  const { width, height, crop } = config;
  const length = (width - 2 * crop) * (height - 2 * crop) * 4;
  const output = spare?.length === length ? spare : new Uint8ClampedArray(length);
  const address = wasm.output() >>> 0;
  if (rendered?.buffer !== wasm.memory.buffer || rendered.byteOffset !== address)
    rendered = new Uint8Array(wasm.memory.buffer, address, length);
  output.set(rendered);
  return { ...pending.shift(), output, ms, motion: motion(), valid: status === 2 };
}

self.onmessage = async ({ data }) => {
  const { id, options } = data;
  try {
    if (!wasm) await (loading ??= load());
    if (options) reset(options);
    const frame = options ? {} : processFrame(data);
    self.postMessage({ id, ...frame }, frame.output ? [frame.pixels.buffer, frame.output.buffer] : []);
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
};
