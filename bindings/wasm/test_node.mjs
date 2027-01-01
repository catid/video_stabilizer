import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createStream, Format } from './vstab.mjs';

const module = new WebAssembly.Module(readFileSync(process.argv[2] ?? 'vstab.wasm'));
assert.deepEqual(WebAssembly.Module.imports(module), []);
await assert.rejects(createStream(module, 127, 96, Format.NV12), RangeError);
const streams = await Promise.all([1, 1.5, 4].map((_, i) =>
    createStream(module, 128, 96, [Format.Gray8, Format.NV12, Format.RGBA32][i])));
for (const [i, stream] of streams.entries()) {
    assert.throws(() => stream.push(new Uint8Array(1)), RangeError);
    const scale = [1, 1.5, 4][i];
    const frames = [];
    for (let n = 0; n < 12; ++n) {
        const result = stream.push(new Uint8Array(128 * 96 * scale).fill(n + 1));
        assert.equal(!!result, n >= 10);
        if (result) frames.push(result);
    }
    for (let f; (f = stream.flush());) frames.push(f);
    assert.equal(frames.length, 12);
    assert.throws(() => stream.push(frames[0].pixels), /draining/);
    for (const [n, result] of frames.entries()) {
        assert.equal(result.pixels.length, 64 * 32 * scale);
        assert.equal(result.pixels[0], n + 1);
        assert.ok(result.correction.every(Number.isFinite));
    }
}
console.log('vstab WASM passed');
