export const Format = Object.freeze({ Gray8: 0, BGR24: 1, BGRA32: 2, RGBA32: 3, NV12: 4 });

// The module stores one stream. Share the compiled Module, never an instance.
export async function createStream(source, width, height, format = Format.Gray8) {
    if (![width, height, format].every(Number.isInteger) ||
        width < 66 || width > 8192 || height < 66 || height > 8192 ||
        format < 0 || format > 4 || (format === Format.NV12 && ((width | height) & 1)))
        throw new RangeError('invalid dimensions or format');
    const module = source instanceof WebAssembly.Module ? source : await WebAssembly.compile(source);
    const {memory, setup, step, output, params} = (await WebAssembly.instantiate(module)).exports;
    const input = setup(width, height, format, 1) >>> 0;
    if (!input) throw new Error('vstab setup failed');
    const scale = [1, 3, 4, 4, 1.5][format];
    const size = width * height * scale;
    const resultSize = (width - 64) * (height - 64) * scale;
    let draining = false;
    function advance() {
        const status = step(Number(draining));
        if (!status) return null;
        // Calls can grow memory. Reacquire views, then copy before the next call.
        const pointer = output() >>> 0;
        const offset = params() >>> 0;
        const pixels = new Uint8Array(memory.buffer, pointer, resultSize).slice();
        const values = Array.from(new Float64Array(memory.buffer, offset, 8));
        return { pixels, valid: status === 2, measurement: values.slice(0, 4),
                 correction: values.slice(4) };
    }
    return {
        push(frame) {
            if (draining) throw new Error('stream is draining');
            if (!(frame instanceof Uint8Array || frame instanceof Uint8ClampedArray) ||
                frame.byteLength !== size) throw new RangeError('expected one packed frame');
            new Uint8Array(memory.buffer, input, size).set(frame);
            return advance();
        },
        flush() {
            draining = true;
            return advance();
        }
    };
}
