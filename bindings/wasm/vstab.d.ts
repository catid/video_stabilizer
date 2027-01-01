export const Format: Readonly<{ Gray8: 0, BGR24: 1, BGRA32: 2, RGBA32: 3, NV12: 4 }>;
export interface Output {
    pixels: Uint8Array;
    valid: boolean;
    measurement: number[];
    correction: number[];
}
export interface Stream {
    push(frame: Uint8Array | Uint8ClampedArray): Output | null;
    flush(): Output | null;
}
export function createStream(source: BufferSource | WebAssembly.Module, width: number,
    height: number, format?: typeof Format[keyof typeof Format]): Promise<Stream>;
