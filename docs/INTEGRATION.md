# Integrate the CPU stabilizer

The CPU build needs CMake 3.18 or newer and a C++17 compiler. CUDA and the media frameworks below are optional.

```sh
cmake -S . -B build -DBUILD_SHARED_LIBS=ON
cmake --build build
cmake --install build --prefix /tmp/vstab
PKG_CONFIG_PATH=/tmp/vstab/lib/pkgconfig pkg-config --cflags --libs vstab
```

Configure the consumer with `-DCMAKE_PREFIX_PATH=/tmp/vstab`. Use `find_package(vstab CONFIG REQUIRED)` and `target_link_libraries(app PRIVATE vstab::vstab)`. Omit the shared option for an archive. C99 applications include `<vstab.h>` and use `vstab_create`, `vstab_step` and `vstab_destroy` on packed frames.

The install includes `bin/stabilize_pipe`. On Linux and macOS a shared build locates its library relative to the executable. Keep the installed directory layout when moving the prefix.

The pipe reads packed NV12 from standard input and writes cropped NV12 to standard output. It defaults to 1280×720. For other sizes, pass width and height as two even integers from 66 to 32766. A partial input frame causes the pipe to exit with an error.

## How do I drain a C99 stream?

The [C99 interface](../vstab.h) accepts fixed dimensions of 66–8192 pixels per axis. NV12 requires even dimensions and tightly packed Y followed by UV. Use one caller per stream. Check `vstab_create` for a null result.

Pass one frame and its exact byte count to `vstab_step`. Supply an output pointer and eight doubles on every call. At end of input keep calling with `NULL, 0` until you get zero or an error. Call `vstab_destroy` when done and create a new stream for another sequence.

| Result | Action |
| ---: | --- |
| −1 | Discard the stream and release it with `vstab_destroy`. |
| 0 | There is no output. During draining this marks the end. |
| 1 | Consume the image. Motion is unavailable, as on the first frame. |
| 2 | Consume the image and its motion estimate. |

The output is a borrowed packed image, 64 pixels smaller on each axis. Copy it before the next call if you need to keep it. The first four doubles are the measurement and the next four are the correction, each in `A, B, TX, TY` order. The transform acts about the image center. The diagonal factor is `1 + A`, so four zeros mean identity.

## Feeding pitched frames from C++

Keep a stream per camera. These snippets use an application callback `consume` that reads or copies the image before the next call. The default stream delays output by ten frames and crops 32 pixels per edge. A 1280 × 720 input yields 1216 × 656. The first image has no valid motion estimate. `frame.valid()` checks buffer layout. Before submitting, also check the [stream dimensions and crop](usage.md#frames-and-output-lifetime) and keep the geometry and format fixed.

```cpp
#include <vstab/vstab.hpp>
void consume(const vstab::Frame&);
vstab::Stream stream;
vstab::Output out;
void submit(vstab::Frame frame) {
    if (frame.valid() && stream.push(frame, out)) consume(out.image);
}
void finish() {
    while (stream.flush(out)) consume(out.image);
    stream.reset();
}
```

**Packed BGR with row padding** uses a byte pitch of at least three times the width. Here `pixels` points at the first row and `row_bytes` is the distance between row starts.

```cpp
submit({pixels, width, height, size_t(row_bytes), vstab::Format::BGR24});
```

**FFmpeg** exposes separate plane pointers. For a CPU-backed `AVFrame* f` with even dimensions, use positive strides. Convert negative-stride frames to top-down storage first.

```cpp
if (f->format == AV_PIX_FMT_NV12 && f->linesize[0] > 0 && f->linesize[1] > 0)
    submit({f->data[0], f->width, f->height, size_t(f->linesize[0]),
            vstab::Format::NV12, f->data[1], size_t(f->linesize[1])});
```

**GStreamer** can negotiate `video/x-raw,format=RGBA`. Use the negotiated `GstVideoInfo info` for each `GstBuffer* buffer`.

```cpp
GstVideoFrame f{};
if (gst_video_frame_map(&f, &info, buffer, GST_MAP_READ)) {
    int stride = GST_VIDEO_FRAME_PLANE_STRIDE(&f, 0);
    if (stride > 0)
        submit({static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&f, 0)),
                GST_VIDEO_FRAME_WIDTH(&f), GST_VIDEO_FRAME_HEIGHT(&f),
                size_t(stride), vstab::Format::RGBA32});
    gst_video_frame_unmap(&f);
}
```

**Android NV12** requires even dimensions and a complete interleaved UV plane. For CameraX `YUV_420_888`, use the U and V planes' row and pixel strides. This loop handles independent planes and VU-backed views using a reusable `std::vector<uint8_t> uv`. Supply pointers at the crop origin and check each plane's remaining bytes before calling.

```cpp
uv.resize(size_t(w) * h / 2);
for (int row = 0; row < h / 2; ++row)
    for (int x = 0; x < w / 2; ++x) {
        uv[row*w + 2*x]     = u[row*uPitch + x*uStep];
        uv[row*w + 2*x + 1] = v[row*vPitch + x*vStep];
    }
submit({y, w, h, size_t(yPitch), vstab::Format::NV12, uv.data(), size_t(w)});
```

Keep the mapped input alive until `submit` returns. Use unit pixel stride for Y. Close the acquired image after submission.

## Packed Python and WebAssembly

Set `VSTAB_LIBRARY` to the installed shared library and put `bindings/python` on `PYTHONPATH`. Each result owns its pixels. Use a new stream after draining.

```python
import vstab
with vstab.Stream(1280, 720, vstab.NV12) as stream:
    for packed in frames:
        result = stream.push(packed)
        if result is not None:
            consume(result.pixels)
    for result in iter(stream.flush, None):
        consume(result.pixels)
```

Serve the [bundled module](../web/vstab.wasm) or a [local build](usage.md#freestanding-webassembly) alongside `bindings/wasm/vstab.mjs`. Each stream creates a separate module instance and copies each output into its own `Uint8Array`. Pass one tightly packed `Uint8Array` or `Uint8ClampedArray` per frame.

```js
import {createStream, Format} from './vstab.mjs';
const bytes = await (await fetch('./vstab.wasm')).arrayBuffer();
const stream = await createStream(bytes, 1280, 720, Format.RGBA32);
for (const frame of frames) {
    const result = stream.push(frame.data);
    if (result) consume(result.pixels);
}
for (let out; (out = stream.flush()); ) consume(out.pixels);
```
