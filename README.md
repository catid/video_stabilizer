# Video Stabilizer

Smooth handheld shake and uneven pans as frames arrive. `vstab` tracks camera motion, smooths the path and returns cropped frames to your video pipeline.

**[Try it in your browser](https://purrfec.com/vstab/)**

![Drone shot with simulated shake on the left and the same view stabilized on the right](docs/demo/example_side_by_side.webp)

Compare the horizon on the left with the stabilized view on the right. Footage from *Pont Eiffel à Dabou* by Ebe Junior (CC0).

## Why Video Stabilizer?

- **Steadier video.** On a 198-frame drone clip with simulated shake, residual motion fell 79.4% and translation jerk fell 90.7%. No frame exposed a border.
- **4K on one CPU thread.** A Zen 5 thread with AVX-512 processed synthetic 4K NV12 at **170 FPS**, excluding codecs.
- **Simple integration.** The [BSD-3-Clause](LICENSE) CPU library needs only C++17 and the standard library. CUDA is optional.

## Browser demo

Choose **Sample**, **Open video** or **Camera**. In **Split** view, drag the divider to compare the two views. Adjust **Crop border** to trade field of view for more room to correct motion.

For a file, choose **Download** and leave the tab open while the clip plays from the start. For a camera, choose **Record**, then **Stop & save**. Processing stays on your device.

The demo limits the longer edge to 854 pixels before cropping. Browsers with canvas capture and `MediaRecorder` save silent MP4 when supported, with WebM as a fallback.

## Quick Start

Build and test from the repository root on Linux or macOS with CMake 3.18 or newer and a C++17 compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
(cd build && ctest --output-on-failure)
```

Use FFmpeg to scale the bundled sample to 1280 × 720 and feed packed NV12 to `stabilize_pipe`. The default crop removes 32 pixels per edge, producing a silent 1216 × 656 video at 30 FPS.

```sh
ffmpeg -v error -i web/sample_shaky.mp4 \
  -vf "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720" \
  -pix_fmt nv12 -f rawvideo - | build/stabilize_pipe | \
  ffmpeg -v error -f rawvideo -pix_fmt nv12 -s 1216x656 -framerate 30 -i - \
  -c:v libx264 -pix_fmt yuv420p stabilized.mp4
```

For 1080p input, pass packed NV12 to `build/stabilize_pipe 1920 1080` and use `1856x1016` at the receiving end. Keep the two frame rates equal.

## Performance

One Zen 5 AVX-512 thread processed the 6.6-second 720p30 drone clip at **785 FPS**. Timing includes startup and draining, and excludes decoding and I/O.

![Throughput in FPS by platform, frame size and format](docs/charts/vstab_throughput_by_arch.png)

**Synthetic NV12 throughput** in FPS, median of three runs excluding codecs. CPU and WebAssembly use one thread except for the combined four-stream result. CUDA uses one stream.

| Platform | 720p | 1080p | 4K |
|---|---:|---:|---:|
| Zen 5 · AVX-512 | 2,023 | 898 | 170 |
| Zen 5 · AVX2 | 1,495 | 692 | 136 |
| Grace · NEON | 881 | 411 | 98 |
| Grace · NEON, 4 streams on 3 cores | 2,323 | 1,032 | 218 |
| WebAssembly · SIMD128 on Node V8 | 813 | 370 | Unmeasured |
| CUDA · device resident | 6,928 | 5,912 | 3,125 |
| CUDA · PCIe round trip | 4,468 | 3,301 | 1,309 |

[See BGR24 results, motion scores and reproduction steps](BENCHMARKS.md)

## Use the stream API

In the source tree, link `vstab_core` and include `"vstab.hpp"`. With an installed package, link `vstab::vstab` and include `<vstab/vstab.hpp>` for C++ or `<vstab.h>` for C99.

The default stream looks ten frames ahead. Call `flush` at the end to retrieve every remaining frame, even for short clips.

```cpp
#include "vstab.hpp"

template<class Camera, class Consumer>
void stabilize(Camera& camera, Consumer consume) {
    vstab::Stream stream;
    vstab::Frame input;
    vstab::Output out;
    while (camera.next(input)) {
        if (stream.push(input, out))
            consume(out.image);
    }
    while (stream.flush(out))
        consume(out.image);
}
```

`push` copies pitched input into reusable buffers. After warm-up, the default stream makes no steady-state heap allocations. Consume or copy each output before the next `push`, `flush` or `reset`.

Use `Gray8`, `BGR24`, `BGRA32`, `RGBA32` or `NV12`. See [usage and build options](docs/usage.md) and [integration examples](docs/INTEGRATION.md).

## Credits

Christopher A. Taylor created `video_stabilizer` as part of [PurrFEC](https://purrfec.com/). AI research tools (including Google Gemini and OpenAI models) assisted with optimization, cross-architecture verification and benchmarking; all implementations are independently tested and verified.

Main references:

- **Lucas & Kanade (1981) and Bouguet (2001)** — Pyramidal sparse optical flow for subpixel feature tracking.
- **Shi & Tomasi (1994)** — Good-features-to-track corner scoring.
- **Fischler & Bolles (1981)** — Robust geometric motion estimation (RANSAC / IRLS) for rejecting moving foreground outliers.
- **Sample footage** — Shaky demo clip by Ebe Junior (CC0 1.0).

## License

`video_stabilizer` is patent-free and released under the [BSD-3-Clause license](LICENSE).
