# Video Stabilizer

Smooth handheld shake and uneven pans while your camera is still running. `vstab` accepts frames directly from a video pipeline. The default smoother looks ten frames ahead and trims 32 pixels from each edge.

**[Try Video Stabilizer in your browser](https://purrfec.com/vstab/)** · [Quick Start](#quick-start) · [Benchmarks](BENCHMARKS.md)

![Drone shot with simulated shake on the left and the same view stabilized on the right](docs/demo/example_side_by_side.webp)

Watch the horizon and the trees beside the road. The footage is from *Pont Eiffel à Dabou* by Ebe Junior (CC0).

## Why Video Stabilizer?

- **Keep the horizon steady.** On the 198-frame drone test, residual motion fell 79.4% and translation jerk fell 90.7%. No frame exposed a border.
- **Run on one CPU thread.** A Zen 5 core processed 158 FPS at 4K on synthetic NV12 video, excluding the video codecs.
- **Ship under BSD-3-Clause.** The CPU core needs no third-party libraries. CUDA is optional.

## Browser demo

Open the [live demo](https://purrfec.com/vstab/). Choose **Split**, drag the divider to compare views and adjust **Crop border** to trade field of view for room to correct motion.

- **Download a stabilized video.** Choose **Sample** or **Open video**, then **Download**. Leave the tab open while the clip plays from the start at normal speed.
- **Record a live camera.** Choose **Camera**, allow access, then click **Record**. Click **Stop & save** to download the stabilized recording.

Processing and recording stay on your device. Browsers with canvas capture and `MediaRecorder` save silent MP4 when supported, with WebM as a fallback. The demo scales the longer edge to at most 854 pixels before cropping. The sample produces 790 × 416 pixels at the default crop. For full-resolution input use the native pipeline below.

## Quick Start

From the repository root on Linux or macOS, use CMake 3.18 or newer and a C++17 compiler. The default build includes seven regression suites. The test command below uses CMake 3.20 or newer. With 3.18 or 3.19, run `ctest --output-on-failure` inside `build`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
c++ -std=c++17 -O3 -I. examples/stabilize_pipe.cpp build/libvstab_core.a -o build/stabilize_pipe
```

The pipe reads and writes packed NV12. FFmpeg handles the codecs in this example. It scales the sample to 1280 × 720 at 50 FPS. Expect a silent 1216 × 656 video with 275 frames.

```sh
ffmpeg -v error -i web/sample_shaky.mp4 \
  -vf "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=50" \
  -pix_fmt nv12 -f rawvideo - | build/stabilize_pipe | \
  ffmpeg -v error -f rawvideo -pix_fmt nv12 -s 1216x656 -framerate 50 -i - \
  -c:v libx264 -pix_fmt yuv420p stabilized.mp4
```

For 1080p input, pass packed NV12 to `build/stabilize_pipe 1920 1080` and use `1856x1016` at the receiving end. Keep the two frame rates equal.

## Performance

One Zen 5 thread processed the 720p drone clip at **720 FPS** including startup and draining. The [motion measurements](BENCHMARKS.md#real-video) cover the full 6.6 seconds, including the fade at the end.

![Throughput in FPS by platform, frame size and format](docs/charts/vstab_throughput_by_arch.png)

Median **NV12 FPS** on synthetic motion, excluding video codecs. CPU and WebAssembly use one thread. CUDA uses one stream.

| Platform | 720p | 1080p | 4K |
|---|---:|---:|---:|
| Zen 5 · AVX-512 | 1,761 | 819 | 158 |
| Zen 5 · AVX2 | 1,412 | 647 | 132 |
| Grace · NEON | 755 | 349 | 84 |
| WebAssembly · Node V8 | 754 | 352 | — |
| CUDA · device resident | 6,928 | 5,912 | 3,125 |
| CUDA · including PCIe copies | 4,468 | 3,301 | 1,309 |

[All benchmarks, stage timings and reproduction steps](BENCHMARKS.md)

## Use the stream API

Link `vstab_core` and include `"vstab.hpp"` in the source tree. For an installed package, link `vstab::vstab`. Use `<vstab/vstab.hpp>` for C++ or `<vstab.h>` for C99. The C interface has three functions, `vstab_create`, `vstab_step` and `vstab_destroy`.

The default build sets `VSTAB_ENABLE_CUDA=OFF`, `VSTAB_SVE2=OFF` and `VSTAB_BENCH=OFF`.

Each stream tracks translation, rotation and scale, then uses ten frames of lookahead to smooth the camera path. Call `flush` to retrieve the tail, even for short clips.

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

`push` accepts pitched frames and copies its input into reusable internal buffers, making no steady-state heap allocations after warm-up. Consume or copy each output before the next `push`, `flush` or `reset`. Supported formats are `Gray8`, `BGR24`, `BGRA32`, `RGBA32` and `NV12`.

[Usage and build options](docs/usage.md) · [C99, Python and stream integration](docs/INTEGRATION.md) · [BSD-3-Clause license](LICENSE) · [PurrFEC](https://purrfec.com)
