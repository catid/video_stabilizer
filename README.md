# Video Stabilizer

`vstab` smooths handheld shake and uneven pans in a live video stream. The C++17 core runs on the CPU with no external dependencies and makes no steady-state heap allocations.

![Simulated shake on the left and stabilized output on the right](docs/demo/example_side_by_side.webp)

[Watch at 30 FPS (MP4, 2.3 MB)](docs/demo/example_side_by_side.mp4) · [Footage by Ebe Junior, CC0](docs/demo/LICENSE.txt)

Watch the horizon and the trees beside the road. The left side shows drone footage with simulated shake. The right side shows the same frames after stabilization.

## Browser demo

Try the [live browser demo](https://purrfec.com/vstab/) with the bundled [CC0 drone clip](web/LICENSE_SAMPLE.txt), a local video, or your camera, and download the stabilized result straight from the page.

To run it locally from the repository root, serve `web/` with `python3 -m http.server 8000 --bind 127.0.0.1 --directory web` and open `http://127.0.0.1:8000/`. The page runs [a freestanding module](web/vstab.wasm) with zero imports; processing stays on your device, and camera access requires HTTPS or localhost.

## Try it on a video

Build the library and the [C++20 pipe example](examples/stabilize_pipe.cpp) on Linux or macOS. FFmpeg handles decoding and encoding. The example itself links only the core and the C++ runtime.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target vstab_core -j 4
c++ -std=c++20 -O3 -I. examples/stabilize_pipe.cpp build/libvstab_core.a -o build/stabilize_pipe
```

This example converts the bundled drone clip to 720p at 50 FPS, trims 32 px per edge during stabilization and produces a silent 1216×656 video.

```sh
ffmpeg -v error -i web/sample_shaky.mp4 -vf "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=50" -pix_fmt nv12 -f rawvideo - | build/stabilize_pipe | ffmpeg -v error -f rawvideo -pix_fmt nv12 -s 1216x656 -framerate 50 -i - -c:v libx264 -pix_fmt yuv420p stabilized.mp4
```

For native 1080p, feed packed NV12 to `build/stabilize_pipe 1920 1080` and set the receiving size to `1856x1016`. Keep the frame rates on both ends equal.

## Performance

On the 198-frame 720p drone benchmark, one Zen 5 thread processed **720 FPS** at 720p. Residual motion fell **79.4%** and all 198 frames stayed within the source image after cropping. [See how we measured it](BENCHMARKS.md#real-video).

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

The CPU build requires no external libraries. CUDA, OpenCV demos and AArch64 SVE2 dispatch are opt-in with `VSTAB_ENABLE_CUDA`, `VSTAB_BUILD_OPENCV_DEMOS` and `VSTAB_SVE2` respectively.

In the source tree, link `vstab_core` and include `"vstab.hpp"`. For an [installed package](docs/INTEGRATION.md), link `vstab::vstab` and include `<vstab/vstab.hpp>` for C++ or [`<vstab.h>`](vstab.h) for C99.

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

`push` copies its input. Consume or copy each output before the next `push`, `flush` or `reset`. Supported formats are `Gray8`, `BGR24`, `BGRA32`, `RGBA32` and `NV12`.

[Buffer layout, smoothing and build options](docs/usage.md) · [Android and iOS](docs/usage.md#android-and-ios) · [CUDA](docs/usage.md#cuda-and-jetson) · [WebAssembly](docs/usage.md#freestanding-webassembly) · [C99, Python, Node and pipeline integration](docs/INTEGRATION.md)
