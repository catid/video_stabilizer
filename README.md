# Video Stabilizer (`vstab`)

`vstab` is a real-time streaming 4-DOF video stabilization library written in dependency-free C++17. Given a live camera or file stream, it estimates inter-frame translation, rotation, and uniform scale, smooths camera jitter and pan timing irregularities over a short lookahead window, and warps cropped output frames with zero black borders and zero steady-state heap allocations.

The core CPU library (`vstab_core`, aliased as `vstab`) uses only the C++17 standard library and target SIMD intrinsics—no Halide, OpenCV, Eigen, FFTW, or GPU toolkit. Optional CMake flags enable a resident CUDA pipeline (`vstab_cuda`), an OpenCV compatibility bridge and CLI tools, and Linux/Android AArch64 runtime SVE2 dispatch, while `bench/wasm.sh` builds a 121 KiB freestanding WebAssembly SIMD128 module with zero host imports.

## How It Works

1. **Foreground-resistant phase correlation:** A direct luma pyramid feeds a locally RMS-normalized high-pass FFT phase-correlation surface. Each frame tests the five strongest separated torus peaks alongside half-, normal-, and double-speed motion priors on a 4×4 spatial residual consensus grid, keeping tracking locked onto the background even when high-contrast foreground subjects cross the view.
2. **Sparse similarity refinement:** Local gradient maxima feed a weighted inverse-compositional solver with pivoted elimination to refine sub-pixel 2D translation, rotation, and uniform scale about the image center.
3. **Pan-aware trajectory smoothing:** `RobustLinear` (the default mode, `sigma = 3` frames, `lambda = 4` pixels, `lag = 10` frames) fits outlier-resistant local linear trends while preserving counter-shake corrections across zero-mean recoil impulses. Along fast pans with positive crop, a centered cumulative-position fit normalizes dropped exposures and encoder stalls (`0×`–`3×` frame steps) and applies soft headroom saturation before the exact affine crop check so output frames never slam against crop walls or expose unsupported borders.
4. **Fixed-point SIMD & GPU rendering:** Cropped `Gray8`, `BGR24`, `BGRA32`, `RGBA32`, and bi-planar `NV12` surfaces are rendered using Q10 coordinate steps and Q5 bilinear interpolation phases across x86-64 (SSE2/AVX2/AVX-512), ARMv8.0-A NEON (plus optional runtime SVE2), WebAssembly SIMD128, and CUDA (`Filter::Lanczos2` provides scalar polynomial resampling).

## Verified Performance

All measurements below run single-threaded on CPU/WASM (or on a single CUDA stream) with default `RobustLinear` smoothing (`lag = 10`, `crop_pixels = 32`, zero unsupported borders across 49,238 real 720p and 4K frames, bit-exact cross-ISA CPU/WASM output, and `maxbyte <= 1` CUDA-to-CPU pixel parity):

| Platform / Backend | Format & Resolution | Real-Video Mean | Synthetic Benchmark | Stream Working Storage |
|---|---|---:|---:|---:|
| AMD Zen 5 (`-march=native` AVX-512, 1T) | `1280×720` `NV12` | `1,113 FPS` (`898 µs`) | `1,740 FPS` (`575 µs`) | `20.1 MiB` |
| AMD Zen 5 (`-march=native` AVX-512, 1T) | `1280×720` `BGR24` | `961 FPS` (`1,041 µs`) | `1,365 FPS` (`733 µs`) | `35.7 MiB` |
| AMD Zen 5 (`-march=native` AVX-512, 1T) | `1920×1080` `NV12` | — | `784 FPS` (`1,275 µs`) | `44.6 MiB` |
| AMD Zen 5 (`-march=native` AVX-512, 1T) | `3840×2160` `NV12` | `67 FPS` (`15,030 µs`) | `157 FPS` (`6,384 µs`) | `177.8 MiB` |
| NVIDIA Grace (`-march=armv8-a` NEON, 1T) | `1280×720` `NV12` | `663 FPS` (`1,508 µs`) | `765 FPS` (`1,307 µs`) | `20.0 MiB` |
| NVIDIA Grace (`-march=armv8-a` NEON, 1T) | `3840×2160` `NV12` | — | `77 FPS` (`13,014 µs`) | `177.5 MiB` |
| WebAssembly SIMD128 (`clang++-20`, Node, 1T) | `1280×720` `NV12` | — | `703 FPS` (`1,422 µs`) | `20.0 MiB` |
| NVIDIA RTX PRO 6000 Blackwell (`sm_120` CUDA) | `1280×720` `BGR24` | `5,642 FPS` (`177 µs`) | `7,110 FPS` (`141 µs`) | `44.2 MiB` device-resident |
| NVIDIA RTX PRO 6000 Blackwell (`sm_120` CUDA) | `1280×720` `NV12` | `5,663 FPS` (`177 µs`) | `6,885 FPS` (`145 µs`) | `22.9 MiB` device-resident |
| NVIDIA RTX PRO 6000 Blackwell (`sm_120` CUDA) | `3840×2160` `NV12` | `1,819 FPS` (`550 µs`) | `3,099 FPS` (`323 µs`) | `166.1 MiB` device-resident |

## Quick Start (Streaming C++17 API)

```cpp
#include "vstab.hpp"

template<class Camera, class Consumer>
void stabilize(Camera& camera, Consumer consume) {
    VideoStabilizerParams config;
    // Defaults: RobustLinear (sigma = 3 frames, lambda = 4 px), lag = 10, crop_pixels = 32.
    vstab::Stream stream(config);
    vstab::Frame input;
    vstab::Output out;
    while (camera.next(input)) {
        if (stream.push(input, out))
            consume(out);
    }
    while (stream.flush(out))
        consume(out);
}
```

### Stream Contract & Options

- **Pixel formats & pitches:** Pass positive byte pitches. Supported formats are `Gray8`, `BGR24`, `BGRA32`, `RGBA32`, and `NV12`. For `NV12`, pass `{y, width, height, yPitch, vstab::Format::NV12, uv, uvPitch}` with even width, height, and crop; `UV` is interleaved `U` then `V` centered on each 2×2 luma block, and alignment reads the `Y` plane directly without color conversion.
- **Buffer lifetime:** Input frames are copied into an internal ring during `push`. The emitted `out.image` view is borrowed until the next `push`, `flush`, or `reset`; consume or copy it immediately. When the optional OpenCV bridge is built, `VideoStabilizer` in `stabilizer.hpp` wraps `Gray8`, `BGR24`, and `BGRA32` in owning `cv::Mat` buffers.
- **Smoother modes:** `SmootherMode::RobustLinear` (`smoother_sigma = 3.0`, `lambda = 4.0`) is the default. Set `smoother_mode = SmootherMode::Default` with `smoother_sigma = 0` for iterative pair relaxation, or with `smoother_sigma > 0` for polar Gaussian smoothing. `SmootherMode::TvL2` (`smoother_sigma = 0`) solves exact 1-D total-variation denoising.
- **Lookahead, timestamps & resets:** With `lag = 10`, the first ten `push` calls buffer context without emitting. Thereafter each `push` (and trailing `flush`) emits in source order (`out.index`), with `out.valid == false` on frame 0 and across tracking losses. Supply strictly increasing finite timestamps when used. Keep geometry and format constant within a sequence, and call `reset()` after draining before starting a new clip.
- **Geometry, crop & standalone warp:** `crop_pixels = 32` trims 32 pixels per edge (`1280×720 → 1216×656`). Streams accept widths `32..32766` and heights `14..32766` exceeding `2 * crop_pixels` on both axes. `vstab::warp` also runs standalone on disjoint source and destination buffers (`Filter::Bilinear` or `Filter::Lanczos2`). `storageBytes()` reports owned heap capacity after warm-up; fixed dimensions allocate zero heap memory in steady state.

## Native CPU Build

The default build does not enable CUDA or search for OpenCV, Eigen, Halide, or a GPU toolkit. Only `-DVSTAB_ENABLE_CUDA=ON` enables `vstab_cuda`, and `-DVSTAB_BUILD_OPENCV_DEMOS=ON` remains `OFF` by default. On Linux, `bash bench/cpu-only.sh` verifies an air-gapped CPU build (`PATH=/usr/bin:/bin`, no `nvcc`) and audits `CMakeCache.txt`, archive symbols, and dynamic `NEEDED` entries.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVSTAB_BENCH=ON -DVSTAB_PROFILE=ON
cmake --build build -j 4
ctest --test-dir build --output-on-failure
build/vstab_bench 120
```

Select target SIMD flags at configure time:
- **x86-64 AVX2:** `-DCMAKE_CXX_FLAGS="-march=x86-64-v3"`
- **x86-64 AVX-512:** `-DCMAKE_CXX_FLAGS="-march=x86-64-v4 -mprefer-vector-width=512"` (or `-march=native -mprefer-vector-width=512` on Zen 4/5 and Ice Lake+ for AVX-512 VBMI)
- **Linux AArch64 baseline NEON:** `-DCMAKE_CXX_FLAGS="-march=armv8-a"` (add `-DVSTAB_SVE2=ON` to compile runtime SVE2 dispatch for the column-maximum kernel while keeping all other translation units at baseline `ARMv8.0-A`)
- **OpenCV bridge & CLI demos:** `-DVSTAB_BUILD_OPENCV_DEMOS=ON` builds `imgproc`, five CLI utilities (`align_test`, `video_test`, `eval_jitter`, `grid_search_smoother`, `grid_search_align`), and seven additional regression suites
- **Sanitizers:** `-DENABLE_SANITIZERS=ON` enables AddressSanitizer and UndefinedBehaviorSanitizer on Linux CPU builds

## Android and iOS

Set `ANDROID_NDK_HOME` to the installed NDK and configure with the [NDK CMake toolchain](https://developer.android.com/ndk/guides/cmake):

```sh
cmake -S . -B build-android -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-android --target vstab_core
```

Link `vstab_core` into your JNI target with the matching C++ runtime. For [Camera2 YUV_420_888](https://developer.android.com/reference/android/graphics/ImageFormat#YUV_420_888), inspect plane row and pixel strides: pass `Gray8` for luma-only stabilization, or `NV12` directly when chroma exposes contiguous `UV` pairs with 2×2 block-centered siting (repack planar `I420` or `NV21` `VU` into a reusable `UV` buffer). Hold the camera image through `push`, then release it.

```sh
cmake -S . -B build-ios -G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DBUILD_TESTING=OFF
cmake --build build-ios --config Release --target vstab_core
```

From Objective-C++, lock a compatible bi-planar 8-bit `CVPixelBuffer` read-only, query per-plane base addresses and row strides via Core Video, call `push`, and unlock while preserving color-range metadata. To render in Metal, copy the borrowed output planes into a pooled `CVPixelBuffer` and bind `R8Unorm` (full size) and `RG8Unorm` (half size) textures via `CVMetalTextureCacheCreateTextureFromImage`, retaining backing buffers until command-buffer completion; see [Apple's video and Metal walkthrough](https://developer.apple.com/videos/play/wwdc2022/110565/).

## CUDA and Jetson

```sh
cmake -S . -B build-cuda -DVSTAB_ENABLE_CUDA=ON -DVSTAB_BENCH=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build-cuda --target cuda_bench -j 4
build-cuda/cuda_bench 200 >rates.csv 2>stages.csv
```

Set `CMAKE_CUDA_ARCHITECTURES` to `87` for Jetson Orin, `110` for Thor, or `120` for desktop Blackwell GPUs with a supporting CUDA toolkit; see [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus). Link `vstab_cuda` and include `vstab_cuda.hpp`.

Construct `vstab::gpu::Pipeline(width, height, format, stream)` for `RobustLinear` (or pass `false` before `stream` for pair relaxation). Even dimensions from `256×128` through `8192×8192` are supported subject to device memory, producing `(width - 64) × (height - 64)` output frames on disjoint device `Image` surfaces and a device `Result` struct. Call `push` per frame and `flush` until `false` at end-of-stream, consuming output on the same CUDA stream or via a recorded `cudaEvent_t`. Synchronize before destroying the pipeline or freeing device buffers.

For [Jetson NvBufSurface](https://docs.nvidia.com/jetson/archives/r35.2.1/ApiReference/group__ds__aaa.html), synchronize producer fences and pass pitch-linear CUDA device pointers (copying block-linear or `cudaArray` surfaces into reusable pitch-linear planes when required). Alignment, smoothing, and warping run entirely on the GPU without host readback.

## Freestanding WebAssembly SIMD128

`bench/wasm.sh` compiles a freestanding `wasm32` SIMD128 module using Clang 20, `wasm-ld`, `wasi-libc`, `libc++` headers, and `compiler-rt` builtins. The production `vstab.wasm` binary imports zero host functions.

```sh
mkdir -p ../deps
(cd ../deps && apt-get download lld-20 wasi-libc libc++-18-dev-wasm32 libc++abi-18-dev-wasm32 libclang-rt-18-dev-wasm32 && \
 for f in *.deb; do dpkg-deb -x "$f" sys; done)
export SYS="$PWD/../deps/sys/usr"
bash bench/wasm.sh ../vstab.wasm
node bench/wasm.mjs ../vstab.wasm 44
TEST_CORE=1 bash bench/wasm.sh ../test-core.wasm
node -e 'const m=new WebAssembly.Module(require("fs").readFileSync("../test-core.wasm")); console.log(new WebAssembly.Instance(m).exports.testCore())'
PROFILE=1 bash bench/wasm.sh ../profile.wasm
PROFILE=1 node bench/wasm.mjs ../profile.wasm 44
```

`testCore()` returns `0` when all embedded regression checks pass; `PROFILE=1` imports a single microsecond clock (`env.now`). At runtime, `setup(w, h, format, robust)` returns the linear-memory input offset for tightly packed frames (`format` enum `0..4`, `Y` followed by `UV` for `NV12`). `step(0)` pushes and `step(1)` flushes, returning `0` (buffering), `1` (frame emitted without valid motion), or `2` (frame emitted with valid motion). `output()` returns the cropped frame offset and `params()` points to eight `Float64` values (`measurement` then `correction` in `A, B, TX, TY` order); refresh typed-array views after calls that can grow WebAssembly memory.

## Video Replay and Trace Scoring

To replay raw video clips (`safe_first_short_flight.mp4`, `example.mp4`, `road_skip.mp4`, `safe_second_short_flight.mp4`, `test.mp4`) from the working directory, build with `-DVSTAB_BENCH=ON -DVSTAB_PROFILE=ON` (add `-DVSTAB_BUILD_OPENCV_DEMOS=ON` to build `check_replay`, which verifies rendered pixels against an independent reference sampler). FFmpeg pipes tightly packed `bgr24` frames by default; set `VSTAB_FORMAT=nv12` or `VSTAB_FORMAT=rgba` to test alternate formats. Mode `0` selects `Default` (`sigma = 0`) and mode `1` selects `RobustLinear` (`sigma = 3`).

```sh
bash bench/replay.sh build/check_replay out-default 0
bash bench/replay.sh build/check_replay out-robust 1
python3 bench/quality.py klt-traces out-robust
python3 bench/quality.py klt-traces out-robust out-default
bash bench/replay.sh build-cuda/cuda_bench out-cuda 1
VSTAB_FORMAT=nv12 bash bench/replay.sh build-cuda/cuda_bench out-nv12 1
```

`bench/quality.py` scores per-frame CSV traces (`motion`, `correction`, and geometric crop excursion) against `<clip>.input.motion.tsv` KLT reference files in `klt-traces/` and optionally compares against a second trace directory on identical valid frame pairs. Core-only `build/replay` omits the OpenCV pixel comparison and reports `-1` for `maxbyte`. To replay through WebAssembly, pass a wrapper script executing `exec node bench/wasm-replay.mjs "$@"` with `VSTAB_WASM` pointing to `vstab.wasm`.
