# Integrating vstab

[Quick Start](../README.md#quick-start) · [API declarations](../vstab.hpp) · [Performance and quality](../BENCHMARKS.md)

## Frames and output lifetime

Use one `vstab::Stream` per sequence. Keep the format and geometry fixed and pass positive byte pitches. The aligner reads luma directly from NV12. For even dimensions and an even crop, a bi-planar frame looks like this.

```cpp
vstab::Frame frame{y, width, height, yPitch, vstab::Format::NV12, uv, uvPitch};
```

The interleaved U and V samples are centered on 2×2 luma blocks. The other supported formats are `Gray8`, `BGR24`, `BGRA32` and `RGBA32`.

- Width must be 32–32766 and height 14–32766. Both must exceed twice `crop_pixels`. NV12 requires even width, height and crop. The default 32 px per edge takes 1280×720 to 1216×656.
- The first ten pushes buffer context by default. A successful `push` or `flush` emits an image even when `out.valid` is false, as on frame zero or after a tracking loss. `out.index` gives the source index.
- Supply strictly increasing finite timestamps if using them. Drain with `flush` and call `reset` before the next sequence.
- Consume or copy each borrowed image before the next `push`, `flush` or `reset`. The stream copies input into a ring. After warm-up, `storageBytes()` reports owned heap capacity.
- To render directly, pass disjoint source and destination buffers to `vstab::warp`. Choose `Filter::Bilinear` or `Filter::Lanczos2`.

## Tracking and smoothing

A luma pyramid feeds a high-pass FFT correlator. It tests separated peaks and motion predictions on a 4×4 grid to distinguish background motion from moving subjects. Sparse gradient samples refine translation, rotation and uniform scale about the image center.

`VideoStabilizerParams` defaults to `SmootherMode::RobustLinear` with `smoother_sigma = 3`, `lambda = 4` and `lag = 10`. Local linear fits suppress shake. A cumulative-position fit handles uneven steps during pans. The final crop check bounds the correction before rendering.

For pair relaxation, use `SmootherMode::Default` with zero sigma. A positive sigma in that mode selects polar Gaussian smoothing. `SmootherMode::TvL2` with zero sigma selects one-dimensional total variation denoising.

## CPU builds

The default C++17 build creates `vstab_core`, `vstab` and the `stabilize_pipe` executable. Leave `BUILD_TESTING` enabled to run the regression suites with `ctest --output-on-failure` from the build directory. All of the following options default to `OFF`.

| Option | Purpose |
|---|---|
| `-DVSTAB_ENABLE_CUDA=ON` | Build the CUDA pipeline and, with benchmarks enabled, `cuda_bench` |
| `-DVSTAB_BENCH=ON` | Build the CPU microbenchmark and raw replay tools |
| `-DVSTAB_PROFILE=ON` | Record cumulative stage times in microseconds |
| `-DVSTAB_SVE2=ON` | Dispatch the column-maximum kernel on supported Linux or Android AArch64 devices |
| `-DENABLE_SANITIZERS=ON` | Enable address and undefined behavior checks on Linux |

Add `-DCMAKE_CXX_FLAGS=-march=x86-64-v3` for AVX2, `-DCMAKE_CXX_FLAGS="-march=x86-64-v4 -mprefer-vector-width=512"` for AVX-512 or `-DCMAKE_CXX_FLAGS=-march=armv8-a` for baseline NEON. Only run the result on compatible hardware. On Linux, `bash bench/cpu-only.sh` builds and tests the default library and checks the dependencies.

## Android and iOS

Use the [NDK toolchain](https://developer.android.com/ndk/guides/cmake). Replace `/path/to/android-ndk` with the root of your NDK installation.

```sh
cmake -S . -B build-android -DCMAKE_TOOLCHAIN_FILE="/path/to/android-ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-android --target vstab_core
```

Link the JNI target with the matching C++ runtime. Inspect Camera2 `YUV_420_888` row and pixel strides. Pass luma as `Gray8` or use centered contiguous UV pairs for NV12. Repack I420 or NV21 if needed. Hold the image until `push` returns.

```sh
cmake -S . -B build-ios -G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DBUILD_TESTING=OFF
cmake --build build-ios --config Release --target vstab_core
```

From Objective-C++, lock a compatible bi-planar 8-bit `CVPixelBuffer` read-only. Query each plane's address and row stride, call `push` and unlock. Preserve color-range metadata. For Metal, copy the output to a pooled buffer and bind `R8Unorm` and `RG8Unorm` textures. Keep them alive until command-buffer completion. See [Apple’s video and Metal walkthrough](https://developer.apple.com/videos/play/wwdc2022/110565/).

## CUDA and Jetson

```sh
cmake -S . -B build-cuda -DVSTAB_ENABLE_CUDA=ON -DVSTAB_BENCH=ON -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build build-cuda --target cuda_bench -j 4
build-cuda/cuda_bench 200 >rates.csv 2>stages.csv
```

Choose the [compute capability](https://developer.nvidia.com/cuda/gpus) for your device, such as `87` for Orin, `110` for Thor or `120` for desktop Blackwell. Link `vstab_cuda` and include `vstab_cuda.hpp`.

Construct `vstab::gpu::Pipeline(width, height, format, stream)` for robust smoothing. Pass `false` before `stream` for pair relaxation. Even sizes from 256×128 through 8192×8192 are supported subject to device memory. Use disjoint device `Image` surfaces and a device `Result`. Output dimensions shrink by 64 on each axis.

Call `push` per frame and `flush` until false. Consume on the same stream or synchronize via a recorded CUDA event. Synchronize before destroying the pipeline or freeing device buffers. For [Jetson NvBufSurface](https://docs.nvidia.com/jetson/archives/r35.2.1/ApiReference/group__ds__aaa.html), synchronize producer fences and pass pitch-linear device pointers. Copy block-linear or CUDA array surfaces into reusable pitch-linear planes when needed.

## Run the browser demo locally

From the repository root, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory web` and open `http://127.0.0.1:8000/` on the same machine. For a phone or another device, use HTTPS for camera access. The [hosted demo](https://purrfec.com/vstab/) is ready to use.

## Freestanding WebAssembly

The build needs Clang 20, `wasm-ld`, WASI libc, libc++ headers and compiler builtins. On systems with the corresponding Debian packages, unpack them locally.

```sh
mkdir -p ../deps
(cd ../deps && apt-get download lld-20 wasi-libc libc++-18-dev-wasm32 libc++abi-18-dev-wasm32 libclang-rt-18-dev-wasm32 && \
 find . -maxdepth 1 -name '*.deb' -exec dpkg-deb -x {} sys \;)
unset SYS TEST_CORE PROFILE
bash bench/wasm.sh ../vstab.wasm
TEST_CORE=1 bash bench/wasm.sh ../test-core.wasm
node -e 'const m=new WebAssembly.Module(require("fs").readFileSync("../test-core.wasm")); console.log(new WebAssembly.Instance(m).exports.testCore())'
```

`testCore()` returns zero on success. Both build scripts use `../deps/sys/usr` by default. Set `SYS` to use a different sysroot. Run `bash web/build.sh` to rebuild the demo. The regular module and the demo module have zero imports. For stage timings, set `PROFILE=1` for both `bench/wasm.sh` and `node bench/wasm.mjs`. The instrumented benchmark imports `env.now`, a microsecond clock.

- `setup(w, h, format, robust)` accepts 66–8192 pixels per axis and returns the input offset, or zero for invalid dimensions or format. Use 0 for Gray8, 1 for BGR24, 2 for BGRA32, 3 for RGBA32 or 4 for NV12. Pack each plane tightly. NV12 requires even dimensions and Y followed by UV. Pass 1 for robust smoothing.
- The browser module also exports `setupRGBA(w, h, robust, crop)`. Choose a crop from 16 to 48 pixels per edge. Both dimensions must exceed twice the crop.
- `step(0)` pushes and `step(1)` flushes. Return values 0, 1 and 2 mean no frame, output without valid motion and output with valid motion.
- `output()` returns the cropped image offset. `params()` points to eight doubles giving the measurement and correction in `A, B, TX, TY` order. Refresh typed-array views after calls that may grow memory.
