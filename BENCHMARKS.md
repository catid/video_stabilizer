# Video stabilization benchmarks

At **4K NV12**, one Zen 5 thread processed **158 FPS** and one Grace thread processed **84 FPS**. The CUDA pipeline processed **3,125 FPS** with device-resident frames and **1,309 FPS** including transfers in both directions.

## Throughput

![Synthetic frame rates with a 60 FPS reference](docs/charts/vstab_throughput_by_arch.png)

Each cell shows **NV12 / BGR24** in FPS, rounded from the median of three runs. A dash marks an unmeasured size. [All 120 timed samples](results/throughput.csv) include the full frame count per stream.

| Backend | 1280×720 | 1920×1080 | 3840×2160 |
|---|---:|---:|---:|
| Zen 5 · AVX-512 | 1,761 / 1,426 | 819 / 578 | 158 / 120 |
| Zen 5 · AVX2 | 1,412 / 1,125 | 647 / 472 | 132 / 102 |
| Grace · NEON | 755 / 514 | 349 / 240 | 84 / 58 |
| Grace · NEON, 4 streams | 2,011 / 1,410 | 907 / 625 | 198 / 144 |
| WebAssembly · SIMD128 | 754 / 565 | 352 / 253 | — |
| CUDA · device resident | 6,928 / 7,128 | 5,912 / 6,215 | 3,125 / 2,988 |
| CUDA · PCIe round trip | 4,468 / 3,835 | 3,301 / 2,511 | 1,309 / 836 |

The CPU and WebAssembly rows use one thread except for the explicit four-stream run. On Grace, **four independent workers shared three physical cores**. They processed 480 frames over a common wall-clock interval, reaching 2.34×–2.74× the single-stream rate. The reciprocal of aggregate FPS describes throughput. It does not measure individual stream latency.

All runs use `RobustLinear`, 10 frames of lookahead and a 32 px crop on every edge. Timings exclude video codecs. Each synthetic driver warms up with 16 frames. The synthetic motion patterns and memory layouts differ, so these rates describe the specific pipelines below.

- **Native CPU** uses GCC 13.3, Release with profiling, and 120 pushes per stream. [The workload](bench/cpu.cpp) shifts a pitched pseudorandom image in two-pixel steps. A Ryzen Threadripper 9980X ran both x86 builds. NVIDIA Grace ran the ARMv8.0-A NEON build.
- **WebAssembly** runs the same shift pattern on packed input, timing 120 `step(0)` calls in Node 24.8.0 on the 9980X. Copying input into linear memory is outside the timer. The [measurement record](results/wasm_module.csv) identifies the exact module by size and digest. See [WebAssembly builds](#webassembly) for sizes and exports.
- **Opt-in CUDA** uses CUDA 13.5 on one idle RTX PRO 6000 Blackwell Max-Q GPU. [The driver](bench/gpu.cpp) alternates two images shifted by two pixels and times 240 pushes with CUDA events on one stream. The PCIe path includes pinned host input, upload, processing and cropped output download. The resident path times device work. Motion and pixel checks run outside the timers.

## CPU stages

![CPU time per frame split by processing stage](docs/charts/vstab_stage_breakdown.png)

Each bar uses the run with the median total time. The pyramid and feature timers share downsampling work on alternating frames, so the figure adds `pyramid_us` and `key_us`. The next stages are FFT correlation, sparse KLT refinement and warp. **Other** is the measured total minus these four groups, including input copies and smoothing. In the four-stream CSV rows, stage times average over individual workers and include scheduling delays. They cannot be summed to obtain the reciprocal aggregate rate.

## Real video

The [demo](docs/demo/example_side_by_side.mp4) uses a continuous drone shot from [Pont Eiffel à Dabou by Ebe Junior](https://commons.wikimedia.org/wiki/File:Pont_Eiffel_%C3%A0_Dabou.webm), released under [CC0](docs/demo/LICENSE.txt). We tested a 6.6-second, 720p30 excerpt with simulated roll and translation. The video comparison shows the first 5.4 seconds before the source fades. The measurements cover the full input.

![Input and stabilized motion on the drone test, with the applied correction](docs/charts/vstab_stability_quality.png)

| Metric | Original | Stabilized | Change |
|---|---:|---:|---:|
| KLT residual RMS | 14.71 px | 3.03 px | −79.4% |
| Translation jerk RMS | 36.70 px/frame³ | 3.42 px/frame³ | −90.7% |

One Zen 5 AVX-512 thread processed **720 FPS** on this NV12 input. This is the median of three replays timing `push` and `flush`, including startup and excluding decoding and I/O. All **198 frames** were emitted in order. **Zero frames** exposed unsupported borders. The geometric check maps the cropped corners of both luma and chroma planes back into the source, allowing 1e−9 px of rounding error.

The stabilizer reported 20 tracking misses during the fade to black. The independent KLT check found **175 of 197** frame pairs usable in both views. The shaded region shows the missing pairs. A source fade can produce dark pixels inside a fully supported crop.

### How motion is measured

We tracked the central 1216×656 input crop and the actual rendered output independently. For each step, pyramidal Lucas–Kanade tracking follows up to 200 corners at half resolution. RANSAC fits translation, rotation and uniform scale in full-resolution coordinates. We require at least 12 inliers and 40% support within 3 px. A step must pass in both views.

- **KLT residual** measures rapid changes in motion. Subtract the centered 11-step mean of each fitted transform and compute RMS displacement at four points offset by ±304 and ±164 px from the center. There were 165 complete windows.
- **Translation jerk** uses the second difference of the two-dimensional frame steps, equivalent to the third difference of accumulated translations. There were 173 complete triples.

[Clip scores, timings and input digest](results/stability_clips.csv) · [Per-frame fits, corrections and crop checks](results/drone_motion.csv)

### Replay the bundled sample

Build `replay` with `-DVSTAB_BENCH=ON` and `-DVSTAB_PROFILE=ON`. From the source root, run the following smoke test with FFmpeg. It scales the browser sample to the driver’s 1280×720 input and writes one row per frame to `build/sample/drone.csv`.

```sh
cmake -S . -B build -DVSTAB_BENCH=ON -DVSTAB_PROFILE=ON
cmake --build build --target replay
VSTAB_FORMAT=nv12 bash bench/replay.sh build/replay build/sample 1
```

### Reproduce the clip scores

Use the prepared 720p30 input identified by SHA-256 in the clip CSV. The input includes simulated vibration and differs from the unmodified Wikimedia download. The repository includes the comparison encodes and a [165-frame 854×480 browser sample](web/LICENSE_SAMPLE.txt). The 198-frame benchmark input must be supplied separately. First run the [native CPU recipe](#native-cpu) for AVX-512. Link the [pipe example](examples/stabilize_pipe.cpp) against the same optimized library as replay. Different compiler targets can change some interpolated pixels and the resulting KLT scores. Only the independent scoring script needs FFmpeg with ffprobe, NumPy and the Python `cv2` module. The measurements used FFmpeg 6.1.1, NumPy 2.2.2 and `cv2` 4.12.

```sh
c++ -std=c++17 -O3 -I. examples/stabilize_pipe.cpp build-avx512/libvstab_core.a -o build-avx512/stabilize_pipe
taskset -c 20 python3 -B bench/scripts/score_clips.py shaky_drone_720p.mp4 build-avx512/replay build-avx512/stabilize_pipe results
```

## Reproduce the timings

Run each block from the source root on compatible hardware. Use a quiet CPU set for each process. The examples use Linux CPU IDs from the measurements. Collect the output files together under `samples/`. Use the same compiler flags and reserve the corresponding cores when repeating a run.

### Native CPU

Run the function definition on each CPU host. Use the first two calls on Zen 5 and the last call on Grace.

```sh
mkdir -p samples
measure_cpu() {
    cmake -S . -B "build-$1" -DCMAKE_BUILD_TYPE=Release -DVSTAB_PROFILE=ON -DVSTAB_BENCH=ON -DCMAKE_CXX_FLAGS="$2"
    cmake --build "build-$1" --target vstab_bench replay -j 2
    for i in 1 2 3; do
        taskset -c "$3" "build-$1/vstab_bench" 120 >"samples/$1-$i.csv"
    done
}
measure_cpu avx512 "-march=native -mprefer-vector-width=512" 20
measure_cpu avx2 "-march=x86-64-v3" 20
measure_cpu grace "-march=armv8-a" 12
```

On Grace, [the C++20 driver](bench/streams.cpp) starts all four streams after warm-up and stops the timer once all workers finish.

```sh
c++ -O3 -std=c++20 -march=armv8-a -pthread -I. bench/streams.cpp build-grace/libvstab_core.a -o build-grace/streams
for i in 1 2 3; do
    taskset -c 12-14 build-grace/streams >"samples/streams-$i.csv"
done
```

### WebAssembly

The timing harness and [browser demo](https://purrfec.com/vstab/) use separate modules. The demo exports `setupRGBA` for adjustable cropping and `testCore` for the embedded regression check. All four artifacts below have zero imports.

| Module | Source of byte count | Bytes | KiB |
| --- | --- | ---: | ---: |
| Timing harness | [Measured artifact](results/wasm_module.csv) | 123,576 | 120.7 |
| Timing harness | Local build with `bench/wasm.sh` | 126,376 | 123.4 |
| Browser demo | [Bundled module](web/vstab.wasm) | 132,097 | 129.0 |
| Browser demo | Local build with `web/build.sh` | 134,897 | 131.7 |

The local builds used Ubuntu Clang and LLD 20.1.8, WASI libc from the Ubuntu 24.04 packages and the LLVM 18 libc++ headers and compiler runtime. The recorded FPS applies to the module identified in the measurement CSV. Compare SHA-256 digests when reproducing the timings.

[Prepare the WASI sysroot](docs/usage.md#freestanding-webassembly). The temporary Node driver selects robust smoothing with `setup` argument 1 and restricts the run to the two measured sizes.

```sh
mkdir -p samples
unset PROFILE TEST_CORE
bash bench/wasm.sh vstab.wasm
sed 's/setup(w,h,format,0)/setup(w,h,format,1)/;s/1280,1920,3840/1280,1920/' bench/wasm.mjs >samples/node.mjs
for i in 1 2 3; do
    taskset -c 20 node samples/node.mjs vstab.wasm 120 >"samples/wasm-$i.csv"
done
```

### CUDA

Run on an idle GPU. Select its UUID to keep the CUDA device and the device checked by `nvidia-smi` aligned.

```sh
mkdir -p samples
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DVSTAB_ENABLE_CUDA=ON -DVSTAB_BENCH=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-gpu --target cuda_bench -j 2
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
for i in 1 2 3; do
    pids=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) || exit 1
    test -z "$pids" || exit 1
    taskset -c 16 build-gpu/cuda_bench 240 >"samples/gpu-$i.csv" 2>"samples/gpu-stages-$i.csv"
    sleep 2
done
```

With all six sets of samples in one folder, run `python3 -B bench/scripts/collect.py samples results/throughput.csv`. To redraw all three charts from the committed CSVs, install Matplotlib and run the following command. The published PNGs used Matplotlib 3.10.0.

```sh
python3 -B -W error::UserWarning bench/scripts/plot_benchmarks.py
```
