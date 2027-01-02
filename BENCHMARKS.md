# Video stabilization benchmarks

On synthetic **4K NV12** video, one Zen 5 AVX-512 thread processed **170 FPS** and one Grace NEON thread processed **98 FPS**. CUDA reached **3,125 FPS** with device-resident frames and **1,309 FPS** including the PCIe round trip.

## Throughput

![Synthetic frame rates with a 60 FPS reference](docs/charts/vstab_throughput_by_arch.png)

Each cell shows **NV12 / BGR24** in FPS, rounded from the median of three runs. The [120 timed samples](results/throughput.csv) cover 40 configurations. A dash marks an unmeasured size.

| Backend | 1280×720 | 1920×1080 | 3840×2160 |
|---|---:|---:|---:|
| Zen 5 · AVX-512 | 2,023 / 1,568 | 898 / 613 | 170 / 128 |
| Zen 5 · AVX2 | 1,495 / 1,158 | 692 / 492 | 136 / 105 |
| Grace · NEON | 881 / 669 | 411 / 317 | 98 / 75 |
| Grace · NEON, 4 streams | 2,323 / 1,782 | 1,032 / 789 | 218 / 176 |
| WebAssembly · SIMD128 on Node V8 | 813 / 630 | 370 / 279 | — |
| CUDA · device resident | 6,928 / 7,128 | 5,912 / 6,215 | 3,125 / 2,988 |
| CUDA · PCIe round trip | 4,468 / 3,835 | 3,301 / 2,511 | 1,309 / 836 |

CPU and WebAssembly use one thread except for the four-stream Grace run. On Grace, **four workers shared three cores** and processed 480 frames over one timed interval. Their combined throughput was **2.23×–2.66×** the single-stream rate across the six format and size combinations. Aggregate FPS does not measure individual stream latency.

Each driver warms up with 16 frames and excludes codecs from the timer. The runs use `RobustLinear`, ten frames of lookahead and a 32 px crop per edge. The input layouts and timed work differ by backend.

- **Native CPU** times 120 pushes per stream. [The driver](bench/cpu.cpp) shifts a pitched pseudorandom image in two-pixel steps and records stage timings.
- **WebAssembly** uses the same shift pattern on packed input. Node 24.8.0 times 120 `step(0)` calls, excluding the copy into linear memory. The [timing harness](#webassembly) runs on V8.
- **CUDA** times 240 pushes with CUDA events on one Blackwell GPU stream. [The driver](bench/gpu.cpp) alternates two images offset by two pixels. The resident path times device work. The PCIe path adds an upload from pinned host memory and a download of the cropped output. Motion and pixel checks run outside the timers.

## CPU stages

![CPU time per frame split by processing stage](docs/charts/vstab_stage_breakdown.png)

Each bar uses the run with the median total time. The pyramid and feature timers share downsampling work on alternating frames, so the figure adds `pyramid_us` and `key_us`. The next stages are FFT correlation, sparse KLT refinement and warp. **Other** is the measured total minus these four groups, including input copies and smoothing. In the four-stream CSV rows, stage times average over individual workers and include scheduling delays. They cannot be summed to obtain the reciprocal aggregate rate.

## Real video

The [demo](docs/demo/example_side_by_side.mp4) uses a continuous drone shot from [Pont Eiffel à Dabou by Ebe Junior](https://commons.wikimedia.org/wiki/File:Pont_Eiffel_%C3%A0_Dabou.webm), released under [CC0](docs/demo/LICENSE.txt). We tested a 6.6-second, 720p30 excerpt with simulated roll and translation. The video comparison shows the first 5.4 seconds before the source fades. The measurements cover the full input.

![Input and stabilized motion on the drone test, with the applied correction](docs/charts/vstab_stability_quality.png)

| Metric | Original | Stabilized | Change |
|---|---:|---:|---:|
| KLT residual RMS | 14.71 px | 3.03 px | −79.4% |
| Translation jerk RMS | 36.70 px/frame³ | 3.41 px/frame³ | −90.7% |

One Zen 5 AVX-512 thread processed the NV12 clip at **785 FPS**. The median was **1274.296 µs/frame** across three replays (1273.011, 1274.296 and 1277.175 µs/frame). We timed `push` and `flush` from startup through draining, excluding decoding and I/O.

The stream emitted **all 198 frames in order**. **Zero frames** exposed a border. The border check maps the cropped corners of both luma and chroma planes back into the source, allowing 1e−9 px of rounding error.

The stabilizer reported 20 tracking misses during the fade to black. Independent KLT tracking yielded **175 of 197** usable frame pairs across both views. The shaded region marks the missing pairs. The crop check covers every frame, including the fade.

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

The full 198-frame input with simulated vibration must be supplied separately. Verify its SHA-256 against the [clip record](results/stability_clips.csv). The [854×480 browser sample](web/LICENSE_SAMPLE.txt) contains 165 frames and serves as a smoke test.

Run the [native CPU recipe](#native-cpu) for AVX-512 first. Build `stabilize_pipe` in the same directory as `replay` so both use the same compiler flags. The scoring script requires FFmpeg, ffprobe, NumPy and the Python `cv2` module.

```sh
cmake --build build-avx512 --target stabilize_pipe
taskset -c 20 python3 -B bench/scripts/score_clips.py shaky_drone_720p.mp4 build-avx512/replay build-avx512/stabilize_pipe samples/scores
```

## Reproduce the timings

Run each block from the source root on compatible hardware. Adjust the example Linux CPU IDs to select idle cores on each host. Collect the output files under `samples/`.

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

The [timing harness](results/wasm_module.csv) supplies the Node throughput results. The [browser demo](web/vstab.wasm) also exports `setupRGBA` for adjustable cropping and `testCore` for its embedded regression check.

| Module | Build script | Bytes | KiB | Imports |
|---|---|---:|---:|---:|
| Timing harness | `bench/wasm.sh` | 127,058 | 124.1 | 0 |
| Browser demo | `web/build.sh` | 137,330 | 134.1 | 0 |

Both modules build locally with Ubuntu Clang and LLD 20.1.8, WASI libc, and LLVM 18 libc++ and compiler-rt. The local builds match the recorded harness and bundled demo by size and SHA-256.

- Timing harness `53ebce101afda552a41ec734f44bcd1d1323ffe53110096f1126eb6a0af009e3`
- Browser demo `78fcd74ab595186cbb74b822f1d6297d81b940d6c8c9cc9ad30da1755999a758`

[Prepare the WASI sysroot](docs/usage.md#freestanding-webassembly). The temporary Node driver passes `1` as the fourth argument to `setup` for robust smoothing and runs only the two measured sizes.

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

Combine the six sets of samples with `python3 -B bench/scripts/collect.py samples samples/throughput.csv`. To redraw the three charts from the CSVs in `results/`, install Matplotlib and run the following command.

```sh
python3 -B -W error::UserWarning bench/scripts/plot_benchmarks.py
```
