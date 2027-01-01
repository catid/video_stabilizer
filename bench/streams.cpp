// Four independent copies of the bench/cpu.cpp workload. Time one shared interval.
#include "vstab.hpp"
#include <array>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace vstab;

static void measure(int w, Format format) {
    constexpr int workers = 4, frames = 120;
    const int h = w * 9 / 16;
    const size_t pitch = 4 * (w + 32);
    Clock::time_point start, finish;
    std::array<Timings, workers> stages{};
    std::barrier ready(workers, [&]() noexcept { start = Clock::now(); });
    std::barrier done(workers, [&]() noexcept { finish = Clock::now(); });
    auto run = [&](int worker) {
        std::vector<uint8_t> pixels(pitch * (h + h / 2));
        unsigned seed = 1;
        for (auto& v : pixels)
            v = (seed = 1664525 * seed + 1013904223) >> 24;
        Stream stream;
        Frame frame{pixels.data(), w, h, pitch, format, pixels.data() + pitch * h, pitch};
        Output out;
        Timings base;
        for (int i = -16; i < frames; ++i) {
            int dx = std::abs((i + 16) % 16 - 8) * 2;
            frame.data = pixels.data() + dx * frame.channels();
            frame.uv = pixels.data() + pitch * h + dx;
            if (i == 0) {
                base = stream.timings();
                ready.arrive_and_wait();
            }
            bool ok = stream.push(frame, out);
            if (i >= 0 && (!ok || !out.valid))
                std::abort();
        }
        done.arrive_and_wait();
        auto t = stream.timings();
        stages[worker] = {t.pyramid - base.pyramid, t.key - base.key, t.phase - base.phase,
                          t.solve - base.solve, t.smooth - base.smooth, t.warp - base.warp};
    };
    std::array<std::thread, workers> threads;
    for (int i = 0; i < workers; ++i)
        threads[i] = std::thread(run, i);
    for (auto& t : threads)
        t.join();

    double us = std::chrono::duration<double, std::micro>(finish - start).count();
    std::printf("%d,%d,%s,%d,%d,%.2f", w, h, format == Format::NV12 ? "NV12" : "BGR",
                workers, frames, us);
    for (auto field : {&Timings::pyramid, &Timings::key, &Timings::phase,
                       &Timings::solve, &Timings::smooth, &Timings::warp}) {
        double sum = 0;
        for (auto& t : stages)
            sum += t.*field;
        std::printf(",%.2f", sum / (workers * frames));
    }
    std::puts("");
}

int main() {
    std::puts("width,height,format,workers,n,elapsed_us,pyramid_us,key_us,phase_us,solve_us,smooth_us,warp_us");
    for (int w : {1280, 1920, 3840})
        for (auto f : {Format::BGR24, Format::NV12})
            measure(w, f);
}
