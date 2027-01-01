#include "vstab.hpp"
#include <cstdio>
#include <chrono>
#include <cstdlib>
using namespace vstab;
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
    int count = argc > 1 ? std::atoi(argv[1]) : 60;
    std::puts("width,height,format,n,pyramid_us,key_us,phase_us,solve_us,smooth_us,warp_us,total_us,"
              "storage_bytes,valid");
    for (int w : {1280, 1920, 3840})
        for (auto fmt : {Format::BGR24, Format::NV12, Format::RGBA32, Format::Gray8}) {
            int h = w * 9 / 16, pitch = 4 * (w + 32);
            std::vector<uint8_t> data(size_t(pitch) * (h + h / 2));
            unsigned s = 1;
            for (auto& v : data)
                v = (s = 1664525 * s + 1013904223) >> 24;
            Frame frame{data.data(), w, h, size_t(pitch), fmt, data.data() + pitch * h, size_t(pitch)};
            Stream stream;
            Timings base;
            Output out;
            Clock::time_point start;
            int valid = 0;
            for (int i = -16; i < count; ++i) {
                int offset = std::abs((i + 16) % 16 - 8) * 2;
                frame.data = data.data() + offset * frame.channels();
                frame.uv = data.data() + pitch * h + offset;
                if (i == 0) {
                    base = stream.timings();
                    start = Clock::now();
                }
                bool ok = stream.push(frame, out);
                if (i >= 0 && ok && out.valid)
                    ++valid;
            }
            double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / count;
            auto t = stream.timings();
            std::printf("%d,%d,%s,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%zu,%d\n", w, h,
                        fmt == Format::BGR24    ? "BGR"
                        : fmt == Format::NV12   ? "NV12"
                        : fmt == Format::RGBA32 ? "RGBA"
                                                : "Gray",
                        count, (t.pyramid - base.pyramid) / count, (t.key - base.key) / count,
                        (t.phase - base.phase) / count, (t.solve - base.solve) / count,
                        (t.smooth - base.smooth) / count, (t.warp - base.warp) / count, us,
                        stream.storageBytes(), valid);
            std::fflush(stdout);
        }
}
