#include "vstab_cuda.hpp"
#include "clip.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <climits>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>
using namespace vstab::gpu;
static void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
struct Memory {
    cudaStream_t stream;
    unsigned char *src, *dst, *host, *out;
    Result *res, *result;
    int w, h, c;
    size_t input, output;
    Image in, render;
    Memory(int w, int h, int c) : w(w), h(h), c(c) {
        auto bytes = [&](size_t n) { return c == 1 ? n * 3 / 2 : n * c; };
        input = bytes(w * h);
        output = bytes((w - 64) * (h - 64));
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        ck(cudaMalloc(&src, input * 2));
        ck(cudaMalloc(&dst, output));
        ck(cudaMallocHost(&host, input * 2));
        ck(cudaMallocHost(&out, output));
        ck(cudaMalloc(&res, sizeof(Result)));
        ck(cudaMallocHost(&result, sizeof(Result)));
        in = {src, size_t(w * c), src + w * h * c, size_t(w)};
        render = {dst, size_t((w - 64) * c), dst + (w - 64) * (h - 64) * c, size_t(w - 64)};
    }
    ~Memory() {
        cudaFree(src);
        cudaFree(dst);
        cudaFree(res);
        cudaFreeHost(result);
        cudaFreeHost(host);
        cudaFreeHost(out);
        cudaStreamDestroy(stream);
    }
};
static void benchmark(int count, int w, int c) {
    int h = w * 9 / 16;
    auto fmt = c == 3 ? Format::BGR : c == 1 ? Format::NV12 : Format::RGBA;
    Memory m(w, h, c);
    Pipeline pipe(w, h, fmt, m.stream);
    unsigned z = 27;
    for (size_t i = 0; i < m.input; ++i)
        m.host[i] = (z = 1664525 * z + 1013904223) >> 24;
    for (int y = 0; y < h + (c == 1 ? h / 2 : 0); ++y)
        for (int x = 0; x < w * c; ++x)
            m.host[m.input + y * w * c + x] = m.host[y * w * c + (x + 2 * c) % (w * c)];
    ck(cudaMemcpyAsync(m.src, m.host, m.input * 2, cudaMemcpyHostToDevice, m.stream));
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    for (int transfer : {0, 1}) {
        for (int i = -16; i < count; ++i) {
            if (i == 0)
                ck(cudaEventRecord(a, m.stream));
            auto in = m.in;
            size_t off = (i & 1) * m.input;
            in.data += off;
            in.uv += off;
            if (transfer)
                ck(cudaMemcpyAsync(in.data, m.host + off, m.input, cudaMemcpyHostToDevice, m.stream));
            if (pipe.push(in, m.render, m.res) && transfer)
                ck(cudaMemcpyAsync(m.out, m.dst, m.output, cudaMemcpyDeviceToHost, m.stream));
        }
        ck(cudaEventRecord(b, m.stream));
        ck(cudaEventSynchronize(b));
        float time;
        ck(cudaEventElapsedTime(&time, a, b));
        ck(cudaMemcpy(m.result, m.res, sizeof(Result), cudaMemcpyDeviceToHost));
        auto t = m.result->measured;
        std::printf("%d,%d,%s,%s,%d,%.4f,%zu,%d,%.6f,%.6f\n", w, h,
                    c == 1   ? "NV12"
                    : c == 3 ? "BGR"
                             : "RGBA",
                    transfer ? "PCIe" : "resident", count, 1000 * time / count, pipe.storageBytes(),
                    m.result->valid, t.x, t.y);
        std::fflush(stdout);
        if (!m.result->valid || m.result->index != (1 + transfer) * (count + 16) - 11 ||
            std::abs(t.x - ((count & 1) ? 2 : -2)) > .5 || std::abs(t.y) > .5)
            throw std::runtime_error("Synthetic motion failed");
        ck(cudaMemcpy(m.out, m.dst, m.output, cudaMemcpyDeviceToHost));
        auto* input = m.host + ((count - 1) & 1) * m.input;
        auto corr = m.result->correction;
        std::vector<uint8_t> ref(m.output);
        auto type = c == 1 ? vstab::Format::NV12 : c == 3 ? vstab::Format::BGR24 : vstab::Format::RGBA32;
        if (!vstab::warp(
                {input, w, h, size_t(c * w), type, input + w * h * c, size_t(w)},
                {ref.data(), size_t((w - 64) * c), ref.data() + (w - 64) * (h - 64) * c, size_t(w - 64)},
                {corr.a, corr.b, corr.x, corr.y}, 32))
            throw std::runtime_error("CPU render failed");
        for (size_t i = 0; i < m.output; ++i)
            if (std::abs(m.out[i] - ref[i]) > 1)
                throw std::runtime_error("Device pixel parity failed");
    }
    ck(cudaEventDestroy(a));
    ck(cudaEventDestroy(b));
    if (count >= 10) {
        Events events;
        for (auto& e : events.stamp)
            ck(cudaEventCreate(&e));
        double total[5]{};
        for (int i = 0; i < 40; ++i) {
            auto input = m.in;
            input.data += (i & 1) * m.input;
            input.uv += (i & 1) * m.input;
            pipe.push(input, m.render, m.res, &events);
            ck(cudaEventSynchronize(events.stamp[5]));
            for (int j = 0; j < 5; ++j) {
                float ms;
                ck(cudaEventElapsedTime(&ms, events.stamp[j], events.stamp[j + 1]));
                total[j] += 1000 * ms / 40;
            }
        }
        std::fprintf(stderr, "%d,%d,%s", w, h, c == 1 ? "NV12" : c == 3 ? "BGR" : "RGBA");
        for (auto us : total)
            std::fprintf(stderr, ",%.3f", us);
        std::fputc('\n', stderr);
        for (auto e : events.stamp)
            ck(cudaEventDestroy(e));
    }
}

static void print(Motion m) {
    std::printf(",%.17g,%.17g,%.17g,%.17g", m.a, m.b, m.x, m.y);
}
static int replay(int n, bool robust, const char* name) {
    constexpr int w = 1280, h = 720;
    auto type = clip::format();
    bool nv = type == vstab::Format::NV12;
    int channels = nv ? 1 : type == vstab::Format::BGR24 ? 3 : 4;
    Memory m(w, h, channels);
    Pipeline pipe(w, h, nv ? Format::NV12 : channels == 3 ? Format::BGR : Format::RGBA, robust, m.stream);
    std::vector<std::vector<unsigned char>> ring(11, std::vector<unsigned char>(m.input));
    std::vector<unsigned char> expected(m.output);
    int borders = 0, bad = 0, misses = 0, worst = 0, delivered = 0;
    double total = 0;
    std::puts("i,matched,a,b,tx,ty,valid,ca,cb,cx,cy,excursion");
    for (int i = 0; i < n + 10; ++i) {
        if (i < n) {
            if (std::fread(m.host, 1, m.input, stdin) != m.input)
                return 3;
            std::memcpy(ring[i % 11].data(), m.host, m.input);
        }
        auto start = std::chrono::steady_clock::now();
        if (i < n)
            ck(cudaMemcpyAsync(m.src, m.host, m.input, cudaMemcpyHostToDevice, m.stream));
        bool ready = i < n ? pipe.push(m.in, m.render, m.res) : pipe.flush(m.render, m.res);
        if (ready) {
            ck(cudaMemcpyAsync(m.out, m.dst, m.output, cudaMemcpyDeviceToHost, m.stream));
            ck(cudaMemcpyAsync(m.result, m.res, sizeof(Result), cudaMemcpyDeviceToHost, m.stream));
        }
        ck(cudaStreamSynchronize(m.stream));
        total +=
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (!ready)
            continue;
        auto r = *m.result;
        if (r.index != delivered++)
            return 4;
        auto v = r.correction;
        SimilarityTransform t{v.a, v.b, v.x, v.y};
        double exc = clip::excursion(t, w, h, 32, nv);
        borders += exc > 1e-9;
        misses += r.index && !r.valid;
        if (!vstab::warp(clip::frame(ring[r.index % 11].data(), w, h, type),
                         {expected.data(), size_t(channels * (w - 64)),
                          expected.data() + channels * (w - 64) * (h - 64), size_t(w - 64)},
                         t, 32))
            return 5;
        int err = 0;
        for (size_t j = 0; j < m.output; ++j)
            err = std::max(err, std::abs(expected[j] - m.out[j]));
        worst = std::max(worst, err);
        bad += err > 1;
        std::printf("%d,%d", r.index, r.valid);
        print(r.measured);
        std::printf(",%d", r.valid);
        print(v);
        std::printf(",%.12g\n", exc);
    }
    std::fprintf(stderr, "%s,%d,%d,%d,%d,%d,%d,%.3f\n", name, robust, delivered, misses, borders, worst,
                 bad, total / n);
    return delivered != n || borders || bad;
}
static int parse(const char* s, int low, int high) {
    char* end;
    long x = std::strtol(s, &end, 10);
    if (*end || end == s || x < low || x > high)
        throw std::invalid_argument("Invalid benchmark argument");
    return int(x);
}
int main(int argc, char** argv) {
    ck(cudaSetDevice(0)); // first visible device
    if (argc >= 4)
        return replay(parse(argv[2], 1, INT_MAX - 10), parse(argv[1], 0, 1), argv[3]);
    std::puts("width,height,format,path,n,us,storage_bytes,valid,tx,ty");
    int count = argc > 1 ? parse(argv[1], 1, (INT_MAX - 82) / 2) : 100;
    if (count >= 10)
        std::fprintf(stderr, "width,height,format,pyramid_key_us,phase_us,solve_us,control_us,warp_us\n");
    for (int w : {1280, 1920, 3840}) {
        for (int c : {1, 3, 4})
            benchmark(count, w, c);
        if (count < 10)
            break;
    }
}
