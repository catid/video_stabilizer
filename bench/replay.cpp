// Feed tightly packed BGR, RGBA or NV12 frames via stdin. Validation and IO are outside timers.
#include "clip.hpp"
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace vstab;
using Clock = std::chrono::steady_clock;
static void transform(SimilarityTransform t) {
    std::printf(",%.17g,%.17g,%.17g,%.17g", t.A, t.B, t.TX, t.TY);
}
int main(int argc, char** argv) {
    if (argc < 3)
        return 2;
    VideoStabilizerParams p;
    if (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))
        return 2;
    char* end;
    long frames = std::strtol(argv[2], &end, 10);
    if (*end || frames < 1 || frames > INT_MAX - p.lag)
        return 2;
    if (*argv[1] == '0') {
        p.smoother_mode = SmootherMode::Default;
        p.smoother_sigma = 0;
    }
    int w = 1280, h = 720, n = int(frames), c = p.crop_pixels;
    int delivered = 0, borders = 0, misses = 0;
    double total = 0;
    Stream stream(p);
    auto type = clip::format();
    bool nv = type == Format::NV12;
    int channels = nv ? 1 : type == Format::BGR24 ? 3 : 4;
    std::vector<std::vector<uint8_t>> ring(p.lag + 1,
                                           std::vector<uint8_t>(w * h * channels + (nv ? w * h / 2 : 0)));
    std::puts("i,matched,a,b,tx,ty,valid,ca,cb,cx,cy,excursion");
    for (int i = 0; i < n + p.lag; ++i) {
        auto& b = ring[i % ring.size()];
        if (i < n && std::fread(b.data(), 1, b.size(), stdin) != b.size())
            return 3;
        Output o;
        auto begin = Clock::now();
        bool ok = i < n ? stream.push(clip::frame(b.data(), w, h, type), o, i * .02) : stream.flush(o);
        total += std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
        if (!ok)
            continue;
        if (o.index != uint64_t(delivered++) || o.timestamp != o.index * .02)
            return 4;
        auto t = o.correction;
        double exc = clip::excursion(t, w, h, c, nv);
        misses += o.index && !o.valid;
        borders += exc > 1e-9;
        std::printf("%d,%d", int(o.index), int(o.valid));
        transform(o.measurement);
        std::printf(",%d", int(o.valid));
        transform(t);
        std::printf(",%.12g\n", exc);
        if (!(delivered % 2000))
            std::fflush(stdout);
    }
    auto s = stream.timings();
    std::fprintf(stderr, "%s,%s,%d,%d,%d,-1,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%zu\n",
                 argc > 3 ? argv[3] : "clip", argv[1], delivered, misses, borders,
                 s.pyramid / n, s.key / n, s.phase / n, s.solve / n, s.smooth / n, s.warp / n, total / n,
                 stream.storageBytes());
    return delivered != n || borders;
}
