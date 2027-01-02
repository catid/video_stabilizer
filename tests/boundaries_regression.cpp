#include "test_helpers.hpp"
#include <stdexcept>

using test_util::require;
using namespace vstab;

static void edges(int w, int h) {
    // No readable padding after the last pixel. Both strides are odd.
    const size_t pitch = w + 3, stride = w + 5;
    std::vector<uint8_t> src((h - 1) * pitch + w), dst((h - 1) * stride + w, 0xa5);
    unsigned seed = 37;
    for (auto& v : src)
        v = (seed = 1664525 * seed + 1013904223) >> 24;
    Frame f{src.data(), w, h, pitch};
    Target d{dst.data(), stride};
    for (auto filter : {Filter::Bilinear, Filter::Lanczos2}) {
        require(warp(f, d, {}, 0, filter));
        for (int y = 0; y < h; ++y) {
            require(!std::memcmp(src.data() + y * pitch, dst.data() + y * stride, w));
            if (y + 1 < h)
                require(dst[y * stride + w] == 0xa5);
        }
    }
    require(warp(f, d, {0, 0, -.5, -.5}));
    require(dst.back() == (src.back() + 2) / 4);
    require(!warp(f, d, {-1, 1e-8, 0, 0}));
    require(!warp(f, d, {0, 0, 1e100, 0}));
    Aligner aligner;
    SimilarityTransform t;
    require(!aligner.align(f, t));
    require(aligner.align(f, t));
    require(t.maxCornerDisplacement(w, h) < .05);
}

int main() {
    edges(2050, 98);
    edges(3840, 2160);
    SimilarityTransform t{.125, -.25, 8, 16};
    Point p{1e12 + 64, -1e12 + 32};
    auto q = t.warp(p, 1e12, -1e12);
    require(t.inverse().warp(q, 1e12, -1e12).distance(p) < .001);
    if constexpr (sizeof(size_t) == 4) {
        uint8_t byte = 0;
        Frame f{&byte, 16384, 16384, 16384};
        VideoAlignerParams params;
        params.pyramid_min_width = f.width;
        Aligner aligner;
        require(!aligner.align(f, t, params) && !aligner.storageBytes());
        VideoStabilizerParams config;
        config.lag = 15;
        Stream stream(config);
        Output out;
        try {
            stream.push(f, out);
            require(false);
        } catch (const std::length_error&) {
            require(stream.pending() == 0);
        }
    }
}
