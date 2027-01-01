#pragma once
#include "vstab.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdio>

namespace clip {
inline vstab::Format format() {
    const char* s = std::getenv("VSTAB_FORMAT");
    if (!s || !std::strcmp(s, "bgr24"))
        return vstab::Format::BGR24;
    if (!std::strcmp(s, "rgba"))
        return vstab::Format::RGBA32;
    if (!std::strcmp(s, "nv12"))
        return vstab::Format::NV12;
    std::fputs("Use bgr24, rgba or nv12\n", stderr);
    std::exit(2);
}
inline vstab::Frame frame(const uint8_t* data, int w, int h, vstab::Format type) {
    vstab::Frame f{data, w, h, 0, type};
    f.pitch = w * f.channels();
    if (type == vstab::Format::NV12) {
        f.uv = data + w * h;
        f.uvPitch = w;
    }
    return f;
}
// In luma coordinates the first centered UV sample is at (0.5, 0.5).
inline double excursion(const SimilarityTransform& correction, int w, int h, int crop, bool nv) {
    const auto pull = correction.inverse();
    double exc = -1e10;
    for (int plane = 0; plane <= int(nv); ++plane) {
        double d = plane * .5;
        for (double x : {crop + d, w - 1 - crop - d})
            for (double y : {crop + d, h - 1 - crop - d}) {
                auto q = pull.warp({x, y}, w * .5, h * .5);
                exc = std::max({exc, d - q.x, d - q.y, q.x - w + 1 + d, q.y - h + 1 + d});
            }
    }
    return exc;
}
} // namespace clip
