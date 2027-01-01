#pragma once
#include "vstab.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace test_util {

[[maybe_unused]] inline void require(bool ok) {
    if (!ok)
        std::abort();
}

[[maybe_unused]] inline int reflect101(int i, int n) {
    if (n <= 1)
        return 0;
    const int period = 2 * (n - 1);
    i %= period;
    if (i < 0)
        i += period;
    return i >= n ? period - i : i;
}

struct Image {
    int width = 0, height = 0;
    vstab::Format format = vstab::Format::Gray8;
    int ch = 1;
    size_t pitch = 0, uvPitch = 0;
    std::vector<uint8_t> data, uv;

    Image() = default;
    Image(int w, int h, vstab::Format fmt = vstab::Format::Gray8, uint8_t init = 0, size_t pad = 0)
        : width(w), height(h), format(fmt) {
        vstab::Frame probe{nullptr, w, h, 0, fmt};
        ch = probe.channels();
        pitch = size_t(w * ch) + pad;
        data.assign(pitch * size_t(h), init);
        if (fmt == vstab::Format::NV12) {
            uvPitch = size_t(w) + pad;
            uv.assign(uvPitch * size_t(h / 2), 128);
        }
    }

    vstab::Frame frame() const {
        return {data.data(), width, height, pitch, format,
                format == vstab::Format::NV12 ? uv.data() : nullptr, uvPitch};
    }

    vstab::Target target() {
        return {data.data(), pitch, format == vstab::Format::NV12 ? uv.data() : nullptr, uvPitch};
    }

    vstab::Frame subview(int x0, int y0, int w, int h) const {
        require(x0 >= 0 && y0 >= 0 && x0 + w <= width && y0 + h <= height);
        const uint8_t* uvPtr = nullptr;
        if (format == vstab::Format::NV12) {
            require(((x0 | y0 | w | h) & 1) == 0);
            uvPtr = uv.data() + size_t(y0 / 2) * uvPitch + size_t(x0);
        }
        return {data.data() + size_t(y0) * pitch + size_t(x0 * ch), w, h, pitch, format, uvPtr, uvPitch};
    }

    void fill(uint8_t val, uint8_t uvVal = 128) {
        std::fill(data.begin(), data.end(), val);
        std::fill(uv.begin(), uv.end(), uvVal);
    }

    uint8_t& at(int x, int y, int c = 0) { return data[size_t(y) * pitch + size_t(x * ch + c)]; }
    uint8_t at(int x, int y, int c = 0) const { return data[size_t(y) * pitch + size_t(x * ch + c)]; }
};

[[maybe_unused]] inline void fillRandom(Image& img, uint32_t seed) {
    auto next = [&]() -> uint8_t {
        seed += 0x9e3779b9u;
        uint32_t z = seed;
        z = (z ^ (z >> 16)) * 0x85ebca6bu;
        z = (z ^ (z >> 13)) * 0xc2b2ae35u;
        return uint8_t((z ^ (z >> 16)) >> 24);
    };
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width * img.ch; ++x)
            img.data[size_t(y) * img.pitch + size_t(x)] = next();
    if (img.format == vstab::Format::NV12)
        for (int y = 0; y < img.height / 2; ++y)
            for (int x = 0; x < img.width; ++x)
                img.uv[size_t(y) * img.uvPitch + size_t(x)] = next();
}

[[maybe_unused]] inline void gaussianBlur(Image& img, double sigma) {
    const int radius = std::max(1, int(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(size_t(2 * radius + 1));
    double norm = 0.0;
    for (int k = -radius; k <= radius; ++k) {
        kernel[size_t(k + radius)] = std::exp(-0.5 * (k * k) / (sigma * sigma));
        norm += kernel[size_t(k + radius)];
    }
    for (double& w : kernel)
        w /= norm;

    std::vector<double> temp(size_t(img.width * img.height * img.ch));
    for (int y = 0; y < img.height; ++y) {
        for (int x = 0; x < img.width; ++x) {
            for (int c = 0; c < img.ch; ++c) {
                double sum = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    int sx = reflect101(x + k, img.width);
                    sum += kernel[size_t(k + radius)] * img.at(sx, y, c);
                }
                temp[size_t((y * img.width + x) * img.ch + c)] = sum;
            }
        }
    }
    for (int y = 0; y < img.height; ++y) {
        for (int x = 0; x < img.width; ++x) {
            for (int c = 0; c < img.ch; ++c) {
                double sum = 0.0;
                for (int k = -radius; k <= radius; ++k) {
                    int sy = reflect101(y + k, img.height);
                    sum += kernel[size_t(k + radius)] * temp[size_t((sy * img.width + x) * img.ch + c)];
                }
                img.at(x, y, c) = uint8_t(std::clamp(std::nearbyint(sum), 0.0, 255.0));
            }
        }
    }
}

[[maybe_unused]] inline Image warpReflect101(const Image& src, const SimilarityTransform& forward) {
    Image dst(src.width, src.height, src.format);
    const SimilarityTransform inv = forward.inverse();
    const double cx = src.width * 0.5, cy = src.height * 0.5;
    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            const Point q = inv.warp({double(x), double(y)}, cx, cy);
            const int u0 = int(std::floor(q.x)), v0 = int(std::floor(q.y));
            const double fx = q.x - u0, fy = q.y - v0;
            const int x0 = reflect101(u0, src.width), x1 = reflect101(u0 + 1, src.width);
            const int y0 = reflect101(v0, src.height), y1 = reflect101(v0 + 1, src.height);
            for (int c = 0; c < src.ch; ++c) {
                const double top = (1.0 - fx) * src.at(x0, y0, c) + fx * src.at(x1, y0, c);
                const double bot = (1.0 - fx) * src.at(x0, y1, c) + fx * src.at(x1, y1, c);
                const double val = (1.0 - fy) * top + fy * bot;
                dst.at(x, y, c) = uint8_t(std::clamp(std::nearbyint(val), 0.0, 255.0));
            }
        }
    }
    return dst;
}

[[maybe_unused]] inline Image shiftWrap(const Image& src, int dx, int dy) {
    Image dst(src.width, src.height, src.format);
    auto wrap = [](int i, int n) {
        int r = i % n;
        return r < 0 ? r + n : r;
    };
    for (int y = 0; y < src.height; ++y) {
        const int sy = wrap(y - dy, src.height);
        for (int x = 0; x < src.width; ++x) {
            const int sx = wrap(x - dx, src.width);
            for (int c = 0; c < src.ch; ++c)
                dst.at(x, y, c) = src.at(sx, sy, c);
        }
    }
    return dst;
}

[[maybe_unused]] inline bool framesEqual(vstab::Frame a, vstab::Frame b) {
    if (a.width != b.width || a.height != b.height || a.format != b.format)
        return false;
    const size_t rowBytes = size_t(a.width * a.channels());
    for (int y = 0; y < a.height; ++y)
        if (std::memcmp(a.data + size_t(y) * a.pitch, b.data + size_t(y) * b.pitch, rowBytes) != 0)
            return false;
    if (a.format == vstab::Format::NV12) {
        for (int y = 0; y < a.height / 2; ++y)
            if (std::memcmp(a.uv + size_t(y) * a.uvPitch, b.uv + size_t(y) * b.uvPitch, size_t(a.width)) != 0)
                return false;
    }
    return true;
}

} // namespace test_util
