#include "src/internal.hpp"
#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef __wasm__
extern size_t calls;
#else
static size_t calls;
#endif
#ifdef VSTAB_COUNT_C_ALLOC
extern "C" {
void* __real_malloc(size_t);
void* __real_calloc(size_t, size_t);
void* __real_realloc(void*, size_t);
void* __wrap_malloc(size_t n) {
    ++calls;
    return __real_malloc(n);
}
void* __wrap_calloc(size_t n, size_t size) {
    ++calls;
    return __real_calloc(n, size);
}
void* __wrap_realloc(void* p, size_t n) {
    ++calls;
    return __real_realloc(p, n);
}
}
#endif
#ifndef __wasm__
void* operator new(size_t n) {
    ++calls;
    if (void* p = std::malloc(n ? n : 1))
        return p;
    std::abort();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
#endif
static void check(bool b) {
    if (!b)
        std::abort();
}
// Compare the cropped paths against a per-pixel oracle with separate
// Q10 rounding for the column and row terms. Include padded tails.
static void testWarp(vstab::Frame in) {
    using namespace vstab;
    const int c = 32;
    const size_t pitch = in.pitch, uvPitch = in.uvPitch;
    std::vector<uint8_t> pixels(pitch * (in.height - 2 * c), 0xa5);
    std::vector<uint8_t> uv(uvPitch * (in.height / 2 - c), 0xa5);
    Target dst{pixels.data(), pitch, uv.data(), uvPitch};
    auto verify = [](SimilarityTransform t, int w, int h, int crop, int ch, const uint8_t* src,
                     const uint8_t* out, size_t step) {
        double r = 1 + t.A, d = 1 / (r * r + t.B * t.B), a = r * d, b = t.B * d;
        double x0 = t.TX - t.A * (w * .5) + t.B * (h * .5), y0 = t.TY - t.B * (w * .5) - t.A * (h * .5);
        double ox = -a * x0 - b * y0, oy = b * x0 - a * y0;
        auto q = [](double x) { return int(std::nearbyint(x * 1024)); };
        for (int y = crop; y < h - crop; ++y) {
            for (int x = crop; x < w - crop; ++x) {
                int X = (q(a * x) + q(b * y + ox) + 16) >> 5, Y = (q(-b * x) + q(a * y + oy) + 16) >> 5;
                int u = X >> 5, v = Y >> 5, fx = X & 31, fy = Y & 31;
                check(u >= 0 && v >= 0 && u + 1 < w && v + 1 < h);
                for (int l = 0; l < ch; ++l) {
                    auto p = src + v * step + u * ch + l;
                    int value = p[0] * (32 - fx) * (32 - fy) + p[ch] * fx * (32 - fy) +
                                p[step] * (32 - fx) * fy + p[step + ch] * fx * fy;
                    check(out[(x - crop) * ch + l] == ((value + 512) >> 10));
                }
            }
            for (size_t j = (w - 2 * crop) * ch; j < step; ++j)
                check(out[j] == 0xa5);
            out += step;
        }
    };
    // Exercise the one-row Q5 path, its tail and the full-pixel copy.
    for (double dx : {0., -.03125, .5, .96875}) {
        SimilarityTransform t{0, 0, dx, 0};
        check(warp(in, dst, t, c));
        verify(t, in.width, in.height, c, in.channels(), in.data, dst.data, pitch);
        if (in.format == Format::NV12) {
            t.TX *= .5;
            verify(t, in.width / 2, in.height / 2, c / 2, 2, in.uv, dst.uv, uvPitch);
        }
    }
    for (double k : {0., .0009, -.002, .008, -.03125, .029, -.0048828125, .00634765625}) {
        SimilarityTransform t{.3 * k, k, 3.015625, -4.015625};
        for (auto filter : {Filter::Bilinear, Filter::Lanczos2}) {
            if (filter == Filter::Lanczos2) {
                if (k != 0.)
                    continue;
                t = {};
            }
            check(warp(in, dst, t, c, filter));
            verify(t, in.width, in.height, c, in.channels(), in.data, dst.data, pitch);
            if (in.format == Format::NV12) {
                SimilarityTransform chroma{t.A, t.B, t.TX * .5 + (t.A - t.B) * .25,
                                           t.TY * .5 + (t.B + t.A) * .25};
                verify(chroma, in.width / 2, in.height / 2, c / 2, 2, in.uv, dst.uv, uvPitch);
            }
        }
    }
}
// The first sample has fx=fy=1 and horizontal sums 15 and 31.
// Rounding the vertical delta separately would give 1 instead of 0.
static void testVerticalRounding() {
    using namespace vstab;
    constexpr int w = 192, h = 128, crop = 32;
    std::vector<uint8_t> src(w * h), dst((w - 2 * crop) * (h - 2 * crop), 255);
    src[crop * w + crop + 1] = 15;
    src[(crop + 1) * w + crop] = 1;
    double p = 256. / 257;
    auto offset = [=](int n) { return (1 - p) * (crop - n * .5) - p / 32; };
    check(
        warp({src.data(), w, h, w}, {dst.data(), w - 2 * crop}, {p - 1, 0, offset(w), offset(h)}, crop));
    check(dst[0] == 0);
}

static void testPan() {
    using namespace vstab;
    VideoStabilizerParams p;
    check(p.smoother_mode == SmootherMode::RobustLinear && p.smoother_sigma == 3 && p.lambda == 4);
    std::vector<uint8_t> data(160 * 100, 101);
    Frame f{data.data(), 160, 100, 160};
    for (int sign : {-1, 1}) {
        for (int scenario : {0, 1, 2, 3, 4}) {
            Stream stream;
            Output out;
            int count = 0;
            auto read = [](void* context, Frame, SimilarityTransform& t) {
                t = *static_cast<SimilarityTransform*>(context);
                return true;
            };
            auto verify = [&] {
                check(out.index == size_t(count) && out.valid == (count != 0));
                check(std::abs(out.correction.TY) < 1e-8);
                double expected = (scenario == 1 || scenario == 3) && count == 16 ? -30 * sign : 0;
                check(std::abs(out.correction.TX - expected) < 1e-8);
                ++count;
            };
            for (int i = 0; i < 40; ++i) {
                int m = 1;
                if (i == 2 || i == 8 || i == 13 || (i >= 18 && i <= 20) || i == 38)
                    m = 2;
                if (i == 7 || i == 26 || i == 27)
                    m = 0;
                if (i == 28)
                    m = 3;
                SimilarityTransform t;
                if (scenario == 0)
                    t.TX = sign * 48 * m;
                else if (scenario == 1)
                    t.TX = sign * (i == 16 ? 30 : i == 17 ? -30 : 0);
                else if (scenario == 3)
                    t.TX = sign * (48 + (i == 16 ? 30 : i == 17 ? -30 : 0));
                else if (scenario == 4)
                    t.TX = sign * (i == 16 ? 48 : 24);
                else
                    t.TX = sign * 12;
                if (stream.push(f, out, {}, read, &t))
                    verify();
            }
            while (stream.flush(out))
                verify();
            check(count == 40);
        }
    }
}

// The 25% high-contrast inset produces the taller phase peak. The noisy
// background moves right and wins a majority of the 4x4 spatial votes.
static void testForeground() {
    using namespace vstab;
    constexpr int w = 320, h = 180;
    std::vector<uint8_t> a(w * h), b(w * h);
    unsigned seed = 512;
    auto random = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return int(seed >> 24);
    };
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int p = 128 + (random() % 7) - 3;
            a[y * w + x] = p;
            b[y * w + (x + 12) % w] = p + random() % 15 - 7;
        }
    }
    for (int y = h / 4; y < 3 * h / 4; ++y)
        for (int x = w / 4; x < 3 * w / 4; ++x)
            a[y * w + x] = b[y * w + x - 5] = random();
    for (double speed : {6., 12.}) {
        Phase phase;
        phase.init(w, h);
        Point d, prior{speed, 0};
        auto confidence = phase.shift({a.data(), w, h, w}, {b.data(), w, h, w}, 1, d, &prior);
        check(confidence > .1 && std::abs(d.x - 12) < .5 && std::abs(d.y) < .5);
    }
}

#ifdef __wasm__
extern "C" int testCore() {
#else
int main() {
#endif
    using namespace vstab;
    testPan();
    testVerticalRounding();
    testForeground();
    for (auto f : {Format::Gray8, Format::BGR24, Format::RGBA32, Format::BGRA32, Format::NV12}) {
        constexpr int w = 322, h = 178;
        std::vector<uint8_t> img((4 * w + 13) * h), uv((w + 7) * h / 2);
        unsigned s = 9;
        for (auto& v : img)
            v = (s = 1664525 * s + 1013904223) >> 24;
        for (auto& v : uv)
            v = (s = 1664525 * s + 1013904223) >> 24;
        Frame in{img.data(), w, h, 4 * w + 13, f, uv.data(), w + 7};
        testWarp(in);
        Stream stream;
        Output o;
        size_t before = 0;
        for (int i = 0; i < 40; ++i) {
            if (i == 15)
                before = calls;
            check(stream.push(in, o) == (i >= 10));
            if (i >= 10) {
                check(o.index == uint64_t(i - 10) && o.valid == (i > 10));
                check(o.image.data[0] == in.data[32 * in.pitch + 32 * in.channels()]);
                if (f == Format::NV12)
                    check(o.image.uv[0] == in.uv[16 * in.uvPitch + 32]);
            }
        }
        check(calls == before);
        for (int i = 30; i < 40; ++i)
            check(stream.flush(o) && o.index == uint64_t(i));
        check(!stream.flush(o));
        stream.reset();
    }
    {
        VideoStabilizerParams p;
        p.crop_pixels = 2;
        p.min_decay = p.max_decay = 1;
        p.smoother_mode = SmootherMode::RobustLinear;
        p.smoother_sigma = 3;
        p.lambda = 0;
        Stream stream(p);
        std::vector<uint8_t> y(128 * 80, 172), uv(128 * 40, 128);
        Frame f{y.data(), 128, 80, 128, Format::NV12, uv.data(), 128};
        Output out;
        auto spike = [](void* i, Frame, SimilarityTransform& t) {
            if (*static_cast<int*>(i) == 16)
                t = {-.5, 0, -33, 0};
            return true;
        };
        for (int i = 0; i < 27; ++i)
            stream.push(f, out, {}, spike, &i);
        check(out.index == 16 && out.correction.TX > 1);
        for (size_t i = 0; i < out.image.uvPitch * 38; ++i)
            check(out.image.uv[i] == 128);
        Aligner a;
        SimilarityTransform t;
        check(!a.align({y.data(), 65535, 65535, 65535}, t));
    }
    {
        std::vector<uint8_t> ramp(130 * 130), dst(4);
        for (int i = 0; i < 130 * 130; ++i)
            ramp[i] = uint8_t(i % 130);
        check(warp({ramp.data(), 130, 130, 130}, {dst.data(), 2}, {-.98, 0, 0, 0}, 64));
        check(!warp({ramp.data(), 130, 130, 130}, {dst.data(), 2}, {0, 0, 1e6, 0}, 64));
        check(dst[0] == 15 && dst[1] == 65 && dst[2] == 15 && dst[3] == 65);
    }
    {
        VideoStabilizerParams p;
        p.enable_smoother = false;
        p.lag = 0;
        Stream stream(p);
        std::vector<uint8_t> image(128 * 80, 123);
        Frame f{image.data(), 128, 80, 128};
        Output o;
        auto estimate = [](void* i, Frame, SimilarityTransform& t) {
            t.TX = *static_cast<int*>(i) == 1 ? 1e6 : 0;
            return true;
        };
        for (int i = 0; i < 3; ++i) {
            check(stream.push(f, o, {}, estimate, &i));
            check(o.index == uint64_t(i) && o.valid == (i == 2));
            check(o.image.data[0] == 123 && o.correction.TX == 0 && !stream.pending());
        }
        check(!stream.flush(o));
    }
#ifndef __wasm__
    std::puts("Core streams and cropped sampler passed, no steady-state allocation calls observed");
#endif
    return 0;
}
