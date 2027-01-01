#include "internal.hpp"
#include "blend.hpp"

namespace vstab {
namespace {
struct Slope {
    double m, inv;
    int id;
    Slope(double slope, int identity)
        : m(1024 * slope), inv(m == identity ? 0 : 1 / (m - identity)), id(identity) {}
    int value(int x) const { return int(std::nearbyint(m * x)) - id * x; }
    // Next change in rounded weight. Verify the crossing to handle exact
    // half-integers (ties to even), including negative slopes.
    int end(int row, int q, int x, int limit) const {
        if (!inv)
            return limit;
        double t = ((inv > 0 ? (q + 1) * 32 : q * 32) - row - .5) * inv;
        if (t > limit)
            return limit;
        int j = std::max(x + 1, int(t));
        if (j < limit && ((value(j) + row) >> 5) == q)
            ++j;
        return j;
    }
};
// Reuse column crossings for every scanline. A crossing is indexed by
// the magnitude of the change in the Q10 offset from the first column.
struct Runs {
    static constexpr int cap = 8192;
    uint16_t at[cap + 32];
    int sign, offset;
    bool init(Slope s, int crop, int end) {
        offset = s.value(crop);
        sign = s.inv > 0 ? 1 : -1;
        if (std::abs(s.value(end - 1) - offset) > cap)
            return false;
        int k = 0;
        for (int x = crop + 1; x < end; ++x) {
            int limit = (s.value(x) - offset) * sign;
            while (k < limit)
                at[k++] = x;
        }
        std::fill_n(at + k, 32, uint16_t(end));
        return true;
    }
    int first(int row) const { return sign > 0 ? 31 - (row & 31) : row & 31; }
};
static bool fast(Frame f, Target dst, int crop, int c, Slope sx, Slope sy, double a, double k, double ox,
                 double oy) {
    int w = f.width, h = f.height, limit = w - crop;
    if (w > 8192 || std::abs(sx.m - 1024) > 16 || std::abs(sy.m) > 16)
        return false;
    Runs dx, dy;
    if (!dx.init(sx, crop, limit) || !dy.init(sy, crop, limit))
        return false;
    for (int y = crop; y < h - crop; ++y) {
        int rx = int(std::nearbyint((k * y + ox) * 1024)) + 16 + dx.offset;
        int ry = int(std::nearbyint((a * y + oy) * 1024)) + 16 + dy.offset;
        int i = dx.first(rx), j = dy.first(ry), qx = rx >> 5, qy = ry >> 5;
        auto* d = dst.data + (y - crop) * dst.pitch;
        for (int x = crop; x < limit;) {
            int end = std::min(dx.at[i], dy.at[j]);
            int u = x + (qx >> 5), v = qy >> 5;
            if (u < 0 || u + end - x >= w || v < 0 || v >= h - 1)
                return false;
            auto* row = f.data + v * f.pitch + u * c;
            blend(row, row + f.pitch, d, (end - x) * c, c, qx & 31, qy & 31);
            if (end == dx.at[i]) {
                i += 32;
                qx += dx.sign;
            }
            if (end == dy.at[j]) {
                j += 32;
                qy += dy.sign;
            }
            d += (end - x) * c;
            x = end;
        }
    }
    return true;
}
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__wasm_simd128__)
// A wide row can cross many Q5 phases while its integer sampling offset
// changes only a few times. Evaluate distinct lane weights until the next
// integer crossing. The column terms repeat across all channels.
static bool variable(Frame f, Target dst, int crop, int c, Slope sx, Slope sy, double a, double k,
                     double ox, double oy) {
    constexpr int cap = 16384;
    int width = f.width - 2 * crop, h = f.height, n = width * c;
    if (n > cap)
        return false;
    auto range = [&](Slope s) { return std::abs(s.value(crop) - s.value(f.width - crop - 1)); };
    if (range(sx) > 60000 || range(sy) > 60000)
        return false;
    alignas(64) int16_t dx[cap + 32], dy[cap + 32];
    int mx = sx.value(f.width / 2), my = sy.value(f.width / 2);
    for (int x = 0; x < width; ++x) {
        int u = sx.value(x + crop) - mx, v = sy.value(x + crop) - my;
        if (u < INT16_MIN || u > INT16_MAX || v < INT16_MIN || v > INT16_MAX)
            return false;
        for (int l = 0; l < c; ++l) {
            dx[c * x + l] = int16_t(u);
            dy[c * x + l] = int16_t(v);
        }
    }
    std::fill_n(dx + n, 32, 0);
    std::fill_n(dy + n, 32, 0);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    auto weights = [](__m512i v) {
        return _mm512_and_si512(_mm512_srli_epi16(v, 5), _mm512_set1_epi16(31));
    };
#endif
    for (int y = crop; y < h - crop; ++y) {
        int rx = int(std::nearbyint((k * y + ox) * 1024)) + 16 + mx;
        int ry = int(std::nearbyint((a * y + oy) * 1024)) + 16 + my;
        auto* d = dst.data + (y - crop) * dst.pitch;
        int i = 0;
        while (i < n) {
            int ux = (rx + dx[i]) >> 10, vy = (ry + dy[i]) >> 10;
            int offset = (crop + ux) * c;
            if (vy < 0 || vy >= h - 1 || i + offset < 0 || i + offset >= (f.width - 1) * c)
                return false;
            int last = std::min(n, (f.width - 1) * c - offset);
#if defined(__AVX512BW__) && defined(__AVX512VL__)
            auto ax = _mm512_set1_epi16(rx - 1024 * ux), ay = _mm512_set1_epi16(ry - 1024 * vy);
            while (i < last) {
                auto x = _mm512_add_epi16(_mm512_loadu_si512(dx + i), ax);
                auto v = _mm512_add_epi16(_mm512_loadu_si512(dy + i), ay);
                uint32_t changes =
                    _mm512_cmpge_epu16_mask(_mm512_or_si512(x, v), _mm512_set1_epi16(1024));
                int span = std::min(last - i, changes ? __builtin_ctz(changes) : 32);
                __mmask32 mask = span == 32 ? ~0u : (1u << span) - 1;
                auto wx = _mm512_add_epi16(_mm512_mullo_epi16(weights(x), _mm512_set1_epi16(255)),
                                           _mm512_set1_epi16(32));
                auto interpolate = [&](const uint8_t* row) {
                    auto load = [&](const uint8_t* p) {
                        return _mm512_cvtepu8_epi16(
                            span == 32 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))
                                       : _mm256_maskz_loadu_epi8(mask, p));
                    };
                    auto pair = _mm512_or_si512(load(row), _mm512_slli_epi16(load(row + c), 8));
                    return _mm512_maddubs_epi16(pair, wx);
                };
                const auto* r = f.data + vy * f.pitch + (i + offset);
                auto p = interpolate(r), q = interpolate(r + f.pitch);
                auto delta = _mm512_slli_epi16(_mm512_sub_epi16(q, p), 1);
                auto vertical = _mm512_mulhi_epi16(delta, _mm512_slli_epi16(weights(v), 10));
                auto sum = _mm512_add_epi16(_mm512_add_epi16(p, vertical), _mm512_set1_epi16(16));
                if (span == 32)
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i),
                                        _mm512_cvtepi16_epi8(_mm512_srli_epi16(sum, 5)));
                else
                    _mm512_mask_cvtepi16_storeu_epi8(d + i, mask, _mm512_srli_epi16(sum, 5));
                i += span;
                if (changes)
                    break;
            }
#else
            // Each offset is monotone across a row. If the last lane has
            // the same integer coordinates, every lane can load contiguously.
#if defined(__AVX2__)
            constexpr int step = 16;
#else
            constexpr int step = 8;
#endif
            const int ax = rx - ux * 1024, ay = ry - vy * 1024;
            auto inside = [&](int k) { return (unsigned(ax + dx[k]) | unsigned(ay + dy[k])) < 1024; };
            const auto* row = f.data + vy * f.pitch;
            while (i + step <= last && inside(i + step - 1)) {
                auto* r = row + (i + offset);
#if defined(__AVX2__)
                auto weight = [](const int16_t* p, int base) {
                    auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                    return _mm256_srli_epi16(_mm256_add_epi16(v, _mm256_set1_epi16(base)), 5);
                };
                auto wx = _mm256_add_epi16(_mm256_mullo_epi16(weight(dx + i, ax), _mm256_set1_epi16(255)),
                                           _mm256_set1_epi16(32));
                auto wy = _mm256_slli_epi16(weight(dy + i, ay), 10);
                auto horizontal = [&](const uint8_t* p) {
                    auto load = [](const uint8_t* ptr) {
                        return _mm256_cvtepu8_epi16(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
                    };
                    return _mm256_maddubs_epi16(
                        _mm256_or_si256(load(p), _mm256_slli_epi16(load(p + c), 8)), wx);
                };
                auto top = horizontal(r), bot = horizontal(r + f.pitch);
                auto delta = _mm256_slli_epi16(_mm256_sub_epi16(bot, top), 1);
                auto v = _mm256_add_epi16(top, _mm256_mulhi_epi16(delta, wy));
                v = _mm256_srli_epi16(_mm256_add_epi16(v, _mm256_set1_epi16(16)), 5);
                _mm_storeu_si128(
                    reinterpret_cast<__m128i*>(d + i),
                    _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
#elif defined(__ARM_NEON)
                auto wx =
                    vshrn_n_u16(vaddq_u16(vreinterpretq_u16_s16(vld1q_s16(dx + i)), vdupq_n_u16(ax)), 5);
                auto wy = vshlq_n_s16(vshrq_n_s16(vaddq_s16(vld1q_s16(dy + i), vdupq_n_s16(ay)), 5), 10);
                auto horizontal = [&](const uint8_t* p) {
                    return vreinterpretq_s16_u16(
                        vmlal_u8(vmull_u8(vld1_u8(p), vsub_u8(vdup_n_u8(32), wx)), vld1_u8(p + c), wx));
                };
                auto top = horizontal(r), bot = horizontal(r + f.pitch);
                auto v = vaddq_s16(top, vqdmulhq_s16(vsubq_s16(bot, top), wy));
                vst1_u8(d + i, vrshrn_n_u16(vreinterpretq_u16_s16(v), 5));
#elif defined(__wasm_simd128__)
                auto weight = [](const int16_t* p, int base) {
                    return wasm_u16x8_shr(wasm_i16x8_add(wasm_v128_load(p), wasm_i16x8_splat(base)), 5);
                };
                auto wx = weight(dx + i, ax), wy = weight(dy + i, ay);
                auto horizontal = [&](const uint8_t* p) {
                    auto l = wasm_u16x8_load8x8(p), r = wasm_u16x8_load8x8(p + c);
                    return wasm_i16x8_add(wasm_i16x8_shl(l, 5), wasm_i16x8_mul(wasm_i16x8_sub(r, l), wx));
                };
                auto top = horizontal(r), bot = horizontal(r + f.pitch);
                auto iw = wasm_i16x8_sub(wasm_i16x8_splat(32), wy);
                auto interpolate = [](v128_t p, v128_t w) {
                    return wasm_u32x4_shr(
                        wasm_i32x4_add(wasm_i32x4_dot_i16x8(p, w), wasm_i32x4_splat(512)), 10);
                };
                auto lo = interpolate(wasm_i16x8_shuffle(top, bot, 0, 8, 1, 9, 2, 10, 3, 11),
                                      wasm_i16x8_shuffle(iw, wy, 0, 8, 1, 9, 2, 10, 3, 11));
                auto hi = interpolate(wasm_i16x8_shuffle(top, bot, 4, 12, 5, 13, 6, 14, 7, 15),
                                      wasm_i16x8_shuffle(iw, wy, 4, 12, 5, 13, 6, 14, 7, 15));
                auto v = wasm_u16x8_narrow_i32x4(lo, hi);
                wasm_v128_store64_lane(d + i, wasm_u8x16_narrow_i16x8(v, v), 0);
#endif
                i += step;
            }
            while (i < last && inside(i)) {
                auto* p = row + (i + offset);
                int x = (ax + dx[i]) >> 5, y = (ay + dy[i]) >> 5;
                d[i] = uint8_t((((32 - x) * p[0] + x * p[c]) * (32 - y) +
                                ((32 - x) * p[f.pitch] + x * p[f.pitch + c]) * y + 512) >>
                               10);
                ++i;
            }
#endif
        }
    }
    return true;
}
#endif
bool render(Frame f, Target dst, SimilarityTransform t, int crop, int c, Filter filter) {
    const int w = f.width, h = f.height;
    double p = 1 + t.A, b = t.B, det = 1 / (p * p + b * b);
    double tx = t.TX - t.A * (w * .5) + b * (h * .5), ty = t.TY - b * (w * .5) - t.A * (h * .5);
    double a = p * det, k = b * det;
    double ox = -a * tx - k * ty, oy = k * tx - a * ty;
    if (!(std::abs(ox) < 5e5 && std::abs(oy) < 5e5 && (std::abs(a) + std::abs(k)) * (w + h) < 5e5))
        return false;
    Slope sx(a, 1024), sy(-k, 0);
#if defined(__AVX2__) || defined(__ARM_NEON) || defined(__wasm_simd128__)
    if (filter == Filter::Bilinear && crop > 0 && (std::abs(a - 1) + std::abs(k) > .0013) &&
        variable(f, dst, crop, c, sx, sy, a, k, ox, oy))
        return true;
#endif
    if (filter == Filter::Bilinear && crop > 0 && fast(f, dst, crop, c, sx, sy, a, k, ox, oy))
        return true;
    auto get = [&](int x, int y, int l) -> int {
        return unsigned(x) < unsigned(w) && unsigned(y) < unsigned(h) ? f.data[y * f.pitch + x * c + l]
                                                                      : 0;
    };
    for (int y = crop; y < h - crop; ++y) {
        int rx = int(std::nearbyint((k * y + ox) * 1024)) + 16,
            ry = int(std::nearbyint((a * y + oy) * 1024)) + 16;
        auto* d = dst.data + (y - crop) * dst.pitch;
        for (int x = crop; x < w - crop;) {
            if (filter == Filter::Lanczos2) {
                double X = a * x + k * y + ox, Y = -k * x + a * y + oy;
                int u = int(std::floor(X)), v = int(std::floor(Y));
                float wx[4], wy[4], norm = 0, sum[4]{};
                for (int j = 0; j < 4; ++j) {
                    wx[j] = lanczos(float(X - u) + 1 - j);
                    wy[j] = lanczos(float(Y - v) + 1 - j);
                }
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i) {
                        float weight = wx[i] * wy[j];
                        norm += weight;
                        for (int l = 0; l < c; ++l)
                            sum[l] += weight * get(u + i - 1, v + j - 1, l);
                    }
                for (int l = 0; l < c; ++l)
                    *d++ = uint8_t(std::clamp(sum[l] / norm + .5f, 0.f, 255.f));
                ++x;
                continue;
            }
            int qx = (sx.value(x) + rx) >> 5, qy = (sy.value(x) + ry) >> 5;
            int u = x + (qx >> 5), v = qy >> 5, fx = qx & 31, fy = qy & 31;
            if (u >= 0 && u < w - 1 && v >= 0 && v < h - 1) {
                int end = std::min(w - crop, x + w - 1 - u);
                end = sx.end(rx, qx, x, end);
                end = sy.end(ry, qy, x, end);
                auto* r = f.data + v * f.pitch + c * u;
                blend(r, r + f.pitch, d, (end - x) * c, c, fx, fy);
                d += (end - x) * c;
                x = end;
            } else {
                for (int l = 0; l < c; ++l)
                    *d++ =
                        uint8_t((((32 - fx) * get(u, v, l) + fx * get(u + 1, v, l)) * (32 - fy) +
                                 ((32 - fx) * get(u, v + 1, l) + fx * get(u + 1, v + 1, l)) * fy + 512) >>
                                10);
                ++x;
            }
        }
    }
    return true;
}
} // namespace

bool warp(Frame f, Target dst, SimilarityTransform t, int crop, Filter filter) {
    if (!f.valid() || !t.isFiniteAndInvertible() || crop < 0 || crop > (f.width - 1) / 2 ||
        crop > (f.height - 1) / 2 || dst.data == f.data)
        return false;
    Frame out{dst.data, f.width - 2 * crop, f.height - 2 * crop, dst.pitch, f.format,
              dst.uv,   dst.uvPitch};
    if (!out.valid() || (f.format == Format::NV12 && ((crop & 1) || dst.uv == f.uv)))
        return false;
    if (!render(f, dst, t, crop, f.channels(), filter))
        return false;
    if (f.format == Format::NV12) {
        // Chroma center (u,v) maps to (2u+.5,2v+.5) in luma coordinates.
        t.TX = .5 * t.TX + .25 * (t.A - t.B);
        t.TY = .5 * t.TY + .25 * (t.B + t.A);
        return render({f.uv, f.width / 2, f.height / 2, f.uvPitch}, {dst.uv, dst.uvPitch}, t, crop / 2, 2,
                      filter);
    }
    return true;
}
} // namespace vstab
