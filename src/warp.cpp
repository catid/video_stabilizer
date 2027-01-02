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
// A Q10 column value is rounded *before* adding the row. Fit an affine
// fixed-point representation valid for every column of this transform.
// A bias is legal iff exact <= step*x+bias < exact+unit for every x.
// Some ties-to-even patterns have no such bias. Use the original renderer
// in that case. The low 32 bits then hold exactly one pixel modulo 1.
struct PhaseStep {
    static constexpr int64_t unit = 1 << 22;
    int64_t step, bias;
    double reciprocal;
    bool init(Slope s, int first, int end) {
        step = int64_t(std::nearbyint((s.m - s.id) * unit));
        int64_t lo = INT64_MIN, hi = INT64_MAX;
        for (int x = first; x < end; ++x) {
            int64_t diff = int64_t(s.value(x)) * unit - step * x;
            lo = std::max(lo, diff);
            hi = std::min(hi, diff + unit - 1);
        }
        bias = lo;
        reciprocal = step ? 1. / std::abs(step) : 0;
        return lo <= hi;
    }
    // Distance through the final lane with this integer coordinate.
    int span(uint32_t fraction, int limit) const {
        if (!step)
            return limit;
        uint32_t room = step < 0 ? fraction : ~fraction;
        int n = int(std::min(double(limit - 1), room * reciprocal));
        // Correct reciprocal rounding at exact multiples.
        n -= n * std::abs(step) > room;
        n += (n + 1) * std::abs(step) <= room;
        return std::min(limit, n + 1);
    }
};

#if defined(__AVX512BW__)
constexpr int bytes = 64;
#elif defined(__AVX2__)
constexpr int bytes = 32;
#else
constexpr int bytes = 16;
#endif
#if defined(_MSC_VER) && !defined(__clang__)
struct U {
    uint32_t data[bytes / 4];
    uint32_t& operator[](int i) { return data[i]; }
};
#else
using U = uint32_t __attribute__((vector_size(bytes)));
#endif
struct Lanes {
    U offsets[4];
    Lanes(int c, uint32_t step) {
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < bytes / 4; ++j)
                offsets[i][j] = ((16 * (j / 4) + 4 * i + (j & 3)) / c) * step;
    }
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(__AVX512BW__)
    __m512i weight(int i, uint32_t base) const {
        return _mm512_srli_epi32(_mm512_add_epi32(_mm512_loadu_si512(&offsets[i]), _mm512_set1_epi32(base)), 27);
    }
#else
    __m256i weight(int i, uint32_t base) const {
        auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&offsets[i]));
        return _mm256_srli_epi32(_mm256_add_epi32(v, _mm256_set1_epi32(base)), 27);
    }
#endif
#else
    U weight(int i, uint32_t base) const { return (offsets[i] + base) >> 27; }
#endif
};
static inline void sampleBlock(const uint8_t* p, const uint8_t* q, uint8_t* out, int c, const Lanes& dx,
                               const Lanes& dy, uint32_t x, uint32_t y, [[maybe_unused]] int n) {
#if defined(__AVX512BW__)
    __mmask64 mask = n >= 64 ? ~0ULL : (1ULL << n) - 1;
    auto load = [=](const uint8_t* a) {
        return n >= 64 ? _mm512_loadu_si512(a) : _mm512_maskz_loadu_epi8(mask, a);
    };
    auto half = [&](int i, __m512i a, __m512i b) {
        auto wx = _mm512_packs_epi32((__m512i)dx.weight(i, x), (__m512i)dx.weight(i + 1, x));
        auto wy = _mm512_packs_epi32((__m512i)dy.weight(i, y), (__m512i)dy.weight(i + 1, y));
        wx = _mm512_add_epi16(_mm512_mullo_epi16(wx, _mm512_set1_epi16(255)), _mm512_set1_epi16(32));
        auto top = _mm512_maddubs_epi16(a, wx), bot = _mm512_maddubs_epi16(b, wx);
        auto delta = _mm512_slli_epi16(_mm512_sub_epi16(bot, top), 1);
        auto v = _mm512_add_epi16(top, _mm512_mulhi_epi16(delta, _mm512_slli_epi16(wy, 10)));
        return _mm512_srli_epi16(_mm512_add_epi16(v, _mm512_set1_epi16(16)), 5);
    };
    auto a = load(p), b = load(p + c), d = load(q), e = load(q + c);
    auto lo = half(0, _mm512_unpacklo_epi8(a, b), _mm512_unpacklo_epi8(d, e));
    auto hi = half(2, _mm512_unpackhi_epi8(a, b), _mm512_unpackhi_epi8(d, e));
    auto pixels = _mm512_packus_epi16(lo, hi);
    if (n >= 64)
        _mm512_storeu_si512(out, pixels);
    else
        _mm512_mask_storeu_epi8(out, mask, pixels);
#elif defined(__AVX2__)
    auto load = [](const uint8_t* a) { return _mm256_loadu_si256((const __m256i*)a); };
    auto half = [&](int i, __m256i a, __m256i b) {
        auto wx = _mm256_packs_epi32((__m256i)dx.weight(i, x), (__m256i)dx.weight(i + 1, x));
        auto wy = _mm256_packs_epi32((__m256i)dy.weight(i, y), (__m256i)dy.weight(i + 1, y));
        wx = _mm256_add_epi16(_mm256_mullo_epi16(wx, _mm256_set1_epi16(255)), _mm256_set1_epi16(32));
        auto top = _mm256_maddubs_epi16(a, wx), bot = _mm256_maddubs_epi16(b, wx);
        auto delta = _mm256_slli_epi16(_mm256_sub_epi16(bot, top), 1);
        auto v = _mm256_add_epi16(top, _mm256_mulhi_epi16(delta, _mm256_slli_epi16(wy, 10)));
        return _mm256_srli_epi16(_mm256_add_epi16(v, _mm256_set1_epi16(16)), 5);
    };
    auto a = load(p), b = load(p + c), d = load(q), e = load(q + c);
    auto lo = half(0, _mm256_unpacklo_epi8(a, b), _mm256_unpacklo_epi8(d, e));
    auto hi = half(2, _mm256_unpackhi_epi8(a, b), _mm256_unpackhi_epi8(d, e));
    _mm256_storeu_si256((__m256i*)out, _mm256_packus_epi16(lo, hi));
#elif defined(__ARM_NEON)
    auto hi16 = [](U u0, U u1, uint32_t base) {
        auto s0 = vreinterpretq_u16_u32(reinterpret_cast<uint32x4_t>(u0 + base));
        auto s1 = vreinterpretq_u16_u32(reinterpret_cast<uint32x4_t>(u1 + base));
        return vuzpq_u16(s0, s1).val[1];
    };
    auto half = [&](int i, uint8x8_t a, uint8x8_t b, uint8x8_t d, uint8x8_t e) {
        auto wx = vmovn_u16(vshrq_n_u16(hi16(dx.offsets[i], dx.offsets[i + 1], x), 11));
        auto wy = vreinterpretq_s16_u16(
            vandq_u16(vshrq_n_u16(hi16(dy.offsets[i], dy.offsets[i + 1], y), 1), vdupq_n_u16(31 << 10)));
        auto ix = vsub_u8(vdup_n_u8(32), wx);
        auto top = vreinterpretq_s16_u16(vmlal_u8(vmull_u8(a, ix), b, wx));
        auto bot = vreinterpretq_s16_u16(vmlal_u8(vmull_u8(d, ix), e, wx));
        auto v = vaddq_s16(top, vqdmulhq_s16(vsubq_s16(bot, top), wy));
        return vrshrn_n_u16(vreinterpretq_u16_s16(v), 5);
    };
    auto a = vld1q_u8(p), b = vld1q_u8(p + c), d = vld1q_u8(q), e = vld1q_u8(q + c);
    auto lo = half(0, vget_low_u8(a), vget_low_u8(b), vget_low_u8(d), vget_low_u8(e));
    auto hi = half(2, vget_high_u8(a), vget_high_u8(b), vget_high_u8(d), vget_high_u8(e));
    vst1q_u8(out, vcombine_u8(lo, hi));
#else
    auto half = [&](int i) {
        auto wx = wasm_u16x8_narrow_i32x4((v128_t)dx.weight(i, x), (v128_t)dx.weight(i + 1, x));
        auto wy = wasm_u16x8_narrow_i32x4((v128_t)dy.weight(i, y), (v128_t)dy.weight(i + 1, y));
        auto row = [&](const uint8_t* r) {
            auto a = wasm_u16x8_load8x8(r + 4 * i), b = wasm_u16x8_load8x8(r + 4 * i + c);
            return wasm_i16x8_add(wasm_i16x8_shl(a, 5), wasm_i16x8_mul(wasm_i16x8_sub(b, a), wx));
        };
        auto t = row(p), u = row(q), iy = wasm_i16x8_sub(wasm_i16x8_splat(32), wy);
        auto vert = [](v128_t a, v128_t b) {
            return wasm_u32x4_shr(wasm_i32x4_add(wasm_i32x4_dot_i16x8(a, b), wasm_i32x4_splat(512)), 10);
        };
        return wasm_u16x8_narrow_i32x4(vert(wasm_i16x8_shuffle(t, u, 0, 8, 1, 9, 2, 10, 3, 11),
                                            wasm_i16x8_shuffle(iy, wy, 0, 8, 1, 9, 2, 10, 3, 11)),
                                       vert(wasm_i16x8_shuffle(t, u, 4, 12, 5, 13, 6, 14, 7, 15),
                                            wasm_i16x8_shuffle(iy, wy, 4, 12, 5, 13, 6, 14, 7, 15)));
    };
    wasm_v128_store(out, wasm_u8x16_narrow_i16x8(half(0), half(2)));
#endif
}

static bool variable(Frame f, Target dst, int crop, int c, Slope sx, Slope sy, double a, double k,
                     double ox, double oy) {
    const int end = f.width - crop;
    PhaseStep px, py;
    if (!px.init(sx, crop, end) || !py.init(sy, crop, end))
        return false;
    const Lanes dx(c, px.step), dy(c, py.step);
    // Start every vector on a pixel. BGR overlaps one or two channel
    // bytes, which are recomputed identically by the next block.
    const int advance = bytes / c;
    for (int y = crop; y < f.height - crop; ++y) {
        int rx = int(std::nearbyint((k * y + ox) * 1024)) + 16;
        int ry = int(std::nearbyint((a * y + oy) * 1024)) + 16;
        int64_t X = rx * PhaseStep::unit + px.bias + crop * px.step;
        int64_t Y = ry * PhaseStep::unit + py.bias + crop * py.step;
        auto* d = dst.data + (y - crop) * dst.pitch;
        for (int x = crop; x < end;) {
            int u = x + int(X >> 32), v = int(Y >> 32);
            int len = std::min(px.span(X, end - x), py.span(Y, end - x));
            if (u < 0 || u + len >= f.width || v < 0 || v >= f.height - 1)
                return false;
            const auto* p = f.data + v * f.pitch + u * c;
            const auto* q = p + f.pitch;
            uint32_t fx = X, fy = Y;
            int i = 0;
            auto block = [&] {
                sampleBlock(p + i * c, q + i * c, d + i * c, c, dx, dy, fx, fy, (len - i) * c);
                i += advance;
                fx += advance * px.step;
                fy += advance * py.step;
            };
#if defined(__AVX512BW__)
            while (i < len)
                block();
#else
#if defined(__ARM_NEON)
            while ((len - i) * c >= bytes + advance * c) {
                block();
                block();
            }
#endif
            while ((len - i) * c >= bytes)
                block();
            // A short tail can reuse the last complete block. For three
            // channels it leaves at most one whole pixel to finish.
            if (i && len - i > 1) {
                i = len - advance - (bytes % c != 0);
                fx = uint32_t(X + i * px.step);
                fy = uint32_t(Y + i * py.step);
                block();
            }
            for (; i < len; ++i, fx += px.step, fy += py.step) {
                int a = fx >> 27, b = fy >> 27;
                for (int j = i * c; j < i * c + c; ++j) {
                    int t = (32 - a) * p[j] + a * p[j + c], u = (32 - a) * q[j] + a * q[j + c];
                    d[j] = ((32 - b) * t + b * u + 512) >> 10;
                }
            }
#endif
            X += len * px.step;
            Y += len * py.step;
            x += len;
            d += len * c;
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
                    *d++ = uint8_t((((32 - fx) * get(u, v, l) + fx * get(u + 1, v, l)) * (32 - fy) +
                                    ((32 - fx) * get(u, v + 1, l) + fx * get(u + 1, v + 1, l)) * fy +
                                    512) >>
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
        return render({f.uv, f.width / 2, f.height / 2, f.uvPitch}, {dst.uv, dst.uvPitch}, t, crop / 2,
                      2, filter);
    }
    return true;
}
} // namespace vstab
