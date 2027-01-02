#pragma once
#include <stdint.h>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace vstab {
// Each lane interpolates one channel. 5-bit fractions require an 18-bit
// numerator. Keep the horizontal sum in 16 bits and widen before rounding.
inline void blend(const uint8_t* a, const uint8_t* b, uint8_t* d, int n, int c, int fx, int fy) {
    int i = 0;
    // A horizontal run needs only one row. Q5 rounding reduces exactly
    // to (top + 16) >> 5, including half-way cases.
    if (!fy && n >= 64) {
        if (!fx) {
            std::memcpy(d, a, n);
            return;
        }
#if defined(__AVX512BW__)
        auto weights = _mm512_set1_epi16((fx << 8) + 32 - fx);
        auto mix = [&](const __m512i pair) {
            auto top = _mm512_maddubs_epi16(pair, weights);
            return _mm512_srli_epi16(_mm512_add_epi16(top, _mm512_set1_epi16(16)), 5);
        };
        for (; i + 64 <= n; i += 64) {
            auto p = _mm512_loadu_si512(a + i), q = _mm512_loadu_si512(a + c + i);
            auto lo = mix(_mm512_unpacklo_epi8(p, q)), hi = mix(_mm512_unpackhi_epi8(p, q));
            _mm512_storeu_si512(d + i, _mm512_packus_epi16(lo, hi));
        }
#elif defined(__wasm_simd128__)
        auto mix = [&](int j) {
            auto p = wasm_u16x8_load8x8(a + j), q = wasm_u16x8_load8x8(a + c + j);
            auto top = wasm_i16x8_add(wasm_i16x8_shl(p, 5),
                                       wasm_i16x8_mul(wasm_i16x8_sub(q, p), wasm_i16x8_splat(fx)));
            return wasm_u16x8_shr(wasm_i16x8_add(top, wasm_i16x8_splat(16)), 5);
        };
        for (; i + 16 <= n; i += 16)
            wasm_v128_store(d + i, wasm_u8x16_narrow_i16x8(mix(i), mix(i + 8)));
#elif defined(__ARM_NEON)
        const uint8x8_t vx = vdup_n_u8(uint8_t(fx)), vix = vdup_n_u8(uint8_t(32 - fx));
#if defined(__aarch64__)
        const uint8x16_t vx16 = vdupq_n_u8(uint8_t(fx)), vix16 = vdupq_n_u8(uint8_t(32 - fx));
        for (; i + 16 <= n; i += 16) {
            uint8x16_t p = vld1q_u8(a + i), q = vld1q_u8(a + c + i);
            uint16x8_t lo = vmlal_u8(vmull_u8(vget_low_u8(p), vix), vget_low_u8(q), vx);
            uint16x8_t hi = vmlal_high_u8(vmull_high_u8(p, vix16), q, vx16);
            vst1q_u8(d + i, vcombine_u8(vrshrn_n_u16(lo, 5), vrshrn_n_u16(hi, 5)));
        }
#endif
        for (; i + 8 <= n; i += 8) {
            uint16x8_t t = vmlal_u8(vmull_u8(vld1_u8(a + i), vix), vld1_u8(a + c + i), vx);
            vst1_u8(d + i, vrshrn_n_u16(t, 5));
        }
#endif
    }
#if defined(__AVX512BW__)
    const auto wx = _mm512_set1_epi16((fx << 8) + 32 - fx);
    const auto wy = _mm512_set1_epi16(fy * 1024);
    for (; i < n; i += 64) {
        __mmask64 mask = n - i >= 64 ? ~0ULL : (1ULL << (n - i)) - 1;
        auto load = [&](const uint8_t* p) {
            return n - i >= 64 ? _mm512_loadu_si512(p + i) : _mm512_maskz_loadu_epi8(mask, p + i);
        };
        auto p = load(a), q = load(a + c), r = load(b), s = load(b + c);
        auto vert = [&](__m512i t, __m512i u) {
            auto v = _mm512_maddubs_epi16(t, wx), w = _mm512_maddubs_epi16(u, wx);
            // floor((w-v)*fy/32) is exact with signed high-half multiply.
            auto delta = _mm512_slli_epi16(_mm512_sub_epi16(w, v), 1);
            auto sum = _mm512_add_epi16(v, _mm512_mulhi_epi16(delta, wy));
            return _mm512_srli_epi16(_mm512_add_epi16(sum, _mm512_set1_epi16(16)), 5);
        };
        auto pixels = _mm512_packus_epi16(vert(_mm512_unpacklo_epi8(p, q), _mm512_unpacklo_epi8(r, s)),
                                          vert(_mm512_unpackhi_epi8(p, q), _mm512_unpackhi_epi8(r, s)));
        if (n - i >= 64)
            _mm512_storeu_si512(d + i, pixels);
        else
            _mm512_mask_storeu_epi8(d + i, mask, pixels);
    }
#elif defined(__AVX2__)
    const auto wx = _mm256_set1_epi16((fx << 8) + 32 - fx);
    const auto wy = _mm256_set1_epi16(fy * 1024);
    // Overlap the last complete vector. Short runs never read past n.
    if (n >= 32)
        for (;;) {
            auto load = [&](const uint8_t* p) {
                return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            };
            auto p = load(a), q = load(a + c), r = load(b), s = load(b + c);
            auto vert = [&](__m256i t, __m256i u) {
                auto v = _mm256_maddubs_epi16(t, wx), w = _mm256_maddubs_epi16(u, wx);
                // floor((w-v)*fy/32) is exact with signed high-half multiply.
                auto delta = _mm256_slli_epi16(_mm256_sub_epi16(w, v), 1);
                auto sum = _mm256_add_epi16(v, _mm256_mulhi_epi16(delta, wy));
                return _mm256_srli_epi16(_mm256_add_epi16(sum, _mm256_set1_epi16(16)), 5);
            };
            auto pixels =
                _mm256_packus_epi16(vert(_mm256_unpacklo_epi8(p, q), _mm256_unpacklo_epi8(r, s)),
                                    vert(_mm256_unpackhi_epi8(p, q), _mm256_unpackhi_epi8(r, s)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i), pixels);
            if (i + 32 == n)
                return;
            i = i + 64 <= n ? i + 32 : n - 32;
        }
    auto xw = _mm256_castsi256_si128(wx), yw = _mm256_castsi256_si128(wy);
    for (; i + 8 <= n; i += 8) {
        auto row = [&](const uint8_t* p) {
            auto l = _mm_loadl_epi64((const __m128i*)(p + i));
            auto r = _mm_loadl_epi64((const __m128i*)(p + i + c));
            return _mm_maddubs_epi16(_mm_unpacklo_epi8(l, r), xw);
        };
        auto top = row(a), bot = row(b);
        auto delta = _mm_slli_epi16(_mm_sub_epi16(bot, top), 1);
        auto v = _mm_add_epi16(top, _mm_mulhi_epi16(delta, yw));
        auto out = _mm_srli_epi16(_mm_add_epi16(v, _mm_set1_epi16(16)), 5);
        _mm_storel_epi64((__m128i*)(d + i), _mm_packus_epi16(out, out));
    }
#elif defined(__ARM_NEON)
    const uint8x8_t vx = vdup_n_u8(uint8_t(fx)), vix = vdup_n_u8(uint8_t(32 - fx));
    const int16x8_t vwy = vdupq_n_s16(int16_t(fy << 10));
#if defined(__aarch64__)
    const uint8x16_t vx16 = vdupq_n_u8(uint8_t(fx)), vix16 = vdupq_n_u8(uint8_t(32 - fx));
    for (; i + 16 <= n; i += 16) {
        uint8x16_t pa = vld1q_u8(a + i), qa = vld1q_u8(a + c + i);
        uint8x16_t pb = vld1q_u8(b + i), qb = vld1q_u8(b + c + i);
        int16x8_t tlo = vreinterpretq_s16_u16(vmlal_u8(vmull_u8(vget_low_u8(pa), vix), vget_low_u8(qa), vx));
        int16x8_t blo = vreinterpretq_s16_u16(vmlal_u8(vmull_u8(vget_low_u8(pb), vix), vget_low_u8(qb), vx));
        int16x8_t vlo = vaddq_s16(tlo, vqdmulhq_s16(vsubq_s16(blo, tlo), vwy));
        int16x8_t thi = vreinterpretq_s16_u16(vmlal_high_u8(vmull_high_u8(pa, vix16), qa, vx16));
        int16x8_t bhi = vreinterpretq_s16_u16(vmlal_high_u8(vmull_high_u8(pb, vix16), qb, vx16));
        int16x8_t vhi = vaddq_s16(thi, vqdmulhq_s16(vsubq_s16(bhi, thi), vwy));
        vst1q_u8(d + i, vcombine_u8(vrshrn_n_u16(vreinterpretq_u16_s16(vlo), 5),
                                    vrshrn_n_u16(vreinterpretq_u16_s16(vhi), 5)));
    }
#endif
    for (; i + 8 <= n; i += 8) {
        int16x8_t t = vreinterpretq_s16_u16(vmlal_u8(vmull_u8(vld1_u8(a + i), vix), vld1_u8(a + i + c), vx));
        int16x8_t u = vreinterpretq_s16_u16(vmlal_u8(vmull_u8(vld1_u8(b + i), vix), vld1_u8(b + i + c), vx));
        int16x8_t v = vaddq_s16(t, vqdmulhq_s16(vsubq_s16(u, t), vwy));
        vst1_u8(d + i, vrshrn_n_u16(vreinterpretq_u16_s16(v), 5));
    }
#elif defined(__wasm_simd128__)
    for (; i + 8 <= n; i += 8) {
        auto row = [&](const uint8_t* p) {
            return wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_load8x8(p + i), wasm_i16x8_splat(32 - fx)),
                                  wasm_i16x8_mul(wasm_u16x8_load8x8(p + i + c), wasm_i16x8_splat(fx)));
        };
        auto t = row(a), u = row(b), wy = wasm_i32x4_splat((fy << 16) + 32 - fy);
        auto vert = [&](v128_t x) {
            return wasm_u32x4_shr(wasm_i32x4_add(wasm_i32x4_dot_i16x8(x, wy), wasm_i32x4_splat(512)),
                                  10);
        };
        auto v = wasm_u16x8_narrow_i32x4(vert(wasm_i16x8_shuffle(t, u, 0, 8, 1, 9, 2, 10, 3, 11)),
                                         vert(wasm_i16x8_shuffle(t, u, 4, 12, 5, 13, 6, 14, 7, 15)));
        wasm_v128_store64_lane(d + i, wasm_u8x16_narrow_i16x8(v, v), 0);
    }
#endif
    for (; i < n; ++i)
        d[i] = uint8_t((((32 - fx) * a[i] + fx * a[i + c]) * (32 - fy) +
                        ((32 - fx) * b[i] + fx * b[i + c]) * fy + 512) >>
                       10);
}
} // namespace vstab
