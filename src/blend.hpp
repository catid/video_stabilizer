#pragma once
#include <stdint.h>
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
    for (; i + 8 <= n; i += 8) {
        auto row = [&](const uint8_t* p) {
            return vmlal_u8(vmull_u8(vld1_u8(p + i), vdup_n_u8(32 - fx)), vld1_u8(p + i + c),
                            vdup_n_u8(fx));
        };
        auto t = row(a), u = row(b);
        auto vert = [&](uint16x4_t x, uint16x4_t y) {
            return vrshrn_n_u32(vmlal_n_u16(vmull_n_u16(x, 32 - fy), y, fy), 10);
        };
        vst1_u8(d + i, vmovn_u16(vcombine_u16(vert(vget_low_u16(t), vget_low_u16(u)),
                                              vert(vget_high_u16(t), vget_high_u16(u)))));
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
