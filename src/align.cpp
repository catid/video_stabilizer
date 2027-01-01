#include "src/error.hpp"
#include "internal.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#ifdef VSTAB_RUNTIME_SVE2
#include <sys/auxv.h>
#include <asm/hwcap.h>
namespace vstab {
void maxRowSVE2(uint16_t*, const uint8_t*, const uint8_t*, int, int);
}
#endif

namespace vstab {
void downRow(Gray g, int y, uint8_t* out, uint16_t* tmp) {
    auto a = g.row(2 * y - 2), b = g.row(2 * y - 1), c = g.row(2 * y), d = g.row(2 * y + 1),
         e = g.row(2 * y + 2);
    auto* t = tmp + 2;
    for (int x = 0; x < g.w; ++x)
        t[x] = a[x] + 4 * (b[x] + d[x]) + 6 * c[x] + e[x];
    t[-2] = t[-1] = t[0];
    t[g.w] = t[g.w + 1] = t[g.w - 1];
    for (int i = 0; i < g.w / 2; ++i) {
        int x = i * 2;
        out[i] = (t[x - 2] + t[x + 2] + 4 * (t[x - 1] + t[x + 1]) + 6 * t[x]) >> 8;
    }
}

namespace {
struct Points {
    std::vector<float> x, y, key, grad, ja, jb;
    void resize(size_t n) {
        for (auto* p : {&x, &y, &key, &grad, &ja, &jb})
            p->resize(n);
    }
    size_t bytes() const {
        return (x.capacity() + y.capacity() + key.capacity() + grad.capacity() + ja.capacity() +
                jb.capacity()) *
               sizeof(float);
    }
};
struct Level {
    int w, h, tile, n;
    std::vector<uint8_t> img[2];
    Points pts[2];
    Level(int W, int H) : w(W), h(H), tile(tileSize(W, H)), n((w / tile) * (h / tile)) {
        for (int a : {0, 1}) {
            img[a].resize(size_t(w) * h + 4);
            pts[a].resize(n);
        }
    }
    Gray gray(int a) const { return {img[a].data(), w, h, size_t(w)}; }
};
inline void maxRow(uint16_t* __restrict best, const uint8_t* a, const uint8_t* b, int n, int rank) {
#ifdef VSTAB_RUNTIME_SVE2
    static const bool sve = (getauxval(AT_HWCAP2) & HWCAP2_SVE2) != 0;
    if (sve)
        return maxRowSVE2(best, a, b, n, rank);
#endif
    for (int x = 0; x < n; ++x) {
        int score = 32 * std::abs(a[x] - b[x]) + rank;
        best[x] = std::max(best[x], uint16_t(score));
    }
}
// One strip keeps one packed (magnitude, inverse row) per column and
// direction. The first occurrence wins both vertical and horizontal ties.
void strip(Level& layer, int y, uint16_t* tmp) {
    auto g = layer.gray(1);
    int w = g.w, t = layer.tile;
    std::fill_n(tmp, 2 * w, uint16_t(0));
    for (int j = 0; j < t; ++j) {
        auto* r = g.row(y + j);
        maxRow(tmp + 1, r, r + 2, w - 2, t - j);
        for (int x : {0, w - 1})
            tmp[x] = std::max(tmp[x],
                              uint16_t(32 * std::abs(g.at(x + 1, y + j) - g.at(x - 1, y + j)) + t - j));
        maxRow(tmp + w, g.row(y + j - 1), g.row(y + j + 1), w, t - j);
    }
    for (int a : {0, 1}) {
        auto& p = layer.pts[a];
        auto* scores = tmp + a * w;
        int k = (y / t) * (w / t);
        for (int i = 0; i <= w - t; i += t, ++k) {
            uint16_t best = 0;
            for (int x = i; x < i + t; ++x)
                best = std::max(best, scores[x]);
            int x = i;
            while (scores[x] != best)
                ++x;
            int v = y + t - (best & 31);
            float d = a ? g.at(x, v + 1) - g.at(x, v - 1) : g.at(x + 1, v) - g.at(x - 1, v);
            float u = x - .5f * w, z = v - .5f * g.h;
            p.x[k] = x;
            p.y[k] = v;
            p.key[k] = g.at(x, v);
            p.grad[k] = d;
            p.ja[k] = d * (a ? z : u) / w;
            p.jb[k] = d * (a ? u : -z) / w;
        }
    }
}
template <int C, bool RGB = false> void convert(Frame f, uint8_t* dst) {
    for (int y = 0; y < f.height; ++y) {
        auto* src = f.data + y * f.pitch;
        if constexpr (C == 1)
            std::memcpy(dst, src, f.width);
        int x = 0;
        if constexpr (C > 1) {
#ifdef __ARM_NEON
            for (; x + 8 <= f.width; x += 8) {
                uint8x8_t first, green, last;
                if constexpr (C == 3) {
                    auto p = vld3_u8(src + x * C);
                    first = p.val[0];
                    green = p.val[1];
                    last = p.val[2];
                } else {
                    auto p = vld4_u8(src + x * C);
                    first = p.val[0];
                    green = p.val[1];
                    last = p.val[2];
                }
                auto b = vmovl_u8(RGB ? last : first), g = vmovl_u8(green),
                     r = vmovl_u8(RGB ? first : last);
                auto convert4 = [](uint16x4_t B, uint16x4_t G, uint16x4_t R) {
                    auto v = vmlal_n_u16(vmull_n_u16(B, 3735), G, 19235);
                    return vrshrn_n_u32(vmlal_n_u16(v, R, 9798), 15);
                };
                auto lo = convert4(vget_low_u16(b), vget_low_u16(g), vget_low_u16(r));
                auto hi = convert4(vget_high_u16(b), vget_high_u16(g), vget_high_u16(r));
                vst1_u8(dst + x, vmovn_u16(vcombine_u16(lo, hi)));
            }
#endif
            for (; x < f.width; ++x) {
                const uint8_t* p = src + C * x;
                dst[x] = (3735 * p[RGB ? 2 : 0] + 19235 * p[1] + 9798 * p[RGB ? 0 : 2] + 16384) >> 15;
            }
        }
        dst += f.width;
    }
}
using Matrix = double[4][4];
// Pivoted elimination, with an eigenvalue bound for ill-conditioned systems.
bool invert(Matrix& h, Matrix& inv) {
    double bound = 0;
    for (int r = 0; r < 4; ++r) {
        double s = 0;
        for (int c = 0; c < 4; ++c)
            s += std::abs(h[r][c]);
        bound = std::max(bound, s);
    }
    if (!(bound > 1e-12))
        return false;
    for (int pass = 0; pass < 2; ++pass) {
        Matrix a;
        std::memcpy(a, h, sizeof(a));
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 4; ++k)
                inv[i][k] = double(i == k);
            if (pass)
                a[i][i] += bound * 1e-6;
        }
        int col = 0;
        for (; col < 4; ++col) {
            int pivot = col;
            for (int i = col + 1; i < 4; ++i)
                if (std::abs(a[i][col]) > std::abs(a[pivot][col]))
                    pivot = i;
            if (std::abs(a[pivot][col]) < bound * (pass ? 1e-14 : 1e-6))
                break;
            if (pivot != col) {
                std::swap(a[pivot], a[col]);
                std::swap(inv[pivot], inv[col]);
            }
            double scale = 1 / a[col][col];
            for (int k = 0; k < 4; ++k) {
                a[col][k] *= scale;
                inv[col][k] *= scale;
            }
            for (int i = 0; i < 4; ++i)
                if (i != col) {
                    double m = a[i][col];
                    for (int k = 0; k < 4; ++k) {
                        inv[i][k] -= m * inv[col][k];
                        a[i][k] -= m * a[col][k];
                    }
                }
        }
        if (col == 4)
            return true;
    }
    return false;
}
template <bool Lanczos>
void residuals(Gray g, const Points& p, int n, SimilarityTransform t, float* __restrict out) {
    float a = 1 + t.A, b = t.B, tx = t.TX - .5 * t.A * g.w + .5 * t.B * g.h,
          ty = t.TY - .5 * t.B * g.w - .5 * t.A * g.h;
    int i = 0;
#if defined(__AVX512F__)
    if constexpr (!Lanczos) {
        for (; i + 16 <= n; i += 16) {
            auto x = _mm512_loadu_ps(&p.x[i]), y = _mm512_loadu_ps(&p.y[i]);
            auto clamp = [](__m512 v, int m) {
                return _mm512_min_ps(_mm512_set1_ps(m - 1), _mm512_max_ps(_mm512_setzero_ps(), v));
            };
            auto u = clamp(x * a - y * b + _mm512_set1_ps(tx), g.w);
            auto v = clamp(y * a + x * b + _mm512_set1_ps(ty), g.h);
            auto ix = _mm512_cvttps_epi32(u), iy = _mm512_cvttps_epi32(v);
            auto dx = u - _mm512_cvtepi32_ps(ix), dy = v - _mm512_cvtepi32_ps(iy);
            auto addr = _mm512_add_epi32(ix, _mm512_mullo_epi32(iy, _mm512_set1_epi32(g.w)));
            auto row = [&](__m512i offsets) {
                auto q = _mm512_i32gather_epi32(offsets, g.p, 1);
                auto mask = _mm512_set1_epi32(255);
                auto l = _mm512_cvtepi32_ps(_mm512_and_si512(q, mask));
                auto r = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(q, 8), mask));
                return l + (r - l) * dx;
            };
            auto lower = _mm512_cmplt_epi32_mask(iy, _mm512_set1_epi32(g.h - 1));
            auto top = row(addr),
                 bot = row(_mm512_mask_add_epi32(addr, lower, addr, _mm512_set1_epi32(g.w)));
            _mm512_storeu_ps(out + i, _mm512_loadu_ps(&p.key[i]) - (top + dy * (bot - top)));
        }
    }
#elif defined(__ARM_NEON) && !defined(__ARM_BIG_ENDIAN)
    if constexpr (!Lanczos) {
        for (; i + 4 <= n; i += 4) {
            auto x = vld1q_f32(&p.x[i]), y = vld1q_f32(&p.y[i]);
            auto clamp = [](float32x4_t v, int m) {
                return vminq_f32(vdupq_n_f32(m - 1), vmaxq_f32(vdupq_n_f32(0), v));
            };
            auto u = clamp(vfmsq_n_f32(vmulq_n_f32(x, a), y, b) + vdupq_n_f32(tx), g.w);
            auto v = clamp(vfmaq_n_f32(vmulq_n_f32(y, a), x, b) + vdupq_n_f32(ty), g.h);
            auto ix = vcvtq_u32_f32(u), iy = vcvtq_u32_f32(v);
            auto dx = u - vcvtq_f32_u32(ix), dy = v - vcvtq_f32_u32(iy);
            auto index = vmlaq_n_u32(ix, iy, g.w);
            auto row = [&](uint32x4_t offsets) {
                // Packed unaligned fetches are safe in the four-byte
                // guard after each owned plane. Edge weights are zero.
                uint32x4_t q;
                for (int j = 0; j < 4; ++j) {
                    uint32_t word;
                    std::memcpy(&word, g.p + offsets[j], sizeof(word));
                    q[j] = word;
                }
                auto l = vcvtq_f32_u32(vandq_u32(q, vdupq_n_u32(255)));
                auto r = vcvtq_f32_u32(vandq_u32(vshrq_n_u32(q, 8), vdupq_n_u32(255)));
                return vfmaq_f32(l, r - l, dx);
            };
            auto low = vcltq_u32(iy, vdupq_n_u32(g.h - 1));
            auto top = row(index), bot = row(index + vandq_u32(low, vdupq_n_u32(g.w)));
            vst1q_f32(out + i, vld1q_f32(&p.key[i]) - vfmaq_f32(top, bot - top, dy));
        }
    }
#endif
#if defined(__AVX2__)
    if constexpr (!Lanczos) {
        if (int64_t(g.w) * g.h < INT32_MAX)
            for (; i + 8 <= n; i += 8) {
                auto x = _mm256_loadu_ps(&p.x[i]), y = _mm256_loadu_ps(&p.y[i]);
                auto clamp = [](__m256 v, int m) {
                    return _mm256_min_ps(_mm256_set1_ps(m - 1), _mm256_max_ps(_mm256_setzero_ps(), v));
                };
                auto u = clamp(x * a - y * b + _mm256_set1_ps(tx), g.w);
                auto v = clamp(y * a + x * b + _mm256_set1_ps(ty), g.h);
                auto ix = _mm256_cvttps_epi32(u), iy = _mm256_cvttps_epi32(v);
                auto dx = u - _mm256_cvtepi32_ps(ix), dy = v - _mm256_cvtepi32_ps(iy);
                auto addr = _mm256_add_epi32(ix, _mm256_mullo_epi32(iy, _mm256_set1_epi32(g.w)));
                auto row = [&](__m256i offsets) {
                    auto q = _mm256_i32gather_epi32(reinterpret_cast<const int*>(g.p), offsets, 1);
                    auto mask = _mm256_set1_epi32(255);
                    auto l = _mm256_cvtepi32_ps(_mm256_and_si256(q, mask));
                    auto r = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(q, 8), mask));
                    return l + (r - l) * dx;
                };
                auto top = row(addr),
                     bot = row(_mm256_add_epi32(
                         addr, _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(g.h - 1), iy),
                                                _mm256_set1_epi32(g.w))));
                _mm256_storeu_ps(out + i, _mm256_loadu_ps(&p.key[i]) - (top + dy * (bot - top)));
            }
    }
#endif
    for (; i < n; ++i) {
        float u = p.x[i] * a - p.y[i] * b + tx, v = p.y[i] * a + p.x[i] * b + ty;
        out[i] = p.key[i] - sample<Lanczos>(g, u, v);
    }
}
double change(SimilarityTransform x, SimilarityTransform y, int w, int h) {
    double a = x.A - y.A, b = x.B - y.B, u = x.TX - y.TX, v = x.TY - y.TY;
    double max2 = 0;
    for (double i : {-.5 * w, .5 * w - 1})
        for (double j : {-.5 * h, .5 * h - 1}) {
            double dx = a * i - b * j + u, dy = b * i + a * j + v;
            max2 = std::max(max2, dx * dx + dy * dy);
        }
    return std::sqrt(max2);
}
} // namespace

struct Aligner::State {
    Format format;
    int minW, minH, idx = -1, phaseLevel;
    std::vector<Level> levels;
    std::vector<uint16_t> temp;

    std::vector<float> diff;
    Points sel[2];
    Phase phase;
    std::optional<Point> previous;
    State(Frame f, const VideoAlignerParams& p)
        : format(f.format), minW(p.pyramid_min_width), minH(p.pyramid_min_height) {
        int w = f.width, h = f.height, n = 0;
        temp.resize(3 * w + 4);
        do {
            levels.emplace_back(w, h);
            n = std::max(n, levels.back().n);
            w /= 2;
            h /= 2;
        } while (w >= std::max(minW, 32) && h >= std::max(minH, 14));
        phaseLevel = std::min(2, int(levels.size()) - 1);
        auto& l = levels[phaseLevel];
        phase.init(l.w, l.h);

        diff.resize(n);
        for (auto& s : sel)
            s.resize(n);
    }
    void pyramid(Frame f, Timings& times) {
        idx = idx < 0 ? 0 : 1 - idx;
        phase.invalidate(idx);
        {
            Timer timer(times.pyramid);
            auto* dst = levels[0].img[idx].data();
            if (f.format == Format::RGBA32)
                convert<4, true>(f, dst);
            else if (f.channels() == 4)
                convert<4>(f, dst);
            else if (f.channels() == 3)
                convert<3>(f, dst);
            else
                convert<1>(f, dst);
        }
        for (size_t i = 0; i < levels.size(); ++i) {
            auto& l = levels[i];
            Timer timer(idx ? times.key : times.pyramid);
            for (int y = 0; y < l.h; y += l.tile) {
                if (i + 1 < levels.size()) {
                    auto& next = levels[i + 1];
                    for (int row = y / 2; row < std::min((y + l.tile) / 2, next.h); ++row)
                        downRow(l.gray(idx), row, next.img[idx].data() + size_t(row) * next.w,
                                temp.data() + 2 * l.w);
                }
                if (idx && y + l.tile <= l.h)
                    strip(l, y, temp.data());
            }
        }
    }
    template <bool Lanczos> bool refine(SimilarityTransform& t, int start, const VideoAlignerParams& p) {
        for (int level = start; level >= 0; --level) {
            auto& l = levels[level];
            const Gray g = l.gray(0);
            // The coarse fit already excluded large outliers. Admit more
            // texture for subpixel refinement at the finest level.
            float fraction = p.smallest_fraction;
            if (!level)
                fraction = std::min(1.f, fraction * (86.f / 77.f));
            int n = std::min(l.n, int(l.n * fraction));
            if (n < 16)
                return false;
            Matrix H{}, inv;
            int selected[2];
            for (int a : {0, 1}) {
                auto& q = l.pts[a];
                auto& s = sel[a];
                residuals<Lanczos>(g, q, l.n, t, diff.data());
                // Equal residuals have equal evidence. Retain the full cutoff bin.
                int hist[256]{};
                for (int i = 0; i < l.n; ++i)
                    ++hist[std::min(255, int(std::abs(diff[i])))];
                int cutoff = 0, count = hist[0];
                while (count < n)
                    count += hist[++cutoff];
                int i = 0;
                for (int j = 0; j < l.n; ++j) {
                    if (std::min(255, int(std::abs(diff[j]))) > cutoff)
                        continue;
                    s.x[i] = q.x[j];
                    s.y[i] = q.y[j];
                    s.key[i] = q.key[j];
                    double x = q.ja[j], y = q.jb[j], d = q.grad[j];
                    // Bound the leverage of high-contrast foreground features.
                    // Fine detail tolerates twice the gradient scale.
                    double scale2 = level ? 1024. : 4096.;
                    double weight = scale2 / (scale2 + d * d);
                    float u = x * weight, v = y * weight, z = d * weight;
                    s.ja[i] = u;
                    s.jb[i] = v;
                    s.grad[i] = z;
                    H[0][0] += u * x;
                    H[0][1] += u * y;
                    H[1][1] += v * y;
                    H[0][2 + a] += u * d;
                    H[1][2 + a] += v * d;
                    H[2 + a][2 + a] += z * d;
                    ++i;
                }
                selected[a] = i;
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < i; ++j)
                    H[i][j] = H[j][i];
            if (!invert(H, inv))
                return false;
            auto initial = t;
            for (int iter = 0;; ++iter) {
                double r[4]{};
                for (int a : {0, 1}) {
                    auto& s = sel[a];
                    residuals<Lanczos>(g, s, selected[a], t, diff.data());
                    double x = 0, y = 0, z = 0;
                    for (int i = 0; i < selected[a]; ++i) {
                        x += diff[i] * s.ja[i];
                        y += diff[i] * s.jb[i];
                        z += diff[i] * s.grad[i];
                    }
                    r[0] += x;
                    r[1] += y;
                    r[2 + a] = z;
                }
                // The original factors 2 (inverse) and 1/2 (RHS) cancel.
                double dt[4]{};
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        dt[i] += inv[i][j] * r[j];
                SimilarityTransform step{dt[0] / g.w, dt[1] / g.w, dt[2], dt[3]};
                auto old = t;
                t = step.compose(t);
                if (!t.isFiniteAndInvertible())
                    return false;
                if (change(t, old, g.w, g.h) < p.threshold)
                    break;
                if (iter + 1 >= p.max_iters)
                    return false;
            }
            if (change(t, initial, g.w, g.h) > p.max_displacement)
                return false;
            if (level)
                t = LiftSimilarityToFinerLevel(t, g.w, g.h, levels[level - 1].w, levels[level - 1].h);
        }
        return true;
    }
};
Aligner::Aligner() = default;
Aligner::~Aligner() = default;
void Aligner::reset() {
    state.reset();
    timings = {};
}
size_t Aligner::storageBytes() const {
    if (!state)
        return 0;
    auto& s = *state;
    size_t n = sizeof(s) + s.levels.capacity() * sizeof(Level) + s.temp.capacity() * sizeof(uint16_t) +
               s.diff.capacity() * sizeof(float) + s.phase.storageBytes();
    for (int i : {0, 1}) {
        n += s.sel[i].bytes();
        for (auto& l : s.levels)
            n += l.img[i].capacity() + l.pts[i].bytes();
    }
    return n;
}
bool Aligner::align(Frame f, SimilarityTransform& out, const VideoAlignerParams& p) {
    out = {};
    if (!f.valid() || int64_t(f.width) * f.height > INT32_MAX / 2 || f.width < 32 || f.height < 14 ||
        !ValidVideoAlignerParams(p) || (state && state->format != f.format))
        return false;
    if (!state || state->levels[0].w != f.width || state->levels[0].h != f.height ||
        p.pyramid_min_width != state->minW || p.pyramid_min_height != state->minH)
        state = std::make_unique<State>(f, p);
    auto& s = *state;
    bool first = s.idx < 0;
    s.pyramid(f, timings);
    auto prior = s.previous;
    s.previous.reset();
    if (first)
        return false;
    auto& img = s.levels[0].img[0];
    if (std::all_of(img.begin(), img.end() - 4, [v = img[0]](uint8_t x) { return x == v; }))
        return false;
    int start = int(s.levels.size()) - 1;
    SimilarityTransform t;
    if (p.phase_correlate) {
        Timer timer(timings.phase);
        auto& l = s.levels[s.phaseLevel];
        Point shift;
        if (s.phase.shift(l.gray(1 - s.idx), l.gray(s.idx), s.idx, shift, prior ? &*prior : nullptr,
                          p.phase_correlate_threshold) > p.phase_correlate_threshold) {
            start = s.phaseLevel;
            t.TX = s.idx ? -shift.x : shift.x;
            t.TY = s.idx ? -shift.y : shift.y;
        }
    }
    Timer timer(timings.solve);
    auto seed = t;
    if (!s.refine<false>(t, start, p)) {
        t = seed;
        if (!s.refine<true>(t, start, p))
            return false;
    }
    VSTAB_TRY {
        if (s.idx)
            t = t.inverse();
    }
    VSTAB_DOMAIN_ERROR { return false; }
    if (!t.isFiniteAndInvertible())
        return false;
    double scale = 1 << s.phaseLevel;
    s.previous = Point{t.TX / scale, t.TY / scale};
    out = t;
    return true;
}
} // namespace vstab
