#include "internal.hpp"
#include <array>
#if defined(__AVX2__) && !defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace vstab {
namespace {
// Batched decimation in time. The batch dimension is contiguous, so each
// vector lane computes an independent 1-D transform with one shared twiddle.
#if defined(__AVX512F__)
constexpr int lanes = 16;
#elif defined(__AVX2__)
constexpr int lanes = 8;
#else
constexpr int lanes = 4;
#endif
#if defined(_MSC_VER) && !defined(__clang__)
// MSVC has no GNU vector extensions. Keep the batch layout used by
// the memcpy transposes and let the compiler vectorize the arithmetic.
template <int N> struct Batch {
    float data[N];
    float& operator[](int i) { return data[i]; }
    float operator[](int i) const { return data[i]; }
    friend Batch operator+(Batch a, Batch b) {
        for (int i = 0; i < N; ++i) a[i] += b[i];
        return a;
    }
    friend Batch operator-(Batch a, Batch b) {
        for (int i = 0; i < N; ++i) a[i] -= b[i];
        return a;
    }
    friend Batch operator-(Batch a) {
        for (float& x : a.data) x = -x;
        return a;
    }
    friend Batch operator*(Batch a, Batch b) {
        for (int i = 0; i < N; ++i) a[i] *= b[i];
        return a;
    }
    friend Batch operator*(Batch a, float b) {
        for (float& x : a.data) x *= b;
        return a;
    }
    friend Batch operator*(float a, Batch b) { return b * a; }
};
using Vec = Batch<lanes>;
#else
using Vec = float __attribute__((vector_size(lanes * 4)));
#endif
struct Z {
    Vec r, i;
};
inline Z operator+(Z x, Z y) { return {x.r + y.r, x.i + y.i}; }
inline Z operator-(Z x, Z y) { return {x.r - y.r, x.i - y.i}; }
inline Z operator*(Z x, float a) { return {x.r * a, x.i * a}; }
inline Z j(Z x) { return {-x.i, x.r}; }
struct Root {
    float c, s;
};
int optimal(int n) {
    for (int k = (n + 1) / 2;; ++k) {
        int v = k;
        for (int f : {2, 3, 5})
            while (v % f == 0)
                v /= f;
        if (v == 1)
            return 2 * k;
    }
}

struct FFT {
    struct Stage {
        int m, radix, base;
    };
    std::vector<int> perm, order;
    std::vector<Stage> stages;
    std::vector<Root> tw;
    std::vector<Z> data;
    explicit FFT(int n, int guard = 0) : perm(n), order(n), data(n + guard) {
        int m = 1;
        while (m < n) {
            int f = (n / m) % 4 == 0 ? 4 : (n / m) % 2 == 0 ? 2 : (n / m) % 3 == 0 ? 3 : 5;
            stages.push_back({m, f, int(tw.size())});
            for (int k = 0; k < m; ++k)
                for (int a = 1; a < f; ++a) {
                    double angle = -6.283185307179586 * (double(a) * k) / (m * f);
                    tw.push_back({float(std::cos(angle)), float(std::sin(angle))});
                }
            for (int i = 0; i < n; ++i)
                perm[i] = perm[i] * f + (i / m) % f;
            m *= f;
        }
        for (int i = 0; i < n; ++i)
            order[perm[i]] = i;
    }
    size_t bytes() const {
        return data.capacity() * sizeof(Z) + tw.capacity() * sizeof(Root) +
               (perm.capacity() + order.capacity()) * sizeof(int) + stages.capacity() * sizeof(Stage);
    }
    template <int F>
#if defined(__AVX2__) && !defined(__AVX512F__)
    // Keep the radix constants local to their stage on 16-register ISAs.
#ifdef _MSC_VER
    __declspec(noinline)
#else
    __attribute__((noinline))
#endif
#endif
    void
    stage(Stage st) {
        const int m = st.m;
        for (int b = 0; b < int(perm.size()); b += m * F)
            for (int k = 0; k < m; ++k) {
                auto* d = data.data() + b + k;
                auto load = [&](int a) {
                    auto w = tw[st.base + k * (F - 1) + a - 1];
                    Z x = d[a * m];
                    return Z{x.r * w.c - x.i * w.s, x.i * w.c + x.r * w.s};
                };
                Z a = d[0], b1 = load(1);
                if constexpr (F == 2) {
                    d[0] = a + b1;
                    d[m] = a - b1;
                } else if constexpr (F == 3) {
                    Z c = load(2), s = b1 + c, t = j(b1 - c) * .86602540378f;
                    d[0] = a + s;
                    d[m] = a - s * .5f - t;
                    d[2 * m] = a - s * .5f + t;
                } else if constexpr (F == 4) {
                    Z c = load(2), e = load(3), s = a + c, t = b1 + e, u = a - c, v = j(b1 - e);
                    d[0] = s + t;
                    d[m] = u - v;
                    d[2 * m] = s - t;
                    d[3 * m] = u + v;
                } else {
                    Z c = load(2), e = load(3), g = load(4);
                    Z s = b1 + g, t = c + e, u = j(b1 - g), v = j(c - e);
                    Z p = a + s * .309016994f - t * .809016994f,
                      q = a + t * .309016994f - s * .809016994f;
                    Z l = u * .951056516f + v * .587785252f, r = u * .587785252f - v * .951056516f;
                    d[0] = a + s + t;
                    d[m] = p - l;
                    d[4 * m] = p + l;
                    d[2 * m] = q - r;
                    d[3 * m] = q + r;
                }
            }
    }
    void run() {
        for (auto st : stages)
            switch (st.radix) {
            case 2:
                stage<2>(st);
                break;
            case 3:
                stage<3>(st);
                break;
            case 4:
                stage<4>(st);
                break;
            case 5:
                stage<5>(st);
                break;
            }
    }
};
inline int reflect(int x, int n) { return x < 0 ? -x : x >= n ? 2 * (n - 1) - x : x; }
bool constant(Gray g) {
    for (int y = 0; y < g.h; ++y)
        for (int x = 0; x < g.w; ++x)
            if (g.row(y)[x] != g.p[0])
                return false;
    return true;
}
} // namespace

struct Phase::Plan {
    int w, h, pitch;
    FFT rows, cols;
    std::vector<float> tmp, res, local;
    std::vector<Z> mid, spec[2];
    bool valid[2]{};
    float gauss[4]{};
    Plan(int W, int H)
        : w(optimal(W)), h(optimal(H)), pitch((w / 2 + lanes) / lanes * lanes), rows(w), cols(h, 7),
          tmp(size_t(w) * h), res(size_t(w) * ((h + 7) / 8 * 8)), local(size_t(w) * h),
          mid(size_t(2) * pitch * ((h + 2 * lanes - 1) / (2 * lanes))),
          spec{std::vector<Z>(size_t(pitch) / lanes * h), std::vector<Z>(size_t(pitch) / lanes * h)} {
        double sum = 0;
        for (int i = 0; i < 4; ++i) {
            gauss[i] = std::exp(-i * i / (2 * 1.6 * 1.6));
            sum += gauss[i] * (i ? 2 : 1);
        }
        for (auto& a : gauss)
            a /= sum;
    }
    void normalize(Gray g) {
        const int W = g.w, H = g.h;
        for (int y = 0; y < H; ++y) {
            auto* p = g.row(y);
            auto* d = tmp.data() + y * w;
            auto edge = [&](int x) {
                d[x] = gauss[0] * p[x];
                for (int k = 1; k <= 3; ++k)
                    d[x] += gauss[k] * (p[reflect(x - k, W)] + p[reflect(x + k, W)]);
            };
            for (int x = 0; x < 3; ++x)
                edge(x);
            for (int x = 3; x < W - 3; ++x)
                d[x] = gauss[0] * p[x] + gauss[1] * (p[x - 1] + p[x + 1]) +
                       gauss[2] * (p[x - 2] + p[x + 2]) + gauss[3] * (p[x - 3] + p[x + 3]);
            for (int x = W - 3; x < W; ++x)
                edge(x);
        }
        for (int y = 0; y < H; ++y) {
            auto* r = res.data() + y * w;
            auto* p = g.row(y);
            const float* a[7];
            for (int k = -3; k <= 3; ++k)
                a[k + 3] = tmp.data() + reflect(y + k, H) * w;
            int col = 0;
#if defined(__AVX2__) && !defined(__AVX512F__) && (!defined(_MSC_VER) || defined(__clang__))
            // Widen just eight luma samples before applying the vertical
            // filter. Widening a full 32-byte load exhausts the YMM file.
            for (; col + 8 <= W; col += 8) {
                auto row = [&](int j) { return _mm256_loadu_ps(a[j] + col); };
                auto bytes = _mm_loadl_epi64((const __m128i*)(p + col));
                auto value = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                auto low = gauss[0] * row(3) + gauss[1] * (row(2) + row(4)) +
                           gauss[2] * (row(1) + row(5)) + gauss[3] * (row(0) + row(6));
                _mm256_storeu_ps(r + col, value - low);
            }
#endif
            for (int x = col; x < W; ++x)
                r[x] = p[x] - (gauss[0] * a[3][x] + gauss[1] * (a[2][x] + a[4][x]) +
                               gauss[2] * (a[1][x] + a[5][x]) + gauss[3] * (a[0][x] + a[6][x]));
            float sum = 0;
            auto sq = [&](int x) {
                float v = r[reflect(x, W)];
                return v * v;
            };
            for (int x = -7; x < 7; ++x)
                sum += sq(x);
            for (int x = 0; x < W; ++x) {
                sum += sq(x + 7);
                local[y * w + x] = sum;
                sum -= sq(x - 7);
            }
        }
        std::fill_n(tmp.data(), W, 225.f);
        for (int y = -7; y < 7; ++y)
            for (int x = 0; x < W; ++x)
                tmp[x] += local[reflect(y, H) * w + x];
        for (int y = 0; y < H; ++y) {
            const auto* add = local.data() + reflect(y + 7, H) * w;
            const auto* sub = local.data() + reflect(y - 7, H) * w;
            auto* r = res.data() + y * w;
            for (int x = 0; x < W; ++x) {
                float s = tmp[x] + add[x];
                r[x] *= 15 / std::sqrt(std::max(s, 225.f));
                tmp[x] = s - sub[x];
            }
        }
    }
    // Four consecutive frequencies by four independent transforms. Keep
    // the intermediate spectrum in paired-row order through both passes.
#if defined(_MSC_VER) && !defined(__clang__)
    using Quad = Batch<4>;
#else
    using Quad = float __attribute__((vector_size(16)));
#endif
    static Quad read(const void* p) {
        Quad v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
    static void write(void* p, Quad v) { std::memcpy(p, &v, sizeof(v)); }
    static void transpose(Quad& a, Quad& b, Quad& c, Quad& d) {
#if !defined(__clang__) && (defined(_MSC_VER) || __GNUC__ < 12)
        Quad u{a[0], b[0], c[0], d[0]}, v{a[1], b[1], c[1], d[1]};
        Quad r{a[2], b[2], c[2], d[2]}, s{a[3], b[3], c[3], d[3]};
        a = u;
        b = v;
        c = r;
        d = s;
#else
        Quad ab = __builtin_shufflevector(a, b, 0, 4, 1, 5);
        Quad cd = __builtin_shufflevector(c, d, 0, 4, 1, 5);
        Quad ef = __builtin_shufflevector(a, b, 2, 6, 3, 7);
        Quad gh = __builtin_shufflevector(c, d, 2, 6, 3, 7);
        a = __builtin_shufflevector(ab, cd, 0, 1, 4, 5);
        b = __builtin_shufflevector(ab, cd, 2, 3, 6, 7);
        c = __builtin_shufflevector(ef, gh, 0, 1, 4, 5);
        d = __builtin_shufflevector(ef, gh, 2, 3, 6, 7);
#endif
    }
    static char* part(Vec& v, int lane) { return reinterpret_cast<char*>(&v) + lane * sizeof(float); }
    template <bool Inverse> void realRows(Z* d, int y) {
        for (int row = 0; row < 2; ++row) {
            int x = 0;
            for (; x + 4 <= w; x += 4) {
                auto field = [&](int k) -> Vec& {
                    auto& v = d[Inverse ? k : rows.order[k]];
                    return row ? v.i : v.r;
                };
                auto& a = field(x);
                auto& b = field(x + 1);
                auto& c = field(x + 2);
                auto& e = field(x + 3);
                for (int l = 0; l < lanes && y + 2 * l < h; l += 4) {
                    auto* p = res.data() + (y + 2 * l + row) * w + x;
                    if constexpr (Inverse) {
                        Quad u = read(part(a, l)), v = read(part(b, l)), r = read(part(c, l)),
                             s = read(part(e, l));
                        transpose(u, v, r, s);
                        write(p, row ? -u : u);
                        write(p + 2 * w, row ? -v : v);
                        write(p + 4 * w, row ? -r : r);
                        write(p + 6 * w, row ? -s : s);
                    } else {
                        Quad u = read(p), v = read(p + 2 * w), r = read(p + 4 * w), s = read(p + 6 * w);
                        transpose(u, v, r, s);
                        write(part(a, l), u);
                        write(part(b, l), v);
                        write(part(c, l), r);
                        write(part(e, l), s);
                    }
                }
            }
            for (; x < w; ++x) {
                auto& z = d[Inverse ? x : rows.order[x]];
                auto& v = row ? z.i : z.r;
                for (int l = 0; l < lanes && y + 2 * l < h; ++l) {
                    auto& f = res[(y + 2 * l + row) * w + x];
                    if constexpr (Inverse)
                        f = row ? -v[l] : v[l];
                    else
                        v[l] = f;
                }
            }
        }
    }
    void horizontal(bool inverse) {
        auto* d = rows.data.data();
        for (int y = 0; y < h; y += lanes * 2) {
            auto* m = mid.data() + (y / (lanes * 2)) * (pitch * 2);
            if (!inverse) {
                // The last batch can leave stale lanes. They never mix
                // with valid rows, but repeated FFTs would amplify them.
                if (y + 2 * lanes > h)
                    std::memset(d, 0, size_t(w) * sizeof(Z));
                realRows<false>(d, y);
                rows.run();
                for (int x = 0; x <= w / 2; ++x) {
                    const Z& a = d[x];
                    const Z& b = d[x ? w - x : 0];
                    m[2 * x] = {.5f * (a.r + b.r), .5f * (a.i - b.i)};
                    m[2 * x + 1] = {.5f * (a.i + b.i), .5f * (b.r - a.r)};
                }
            } else {
                for (int x = 0; x <= w / 2; ++x) {
                    const Z& a = m[2 * x];
                    const Z& b = m[2 * x + 1];
                    d[rows.order[x]] = {a.r - b.i, -a.i - b.r};
                    if (x && x != w / 2)
                        d[rows.order[w - x]] = {a.r + b.i, a.i - b.r};
                }
                rows.run();
                realRows<true>(d, y);
            }
        }
    }
    template <bool Inverse> void columns(int x) {
        auto* d = cols.data.data();
        for (int y = 0; y < h; y += 2 * lanes) {
            auto* m = mid.data() + (y / (2 * lanes)) * 2 * pitch + 2 * x;
            for (int row = 0; row < 2; ++row) {
                for (int l = 0; l < lanes && y + 2 * l < h; l += 4) {
                    auto col = [&](int j) -> Z& {
                        int k = y + 2 * (l + j) + row;
                        // cols.data has a seven-row guard for the last tile.
                        return d[Inverse || k >= h ? k : cols.order[k]];
                    };
                    for (int i = 0; i < lanes; i += 4) {
                        for (auto field : {&Z::r, &Z::i}) {
                            auto from = [&](int j) { return part(m[2 * (i + j) + row].*field, l); };
                            auto to = [&](int j) { return part(col(j).*field, i); };
                            auto load = [&](int j) { return read(Inverse ? to(j) : from(j)); };
                            auto store = [&](int j, Quad q) { write(Inverse ? from(j) : to(j), q); };
                            Quad a = load(0), b = load(1), c = load(2), e = load(3);
                            transpose(a, b, c, e);
                            store(0, a);
                            store(1, b);
                            store(2, c);
                            store(3, e);
                        }
                    }
                }
            }
        }
    }
    void vertical(int index, bool inverse) {
        auto* d = cols.data.data();
        for (int x = 0; x < pitch; x += lanes) {
            auto* curr = spec[index].data() + (x / lanes) * h;
            auto* prev = spec[1 - index].data() + (x / lanes) * h;
            if (inverse) {
                for (int i = 0; i < h; ++i) {
                    int k = cols.perm[i];
                    const Z& a = curr[k];
                    const Z& b = prev[k];
                    // Multiply by the conjugate before the inverse transform.
                    d[i] = {a.r * b.r + a.i * b.i, -(a.i * b.r - a.r * b.i)};
                }
            } else
                columns<false>(x);
            cols.run();
            if (inverse) {
                for (int i = 0; i < h; ++i)
                    d[i].i = -d[i].i;
                columns<true>(x);
            } else {
                for (int i = 0; i < h; ++i)
                    for (int l = 0; l < lanes; ++l) {
                        float a = d[i].r[l], b = d[i].i[l];
                        float m = 1 / std::sqrt(a * a + b * b + 1e-12f);
                        curr[i].r[l] = a * m;
                        curr[i].i[l] = b * m;
                    }
            }
        }
    }
    void forward(Gray g, int i) {
        valid[i] = !constant(g);
        if (!valid[i])
            return;
        std::fill(res.begin(), res.end(), 0);
        normalize(g);
        horizontal(false);
        vertical(i, false);
    }
};
Phase::Phase() = default;
Phase::~Phase() = default;
void Phase::init(int w, int h) { plan = std::make_unique<Plan>(w, h); }
void Phase::invalidate(int i) {
    if (plan)
        plan->valid[i] = false;
}
size_t Phase::storageBytes() const {
    if (!plan)
        return 0;
    auto& p = *plan;
    return sizeof(p) + p.rows.bytes() + p.cols.bytes() +
           (p.mid.capacity() + p.spec[0].capacity() + p.spec[1].capacity()) * sizeof(Z) +
           (p.tmp.capacity() + p.res.capacity() + p.local.capacity()) * sizeof(float);
}
namespace {
constexpr int Peaks = 5;
struct Peak {
    float value = 0;
    int x = 0, y = 0;
};

// Strictly local on the FFT torus. Keep a sorted, separated shortlist.
// Once full, only samples above its weakest member need a neighborhood read.
void maxima(const float* surface, int w, int h, Peak* top) {
    for (int j = 0; j < w * h; ++j) {
        float v = surface[j];
        if (v <= top[Peaks - 1].value)
            continue;
        int x = j % w, y = j / w;
        bool peak = true;
        for (int dy = -2; dy <= 2 && peak; ++dy) {
            int row = (y + dy + h) % h * w;
            for (int dx = -2; dx <= 2; ++dx) {
                int k = row + (x + dx + w) % w;
                if (surface[k] > v || (surface[k] == v && k < j)) {
                    peak = false;
                    break;
                }
            }
        }
        if (!peak)
            continue;
        int slot = Peaks - 1;
        while (slot && v > top[slot - 1].value) {
            top[slot] = top[slot - 1];
            --slot;
        }
        top[slot] = {v, x, y};
    }
}

// Sample the common support of each tile. Clip both the influence of
// individual highlights and the vote of any one high-contrast tile.
static float consensus(Gray a, Gray b, Point d, int* errors) {
    if (!(std::abs(d.x) <= a.w * .55 && std::abs(d.y) <= a.h * .55))
        return -1;
    int dx = int(std::round(d.x)), dy = int(std::round(d.y));
    int sum = 0, votes = 0;
    for (int ty = 0; ty < 4; ++ty) {
        for (int tx = 0; tx < 4; ++tx) {
            int loss = 0, count = 0;
            for (int j = 0; j < 4; ++j) {
                int y = ((ty * 4 + j) * 2 + 1) * a.h / 32;
                if (unsigned(y + dy) >= unsigned(a.h))
                    continue;
                auto p = a.p + y * a.pitch;
                auto q = b.p + (y + dy) * b.pitch;
                for (int i = 0; i < 8; ++i) {
                    int x = ((tx * 8 + i) * 2 + 1) * a.w / 64;
                    if (unsigned(x + dx) < unsigned(a.w)) {
                        loss += std::min(16, std::abs(int(p[x]) - q[x + dx]));
                        ++count;
                    }
                }
            }
            if (count >= 8) {
                errors[ty * 4 + tx] = 32 * loss / count + 1;
                sum += std::max(0, 257 - errors[ty * 4 + tx]);
                ++votes;
            }
        }
    }
    return votes ? float(sum) / (256 * std::max(8, votes)) : -1;
}
} // namespace
double Phase::shift(Gray prev, Gray curr, int i, Point& result, const Point* prior, double threshold) {
    auto& p = *plan;
    if (!p.valid[1 - i])
        p.forward(prev, 1 - i);
    p.forward(curr, i);
    if (!p.valid[0] || !p.valid[1])
        return 0;
    p.vertical(i, true);
    p.horizontal(true);
    int w = p.w, h = p.h;
    Peak top[Peaks]{};
    maxima(p.res.data(), w, h, top);
    if (!top[0].value)
        return 0;
    Point primary;
    int reference[16]{};
    float primaryScore = -1;

    float best = -1;
    double confidence = 0;
    for (int k = 0; k < Peaks + (prior ? 3 : 0); ++k) {
        Point d;
        double strength = 0;
        float bonus = 0;
        if (k < Peaks) {
            const auto z = top[k];
            if (!z.value)
                continue;
            double mass = 0, u = 0, v = 0;
            for (int y = -2; y <= 2; ++y)
                for (int x = -2; x <= 2; ++x) {
                    float f = p.res[((z.y + y + h) % h) * w + (z.x + x + w) % w];
                    mass += f;
                    u += f * x;
                    v += f * y;
                }
            bool stable = mass > 1e-5 * w * h && std::abs(u) <= 2.5 * mass && std::abs(v) <= 2.5 * mass;
            if (stable)
                strength = mass / (w * h);
            d = {std::remainder(z.x + (stable ? u / mass : 0), w),
                 std::remainder(z.y + (stable ? v / mass : 0), h)};
            bonus = .045f * z.value / top[0].value + (k ? 0 : .065f);
        } else {
            // Half speed lets the first ordinary pair after a gap recover.
            double m = k == Peaks ? 1 : k == Peaks + 1 ? 2 : .5;
            d = {prior->x * m, prior->y * m};
        }
        if (k == 0)
            primary = d;
        // A nearby seed falls in the same refinement basin. Avoid switching
        // to a stationary overlay from a coherent pan on weak evidence.
        bool opposing = prior && prior->x * prior->x + prior->y * prior->y >= 1 &&
                        primary.x * prior->x + primary.y * prior->y < 0 &&
                        primary.x * d.x + primary.y * d.y < 0;
        if (k && primaryScore >= 0 && !opposing && std::abs(primary.x - d.x) < 6 &&
            std::abs(primary.y - d.y) < 6)
            continue;
        bool follows = false;
        if (prior) {
            double dx = d.x - prior->x, dy = d.y - prior->y;
            double ex = dx - prior->x, ey = dy - prior->y;
            double fx = dx + d.x, fy = dy + d.y;
            double gap = std::min({dx * dx + dy * dy, ex * ex + ey * ey, fx * fx + fy * fy});
            bonus += float(.065 / (1 + .25 * gap));
            follows = gap <= 6.25;
            if (!k && follows)
                bonus += .17f;
        }
        int errors[16]{};
        float agreement = consensus(prev, curr, d, k ? errors : reference);
        if (agreement <= 0)
            continue;
        if (k >= Peaks && agreement >= .45f)
            strength = .5 * agreement;
        if (strength <= threshold)
            continue;
        float score = agreement + bonus;
        if (!k)
            primaryScore = score;
        // For opposing motion, let the spatial majority overrule a glossy
        // object. Each tile gets one vote regardless of residual magnitude.
        if (opposing && follows && primaryScore >= 0) {
            int wins = 0;
            for (int j = 0; j < 16; ++j)
                wins += errors[j] && errors[j] < reference[j];
            if (wins > 8)
                score = std::max(score, primaryScore + (wins - 8) / 16.f);
        }
        if (score > best) {
            best = score;
            confidence = strength;
            result = d;
        }
    }
    return best >= 0 ? confidence : 0;
}
} // namespace vstab
