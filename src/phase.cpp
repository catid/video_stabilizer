#include "internal.hpp"
#include <array>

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
using Vec = float __attribute__((vector_size(lanes * 4)));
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
struct C {
    float r, i;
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
    std::vector<int> perm;
    std::vector<Stage> stages;
    std::vector<Root> tw;
    std::vector<Z> data;
    explicit FFT(int n) : perm(n), data(n) {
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
    }
    size_t bytes() const {
        return data.capacity() * sizeof(Z) + tw.capacity() * sizeof(Root) +
               perm.capacity() * sizeof(int) + stages.capacity() * sizeof(Stage);
    }
    template <int F> void stage(Stage st) {
        const int m = st.m;
        for (int b = 0; b < int(data.size()); b += m * F)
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
    std::vector<C> mid, spec[2];
    bool valid[2]{};
    float gauss[4]{};
    Plan(int W, int H)
        : w(optimal(W)), h(optimal(H)), pitch((w / 2 + lanes) / lanes * lanes), rows(w), cols(h),
          tmp(w * h), res(w * h), local(w * h), mid(pitch * h), spec{mid, mid} {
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
            for (int x = 0; x < W; ++x)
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
    // Pack two real rows in one complex FFT. Unpack only nonnegative
    // frequencies before the vertical pass. Conjugate both passes on inverse.
    void horizontal(bool inverse) {
        auto* d = rows.data.data();
        for (int y = 0; y < h; y += lanes * 2) {
            int count = std::min(lanes, (h - y) / 2);
            if (!inverse) {
                for (int i = 0; i < w; ++i) {
                    int x = rows.perm[i];
                    auto& z = d[i];
                    z = Z{};
                    for (int l = 0; l < count; ++l) {
                        z.r[l] = res[(y + l * 2) * w + x];
                        z.i[l] = res[(y + l * 2 + 1) * w + x];
                    }
                }
                rows.run();
                for (int x = 0; x <= w / 2; ++x) {
                    const Z& a = d[x];
                    const Z& b = d[x ? w - x : 0];
                    for (int l = 0; l < count; ++l) {
                        C* dst = &mid[(y + 2 * l) * pitch + x];
                        dst[0] = {.5f * (a.r[l] + b.r[l]), .5f * (a.i[l] - b.i[l])};
                        dst[pitch] = {.5f * (a.i[l] + b.i[l]), .5f * (b.r[l] - a.r[l])};
                    }
                }
            } else {
                for (int i = 0; i < w; ++i) {
                    int x = rows.perm[i], k = x <= w / 2 ? x : w - x;
                    float sign = x <= w / 2 ? 1.f : -1.f;
                    auto& z = d[i];
                    z = Z{};
                    for (int l = 0; l < count; ++l) {
                        auto* p = &mid[(y + 2 * l) * pitch + k];
                        z.r[l] = p[0].r - sign * p[pitch].i;
                        z.i[l] = -sign * p[0].i - p[pitch].r;
                    }
                }
                rows.run();
                for (int x = 0; x < w; ++x)
                    for (int l = 0; l < count; ++l) {
                        res[(y + 2 * l) * w + x] = d[x].r[l];
                        res[(y + 2 * l + 1) * w + x] = -d[x].i[l];
                    }
            }
        }
    }
    void vertical(int index, bool inverse) {
        auto* d = cols.data.data();
        auto* curr = spec[index].data();
        auto* prev = spec[1 - index].data();
        for (int x = 0; x < pitch; x += lanes) {
            for (int i = 0; i < h; ++i) {
                int base = cols.perm[i] * pitch + x;
                Z z;
                for (int l = 0; l < lanes; ++l) {
                    int k = base + l;
                    if (inverse) {
                        C a = curr[k], b = prev[k];
                        z.r[l] = a.r * b.r + a.i * b.i;
                        z.i[l] = a.r * b.i - a.i * b.r;
                    } else {
                        z.r[l] = mid[k].r;
                        z.i[l] = mid[k].i;
                    }
                }
                d[i] = z;
            }
            cols.run();
            for (int y = 0; y < h; ++y)
                for (int l = 0; l < lanes; ++l) {
                    int k = y * pitch + x + l;
                    float a = d[y].r[l], b = d[y].i[l];
                    if (inverse)
                        mid[k] = {a, -b};
                    else {
                        float m = 1 / std::sqrt(a * a + b * b + 1e-12f);
                        curr[k] = {a * m, b * m};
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
    return sizeof(p) + p.rows.bytes() + p.cols.bytes() + 3 * p.mid.capacity() * sizeof(C) +
           3 * p.tmp.capacity() * sizeof(float);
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
