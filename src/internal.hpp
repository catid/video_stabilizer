#pragma once
#include "vstab.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#ifdef VSTAB_PROFILE
#include <chrono>
#endif
namespace vstab {
#ifdef VSTAB_WASM_CLOCK
extern "C" __attribute__((import_module("env"), import_name("now"))) double vstab_now();
#endif
struct Timer {
#ifdef VSTAB_WASM_CLOCK
    double start = vstab_now();
    double& value;
    explicit Timer(double& dest) : value(dest) {}
    ~Timer() { value += vstab_now() - start; }
#elif defined(VSTAB_PROFILE)
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();
    double& value;
    explicit Timer(double& dest) : value(dest) {}
    ~Timer() { value += std::chrono::duration<double, std::micro>(Clock::now() - start).count(); }
#else
    explicit Timer(double&) {}
#endif
};
inline int tileSize(int w, int h) {
    int tile = 2;
    for (int t = 4; t <= 20 && w / t >= 16 && h / t >= 7 && (w / t) * (h / t) >= 1000; t += 2)
        tile = t;
    return tile;
}
struct Gray {
    const uint8_t* p;
    int w, h;
    size_t pitch;
    const uint8_t* row(int y) const { return p + std::clamp(y, 0, h - 1) * pitch; }
    int at(int x, int y) const { return row(y)[std::clamp(x, 0, w - 1)]; }
};
void downRow(Gray, int y, uint8_t* out, uint16_t* temp);
inline float lanczos(float x) {
    float t = x * x, edge = 1 - .25f * t;
    float q = 7.272864375e-06f;
    q = -.0001795544927f + q * t;
    q = .002414663092f + q * t;
    q = -.02235359369f + q * t;
    q = .1421618247f + q * t;
    q = -.5561658165f + q * t;
    q = 1 + q * t;
    return (1 - t) * edge * edge * q;
}
template <bool Lanczos> inline float sample(Gray g, float x, float y) {
    x = std::min(float(g.w), std::max(-1.f, x));
    y = std::min(float(g.h), std::max(-1.f, y));
    int u = int(std::floor(x)), v = int(std::floor(y));
    float dx = x - u, dy = y - v;
    if constexpr (!Lanczos) {
        float a = g.at(u, v), b = g.at(u, v + 1);
        a += dx * (g.at(u + 1, v) - a);
        b += dx * (g.at(u + 1, v + 1) - b);
        return a + dy * (b - a);
    }
    float k[4], denom = 0, num = 0;
    for (int i = 0; i < 4; ++i)
        k[i] = lanczos(dx + 1 - i);
    for (int j = 0; j < 4; ++j) {
        float wy = lanczos(dy + 1 - j);
        for (int i = 0; i < 4; ++i) {
            float weight = wy * k[i];
            num += weight * g.at(u + i - 1, v + j - 1);
            denom += weight;
        }
    }
    return num / denom;
}
struct Phase {
    struct Plan;
    std::unique_ptr<Plan> plan;
    Phase();
    ~Phase();
    void init(int w, int h);
    void invalidate(int n);
    double shift(Gray prev, Gray curr, int index, Point& result, const Point* prior = nullptr, double threshold = .1);
    size_t storageBytes() const;
};
} // namespace vstab
