#pragma once
#include "vstab.hpp"
#include <algorithm>
#include <cmath>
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
struct Gray {
    const uint8_t* p;
    int w, h;
    size_t pitch;
    const uint8_t* row(int y) const { return p + std::clamp(y, 0, h - 1) * pitch; }
    int at(int x, int y) const { return row(y)[std::clamp(x, 0, w - 1)]; }
};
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
