#include "smoother.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>

// Count C++ allocations in this executable only, including vector growth.
static thread_local size_t allocations;
void* operator new(size_t n) {
    ++allocations;
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using Smoother = L1SmootherCenter;
using Mode = SmootherMode;
static std::vector<double> run(const std::vector<double>& y, int past, int future, double sigma,
                               Mode mode = Mode::RobustLinear, double lambda = 4) {
    Smoother s(past, future, lambda, sigma, mode);
    std::vector<double> x;
    auto emit = [&](const Smoother::Result& r) {
        check(x.size() < y.size() && r.source_index == x.size(), "Wrong source");
        check(r.transform.isFiniteAndInvertible(), "Invalid output");
        check(r.valid == std::isfinite(y[x.size()]), "Loss boundary");
        x.push_back(r.transform.TX);
    };
    Smoother::Result r;
    for (double v : y) if (s.update({0, 0, v, 0}, true, r)) emit(r);
    while (s.flush(r)) emit(r);
    check(x.size() == y.size(), "Incomplete drain");
    return x;
}

// KKT certificate: the cumulative residual is a feasible dual variable,
// saturates with the sign of every jump, and ends at zero.
static void testTv() {
    std::mt19937 rng(717);
    for (int n = 1; n <= 48; ++n) for (double lambda : {0., .25, 2., 20., 1000.}) {
        std::vector<double> y(n);
        for (double& v : y) v = int(rng() % 23) - 11;
        auto x = run(y, n, n, 0, Mode::TvL2, lambda);
        std::reverse(y.begin(), y.end());
        auto back = run(y, n, n, 0, Mode::TvL2, lambda);
        double dual = 0;
        for (int i = 0; i < n; ++i) {
            check(std::abs(x[i] - back[n-1-i]) < 1e-12, "TV reversal");
            dual += x[i] - y[n-1-i];
            check(std::abs(dual) <= lambda + 1e-12, "TV dual feasibility");
            if (i+1 < n && x[i] != x[i+1])
                check(std::abs(dual - std::copysign(lambda, x[i+1]-x[i])) < 1e-12, "TV saturation");
        }
        check(std::abs(dual) < 1e-12, "TV endpoint");
    }
    Smoother s(1, 1, 2, 0, Mode::TvL2);
    s.reset(100);
    bool rejected = false;
    try { s.reset(0); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Invalid radius");
    Smoother::Result r;
    check(!s.update({}, true, r) && s.update({0, .1, 10, 0}, true, r), "TV lag");
    check(std::abs(r.transform.TX - 2) < 1e-12 && std::abs(r.transform.B - .02) < 1e-12,
          "TV reference radius");
}

static void testBursts() {
    for (int n : {5, 10}) for (int i = 0; i < n; ++i)
        for (int j = i; j < (n == 5 ? i+1 : n); ++j)
            for (double sign : {-1., 1.}) {
                std::vector<double> y(n);
                for (int k = 0; k < n; ++k) y[k] = .4*k;
                y[i] += 30;
                if (j != i) y[j] += sign * 30;
                auto x = run(y, n, n, 2, Mode::RobustLinear, 0);
                for (int k = 0; k < n; ++k)
                    check(std::abs(x[k] - .4*k) < 1e-10, "Burst on pan");
            }
}


int main() {
    // Fixed point of the directed two-sample relaxation, including input aliasing.
    Smoother relax(1, 1, 4.);
    Smoother::Result r0;
    check(!relax.update({}, true, r0), "Relaxation lag");
    r0.transform.TX = 10.;
    check(relax.update(r0.transform, true, r0) && r0.transform.TX == 3., "Relaxation left");
    check(relax.flush(r0) && r0.transform.TX == 7., "Relaxation right");
    testTv();
    testBursts();
    for (auto mode : {Mode::Default, Mode::TvL2, Mode::RobustLinear}) for (double sigma : {0., 2.}) {
        if ((mode == Mode::TvL2 && sigma) || (mode == Mode::RobustLinear && !sigma)) continue;
        Smoother s(5, 10, 4, sigma, mode);
        Smoother::Result r;
        const size_t before = allocations;
        for (int pass = 0; pass < 2; ++pass) {
            s.reset();
            size_t n = 0;
            for (int i = 0; i < 256; ++i)
                n += s.update({0, 0, double(i % 7), -0.25*i}, i % 37 != 0, r);
            while (s.flush(r)) ++n;
            check(n == 256 && s.retainedMeasurements() == 0, "Ring wrap or reset");
        }
        check(allocations == before, "Per-frame allocation");
    }

    std::vector<double> y(61);
    for (int i = 0; i < 61; ++i) y[i] = 0.4 * i;
    for (double sigma : {2., 4., 1e-300}) for (int spike : {0, 30, 60}) {
        auto noisy = y;
        noisy[spike] += 30;
        auto x = run(noisy, 5, 10, sigma);
        for (size_t i = 0; i < x.size(); ++i)
            check(std::abs(x[i] - y[i]) < 1e-10, "Isolated spike on linear pan");
    }
    run({-1., -.5, 3e-162, .5, 1.}, 2, 2, 2); // Subnormal residual sum of squares.
    const double tiny = std::numeric_limits<double>::denorm_min();
    for (auto mode : {Mode::RobustLinear, Mode::TvL2}) {
        const double sigma = mode == Mode::TvL2 ? 0 : 2;
        run({0, tiny, 2*tiny, -tiny, 0}, 5, 5, sigma, mode, std::numeric_limits<double>::max());
    }
    for (double peak : {11.99, 12., 16., 20., 20.01}) {
        auto pulse = run({0, 0, peak, 0, 0}, 5, 5, 1e-300);
        double expected = peak * std::clamp((20 - peak)/8, 0., 1.);
        check(std::abs(pulse[2] - expected) < 1e-11, "MAD transition");
    }
    y.assign(16, 1e15);
    y[8] += 30;
    for (double v : run(y, 5, 10, 2)) check(v == 1e15, "Large offset spike");

    // With uniform weights and no dominant outlier, the fitted residual must
    // be orthogonal to the constant and linear columns (normal equations).
    for (int i = 0; i < 16; ++i) y[i] = (i % 2) - 0.3*i;
    auto x = run(y, 15, 15, 1e100);
    double sum = 0, moment = 0;
    for (int i = 0; i < 16; ++i) {
        sum += y[i] - x[i];
        moment += i * (y[i] - x[i]);
        if (i > 1) check(std::abs(x[i] - 2*x[i-1] + x[i-2]) < 1e-12, "Nonlinear fit");
    }
    check(std::abs(sum) < 1e-12 && std::abs(moment) < 1e-12, "Fit stationarity");

    y.resize(137);
    for (size_t i = 0; i < y.size(); ++i) y[i] = std::sin(i * 1.78) + (i > 50 ? 8 : 0);
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    y[11] = inf;
    y[25] = nan;
    y[75] -= 8;
    x = run(y, 5, 10, 2);
    std::reverse(y.begin(), y.end());
    auto reversed = run(y, 10, 5, 2);
    for (size_t i = 0; i < x.size(); ++i)
        check(std::abs(x[i] - reversed[x.size()-1-i]) < 1e-11, "Reversal bias");
    for (double sigma : {-1., 0., inf, nan}) {
        bool threw = false;
        try { Smoother s(5, 10, 4, sigma, Mode::RobustLinear); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "Invalid robust sigma");
    }
    for (auto mode : {Mode::TvL2, static_cast<Mode>(-1)}) {
        bool threw = false;
        try { Smoother s(5, 10, 4, 2, mode); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "Conflicting sigma or invalid mode");
    }
}
