#include "smoother.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

static void require(bool ok) {
    if (!ok)
        std::abort();
}

int main() {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    using Result = L1SmootherCenter::Result;
    for (double sigma : {1., 3., 8.}) {
        L1SmootherCenter filter(2, 3, 4., sigma);
        Result r;
        int next = 0;
        auto check = [&] {
            // Direct convolution on both shortened boundaries and around a gap.
            require(r.source_index == unsigned(next) && r.valid == (next != 7));
            double mass = 0, value = 0;
            for (int i = std::max(0, next - 2); i <= std::min(14, next + 3); ++i) {
                if (i == 7 || (i < 7) != (next < 7))
                    continue;
                double d = (i - next) / sigma;
                double w = std::exp(-.5 * d * d);
                mass += w;
                value += w * (i == 0 || i == 9);
            }
            double expected = next == 7 ? 0 : value / mass;
            require(std::abs(r.transform.TX - expected) < 1e-12);
            ++next;
        };
        for (int i = 0; i < 15; ++i) {
            SimilarityTransform t;
            t.TX = i == 0 || i == 9;
            if (filter.update(t, i != 7, r))
                check();
        }
        while (filter.flush(r))
            check();
        require(next == 15);
    }

    // Opposite sides of the angle seam, and reciprocal scales.
    L1SmootherCenter filter(1, 1, 4., 3.);
    Result r;
    for (double s : {0.5, 1., 2.}) {
        double a = s == 1 ? -kPi + .01 : kPi - .01;
        filter.update({s * std::cos(a) - 1, s * std::sin(a)}, true, r);
    }
    require(r.source_index == 1 && r.valid && r.transform.A < -1.99);
    require(std::abs(std::hypot(1 + r.transform.A, r.transform.B) - 1.) < 1e-12);
}
