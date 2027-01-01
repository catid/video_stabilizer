#pragma once
#include <cmath>

// Translation planner shared by the host stream and the resident CUDA ring.
// Indices are relative to the emitted pair. All samples belong to one valid run.
#ifndef VSTAB_PATH_TYPES
#define VSTAB_PATH_TYPES
namespace vstab::path {
struct Vec {
    double x, y;
};
struct Plan {
    Vec target{};
    double blend = 0;
    bool recoil = false;
    Vec bias{};
};
} // namespace vstab::path
#endif

namespace vstab::path {
#ifdef __CUDACC__
#define VSTAB_PATH_FN __device__ __forceinline__
#else
#define VSTAB_PATH_FN inline
#endif

VSTAB_PATH_FN double norm2(Vec a) { return a.x * a.x + a.y * a.y; }

template <class Sample>
VSTAB_PATH_FN Plan plan(int behind, int ahead, double crop, Sample sample, double* scratch) {
    if (!crop || behind + ahead < 4)
        return {};
    auto median = [&](bool vertical) {
        int n = 0;
        for (int i = -behind; i <= ahead; ++i) {
            Vec d = sample(i);
            double x = vertical ? d.y : d.x;
            int j = n++;
            while (j && scratch[j - 1] > x) {
                scratch[j] = scratch[j - 1];
                --j;
            }
            scratch[j] = x;
        }
        return scratch[n / 2];
    };
    Vec v{median(false), median(true)};
    double speed2 = norm2(v);
    Vec raw = sample(0);
    Vec error{raw.x - v.x, raw.y - v.y};
    // Never interpret a large, immediately cancelled impulse as elapsed time.
    // Keep it in the pull accumulator until its opposite arrives.
    // A hold followed by a catch-up has the same algebraic cancellation.
    // If the correction cannot fit, use the timing model instead.
    auto recoil = [&](int index, Vec a) {
        Vec e{a.x - v.x, a.y - v.y};
        if (norm2(e) < 400 || norm2(e) > crop * crop)
            return false;
        for (int j = index - 1; j <= index + 1; j += 2) {
            if (j < -behind || j > ahead)
                continue;
            Vec q = sample(j);
            bool held = speed2 > 400 && (norm2(a) < .25 || norm2(q) < .25);
            if (!held && norm2({e.x + q.x - v.x, e.y + q.y - v.y}) <= .01 * norm2(e))
                return true;
        }
        return false;
    };
    if (recoil(0, raw))
        return {{}, 0, true};

    // A lost interval becomes crop-limited as speed approaches the available
    // margin. Use a short trailing estimate too, to carry through a pan stop.
    double pace2 = speed2;
    double threshold = crop * .625;
    if (behind >= 3) {
        double a = norm2(sample(-1)), b = norm2(sample(-2)), c = norm2(sample(-3));
        double past = a < b ? (b < c ? b : (a > c ? a : c)) : (a < c ? a : (b > c ? b : c));
        // Two large opposite steps are shake, not sustained travel.
        Vec u = sample(-1), w = sample(-2), z = sample(-3);
        double mean2 = norm2({u.x + w.x + z.x, u.y + w.y + z.y}) / 9;
        if (past > mean2)
            past = mean2;
        if (past > pace2)
            pace2 = past;
    }
    if (!(pace2 > threshold * threshold)) {
        // An isolated partial lock on a slower foreground feature looks like
        // a shortfall, without the following rebound of a genuine shake.
        // Require a coherent pan on both sides. Never repair a stop or reversal.
        double e = norm2(error);
        if (behind >= 2 && ahead >= 2 && e > .01 * crop * crop && e < .36 * speed2 &&
            norm2(raw) < .75 * speed2) {
            for (int i = -2; i <= 2; ++i) {
                if (!i)
                    continue;
                auto a = sample(i);
                if (norm2({a.x - v.x, a.y - v.y}) > .25 * e)
                    return {};
            }
            return {{}, 0, false, {.8 * error.x, .8 * error.y}};
        }
        return {};
    }
    double blend = pace2 >= 2.25 * threshold * threshold ? 1 : 2 * (sqrt(pace2) / threshold - 1);
    auto step = [&](int i) {
        Vec a = sample(i);
        if (recoil(i, a))
            return v;
        if (speed2 <= threshold * threshold)
            return a;
        // Project onto the local pan. A duplicate has dt=0, a skipped
        // interval dt=2 or 3. Preserve perpendicular motion and subpixel error.
        double dt = (a.x * v.x + a.y * v.y) / speed2;
        double m = round(dt);
        if (m < 0 || m > 3 || fabs(m - dt) > .35 || fabs(a.x * v.y - a.y * v.x) > .4 * speed2)
            return a;
        if (m > 1) {
            for (int j = 1; j <= 3 && i + j <= ahead; ++j) {
                Vec b = sample(i + j);
                if (b.x * v.x + b.y * v.y < -.2 * speed2)
                    return a;
            }
        }
        // A well-supported gap is a full time change even in the
        // transition band where ordinary pan motion still uses the fit.
        if (!i && m != 1 && fabs(m - dt) < .12 && fabs(a.x * v.y - a.y * v.x) < .2 * speed2)
            blend = 1;
        return Vec{a.x - (m - 1) * v.x, a.y - (m - 1) * v.y};
    };
    // The center intercept of a straight-line fit to the cumulative positions
    // is their mean on a symmetric window. Work relative to the center to
    // avoid unbounded coordinates. The pull has the opposite sign.
    // Keep a guard pair at either end to identify a recoil just outside
    // the fitted span. At EOF a one-sided fit falls back to the local pan.
    int n = behind < ahead - 1 ? behind : ahead - 1;
    if (n < 1) {
        step(0);
        return {{}, blend, false};
    }
    Vec offset{}, sum{};
    for (int j = 1; j <= n; ++j) {
        Vec left = step(1 - j), right = step(j);
        offset.x += left.x - right.x;
        offset.y += left.y - right.y;
        sum.x += offset.x;
        sum.y += offset.y;
    }
    // Reserve most of the margin for rotation and the uncertain timing of
    // a fast pan. The final affine corner check still enforces exact support.
    double limit = crop * (2.5 / 32);
    auto soften = [&](double z) {
        z /= 2 * n + 1;
        return z / sqrt(1 + (z / limit) * (z / limit));
    };
    return {{soften(sum.x), soften(sum.y)}, blend, false};
}
#undef VSTAB_PATH_FN
} // namespace vstab::path
