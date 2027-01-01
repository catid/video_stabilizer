#include "src/error.hpp"
#include "smoother.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

// Compatibility path. Keep the original order of the 100 relaxation sweeps.
static double pair_relax_smooth(const double* data, double* x, size_t N, size_t center, double lambda)
{
    if (lambda == 0) return data[center];
    std::copy_n(data, N, x);
    double* previous = x + N;
    constexpr int iterations = 100;
    for(int iter = 0; iter < iterations; ++iter)
    {
        // A bit-identical fixed point repeats for every remaining sweep.
        const bool check = iter % 8 == 7;
        if (check) std::copy_n(x, N, previous);

        for(size_t i = 0; i < N; i++)
        {
            double alpha = 0.5; // a small relaxation factor
            x[i] = (1.0 - alpha) * x[i] + alpha * data[i];
        }

        // Sequential pair relaxation is intentionally order-dependent.
        for(size_t i = 0; i + 1 < N; i++)
        {
            double diff = x[i+1] - x[i];
            double mag  = std::fabs(diff);
            if (mag > lambda)
            {
                // Leave a difference of lambda, sharing the adjustment equally.
                double shrink = (mag - lambda) / mag * 0.5;
                x[i]   += diff * shrink;
                x[i+1] -= diff * shrink;
            }
            else
            {
                // If |diff| <= lambda, clamp them to midpoint
                double mid = 0.5*(x[i] + x[i+1]);
                x[i] = mid;
                x[i+1] = mid;
            }
        }
        if (check && std::memcmp(previous, x, N * sizeof(double)) == 0) break;
    }

    return x[center];
}

// Minimize 0.5 * ||x - y||² + lambda * sum |x[i+1] - x[i]|.
// The cumulative solution is the taut string in the tube sum(y) ± lambda,
// pinned at both ends. Each vertex enters and leaves its hull at most once.
double L1SmootherCenter::tvL2(size_t n, size_t center, double lambda) {
    struct Hull {
        Knot* points;
        size_t first = 0, last = 0;
        void reset(Knot p) { first = last = 0; points[0] = p; }
        const Knot& front() const { return points[first]; }
        void append(Knot p, Knot anchor, int sign) {
            // Keep increasing slopes on the upper bound, decreasing below.
            while (first < last && sign * points[last].slope(points[last-1]) >=
                                   sign * p.slope(points[last])) --last;
            if (first != last || sign * points[last].slope(anchor) < sign * p.slope(points[last]))
                ++last;
            points[last] = p;
        }
    };
    Hull upper{m_hulls.data()}, lower{m_hulls.data() + n};
    Knot anchor{0, 0};
    double sum = 0, correction = 0;
    for (size_t i = 1; i <= n; ++i) {
        // Compensated prefix sums keep the tube accurate on long runs.
        const double value = m_data[i-1] - correction;
        const double next = sum + value;
        correction = (next - sum) - value;
        sum = next;
        const double radius = i == n ? 0 : lambda;
        Knot top{i, sum + radius}, bottom{i, sum - radius};
        if (i == 1) {
            upper.reset(top);
            lower.reset(bottom);
        } else {
            upper.append(top, anchor, 1);
            lower.append(bottom, anchor, -1);
        }
        // A crossing fixes the earlier contact. Its slope gives every x in
        // that segment, so stop as soon as the requested sample is known.
        while (lower.front().slope(anchor) > upper.front().slope(anchor)) {
            const bool rising = upper.front().end < lower.front().end;
            Hull& contact = rising ? upper : lower;
            const Knot p = contact.front();
            if (center < p.end) return p.slope(anchor);
            anchor = p;
            ++contact.first;
            if (rising) lower.reset(bottom);
            else upper.reset(top);
        }
    }
    return Knot{n, sum}.slope(anchor);
}

static double median(double* a, size_t n) {
    double* mid = a + n/2;
    std::nth_element(a, mid, a + n);
    if (n % 2) return *mid;
    return 0.5 * (*mid + *std::max_element(a, mid));
}

// Estimate an affine trend from long secants and the median intercept.
// Suppress outliers relative to the median absolute deviation (MAD).
static double robust_linear(double* y, double* work, size_t n, size_t center,
                            const double* weights, double min_mad) {
    const size_t lag = n/2;
    const double mid = 0.5 * (n-1);
    for (size_t i = 0; i < n-lag; ++i) work[i] = y[i+lag] - y[i];
    const double slope = median(work, n-lag) / lag;
    for (size_t i = 0; i < n; ++i) work[i] = y[i] - slope * (i - mid);
    const double intercept = median(work, n);
    for (size_t i = 0; i < n; ++i) work[i] = std::abs(y[i] - (intercept + slope * (i - mid)));
    const double mad = std::max({1e-14, min_mad, median(work, n)});
    // Blend toward the robust line between three and five MADs.
    for (size_t i = 0; i < n; ++i) {
        const double e = y[i] - (intercept + slope * (i - mid));
        y[i] -= std::clamp((std::abs(e) / mad - 3) * 0.5, 0.0, 1.0) * e;
    }

    // Local linear regression avoids endpoint bias on a pan. Pair the
    // weights at ±k so reversing time gives the same normal equations.
    double mass = 1, t = 0, tt = 0, value = y[center], ty = 0;
    for (size_t k = 1; k <= std::max(center, n-1-center); ++k) {
        const bool left = k <= center, right = k < n-center;
        const double a = left ? y[center-k] : 0, b = right ? y[center+k] : 0;
        const double w = weights[k];
        mass += w * (left + right);
        t += w * k * (right - left);
        tt += w * k * k * (left + right);
        value += w * (a + b);
        ty += w * k * (b - a);
    }
    value /= mass;
    const double variance = tt - t * (t / mass);
    if (variance <= 1e-15) return y[center];
    return value - (t / mass) * (ty - t * value) / variance;
}

L1SmootherCenter::L1SmootherCenter(int past, int future, double lambda, double gaussian_sigma,
                                   SmootherMode mode)
    : m_lagBehind(past), m_lagAhead(future), m_lambda(lambda),
      m_gaussianSigma(gaussian_sigma), m_mode(mode)
{
    if (past < 0 || future < 0 || !std::isfinite(lambda) || lambda < 0 ||
        !std::isfinite(gaussian_sigma) || gaussian_sigma < 0 ||
        !(mode == SmootherMode::Default ||
          (mode == SmootherMode::TvL2 && gaussian_sigma == 0) ||
          (mode == SmootherMode::RobustLinear && gaussian_sigma > 0)))
        VSTAB_INVALID(std::invalid_argument("Invalid smoother parameters"));
    const size_t capacity = m_lagBehind + m_lagAhead + 1;
    m_measurements.resize(capacity);
    if (mode == SmootherMode::Default && gaussian_sigma > 0) return;

    m_data.resize(capacity);
    if (mode == SmootherMode::TvL2) {
        m_hulls.resize(2 * capacity);
    } else if (mode == SmootherMode::RobustLinear) {
        m_work.resize(capacity);
        m_weights.resize(std::max(m_lagBehind, m_lagAhead) + 1);
        for (size_t i = 0; i < m_weights.size(); ++i) {
            const double z = i / gaussian_sigma;
            m_weights[i] = std::exp(-0.5 * z * z);
        }
    } else {
        m_work.resize(2 * capacity);
    }
}

double L1SmootherCenter::smoothComponent(size_t n, size_t center, double lambda) {
    if (m_mode == SmootherMode::Default)
        return pair_relax_smooth(m_data.data(), m_work.data(), n, center, lambda);
    if ((m_mode == SmootherMode::TvL2 && lambda == 0) ||
        (m_mode == SmootherMode::RobustLinear && n < 5)) return m_data[center];

    // Center and normalize before accumulating. Avoid overflow on large
    // finite translations and loss of precision on nearly constant runs.
    const auto bounds = std::minmax_element(m_data.begin(), m_data.begin() + n);
    const double lo = *bounds.first, hi = *bounds.second;
    if (lo == hi) return m_data[center];
    const double offset = 0.5 * lo + 0.5 * hi;
    const double scale = std::max(hi - offset, offset - lo);
    // A TV radius of n permits the flat solution. The same bound disables
    // outlier repair on a normalized run without overflowing lambda / scale.
    lambda = scale < 1 && lambda >= n * scale ? double(n) : lambda / scale;
    if (m_mode == SmootherMode::TvL2 && lambda == 0) return m_data[center];
    for (size_t i = 0; i < n; ++i) m_data[i] = (m_data[i] - offset) / scale;
    if (m_mode == SmootherMode::TvL2)
        return std::clamp(offset + scale * tvL2(n, center, lambda), lo, hi);
    return offset + scale * robust_linear(m_data.data(), m_work.data(), n, center, m_weights.data(), lambda);
}

void L1SmootherCenter::reset(double reference_radius, int crop) {
    if (!std::isfinite(reference_radius) || reference_radius < 1 || crop < 0)
        VSTAB_INVALID(std::invalid_argument("Invalid smoother reference radius"));
    m_crop = crop;
    m_radius = reference_radius;
    m_first = m_next = m_received = 0;
    m_draining = false;
}

bool L1SmootherCenter::update(const SimilarityTransform& meas, SimilarityTransform& out) {
    Result result;
    bool ready = update(meas, true, result);
    out = result.transform;
    return ready;
}

bool L1SmootherCenter::update(const SimilarityTransform& meas, bool valid, Result& out) {
    if (m_measurements.empty()) VSTAB_INVALID(std::logic_error("Reassign moved-from smoother before use"));
    if (m_draining) VSTAB_INVALID(std::logic_error("Smoother input after flush; call reset"));
    const SimilarityTransform snapshot = meas; // meas may alias out.transform.
    out = {};
    valid = valid && snapshot.isFiniteAndInvertible();
    m_measurements[m_received % m_measurements.size()] = {valid ? snapshot : SimilarityTransform{}, valid};
    ++m_received;
    if (m_received - m_next <= m_lagAhead) return false;
    return finalize(out);
}

bool L1SmootherCenter::flush(Result& out) {
    m_draining = true;
    out = {};
    return finalize(out);
}

bool L1SmootherCenter::finalize(Result& out) {
    if (m_measurements.empty() || m_next == m_received) {
        if (m_draining) m_first = m_received;
        return false;
    }
    out.source_index = m_next;
    out.valid = at(m_next).valid;
    if (out.valid) {
        // Never include failed observations, nor smooth across a loss boundary.
        uint64_t start = m_next, end = m_next;
        const uint64_t lower = m_next > m_lagBehind ? m_next - m_lagBehind : 0;
        const uint64_t upper = std::min(m_received - 1, m_next + m_lagAhead);
        while (start > lower && at(start - 1).valid) --start;
        while (end < upper && at(end + 1).valid) ++end;
        const size_t n = end - start + 1;
        const size_t center = m_next - start;
        if (m_mode != SmootherMode::Default || m_gaussianSigma == 0) {
            auto smooth = [&](double SimilarityTransform::*component) {
                for (size_t i = 0; i < n; ++i)
                    m_data[i] = at(start + i).transform.*component;
                const bool linear = component == &SimilarityTransform::A || component == &SimilarityTransform::B;
                const double lambda = linear && m_mode != SmootherMode::Default ? m_lambda / m_radius : m_lambda;
                return smoothComponent(n, center, lambda);
            };
            out.transform = {smooth(&SimilarityTransform::A), smooth(&SimilarityTransform::B),
                             smooth(&SimilarityTransform::TX), smooth(&SimilarityTransform::TY)};
        } else {
            // Gaussian weights on valid inter-frame similarities. Angles use
            // the shortest branch relative to the center observation; scale
            // is averaged logarithmically. start/end already exclude losses.
            constexpr double TwoPi = 6.283185307179586476925286766559;
            const auto& source = at(m_next).transform;
            const double centerAngle = std::atan2(source.B, 1.0 + source.A);
            double weightSum = 0, meanTX = 0, meanTY = 0, meanAngle = 0, meanLogScale = 0;
            for (size_t i = 0; i < n; ++i) {
                const auto& t = at(start + i).transform;
                const double offset = (static_cast<double>(i) - static_cast<double>(center)) / m_gaussianSigma;
                const double weight = std::exp(-0.5 * offset * offset);
                const double angle = std::atan2(t.B, 1.0 + t.A);
                const double unwrappedAngle = centerAngle + std::remainder(angle - centerAngle, TwoPi);
                const double logScale = std::log(std::hypot(1.0 + t.A, t.B));
                weightSum += weight;
                meanTX += weight * t.TX; meanTY += weight * t.TY;
                meanAngle += weight * unwrappedAngle; meanLogScale += weight * logScale;
            }
            // The center is present and has weight 1, including short EOF runs.
            const double angle = meanAngle / weightSum;
            const double scale = std::exp(meanLogScale / weightSum);
            out.transform = {scale * std::cos(angle) - 1.0, scale * std::sin(angle),
                             meanTX / weightSum, meanTY / weightSum};
        }
        if (m_crop > 0 && (m_mode == SmootherMode::RobustLinear ||
                           (m_mode == SmootherMode::Default && m_gaussianSigma == 0))) {
            auto sample = [&](int i) {
                auto& t = at(i < 0 ? m_next - uint64_t(-i) : m_next + uint64_t(i)).transform;
                return vstab::path::Vec{t.TX, t.TY};
            };
            out.path = vstab::path::plan(int(std::min<size_t>(5, center)),
                int(std::min<size_t>(5, n-1-center)), m_crop, sample, m_work.data());
        }
        out.valid = out.transform.isFiniteAndInvertible();
        if (!out.valid) out.transform = {};
    }
    ++m_next;
    const uint64_t keep = m_next > m_lagBehind ? m_next - m_lagBehind : 0;
    m_first = m_draining && m_next == m_received ? m_received : keep;
    return true;
}
