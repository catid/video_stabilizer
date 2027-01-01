#include <cmath>
#include <chrono>
#include <iostream>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <limits>

//------------------------------------------------------------------------------
// Baseline version: lanczos2(x) = sinc(x)*sinc(x/2)
// where sinc(x) = sin(pi*x)/(pi*x), with sinc(0)=1
//------------------------------------------------------------------------------
static inline double baseline_sinc(double x)
{
    if (x == 0.0) {
        return 1.0;
    }
    double z = M_PI * x; // pi*x
    return std::sin(z) / z;
}

static inline double baseline_lanczos2(double x)
{
    if (std::fabs(x) >= 2.0) {
        return 0.0;
    }
    return baseline_sinc(x) * baseline_sinc(0.5 * x);
}

//------------------------------------------------------------------------------
// 1) A small timing harness: measure median microseconds
//    of 10 repeated "blocks" of 100 calls each.
//------------------------------------------------------------------------------
template <typename Func>
double measure_median_runtime(Func func, double test_x)
{
    using clock = std::chrono::steady_clock;
    volatile double input = test_x, sink = 0.0;

    constexpr int NUM_BLOCKS = 10;
    constexpr int CALLS_PER_BLOCK = 100;

    std::vector<double> times;
    times.reserve(NUM_BLOCKS);

    for (int b = 0; b < NUM_BLOCKS; b++) {
        const double x = input;
        auto t0 = clock::now();

        double dummy = 0.0;
        for (int i = 0; i < CALLS_PER_BLOCK; i++) {
            // Add a tiny variation to 'test_x' each call
            dummy += func(x + i * 1e-9);
        }

        sink = dummy;
        auto t1 = clock::now();

        // Duration in microseconds
        double micros = std::chrono::duration<double, std::micro>(t1 - t0).count();
        times.push_back(micros);
    }

    (void)sink;
    // Sort times and pick the median
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

//------------------------------------------------------------------------------
// 2) Utility: solve a small linear system using naive Gauss elimination
//    This is just for demonstration. For larger systems, use a robust library.
//------------------------------------------------------------------------------
bool solve_linear_system(std::vector<long double> &A, std::vector<long double> &b, int n)
{
    // A is n*n, b is n
    // We'll do partial pivoting for a bit more robustness
    for (int i = 0; i < n; i++) {
        // Find pivot
        long double max_abs = std::fabs(A[i*n + i]);
        int pivot = i;
        for (int r = i+1; r < n; r++) {
            long double val = std::fabs(A[r*n + i]);
            if (val > max_abs) {
                max_abs = val;
                pivot = r;
            }
        }
        if (!std::isfinite(max_abs) || max_abs < 1e-14) {
            return false; // Degenerate
        }
        if (pivot != i) {
            // swap rows pivot <-> i
            for (int c = 0; c < n; c++) {
                std::swap(A[i*n + c], A[pivot*n + c]);
            }
            std::swap(b[i], b[pivot]);
        }

        // Eliminate below
        long double diag = A[i*n + i];
        for (int r = i+1; r < n; r++) {
            long double factor = A[r*n + i] / diag;
            A[r*n + i] = 0.0;
            for (int c = i+1; c < n; c++) {
                A[r*n + c] -= factor * A[i*n + c];
            }
            b[r] -= factor * b[i];
        }
    }

    // Back substitution
    for (int i = n-1; i >= 0; i--) {
        long double sum = b[i];
        for (int c = i+1; c < n; c++) {
            sum -= A[i*n + c] * b[c];
        }
        b[i] = sum / A[i*n + i];
        if (!std::isfinite(b[i])) return false;
    }

    return true;
}

//------------------------------------------------------------------------------
// 3) Fit a polynomial for lanczos2(x), exploiting even symmetry
//    With t = x^2, constrain the integer samples and the double root at 2.
//    P(t) = (1-t)(1-t/4)^2 * (1 + a1*t + ... + aN*t^N).
//------------------------------------------------------------------------------
static inline double lanczos_factor(double t)
{
    double edge = 1.0 - 0.25 * t;
    return (1.0 - t) * edge * edge;
}

std::vector<double> fit_even_polynomial_lanczos2(int poly_degree,
                                                 int num_samples)
{
    const int N = poly_degree;
    if (N < 1 || N > std::numeric_limits<int>::max() / N || num_samples < N + 2 + (num_samples & 1)) return {};
    // Extra precision for the small, ill-conditioned normal equations.
    std::vector<long double> ATA(N*N, 0.0);
    std::vector<long double> ATb(N, 0.0), basis(N);
    double step = 2.0 / (num_samples - 1);

    // Accumulate normal equations row by row. The constant in Q is fixed.
    for (int i = 0; i < num_samples; i++) {
        double x = i * step;
        double x2 = x * x;
        double factor = lanczos_factor(x2);
        basis[0] = factor * x2;
        for (int p = 1; p < N; p++) {
            basis[p] = basis[p-1] * x2;
        }

        // Add to ATA = A^T * A
        for (int r = 0; r < N; r++) {
            for (int c = r; c < N; c++) { // symmetrical
                ATA[r*N + c] += basis[r] * basis[c];
            }
        }

        // Add to ATb = A^T * y
        double y = baseline_lanczos2(x) - factor;
        for (int r = 0; r < N; r++) {
            ATb[r] += basis[r] * y;
        }
    }

    // Fill the symmetric part of ATA
    for (int r = 0; r < N; r++) {
        for (int c = r+1; c < N; c++) {
            ATA[c*N + r] = ATA[r*N + c];
        }
    }

    if (!solve_linear_system(ATA, ATb, N)) {
        std::cerr << "Fitting system is singular or ill-conditioned.\n";
        return {}; // empty => signal failure
    }

    ATb.insert(ATb.begin(), 1.0);
    return {ATb.begin(), ATb.end()};
}

//------------------------------------------------------------------------------
// 4) Evaluate the fitted polynomial with the given coefficients
//    Evaluate Q using Horner and restore the fixed zeros.
//------------------------------------------------------------------------------
static inline double eval_even_poly(double x, const std::vector<double> &coeffs)
{
    const double t = x * x;
    double q = coeffs.back();
    for (size_t i = coeffs.size() - 1; i > 0; --i) q = coeffs[i - 1] + q * t;
    return lanczos_factor(t) * q;
}

//------------------------------------------------------------------------------
// 5) Our new "on‐the‐fly" polynomial approximation for lanczos2(x):
//    - We fit an even polynomial in [0..2]
//    - For |x| >= 2 => 0
//    - For x=0 => 1
//    - Otherwise => evaluate P(|x|)
//------------------------------------------------------------------------------
struct AutoPolyLanczos
{
    std::vector<double> coeffs; // a0, a1, a2, ...
};

// Evaluate the approximation
static inline double lanczos2_auto_poly(double x, const AutoPolyLanczos &ap)
{
    double ax = std::fabs(x);
    if (ax >= 2.0) {
        return 0.0;
    }
    return eval_even_poly(ax, ap.coeffs);
}

//------------------------------------------------------------------------------
// Main test driver
//------------------------------------------------------------------------------
int main()
{
    // 1) Fit a polynomial of chosen degree
    int poly_degree = 6;
    // Number of sample points in [0..2]
    int num_samples = 200;

    std::vector<double> auto_poly_coeffs = fit_even_polynomial_lanczos2(poly_degree, num_samples);
    if (auto_poly_coeffs.empty()) {
        // If we failed, just exit
        std::cerr << "Polynomial fitting failed!\n";
        return 1;
    }
    
    // Store in a struct for convenience
    AutoPolyLanczos autoPoly{ auto_poly_coeffs };

    // 2) Evaluate error vs baseline over a dense grid in [-2..2]
    double max_err = 0.0;
    double sum_err = 0.0;
    int count = 0;

    double step = 1e-4;
    for (double x = -2.0; x <= 2.0; x += step) {
        double exact = baseline_lanczos2(x);
        double approx = lanczos2_auto_poly(x, autoPoly);
        double err = std::fabs(approx - exact);
        if (err > max_err) {
            max_err = err;
        }
        sum_err += err;
        count++;
    }
    double avg_err = sum_err / count;

    // 3) Benchmark speed
    double test_x = 1.2345;
    double t_baseline = measure_median_runtime(baseline_lanczos2, test_x);

    auto auto_poly_fun = [&autoPoly](double x){ return lanczos2_auto_poly(x, autoPoly); };
    double t_auto_poly = measure_median_runtime(auto_poly_fun, test_x);

    // 4) Print results
    std::cout << "=== On-the-fly Polynomial Approximation of Lanczos2 ===\n";
    std::cout << "Degree of Q: " << poly_degree
              << " (highest power: x^" << 2*(poly_degree + 3) << ")\n";
    std::cout << "Num samples used for fitting: " << num_samples << "\n";

    std::cout << std::setprecision(10) << "\nFitted coefficients (a0, a1, ..., aN):\n";
    for (size_t i = 0; i < autoPoly.coeffs.size(); i++) {
        std::cout << "  a" << i << " = " << autoPoly.coeffs[i] << "\n";
    }

    std::cout << "\nErrors in [-2..2]:\n";
    std::cout << "  Max error: " << max_err << "\n";
    std::cout << "  Avg error: " << avg_err << "\n";

    std::cout << "\nMedian runtime of 10 blocks of 100 calls (microseconds):\n";
    std::cout << "  Baseline    : " << t_baseline << " us\n";
    std::cout << "  Auto-Poly   : " << t_auto_poly << " us\n";

    std::cout << "\nSpeedup (relative to baseline): "
              << t_baseline / t_auto_poly << "x\n";

    return 0;
}
