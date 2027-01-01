#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

struct Point {
    double x = 0.0, y = 0.0;

    double distance(const Point& p) const;
};

struct SimilarityTransform {
    // Expr W_x = (1.0f + A) * x - B * y + TX;
    // Expr W_y = B * x + (1.0f + A) * y + TY;
    // So (A=0, B=0, TX=0, TY=0) is identity
    // Assumes upper left corner is (0,0), +x right, +y down
    // Units are in pixels; image operators use center (width/2, height/2).
    double A = 0.0, B = 0.0, TX = 0.0, TY = 0.0;

    std::string toString() const;
    // Rejects nonfinite, overflowing, or near-singular transforms (det <= 1e-12).
    bool isFiniteAndInvertible() const;
    // Throws std::domain_error for invalid input or an unrepresentable inverse.
    SimilarityTransform inverse() const;

    Point warp(Point p) const;

    // Warp a point around an explicit center (cx, cy). This treats the
    // similarity transform parameters (A, B, TX, TY) as operating around
    // the provided center of rotation rather than the upper-left origin.
    // When (cx, cy) = (0, 0) this is identical to the original definition
    // used by warp(p).
    Point warp(Point p, double cx, double cy) const;
    double maxCornerDisplacement(double width, double height) const;

    // "this" = T1, param = T2
    // We want T3 = T2( T1(p) ) => apply T1, then T2.
    SimilarityTransform compose(
        const SimilarityTransform &w2) const;
};

struct VideoAlignerParams {
    /*
        Initialize translation from locally normalized high-pass phase correlation. Accepted
        seeds start refinement at the measured pyramid level (at most 2).
        Rejected seeds fall back to the full coarse-to-fine search.
    */
    bool phase_correlate = true;
    double phase_correlate_threshold = 0.1;

    /*
        There is a sweet spot for this threshold.
        Too low: Will iterate too many times, accumulating errors until it diverges.
        Too high: Will iterate too few times, creating visual errors and/or diverging more.
    */
    double threshold = 0.02;

    /*
        Fraction of sparse points to retain by absolute residual at coarse levels.
        The final level retains 86/77 times this fraction, capped at one. Tied
        integer residuals at the cutoff are retained together.
        Too small: Will not find enough keypoints to do a good alignment.
        Too large: Will accept too many false positives, and may not converge.
    */
    float smallest_fraction = 0.77f;

    /*
        The maximum number of iterations to run before giving up at each level.
    */
    int max_iters = 96;

    /*
        The minimum width or height of the image pyramid (smallest layer size).
    */
    int pyramid_min_width = 20;
    int pyramid_min_height = 20;

    // Maximum refinement from the starting transform at each level in pixels.
    // An accepted phase shift is part of the start and can exceed this limit.
    double max_displacement = 10.0;
};

// Shared validation; AlignNextFrame returns false + identity for invalid input.
bool ValidVideoAlignerParams(const VideoAlignerParams&);
SimilarityTransform LiftSimilarityToFinerLevel(const SimilarityTransform&,
    int coarse_width, int coarse_height, int fine_width, int fine_height);
