#include "src/error.hpp"
#include "motion.hpp"
#include <algorithm>
#include <sstream>
#include <stdexcept>

std::string SimilarityTransform::toString() const {
    std::stringstream ss;
    ss << "A=" << A << ", B=" << B << ", TX=" << TX << ", TY=" << TY;
    return ss.str();
}

bool SimilarityTransform::isFiniteAndInvertible() const {
    const double det = (1 + A) * (1 + A) + B * B;
    return std::isfinite(A) && std::isfinite(B) && std::isfinite(TX) && std::isfinite(TY) &&
           std::isfinite(det) && det > 1e-12;
}

SimilarityTransform SimilarityTransform::inverse() const {
    if (!isFiniteAndInvertible())
        VSTAB_INVALID(std::domain_error("Invalid similarity inverse"));
    // The forward matrix is M = [[p, -q], [q, p]], with p=(1+A), q=B
    // We want M^-1 plus the translation that inverts (TX,TY).  In the
    // center-pivot parameterization, the translation component t = (TX,TY)
    // is applied *after* the rotation about the center, so the inverse just
    // needs to apply the inverse rotation to -t.
    double p = 1.0 + A; // (1 + A)
    double q = B;
    double denom = p * p + q * q; // (p^2 + q^2)

    // (1 + A_inv) = p / denom
    // B_inv       = - q / denom

    SimilarityTransform Tinv;
    Tinv.A = (p / denom) - 1.0; // (1 + A_inv) = p/denom
    Tinv.B = -q / denom;        // B_inv = -q/denom

    // Translation: t_inv = - R_inv * t
    double invX = (-p * TX - q * TY) / denom;
    double invY = (q * TX - p * TY) / denom;

    Tinv.TX = invX;
    Tinv.TY = invY;

    // A tiny positive inverse scale can round away in the 1+A encoding.
    // Distinguish exact collapse from a small but representable inverse.
    if ((Tinv.A == -1 && Tinv.B == 0) || !std::isfinite(Tinv.A) || !std::isfinite(Tinv.B) ||
        !std::isfinite(Tinv.TX) || !std::isfinite(Tinv.TY))
        VSTAB_INVALID(std::domain_error("Unrepresentable similarity inverse"));
    return Tinv;
}

SimilarityTransform SimilarityTransform::compose(const SimilarityTransform& w2) const {
    // "this" is T1, param w2 is T2.
    // T3 = T2 ◦ T1 => T3(p) = T2( T1(p) )
    // => (1 + A3) = (1 + A2)*(1 + A1) - B2*B1
    //    B3       = (1 + A2)*B1 + B2*(1 + A1)
    //    TX3      = (1 + A2)*TX1 - B2*TY1 + TX2
    //    TY3      = B2*TX1 + (1 + A2)*TY1 + TY2

    double p1 = 1.0 + A;
    double q1 = B;
    double p2 = 1.0 + w2.A;
    double q2 = w2.B;

    double A3 = (p2 * p1 - q2 * q1) - 1.0;
    double B3 = (p2 * q1 + q2 * p1);
    double TX3 = p2 * TX - q2 * TY + w2.TX;
    double TY3 = q2 * TX + p2 * TY + w2.TY;

    SimilarityTransform T3;
    T3.A = A3;
    T3.B = B3;
    T3.TX = TX3;
    T3.TY = TY3;

    return T3;
}

Point SimilarityTransform::warp(Point p) const {
    Point W;
    W.x = (1 + A) * p.x - B * p.y + TX;
    W.y = B * p.x + (1 + A) * p.y + TY;
    return W;
}

// Warp with an explicit center of rotation (cx, cy). The parameters (A, B)
// represent scale+rotation exactly as in warp(), but the rotation is applied
// about the point (cx, cy) rather than the origin. After rotation/scale, an
// additional translation (TX, TY) is applied. When (cx, cy) == (0,0) this is
// equivalent to warp().
Point SimilarityTransform::warp(Point p, double cx, double cy) const {
    // Translate to center, apply rotation+scale, translate back, then translate
    // by (TX, TY).
    double px = p.x - cx;
    double py = p.y - cy;

    Point W;
    W.x = (1 + A) * px - B * py + cx + TX;
    W.y = B * px + (1 + A) * py + cy + TY;
    return W;
}

double Point::distance(const Point& p) const {
    double dx = x - p.x;
    double dy = y - p.y;
    return std::sqrt(dx * dx + dy * dy);
}

double SimilarityTransform::maxCornerDisplacement(double width, double height) const {
    // Compute center of the image. Corners will be rotated about this point.
    double cx = width * 0.5;
    double cy = height * 0.5;

    Point ul{0.0, 0.0};
    Point ur{width, 0.0};
    Point ll{0.0, height};
    Point lr{width, height};

    // Find the maximum distance any corner moves.
    double max_d = 0.0;
    max_d = std::max(max_d, warp(ul, cx, cy).distance(ul));
    max_d = std::max(max_d, warp(ur, cx, cy).distance(ur));
    max_d = std::max(max_d, warp(ll, cx, cy).distance(ll));
    max_d = std::max(max_d, warp(lr, cx, cy).distance(lr));

    return max_d;
}

bool ValidVideoAlignerParams(const VideoAlignerParams& p) {
    return p.pyramid_min_width >= 2 && p.pyramid_min_height >= 2 && p.max_iters > 0 &&
           std::isfinite(p.threshold) && p.threshold > 0 && std::isfinite(p.smallest_fraction) &&
           p.smallest_fraction > 0 && p.smallest_fraction <= 1 && std::isfinite(p.max_displacement) &&
           p.max_displacement > 0 && std::isfinite(p.phase_correlate_threshold) &&
           p.phase_correlate_threshold >= 0;
}

SimilarityTransform LiftSimilarityToFinerLevel(const SimilarityTransform& t, int coarse_width,
                                               int coarse_height, int fine_width, int fine_height) {
    // PyrDown samples (2*x,2*y). Odd dimensions shift the W/2 pivot.
    const double dx = fine_width * 0.5 - coarse_width;
    const double dy = fine_height * 0.5 - coarse_height;
    return {t.A, t.B, 2 * t.TX + t.A * dx - t.B * dy, 2 * t.TY + t.B * dx + t.A * dy};
}
