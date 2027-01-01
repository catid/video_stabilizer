#include "imgproc.hpp"
#include "runwarp.hpp"
#include <stdexcept>

int main() {
    cv::Mat gray(70, 83, CV_8U), color(70, 83, CV_8UC3);
    cv::Rect roi(3, 4, 64, 48);
    auto a = mat_to_buffer_u8(gray(roi));
    auto b = bgr_mat_to_buffer_u8(color(roi));
    a(2, 3) = 76;
    b(2, 3, 1) = 91;
    CV_Assert(gray.at<uchar>(7, 5) == 76 && color.at<cv::Vec3b>(7, 5)[1] == 91);
    CV_Assert(buffer_to_mat(a).step == gray.step);

    for (bool bgr : {false, true}) {
        bool rejected = false;
        try {
            if (bgr) bgr_mat_to_buffer_u8(gray);
            else mat_to_buffer_u8(color);
        } catch (const std::runtime_error&) { rejected = true; }
        CV_Assert(rejected);
    }

    Buffer<float> gx(64, 48), gy(64, 48), wrong(64, 47);
    cv::RNG(19).fill(gray, cv::RNG::UNIFORM, 0, 256);
    CV_Assert(!GradXY(a, gx, wrong) && !GradXY(a, gx, gx));
    CV_Assert(GradXY(a, gx, gy));
    int tile = 0;
    Buffer<uint16_t> x, y;
    CV_Assert(GradArgMax(gx, gy, tile, x, y));
    Buffer<float> jx, jy;
    CV_Assert(SparseJacobian(gx, gy, x, y, jx, jy));

    // The scheduled path shifts an incomplete final vector inward.
    // Ties must still select the first pixel in its tile.
    Buffer<float> ties(201, 81);
    ties.fill(-1.f);
    Buffer<uint16_t> tx, ty;
    CV_Assert(GradArgMax(ties, ties, tile, tx, ty) && tile == 4);
    CV_Assert(tx(49, 19, 0) == 196 && ty(49, 19, 1) == 76);

    // Integer-coordinate sampling on the same texture must have zero residual.
    Buffer<uint16_t> delta;
    CV_Assert(SparseWarpDiff(a, a, x, {}, delta));
    for (int j = 0; j < delta.height(); ++j)
        for (int i = 0; i < delta.width(); ++i) CV_Assert(delta(i, j) == 0);

    // Check double precision too. The integer residual would mask small errors.
    Buffer<uint16_t> px(17, 2), py(23, 2);
    Buffer<float> sx(17, 4), sy(23, 4);
    px.fill(23); py.fill(23);
    sx.fill(1.f); sy.fill(1.f);
    Buffer<double> result;
    CV_Assert(SparseICA(a, a, px, py, sx, sy, {}, result));
    for (int i = 0; i < 4; ++i) CV_Assert(result(i) == 0);

    // Reject malformed views before entering the generated CPU routines.
    Buffer<uint8_t> down(32, 24);
    CV_Assert(PyrDown(a, down));
    a.set_min(1, 0);
    CV_Assert(!PyrDown(a, down));
    for (double scaleDelta : {-1., 1e20}) {
        bool rejected = false;
        try { SimilarityTransform{scaleDelta, 0, 0, 0}.inverse(); }
        catch (const std::domain_error&) { rejected = true; }
        CV_Assert(rejected);
    }
    const auto tiny = SimilarityTransform{1e7, 0, 0, 0}.inverse();
    CV_Assert(tiny.A > -1 && tiny.A < -.999999);

    // Test the CPU fast path and its fallback against the original sampler.
    // Keep nonzero pixels outside the ROI so accidental parent reads are visible.
    cv::Mat parent(183, 363, CV_8UC3);
    cv::RNG(81).fill(parent, cv::RNG::UNIFORM, 0, 256);
    cv::Mat src = parent(cv::Rect(11, 5, 321, 167));
    // A silently disabled fast path would still satisfy the pixel checks.
    if (!cv::ipp::useIPP() && std::fegetround() == FE_TONEAREST && cv::INTER_BITS == 5) {
        cv::Mat fast;
        CV_Assert(runwarp::run(src, fast, cv::Matx23d(1, 0, .25, 0, 1, -.625)));
        auto* data = fast.data;
        CV_Assert(!runwarp::run(src, fast, cv::Matx23d(1, 0, .5/1024, 0, 1, 0)));
        CV_Assert(fast.data == data);
    }
    auto checkWarp = [](const cv::Mat& image, SimilarityTransform t) {
        const double cx = image.cols * .5, cy = image.rows * .5;
        cv::Matx23d m(1+t.A, -t.B, t.TX - t.A*cx + t.B*cy,
                      t.B, 1+t.A, t.TY - t.B*cx - t.A*cy);
        cv::Mat expected;
        cv::warpAffine(image, expected, m, image.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        const auto actual = warpBySimilarityTransform(image, t);
        CV_Assert(actual.type() == image.type() && actual.size() == image.size());
        CV_Assert(cv::norm(expected, actual, cv::NORM_INF) == 0);
    };
    for (int sign : {-1, 1}) {
        checkWarp(src, {.00041, sign * .00103, -3.2, 8.6});
        checkWarp(src, {0, 0, sign * (15.5 / 1024), -.5 / 1024});
        checkWarp(src, {0, .024, sign * 37., -4.});
        checkWarp(src, {0, 0, sign * 29.99, -29.99});
    }
    for (int type : {CV_8UC1, CV_8UC4}) {
        cv::Mat other(src.size(), type);
        cv::RNG(119).fill(other, cv::RNG::UNIFORM, 0, 256);
        checkWarp(other, {0, .0002, 4.5, -7.25});
    }
}
