#include "alignment.hpp"
#include <cmath>

int main() {
    cv::setNumThreads(1);
    VideoAlignerParams p;
    p.phase_correlate = false;
    for (auto size : {cv::Size(512, 320), cv::Size(511, 317)}) {
        double x = size.width * .5, y = size.height * .5;
        cv::Mat a(size, CV_8U), b;
        cv::RNG(479).fill(a, cv::RNG::UNIFORM, 0, 256);
        cv::GaussianBlur(a, a, {}, 1.4);
        SimilarityTransform truth{.004, .006, 3, -2};
        const auto [da, db, tx, ty] = truth;
        cv::Matx23d m(1+da, -db, tx-da*x+db*y, db, 1+da, ty-db*x-da*y);
        cv::warpAffine(a, b, m, size, cv::INTER_LINEAR, cv::BORDER_REFLECT_101);

        VideoAligner aligner;
        SimilarityTransform t;
        CV_Assert(!aligner.AlignNextFrame(a, t, p));
        for (int i = 0; i < 4; ++i) {
            CV_Assert(aligner.AlignNextFrame(i%2 ? a : b, t, p));
            auto target = i%2 ? truth.inverse() : truth;
            for (Point u : {Point{0, 0}, {2*x-1, 0}, {0, 2*y-1}, {2*x-1, 2*y-1}})
                CV_Assert(t.warp(u, x, y).distance(target.warp(u, x, y)) < .4);
        }

        cv::Mat color;
        cv::cvtColor(a, color, cv::COLOR_GRAY2BGRA);
        CV_Assert(!aligner.AlignNextFrame(color, t, p)); // Wrong format preserves history.
        CV_Assert(aligner.AlignNextFrame(a, t, p));
        aligner.Reset();
        CV_Assert(!aligner.AlignNextFrame(color, t, p));
        cv::insertChannel(b, color, 3); // Only alpha changes.
        CV_Assert(aligner.AlignNextFrame(color, t, p));
        CV_Assert(t.maxCornerDisplacement(size.width, size.height) < .05);

        // Adjacent pyramid levels sample at even coordinates, also for odd sizes.
        int w = size.width / 2, h = size.height / 2;
        auto lifted = LiftSimilarityToFinerLevel(truth, w, h, size.width, size.height);
        auto v = truth.warp({7, 11}, w*.5, h*.5);
        CV_Assert(lifted.warp({14, 22}, x, y).distance({2*v.x, 2*v.y}) < 1e-11);

        aligner.Reset();
        a.setTo(100);
        CV_Assert(!aligner.AlignNextFrame(a, t, p));
        CV_Assert(!aligner.AlignNextFrame(a, t, p));
        CV_Assert(t.maxCornerDisplacement(size.width, size.height) == 0);
    }
}
