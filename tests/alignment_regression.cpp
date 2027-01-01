#include "test_helpers.hpp"
#include <stdexcept>
#include <utility>

int main() {
    using namespace test_util;
    for (double scaleDelta : {-1., 1e20}) {
        bool rejected = false;
        try {
            SimilarityTransform{scaleDelta, 0, 0, 0}.inverse();
        } catch (const std::domain_error&) {
            rejected = true;
        }
        require(rejected);
    }
    const auto tiny = SimilarityTransform{1e7, 0, 0, 0}.inverse();
    require(tiny.A > -1 && tiny.A < -.999999);

    VideoAlignerParams p;
    p.phase_correlate = false;
    for (auto [width, height] : {std::pair{512, 320}, std::pair{511, 317}}) {
        double x = width * .5, y = height * .5;
        Image a(width, height, vstab::Format::Gray8);
        fillRandom(a, 479);
        gaussianBlur(a, 1.4);
        SimilarityTransform truth{.004, .006, 3, -2};
        Image b = warpReflect101(a, truth);

        vstab::Aligner aligner;
        SimilarityTransform t;
        require(!aligner.align(a.frame(), t, p));
        for (int i = 0; i < 4; ++i) {
            require(aligner.align((i % 2 ? a : b).frame(), t, p));
            auto target = i % 2 ? truth.inverse() : truth;
            for (Point u : {Point{0, 0}, {2 * x - 1, 0}, {0, 2 * y - 1}, {2 * x - 1, 2 * y - 1}})
                require(t.warp(u, x, y).distance(target.warp(u, x, y)) < .4);
        }

        for (auto fmt : {vstab::Format::BGRA32, vstab::Format::RGBA32}) {
            Image color(width, height, fmt);
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col) {
                    uint8_t v = a.at(col, row);
                    color.at(col, row, 0) = v;
                    color.at(col, row, 1) = v;
                    color.at(col, row, 2) = v;
                    color.at(col, row, 3) = 255;
                }
            require(!aligner.align(color.frame(), t, p)); // Wrong format preserves history.
            require(aligner.align(a.frame(), t, p));
            aligner.reset();
            require(!aligner.align(color.frame(), t, p));
            for (int row = 0; row < height; ++row)
                for (int col = 0; col < width; ++col)
                    color.at(col, row, 3) = b.at(col, row); // Only alpha changes.
            require(aligner.align(color.frame(), t, p));
            require(t.maxCornerDisplacement(width, height) < .05);
            aligner.reset();
            require(!aligner.align(a.frame(), t, p));
        }

        // Adjacent pyramid levels sample at even coordinates, also for odd sizes.
        int w = width / 2, h = height / 2;
        auto lifted = LiftSimilarityToFinerLevel(truth, w, h, width, height);
        auto v = truth.warp({7, 11}, w * .5, h * .5);
        require(lifted.warp({14, 22}, x, y).distance({2 * v.x, 2 * v.y}) < 1e-11);

        aligner.reset();
        a.fill(100);
        require(!aligner.align(a.frame(), t, p));
        require(!aligner.align(a.frame(), t, p));
        require(t.maxCornerDisplacement(width, height) == 0);
    }
}
