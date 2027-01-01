#include "stabilizer.hpp"

struct Spike : VideoStabilizer {
    using VideoStabilizer::VideoStabilizer;
    bool estimateMotion(const cv::Mat&, SimilarityTransform& t) override {
        if (m_frameIndex == 16) t = {.02, .04, 70, -50};
        return m_frameIndex != 18;
    }
};

int main() {
    using Mode = SmootherMode;
    for (auto [mode, sigma] : {std::pair{Mode::Default, 0.}, {Mode::Default, 3.},
                               {Mode::TvL2, 0.}, {Mode::RobustLinear, 3.}}) {
        for (int crop : {12, 48}) { // Include a one-row retained image.
            VideoStabilizerParams p;
            p.smoother_mode = mode;
            p.lambda = mode == Mode::TvL2 ? 70 : (mode == Mode::RobustLinear ? 0 : 4);
            p.smoother_sigma = sigma;
            p.min_decay = p.max_decay = .75;
            p.crop_pixels = crop;
            Spike stab(p);
            cv::Mat frame(97, 129, CV_8UC3, cv::Scalar::all(173));
            StabilizedFrame out;
            SimilarityTransform spike;
            unsigned n = 0;
            auto check = [&] {
                CV_Assert(out.source_index == n && out.motion_valid == (n != 0 && n != 18));
                auto center = frame(cv::Rect(crop, crop, 129-2*crop, 97-2*crop));
                CV_Assert(cv::norm(out.image, center, cv::NORM_INF) == 0);
                auto pull = out.correction.inverse();
                if (n == 16) {
                    CV_Assert(pull.TX > 1);
                    spike = pull;
                }
                if (n == 17 && mode == Mode::RobustLinear) {
                    // Decay must start from the limited correction.
                    CV_Assert(std::abs(pull.TX - spike.TX * .75) < 1e-9);
                    CV_Assert(std::abs(pull.TY - spike.TY * .75) < 1e-9);
                }
                if (n >= 18) CV_Assert(pull.maxCornerDisplacement(129, 97) < 1e-9);
                for (int x : {crop, 128-crop}) for (int y : {crop, 96-crop}) {
                    auto q = pull.warp({double(x), double(y)}, 64.5, 48.5);
                    CV_Assert(q.x >= -1e-9 && q.x <= 128+1e-9);
                    CV_Assert(q.y >= -1e-9 && q.y <= 96+1e-9);
                }
                ++n;
            };
            for (int i = 0; i < 33; ++i) if (stab.processFrame(frame, out)) check();
            while (stab.flush(out)) check();
            CV_Assert(n == 33);
        }
    }
}
