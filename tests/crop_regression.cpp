#include "test_helpers.hpp"
#include <utility>

int main() {
    using namespace test_util;
    using Mode = SmootherMode;

    // Exact zero-shift crop identity across all five supported pixel formats.
    for (auto fmt : {vstab::Format::Gray8, vstab::Format::BGR24, vstab::Format::BGRA32,
                     vstab::Format::RGBA32, vstab::Format::NV12}) {
        constexpr int w = 130, h = 98, crop = 16;
        Image src(w, h, fmt, 0, 7);
        fillRandom(src, 1337 + uint32_t(fmt));
        VideoStabilizerParams p;
        p.crop_pixels = crop;
        p.lag = 0;
        p.enable_smoother = false;
        vstab::Stream stream(p);
        vstab::Output out;
        auto zero = [](void*, vstab::Frame, SimilarityTransform& t) {
            t = {};
            return true;
        };
        for (int i = 0; i < 2; ++i) {
            require(stream.push(src.frame(), out, {}, zero, nullptr));
            require(framesEqual(out.image, src.subview(crop, crop, w - 2 * crop, h - 2 * crop)));
        }
    }

    auto spikeEst = [](void* ctx, vstab::Frame, SimilarityTransform& t) {
        uint64_t idx = (*static_cast<uint64_t*>(ctx))++;
        if (idx == 16)
            t = {.02, .04, 70, -50};
        return idx != 18;
    };

    for (auto cfg : {std::pair{Mode::Default, 0.}, std::pair{Mode::Default, 3.},
                     std::pair{Mode::TvL2, 0.}, std::pair{Mode::RobustLinear, 3.}}) {
        const Mode mode = cfg.first;
        const double sigma = cfg.second;
        for (int crop : {12, 48}) { // Include a one-row retained image.
            VideoStabilizerParams p;
            p.smoother_mode = mode;
            p.lambda = mode == Mode::TvL2 ? 70 : (mode == Mode::RobustLinear ? 0 : 4);
            p.smoother_sigma = sigma;
            p.min_decay = p.max_decay = .75;
            p.crop_pixels = crop;
            vstab::Stream stab(p);
            Image frame(129, 97, vstab::Format::BGR24, 173);
            vstab::Output out;
            SimilarityTransform spike;
            uint64_t submitted = 0, n = 0;
            auto check = [&] {
                require(out.index == n && out.valid == (n != 0 && n != 18));
                require(framesEqual(out.image, frame.subview(crop, crop, 129 - 2 * crop, 97 - 2 * crop)));
                auto pull = out.correction.inverse();
                if (n == 16) {
                    require(pull.TX > 1);
                    spike = pull;
                }
                if (n == 17 && mode == Mode::RobustLinear) {
                    // Decay must start from the limited correction.
                    require(std::abs(pull.TX - spike.TX * .75) < 1e-9);
                    require(std::abs(pull.TY - spike.TY * .75) < 1e-9);
                }
                if (n >= 18)
                    require(pull.maxCornerDisplacement(129, 97) < 1e-9);
                for (int x : {crop, 128 - crop})
                    for (int y : {crop, 96 - crop}) {
                        auto q = pull.warp({double(x), double(y)}, 64.5, 48.5);
                        require(q.x >= -1e-9 && q.x <= 128 + 1e-9);
                        require(q.y >= -1e-9 && q.y <= 96 + 1e-9);
                    }
                ++n;
            };
            for (int i = 0; i < 33; ++i)
                if (stab.push(frame.frame(), out, {}, spikeEst, &submitted))
                    check();
            while (stab.flush(out))
                check();
            require(n == 33);
        }
    }
}
