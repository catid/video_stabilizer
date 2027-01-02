#include "test_helpers.hpp"
#include <stdexcept>

int main() {
    using namespace test_util;

    auto panEst = [](void* ctx, vstab::Frame, SimilarityTransform& t) {
        uint64_t idx = (*static_cast<uint64_t*>(ctx))++;
        t.TX = idx < 5 ? 4 : -12;
        return idx != 5;
    };

    // Check positional parameters and single-frame flush drain.
    VideoStabilizerParams p{{}, 3, 1, 4., true, 0, 48., 64., .9, .7};
    {
        vstab::Stream original(p);
        Image frame(128, 80, vstab::Format::Gray8, 7);
        vstab::Output out;
        require(!original.push(frame.frame(), out));
        require(original.flush(out) && framesEqual(out.image, frame.frame()));
        require(!original.flush(out));
    }

    // Raw unsmoothed bypass, including reusing borrowed output as next input.
    {
        auto raw = p;
        raw.lag = 0;
        raw.enable_smoother = false;
        vstab::Stream pan(raw);
        uint64_t submitted = 0;
        vstab::Output out;
        Image bgra(128, 80, vstab::Format::BGRA32), expected(128, 80, vstab::Format::BGRA32);
        fillRandom(bgra, 374);
        require(pan.push(bgra.frame(), out, {}, panEst, &submitted) && out.index == 0 && !out.valid);
        require(framesEqual(bgra.frame(), out.image));
        require(pan.push(out.image, out, {}, panEst, &submitted) && out.valid);
        require(vstab::warp(bgra.frame(), expected.target(), {0, 0, -3.6, 0}, 0));
        require(framesEqual(expected.frame(), out.image));
    }

    // Constant pan on either side of a tracking loss across all five pixel formats.
    for (auto fmt : {vstab::Format::Gray8, vstab::Format::BGR24, vstab::Format::BGRA32,
                     vstab::Format::RGBA32, vstab::Format::NV12}) {
        for (bool smooth : {false, true}) {
            p.enable_smoother = smooth;
            vstab::Stream pan(p);
            uint64_t submitted = 0;
            Image frame(128, 80, fmt);
            vstab::Output out;
            // Compare with the submitted binary64 value. Recomputing
            // the quotient can retain excess precision on x87.
            double timestamps[11];
            unsigned next = 0;
            double pull = 0;
            auto verify = [&] {
                bool valid = next != 0 && next != 5;
                require(next < 11 && out.valid == valid && out.index == next &&
                        out.timestamp == timestamps[next]);
                // The reset acts at emission of frame five, not its arrival.
                pull = smooth || !valid ? 0 : pull + (next < 5 ? 4 : -12);
                // The final raw pan reaches 49.1412 px, above min_disp.
                pull *= std::abs(pull) <= 48 ? .9 : .9 - .2 * (std::abs(pull) - 48) / 16;
                require(std::abs(out.correction.TX + pull) < 1e-9);
                require(out.image.data[40 * out.image.pitch + 64 * out.image.channels()] == next + 1);
                if (fmt == vstab::Format::NV12)
                    require(out.image.uv[20 * out.image.uvPitch + 64] == uint8_t(100 + next));
                ++next;
            };
            for (unsigned i = 0; i < 11; ++i) {
                frame.fill(uint8_t(i + 1), uint8_t(100 + i));
                timestamps[i] = i / 50.;
                bool ready = pan.push(frame.frame(), out, timestamps[i], panEst, &submitted);
                frame.fill(0, 0);
                require(ready == (i >= 3) && pan.pending() <= 3);
                if (ready)
                    verify();
                if (i == 2) {
                    bool rejected = false;
                    try {
                        pan.push(frame.frame(), out, 0., panEst, &submitted);
                    } catch (const std::invalid_argument&) {
                        rejected = true;
                    }
                    require(rejected);
                }
            }
            while (pan.flush(out))
                verify();
            require(next == 11 && pan.pending() == 0 && pan.retained() == 0 && !pan.flush(out));
            pan.reset();
            submitted = 0;
            frame.fill(9, 99);
            require(!pan.push(frame.frame(), out, 0., panEst, &submitted) && pan.flush(out) &&
                    out.index == 0 && !out.valid);
        }
    }

    // Without decay, stabilized inter-frame motion C_i * R_i * C_{i-1}^-1 must
    // equal the smoothed motion S_i even when rotation, scale and shift mix.
    {
        auto mixedEst = [](void* ctx, vstab::Frame, SimilarityTransform& t) {
            int k = int((*static_cast<uint64_t*>(ctx))++);
            t = {.01 * ((k % 3) - 1), .03 * (k % 2 ? 1 : -1), 6. - 2. * (k % 4), -3. + k};
            return true;
        };
        VideoStabilizerParams mp;
        mp.lag = 2;
        mp.smoother_memory = 2;
        mp.crop_pixels = 0;
        mp.min_decay = mp.max_decay = 1.;
        mp.smoother_mode = SmootherMode::RobustLinear;
        mp.smoother_sigma = 2.;
        vstab::Stream mixed(mp);
        uint64_t submitted = 0;
        Image frame(128, 80, vstab::Format::Gray8, 7);
        L1SmootherCenter oracle(2, 2, mp.lambda, mp.smoother_sigma, mp.smoother_mode);
        oracle.reset(.5 * frame.width);
        std::vector<SimilarityTransform> raw(8), smooth;
        L1SmootherCenter::Result sr;
        for (int i = 0; i < 8; ++i) {
            raw[i] = i ? SimilarityTransform{.01 * ((i % 3) - 1), .03 * (i % 2 ? 1 : -1),
                                             6. - 2. * (i % 4), -3. + i}
                       : SimilarityTransform{};
            if (oracle.update(raw[i], i != 0, sr))
                smooth.push_back(sr.transform);
        }
        while (oracle.flush(sr))
            smooth.push_back(sr.transform);
        std::vector<SimilarityTransform> corr;
        vstab::Output out;
        for (int i = 0; i < 8; ++i)
            if (mixed.push(frame.frame(), out, {}, mixedEst, &submitted))
                corr.push_back(out.correction);
        while (mixed.flush(out))
            corr.push_back(out.correction);
        require(corr.size() == 8 && smooth.size() == 8);
        for (size_t i = 1; i < 8; ++i) {
            auto visible = corr[i - 1].inverse().compose(raw[i]).compose(corr[i]);
            for (Point u : {Point{0, 0}, {127, 0}, {0, 79}, {127, 79}})
                require(visible.warp(u, 64, 40).distance(smooth[i].warp(u, 64, 40)) < 1e-11);
        }
    }
}
