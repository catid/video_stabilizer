#include "stabilizer.hpp"
#include <stdexcept>

// A constant pan on either side of a tracking loss must remain unchanged.
struct Pan : VideoStabilizer {
    using VideoStabilizer::VideoStabilizer;
    bool estimateMotion(const cv::Mat&, SimilarityTransform& t) override {
        t.TX = m_frameIndex < 5 ? 4 : -12;
        return m_frameIndex != 5;
    }
};

int main() {
    // Check the original positional parameters and implicit constructor.
    VideoStabilizerParams p{{}, 3, 1, 4., true, 0, 48., 64., .9, .7};
    VideoStabilizer original = p;
    cv::Mat frame(80, 128, CV_8U, cv::Scalar(7));
    CV_Assert(original.processFrame(frame).empty());
    CV_Assert(cv::norm(original.flush(), frame, cv::NORM_INF) == 0);

    {
        auto raw = p;
        raw.lag = 0;
        raw.enable_smoother = false;
        Pan pan(raw);
        StabilizedFrame out;
        cv::Mat bgra(frame.size(), CV_8UC4), expected;
        cv::RNG(374).fill(bgra, cv::RNG::UNIFORM, 0, 256);
        out.image = bgra;
        CV_Assert(pan.processFrame(out.image, out) && out.initialized);
        CV_Assert(cv::norm(bgra, out.image, cv::NORM_INF) == 0);
        CV_Assert(pan.processFrame(out.image, out) && out.motion_valid);
        cv::warpAffine(bgra, expected, cv::Matx23d(1, 0, -3.6, 0, 1, 0), bgra.size());
        CV_Assert(cv::norm(expected, out.image, cv::NORM_INF) == 0);
    }

    for (bool smooth : {false, true}) {
        p.enable_smoother = smooth;
        Pan pan(p);
        StabilizedFrame out;
        unsigned next = 0;
        double pull = 0;
        auto verify = [&] {
            bool valid = next != 0 && next != 5;
            CV_Assert(out.motion_valid == valid && out.initialized == (next == 0));
            CV_Assert(out.source_index == next && out.timestamp_seconds == next / 50.);
            // The reset acts at emission of frame five, not its arrival.
            pull = smooth || !valid ? 0 : pull + (next < 5 ? 4 : -12);
            // The final raw pan reaches 49.1412 px, above min_disp.
            pull *= std::abs(pull) <= 48 ? .9 : .9 - .2 * (std::abs(pull) - 48) / 16;
            CV_Assert(std::abs(out.correction.TX + pull) < 1e-9);
            CV_Assert(out.image.at<uchar>(40, 64) == next + 1);
            ++next;
        };
        for (unsigned i = 0; i < 11; ++i) {
            frame.setTo(i + 1);
            bool ready = pan.processFrame(frame, out, i / 50.);
            frame.setTo(0);
            CV_Assert(ready == (i >= 3) && pan.pendingFrames() <= 3);
            if (ready) verify();
            if (i == 2) {
                bool rejected = false;
                try { pan.processFrame(frame, out, 0.); }
                catch (const std::invalid_argument&) { rejected = true; }
                CV_Assert(rejected);
            }
        }
        while (pan.flush(out)) verify();
        CV_Assert(next == 11 && pan.pendingFrames() == 0 && pan.flush().empty());
        pan.reset();
        CV_Assert(!pan.processFrame(frame, out, 0.) && pan.flush(out) && out.initialized);
    }

    // Without decay, stabilized inter-frame motion C_i * R_i * C_{i-1}^-1 must
    // equal the smoothed motion S_i even when rotation, scale and shift mix.
    {
        struct Mixed : VideoStabilizer {
            using VideoStabilizer::VideoStabilizer;
            bool estimateMotion(const cv::Mat&, SimilarityTransform& t) override {
                int k = static_cast<int>(m_frameIndex);
                t = {.01 * ((k % 3) - 1), .03 * (k % 2 ? 1 : -1),
                     6. - 2. * (k % 4), -3. + k};
                return true;
            }
        };
        VideoStabilizerParams mp;
        mp.lag = 2; mp.smoother_memory = 2; mp.crop_pixels = 0;
        mp.min_decay = mp.max_decay = 1.;
        mp.smoother_mode = SmootherMode::RobustLinear; mp.smoother_sigma = 2.;
        Mixed mixed(mp);
        L1SmootherCenter oracle(2, 2, mp.lambda, mp.smoother_sigma, mp.smoother_mode);
        oracle.reset(.5 * frame.cols);
        std::vector<SimilarityTransform> raw(8), smooth;
        L1SmootherCenter::Result sr;
        for (int i = 0; i < 8; ++i) {
            raw[i] = i ? SimilarityTransform{.01 * ((i % 3) - 1), .03 * (i % 2 ? 1 : -1),
                                             6. - 2. * (i % 4), -3. + i}
                       : SimilarityTransform{};
            if (oracle.update(raw[i], i != 0, sr)) smooth.push_back(sr.transform);
        }
        while (oracle.flush(sr)) smooth.push_back(sr.transform);
        std::vector<SimilarityTransform> corr;
        StabilizedFrame out;
        for (int i = 0; i < 8; ++i) if (mixed.processFrame(frame, out)) corr.push_back(out.correction);
        while (mixed.flush(out)) corr.push_back(out.correction);
        CV_Assert(corr.size() == 8 && smooth.size() == 8);
        for (size_t i = 1; i < 8; ++i) {
            auto visible = corr[i - 1].inverse().compose(raw[i]).compose(corr[i]);
            for (Point u : {Point{0, 0}, {127, 0}, {0, 79}, {127, 79}})
                CV_Assert(visible.warp(u, 64, 40).distance(smooth[i].warp(u, 64, 40)) < 1e-11);
        }
    }
}
