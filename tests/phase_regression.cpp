#include "alignment.hpp"

int main() {
    cv::setNumThreads(1);
    VideoAlignerParams p;
    p.phase_correlate = true;
    SimilarityTransform t;

    // Odd optimal DFT sizes used to shift a stationary frame by half a pixel.
    for (auto size : {cv::Size(45, 27), cv::Size(45, 32), cv::Size(48, 27)}) {
        VideoAligner aligner;
        auto one = p;
        one.max_iters = 1;
        one.pyramid_min_width = 100;
        cv::Mat frame(size, CV_8U);
        cv::RNG(49).fill(frame, cv::RNG::UNIFORM, 0, 256);
        CV_Assert(!aligner.AlignNextFrame(frame, t, one));
        for (int i = 0; i < 3; ++i) {
            CV_Assert(aligner.AlignNextFrame(frame, t, one));
            CV_Assert(t.maxCornerDisplacement(size.width, size.height) < .02);
        }
    }

    // Move through one fixed texture. Both keyframe directions must recover
    // the full pan, also after a disabled pair and with an explicitly rejected seed.
    cv::Mat world(480, 672, CV_8UC3);
    cv::RNG(71).fill(world, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(world, world, {}, 1.4);
    auto frame = [&](cv::Point offset) {
        return world(cv::Rect(80-offset.x, 80-offset.y, 512, 320));
    };
    VideoAligner aligner;
    cv::Point prev(-32, 8);
    CV_Assert(!aligner.AlignNextFrame(frame(prev), t, p));
    for (cv::Point pos : {cv::Point(32, -8), {-32, 8}, {-28, 5}, {36, -11}, {32, -8}}) {
        p.phase_correlate = pos.x != -28;
        if (prev.x == 36) p.phase_correlate_threshold = 2;
        CV_Assert(aligner.AlignNextFrame(frame(pos), t, p));
        t.TX -= pos.x - prev.x;
        t.TY -= pos.y - prev.y;
        CV_Assert(t.maxCornerDisplacement(512, 320) < .45);
        prev = pos;
    }

    // The phase centroid straddles the DFT wrap at zero. Close to half a
    // period the sign still has to be correct in both tracking directions.
    VideoAlignerParams full;
    full.phase_correlate = true;
    full.pyramid_min_width = 4096;
    full.smallest_fraction = .25;
    cv::Mat tex(180, 320, CV_8U), moved;
    cv::RNG(193774).fill(tex, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(tex, tex, {}, 1.1);
    for (cv::Point d : {cv::Point(159, 2), cv::Point(-3, -89)}) {
        cv::warpAffine(tex, moved, cv::Matx23d(1, 0, d.x, 0, 1, d.y), tex.size(),
                       cv::INTER_NEAREST, cv::BORDER_WRAP);
        VideoAligner seam;
        CV_Assert(!seam.AlignNextFrame(tex, t, full));
        for (int sign : {1, -1}) {
            CV_Assert(seam.AlignNextFrame(sign == 1 ? moved : tex, t, full));
            t.TX -= sign * d.x;
            t.TY -= sign * d.y;
            CV_Assert(t.maxCornerDisplacement(tex.cols, tex.rows) < .4);
        }
    }

    // A uniform moving frame can agree at every gradient maximum of
    // this pattern. The following textured pair must still use a fresh seed.
    cv::Mat flat(tex.size(), CV_8U, cv::Scalar(113)), pattern(tex.size(), CV_8U);
    const int wave[] = {0, 1, 0, -1};
    for (int y = 0; y < tex.rows; ++y)
        for (int x = 0; x < tex.cols; ++x)
            pattern.at<uchar>(y, x) = 113 + 39 * wave[x%4] + 35 * wave[y%4];
    for (bool enabled : {false, true}) for (bool reverse : {false, true}) {
        VideoAligner cut;
        full.phase_correlate = enabled;
        full.smallest_fraction = .8;
        if (reverse) CV_Assert(!cut.AlignNextFrame(pattern, t, full));
        for (const auto& img : {flat, pattern, flat, tex}) {
            CV_Assert(!cut.AlignNextFrame(img, t, full));
            CV_Assert(t.maxCornerDisplacement(tex.cols, tex.rows) == 0);
        }
        int dx = enabled ? 24 : 2;
        cv::warpAffine(tex, moved, cv::Matx23d(1, 0, dx, 0, 1, 0), tex.size(),
                       cv::INTER_NEAREST, cv::BORDER_WRAP);
        CV_Assert(cut.AlignNextFrame(moved, t, full));
        t.TX -= dx;
        CV_Assert(t.maxCornerDisplacement(tex.cols, tex.rows) < .45);
    }
}
