#include "alignment.hpp"

SimilarityTransform MakePhaseCorrelationSeed(cv::Point2d shift, int phase_level, int pyramid_levels,
                                             bool current_is_keyframe) {
    if (phase_level < 0 || pyramid_levels < 1 || phase_level >= pyramid_levels)
        throw std::invalid_argument("Invalid phase pyramid levels");
    const double scale = std::ldexp(current_is_keyframe ? 1.0 : -1.0, phase_level - (pyramid_levels - 1));
    return {0, 0, shift.x * scale, shift.y * scale};
}

void VideoAligner::Reset() {
    core.reset();
}

bool VideoAligner::AlignNextFrame(const cv::Mat& img, SimilarityTransform& t,
                                  const VideoAlignerParams& p) {
    t = {};
    return core.align(frameView(img), t, p);
}
