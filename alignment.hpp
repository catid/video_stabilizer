#pragma once
#include "imgproc.hpp"
#include "vstab.hpp"

SimilarityTransform MakePhaseCorrelationSeed(cv::Point2d shift, int phase_level,
                                            int pyramid_levels, bool current_is_keyframe);
class VideoAligner
{
public:
    void Reset();
    // Accepts 8-bit gray, BGR and BGRA. Reset before changing pixel format.
    // A size change starts a new pyramid. Alpha is ignored for alignment.
    // CPU schedules require width >= 32 and height >= 14; maximum dimension 65535.
    // Pyramid construction respects these kernel floors as well as user minima.
    // Returns false + identity for startup, invalid input, lost track or kernel failure.
    bool AlignNextFrame(
        const cv::Mat& frame,
        SimilarityTransform& transform,
        const VideoAlignerParams& params = VideoAlignerParams());

private:
    vstab::Aligner core;
};
