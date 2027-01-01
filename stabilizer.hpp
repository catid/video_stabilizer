#pragma once
#include "alignment.hpp"

struct StabilizedFrame {
    cv::Mat image;
    uint64_t source_index = 0;
    std::optional<double> timestamp_seconds;
    bool motion_valid = false; // False for initialization and lost matches
    bool initialized = false;
    SimilarityTransform correction;
};

class VideoStabilizer {
public:
    VideoStabilizer(const VideoStabilizerParams& params = VideoStabilizerParams());
    virtual ~VideoStabilizer() = default;
    /**
     * Process one frame and return the stabilized frame if available;
     * otherwise return an empty cv::Mat until enough frames have arrived.
     */
    cv::Mat processFrame(const cv::Mat& inputFrame);

    // Owns a copy of each 8-bit gray, BGR or BGRA frame. Size and type
    // must stay fixed until reset(). All channels are warped together.
    // Optional timestamps must increase strictly between supplied values.
    bool processFrame(const cv::Mat&, StabilizedFrame&,
                      std::optional<double> timestamp_seconds = std::nullopt);
    // Drain one pending output per call with shorter future context.
    // After starting the drain, call reset() before accepting new input.
    cv::Mat flush();
    bool flush(StabilizedFrame&);
    void reset();
    size_t pendingFrames() const { return stream.pending(); }
    size_t retainedMeasurements() const { return stream.retained(); }
protected:
    virtual bool estimateMotion(const cv::Mat&, SimilarityTransform&);
    virtual void resetEstimator();
    VideoStabilizerParams m_params;
    VideoAligner aligner;
    uint64_t m_frameIndex = 0;
private:
    vstab::Stream stream;
    static bool estimate(void*, vstab::Frame, SimilarityTransform&);
    static bool deliver(const vstab::Output&, StabilizedFrame&);
};
