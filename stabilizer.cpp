#include "stabilizer.hpp"

VideoStabilizer::VideoStabilizer(const VideoStabilizerParams& p) : m_params(p), stream(p) {
}
bool VideoStabilizer::estimateMotion(const cv::Mat& image, SimilarityTransform& t) {
    return aligner.AlignNextFrame(image, t, m_params.aligner);
}
void VideoStabilizer::resetEstimator() {
    aligner.Reset();
}
void VideoStabilizer::reset() {
    resetEstimator();
    stream.reset();
    m_frameIndex = 0;
}
static cv::Mat view(vstab::Frame f) {
    return {f.height, f.width, CV_8UC(f.channels()), const_cast<uint8_t*>(f.data), f.pitch};
}
bool VideoStabilizer::estimate(void* self, vstab::Frame f, SimilarityTransform& t) {
    return static_cast<VideoStabilizer*>(self)->estimateMotion(view(f), t);
}
bool VideoStabilizer::deliver(const vstab::Output& o, StabilizedFrame& out) {
    out = {};
    if (!o.image.data)
        return false;
    out = {view(o.image).clone(), o.index, o.timestamp, o.valid, !o.index, o.correction};
    return true;
}
bool VideoStabilizer::processFrame(const cv::Mat& frame, StabilizedFrame& out,
                                   std::optional<double> stamp) {
    vstab::Output o;
    stream.push(frameView(frame), o, stamp, estimate, this);
    ++m_frameIndex;
    return deliver(o, out);
}
bool VideoStabilizer::flush(StabilizedFrame& out) {
    vstab::Output o;
    stream.flush(o);
    return deliver(o, out);
}
cv::Mat VideoStabilizer::processFrame(const cv::Mat& f) {
    StabilizedFrame out;
    processFrame(f, out);
    return out.image;
}
cv::Mat VideoStabilizer::flush() {
    StabilizedFrame out;
    flush(out);
    return out.image;
}
