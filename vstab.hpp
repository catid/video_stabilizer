#pragma once
#include "smoother.hpp"
#include <memory>
#include <optional>

struct VideoStabilizerParams {
    VideoAlignerParams aligner;

    // Future and past context. Output is delayed by lag frames.
    int lag = 10;
    int smoother_memory = 5;
    double lambda = 4.0;

    // Enable smoother: if false, just use the aligner
    bool enable_smoother = true;

    // With smoothing enabled, a positive crop also bounds the correction.
    int crop_pixels = 32;

    // Displacement thresholds for interpolating the two decay values
    double min_disp = 48.0, max_disp = 64.0;
    double min_decay = 0.9, max_decay = 0.7;

    // Default selects pair relaxation, or polar Gaussian for positive sigma.
    // TvL2 and RobustLinear use lambda in pixels at half the frame width.
    double smoother_sigma = 3.0;
    SmootherMode smoother_mode = SmootherMode::RobustLinear;
};

namespace vstab {
enum class Format { Gray8, BGR24, BGRA32, RGBA32, NV12 };
struct Frame {
    const uint8_t* data = nullptr;
    int width = 0, height = 0;
    size_t pitch = 0;
    Format format = Format::Gray8;
    const uint8_t* uv = nullptr;
    size_t uvPitch = 0;
    int channels() const;
    bool valid() const;
};
struct Target {
    uint8_t* data;
    size_t pitch;
    uint8_t* uv = nullptr;
    size_t uvPitch = 0;
};
struct Timings {
    // Cumulative microseconds, enabled with VSTAB_PROFILE.
    double pyramid = 0, key = 0, phase = 0, solve = 0, smooth = 0, warp = 0;
};
class Aligner {
    struct State;
    std::unique_ptr<State> state;

  public:
    Aligner();
    ~Aligner();
    void reset();
    bool align(Frame, SimilarityTransform&, const VideoAlignerParams& = {});
    Timings timings;
    size_t storageBytes() const;
};

enum class Filter { Bilinear, Lanczos2 };
// Destination must be disjoint, same format and size as source minus crop on all sides.
// Use even dimensions and crop for NV12. Chroma samples are centered on 2x2 blocks.
bool warp(Frame, Target, SimilarityTransform, int crop = 0, Filter = Filter::Bilinear);

struct Output {
    Frame image; // Borrowed until next push, flush or reset.
    uint64_t index = 0;
    std::optional<double> timestamp;
    SimilarityTransform correction, measurement;
    bool valid = false;
};
class Stream {
  public:
    using Estimate = bool (*)(void*, Frame, SimilarityTransform&);
    explicit Stream(const VideoStabilizerParams& = {});
    bool push(Frame, Output&, std::optional<double> = {}, Estimate = nullptr, void* = nullptr);
    bool flush(Output&);
    void reset();
    size_t pending() const { return count; }
    size_t retained() const { return smoother.retainedMeasurements(); }
    size_t storageBytes() const;
    Timings timings() const;

  private:
    struct Slot {
        std::vector<uint8_t> storage;
        Output raw;
    };
    std::vector<Slot> ring;
    std::vector<uint8_t> pixels;
    VideoStabilizerParams p;
    Aligner aligner;
    L1SmootherCenter smoother;
    SimilarityTransform accum;
    std::optional<double> last;
    size_t count = 0;
    uint64_t index = 0;
    bool draining = false;
    bool emit(const L1SmootherCenter::Result*, Output&);
    Timings times;
};
} // namespace vstab
