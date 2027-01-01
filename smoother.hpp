#pragma once
#include "motion.hpp"
#include <cstdint>
#include <vector>

#ifndef VSTAB_PATH_TYPES
#define VSTAB_PATH_TYPES
namespace vstab::path {
struct Vec {
    double x, y;
};
struct Plan {
    Vec target{};
    double blend = 0;
    bool recoil = false;
    Vec bias{};
};
} // namespace vstab::path
#endif

enum class SmootherMode {
    Default,      // Pair relaxation, or polar Gaussian when sigma > 0.
    TvL2,         // Exact 1-D TV with squared error. Requires sigma == 0.
    RobustLinear  // Robust local line. Sigma > 0 in frames, lambda is a MAD floor.
};

// TvL2 and RobustLinear fit A, B, TX and TY independently. Lambda zero
// bypasses TvL2 and uses only the measured scale in RobustLinear.
// lagBehind is past context; lagAhead is the number of future observations.
// After a move, reassign the source object before reuse.
class L1SmootherCenter {
public:
    struct Result {
        uint64_t source_index = 0;
        SimilarityTransform transform;
        bool valid = false;
        vstab::path::Plan path;
    };
    L1SmootherCenter(int lagBehind, int lagAhead, double lambda = 1.0, double gaussian_sigma = 0.0,
                     SmootherMode mode = SmootherMode::Default);
    bool update(const SimilarityTransform& meas, bool valid, Result& out);
    // Shorten the future window at EOF. No new input until reset().
    bool flush(Result& out);
    // A/B have pixel effect proportional to the distance from the image center.
    // For TvL2 and RobustLinear, use lambda / reference_radius for these components.
    void reset(double reference_radius = 1.0, int crop = 0);
    size_t retainedMeasurements() const { return m_received - m_first; }
    size_t storageBytes() const { return m_measurements.capacity()*sizeof(Measurement) + m_hulls.capacity()*sizeof(Knot) + (m_data.capacity()+m_work.capacity()+m_weights.capacity())*sizeof(double); }
private:
    struct Measurement { SimilarityTransform transform; bool valid; };
    uint64_t m_lagBehind, m_lagAhead;
    double m_lambda;
    double m_gaussianSigma;
    SmootherMode m_mode;
    int m_crop = 0;
    double m_radius = 1.0;
    uint64_t m_first = 0, m_next = 0, m_received = 0;
    bool m_draining = false;
    std::vector<Measurement> m_measurements; // ring, addressed by absolute source index
    std::vector<double> m_data, m_work;      // reused for each component
    struct Knot {
        size_t end;
        double sum;
        double slope(const Knot& from) const { return (sum - from.sum) / (end - from.end); }
    };
    std::vector<Knot> m_hulls;
    std::vector<double> m_weights;
    double tvL2(size_t n, size_t center, double lambda);
    double smoothComponent(size_t n, size_t center, double lambda);
    const Measurement& at(uint64_t i) const { return m_measurements[i % m_measurements.size()]; }
    bool finalize(Result& out);
};
