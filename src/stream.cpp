#include "src/error.hpp"
#include "internal.hpp"

namespace vstab {
int Frame::channels() const {
    switch (format) {
    case Format::BGR24:
        return 3;
    case Format::BGRA32:
    case Format::RGBA32:
        return 4;
    case Format::NV12:
    case Format::Gray8:
        return 1;
    }
    return 0;
}
bool Frame::valid() const {
    if (!data || width < 1 || height < 1 || width > 65535 || height > 65535 || !channels() ||
        pitch < size_t(width * channels()) || pitch > PTRDIFF_MAX / size_t(height))
        return false;
    return format != Format::NV12 || (uv && !((width | height) & 1) && uvPitch >= size_t(width) &&
                                      uvPitch <= PTRDIFF_MAX / size_t(height / 2));
}
Stream::Stream(const VideoStabilizerParams& params)
    : p(params), smoother(params.smoother_memory, params.lag, params.lambda, params.smoother_sigma,
                          params.smoother_mode) {
    if (!ValidVideoAlignerParams(params.aligner) || params.crop_pixels < 0 ||
        !std::isfinite(params.min_disp) || !std::isfinite(params.max_disp) || params.min_disp < 0 ||
        params.max_disp <= params.min_disp || !std::isfinite(params.min_decay) ||
        !std::isfinite(params.max_decay) || params.min_decay < 0 || params.min_decay > 1 ||
        params.max_decay < 0 || params.max_decay > 1)
        VSTAB_INVALID(std::invalid_argument("Invalid stabilizer parameters"));
}

// The accumulated map pulls output samples back into the source image.
// Its displacement is affine, so checking the four retained corners suffices.
static double supportedDecay(const SimilarityTransform& t, Frame size, int crop, double decay) {
    auto limit = [&](double p, double q, double last) {
        if (q < 0)
            decay = std::min(decay, p / (p - q));
        if (q > last)
            decay = std::min(decay, (last - p) / (q - p));
    };
    for (int x : {crop, size.width - 1 - crop}) {
        for (int y : {crop, size.height - 1 - crop}) {
            auto q = t.warp({double(x), double(y)}, size.width * 0.5, size.height * 0.5);
            limit(x, q.x, size.width - 1);
            limit(y, q.y, size.height - 1);
        }
    }
    // The first/last chroma samples are inset by half a luma pixel.
    if (size.format == Format::NV12) {
        for (double x : {crop + .5, size.width - 1.5 - crop})
            for (double y : {crop + .5, size.height - 1.5 - crop}) {
                auto q = t.warp({x, y}, size.width * .5, size.height * .5);
                limit(x - .5, q.x - .5, size.width - 2);
                limit(y - .5, q.y - .5, size.height - 2);
            }
    }
    return decay;
}

static size_t bytes(Frame f) {
    return size_t(f.width) * f.height * f.channels() +
           (f.format == Format::NV12 ? size_t(f.width) * f.height / 2 : 0);
}
static Frame packed(Frame f, std::vector<uint8_t>& storage) {
    storage.resize(bytes(f));
    f.data = storage.data();
    f.pitch = f.width * f.channels();
    if (f.format == Format::NV12) {
        f.uv = f.data + f.pitch * f.height;
        f.uvPitch = f.width;
    }
    return f;
}
void Stream::reset() {
    aligner.reset();
    smoother.reset();
    count = index = 0;
    draining = false;
    last.reset();
    accum = {};
    times = {};
    ring.clear();
}
size_t Stream::storageBytes() const {
    size_t total = pixels.capacity() + ring.capacity() * sizeof(Slot) + aligner.storageBytes();
    for (auto& s : ring)
        total += s.storage.capacity();
    return total + smoother.storageBytes();
}
Timings Stream::timings() const {
    auto t = aligner.timings;
    t.smooth = times.smooth;
    t.warp = times.warp;
    return t;
}

bool Stream::push(Frame f, Output& out, std::optional<double> stamp, Estimate estimate, void* context) {
    if (draining)
        VSTAB_INVALID(std::logic_error("Input after flush"));
    const int c = p.crop_pixels;
    if (!f.valid() || f.width < 32 || f.height < 14 || f.width >= 32767 || f.height >= 32767 ||
        c > (f.width - 1) / 2 || c > (f.height - 1) / 2 || (f.format == Format::NV12 && (c & 1)) ||
        (stamp && (!std::isfinite(*stamp) || (last && *stamp <= *last))))
        VSTAB_INVALID(std::invalid_argument("Invalid frame, crop or timestamp"));
    if (!index) {
        // Separate allocations still share one address space on ILP32.
        if (bytes(f) > SIZE_MAX / (size_t(p.lag) + 1))
            VSTAB_INVALID(std::length_error("Frame ring exceeds address space"));
        smoother.reset(.5 * f.width, c);
        ring.resize(size_t(p.lag) + 1);
        for (auto& s : ring)
            s.raw.image = packed(f, s.storage);
    }
    auto& s = ring[index % ring.size()];
    auto& raw = s.raw;
    Frame own = raw.image;
    if (f.width != own.width || f.height != own.height || f.format != own.format)
        VSTAB_INVALID(std::invalid_argument("Reset before format change"));
    for (int y = 0; y < f.height; ++y)
        std::memcpy(s.storage.data() + y * own.pitch, f.data + y * f.pitch, own.pitch);
    if (f.format == Format::NV12)
        for (int y = 0; y < f.height / 2; ++y)
            std::memcpy(s.storage.data() + (f.height + y) * own.pitch, f.uv + y * f.uvPitch, f.width);
    out = {};
    SimilarityTransform t;
    bool valid = estimate ? estimate(context, own, t) : aligner.align(own, t, p.aligner);
    valid = valid && index && t.isFiniteAndInvertible();
    if (!valid)
        t = {};
    raw = {own, index++, stamp, {}, t, valid};
    ++count;
    if (stamp)
        last = stamp;
    if (!p.enable_smoother)
        return count > size_t(p.lag) && emit(nullptr, out);
    L1SmootherCenter::Result r;
    {
        Timer timer(times.smooth);
        if (!smoother.update(t, valid, r))
            return false;
    }
    return emit(&r, out);
}

bool Stream::flush(Output& out) {
    draining = true;
    out = {};
    if (!p.enable_smoother)
        return count && emit(nullptr, out);
    L1SmootherCenter::Result r;
    return smoother.flush(r) && emit(&r, out);
}

bool Stream::emit(const L1SmootherCenter::Result* smoothed, Output& out) {
    if (!count || (smoothed && smoothed->source_index != index - count))
        VSTAB_INVALID(std::logic_error("Frame/motion mismatch"));
    const auto& pending = ring[(index - count) % ring.size()].raw;
    bool valid = pending.valid && (!smoothed || smoothed->valid);
    SimilarityTransform correction;
    if (valid) {
        VSTAB_TRY {
            // P pulls output pixels into the source. For measured motion R
            // and desired motion S between stabilized frames, P' S = R P
            // before decay. Translation and rotation need not commute.
            auto next = smoothed
                            ? smoothed->transform.inverse().compose(accum).compose(pending.measurement)
                            : accum.compose(pending.measurement);
            if (smoothed) {
                auto& plan = smoothed->path;
                next.TX += plan.blend * (plan.target.x - next.TX) - plan.bias.x;
                next.TY += plan.blend * (plan.target.y - next.TY) - plan.bias.y;
            }
            if (next.isFiniteAndInvertible()) {
                double displacement =
                    next.maxCornerDisplacement(pending.image.width, pending.image.height);
                if (std::isfinite(displacement)) {
                    // Preserve the baseline's displacement-dependent leakage policy.
                    double f =
                        std::clamp((displacement - p.min_disp) / (p.max_disp - p.min_disp), 0.0, 1.0);
                    double decay = p.min_decay * (1 - f) + p.max_decay * f;
                    if (smoothed && smoothed->path.recoil)
                        decay = 1;
                    // Avoid exposing borders when a fast pan or lost match
                    // exceeds the available crop. Keep raw bypass unchanged.
                    const int crop = p.crop_pixels;
                    if (smoothed && crop > 0 && displacement * decay > crop)
                        decay = supportedDecay(next, pending.image, crop, decay);
                    next.A *= decay;
                    next.B *= decay;
                    next.TX *= decay;
                    next.TY *= decay;
                    valid = next.isFiniteAndInvertible();
                } else
                    valid = false;
            } else
                valid = false;
            if (valid) {
                correction = next.inverse();
                valid = correction.isFiniteAndInvertible();
                if (valid)
                    accum = next;
            }
        }
        VSTAB_DOMAIN_ERROR { valid = false; }
    }
    if (!valid) {
        accum = {};
        correction = {};
    }
    Timer timer(times.warp);
    out = pending;
    out.correction = correction;
    out.valid = valid;
    out.image.width -= 2 * p.crop_pixels;
    out.image.height -= 2 * p.crop_pixels;
    out.image = packed(out.image, pixels);
    Target target{pixels.data(), out.image.pitch, pixels.data() + out.image.height * out.image.pitch,
                  out.image.uvPitch};
    if (!warp(pending.image, target, correction, p.crop_pixels)) {
        // A caller-supplied estimate can be invertible but outside the
        // fixed-point sampler's range. Consume it as a lost measurement.
        accum = out.correction = {};
        out.valid = false;
        if (!warp(pending.image, target, {}, p.crop_pixels))
            VSTAB_INVALID(std::domain_error("Identity render failed"));
    }
    --count;
    return true;
}
} // namespace vstab
