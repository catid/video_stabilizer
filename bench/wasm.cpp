#include "vstab.hpp"
using namespace vstab;
namespace {
Stream* stream;
uint8_t* src;
Frame f;
Output result;
} // namespace
extern "C" {
uint8_t* setup(int w, int h, int format, int robust) {
    if (w < 66 || h < 66 || w > 8192 || h > 8192 || format < 0 || format > 4 ||
        (format == 4 && ((w | h) & 1)))
        return nullptr;
    result = {};
    delete stream;
    delete[] src;
    VideoStabilizerParams p;
    if (!robust) {
        p.smoother_mode = SmootherMode::Default;
        p.smoother_sigma = 0;
    }
    stream = new Stream(p);
    f = {nullptr, w, h, 0, Format(format)};
    f.pitch = w * f.channels();
    src = new uint8_t[f.pitch * h + (f.format == Format::NV12 ? w * h / 2 : 0)];
    f.data = src;
    if (f.format == Format::NV12) {
        f.uv = src + w * h;
        f.uvPitch = w;
    }
    return src;
}
int step(int drain) {
    if (!stream)
        return 0;
    bool ok = drain ? stream->flush(result) : stream->push(f, result);
    return ok ? 1 + int(result.valid) : 0;
}
size_t footprint() {
    return stream ? stream->storageBytes() : 0;
}
const double* profile() {
    static double d[6];
    Timings t = stream ? stream->timings() : Timings{};
    d[0] = t.pyramid;
    d[1] = t.key;
    d[2] = t.phase;
    d[3] = t.solve;
    d[4] = t.smooth;
    d[5] = t.warp;
    return d;
}
const uint8_t* output() {
    return result.image.data;
}
const double* params() {
    static double d[8];
    int i = 0;
    for (auto t : {result.measurement, result.correction}) {
        d[i++] = t.A;
        d[i++] = t.B;
        d[i++] = t.TX;
        d[i++] = t.TY;
    }
    return d;
}
}
// The freestanding target has no C++ exception runtime. Allocation failure
// is a trap, including while reserving the initial frame ring.
#ifdef VSTAB_TEST_CORE
size_t calls;
#endif
void* operator new(size_t n) {
#ifdef VSTAB_TEST_CORE
    ++calls;
#endif
    if (void* p = std::malloc(n ? n : 1))
        return p;
    __builtin_trap();
}
void* operator new[](size_t n) {
    return ::operator new(n);
}
void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete[](void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, size_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, size_t) noexcept {
    std::free(p);
}
