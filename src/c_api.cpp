#include "vstab.h"
#include "vstab.hpp"

struct vstab_stream {
    vstab::Frame frame;
    vstab::Stream stream;
    bool draining = false;
};

vstab_stream* vstab_create(int width, int height, int format) {
    if (width < 66 || height < 66 || width > 8192 || height > 8192 ||
        format < VSTAB_GRAY8 || format > VSTAB_NV12 ||
        (format == VSTAB_NV12 && ((width | height) & 1)))
        return nullptr;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
        auto* s = new vstab_stream;
        s->frame = {nullptr, width, height, 0, vstab::Format(format)};
        s->frame.pitch = width * s->frame.channels();
        return s;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (...) {
        return nullptr;
    }
#endif
}

void vstab_destroy(vstab_stream* s) { delete s; }

int vstab_step(vstab_stream* s, const uint8_t* input, size_t bytes,
               const uint8_t** output, double motion[8]) {
    if (!s || !output || !motion)
        return -1;
    *output = nullptr;
    auto frame = s->frame;
    const size_t plane = frame.pitch * frame.height;
    const bool nv12 = frame.format == vstab::Format::NV12;
    if (input ? s->draining || bytes != plane + (nv12 ? plane / 2 : 0) : bytes != 0)
        return -1;
    frame.data = input;
    if (input && nv12) {
        frame.uv = input + plane;
        frame.uvPitch = frame.pitch;
    }
    s->draining = !input;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
        vstab::Output result;
        if (!(input ? s->stream.push(frame, result) : s->stream.flush(result)))
            return 0;
        *output = result.image.data;
        for (auto t : {result.measurement, result.correction}) {
            *motion++ = t.A;
            *motion++ = t.B;
            *motion++ = t.TX;
            *motion++ = t.TY;
        }
        return result.valid ? 2 : 1;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (...) {
        return -1;
    }
#endif
}
