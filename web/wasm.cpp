// Share the freestanding allocator, frame storage and stream ABI with the
// command-line harness. Only the browser needs a variable border.
#include "bench/wasm.cpp"

extern "C" uint8_t* setupRGBA(int w, int h, int robust, int crop) {
    if (crop < 16 || crop > 48 || w <= 2 * crop || h <= 2 * crop)
        return nullptr;
    uint8_t* input = setup(w, h, int(Format::RGBA32), robust);
    if (!input || crop == 32)
        return input;
    VideoStabilizerParams p;
    p.crop_pixels = crop;
    if (!robust) {
        p.smoother_mode = SmootherMode::Default;
        p.smoother_sigma = 0;
    }
    delete stream;
    stream = new Stream(p);
    return input;
}
