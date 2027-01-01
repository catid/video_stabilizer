#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
namespace vstab::gpu {
enum class Format { BGR, RGBA, NV12 };
struct Motion {
    double a, b, x, y;
};
struct Result {
    Motion measured, correction;
    int index, valid;
};
struct Image {
    unsigned char* data;
    size_t pitch;
    unsigned char* uv = nullptr;
    size_t uvPitch = 0;
};
// One ordered CUDA stream per pipeline. Source may be reused after the
// queued work finishes. Destination is cropped by 32 luma pixels per side.
// Results are device pointers. Synchronize before CPU reads or destruction.
// Optional caller-owned timestamp events. Use only on steady-state pushes.
// Boundaries are recorded before ingest, after the pyramid and key points,
// after phase, after solve, after control, and after rendering.
struct Events {
    cudaEvent_t stamp[6];
};
class Pipeline {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Pipeline(int width, int height, Format format, bool robust, cudaStream_t stream);
    Pipeline(int w, int h, Format f, cudaStream_t stream) : Pipeline(w, h, f, true, stream) {}
    ~Pipeline();
    bool push(Image input, Image output, Result* result, const Events* events = nullptr);
    bool flush(Image output, Result* result);
    size_t storageBytes() const;
};
} // namespace vstab::gpu
