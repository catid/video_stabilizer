// Small owning planar buffer or borrowed desktop ROI, used by diagnostic APIs only.
#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>

template <class T> class Buffer {
    std::shared_ptr<T[]> storage;
    T* ptr = nullptr;
    int dims = 0;
    int extent[3]{}, stride_[3]{}, origin[3]{};

  public:
    Buffer() = default;
    explicit Buffer(int w, int h = 0, int c = 0) {
        if (w < 1 || h < 0 || c < 0 || (!h && c) ||
            int64_t(w) * std::max(1, h) > INT32_MAX / std::max(1, c))
            throw std::invalid_argument("Buffer shape");
        dims = c ? 3 : h ? 2 : 1;
        extent[0] = w;
        extent[1] = h;
        extent[2] = c;
        stride_[0] = 1;
        stride_[1] = w;
        stride_[2] = w * h;
        storage.reset(new T[size_t(w) * std::max(1, h) * std::max(1, c)]);
        ptr = storage.get();
    }
    Buffer(T* data, int w, int h, int pitch, int channels)
        : ptr(data), dims(channels == 1 ? 2 : 3), extent{w, h, channels}, stride_{channels, pitch, 1} {}
    struct Dim {
        int n, step, lo;
        int extent() const { return n; }
        int stride() const { return step; }
        int min() const { return lo; }
    };
    Dim dim(int i) const { return {extent[i], stride_[i], origin[i]}; }
    void set_min(int x, int y) {
        origin[0] = x;
        origin[1] = y;
    }
    int dimensions() const { return dims; }
    int width() const { return extent[0]; }
    int height() const { return extent[1]; }
    int channels() const { return extent[2]; }
    int stride(int i) const { return stride_[i]; }
    T* data() const { return ptr; }
    T& operator()(int x, int y = 0, int c = 0) const {
        return ptr[ptrdiff_t(x) * stride_[0] + ptrdiff_t(y) * stride_[1] + ptrdiff_t(c) * stride_[2]];
    }
    void fill(T value) {
        for (int c = 0; c < std::max(1, channels()); ++c)
            for (int y = 0; y < std::max(1, height()); ++y)
                for (int x = 0; x < width(); ++x)
                    (*this)(x, y, c) = value;
    }
};
