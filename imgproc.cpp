#include "imgproc.hpp"
#include "runwarp.hpp"

#include <sstream>
#include <random>
#include <algorithm>
#include <unordered_set>
#include <vector>
#include <limits>
#include <stdexcept>
#include <cmath>

#include "src/internal.hpp"
static vstab::Gray gray(const Buffer<uint8_t>& a) {
    return {a.data(), a.width(), a.height(), size_t(a.stride(1))};
}
static float warped(vstab::Gray g, SimilarityTransform t, int x, int y) {
    Point q = t.warp({double(x), double(y)}, g.w * .5, g.h * .5);
    return vstab::sample<true>(g, q.x, q.y);
}

template <typename T> static bool hostBuffer(const Buffer<T>& b, int dims) {
    if (b.dimensions() != dims || !b.data() || b.stride(0) != 1)
        return false;
    int64_t span = 1;
    for (int i = 0; i < dims; ++i) {
        const auto d = b.dim(i);
        if (d.min() != 0 || d.extent() < 1 || d.stride() < span)
            return false;
        if (int64_t(d.extent()) * d.stride() > INT32_MAX)
            return false;
        span += int64_t(d.extent() - 1) * d.stride();
        if (span > INT32_MAX / int64_t(sizeof(T)))
            return false;
    }
    return true;
}

template <typename T, typename U> static bool sameImageSize(const Buffer<T>& a, const Buffer<U>& b) {
    return hostBuffer(a, 2) && hostBuffer(b, 2) && a.width() == b.width() && a.height() == b.height();
}

template <typename T> static bool planes(const Buffer<T>& b, int width, int height, int channels) {
    return hostBuffer(b, 3) && b.width() == width && b.height() == height && b.channels() == channels;
}

bool SparseJacobian(Buffer<float>& grad_x, Buffer<float>& grad_y, Buffer<uint16_t>& local_max_x,
                    Buffer<uint16_t>& local_max_y, Buffer<float>& output_x, Buffer<float>& output_y) {
    if (!sameImageSize(grad_x, grad_y) || !hostBuffer(local_max_x, 3) || local_max_x.channels() != 2 ||
        local_max_x.width() < 8 || local_max_x.height() < 7 || &output_x == &output_y ||
        &output_x == &grad_x || &output_x == &grad_y || &output_y == &grad_x || &output_y == &grad_y)
        return false;
    const int w = local_max_x.width(), h = local_max_x.height();
    if (!planes(local_max_y, w, h, 2) || int64_t(w) * h > INT32_MAX / (4 * sizeof(float)))
        return false;
    if (!planes(output_x, w, h, 4) || !planes(output_y, w, h, 4) || output_x.data() == output_y.data()) {
        output_x = Buffer<float>(w, h, 4);
        output_y = Buffer<float>(w, h, 4);
    }

    for (int axis : {0, 1}) {
        auto& loc = axis ? local_max_y : local_max_x;
        auto& out = axis ? output_y : output_x;
        for (int j = 0; j < h; ++j)
            for (int i = 0; i < w; ++i) {
                int x = std::min<int>(grad_x.width() - 1, loc(i, j, 0)),
                    y = std::min<int>(grad_x.height() - 1, loc(i, j, 1));
                float u = x - grad_x.width() * .5f, v = y - grad_x.height() * .5f;
                float d = 2 * (axis ? grad_y : grad_x)(x, y);
                out(i, j, 0) = d * (axis ? v : u) / grad_x.width();
                out(i, j, 1) = d * (axis ? u : -v) / grad_x.width();
                out(i, j, 2) = axis ? 0 : d;
                out(i, j, 3) = axis ? d : 0;
            }
    }
    return true;
}

bool SparseICA(Buffer<uint8_t>& input_template, Buffer<uint8_t>& input_keyframe,
               Buffer<uint16_t>& selected_pixels_x, Buffer<uint16_t>& selected_pixels_y,
               Buffer<float>& selected_jacobians_x, Buffer<float>& selected_jacobians_y,
               const SimilarityTransform& transform, Buffer<double>& output) {
    auto validSelection = [](const auto& pixels, const auto& jacobians) {
        return hostBuffer(pixels, 2) && pixels.width() >= 16 && pixels.height() == 2 &&
               hostBuffer(jacobians, 2) && jacobians.width() == pixels.width() && jacobians.height() == 4;
    };
    if (!sameImageSize(input_template, input_keyframe) ||
        !validSelection(selected_pixels_x, selected_jacobians_x) ||
        !validSelection(selected_pixels_y, selected_jacobians_y))
        return false;
    if (!hostBuffer(output, 1) || output.width() != 4) {
        output = Buffer<double>(4);
    }

    output.fill(0);
    for (int axis : {0, 1}) {
        auto& pts = axis ? selected_pixels_y : selected_pixels_x;
        auto& jac = axis ? selected_jacobians_y : selected_jacobians_x;
        for (int i = 0; i < pts.width(); ++i) {
            int x = pts(i, 0), y = pts(i, 1);
            float d = gray(input_template).at(x, y) - warped(gray(input_keyframe), transform, x, y);
            for (int k = 0; k < 4; ++k)
                output(k) += .5 * (jac(i, k) * d);
        }
    }
    return true;
}

bool SparseWarpDiff(Buffer<uint8_t>& input_template, Buffer<uint8_t>& input_keyframe,
                    Buffer<uint16_t>& local_max, const SimilarityTransform& transform,
                    Buffer<uint16_t>& output) {
    if (!sameImageSize(input_template, input_keyframe) || &output == &local_max ||
        !hostBuffer(local_max, 3) || local_max.channels() != 2 || local_max.width() < 16 ||
        local_max.height() < 2)
        return false;
    if (!hostBuffer(output, 2) || output.width() != local_max.width() ||
        output.height() != local_max.height()) {
        output = Buffer<uint16_t>(local_max.dim(0).extent(), local_max.dim(1).extent());
    }

    for (int j = 0; j < output.height(); ++j)
        for (int i = 0; i < output.width(); ++i) {
            int x = std::min<int>(local_max(i, j, 0), input_template.width() - 1);
            int y = std::min<int>(local_max(i, j, 1), input_template.height() - 1);
            output(i, j) =
                uint16_t(std::abs(input_template(x, y) - warped(gray(input_keyframe), transform, x, y)));
        }
    return true;
}

bool PyrDown(Buffer<uint8_t>& input, Buffer<uint8_t>& output) {
    if (!hostBuffer(input, 2) || !hostBuffer(output, 2) || output.height() < 12 ||
        input.data() == output.data())
        return false;
    if (output.width() != input.width() / 2 || output.height() != input.height() / 2)
        return false;
    std::vector<uint16_t> tmp(input.width() + 4);
    for (int y = 0; y < output.height(); ++y)
        vstab::downRow(gray(input), y, &output(0, y), tmp.data());
    return true;
}

bool ImageWarp(Buffer<uint8_t>& input, const SimilarityTransform& transform, Buffer<float>& output) {
    if (!hostBuffer(input, 2) || !hostBuffer(output, 2))
        return false;
    auto g = gray(input);
    for (int y = 0; y < output.height(); ++y)
        for (int x = 0; x < output.width(); ++x) {
            auto q = transform.warp({double(x), double(y)}, g.w * .5, g.h * .5);
            output(x, y) = vstab::sample<false>(g, q.x, q.y);
        }
    return true;
}

bool GradXY(Buffer<uint8_t>& input, Buffer<float>& output_x, Buffer<float>& output_y) {
    if (!sameImageSize(input, output_x) || !sameImageSize(input, output_y) || input.width() < 32 ||
        output_x.data() == output_y.data())
        return false;
    auto g = gray(input);
    for (int y = 0; y < g.h; ++y)
        for (int x = 0; x < g.w; ++x) {
            output_x(x, y) = .5f * (g.at(x + 1, y) - g.at(x - 1, y));
            output_y(x, y) = .5f * (g.at(x, y + 1) - g.at(x, y - 1));
        }
    return true;
}

bool GradArgMax(Buffer<float>& grad_x, Buffer<float>& grad_y, int& tile_size,
                Buffer<uint16_t>& local_max_x, Buffer<uint16_t>& local_max_y) {
    if (!sameImageSize(grad_x, grad_y) || grad_x.width() < 2 || grad_x.height() < 2 ||
        grad_x.width() > 65536 || grad_x.height() > 65536 || &local_max_x == &local_max_y)
        return false;
    tile_size = vstab::tileSize(grad_x.width(), grad_x.height());
    int width_tiles = grad_x.width() / tile_size;
    int height_tiles = grad_y.height() / tile_size;
    if (!planes(local_max_x, width_tiles, height_tiles, 2) ||
        !planes(local_max_y, width_tiles, height_tiles, 2) || local_max_x.data() == local_max_y.data()) {
        local_max_x = Buffer<uint16_t>(width_tiles, height_tiles, 2);
        local_max_y = Buffer<uint16_t>(width_tiles, height_tiles, 2);
    }

    for (int axis : {0, 1}) {
        auto& grad = axis ? grad_y : grad_x;
        auto& loc = axis ? local_max_y : local_max_x;
        for (int j = 0; j < height_tiles; ++j)
            for (int i = 0; i < width_tiles; ++i) {
                float best = -1;
                for (int y = j * tile_size; y < (j + 1) * tile_size; ++y)
                    for (int x = i * tile_size; x < (i + 1) * tile_size; ++x) {
                        float d = std::abs(grad(x, y));
                        if (d > best) {
                            best = d;
                            loc(i, j, 0) = x;
                            loc(i, j, 1) = y;
                        }
                    }
            }
    }
    return true;
}

static void validateMatView(const cv::Mat& mat, int type) {
    if (mat.empty() || mat.dims != 2 || mat.type() != type ||
        mat.step[0] > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("Invalid cv::Mat type, shape or stride for view");
}

Buffer<uint8_t> mat_to_buffer_u8(const cv::Mat& mat) {
    validateMatView(mat, CV_8UC1);
    return Buffer<uint8_t>(mat.data, mat.cols, mat.rows, int(mat.step[0]), 1);
}
Buffer<uint8_t> bgr_mat_to_buffer_u8(const cv::Mat& mat) {
    validateMatView(mat, CV_8UC3);
    return Buffer<uint8_t>(mat.data, mat.cols, mat.rows, int(mat.step[0]), 3);
}

cv::Mat buffer_to_mat(const Buffer<uint8_t>& buffer) {
    // Ensure the buffer is 2-dimensional
    if (buffer.dimensions() != 2) {
        throw std::runtime_error("Only 2-dimensional buffers can be converted to cv::Mat.");
    }

    // Get buffer dimensions
    int width = buffer.width();
    int height = buffer.height();

    // Compute strides in bytes
    size_t stride_y = buffer.stride(1) * sizeof(uint8_t); // Bytes per row

    // Create a cv::Mat header that wraps the buffer's data
    // Note: cv::Mat does not take ownership of the data; ensure the buffer remains valid.
    cv::Mat mat(height, width, CV_8UC1, (void*)buffer.data(), stride_y);

    return mat;
}

cv::Mat buffer_to_mat(const Buffer<float>& buffer) {
    // Ensure the buffer is 2-dimensional
    if (buffer.dimensions() != 2) {
        throw std::runtime_error("Only 2-dimensional buffers can be converted to cv::Mat.");
    }

    // Get buffer dimensions
    int width = buffer.width();
    int height = buffer.height();

    // Compute strides in bytes
    size_t stride_y = buffer.stride(1) * sizeof(float);

    // Create a cv::Mat header that wraps the buffer's data
    // Note: cv::Mat does not take ownership of the data; ensure the buffer remains valid.
    cv::Mat mat(height, width, CV_32FC1, (void*)buffer.data(), stride_y);

    return mat;
}

cv::Mat vec4_to_mat(const Buffer<double>& vec4) {
    // Check that vec4 is a 1D buffer with extent == 4
    if (vec4.dimensions() != 1 || vec4.width() != 4) {
        throw std::runtime_error("Expected a 1D buffer of length 4");
    }

    // Create a 4x1 float matrix in OpenCV
    cv::Mat cv_vec(4, 1, CV_64F);

    // Copy values over
    for (int i = 0; i < 4; i++) {
        cv_vec.at<double>(i, 0) = vec4(i);
    }

    return cv_vec; // 4x1 column vector
}

vstab::Frame frameView(const cv::Mat& m) {
    if (m.dims != 2 || m.empty() || (m.type() != CV_8UC1 && m.type() != CV_8UC3 && m.type() != CV_8UC4))
        return {};
    using F = vstab::Format;
    return {m.data, m.cols, m.rows, m.step,
            m.channels() == 3   ? F::BGR24
            : m.channels() == 4 ? F::BGRA32
                                : F::Gray8};
}
cv::Mat warpBySimilarityTransform(const cv::Mat& src, const SimilarityTransform& t) {
    cv::Mat dst(src.size(), src.type());
    if (!vstab::warp(frameView(src), {dst.data, dst.step}, t))
        throw std::domain_error("Invalid warp");
    return dst;
}
