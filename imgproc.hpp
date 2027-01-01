#pragma once

#include "buffer.hpp"
#include "vstab.hpp"
#include <opencv2/opencv.hpp>

#include "constants.h"

// CPU kernels take zero-based planar host buffers with contiguous rows of
// samples (row padding allowed). Supply disjoint storage for all outputs.
bool SparseJacobian(
    Buffer<float>& grad_x,
    Buffer<float>& grad_y,
    Buffer<uint16_t>& local_max_x,
    Buffer<uint16_t>& local_max_y,
    Buffer<float>& output_x,
    Buffer<float>& output_y);

bool PyrDown(
    Buffer<uint8_t>& input,
    Buffer<uint8_t>& output);

bool GradXY(
    Buffer<uint8_t>& input,
    Buffer<float>& output_x,
    Buffer<float>& output_y);

// Returns floor(grad_x/tile_size) sized image with one (x,y) pair per tile,
// representing the maximum gradient magnitude position in pixels from image origin.
bool GradArgMax(
    Buffer<float>& grad_x,
    Buffer<float>& grad_y,
    int& tile_size,
    Buffer<uint16_t>& local_max_x,
    Buffer<uint16_t>& local_max_y);

bool ImageWarp(
    Buffer<uint8_t>& input,
    const SimilarityTransform& transform,
    Buffer<float>& output);

// Nonowning views: keep the original Mat storage alive; padded row strides supported.
Buffer<uint8_t> mat_to_buffer_u8(const cv::Mat &mat);
Buffer<uint8_t> bgr_mat_to_buffer_u8(const cv::Mat &mat);
cv::Mat buffer_to_mat(const Buffer<uint8_t> &buffer);
cv::Mat buffer_to_mat(const Buffer<float> &buffer);
cv::Mat vec4_to_mat(const Buffer<double> &vec4);

// Solve for parameter updates using sparse ICA:
// Sum( jac[i] * ( template[i] - Warped{keyframe[i]} ) )
bool SparseICA(
    Buffer<uint8_t>& input_template,
    Buffer<uint8_t>& input_keyframe,
    Buffer<uint16_t>& selected_pixels_x,
    Buffer<uint16_t>& selected_pixels_y,
    Buffer<float>& selected_jacobians_x,
    Buffer<float>& selected_jacobians_y,
    const SimilarityTransform& transform,
    Buffer<double>& output);

bool SparseWarpDiff(
    Buffer<uint8_t>& input_template,
    Buffer<uint8_t>& input_keyframe,
    Buffer<uint16_t>& local_max,
    const SimilarityTransform& transform,
    Buffer<uint16_t>& output);

cv::Mat warpBySimilarityTransform(const cv::Mat& src, const SimilarityTransform& transform);

vstab::Frame frameView(const cv::Mat&);
