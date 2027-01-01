// Exact CPU shortcut for small BGR similarities. The caller uses warpAffine
// for other images, large rotations or scales, and ambiguous rounding.
#pragma once
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <vector>

namespace runwarp {
// OpenCV's CPU linear warp rounds x and row terms to 1/1024 separately,
// then rounds their sum to 1/32. Reject half-integers where FMA can change
// the result. Even 8192*1024 is small enough for a 1e-6 margin here.
inline bool ambiguous(double x) {
    return std::abs(x - std::floor(x) - .5) < 1e-6;
}

// After subtracting the identity, each x-dependent shift is monotone.
// at[k] is the first column where its magnitude exceeds k/1024 pixels.
// Only every 32nd crossing changes the interpolation weights for a row.
struct Crossings {
    std::vector<int> at;
    int sign;
    bool init(int width, double slope, int identity) {
        sign = slope >= identity ? 1 : -1;
        at.reserve(34 + int(1024 * width * std::abs(slope - identity)));
        for (int x = 1; x < width; ++x) {
            double value = slope * x * 1024;
            if (ambiguous(value)) return false;
            int count = sign * (cvRound(value) - identity * x * 1024);
            if (count < int(at.size()) || count > int(at.size()) + 3) return false;
            at.resize(count, x);
        }
        at.resize(at.size() + 32, width);
        return true;
    }
    int first(int offset) const { return sign > 0 ? 31 - (offset & 31) : offset & 31; }
};

inline void blend(const uchar* top, const uchar* bottom, uchar* dst, int count, int fx, int fy) {
    int tl = (32-fx)*(32-fy), tr = fx*(32-fy), bl = (32-fx)*fy, br = fx*fy;
    for (int i = 0; i < count; ++i)
        dst[i] = (top[i]*tl + top[i+3]*tr + bottom[i]*bl + bottom[i+3]*br + 512) >> 10;
}

inline bool run(const cv::Mat& src, cv::Mat& dst, const cv::Matx23d& forward) {
    constexpr int pad = 32;
    const int w = src.cols, h = src.rows;
    if (src.empty() || src.dims != 2 || src.type() != CV_8UC3 ||
        w < 160 || h < 64 || w > 8192 || h > 8192 || cv::INTER_BITS != 5 ||
        cv::ipp::useIPP() || std::fegetround() != FE_TONEAREST) return false;

    cv::Matx23d m;
    cv::invertAffineTransform(forward, m);
    const double da = std::abs(m(0,0) - 1), db = std::abs(m(1,0));
    if (!(m(0,0) == m(1,1) && m(0,1) == -m(1,0) && da + db <= .0025 &&
          da*w + db*h + std::abs(m(0,2)) <= pad-2 &&
          da*h + db*w + std::abs(m(1,2)) <= pad-2)) return false;

    Crossings dx, dy;
    if (!dx.init(w, m(0,0), 1) || !dy.init(w, m(1,0), 0)) return false;
    cv::Mat img, result(h, w, src.type());
    cv::copyMakeBorder(src, img, pad, pad, pad, pad, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED);
    for (int y = 0; y < h; ++y) {
        double ax = (m(0,1)*y + m(0,2))*1024, ay = (m(1,1)*y + m(1,2))*1024;
        if (ambiguous(ax) || ambiguous(ay)) return false;
        int sx = cvRound(ax) + 16 + pad*1024, sy = cvRound(ay) + 16 + pad*1024;
        int i = dx.first(sx), j = dy.first(sy);
        int qx = sx >> 5, qy = sy >> 5;
        uchar* out = result.ptr(y);
        for (int x = 0; x < w;) {
            if (i >= int(dx.at.size()) || j >= int(dy.at.size())) return false;
            int end = std::min(dx.at[i], dy.at[j]);
            int u = x + (qx >> 5), v = qy >> 5;
            if (end <= x || u < 0 || u+end-x >= img.cols || v < 0 || v+1 >= img.rows) return false;
            const uchar* in = img.ptr(v) + 3*u;
            blend(in, in+img.step, out+3*x, 3*(end-x), qx&31, qy&31);
            if (end == dx.at[i]) { i += 32; qx += dx.sign; }
            if (end == dy.at[j]) { j += 32; qy += dy.sign; }
            x = end;
        }
    }
    dst = result;
    return true;
}
} // namespace runwarp
