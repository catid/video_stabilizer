#include "vstab_cuda.hpp"
#include <cooperative_groups.h>
#include "../path.hpp"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <climits>
#include <vector>

namespace vstab::gpu {
namespace {
using Tex = cudaTextureObject_t;
using Byte = unsigned char;
constexpr int W = 320, H = 180, N = W * H, Threads = 256, MaxLevels = 10;
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
struct Feature {
    int x, y;
    float value, grad, ja, jb;
};
struct Level {
    int w, h, tile, n;
    Byte* p[2];
    size_t pitch[2];
    Tex tex[2];
    Feature* pts;
};
struct Pyramid {
    Level l[MaxLevels];
    int count;
};
constexpr int Peaks = 5, Blocks = N / Threads;
static_assert(N % Threads == 0 && Blocks <= Threads);
struct State {
    int peaks[Peaks][Blocks];
    Motion seed, accum;
    Motion hist[16];
    int valid[16], seeded, changed[2], sequence;
};
__device__ Motion compose(Motion u, Motion v) {
    return {(1 + v.a) * (1 + u.a) - v.b * u.b - 1, (1 + v.a) * u.b + v.b * (1 + u.a),
            (1 + v.a) * u.x - v.b * u.y + v.x, v.b * u.x + (1 + v.a) * u.y + v.y};
}
__device__ bool invertible(Motion t) {
    double d = (1 + t.a) * (1 + t.a) + t.b * t.b;
    return isfinite(d) && d > 1e-12 && isfinite(t.x) && isfinite(t.y);
}
__device__ Motion inverse(Motion t) {
    double a = 1 + t.a, b = t.b, d = 1 / (a * a + b * b);
    return {a * d - 1, -b * d, (-a * t.x - b * t.y) * d, (b * t.x - a * t.y) * d};
}
__device__ double displacement2(Motion p, Motion q, int w, int h, int edge) {
    double a = p.a - q.a, b = p.b - q.b, tx = p.x - q.x, ty = p.y - q.y, m = 0;
    for (int k = 0; k < 4; ++k) {
        double x = (k & 1) ? w * .5 - edge : -w * .5, y = (k & 2) ? h * .5 - edge : -h * .5;
        double dx = tx + a * x - b * y, dy = ty + b * x + a * y;
        m = fmax(m, dx * dx + dy * dy);
    }
    return m;
}
__global__ void ingest(Image in, Image owned, Format format, const __grid_constant__ Level l,
                       State* state, int seq) {
    int idx = seq & 1;
    if (!threadIdx.x && !threadIdx.y && !blockIdx.x && !blockIdx.y) {
        state->changed[idx] = 0;
        state->sequence = seq;
    }
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= l.w || y >= l.h)
        return;
    auto* row = in.data + y * in.pitch;
    auto* dest = owned.data + y * owned.pitch;
    int gray;
    if (format == Format::NV12) {
        gray = row[x];
        dest[x] = gray;
        if (y < l.h / 2)
            owned.uv[y * owned.uvPitch + x] = in.uv[y * in.uvPitch + x];
    } else {
        int c = format == Format::BGR ? 3 : 4;
        auto* p = row + c * x;
        int r = p[c == 3 ? 2 : 0], b = p[c == 3 ? 0 : 2];
        gray = (3735 * b + 19235 * p[1] + 9798 * r + 16384) >> 15;
        reinterpret_cast<uchar4*>(dest)[x] = make_uchar4(p[0], p[1], p[2], c == 3 ? 255 : p[3]);
    }
    l.p[idx][y * l.pitch[idx] + x] = gray;
}
// Separable integer 1:4:6:4:1 with replicated edges. The vertical
// intermediate is <=4080 and the horizontal numerator is <=65280.
__global__ void down(const __grid_constant__ Level src, const __grid_constant__ Level dst, int idx,
                     State* s) {
    __shared__ int strip[16][35];
    int u = threadIdx.x, v = threadIdx.y;
    int x = blockIdx.x * 16 + u, y = blockIdx.y * 16 + v;
    bool changed = false;
    for (int k = u; k < 35; k += 16) {
        int col = min(max(int(blockIdx.x) * 32 + k - 2, 0), src.w - 1);
        auto get = [&](int j) {
            return int(src.p[idx][min(max(2 * y + j, 0), src.h - 1) * src.pitch[idx] + col]);
        };
        int a = get(-2), b = get(-1), c = get(0), d = get(1), e = get(2);
        int ref = src.p[idx][0];
        changed |= a != ref || b != ref || c != ref || d != ref || e != ref;
        strip[v][k] = a + e + 4 * (b + d) + 6 * c;
    }
    if (__syncthreads_or(changed) && !u && !v)
        atomicExch(&s->changed[idx], 1);
    if (x < dst.w && y < dst.h) {
        auto* t = strip[v] + 2 * u;
        dst.p[idx][dst.pitch[idx] * y + x] = (t[0] + t[4] + 4 * (t[1] + t[3]) + 6 * t[2]) >> 8;
    }
}
__device__ int at(Level l, int x, int y) {
    return l.p[1][min(max(0, y), l.h - 1) * l.pitch[1] + min(max(0, x), l.w - 1)];
}
__global__ void features(Level l) {
    // Eight warps each cache one tile with a one-pixel halo.
    __shared__ Byte pixels[8][22 * 22];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, k = blockIdx.x * 8 + warp;
    if (k >= l.n)
        return;
    int t = l.tile, w = l.w / t, X = (k % w) * t, Y = (k / w) * t;
    Byte* tile = pixels[warp];
    for (int i = lane; i < (t + 2) * (t + 2); i += 32)
        tile[i] = at(l, X + i % (t + 2) - 1, Y + i / (t + 2) - 1);
    __syncwarp();
    int u = 0, v = 0;
    for (int i = lane; i < t * t; i += 32) {
        int z = (i / t + 1) * (t + 2) + 1 + i % t;
        u = max(u, abs(tile[z - 1] - tile[z + 1]) * 512 + 511 - i);
        v = max(v, abs(tile[z - t - 2] - tile[z + t + 2]) * 512 + 511 - i);
    }
    for (int j = 16; j; j /= 2) {
        u = max(u, __shfl_down_sync(~0u, u, j));
        v = max(v, __shfl_down_sync(~0u, v, j));
    }
    if (!lane)
        for (int a = 0; a < 2; ++a) {
            int i = 511 - ((a ? v : u) & 511), x = X + i % t, y = Y + i / t,
                z = (i / t + 1) * (t + 2) + 1 + i % t;
            float d = a ? tile[z + t + 2] - tile[z - t - 2] : tile[z + 1] - tile[z - 1];
            float p = x - .5f * l.w, q = y - .5f * l.h;
            l.pts[a * l.n + k] = {
                x, y, float(tile[z]), d, d * (a ? q : p) / l.w, d * (a ? p : -q) / l.w};
        }
}
// The extra 64 columns preserve background texture when a foreground
// vehicle dominates the central 256 columns. Use a mixed-radix full grid.
// Isotropic sample spacing in level-2 pixels. Zero-pad the unused
// frequency-grid extent and reflect the filter halo at the image edge.
__device__ float spacing(int w, int h) { return fmaxf(float(w) / W, float(h) / H); }
__device__ int reflect(int x, int n) {
    if (n <= 1)
        return 0;
    if (n <= 26)
        x %= 2 * (n - 1);
    if (x < 0)
        x = -x;
    return x >= n ? 2 * n - 2 - x : x;
}
__device__ float bell(int x) {
    return x == 0 ? .25603834f : abs(x) == 1 ? .21061139f : abs(x) == 2 ? .11722289f : .04414655f;
}
__global__ void normalize(Tex tex, int w, int h, float2* out) {
    __shared__ float pix[36][36], low[36][30], hp[30][30];
    int x = blockIdx.x * 16, y = blockIdx.y * 16;
    int id = threadIdx.y * 16 + threadIdx.x;
    float scale = spacing(w, h);
    int nx = min(W, max(1, __float2int_rn(w / scale)));
    int ny = min(H, max(1, __float2int_rn(h / scale)));
    if (x >= nx || y >= ny) {
        if (y + int(threadIdx.y) < H)
            out[(y + threadIdx.y) * W + x + threadIdx.x] = make_float2(0, 0);
        return;
    }
    for (int i = id; i < 1296; i += 256) {
        int u = i % 36, v = i / 36;
        float a = (reflect(x + u - 10, nx) + .5f) * scale;
        float b = (reflect(y + v - 10, ny) + .5f) * scale;
        pix[v][u] = 255 * tex2D<float>(tex, a, b);
    }
    __syncthreads();
    for (int i = id; i < 1080; i += 256) {
        int u = i % 30, v = i / 30;
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 7; ++k)
            sum += pix[v][u + k] * bell(k - 3);
        low[v][u] = sum;
    }
    __syncthreads();
    for (int i = id; i < 900; i += 256) {
        int u = i % 30, v = i / 30;
        float sum = 0;
#pragma unroll
        for (int k = 0; k < 7; ++k)
            sum += low[v + k][u] * bell(k - 3);
        hp[v][u] = pix[v + 3][u + 3] - sum;
    }
    __syncthreads();
    // Each warp scans one 30-sample row. Reuse low for the 16 window
    // sums, then repeat down columns. Padded lanes join every shuffle.
    int lane = id & 31, warp = id >> 5;
    auto window = [=](float value) {
#pragma unroll
        for (int j = 1; j < 32; j *= 2) {
            float t = __shfl_up_sync(~0u, value, j);
            if (lane >= j)
                value += t;
        }
        float before = __shfl_up_sync(~0u, value, 15);
        return lane == 14 ? value : value - before;
    };
    for (int j = warp; j < 30; j += 8) {
        float p = lane < 30 ? hp[j][lane] : 0;
        float t = window(p * p);
        if (lane >= 14 && lane < 30)
            low[j][lane - 14] = t;
    }
    __syncthreads();
    for (int i = warp; i < 16; i += 8) {
        float ss = window(lane < 30 ? low[lane][i] : 0);
        int j = lane - 14;
        if (j >= 0 && j < 16 && y + j < H) {
            float r = x + i < nx && y + j < ny ? hp[j + 7][i + 7] : 0;
            out[(y + j) * W + x + i] = make_float2(15 * r * rsqrtf(225 + fmaxf(ss, 0)), 0);
        }
    }
}
__device__ float2 mul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
template <int L, int M, int F> __device__ void butterfly(float2* f, const float2* roots, int i) {
    int base = (i / (M * F)) * (M * F) + i % M;
    float2 v = f[base];
#pragma unroll
    for (int k = 1; k < F; ++k) {
        auto q = mul(f[base + k * M], roots[(k * i % (M * F)) * (L / (M * F))]);
        v.x += q.x;
        v.y += q.y;
    }
    __syncthreads();
    f[i] = v;
    __syncthreads();
}
template <int L, int Pass> __global__ void fft(const float2* in, float2* out, const float2* prev) {
    __shared__ float2 f[L], roots[L];
    int i = threadIdx.x;
    constexpr int R = L == 320 ? 4 : 3;
    int x = (((i % 5) * R + (i / 5) % R) * R + (i / (5 * R)) % R) * 4 + i / (5 * R * R);
    int k = blockIdx.x * L + x;
    float2 v = in[k];
    if constexpr (Pass == 2) {
        auto b = prev[k];
        b.y = -b.y;
        v = mul(v, b);
    }
    float2 root;
    __sincosf((Pass >= 2 ? 1 : -1) * 6.28318530717958f * i / L, &root.y, &root.x);
    roots[i] = root;
    f[i] = v;
    __syncthreads();
    butterfly<L, 1, 5>(f, roots, i);
    butterfly<L, 5, R>(f, roots, i);
    butterfly<L, 5 * R, R>(f, roots, i);
    butterfly<L, 5 * R * R, 4>(f, roots, i);
    auto a = f[i];
    if constexpr (Pass == 1) {
        float scale = rsqrtf(a.x * a.x + a.y * a.y + 1e-12f);
        a.x *= scale;
        a.y *= scale;
    }
    out[blockIdx.x + i * (N / L)] = a;
}
// Top five local maxima per block, then a merge of the sorted block lists.
// The radius-two test wraps at the FFT seams. Break plateaus by linear index.
__device__ int winner(float value, int* temp) {
    int rank = __float_as_int(value);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    auto maximum = [](int x) {
        for (int bit = 16; bit; bit >>= 1)
            x = max(x, __shfl_xor_sync(~0u, x, bit));
        return x;
    };
    int best = maximum(rank);
    if (!lane)
        temp[warp] = best;
    __syncthreads();
    best = maximum(lane < 8 ? temp[lane] : 0);
    __syncthreads();
    unsigned mask = __ballot_sync(~0u, rank == best);
    if (!lane)
        temp[warp] = mask ? 256 - (warp * 32 + __ffs(mask) - 1) : 0;
    __syncthreads();
    int id = 256 - maximum(lane < 8 ? temp[lane] : 0);
    __syncthreads();
    return id;
}
__global__ void localMaxima(const float2* corr, State* state) {
    int j = blockIdx.x * Threads + threadIdx.x;
    int x = j % W, y = j / W;
    float v = fmaxf(corr[j].x, 0.f);
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            int k = ((y + dy + H) % H) * W + (x + dx + W) % W;
            float u = corr[k].x;
            if (u > v || (u == v && k < j))
                v = 0;
        }
    __shared__ int temp[8];
    for (int k = 0; k < Peaks; ++k) {
        int id = winner(v, temp);
        if (threadIdx.x == id) {
            state->peaks[k][blockIdx.x] = v > 0 ? j : -1;
            v = 0;
        }
    }
}

__global__ void peak(const float2* corr, State* s, const __grid_constant__ Level l) {
    int seq = s->sequence;
    __shared__ int temp[8], pos[Peaks];
    __shared__ float2 shifts[8];
    __shared__ float scores[8], strength[8];
    __shared__ int errors[8][16];
    int i = threadIdx.x, idx = seq & 1, previous = (seq - 1) & 15;
    int rank = 0;
    for (int k = 0; k < Peaks; ++k) {
        int j = i < Blocks ? s->peaks[rank][i] : -1;
        int id = winner(j >= 0 ? corr[j].x : 0.f, temp);
        if (i == id) {
            pos[k] = j;
            ++rank;
        }
    }
    __syncthreads();
    int lane = i & 31, k = i >> 5;
    int p = k < Peaks ? pos[k] : -1;
    int x = max(p, 0) % W, y = max(p, 0) / W;
    int u = lane % 5 - 2, v = lane / 5 - 2;
    float z = lane < 25 ? corr[((y + v + H) % H) * W + (x + u + W) % W].x : 0.f;
    auto sum = [](float value) {
        for (int bit = 16; bit; bit >>= 1)
            value += __shfl_down_sync(~0u, value, bit);
        return value;
    };
    float mass = sum(z), dx = sum(u * z), dy = sum(v * z);
    float px = .25f * s->hist[previous].x, py = .25f * s->hist[previous].y;
    bool prior = s->valid[previous];
    if (!lane) {
        bool stable = mass > 1e-5f * N && fabsf(dx) <= 2.5f * mass && fabsf(dy) <= 2.5f * mass;
        strength[k] = p >= 0 && stable ? mass / N : 0;
        float m = k == Peaks ? 1.f : k == Peaks + 1 ? 2.f : .5f;
        shifts[k] = k < Peaks
                        ? make_float2(remainderf(x + (stable ? dx / mass : 0), W) * spacing(l.w, l.h),
                                      remainderf(y + (stable ? dy / mass : 0), H) * spacing(l.w, l.h))
                        : make_float2(m * px, m * py);
    }
    __syncthreads();
    // One warp evaluates 32 samples in each of the sixteen tiles.
    float2 d = shifts[k];
    bool usable = (k < Peaks ? p >= 0 : prior) && fabsf(d.x) <= .55f * l.w && fabsf(d.y) <= .55f * l.h;
    int sx = usable ? int(roundf(d.x)) : 0, sy = usable ? int(roundf(d.y)) : 0;
    int votes = 0, score = 0;
    for (int j = 0; j < 16; ++j) {
        int a = ((j % 4 * 8 + lane % 8) * 2 + 1) * l.w / 64;
        int b = ((j / 4 * 4 + lane / 8) * 2 + 1) * l.h / 32;
        bool inside = unsigned(a + sx) < unsigned(l.w) && unsigned(b + sy) < unsigned(l.h);
        int loss = 0;
        if (inside) {
            int f = l.p[1 - idx][b * l.pitch[1 - idx] + a];
            int g = l.p[idx][(b + sy) * l.pitch[idx] + a + sx];
            loss = min(16, abs(f - g));
        }
        int count = __popc(__ballot_sync(~0u, inside));
        int error = int(sum(loss));
        if (!lane)
            errors[k][j] = count >= 8 ? 32 * error / count + 1 : 0;
        if (!lane && count >= 8) {
            score += max(0, 256 - 32 * error / count);
            ++votes;
        }
    }
    __syncthreads();
    bool opposing = prior && px * px + py * py >= 1 && shifts[0].x * px + shifts[0].y * py < 0 &&
                    shifts[0].x * d.x + shifts[0].y * d.y < 0;
    bool follows = false;
    if (!lane) {
        float bonus = p >= 0 && pos[0] >= 0 ? .045f * corr[p].x / corr[pos[0]].x : 0;
        if (!k)
            bonus += .065f;
        if (prior) {
            float ax = d.x - px, ay = d.y - py, bx = ax - px, by = ay - py, cx = ax + d.x, cy = ay + d.y;
            float gap = fminf(ax * ax + ay * ay, fminf(bx * bx + by * by, cx * cx + cy * cy));
            bonus += .065f / (1 + .25f * gap);
            follows = gap <= 6.25f;
            if (!k && follows)
                bonus += .17f;
        }
        float agreement = float(score) / (256 * max(8, votes));
        if (k >= Peaks && agreement >= .45f)
            strength[k] = .5f * agreement;
        scores[k] = usable && strength[k] > .1f && agreement > 0 ? agreement + bonus : -1;
    }
    __syncthreads();
    if (!lane && k && scores[0] >= 0 && !opposing && fabsf(d.x - shifts[0].x) < 6 &&
        fabsf(d.y - shifts[0].y) < 6)
        scores[k] = -1;
    if (!lane && opposing && follows && scores[0] >= 0 && scores[k] >= 0) {
        int wins = 0;
        for (int j = 0; j < 16; ++j)
            wins += errors[k][j] && errors[k][j] < errors[0][j];
        if (wins > 8)
            scores[k] = fmaxf(scores[k], scores[0] + (wins - 8) / 16.f);
    }
    __syncthreads();
    if (!i) {
        int best = 0;
        for (int j = 1; j < 8; ++j)
            if (scores[j] > scores[best])
                best = j;
        s->seeded = scores[best] >= 0 && strength[best] > .1f;
        float sign = idx ? -1 : 1;
        s->seed = {0, 0, sign * shifts[best].x, sign * shifts[best].y};
    }
}
__device__ float residual(Feature f, Motion t, Level l) {
    float u = f.x - .5f * l.w, v = f.y - .5f * l.h;
    float x = f.x + .5f + float(t.a) * u - float(t.b) * v + float(t.x);
    float y = f.y + .5f + float(t.b) * u + float(t.a) * v + float(t.y);
    return f.value - 255 * tex2D<float>(l.tex[0], x, y);
}
__device__ float warpSum(float v) {
    for (int i = 16; i; i /= 2)
        v += __shfl_down_sync(~0u, v, i);
    return v;
}
// One cluster cooperates on a solve. Rank zero owns the shared state.
// Older targets execute the same reductions with one block.
constexpr int SolveBlocks = 4;
constexpr int WarpSlots = SolveBlocks * Threads / 32;
struct Workspace {
    int hist[512], cut[2], stop;
    float partial[10 * WarpSlots];
    double sums[10], h[4][4];
    Motion cur;
};
__device__ __forceinline__ Workspace* owner(Workspace* local) {
#if __CUDA_ARCH__ >= 900
    if (gridDim.x > 1)
        return cooperative_groups::this_cluster().map_shared_rank(local, 0);
#endif
    return local;
}
__device__ __forceinline__ void syncSolve() {
#if __CUDA_ARCH__ >= 900
    if (gridDim.x > 1) {
        cooperative_groups::this_cluster().sync();
        return;
    }
#endif
    __syncthreads();
}
__device__ void reduce(float* part, int k, float v) {
    v = warpSum(v);
    if (!(threadIdx.x % 32))
        part[k * WarpSlots + 8 * blockIdx.x + threadIdx.x / 32] = v;
}
// Stable slots for each warp. No scheduling-dependent floating atomics.
template <int N> __device__ __forceinline__ void collect(Workspace& w, int tid) {
    syncSolve();
    for (int k = tid / 32; k < N; k += gridDim.x * 8) {
        int lane = tid & 31;
        double sum = lane < 8 * gridDim.x ? w.partial[k * WarpSlots + lane] : 0;
        for (int j = 16; j; j /= 2)
            sum += __shfl_down_sync(~0u, sum, j);
        if (!lane)
            w.sums[k] = sum;
    }
    syncSolve();
}
__device__ double total(const Workspace& w, int k) { return w.sums[k]; }
__device__ __forceinline__ void refine(const Pyramid& pyr, State* state, int seq, Feature* selected,
                                       float fraction) {
    __shared__ Workspace local;
    // Keep up to three features per lane resident across all iterations.
    // Larger levels use the preallocated global overflow buffer.
    __shared__ Feature cache[3 * Threads];
    auto& shared = *owner(&local);
    auto* hist = shared.hist;
    auto* cut = shared.cut;
    auto* partial = shared.partial;
    auto& stop = shared.stop;
    auto& h = shared.h;
    auto& cur = shared.cur;
    int tid = blockIdx.x * Threads + threadIdx.x, idx = seq & 1, slot = seq & 15;
    int stride = gridDim.x * Threads;
    syncSolve();
    if (!tid) {
        state->valid[slot] = 0;
        state->hist[slot] = {};
        cur = state->seeded ? state->seed : Motion{};
    }
    syncSolve();
    if (!state->changed[0] || !state->changed[1])
        return;
    for (int level = state->seeded ? 2 : pyr.count - 1; level >= 0; --level) {
        Level l = pyr.l[level];
        Motion start = cur;
        double invWidth = 1. / l.w;
        if (tid < 256)
            hist[tid] = hist[tid + 256] = 0;
        int used = 0;
        syncSolve();
        auto slotFor = [&](int i, int k) -> Feature& {
            return k < 3 ? cache[k * Threads + threadIdx.x] : selected[i];
        };
        for (int i = tid, k = 0; i < 2 * l.n; i += stride, ++k) {
            Feature f = l.pts[i];
            int z = min(255, int(fabsf(residual(f, start, l))));
            // x <= 8191. Cache the residual bin in unused coordinate bits
            // until selection replaces it with the point's axis.
            f.x |= z << 16;
            slotFor(i, k) = f;
            int bin = 256 * (i >= l.n) + z;
#if __CUDA_ARCH__ >= 700
            unsigned peers = __match_any_sync(__activemask(), bin);
            if (int(threadIdx.x % 32) == __ffs(peers) - 1)
                atomicAdd(hist + bin, __popc(peers));
#else
            atomicAdd(hist + bin, 1);
#endif
        }
        syncSolve();
        if (tid < 64) {
            int axis = tid / 32, lane = tid % 32, count = 0;
            int* bins = hist + axis * 256 + lane * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                count += bins[j];
            int sum = count;
            for (int j = 1; j < 32; j *= 2) {
                int v = __shfl_up_sync(~0u, sum, j);
                if (lane >= j)
                    sum += v;
            }
            int target = int((level ? fraction : fraction * (86.f / 77.f)) * l.n);
            if (sum >= target && sum - count < target) {
                sum -= count;
                for (int i = 0; i < 8; ++i)
                    if ((sum += bins[i]) >= target) {
                        cut[axis] = lane * 8 + i;
                        break;
                    }
            }
        }
        syncSolve();
        float aa = 0, ab = 0, bb = 0, ax = 0, ay = 0, bx = 0, by = 0, xx = 0, yy = 0;
        for (int i = tid, k = 0; i < 2 * l.n; i += stride, ++k) {
            auto& dst = slotFor(i, k);
            Feature f = dst;
            int axis = i >= l.n;
            // Stable slots make floating-point reduction order independent
            // of warp scheduling. Rejected lanes keep a zero sentinel.
            if ((f.x >> 16) > cut[axis] || !f.grad) {
                dst = {};
                continue;
            }
            f.x &= 65535;
            ++used;
            float w = level ? 1024 / (1024 + f.grad * f.grad) : 4096 / (4096 + f.grad * f.grad);
            aa += w * f.ja * f.ja;
            ab += w * f.ja * f.jb;
            bb += w * f.jb * f.jb;
            float u = w * f.ja * f.grad, v = w * f.jb * f.grad, d = w * f.grad * f.grad;
            if (axis) {
                ay += u;
                by += v;
                yy += d;
            } else {
                ax += u;
                bx += v;
                xx += d;
            }
            f.grad *= w;
            f.ja *= w;
            f.jb *= w;
            if (axis)
                f.x |= 1 << 20;
            dst = f;
        }
        reduce(partial, 0, aa);
        reduce(partial, 1, ab);
        reduce(partial, 2, bb);
        reduce(partial, 3, ax);
        reduce(partial, 4, ay);
        reduce(partial, 5, bx);
        reduce(partial, 6, by);
        reduce(partial, 7, xx);
        reduce(partial, 8, yy);
        reduce(partial, 9, used);
        collect<10>(shared, tid);
        if (!tid) {
            // Invert [A B; B' C] by its 2x2 Schur complement. Check
            // the four elimination pivots in the original order.
            double a = shared.sums[0], b = shared.sums[1], c = shared.sums[2];
            double x = shared.sums[3], y = shared.sums[4], z = shared.sums[5], w = shared.sums[6];
            double det = a * c - b * b;
            double inv = det > 0 ? 1. / det : 0.;
            double m = c * inv, r = -b * inv, n = a * inv;
            double u = m * x + r * z, v = m * y + r * w, p = r * x + n * z, q = r * y + n * w;
            double f = shared.sums[7] - x * u - z * p, g = -x * v - z * q,
                   j = shared.sums[8] - y * v - w * q;
            double area = f * j - g * g;
            stop = shared.sums[9] < 16 || !(a > 1e-9 && det > a * 1e-9 && f > 1e-9 && area > f * 1e-9);
            double scale = area > 0 ? 1. / area : 0.;
            double F = j * scale, G = -g * scale, J = f * scale;
            double t = u * F + v * G, o = u * G + v * J, e = p * F + q * G, i = p * G + q * J;
            h[0][0] = m + t * u + o * v;
            h[0][1] = h[1][0] = r + t * p + o * q;
            h[1][1] = n + e * p + i * q;
            h[0][2] = h[2][0] = -t;
            h[0][3] = h[3][0] = -o;
            h[1][2] = h[2][1] = -e;
            h[1][3] = h[3][1] = -i;
            h[2][2] = F;
            h[2][3] = h[3][2] = G;
            h[3][3] = J;
        }
        syncSolve();
        if (stop)
            return;
        // Cache the common case in registers. Issue independent texture
        // requests before reducing any of their residuals.
        Feature f0 = tid < 2 * l.n ? cache[threadIdx.x] : Feature{};
        Feature f1 = tid + stride < 2 * l.n ? cache[threadIdx.x + Threads] : Feature{};
        Feature f2 = tid + 2 * stride < 2 * l.n ? cache[threadIdx.x + 2 * Threads] : Feature{};
        for (int it = 0; it < 96; ++it) {
            float a = 0, b = 0, x = 0, y = 0;
            Motion prev = cur;
            auto sample = [&](Feature f) {
                f.x &= 65535;
                return residual(f, prev, l);
            };
            auto add = [&](Feature f, float d) {
                a += f.ja * d;
                b += f.jb * d;
                if (f.x >> 20)
                    y += f.grad * d;
                else
                    x += f.grad * d;
            };
            float d0 = sample(f0), d1 = sample(f1), d2 = sample(f2);
            add(f0, d0);
            add(f1, d1);
            add(f2, d2);
            for (int i = tid + 3 * stride; i < 2 * l.n; i += stride) {
                Feature f = selected[i];
                if (f.grad)
                    add(f, sample(f));
            }
            reduce(partial, 0, a);
            reduce(partial, 1, b);
            reduce(partial, 2, x);
            reduce(partial, 3, y);
            syncSolve();
            // All four totals and the update live on the owner SM.
            if (blockIdx.x == 0) {
                if (tid < 128) {
                    int k = tid / 32, lane = tid & 31;
                    double sum = lane < 8 * gridDim.x ? local.partial[k * WarpSlots + lane] : 0;
                    for (int j = 16; j; j /= 2)
                        sum += __shfl_down_sync(~0u, sum, j);
                    if (!lane)
                        local.sums[k] = sum;
                }
                __syncthreads();
            }
            if (!tid) {
                auto dt = [&](int k) {
                    return h[k][0] * total(shared, 0) + h[k][1] * total(shared, 1) +
                           h[k][2] * total(shared, 2) + h[k][3] * total(shared, 3);
                };
                cur = compose({dt(0) * invWidth, dt(1) * invWidth, dt(2), dt(3)}, prev);
                stop = displacement2(cur, prev, l.w, l.h, 1) < .02 * .02;
            }
            syncSolve();
            if (stop)
                break;
        }
        syncSolve();
        if (!tid)
            stop = !stop || displacement2(cur, start, l.w, l.h, 1) > 100;
        syncSolve();
        if (stop)
            return;
        syncSolve();
        if (!tid && level) {
            auto finer = pyr.l[level - 1];
            double dx = .5 * finer.w - l.w, dy = .5 * finer.h - l.h;
            cur.x = 2 * cur.x + cur.a * dx - cur.b * dy;
            cur.y = 2 * cur.y + cur.b * dx + cur.a * dy;
        }
        syncSolve();
    }
    if (!tid) {
        auto t = idx ? inverse(cur) : cur;
        if (invertible(t)) {
            state->hist[slot] = t;
            state->valid[slot] = 1;
        }
    }
}

__global__ void solve(const __grid_constant__ Pyramid pyr, State* state, Feature* selected) {
    int seq = state->sequence;
    // Retry a rejected solve with more conservative trimming. Neither the
    // convergence test nor the per-level displacement bound is relaxed.
    for (int pass = 0; pass < 2; ++pass) {
        refine(pyr, state, seq, selected, pass ? .6f : .77f);
        syncSolve();
        if (state->valid[seq & 15])
            break;
    }
}

__device__ double median(double* v, int n) {
    for (int i = 1; i < n; ++i) {
        int k = i;
        double x = v[i];
        while (k && v[k - 1] > x) {
            v[k] = v[k - 1];
            --k;
        }
        v[k] = x;
    }
    return .5 * (v[(n - 1) / 2] + v[n / 2]);
}
// The interior lag window has a fixed 16 samples and center 5.
// Keep the ordered pair relaxation in registers across sweeps.
__device__ double interior(const double* data) {
    double a[16], b[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        b[i] = a[i] = data[i];
    for (int sweep = 0; sweep < 100; ++sweep) {
        double left = .5 * (b[0] + a[0]);
        bool same = true;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            double right = .5 * (b[i] + a[i]);
            double mid = .5 * (left + right), diff = right - left;
            double adjust = fabs(diff) > 4 ? copysign(2., diff) : 0.;
            same &= (mid - adjust == b[i - 1]);
            b[i - 1] = mid - adjust;
            left = mid + adjust;
        }
        if (same && left == b[15])
            break;
        b[15] = left;
    }
    return b[5];
}
__device__ double fit(double* a, double* b, int n, int center, double lambda, bool robust) {
    if (!robust) {
        for (int i = 0; i < n; ++i)
            b[i] = a[i];
        for (int k = 0; k < 100; ++k) {
            // A pair update is the midpoint plus/minus half lambda
            // only when the gap exceeds lambda. Carry the right endpoint.
            double left = .5 * (b[0] + a[0]);
            bool same = true;
            for (int i = 1; i < n; ++i) {
                double right = .5 * (b[i] + a[i]);
                double mid = .5 * (left + right), diff = right - left;
                double adjust = fabs(diff) > lambda ? copysign(.5 * lambda, diff) : 0.;
                same &= (mid - adjust == b[i - 1]);
                b[i - 1] = mid - adjust;
                left = mid + adjust;
            }
            if (same && left == b[n - 1])
                break;
            b[n - 1] = left;
        }
        return b[center];
    }
    if (n < 5)
        return a[center];
    int lag = n / 2;
    for (int i = 0; i < n - lag; ++i)
        b[i] = a[i + lag] - a[i];
    double slope = median(b, n - lag) / lag;
    for (int i = 0; i < n; ++i)
        b[i] = a[i] - slope * i;
    double z = median(b, n);
    for (int i = 0; i < n; ++i)
        b[i] = fabs(a[i] - z - slope * i);
    double mad = fmax(lambda, median(b, n)), m = 0, x = 0, xx = 0, y = 0, xy = 0;
    for (int i = 0; i < n; ++i) {
        double e = a[i] - z - slope * i, t = i - center, w = exp(-t * t / 18);
        double v = a[i] - fmin(1., fmax(0., (fabs(e) / mad - 3) * .5)) * e;
        m += w;
        x += w * t;
        xx += w * t * t;
        y += w * v;
        xy += w * v * t;
    }
    return (xx * y - x * xy) / (m * xx - x * x);
}
// One half-warp per component for the complete RobustLinear window.
// Both eight-lane halves get the same lagged differences.
template <int Size> __device__ double orderedMedian(double v, int lane) {
    constexpr unsigned mask = 0xffff;
#pragma unroll
    for (int width = 2; width <= Size; width *= 2) {
#pragma unroll
        for (int j = width / 2; j; j /= 2) {
            double other = __shfl_xor_sync(mask, v, j, Size);
            bool high = ((lane & j) != 0) != ((lane & width) != 0);
            v = high ? fmax(v, other) : fmin(v, other);
        }
    }
    return .5 * (__shfl_sync(mask, v, Size / 2 - 1, Size) + __shfl_sync(mask, v, Size / 2, Size));
}
__device__ double robustInterior(double a, int lane, double scale) {
    constexpr unsigned mask = 0xffff;
    double other = __shfl_xor_sync(mask, a, 8, 16);
    double slope = orderedMedian<8>(lane < 8 ? other - a : a - other, lane) / 8;
    double offset = orderedMedian<16>(a - slope * lane, lane);
    double error = a - offset - slope * lane;
    double mad = fmax(scale, orderedMedian<16>(fabs(error), lane));
    double t = lane - 5, w = exp(-t * t / 18);
    double v = a - fmin(1., fmax(0., (fabs(error) / mad - 3) * .5)) * error;
    auto sum = [](double d) {
#pragma unroll
        for (int i = 8; i; i /= 2)
            d += __shfl_down_sync(0xffff, d, i, 16);
        return d;
    };
    double m = sum(w), x = sum(w * t), xx = sum(w * t * t), y = sum(w * v), xy = sum(w * v * t);
    return (xx * y - x * xy) / (m * xx - x * x);
}
template <bool Robust>
__global__ void control(State* s, int index, int latest, int w, int h, bool nv, Result* output) {
    __shared__ double data[4][16], work[4][16], result[4];
    int k = threadIdx.x / 32, lane = threadIdx.x % 32, lo = index, hi = index;
    while (lo > max(0, index - 5) && s->valid[(lo - 1) & 15])
        --lo;
    while (hi < min(latest, index + 10) && s->valid[(hi + 1) & 15])
        ++hi;
    int n = hi - lo + 1;
    double lambda = Robust && k < 2 ? 8. / w : 4.;
    if (lane < n) {
        auto v = s->hist[(lo + lane) & 15];
        double a = k == 0 ? v.a : k == 1 ? v.b : k == 2 ? v.x : v.y;
        if (Robust && n == 16) {
            double fitValue = robustInterior(a, lane, lambda);
            if (!lane)
                result[k] = fitValue;
        } else
            data[k][lane] = a;
    }
    __syncwarp();
    if (!lane && !(Robust && n == 16)) {
        if (!Robust && n == 16)
            result[k] = interior(data[k]);
        else
            result[k] = fit(data[k], work[k], n, index - lo, lambda, Robust);
    }
    __syncthreads();
    if (threadIdx.x)
        return;
    Motion t = s->hist[index & 15], sm{result[0], result[1], result[2], result[3]};
    int valid = s->valid[index & 15] && invertible(sm);
    Motion pull{};
    if (valid) {
        pull = compose(compose(inverse(sm), s->accum), t);
        auto sample = [&](int offset) {
            auto m = s->hist[(index + offset) & 15];
            return path::Vec{m.x, m.y};
        };
        auto plan = path::plan(index - lo, min(5, hi - index), 32, sample, work[0]);
        pull.x += plan.blend * (plan.target.x - pull.x) - plan.bias.x;
        pull.y += plan.blend * (plan.target.y - pull.y) - plan.bias.y;
        if (!invertible(pull)) {
            valid = 0;
            pull = {};
        }
        double disp = sqrt(displacement2(pull, {}, w, h, 0));
        double decay = plan.recoil ? 1 : .9 - .2 * fmin(1., fmax(0., (disp - 48) / 16));
        for (int plane = 0; plane <= int(nv); ++plane)
            for (int j = 0; j < 4; ++j) {
                double inset = plane * .5, X = w - 1 - 2 * inset, Y = h - 1 - 2 * inset;
                double x = (j & 1) ? X - 32 : 32, y = (j & 2) ? Y - 32 : 32;
                double u = x + inset - .5 * w, v = y + inset - .5 * h;
                double dx = pull.a * u - pull.b * v + pull.x, dy = pull.b * u + pull.a * v + pull.y;
                if (dx * decay < -x)
                    decay = fmin(decay, -x / dx);
                if (dx * decay > X - x)
                    decay = fmin(decay, (X - x) / dx);
                if (dy * decay < -y)
                    decay = fmin(decay, -y / dy);
                if (dy * decay > Y - y)
                    decay = fmin(decay, (Y - y) / dy);
            }
        pull = {pull.a * decay, pull.b * decay, pull.x * decay, pull.y * decay};
        if (!invertible(pull) || !invertible(inverse(pull))) {
            valid = 0;
            pull = {};
        }
    }
    s->accum = pull;
    *output = {t, inverse(pull), index, valid};
}
__device__ Byte pixel(float v) { return Byte(min(255, int(255 * v + .5f))); }
template <int Channels> __global__ void render(Tex tex, Image dst, int w, int h, State* state) {
    constexpr int c = Channels == 2 ? 16 : 32;
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    // Compute each double-precision Q10 term once per row or column.
    __shared__ int2 column[16], row[16];
    if (!threadIdx.y) {
        auto m = state->accum;
        if constexpr (Channels == 2) {
            m.x = .5 * m.x + .25 * (m.a - m.b);
            m.y = .5 * m.y + .25 * (m.b + m.a);
        }
        double tx = m.x - .5 * w * m.a + .5 * h * m.b, ty = m.y - .5 * h * m.a - .5 * w * m.b;
        int j = threadIdx.x;
        column[j] = make_int2(__double2int_rn(1024 * (1 + m.a) * (x + c)),
                              __double2int_rn(1024 * m.b * (x + c)));
        row[j] = make_int2(__double2int_rn(1024 * (tx - m.b * (y + j + c))),
                           __double2int_rn(1024 * (ty + (1 + m.a) * (y + j + c))));
    }
    __syncthreads();
    if (x >= w - 2 * c || y >= h - 2 * c)
        return;
    auto top = column[threadIdx.x], left = row[threadIdx.y];
    int rx = top.x + left.x, ry = top.y + left.y;
    float u = ((rx + 16) >> 5) / 32.f + .5f, v = ((ry + 16) >> 5) / 32.f + .5f;
    auto* p = dst.data + y * dst.pitch + Channels * x;
    if constexpr (Channels == 1)
        p[0] = pixel(tex2D<float>(tex, u, v));
    else if constexpr (Channels == 2) {
        auto t = tex2D<float2>(tex, u, v);
        p[0] = pixel(t.x);
        p[1] = pixel(t.y);
    } else {
        auto t = tex2D<float4>(tex, u, v);
        p[0] = pixel(t.x);
        p[1] = pixel(t.y);
        p[2] = pixel(t.z);
        if constexpr (Channels == 4)
            p[3] = pixel(t.w);
    }
}
} // namespace

struct Pipeline::Impl {
    int w, h, received = 0, emitted = 0;
    bool draining = false, robust;
    Format format;
    cudaStream_t stream;
    size_t bytes = 0;
    std::vector<void*> allocated;
    std::vector<Tex> textures;
    Pyramid pyr{};
    State* state;
    Image ring[11]{};
    Tex raw[11]{}, chroma[11]{};
    float2 *freq[2], *a, *b;
    Feature* selected;
    cudaGraphExec_t graph[2]{};
    int blocks = 1;
    ~Impl() {
        for (auto g : graph)
            if (g)
                cudaGraphExecDestroy(g);
        for (auto t : textures)
            cudaDestroyTextureObject(t);
        for (auto p : allocated)
            cudaFree(p);
    }
    template <class T> T* buffer(size_t count) {
        T* p;
        check(cudaMalloc(&p, sizeof(T) * count));
        allocated.push_back(p);
        bytes += sizeof(T) * count;
        return p;
    }
    template <class T> Tex image(int width, int height, Byte*& p, size_t& pitch) {
        check(cudaMallocPitch(&p, &pitch, width * sizeof(T), height));
        allocated.push_back(p);
        bytes += height * pitch;
        cudaResourceDesc r{};
        r.resType = cudaResourceTypePitch2D;
        r.res.pitch2D.devPtr = p;
        r.res.pitch2D.desc = cudaCreateChannelDesc<T>();
        r.res.pitch2D.width = width;
        r.res.pitch2D.height = height;
        r.res.pitch2D.pitchInBytes = pitch;
        cudaTextureDesc d{};
        d.addressMode[0] = d.addressMode[1] = cudaAddressModeClamp;
        d.filterMode = cudaFilterModeLinear;
        d.readMode = cudaReadModeNormalizedFloat;
        Tex tex;
        check(cudaCreateTextureObject(&tex, &r, &d, nullptr));
        textures.push_back(tex);
        return tex;
    }
    void init() {
        allocated.reserve(80);
        textures.reserve(48);
        state = buffer<State>(1);
        check(cudaMemsetAsync(state, 0, sizeof(State), stream));
        int maxN = 0;
        for (int x = w, y = h; x >= 32 && y >= 20; x /= 2, y /= 2) {
            auto& l = pyr.l[pyr.count++];
            l.w = x;
            l.h = y;
            l.tile = 2;
            for (int t = 4; t <= 20 && x / t >= 16 && y / t >= 7 && (x / t) * (y / t) >= 1000; t += 2)
                l.tile = t;
            l.n = (x / l.tile) * (y / l.tile);
            maxN = std::max(maxN, l.n);
            l.pts = buffer<Feature>(2 * l.n);
            for (int i = 0; i < 2; ++i)
                l.tex[i] = image<Byte>(x, y, l.p[i], l.pitch[i]);
        }
        selected = buffer<Feature>(2 * maxN);
        for (int i = 0; i < 11; ++i) {
            auto& r = ring[i];
            if (format == Format::NV12) {
                raw[i] = image<Byte>(w, h, r.data, r.pitch);
                chroma[i] = image<uchar2>(w / 2, h / 2, r.uv, r.uvPitch);
            } else
                raw[i] = image<uchar4>(w, h, r.data, r.pitch);
        }
        a = buffer<float2>(N);
        b = buffer<float2>(N);
        for (auto& p : freq)
            p = buffer<float2>(N);
        setupGraphs();
    }
    static dim3 grid(int x, int y) { return dim3((x + 15) / 16, (y + 15) / 16); }
    void validate(Image img, int width) {
        int c = format == Format::NV12 ? 1 : format == Format::BGR ? 3 : 4;
        size_t rows = h - (w - width);
        if (!img.data || img.pitch < size_t(c * width) || img.pitch > PTRDIFF_MAX / rows ||
            (format == Format::NV12 &&
             (!img.uv || img.uvPitch < size_t(width) || img.uvPitch > PTRDIFF_MAX / (rows / 2))))
            throw std::invalid_argument("Invalid device frame");
    }
    void mark(const Events* events, int i) {
        if (events)
            check(cudaEventRecord(events->stamp[i], stream));
    }
    void launchSolve(cudaStream_t queue) {
#if CUDART_VERSION >= 12000
        if (blocks > 1) {
            cudaLaunchConfig_t config{};
            config.gridDim = dim3(blocks);
            config.blockDim = dim3(Threads);
            config.stream = queue;
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeClusterDimension;
            attr.val.clusterDim.x = blocks;
            attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
            config.attrs = &attr;
            config.numAttrs = 1;
            check(cudaLaunchKernelEx(&config, solve, pyr, state, selected));
            return;
        }
#endif
        solve<<<1, Threads, 0, queue>>>(pyr, state, selected);
    }
    void setupGraphs() {
#if CUDART_VERSION >= 12000
        cudaFuncAttributes fn{};
        check(cudaFuncGetAttributes(&fn, solve));
        if (fn.binaryVersion >= 90 && fn.ptxVersion >= 90) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(SolveBlocks);
            cfg.blockDim = dim3(Threads);
            int limit = 0;
            check(cudaOccupancyMaxPotentialClusterSize(&limit, solve, &cfg));
            blocks = limit >= SolveBlocks ? SolveBlocks : 1;
        }
#endif
        // Capture only work whose pointers are stable for this parity.
        // Ingest publishes the changing frame number. Emit and ingest
        // stay outside so the caller can rotate all external buffers.
        cudaStream_t queue;
        check(cudaStreamCreateWithFlags(&queue, cudaStreamNonBlocking));
        cudaGraph_t g = nullptr;
        bool capturing = false;
        try {
            for (int idx : {0, 1}) {
                check(cudaStreamBeginCapture(queue, cudaStreamCaptureModeThreadLocal));
                capturing = true;
                process(idx, true, nullptr, queue);
                auto status = cudaStreamEndCapture(queue, &g);
                capturing = false;
                check(status);
                check(cudaGraphInstantiate(&graph[idx], g, nullptr, nullptr, 0));
                check(cudaGraphDestroy(g));
                g = nullptr;
            }
        } catch (...) {
            if (capturing)
                cudaStreamEndCapture(queue, &g);
            if (g)
                cudaGraphDestroy(g);
            cudaStreamDestroy(queue);
            throw;
        }
        check(cudaStreamDestroy(queue));
    }
    void align(Image src, const Events* events) {
        mark(events, 0);
        int idx = received & 1;
        ingest<<<grid(w, h), dim3(16, 16), 0, stream>>>(src, ring[received % 11], format, pyr.l[0],
                                                        state, received);
        check(cudaGetLastError());
        if (!received || events)
            process(idx, received != 0, events, stream);
        else
            check(cudaGraphLaunch(graph[idx], stream));
        ++received;
    }
    void process(int idx, bool pair, const Events* events, cudaStream_t stream) {
        for (int i = 0; i < pyr.count; ++i) {
            auto l = pyr.l[i];
            if (i)
                down<<<grid(l.w, l.h), dim3(16, 16), 0, stream>>>(pyr.l[i - 1], l, idx, state);
            if (idx)
                features<<<(l.n + 7) / 8, Threads, 0, stream>>>(l);
        }
        mark(events, 1);
        auto l = pyr.l[2];
        normalize<<<grid(W, H), dim3(16, 16), 0, stream>>>(l.tex[idx], l.w, l.h, a);
        fft<W, 0><<<H, W, 0, stream>>>(a, b, nullptr);
        fft<H, 1><<<W, H, 0, stream>>>(b, freq[idx], nullptr);
        if (pair) {
            fft<W, 2><<<H, W, 0, stream>>>(freq[idx], b, freq[1 - idx]);
            fft<H, 3><<<W, H, 0, stream>>>(b, a, nullptr);
            localMaxima<<<Blocks, Threads, 0, stream>>>(a, state);
            peak<<<1, Threads, 0, stream>>>(a, state, l);
            mark(events, 2);
            launchSolve(stream);
        }
        check(cudaGetLastError());
        mark(events, 3);
    }
    bool emit(Image dst, Result* result, const Events* events = nullptr) {
        bool nv = format == Format::NV12;
        if (robust)
            control<true><<<1, 128, 0, stream>>>(state, emitted, received - 1, w, h, nv, result);
        else
            control<false><<<1, 128, 0, stream>>>(state, emitted, received - 1, w, h, nv, result);
        mark(events, 4);
        int i = emitted % 11;
        auto g = grid(w - 64, h - 64);
        dim3 block(16, 16);
        if (nv) {
            render<1><<<g, block, 0, stream>>>(raw[i], dst, w, h, state);
            render<2><<<grid((w - 64) / 2, (h - 64) / 2), block, 0, stream>>>(
                chroma[i], {dst.uv, dst.uvPitch}, w / 2, h / 2, state);
        } else if (format == Format::RGBA)
            render<4><<<g, block, 0, stream>>>(raw[i], dst, w, h, state);
        else
            render<3><<<g, block, 0, stream>>>(raw[i], dst, w, h, state);
        check(cudaGetLastError());
        mark(events, 5);
        ++emitted;
        return true;
    }
};
Pipeline::Pipeline(int w, int h, Format f, bool robust, cudaStream_t stream) : impl(new Impl) {
    if (w < 256 || h < 128 || w > 8192 || h > 8192 || ((w | h) & 1) ||
        (f != Format::BGR && f != Format::RGBA && f != Format::NV12))
        throw std::invalid_argument("Unsupported device frame");
    impl->w = w;
    impl->h = h;
    impl->format = f;
    impl->robust = robust;
    impl->stream = stream;
    impl->init();
}
Pipeline::~Pipeline() = default;
bool Pipeline::push(Image input, Image output, Result* result, const Events* events) {
    if (impl->draining)
        throw std::logic_error("Input after flush");
    if (impl->received >= INT_MAX - 10)
        throw std::overflow_error("Device stream too long");
    impl->validate(input, impl->w);
    impl->validate(output, impl->w - 64);
    if (!result)
        throw std::invalid_argument("Missing device result");
    impl->align(input, events);
    return impl->received > 10 && impl->emit(output, result, events);
}
bool Pipeline::flush(Image output, Result* result) {
    impl->validate(output, impl->w - 64);
    if (!result)
        throw std::invalid_argument("Missing device result");
    impl->draining = true;
    return impl->received > impl->emitted && impl->emit(output, result);
}
size_t Pipeline::storageBytes() const { return impl->bytes; }
} // namespace vstab::gpu
