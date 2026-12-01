// The sums of the bins of the precessing likelihood for a batch of many rows on the GPU, as the reference design's
// acct_kernel and acct_sums_kernel make them: a block is 32 rows, one detector and one interval of the calibration spline,
// and each of its 8 warps one part of the harmonics (z; G_0; G_1 in three parts; G_2 in two; G_3), a lane a row.
//   - the constants of a bin have one address for the 32 rows (one request of the warp);
//   - the ratios u of a chunk of edges go from [row, mode, edge] to shared memory [mode, edge, row] first, and the loads of
//     the next chunk are in flight during the sums of this one;
//   - the constants are those of the two edge values of a bin (no mid value and slope), so that a product of two modes at
//     one edge serves the bin below and the bin above it;
//   - a harmonic of G has 7 moments, of the Chebyshev polynomials T_0..T_6 of the place t = phi_1 - phi_0 of the bin in
//     its interval, which give the 4 moments of phi_m and the 10 of phi_m phi_m' at the end (phi_m and phi_m phi_m' are
//     polynomials of degree 3 and 6 of t).
// The moments go to M (row, detector, interval, N_MOMENTS), and acct_sums makes the sums of each (row, detector) from
// them as precessing_sum does. The values differ from those of precessing_acc by rounding (other orders of the sums).
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "likelihood/precessing.h"

namespace gwsl {

constexpr int ACCT_EDGES = 16, ACCT_BINS = ACCT_EDGES - 1;     // the edges and bins of a chunk
constexpr int ACCT_PITCH = 33;                                 // the row pitch of the edges in shared memory (odd)
constexpr int ACCT_WARPS = 8, ACCT_THREADS = 32 * ACCT_WARPS;
constexpr int ACCT_RECORD = 96;                                // floats of the constants of a (detector, bin)
constexpr int ACCT_FIELDS = ACCT_RECORD / 4 + 3;               // and their float4: the record, phi, T_0..T_6
constexpr int ACCT_COPIES = (ACCT_FIELDS * ACCT_BINS + ACCT_THREADS - 1) / ACCT_THREADS;
constexpr int ACCT_ROW_PAIRS = (16 + ACCT_WARPS - 1) / ACCT_WARPS;
constexpr int ACCT_MOMENTS = N_MOMENTS + 1;                    // the row pitch of the moments in shared memory (odd)
constexpr int ACCT_PARTS = 43;                                 // the row pitch of the parts of a harmonic (3 x 14)
constexpr size_t ACCT_SHARED = sizeof(float2) * 5 * ACCT_EDGES * ACCT_PITCH + sizeof(float4) * ACCT_FIELDS * ACCT_BINS;

// phi_m (4) and phi_m phi_m' (10, m <= m') in T_0..T_6 of t = phi_1 - phi_0, for phi = (a, b, (a^3 - a) / 6,
// (b^3 - b) / 6) with a = (1 - t) / 2, b = (1 + t) / 2 (exact)
GWSL_HD constexpr double cheb1(int m, int p) {
    constexpr double c[N_PHI][4] = {{0.5, -0.5, 0, 0},
                                    {0.5, 0.5, 0, 0},
                                    {-0.03125, 0.005208333333333333, 0.03125, -0.005208333333333333},
                                    {-0.03125, -0.005208333333333333, 0.03125, 0.005208333333333333}};
    return c[m][p];
}
GWSL_HD constexpr double cheb2(int q, int p) {
    constexpr double c[N_PHI_PAIRS][7] = {
        {0.375, -0.5, 0.125, 0, 0, 0, 0},
        {0.125, 0, -0.125, 0, 0, 0, 0},
        {-0.016927083333333332, 0.010416666666666666, 0.015625, -0.010416666666666666, 0.0013020833333333333, 0, 0},
        {-0.014322916666666668, 0.0052083333333333339, 0.015625, -0.0052083333333333339, -0.0013020833333333333, 0, 0},
        {0.375, 0.5, 0.125, 0, 0, 0, 0},
        {-0.014322916666666668, -0.0052083333333333339, 0.015625, 0.0052083333333333339, -0.0013020833333333333, 0, 0},
        {-0.016927083333333332, -0.010416666666666666, 0.015625, 0.010416666666666666, 0.0013020833333333333, 0, 0},
        {0.001491970486111111, -0.00032552083333333304, -0.0019666883680555555, 0.00048828125000000011,
         0.00046115451388888888, -0.00016276041666666666, 1.3563368055555555e-05},
        {0.0014377170138888894, 0, -0.0019395616319444436, 0, 0.00051540798611111134, 0, -1.3563368055555555e-05},
        {0.001491970486111111, 0.00032552083333333304, -0.0019666883680555555, -0.00048828125000000011,
         0.00046115451388888888, 0.00016276041666666666, 1.3563368055555555e-05}};
    return c[q][p];
}

// The ten pairs of two modes (k < l) of G, as the reference design lists them; pair 0 is the pair with m' = 2
GWSL_HD constexpr int pair_k(int p) {
    constexpr int pk[10] = {1, 0, 0, 0, 0, 1, 1, 2, 2, 3};
    return pk[p];
}
GWSL_HD constexpr int pair_l(int p) {
    constexpr int pl[10] = {2, 1, 2, 3, 4, 3, 4, 3, 4, 4};
    return pl[p];
}
// The pairs of warp ty (2..7; -1: none): G_1 in warps 2, 3, 4; G_2 in 5, 6; G_3 in 7
GWSL_HD constexpr int acct_pair(int ty, int i) {
    constexpr int p8[8][2] = {{-1, -1}, {-1, -1}, {1, 2}, {5, 7}, {9, -1}, {3, 6}, {8, -1}, {4, -1}};
    return p8[ty][i];
}
GWSL_HD constexpr bool acct_need(int ty, int k) {
    for (int i = 0; i < 2; ++i)
        if (acct_pair(ty, i) >= 0 && (pair_k(acct_pair(ty, i)) == k || pair_l(acct_pair(ty, i)) == k)) return true;
    return false;
}

// The constants of the device: (n_detectors, ACCT_FIELDS, n_bins) float4, and the intervals of each detector from the
// longest; null where phi is not the spline basis that cheb1 assumes (precessing_acc then makes the sums)
struct AcctTables {
    const float4* constants;
    const int* order;           // (n_detectors, n_nodes - 1)
    int longest;                // the bins of the longest interval
    // the nonzero coefficients of K1 and KK, in the dense order: of node j (or pair q) term i at [i * n + j] (or
    // [i * n_pairs + q]), with its value (as the bits of a float) and the moment it multiplies (without the harmonic)
    const int2* k1;
    const int* k1_n;
    const int2* kq;
    const int* kq_n;
};

// The lists of the nonzero coefficients of K1 and KK (host copies) for acct_sums
inline void acct_lists(const PrecessingTables& t, const float* k1, const float* kk, std::vector<int2>& k1_list,
                       std::vector<int>& k1_n, std::vector<int2>& kq_list, std::vector<int>& kq_n) {
    const int n = t.n_nodes, n_int = n - 1, np = n * (n + 1) / 2;
    auto bits = [](float x) {
        int i;
        memcpy(&i, &x, sizeof(i));
        return i;
    };
    k1_n.assign(n, 0);
    kq_n.assign(np, 0);
    std::vector<std::vector<int2>> a(n), b(np);
    for (int j = 0; j < n; ++j)
        for (int iv = 0; iv < n_int; ++iv)
            for (int m = 0; m < N_PHI; ++m) {
                const float v = k1[(iv * N_PHI + m) * n + j];
                if (v != 0.0f) a[j].push_back(int2{bits(v), iv * N_MOMENTS + m * N_HARMONICS});
            }
    for (int q = 0; q < np; ++q)
        for (int iv = 0; iv < n_int; ++iv)
            for (int p = 0; p < N_PHI_PAIRS; ++p) {
                const float v = kk[(iv * N_PHI_PAIRS + p) * np + q];
                if (v != 0.0f) b[q].push_back(int2{bits(v), iv * N_MOMENTS + N_PHI * N_HARMONICS + p * 7});
            }
    int most = 0, most_q = 0;
    for (int j = 0; j < n; ++j) most = std::max(most, (int)a[j].size());
    for (int q = 0; q < np; ++q) most_q = std::max(most_q, (int)b[q].size());
    k1_list.assign((size_t)std::max(most, 1) * n, int2{0, 0});
    kq_list.assign((size_t)std::max(most_q, 1) * np, int2{0, 0});
    for (int j = 0; j < n; ++j) {
        k1_n[j] = (int)a[j].size();
        for (size_t i = 0; i < a[j].size(); ++i) k1_list[i * n + j] = a[j][i];
    }
    for (int q = 0; q < np; ++q) {
        kq_n[q] = (int)b[q].size();
        for (size_t i = 0; i < b[q].size(); ++i) kq_list[i * np + q] = b[q][i];
    }
}

// The constants on the host from the tables of the fiducial (host copies; see PrecessingTables). Returns the largest
// difference of phi from the polynomials of cheb1 (they are used only if it is small).
inline double acct_constants(const PrecessingTables& t, const float* widths, const float* a0, const float* a1,
                             const float* b0, const float* b1, const float* b2, const float* phi, const float* range,
                             std::vector<float>& out, std::vector<int>& order, int* longest) {
    const int D = t.n_detectors, NB = t.n_bins, M = 5, n_int = t.n_nodes - 1;
    out.assign((size_t)D * ACCT_FIELDS * 4 * NB, 0.0f);
    double worst = 0.0;
    auto c2 = [](const float* p, size_t o) { return float2{p[2 * o], p[2 * o + 1]}; };
    for (int d = 0; d < D; ++d)
        for (int b = 0; b < NB; ++b) {
            float rv[ACCT_RECORD] = {};
            auto at = [&](int k, int l) { return (((size_t)d * M + k) * M + l) * NB + b; };
            const float* bb[3] = {b0, b1, b2};
            for (int k = 0; k < M; ++k) {
                const size_t o = ((size_t)d * M + k) * NB + b;
                rv[4 * k] = c2(a0, o).x;
                rv[4 * k + 1] = c2(a0, o).y;
                rv[4 * k + 2] = c2(a1, o).x;
                rv[4 * k + 3] = c2(a1, o).y;
                rv[20 + 3 * k] = c2(b0, at(k, k)).x;
                rv[20 + 3 * k + 1] = (float)(2.0 * c2(b1, at(k, k)).x);
                rv[20 + 3 * k + 2] = c2(b2, at(k, k)).x;
            }
            rv[35] = (float)(1.0 / (double)widths[b]);
            for (int i = 0; i < 10; ++i)
                for (int j = 0; j < 3; ++j) {
                    const float2 x = c2(bb[j], at(pair_k(i), pair_l(i))), y = c2(bb[j], at(pair_l(i), pair_k(i)));
                    rv[36 + 6 * i + 2 * j] = i == 0 ? (float)((double)x.x + (double)y.x) : (float)(2.0 * x.x);
                    rv[36 + 6 * i + 2 * j + 1] = i == 0 ? (float)((double)x.y - (double)y.y) : (float)(2.0 * x.y);
                }
            // the record for the two edge values of the bin: with the mid value (lo + hi) / 2 and the slope (hi - lo) w,
            // w = 1 / width, a pair (A0, A1) of z becomes (A0 / 2 - w A1, A0 / 2 + w A1); a triple (c0, c1, c2) of G
            // (c0 / 4 - w c1 + w^2 c2, c0 / 4 - w^2 c2, c0 / 4 + w c1 + w^2 c2) for (lo lo, lo hi + hi lo, hi hi), and a
            // triple (d0, d1, d2) of a pair (k, k) (d0 / 4 - w d1 / 2 + w^2 d2, d0 / 2 - 2 w^2 d2, d0 / 4 + w d1 / 2 + w^2 d2)
            // for (|lo|^2, Re(conj(lo) hi), |hi|^2)
            float lh[ACCT_RECORD] = {};
            const double w = 1.0 / (double)widths[b], w2 = w * w;
            for (int k = 0; k < M; ++k) {
                for (int c = 0; c < 2; ++c) {
                    lh[4 * k + c] = (float)(0.5 * rv[4 * k + c] - w * rv[4 * k + 2 + c]);
                    lh[4 * k + 2 + c] = (float)(0.5 * rv[4 * k + c] + w * rv[4 * k + 2 + c]);
                }
                const double e0 = rv[20 + 3 * k], e1 = rv[20 + 3 * k + 1], e2 = rv[20 + 3 * k + 2];
                lh[20 + 3 * k] = (float)(0.25 * e0 - 0.5 * w * e1 + w2 * e2);
                lh[20 + 3 * k + 1] = (float)(0.5 * e0 - 2.0 * w2 * e2);
                lh[20 + 3 * k + 2] = (float)(0.25 * e0 + 0.5 * w * e1 + w2 * e2);
            }
            for (int i = 0; i < 10; ++i)
                for (int c = 0; c < 2; ++c) {
                    const double e0 = rv[36 + 6 * i + c], e1 = rv[36 + 6 * i + 2 + c], e2 = rv[36 + 6 * i + 4 + c];
                    lh[36 + 6 * i + c] = (float)(0.25 * e0 - w * e1 + w2 * e2);
                    lh[36 + 6 * i + 2 + c] = (float)(0.25 * e0 - w2 * e2);
                    lh[36 + 6 * i + 4 + c] = (float)(0.25 * e0 + w * e1 + w2 * e2);
                }
            // then phi of the bin and T_0..T_6 of its place
            float tail[12] = {};
            const float* f = phi + ((size_t)d * NB + b) * N_PHI;
            const double tt = (double)f[1] - (double)f[0];
            double T[7] = {1.0, tt};
            for (int p = 2; p < 7; ++p) T[p] = 2.0 * tt * T[p - 1] - T[p - 2];
            for (int p = 0; p < 7; ++p) tail[4 + p] = (float)T[p];
            for (int m = 0; m < N_PHI; ++m) {
                tail[m] = f[m];
                double v = 0.0;
                for (int p = 0; p < 4; ++p) v += cheb1(m, p) * T[p];
                worst = fmax(worst, fabs(v - (double)f[m]));
            }
            for (int i = 0; i < ACCT_FIELDS * 4; ++i)
                out[(((size_t)d * ACCT_FIELDS + i / 4) * NB + b) * 4 + i % 4] = i < ACCT_RECORD ? lh[i] : tail[i - ACCT_RECORD];
        }
    order.assign((size_t)D * n_int, 0);
    *longest = 0;
    for (int d = 0; d < D; ++d) {
        const float* rg = range + (size_t)d * t.n_nodes;
        std::vector<int> o(n_int);
        for (int i = 0; i < n_int; ++i) o[i] = i;
        std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return rg[x + 1] - rg[x] > rg[y + 1] - rg[y]; });
        for (int i = 0; i < n_int; ++i) order[(size_t)d * n_int + i] = o[i];
        for (int i = 0; i < n_int; ++i) *longest = std::max(*longest, (int)(rg[i + 1] - rg[i]));
    }
    return worst;
}

// A thread's part of a chunk, in registers
struct AcctChunk {
    float4 cv[ACCT_COPIES];
    float2 v[ACCT_ROW_PAIRS][5];
};

// The edges c0 .. c0 + nb of the block's 32 rows into S [mode, edge of the chunk, row], and the constants of its bins into
// C [field, bin of the chunk]. A warp has the pairs of rows wp, wp + 8 (its lanes: 16 edges of each of two rows).
__device__ __forceinline__ void acct_load(AcctChunk& g, const float* U, const float4* rb, int w0, int rows, int D, int d,
                                          int E, int c0, int nb) {
    const int t = threadIdx.x, lane = t & 31, j = lane & (ACCT_EDGES - 1), NB = E - 1;
#pragma unroll
    for (int q = 0; q < ACCT_COPIES; ++q) {
        const int ci = t + q * ACCT_THREADS, f = ci / ACCT_BINS;
        if (ci < ACCT_FIELDS * ACCT_BINS) g.cv[q] = rb[(size_t)f * NB + min(c0 + ci - f * ACCT_BINS, NB - 1)];
    }
#pragma unroll
    for (int i = 0; i < ACCT_ROW_PAIRS; ++i) {
        const int r = 2 * ((t >> 5) + i * ACCT_WARPS) + (lane >> 4);
        if (r < 32 && j <= nb) {      // the lanes past the last row repeat it
            const float2* u = reinterpret_cast<const float2*>(U) + ((size_t)min(w0 + r, rows - 1) * D + d) * 5 * E + c0 + j;
#pragma unroll
            for (int k = 0; k < 5; ++k) g.v[i][k] = u[(size_t)k * E];
        }
    }
}

__device__ __forceinline__ void acct_store(const AcctChunk& g, float2* S, float4* C, int nb) {
    const int t = threadIdx.x, lane = t & 31, j = lane & (ACCT_EDGES - 1);
#pragma unroll
    for (int i = 0; i < ACCT_ROW_PAIRS; ++i) {
        const int r = 2 * ((t >> 5) + i * ACCT_WARPS) + (lane >> 4);
        if (r < 32 && j <= nb)
#pragma unroll
            for (int k = 0; k < 5; ++k) S[(k * ACCT_EDGES + j) * ACCT_PITCH + r] = g.v[i][k];
    }
#pragma unroll
    for (int q = 0; q < ACCT_COPIES; ++q)
        if (t + q * ACCT_THREADS < ACCT_FIELDS * ACCT_BINS) C[t + q * ACCT_THREADS] = g.cv[q];
}

__device__ __forceinline__ float2 conj_mul(float2 a, float2 b) {     // conj(a) b
    return make_float2(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
}

#define GWSL_ACCT_EDGE(k, j) S[((k) * ACCT_EDGES + (j)) * ACCT_PITCH + r]
#define GWSL_ACCT_CON(f, j) C[(f) * ACCT_BINS + (j) - 1]      // field f of the constants of the bin below edge j

// warp 0: z = lo AL + hi AH of each mode (gwsl's convention: no conjugate); 32 moments of phi
__device__ __forceinline__ void acct_z(const float2* S, const float4* C, int r, int nb, float* a) {
    constexpr int group[5] = {0, 1, 1, 2, 3};
    float2 lo[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) lo[k] = GWSL_ACCT_EDGE(k, 0);
    for (int j = 1; j <= nb; ++j) {
        float v[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) v[c] = 0.f;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const float2 hi = GWSL_ACCT_EDGE(k, j);
            const float4 q = GWSL_ACCT_CON(k, j);
            v[2 * group[k]] += lo[k].x * q.x - lo[k].y * q.y + hi.x * q.z - hi.y * q.w;
            v[2 * group[k] + 1] += lo[k].x * q.y + lo[k].y * q.x + hi.x * q.w + hi.y * q.z;
            lo[k] = hi;
        }
        const float4 f = GWSL_ACCT_CON(ACCT_RECORD / 4, j);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            a[c] += f.x * v[c];
            a[8 + c] += f.y * v[c];
            a[16 + c] += f.z * v[c];
            a[24 + c] += f.w * v[c];
        }
    }
}

// warp 1: G_0, |lo|^2 DL + Re(conj(lo) hi) DX + |hi|^2 DH of each mode and the pair of the two modes with m' = 2; 7 moments
__device__ __forceinline__ void acct_g0(const float2* S, const float4* C, int r, int nb, float* a) {
    float2 lo[5];
    float n[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        lo[k] = GWSL_ACCT_EDGE(k, 0);
        n[k] = lo[k].x * lo[k].x + lo[k].y * lo[k].y;
    }
    float2 pll = conj_mul(lo[1], lo[2]);
    for (int j = 1; j <= nb; ++j) {
        const float4 g0 = GWSL_ACCT_CON(5, j), g1 = GWSL_ACCT_CON(6, j), g2 = GWSL_ACCT_CON(7, j), g3 = GWSL_ACCT_CON(8, j);
        const float dg[16] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w, g2.x, g2.y, g2.z, g2.w, g3.x, g3.y, g3.z, g3.w};
        float2 hi[5];
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            hi[k] = GWSL_ACCT_EDGE(k, j);
            const float nh = hi[k].x * hi[k].x + hi[k].y * hi[k].y;
            v += n[k] * dg[3 * k] + (lo[k].x * hi[k].x + lo[k].y * hi[k].y) * dg[3 * k + 1] + nh * dg[3 * k + 2];
            n[k] = nh;
        }
        const float4 x = GWSL_ACCT_CON(9, j), y = GWSL_ACCT_CON(10, j);
        const float2 phh = conj_mul(hi[1], hi[2]), q1 = conj_mul(lo[1], hi[2]), q2 = conj_mul(hi[1], lo[2]);
        const float2 ps = make_float2(q1.x + q2.x, q1.y + q2.y);
        v += (pll.x * x.x - pll.y * x.y) + (ps.x * x.z - ps.y * x.w) + (phh.x * y.x - phh.y * y.y);
        pll = phh;
#pragma unroll
        for (int k = 0; k < 5; ++k) lo[k] = hi[k];
        const float4 wa = GWSL_ACCT_CON(ACCT_RECORD / 4 + 1, j), wb = GWSL_ACCT_CON(ACCT_RECORD / 4 + 2, j);
        a[0] += wa.x * v; a[1] += wa.y * v; a[2] += wa.z * v; a[3] += wa.w * v;
        a[4] += wb.x * v; a[5] += wb.y * v; a[6] += wb.z * v;
    }
}

// warps 2..7: a harmonic of G from its pairs of two modes, PLL CLL + (PLH + PHL) CLH + PHH CHH; 7 moments of its real and
// of its imaginary part
template <int TY>
__device__ __forceinline__ void acct_pairs(const float2* S, const float4* C, int r, int nb, float* a) {
    float2 lo[5], pll[2];
#pragma unroll
    for (int k = 0; k < 5; ++k) lo[k] = acct_need(TY, k) ? GWSL_ACCT_EDGE(k, 0) : make_float2(0.f, 0.f);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = acct_pair(TY, i) < 0 ? 0 : acct_pair(TY, i);
        pll[i] = acct_pair(TY, i) >= 0 ? conj_mul(lo[pair_k(p)], lo[pair_l(p)]) : make_float2(0.f, 0.f);
    }
    for (int j = 1; j <= nb; ++j) {
        float2 hi[5];
#pragma unroll
        for (int k = 0; k < 5; ++k) hi[k] = acct_need(TY, k) ? GWSL_ACCT_EDGE(k, j) : make_float2(0.f, 0.f);
        float vr = 0.f, vi = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (acct_pair(TY, i) < 0) continue;
            const int p = acct_pair(TY, i), k = pair_k(p), l = pair_l(p), o = 36 + 6 * p;
            const float4 x = GWSL_ACCT_CON(o / 4, j), y = GWSL_ACCT_CON(o / 4 + 1, j);
            const float2 cll = o % 4 ? make_float2(x.z, x.w) : make_float2(x.x, x.y);
            const float2 clh = o % 4 ? make_float2(y.x, y.y) : make_float2(x.z, x.w);
            const float2 chh = o % 4 ? make_float2(y.z, y.w) : make_float2(y.x, y.y);
            const float2 phh = conj_mul(hi[k], hi[l]), q1 = conj_mul(lo[k], hi[l]), q2 = conj_mul(hi[k], lo[l]);
            const float2 ps = make_float2(q1.x + q2.x, q1.y + q2.y);
            vr += (pll[i].x * cll.x - pll[i].y * cll.y) + (ps.x * clh.x - ps.y * clh.y) + (phh.x * chh.x - phh.y * chh.y);
            vi += (pll[i].x * cll.y + pll[i].y * cll.x) + (ps.x * clh.y + ps.y * clh.x) + (phh.x * chh.y + phh.y * chh.x);
            pll[i] = phh;
        }
#pragma unroll
        for (int k = 0; k < 5; ++k) lo[k] = hi[k];
        const float4 wa = GWSL_ACCT_CON(ACCT_RECORD / 4 + 1, j), wb = GWSL_ACCT_CON(ACCT_RECORD / 4 + 2, j);
        a[0] += wa.x * vr; a[1] += wa.y * vr; a[2] += wa.z * vr; a[3] += wa.w * vr;
        a[4] += wb.x * vr; a[5] += wb.y * vr; a[6] += wb.z * vr;
        a[7] += wa.x * vi; a[8] += wa.y * vi; a[9] += wa.z * vi; a[10] += wa.w * vi;
        a[11] += wb.x * vi; a[12] += wb.y * vi; a[13] += wb.z * vi;
    }
}

// The 7 Chebyshev moments s of harmonic c (8..14) of G as the 4 moments of phi_m and the 10 of phi_m phi_m' (T: the
// moments of a row, laid out as precessing_moment's)
__device__ __forceinline__ void acct_put(const float* s, int c, float* T) {
#pragma unroll
    for (int m = 0; m < N_PHI; ++m) {
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < 4; ++p)
            if (cheb1(m, p) != 0.0) v += (float)cheb1(m, p) * s[p];
        T[m * N_HARMONICS + c] = v;
    }
#pragma unroll
    for (int q = 0; q < N_PHI_PAIRS; ++q) {
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < 7; ++p)
            if (cheb2(q, p) != 0.0) v += (float)cheb2(q, p) * s[p];
        T[N_PHI * N_HARMONICS + q * 7 + (c - 8)] = v;
    }
}

// M (rows, n_detectors, n_nodes - 1, N_MOMENTS). Grid: (groups of 32 rows, intervals from the longest x detectors).
__global__ void __launch_bounds__(ACCT_THREADS, 2) acct_kernel(PrecessingTables t, AcctTables at, const float* U,
                                                             const int* count, float* M) {
    extern __shared__ float4 acct_shared[];
    const int rows = *count, w0 = blockIdx.x * 32;
    if (w0 >= rows) return;
    const int D = t.n_detectors, n_int = t.n_nodes - 1, d = blockIdx.y % D;
    const int iv = at.order[d * n_int + blockIdx.y / D];
    const int ty = threadIdx.x >> 5, r = threadIdx.x & 31, E = t.n_edges, NB = E - 1;
    float2* S = reinterpret_cast<float2*>(acct_shared);
    float4* C = reinterpret_cast<float4*>(S + 5 * ACCT_EDGES * ACCT_PITCH);
    const float* range = t.range + (size_t)d * t.n_nodes;
    const int b0 = (int)range[iv], b1 = (int)range[iv + 1];
    const float4* rb = at.constants + (size_t)d * ACCT_FIELDS * NB;
    float a[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) a[i] = 0.f;
    AcctChunk g;
    acct_load(g, U, rb, w0, rows, D, d, E, b0, min(ACCT_BINS, b1 - b0));
    acct_store(g, S, C, min(ACCT_BINS, b1 - b0));
    __syncthreads();
    for (int c0 = b0; c0 < b1; c0 += ACCT_BINS) {
        const int nb = min(ACCT_BINS, b1 - c0), nn = min(ACCT_BINS, b1 - c0 - ACCT_BINS);   // nn <= 0: the last chunk
        if (nn > 0) acct_load(g, U, rb, w0, rows, D, d, E, c0 + ACCT_BINS, nn);
        switch (ty) {
            case 0: acct_z(S, C, r, nb, a); break;
            case 1: acct_g0(S, C, r, nb, a); break;
            case 2: acct_pairs<2>(S, C, r, nb, a); break;
            case 3: acct_pairs<3>(S, C, r, nb, a); break;
            case 4: acct_pairs<4>(S, C, r, nb, a); break;
            case 5: acct_pairs<5>(S, C, r, nb, a); break;
            case 6: acct_pairs<6>(S, C, r, nb, a); break;
            default: acct_pairs<7>(S, C, r, nb, a); break;
        }
        __syncthreads();                    // every warp has read the chunk
        if (nn > 0) {
            acct_store(g, S, C, nn);
            __syncthreads();
        }
    }
    // the moments of the block: each warp puts its part into the row's places of shared memory; a harmonic of G with
    // parts in several warps: the warps before the last put their 14 moments into P, and the last adds them in order
    float* T = reinterpret_cast<float*>(S) + r * ACCT_MOMENTS;
    float* P = reinterpret_cast<float*>(C) + r * ACCT_PARTS;
    if (ty == 0) {
#pragma unroll
        for (int m = 0; m < N_PHI; ++m)
#pragma unroll
            for (int c = 0; c < 8; ++c) T[m * N_HARMONICS + c] = a[m * 8 + c];
    } else if (ty == 1) {
        acct_put(a, 8, T);
    } else if (ty == 2 || ty == 3 || ty == 5) {
        float* o = P + (ty == 2 ? 0 : ty == 3 ? 14 : 28);
#pragma unroll
        for (int i = 0; i < 14; ++i) o[i] = a[i];
    }
    __syncthreads();
    if (ty == 4 || ty == 6 || ty == 7) {    // G_1 (warps 2, 3, 4), G_2 (5, 6), G_3 (7)
#pragma unroll
        for (int i = 0; i < 14; ++i) a[i] += ty == 4 ? P[i] : ty == 6 ? P[28 + i] : 0.f;
#pragma unroll
        for (int i = 0; i < 14; ++i) a[i] += ty == 4 ? P[14 + i] : 0.f;
        const int c = ty == 4 ? 9 : ty == 6 ? 11 : 13;
        acct_put(a, c, T);
        acct_put(a + 7, c + 1, T);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 32 * N_MOMENTS; i += ACCT_THREADS) {
        const int rr = i / N_MOMENTS, s = i - rr * N_MOMENTS;
        if (w0 + rr < rows)
            M[(((size_t)(w0 + rr) * D + d) * n_int + iv) * N_MOMENTS + s] =
                reinterpret_cast<const float*>(S)[rr * ACCT_MOMENTS + s];
    }
}

// The sums of a (row, detector) on the GPU, in the reference design's aligned record: the 15 harmonics and a pad, the 8
// of z S_j of each node, the 7 of G S_j of each node and a pad to 4, the 7 of G S_j S_k of each pair j <= k and a pad to
// 4 (precessing_sums_size's values, each section on a 16-byte boundary)
GWSL_HD int sums_t0(const PrecessingTables& t) {
    return 16 + 8 * t.n_nodes;
}
GWSL_HD int sums_q0(const PrecessingTables& t) {
    return (sums_t0(t) + 7 * t.n_nodes + 3) / 4 * 4;
}
GWSL_HD int sums_stride(const PrecessingTables& t) {
    return t.n_nodes > 0 ? (sums_q0(t) + 7 * n_pairs(t) + 3) / 4 * 4 : 16;
}
// The place of value i of precessing_sums_size's layout
GWSL_HD int sums_place(const PrecessingTables& t, int i) {
    const int n = t.n_nodes;
    if (i < N_HARMONICS) return i;
    if (i < N_HARMONICS + 8 * n) return 16 + (i - N_HARMONICS);
    if (i < N_HARMONICS + 15 * n) return sums_t0(t) + (i - N_HARMONICS - 8 * n);
    return sums_q0(t) + (i - N_HARMONICS - 15 * n);
}

// The sums of each (row, detector) from its moments, as precessing_sum makes them, as the reference design's acc_sums: a
// thread is a group of up to 4 outputs that read the same coefficients of S_j (or S_j S_k), each coefficient once, over
// the nonzero coefficients only. Grid (rows, detectors).
constexpr int ACCT_SUMS_THREADS = 160;

__global__ void __launch_bounds__(ACCT_SUMS_THREADS) acct_sums(PrecessingTables t, AcctTables at, const float* M,
                                                              const int* count, float* sums) {
    extern __shared__ float acct_moments[];
    const int j = blockIdx.x, d = blockIdx.y, D = t.n_detectors, n = t.n_nodes, n_int = n - 1, np = n * (n + 1) / 2;
    if (j >= *count) return;
    const float* src = M + ((size_t)j * D + d) * n_int * N_MOMENTS;
    for (int i = threadIdx.x; i < n_int * N_MOMENTS; i += blockDim.x) acct_moments[i] = src[i];
    __syncthreads();
    const float* mom = acct_moments;
    float* o = sums + ((size_t)j * D + d) * sums_stride(t);
    const int ty = 4, tz = 2 * n, tg = 2 * n, tq = 2 * np;
    const int y0 = 16, t0 = sums_t0(t), q0 = sums_q0(t);
    for (int task = threadIdx.x; task < ty + tz + tg + tq; task += blockDim.x) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        if (task < ty) {                    // the sums of 4 harmonics: phi_0 + phi_1 = 1
            const int c0 = 4 * task, nc = task == 3 ? 3 : 4;
            for (int iv = 0; iv < n_int; ++iv)
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    if (c < nc) s[c] += mom[iv * N_MOMENTS + c0 + c] + mom[iv * N_MOMENTS + N_HARMONICS + c0 + c];
#pragma unroll
            for (int c = 0; c < 4; ++c)
                if (c < nc) o[c0 + c] = s[c];
        } else if (task < ty + tz + tg) {   // S_j times the harmonics of z (8: two tasks of 4) or of G (7: 4 + 3)
            const int q = task - ty, zpart = q < tz, jj = (zpart ? q : q - tz) >> 1, half = q & 1;
            const int c0 = zpart ? 4 * half : 8 + 4 * half, nc = zpart ? 4 : (half ? 3 : 4);
            const int out0 = zpart ? y0 + jj * 8 + 4 * half : t0 + jj * 7 + 4 * half;
            for (int i = 0, ni = at.k1_n[jj]; i < ni; ++i) {
                const int2 rec = at.k1[i * n + jj];
                const float k1 = __int_as_float(rec.x);
                const float* mm = mom + rec.y + c0;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    if (c < nc) s[c] += k1 * mm[c];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c)
                if (c < nc) o[out0 + c] = s[c];
        } else {                            // S_j S_k times the 7 harmonics of G (4 + 3), pairs j <= k
            const int q = task - (ty + tz + tg), pr = q >> 1, half = q & 1, c0 = 4 * half, nc = half ? 3 : 4;
            for (int i = 0, ni = at.kq_n[pr]; i < ni; ++i) {
                const int2 rec = at.kq[i * np + pr];
                const float kk = __int_as_float(rec.x);
                const float* mm = mom + rec.y + c0;
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    if (c < nc) s[c] += kk * mm[c];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c)
                if (c < nc) o[q0 + pr * 7 + c0 + c] = s[c];
        }
    }
}

#undef GWSL_ACCT_EDGE
#undef GWSL_ACCT_CON

}  // namespace gwsl
