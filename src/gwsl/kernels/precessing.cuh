// The density of IMRPhenomXPHM (density.h, precessing.h) for a batch of rows of the unit cube on the GPU, in the
// steps of the reference design's kernels, each a launch over the rows of the batch (their number on the device):
//
//   precessing_front   a thread a row: the chart, the prior, the linear-free shift and the point, the set-up of the
//                      waveform (with the SpinTaylor angles, the solve and the end of the inspiral angles) and the
//                      detectors' response
//   precessing_resolve a thread a row whose solve filled its slots: the set-up again with slots of MAX_CAPACITY nodes
//                      from a pool (the reference design doubles the slots and calls again; the nodes do not depend on
//                      the capacity, so the values are the same)
//   precessing_edges   a thread a (row, edge): the five modes and their twist in mixed precision (xphm/edge32.h), and
//                      the ratios u in every detector
//   precessing_acc     a block a (row, detector): the harmonics of the bins, the moments of the intervals of the
//                      calibration spline and the sums
//   precessing_phase   a block a row: ln L on the grid of phases, the calibration term at the phases within `prune` of
//                      the largest value, the sum over the grid, and the density
//
// The launches need no synchronisation with the host, so that a CUDA graph can capture them (latent.cuh).
#pragma once

#include <cuda_runtime.h>

#include "density.h"

namespace gwsl {

constexpr int PRECESSING_CAPACITY = 256;      // the nodes of a side of the SpinTaylor solve of a row on the GPU (the
                                              // first capacity of the reference design)
constexpr int PRECESSING_POOL = 32;           // the rows of a batch that can be solved again with MAX_CAPACITY nodes
constexpr int ACC_THREADS = 128, PHASE_THREADS = 256;

// The memory of the rows of a batch on the device
struct PrecessingRows {
    xphm::XPHMST* waveform;           // (max_rows,)
    xphm::Row32* row32;               // (max_rows,): what the edges need of a row in mixed precision
    xphm::MassPowers* mass;           // (max_rows,)
    PrecessingExtrinsic* extrinsic;   // (max_rows,)
    double* log_prior;                // (max_rows,): with the log volume
    int* valid;                       // (max_rows,): the row has a waveform
    double* nodes;                    // (max_rows, 2 PRECESSING_CAPACITY (1 + NODE + NODE_T)): with the SpinTaylor angles
    float* u;                         // (max_rows, n_detectors 5 n_edges 2)
    float* sums;                      // (max_rows, n_detectors precessing_sums_size)
    double* pool;                     // (PRECESSING_POOL, 2 MAX_CAPACITY (1 + NODE + NODE_T)): with the SpinTaylor angles
    int* pool_next;                   // the next place of the pool in this batch
    unsigned long long* tally;        // over the calls: the rows that filled their slots, and those left without a place
};

GWSL_HD size_t precessing_row_u(const PrecessingTables& t) {
    return (size_t)t.n_detectors * 5 * t.n_edges * 2;
}

GWSL_HD size_t precessing_row_nodes(const PrecessingTables& t) {
    return t.waveform == XPHM_SPINTAYLOR ? 2 * (size_t)PRECESSING_CAPACITY * (1 + xphm::NODE + xphm::NODE_T) : 0;
}

GWSL_HD size_t precessing_pool_nodes(const PrecessingTables& t) {
    return t.waveform == XPHM_SPINTAYLOR ? 2 * (size_t)xphm::MAX_CAPACITY * (1 + xphm::NODE + xphm::NODE_T) : 0;
}

// The bytes of the memory of max_rows rows, and its layout from a base (aligned to 16 bytes)
inline size_t precessing_rows_bytes(const PrecessingTables& t, int max_rows) {
    auto up = [](size_t b) { return (b + 15) / 16 * 16; };
    return up(sizeof(xphm::XPHMST) * max_rows) + up(sizeof(xphm::Row32) * max_rows)
         + up(sizeof(xphm::MassPowers) * max_rows) + up(sizeof(PrecessingExtrinsic) * max_rows)
         + up(sizeof(double) * max_rows) + up(sizeof(int) * max_rows)
         + up(sizeof(double) * precessing_row_nodes(t) * max_rows) + up(sizeof(float) * precessing_row_u(t) * max_rows)
         + up(sizeof(float) * (size_t)t.n_detectors * precessing_sums_size(t) * max_rows)
         + up(sizeof(double) * precessing_pool_nodes(t) * PRECESSING_POOL) + 32;
}

inline PrecessingRows precessing_rows(const PrecessingTables& t, int max_rows, void* base) {
    auto up = [](size_t b) { return (b + 15) / 16 * 16; };
    char* p = static_cast<char*>(base);
    PrecessingRows r;
    r.waveform = reinterpret_cast<xphm::XPHMST*>(p);
    p += up(sizeof(xphm::XPHMST) * max_rows);
    r.row32 = reinterpret_cast<xphm::Row32*>(p);
    p += up(sizeof(xphm::Row32) * max_rows);
    r.mass = reinterpret_cast<xphm::MassPowers*>(p);
    p += up(sizeof(xphm::MassPowers) * max_rows);
    r.extrinsic = reinterpret_cast<PrecessingExtrinsic*>(p);
    p += up(sizeof(PrecessingExtrinsic) * max_rows);
    r.log_prior = reinterpret_cast<double*>(p);
    p += up(sizeof(double) * max_rows);
    r.valid = reinterpret_cast<int*>(p);
    p += up(sizeof(int) * max_rows);
    r.nodes = reinterpret_cast<double*>(p);
    p += up(sizeof(double) * precessing_row_nodes(t) * max_rows);
    r.u = reinterpret_cast<float*>(p);
    p += up(sizeof(float) * precessing_row_u(t) * max_rows);
    r.sums = reinterpret_cast<float*>(p);
    p += up(sizeof(float) * (size_t)t.n_detectors * precessing_sums_size(t) * max_rows);
    r.pool = reinterpret_cast<double*>(p);
    p += up(sizeof(double) * precessing_pool_nodes(t) * PRECESSING_POOL);
    r.tally = reinterpret_cast<unsigned long long*>(p);
    r.pool_next = reinterpret_cast<int*>(p + 16);
    return r;
}

GWSL_HD xphm::NodeSlots node_slots(double* m, int c) {
    return {{m, m + c}, {m + 2 * c, m + (2 + xphm::NODE) * c},
            {m + (2 + 2 * xphm::NODE) * c, m + (2 + 2 * xphm::NODE + xphm::NODE_T) * c}, c};
}

GWSL_HD xphm::NodeSlots row_slots(const PrecessingTables& t, const PrecessingRows& r, int j) {
    return node_slots(r.nodes + precessing_row_nodes(t) * j, PRECESSING_CAPACITY);
}

// What the edges need of a row with a waveform
GWSL_HD void finish_row(const PrecessingRows& r, int j) {
    r.row32[j] = xphm::row32_of(r.waveform[j]);
    r.mass[j] = xphm::mass_powers(r.waveform[j].w.m_sec);
}

// valid: 1 for a row with a waveform, 2 for one whose solve filled its slots, 0 otherwise
__global__ void precessing_front(Chart c, PrecessingTables t, PrecessingRows r, const float* rows, const int* count,
                                 const int* index, int d, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count) return;
    float u[MAX_DIMENSIONS];
    for (int i = 0; i < d; i++) u[i] = rows[(size_t)j * d + i];
    PrecessingPoint p;
    double log_prior;
    int status = precessing_point(c, t, u, &p, &log_prior) ? xphm::VALID : xphm::FAILED;
    if (status == xphm::VALID) status = precessing_setup(t, p, row_slots(t, r, j), &r.waveform[j], &r.extrinsic[j]);
    r.valid[j] = status == xphm::VALID ? 1 : (status == xphm::FULL ? 2 : 0);
    r.log_prior[j] = log_prior;
    if (status == xphm::VALID) finish_row(r, j);
    if (status == xphm::FULL) atomicAdd(&r.tally[0], 1ull);
    else if (status != xphm::VALID) out[index[j]] = -INFINITY;
}

__global__ void precessing_resolve(Chart c, PrecessingTables t, PrecessingRows r, const float* rows, const int* count,
                                   const int* index, int d, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || r.valid[j] != 2) return;
    const int place = atomicAdd(r.pool_next, 1);
    int status = xphm::FAILED;
    if (place < PRECESSING_POOL) {
        float u[MAX_DIMENSIONS];
        for (int i = 0; i < d; i++) u[i] = rows[(size_t)j * d + i];
        PrecessingPoint p;
        double log_prior;
        if (precessing_point(c, t, u, &p, &log_prior))
            status = precessing_setup(t, p, node_slots(r.pool + precessing_pool_nodes(t) * place, xphm::MAX_CAPACITY),
                                      &r.waveform[j], &r.extrinsic[j]);
    } else {
        atomicAdd(&r.tally[1], 1ull);
    }
    r.valid[j] = status == xphm::VALID;
    if (status == xphm::VALID) finish_row(r, j);
    else out[index[j]] = -INFINITY;
}

__global__ void precessing_edges_kernel(PrecessingTables t, PrecessingRows r, const int* count) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int j = (int)(i / t.n_edges), e = (int)(i % t.n_edges);
    if (j >= *count || r.valid[j] != 1) return;
    precessing_edge32(t, r.waveform[j], r.row32[j], r.extrinsic[j], r.mass[j], e, r.u + precessing_row_u(t) * j);
}

// A block a (row, detector); the shared memory holds the harmonics of the bins and the moments of the intervals
__global__ void __launch_bounds__(ACC_THREADS) precessing_acc(PrecessingTables t, PrecessingRows r, const int* count) {
    extern __shared__ float shared[];
    const int j = blockIdx.x / t.n_detectors, d = blockIdx.x % t.n_detectors;
    if (j >= *count || r.valid[j] != 1) return;
    float* hb = shared;
    float* mom = hb + (size_t)t.n_bins * N_HARMONICS;
    const float* u = r.u + precessing_row_u(t) * j;
    for (int b = threadIdx.x; b < t.n_bins; b += blockDim.x) precessing_bin(t, u, d, b, hb + (size_t)b * N_HARMONICS);
    __syncthreads();
    const int n_int = t.n_nodes > 0 ? t.n_nodes - 1 : 0;
    for (int m = threadIdx.x; m < n_int * N_MOMENTS; m += blockDim.x)
        mom[m] = precessing_moment(t, d, hb, m / N_MOMENTS, m % N_MOMENTS);
    __syncthreads();
    const int size = precessing_sums_size(t);
    float* sums = r.sums + ((size_t)j * t.n_detectors + d) * size;
    for (int i = threadIdx.x; i < size; i += blockDim.x) sums[i] = precessing_sum(t, hb, mom, i);
}

__device__ float block_max(float v, float* scratch) {
    for (int o = 16; o > 0; o /= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = v;
    __syncthreads();
    v = -INFINITY;
    for (int w = 0; w < (int)blockDim.x / 32; w++) v = fmaxf(v, scratch[w]);
    __syncthreads();
    return v;
}

__device__ float block_sum(float v, float* scratch) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = v;
    __syncthreads();
    v = 0.0f;
    for (int w = 0; w < (int)blockDim.x / 32; w++) v += scratch[w];
    __syncthreads();
    return v;
}

// A block a row: the threads share the phases of the grid, and those of the calibration term
__global__ void __launch_bounds__(PHASE_THREADS) precessing_phase(PrecessingTables t, PrecessingRows r, const int* count,
                                                                  const int* index, float* out) {
    extern __shared__ float log_l[];
    __shared__ float scratch[PHASE_THREADS / 32];
    __shared__ float total[N_HARMONICS];
    const int j = blockIdx.x;
    if (j >= *count || r.valid[j] != 1) return;
    const int size = precessing_sums_size(t);
    const float* sums = r.sums + (size_t)j * t.n_detectors * size;
    if (threadIdx.x < N_HARMONICS) {
        float s = 0.0f;
        for (int d = 0; d < t.n_detectors; d++) s += sums[(size_t)d * size + threadIdx.x];
        total[threadIdx.x] = s;
    }
    __syncthreads();
    float top = -INFINITY;
    for (int i = threadIdx.x; i < t.n_phase; i += blockDim.x) {
        log_l[i] = phase_value(total, t.phasors + 8 * i);
        top = fmaxf(top, log_l[i]);
    }
    top = block_max(top, scratch);
    if (t.n_nodes > 0) {
        const float keep = top - t.prune;
        float new_top = -INFINITY;
        for (int i = threadIdx.x; i < t.n_phase; i += blockDim.x) {
            if (log_l[i] > keep) {
                float add = 0.0f;
                for (int d = 0; d < t.n_detectors; d++)
                    add += calibration_term(t, sums + (size_t)d * size, d, t.phasors + 8 * i);
                log_l[i] += add;
            }
            new_top = fmaxf(new_top, log_l[i]);
        }
        top = block_max(new_top, scratch);
    }
    float sum = 0.0f;
    for (int i = threadIdx.x; i < t.n_phase; i += blockDim.x) sum += expf(log_l[i] - top);
    sum = block_sum(sum, scratch);
    if (threadIdx.x == 0) {
        const float log_like = top + logf(sum) - logf((float)t.n_phase);
        const double value = (double)log_like + r.log_prior[j];
        out[index[j]] = log_like == log_like && log_like < INFINITY && value == value ? (float)value : -INFINITY;
    }
}

// The launches of the density of a batch of rows (rows: max_rows x d, their number *count, out[index[j]] for row j)
inline void precessing_batch_density(cudaStream_t stream, const Chart& c, const PrecessingTables& t,
                                     const PrecessingRows& r, const float* rows, const int* count, const int* index,
                                     int max_rows, int d, float* out) {
    precessing_front<<<(max_rows + 63) / 64, 64, 0, stream>>>(c, t, r, rows, count, index, d, out);
    if (t.waveform == XPHM_SPINTAYLOR) {
        cudaMemsetAsync(r.pool_next, 0, sizeof(int), stream);
        precessing_resolve<<<(max_rows + 63) / 64, 64, 0, stream>>>(c, t, r, rows, count, index, d, out);
    }
    const long n_edges = (long)max_rows * t.n_edges;
    precessing_edges_kernel<<<(unsigned)((n_edges + 127) / 128), 128, 0, stream>>>(t, r, count);
    const int n_int = t.n_nodes > 0 ? t.n_nodes - 1 : 0;
    const size_t acc_bytes = sizeof(float) * ((size_t)t.n_bins * N_HARMONICS + (size_t)n_int * N_MOMENTS);
    precessing_acc<<<max_rows * t.n_detectors, ACC_THREADS, acc_bytes, stream>>>(t, r, count);
    precessing_phase<<<max_rows, PHASE_THREADS, sizeof(float) * t.n_phase, stream>>>(t, r, count, index, out);
}

}  // namespace gwsl
