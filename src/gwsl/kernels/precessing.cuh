// The density of IMRPhenomXPHM (density.h, precessing.h) for a batch of rows of the unit cube on the GPU, in the
// steps of the reference design's kernels, each a launch over the rows of the batch (their number on the device):
//
//   precessing_front   a thread a row: the chart, the prior, the linear-free shift and the point, the detectors'
//                      response, and the set-up of the waveform (with the SpinTaylor angles: the row of the solve)
//   precessing_solve   a thread a (row, side): the solve of one side of the SpinTaylor equations
//   precessing_modes   a thread a row, on a side stream beside the solve: the modes and the observer
//   precessing_finish  a thread a row: the status of the solve, the end of the inspiral angles, the MRD continuation
//                      and the table of gamma, or LAL's fallback to the MSA angles
//   precessing_resolve a thread a row whose solve filled its slots: the set-up again with slots of MAX_CAPACITY nodes
//                      from a pool (the reference design doubles the slots and calls again; the nodes do not depend on
//                      the capacity, so the values are the same)
//   precessing_edges   a thread a (row, edge): the five modes and their twist in mixed precision (xphm/edge32.h), and
//                      the ratios u in every detector
//   precessing_acc     a block a (row, detector): the harmonics of the bins, the moments of the intervals of the
//                      calibration spline and the sums
//   phase_select       a warp a row: ln L on the grid of phases, and the list of the phases within `prune` of the
//                      largest value
//   phase_scan         one block: the offsets of the lists
//   phase_item         a thread an item (row, detector, listed phase): the calibration term of its two blocks
//   phase_finish       a warp a row: the terms added at the listed phases, the sum over the grid, and the density
//
// The launches need no synchronisation with the host, so that a CUDA graph can capture them (latent.cuh).
#pragma once

#include <cuda_runtime.h>

#include "acct.cuh"
#include "density.h"

namespace gwsl {

constexpr int PRECESSING_CAPACITY = 256;      // the nodes of a side of the SpinTaylor solve of a row on the GPU (the
                                              // first capacity of the reference design)
constexpr int PRECESSING_POOL = 32;           // the rows of a batch that can be solved again with MAX_CAPACITY nodes
constexpr int ACC_THREADS = 128, ITEM_THREADS = 64, ITEM_GRID = 16;   // ITEM_GRID: blocks of phase_item a multiprocessor

// The memory of the rows of a batch on the device
struct PrecessingRows {
    xphm::XPHMST* waveform;           // (max_rows,)
    PrecessingPoint* point;           // (max_rows,)
    xphm::SideResult* sides;          // (max_rows, 2): the solve of each side
    xphm::Row32* row32;               // (max_rows,): what the edges need of a row in mixed precision
    xphm::MassPowers* mass;           // (max_rows,)
    PrecessingExtrinsic* extrinsic;   // (max_rows,)
    double* log_prior;                // (max_rows,): with the log volume
    int* valid;                       // (max_rows,): the row has a waveform
    double* nodes;                    // (max_rows, 2 PRECESSING_CAPACITY (1 + NODE + NODE_T)): with the SpinTaylor angles
    float* u;                         // (max_rows, n_detectors 5 n_edges 2)
    float* sums;                      // (max_rows, n_detectors precessing_sums_size)
    float* moments;                   // (max_rows, n_detectors, n_nodes - 1, N_MOMENTS): of acct_kernel
    float* grid;                      // (max_rows, n_phase): ln L of each phase
    unsigned short* list;             // (max_rows, n_phase): the phases that take the calibration term
    int* list_count;                  // (max_rows,)
    int* list_offset;                 // (max_rows + 1,)
    float* terms;                     // (max_rows, 2 MAX_DETECTORS, n_phase): of each block of each detector
    double* pool;                     // (PRECESSING_POOL, 2 MAX_CAPACITY (1 + NODE + NODE_T)): with the SpinTaylor angles
    int* pool_next;                   // the next place of the pool in this batch
    unsigned long long* tally;        // over the calls: the rows that filled their slots, and those left without a place
};

GWSL_HD int precessing_intervals(const PrecessingTables& t) {
    return t.n_nodes > 0 ? t.n_nodes - 1 : 0;
}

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
    return up(sizeof(xphm::XPHMST) * max_rows) + up(sizeof(PrecessingPoint) * max_rows)
         + up(sizeof(xphm::SideResult) * 2 * max_rows) + up(sizeof(xphm::Row32) * max_rows)
         + up(sizeof(xphm::MassPowers) * max_rows) + up(sizeof(PrecessingExtrinsic) * max_rows)
         + up(sizeof(double) * max_rows) + up(sizeof(int) * max_rows)
         + up(sizeof(double) * precessing_row_nodes(t) * max_rows) + up(sizeof(float) * precessing_row_u(t) * max_rows)
         + up(sizeof(float) * (size_t)t.n_detectors * precessing_sums_size(t) * max_rows)
         + up(sizeof(float) * (size_t)t.n_detectors * precessing_intervals(t) * N_MOMENTS * max_rows)
         + up(sizeof(float) * (size_t)t.n_phase * max_rows) + up(sizeof(unsigned short) * (size_t)t.n_phase * max_rows)
         + up(sizeof(int) * max_rows) + up(sizeof(int) * (max_rows + 1))
         + up(sizeof(float) * (size_t)2 * MAX_DETECTORS * t.n_phase * max_rows)
         + up(sizeof(double) * precessing_pool_nodes(t) * PRECESSING_POOL) + 32;
}

inline PrecessingRows precessing_rows(const PrecessingTables& t, int max_rows, void* base) {
    auto up = [](size_t b) { return (b + 15) / 16 * 16; };
    char* p = static_cast<char*>(base);
    PrecessingRows r;
    r.waveform = reinterpret_cast<xphm::XPHMST*>(p);
    p += up(sizeof(xphm::XPHMST) * max_rows);
    r.point = reinterpret_cast<PrecessingPoint*>(p);
    p += up(sizeof(PrecessingPoint) * max_rows);
    r.sides = reinterpret_cast<xphm::SideResult*>(p);
    p += up(sizeof(xphm::SideResult) * 2 * max_rows);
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
    r.moments = reinterpret_cast<float*>(p);
    p += up(sizeof(float) * (size_t)t.n_detectors * precessing_intervals(t) * N_MOMENTS * max_rows);
    r.grid = reinterpret_cast<float*>(p);
    p += up(sizeof(float) * (size_t)t.n_phase * max_rows);
    r.list = reinterpret_cast<unsigned short*>(p);
    p += up(sizeof(unsigned short) * (size_t)t.n_phase * max_rows);
    r.list_count = reinterpret_cast<int*>(p);
    p += up(sizeof(int) * max_rows);
    r.list_offset = reinterpret_cast<int*>(p);
    p += up(sizeof(int) * (max_rows + 1));
    r.terms = reinterpret_cast<float*>(p);
    p += up(sizeof(float) * (size_t)2 * MAX_DETECTORS * t.n_phase * max_rows);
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

// valid: 1 for a row with a waveform, 2 for one whose solve filled its slots, 0 for one without a waveform; between
// the front and the finish, 3 for a row to solve and 4 for one with LAL's fallback to the MSA angles
enum { ROW_NONE = 0, ROW_VALID = 1, ROW_FULL = 2, ROW_SOLVE = 3, ROW_MSA = 4 };

// The status of a row at its end: valid, the tally of the rows that filled their slots, and no density for the others
GWSL_HD void end_row(const PrecessingRows& r, int j, int status, const int* index, float* out) {
    r.valid[j] = status == xphm::VALID ? ROW_VALID : (status == xphm::FULL ? ROW_FULL : ROW_NONE);
    if (status == xphm::VALID) finish_row(r, j);
#ifdef __CUDA_ARCH__
    if (status == xphm::FULL) atomicAdd(&r.tally[0], 1ull);
#endif
    if (status != xphm::VALID && status != xphm::FULL) out[index[j]] = -INFINITY;
}

__global__ void precessing_front(Chart c, PrecessingTables t, PrecessingRows r, const float* rows, const int* count,
                                 const int* index, int d, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count) return;
    float u[MAX_DIMENSIONS];
    for (int i = 0; i < d; i++) u[i] = rows[(size_t)j * d + i];
    PrecessingPoint& p = r.point[j];
    double log_prior;
    const bool inside = precessing_point(c, t, u, &p, &log_prior);
    r.log_prior[j] = log_prior;
    if (!inside) return end_row(r, j, xphm::FAILED, index, out);
    precessing_extrinsic(t, p, &r.extrinsic[j]);
    xphm::XPHMST& w = r.waveform[j];
    if (t.waveform != XPHM_SPINTAYLOR) {
        xphm::xphm_setup(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, &w.w);
        w.msa = true;
        return end_row(r, j, xphm::VALID, index, out);
    }
    r.valid[j] = xphm::xphm_st_row(p.m_1, p.m_2, p.chi_1, p.chi_2, p.iota, 0.0, t.f_ref, t.spintaylor, &w) ? ROW_SOLVE
                                                                                                             : ROW_MSA;
}

// A thread a (row, side), the lanes of a block with one side (blockIdx.y), and the right-hand side of the equations in
// single precision, as the reference design's solve (XPHM_SOLVE_F32, XPHM_SOLVE_SIDE)
__global__ void precessing_solve(PrecessingTables t, PrecessingRows r, const int* count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, side = blockIdx.y;
    if (j >= *count || r.valid[j] != ROW_SOLVE) return;
    r.sides[2 * j + side] = xphm::solve_side<float>(r.waveform[j].row, side, t.spintaylor.tol, row_slots(t, r, j));
}

__global__ void precessing_modes(PrecessingTables t, PrecessingRows r, const int* count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || r.valid[j] != ROW_SOLVE) return;
    const PrecessingPoint& p = r.point[j];
    xphm::xphm_st_modes(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, &r.waveform[j]);
}

__global__ void precessing_finish(PrecessingTables t, PrecessingRows r, const int* count, const int* index, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || (r.valid[j] != ROW_SOLVE && r.valid[j] != ROW_MSA)) return;
    const PrecessingPoint& p = r.point[j];
    const int status = xphm::xphm_st_finish(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, r.sides + 2 * j,
                                            row_slots(t, r, j), &r.waveform[j]);
    end_row(r, j, status, index, out);
}

__global__ void precessing_resolve(Chart c, PrecessingTables t, PrecessingRows r, const float* rows, const int* count,
                                   const int* index, int d, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || r.valid[j] != ROW_FULL) return;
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

// The phases, in the steps of the reference design's many-row back end (its phase_sel, phase_scan, phase_item and
// phase_fin kernels): the calibration terms of all rows are items of one launch, so that the rows with many phases near
// the largest value and those with few share the device.
__global__ void __launch_bounds__(128) phase_select(PrecessingTables t, PrecessingRows r, const int* count) {
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (j >= *count) return;
    if (r.valid[j] != ROW_VALID) {
        if (lane == 0) r.list_count[j] = 0;
        return;
    }
    const int size = precessing_sums_size(t);
    const float* sums = r.sums + (size_t)j * t.n_detectors * size;
    float total[N_HARMONICS];
#pragma unroll
    for (int c = 0; c < N_HARMONICS; c++) {
        total[c] = 0.0f;
        for (int d = 0; d < t.n_detectors; d++) total[c] += sums[(size_t)d * size + c];
    }
    float* g = r.grid + (size_t)j * t.n_phase;
    float top = -INFINITY;
    for (int i = lane; i < t.n_phase; i += 32) {
        const float v = phase_value(total, t.phasors + 8 * i);
        g[i] = v;
        top = fmaxf(top, v);
    }
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    __syncwarp();
    int n = 0;
    if (t.n_nodes > 0) {
        const float keep = top - t.prune;
        unsigned short* list = r.list + (size_t)j * t.n_phase;
        for (int i0 = 0; i0 < t.n_phase; i0 += 32) {
            const int i = i0 + lane;
            const bool take = i < t.n_phase && g[i] > keep;
            const unsigned m = __ballot_sync(0xffffffffu, take);
            if (take) list[n + __popc(m & ((1u << lane) - 1))] = (unsigned short)i;
            n += __popc(m);
        }
    }
    if (lane == 0) r.list_count[j] = n;
}

// The exclusive offsets of the lists, and their total at the end: one block of 1024 threads
__global__ void __launch_bounds__(1024) phase_scan(PrecessingRows r, const int* count) {
    __shared__ int part[1024];
    const int t = threadIdx.x, rows = *count, per = (rows + 1023) / 1024, i0 = t * per, i1 = min(rows, i0 + per);
    int c = 0;
    for (int i = i0; i < i1; ++i) c += r.list_count[i];
    part[t] = c;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int v = t >= o ? part[t - o] : 0;
        __syncthreads();
        part[t] += v;
        __syncthreads();
    }
    int at = part[t] - c;
    for (int i = i0; i < i1; ++i) {
        r.list_offset[i] = at;
        at += r.list_count[i];
    }
    if (t == 1023) r.list_offset[rows] = part[1023];
}

// A thread an item: the items of row j are (detector, listed phase), D offset[j] .. D offset[j + 1] - 1. A block has
// a run of consecutive items, which mostly read the same sums.
__global__ void __launch_bounds__(ITEM_THREADS) phase_item(PrecessingTables t, PrecessingRows r, const int* count) {
    const int D = t.n_detectors, rows = *count;
    const long total = (long)r.list_offset[rows] * D;
    const long per = (total + (long)gridDim.x * ITEM_THREADS - 1) / ((long)gridDim.x * ITEM_THREADS);
    const long end = min(total, ((long)blockIdx.x + 1) * per * ITEM_THREADS);
    const int size = precessing_sums_size(t);
    int j = -1;
    for (long it = (long)blockIdx.x * per * ITEM_THREADS + threadIdx.x; it < end; it += ITEM_THREADS) {
        if (j < 0) {                // the row: the last j with D offset[j] <= it
            int hi = rows - 1;
            j = 0;
            while (j < hi) {
                const int mid = (j + hi + 1) >> 1;
                if ((long)r.list_offset[mid] * D <= it) j = mid;
                else hi = mid - 1;
            }
        } else {
            while (j < rows - 1 && (long)r.list_offset[j + 1] * D <= it) ++j;
        }
        const int local = (int)(it - (long)r.list_offset[j] * D), n = r.list_count[j];
        const int d = local / n, slot = local - d * n, i = r.list[(size_t)j * t.n_phase + slot];
        float out[2];
        calibration_blocks(t, r.sums + ((size_t)j * D + d) * size, d, t.phasors + 8 * i, out);
        float* terms = r.terms + (size_t)j * 2 * MAX_DETECTORS * t.n_phase;
        terms[(size_t)(2 * d) * t.n_phase + slot] = out[0];
        terms[(size_t)(2 * d + 1) * t.n_phase + slot] = out[1];
    }
}

// A warp a row: the terms at the listed phases (a detector whose expansion is not valid adds nothing), the log mean of
// the likelihood over the grid, and the density
__global__ void __launch_bounds__(128) phase_finish(PrecessingTables t, PrecessingRows r, const int* count,
                                                    const int* index, float* out) {
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (j >= *count || r.valid[j] != ROW_VALID) return;
    float* g = r.grid + (size_t)j * t.n_phase;
    const int n = r.list_count[j];
    const unsigned short* list = r.list + (size_t)j * t.n_phase;
    const float* terms = r.terms + (size_t)j * 2 * MAX_DETECTORS * t.n_phase;
    for (int slot = lane; slot < n; slot += 32) {
        float add = 0.0f;
        for (int d = 0; d < t.n_detectors; d++) {
            const float term = terms[(size_t)(2 * d) * t.n_phase + slot] + terms[(size_t)(2 * d + 1) * t.n_phase + slot];
            if (isfinite(term)) add += term;
        }
        g[list[slot]] += add;
    }
    __syncwarp();
    float top = -INFINITY;
    for (int i = lane; i < t.n_phase; i += 32) top = fmaxf(top, g[i]);
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
    float sum = 0.0f;
    for (int i = lane; i < t.n_phase; i += 32) sum += expf(g[i] - top);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        const float log_like = top + logf(sum) - logf((float)t.n_phase);
        const double value = (double)log_like + r.log_prior[j];
        out[index[j]] = log_like == log_like && log_like < INFINITY && value == value ? (float)value : -INFINITY;
    }
}

// The side stream of the modes and the events of its fork and join (made once, before any capture)
struct PrecessingStreams {
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;

    bool make() {
        if (side) return true;
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        return cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, least) == cudaSuccess
               && cudaEventCreateWithFlags(&fork, cudaEventDisableTiming) == cudaSuccess
               && cudaEventCreateWithFlags(&join, cudaEventDisableTiming) == cudaSuccess;
    }
};

inline void precessing_batch_density(cudaStream_t stream, const PrecessingStreams& ps, const Chart& c,
                                     const PrecessingTables& t, const PrecessingRows& r, const float* rows,
                                     const int* count, const int* index, int max_rows, int d, float* out,
                                     int item_blocks, const AcctTables& at) {
    const unsigned blocks = (max_rows + 63) / 64;
    precessing_front<<<blocks, 64, 0, stream>>>(c, t, r, rows, count, index, d, out);
    if (t.waveform == XPHM_SPINTAYLOR) {
        if (ps.side) {
            cudaEventRecord(ps.fork, stream);             // the modes beside the solve
            cudaStreamWaitEvent(ps.side, ps.fork, 0);
            precessing_modes<<<blocks, 64, 0, ps.side>>>(t, r, count);
            cudaEventRecord(ps.join, ps.side);
        } else {
            precessing_modes<<<blocks, 64, 0, stream>>>(t, r, count);
        }
        precessing_solve<<<dim3(blocks, 2), 64, 0, stream>>>(t, r, count);
        if (ps.side) cudaStreamWaitEvent(stream, ps.join, 0);
        precessing_finish<<<blocks, 64, 0, stream>>>(t, r, count, index, out);
        cudaMemsetAsync(r.pool_next, 0, sizeof(int), stream);
        precessing_resolve<<<(max_rows + 63) / 64, 64, 0, stream>>>(c, t, r, rows, count, index, d, out);
    }
    const long n_edges = (long)max_rows * t.n_edges;
    precessing_edges_kernel<<<(unsigned)((n_edges + 127) / 128), 128, 0, stream>>>(t, r, count);
    const int n_int = t.n_nodes > 0 ? t.n_nodes - 1 : 0;
    const size_t acc_bytes = sizeof(float) * ((size_t)t.n_bins * N_HARMONICS + (size_t)n_int * N_MOMENTS);
    if (at.constants) {         // the sums of many rows (acct.cuh)
        acct_kernel<<<dim3((max_rows + 31) / 32, n_int * t.n_detectors), ACCT_THREADS, ACCT_SHARED, stream>>>(
            t, at, r.u, count, r.moments);
        acct_sums<<<dim3(max_rows, t.n_detectors), 128, sizeof(float) * n_int * N_MOMENTS, stream>>>(t, r.moments, count,
                                                                                                   r.sums);
    } else {
        precessing_acc<<<max_rows * t.n_detectors, ACC_THREADS, acc_bytes, stream>>>(t, r, count);
    }
    const unsigned warps = (max_rows + 3) / 4;
    phase_select<<<warps, 128, 0, stream>>>(t, r, count);
    phase_scan<<<1, 1024, 0, stream>>>(r, count);
    phase_item<<<item_blocks, ITEM_THREADS, 0, stream>>>(t, r, count);
    phase_finish<<<warps, 128, 0, stream>>>(t, r, count, index, out);
}

}  // namespace gwsl
