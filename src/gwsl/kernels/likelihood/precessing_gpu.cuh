// The density of IMRPhenomXPHM (density.h, precessing.h) for a batch of rows of the unit cube on the GPU, in steps,
// each a launch over the rows of the batch (their number on the device) with its work spread over the threads in the
// way that suits it:
//
//   precessing_front   a thread a row: the chart, the prior, the linear-free shift and the point, the detectors'
//                      response, and the set-up of the waveform (with the SpinTaylor angles: the row of the solve)
//   precessing_solve   a thread a (row, side): the solve of one side of the SpinTaylor equations
//   precessing_end     with the high-precision option (lal_end) only, a thread a row: whether LAL's last time sample
//                      can differ from the last before the root of its energy test (spintaylor_end_needed), to a list
//   precessing_end_list with lal_end only, a thread a listed row: LAL's last time sample, from LAL's integration of the
//                      end of the inspiral
//   precessing_modes   a thread a row, on a side stream beside the solve and the finish: the modes and the observer
//   precessing_finish  a thread a row: the status of the solve, the end of the inspiral angles, the MRD continuation
//                      and the table of gamma, or LAL's fallback to the MSA angles
//   precessing_resolve a thread a row whose solve filled its slots: the set-up again with slots of MAX_CAPACITY nodes
//                      from a pool (the nodes do not depend on the capacity, so the values are the same)
//   copr32_kernel      a block a row: the five co-precessing modes of each edge in mixed precision (xphm/edge32.h)
//   edge32_kernel      a block a row: their twist and the ratios u in every detector
//   precessing_acc     a block a (row, detector): the harmonics of the bins, the moments of the intervals of the
//                      calibration spline and the sums
//   phase_select       a warp a row: ln L on the grid of phases, and the list of the phases within `prune` of the
//                      largest value
//   phase_scan         one block: the offsets of the lists
//   phase_item         a thread an item (row, detector, listed phase): the calibration term of its two blocks
//   phase_finish       a warp a row: the terms added at the listed phases, the sum over the grid, and the density
//
// The launches need no synchronisation with the host, so that a CUDA graph can capture them (latent_gpu.cuh).
#pragma once

#include <cuda_runtime.h>

#include "likelihood/sums_gpu.cuh"
#include "density/density.h"

namespace gwsl {

constexpr int PRECESSING_CAPACITY = 256;      // the nodes of a side of the SpinTaylor solve of a row on the GPU (a row
                                              // that fills them is solved again with a place of the pool)
constexpr int PRECESSING_POOL = 32;           // the rows of a batch that can be solved again with MAX_CAPACITY nodes
constexpr int ACC_THREADS = 128, ITEM_THREADS = 64, ITEM_GRID = 16;   // ITEM_GRID: blocks of phase_item a multiprocessor

// The memory of the rows of a batch on the device
struct PrecessingRows {
    xphm::XPHMST* waveform;           // (max_rows,)
    PrecessingPoint* point;           // (max_rows,)
    double* tau;                      // (max_rows,): the time of the chart, before the linear-free shift
    float* shift_of;                  // (max_rows, 4): what the shift needs (precessing_point_unshifted)
    int* outside;                     // (max_rows,): the shifted times leave the prior
    xphm::SideResult* sides;          // (max_rows, 2): the solve of each side
    xphm::Row32* row32;               // (max_rows,): what the edges need of a row in mixed precision
    xphm::MassPowers* mass;           // (max_rows,)
    PrecessingExtrinsic* extrinsic;   // (max_rows,)
    double* log_prior;                // (max_rows,): with the log volume
    int* valid;                       // (max_rows,): the row has a waveform
    int* kind;                        // (max_rows,): of the front, for the side stream: 1 a row to solve, 2 a row of the
                                      // MSA route, 0 neither (valid changes in the finish while the side stream runs)
    double* nodes;                    // (max_rows, 2 PRECESSING_CAPACITY (1 + NODE + NODE_T)): with the SpinTaylor angles
    float* u;                         // (max_rows, n_detectors 5 n_edges 2)
    xphm::Cf* hl;                     // (max_rows, n_edges, COPR_STRIDE): the co-precessing modes of the edges
    float* sums;                      // (max_rows, n_detectors, sums_stride): the aligned record (sums_gpu.cuh)
    float* moments;                   // (max_rows, n_detectors, n_nodes - 1, N_MOMENTS): of acct_kernel
    float* grid;                      // (max_rows, n_phase): ln L of each phase
    unsigned short* list;             // (max_rows, n_phase): the phases that take the calibration term
    int* list_count;                  // (max_rows,)
    int* list_offset;                 // (max_rows + 1,)
    float* terms;                     // (max_rows, 2 MAX_DETECTORS, n_phase): of each block of each detector
    double* pool;                     // (PRECESSING_POOL, 2 MAX_CAPACITY (1 + NODE + NODE_T)): with the SpinTaylor angles
    int* pool_next;                   // the next place of the pool in this batch
    int* msa_list;                    // (2, max_rows): the rows with LAL's fallback to the MSA angles, of the MSA route
                                      // (0) and of LAL's rule on the solve (1), for precessing_msa_nodes
    int* msa_count;                   // (2,): their numbers
    int* end_list;                    // (max_rows,): the rows that take LAL's integration of the end of the inspiral
    int* end_count;                   // their number
    int max_rows;
    unsigned long long* tally;        // (2,): over the calls: the rows that filled their slots, and those left without a place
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
    return up(sizeof(xphm::XPHMST) * max_rows) + up(sizeof(PrecessingPoint) * max_rows) + up(sizeof(double) * max_rows)
         + up(sizeof(float) * 4 * max_rows) + up(sizeof(int) * max_rows)
         + up(sizeof(xphm::SideResult) * 2 * max_rows) + up(sizeof(xphm::Row32) * max_rows)
         + up(sizeof(xphm::MassPowers) * max_rows) + up(sizeof(PrecessingExtrinsic) * max_rows)
         + up(sizeof(double) * max_rows) + up(sizeof(int) * max_rows) + up(sizeof(int) * max_rows)
         + up(sizeof(double) * precessing_row_nodes(t) * max_rows) + up(sizeof(float) * precessing_row_u(t) * max_rows)
         + up(sizeof(float) * 2 * 6 * (size_t)t.n_edges * max_rows)
         + up(sizeof(float) * (size_t)t.n_detectors * sums_stride(t) * max_rows)
         + up(sizeof(float) * (size_t)t.n_detectors * precessing_intervals(t) * N_MOMENTS * max_rows)
         + up(sizeof(float) * (size_t)t.n_phase * max_rows) + up(sizeof(unsigned short) * (size_t)t.n_phase * max_rows)
         + up(sizeof(int) * max_rows) + up(sizeof(int) * (max_rows + 1))
         + up(sizeof(float) * (size_t)2 * MAX_DETECTORS * t.n_phase * max_rows)
         + up(sizeof(double) * precessing_pool_nodes(t) * PRECESSING_POOL) + up(sizeof(int) * 3 * max_rows) + 32;
}

inline PrecessingRows precessing_rows(const PrecessingTables& t, int max_rows, void* base) {
    auto up = [](size_t b) { return (b + 15) / 16 * 16; };
    char* p = static_cast<char*>(base);
    PrecessingRows r;
    r.max_rows = max_rows;
    r.waveform = reinterpret_cast<xphm::XPHMST*>(p);
    p += up(sizeof(xphm::XPHMST) * max_rows);
    r.point = reinterpret_cast<PrecessingPoint*>(p);
    p += up(sizeof(PrecessingPoint) * max_rows);
    r.tau = reinterpret_cast<double*>(p);
    p += up(sizeof(double) * max_rows);
    r.shift_of = reinterpret_cast<float*>(p);
    p += up(sizeof(float) * 4 * max_rows);
    r.outside = reinterpret_cast<int*>(p);
    p += up(sizeof(int) * max_rows);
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
    r.kind = reinterpret_cast<int*>(p);
    p += up(sizeof(int) * max_rows);
    r.nodes = reinterpret_cast<double*>(p);
    p += up(sizeof(double) * precessing_row_nodes(t) * max_rows);
    r.u = reinterpret_cast<float*>(p);
    p += up(sizeof(float) * precessing_row_u(t) * max_rows);
    r.hl = reinterpret_cast<xphm::Cf*>(p);
    p += up(sizeof(float) * 2 * 6 * (size_t)t.n_edges * max_rows);
    r.sums = reinterpret_cast<float*>(p);
    p += up(sizeof(float) * (size_t)t.n_detectors * sums_stride(t) * max_rows);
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
    r.msa_list = reinterpret_cast<int*>(p);
    r.end_list = r.msa_list + 2 * max_rows;
    p += up(sizeof(int) * 3 * max_rows);
    r.tally = reinterpret_cast<unsigned long long*>(p);
    r.pool_next = reinterpret_cast<int*>(p + 16);
    r.msa_count = reinterpret_cast<int*>(p + 20);
    r.end_count = reinterpret_cast<int*>(p + 28);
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
enum { ROW_NONE = 0, ROW_VALID = 1, ROW_FULL = 2, ROW_SOLVE = 3, ROW_MSA = 4, ROW_FALLBACK = 5 };

// The status of a row at its end: valid, the tally of the rows that filled their slots, and no density for the others.
// A valid row is finished by precessing_valid, after the side stream.
GWSL_HD void end_row(const PrecessingRows& r, int j, int status, const int* index, float* out) {
    r.valid[j] = status == xphm::VALID ? ROW_VALID : (status == xphm::FULL ? ROW_FULL : ROW_NONE);
#ifdef __CUDA_ARCH__
    if (status == xphm::FULL) atomicAdd(&r.tally[0], 1ull);
#endif
    if (status != xphm::VALID && status != xphm::FULL) out[index[j]] = -INFINITY;
}

// The rows with a waveform after the side stream, a thread a row: none where the shifted times left the prior, and
// what the edges need of the others (finish_row)
__global__ void precessing_valid(PrecessingRows r, const int* count, const int* index, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || r.valid[j] != ROW_VALID) return;
    if (r.outside[j]) {
        r.valid[j] = ROW_NONE;
        out[index[j]] = -INFINITY;
        return;
    }
    finish_row(r, j);
}

template <bool SPINTAYLOR>
__global__ void precessing_front(Chart c, PrecessingTables t, PrecessingRows r, const float* rows, const int* count,
                                 const int* index, int d, float* out) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count) return;
    float u[MAX_DIMENSIONS];
    for (int i = 0; i < d; i++) u[i] = rows[(size_t)j * d + i];
    PrecessingPoint& p = r.point[j];
    double log_prior;
    r.outside[j] = 0;
    r.kind[j] = 0;
    if (SPINTAYLOR) {   // the shift and the response on the side stream (precessing_shift_rows), beside the solve
        const bool inside = precessing_point_unshifted(c, t, u, &p, &log_prior, &r.tau[j], r.shift_of + 4 * j);
        r.log_prior[j] = log_prior;
        if (!inside) return end_row(r, j, xphm::FAILED, index, out);
    } else {
        const bool inside = precessing_point(c, t, u, &p, &log_prior);
        r.log_prior[j] = log_prior;
        if (!inside) return end_row(r, j, xphm::FAILED, index, out);
        precessing_extrinsic(t, p, &r.extrinsic[j]);
    }
    xphm::XPHMST& w = r.waveform[j];
    if (!SPINTAYLOR) {
        xphm::xphm_setup(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, &w.w);
        w.msa = true;
        return end_row(r, j, xphm::VALID, index, out);
    }
    const bool solve = xphm::xphm_st_row(p.m_1, p.m_2, p.chi_1, p.chi_2, p.iota, 0.0, t.f_ref, t.spintaylor, &w);
    r.valid[j] = solve ? ROW_SOLVE : ROW_MSA;
    r.kind[j] = solve ? 1 : 2;
}

// The front of a batch of physical points rather than rows of the cube, with the MSA angles (the likelihood called from
// JAX, gwsl.kernels.CompiledPrecessingLikelihood), a thread a point: the linear-free shift, which goes to shift, and
// the point with it (precessing_physical_point), the detectors' response and the set-up of the waveform; no prior
__global__ void precessing_front_physical(PrecessingTables t, PrecessingRows r, const double* params, const int* count,
                                          const int* index, float* out, float* shift) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count) return;
    PrecessingPoint& p = r.point[j];
    shift[j] = precessing_physical_point(t, params + (size_t)N_PRECESSING_PARAMETERS * j, &p);
    r.log_prior[j] = 0.0;
    r.outside[j] = 0;
    r.kind[j] = 0;
    precessing_extrinsic(t, p, &r.extrinsic[j]);
    xphm::XPHMST& w = r.waveform[j];
    xphm::xphm_setup(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, &w.w);
    w.msa = true;
    end_row(r, j, xphm::VALID, index, out);
}

// A thread a (row, side), a warp a block, the first half of the blocks with side 0 and the second with side 1, and the
// right-hand side of the equations in single precision (solve_side<float>). The stages and the constants of each lane
// are in the block's shared memory, a word for each lane apart. A block takes the shared memory of SOLVE_OWN warps, so
// that a multiprocessor has one block of the solve and its warp is not slowed by others of the solve.
constexpr int SOLVE_LANES = 32, SOLVE_OWN = 3;
constexpr size_t SOLVE_SHARED = sizeof(double) * SOLVE_OWN * xphm::LANE_WORDS * SOLVE_LANES;

__global__ void __launch_bounds__(SOLVE_LANES) precessing_solve(PrecessingTables t, PrecessingRows r, const int* count,
                                                                int half) {
    extern __shared__ double lane_memory[];
    const int side = (int)blockIdx.x >= half;
    const int j = ((int)blockIdx.x - side * half) * SOLVE_LANES + threadIdx.x;
    if (j >= *count || r.valid[j] != ROW_SOLVE) return;
    r.sides[2 * j + side] = xphm::solve_side<float>(r.waveform[j].row, side, t.spintaylor.tol, row_slots(t, r, j),
                                                    lane_memory + threadIdx.x, SOLVE_LANES);
}

// The rows whose two sides have a solution and whose last time sample of LAL can differ from the last before the root
// of the energy test, a thread a row, to the list end_list
__global__ void precessing_end(PrecessingTables t, PrecessingRows r, const int* count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || r.valid[j] != ROW_SOLVE) return;
    const xphm::SideResult* sides = r.sides + 2 * j;
    if (sides[0].status == xphm::VALID && sides[1].status == xphm::VALID
        && xphm::spintaylor_end_needed(r.waveform[j].row, row_slots(t, r, j), sides))
        r.end_list[atomicAdd(r.end_count, 1)] = j;
}

// LAL's last time sample of each listed row (spintaylor_end, in double precision), a thread a row: a few rows of the
// batch, so that their long integrations fill whole warps rather than hold up the warps of the other rows
__global__ void precessing_end_list(PrecessingTables t, PrecessingRows r) {
    const int n = *r.end_count;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int j = r.end_list[i];
        xphm::spintaylor_end(r.waveform[j].row, row_slots(t, r, j), r.sides + 2 * j);
    }
}

// The linear-free shift, t_c with it and the response of each row to solve, a thread a row
__global__ void precessing_shift_rows(Chart c, PrecessingTables t, PrecessingRows r, const int* count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || r.kind[j] == 0) return;
    PrecessingPoint& p = r.point[j];
    if (!precessing_point_shift(c, t, r.shift_of + 4 * j, r.tau[j], &p)) {
        r.outside[j] = 1;
        return;
    }
    precessing_extrinsic(t, p, &r.extrinsic[j]);
}

// The modes and the observer of each row to solve, beside the solve, a thread a row: one launch, so that the side
// stream's chain ends before the solve does.
__global__ void precessing_modes(PrecessingTables t, PrecessingRows r, const int* count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || r.kind[j] != 1) return;
    const PrecessingPoint& p = r.point[j];
    xphm::xphm_st_modes(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, &r.waveform[j]);
}

// The status of the solve and the end of the inspiral angles, the MRD continuation and the table of gamma of each row:
// a block of TABLE_THREADS a row, in stages, each giving its parts to different threads (spintaylor_table's steps, in
// its order):
//   1. the TAIL time samples of the tail
//   2. the spline of the tail, LAL's f_max, the grid of the table
//   3. the alpha coefficients; the beta coefficients; the points of the nodes of the tail
//   4. the 5 values of each cell of the table; the nodes of the tail
//   5. the sums of the table; F at the switch frequency and at the reference
constexpr int TABLE_THREADS = 32;

__global__ void __launch_bounds__(TABLE_THREADS) precessing_finish(PrecessingTables t, PrecessingRows r, const int* count,
                                                                   const int* index, float* out) {
    using namespace xphm;
    __shared__ int status;
    __shared__ TailSample sample[TAIL];
    __shared__ TailSpline spline;
    __shared__ double point[TAIL_POINTS][4];
    __shared__ double value[TABLE + 1][5];
    const int j = blockIdx.x, k = threadIdx.x;
    if (j >= *count || (r.valid[j] != ROW_SOLVE && r.valid[j] != ROW_MSA)) return;
    const bool route = r.valid[j] == ROW_MSA;
    XPHMST& w = r.waveform[j];
    const NodeSlots slots = row_slots(t, r, j);
    if (k == 0) {
        const PrecessingPoint& p = r.point[j];
        status = xphm_st_status(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, r.sides + 2 * j, &w);
    }
    __syncthreads();
    if (status != VALID || w.msa) {         // LAL's fallback: the MSA angles, set up beside the solve for the rows of
        if (k == 0) {                       // the MSA route, after the finish for those of LAL's rule on the solve
            if (status == VALID && !route) {
                r.valid[j] = ROW_FALLBACK;
            } else {
                if (status == VALID) msa_nodes_head(slots, &w);     // its nodes are made beside the solve
                end_row(r, j, status, index, out);
            }
        }
        return;
    }
    const SpinTaylorRow& row = w.row;
    SpinTaylorHead& h = w.head;
    Nodes n = nodes_of(slots, h.count[0], h.count[1], h.u_ref);
    if (k < TAIL) sample[k] = tail_sample(row, h, n, slots, k);
    __syncthreads();
    if (k == 0) tail_spline(row, sample, &spline, &h);
    __syncthreads();
    if (k == 0) mrd_alpha(spline, n, &h);
    if (k == 1) mrd_beta(row, spline, n, &h);
    for (int e = k - 2; k >= 2 && e < TAIL_POINTS; e += TABLE_THREADS - 2) tail_point(spline, e, point[e]);
    __syncthreads();
    // the values of the table: the integrand at the nodes, and the Gauss-Legendre terms of each cell
    // (the Gauss-Legendre points and weights by selects: as arrays they went to the stack)
    for (int e = k; e < 5 * (TABLE + 1); e += TABLE_THREADS) {
        const int i = e / 5, c = e % 5;
        const double gx = c == 1 ? -0.8611363115940526 : c == 2 ? -0.3399810435848563 : c == 3 ? 0.3399810435848563
                                                                                                 : 0.8611363115940526;
        const double gw = (c == 1 || c == 4) ? 0.3478548451374538 : 0.6521451548625461;
        double v = 0.0;
        if (c == 0) v = mrd_integrand(h, row.kappa, h.q0 + i * h.step);
        else if (i < TABLE)
            v = 0.5 * h.step * gw * mrd_integrand(h, row.kappa, h.q0 + (i + 0.5 + 0.5 * gx) * h.step);
        value[i][c] = v;
    }
    if (k >= TABLE_THREADS - TAIL_NODES) {      // the nodes of the tail, after the nodes of side 1 below its first sample
        const int q = k - (TABLE_THREADS - TAIL_NODES);
        const double hu = spline.u[q + 1] - spline.u[q];
        slots.u[1][spline.first + q] = spline.u[q];
        fit_node(point + 4 * q, hu, slots.c[1] + (long)(spline.first + q) * NODE);
    }
    __syncthreads();
    if (k == 0) {
        h.count[1] = spline.first + TAIL_NODES;
        n = nodes_of(slots, h.count[0], h.count[1], h.u_ref);
        double sum = 0.0;
        for (int i = 0; i <= TABLE; ++i) {
            h.table[i] = sum;
            h.table[TABLE + 1 + i] = value[i][0];
            if (i == TABLE) break;
            sum += (value[i][1] + value[i][2]) + (value[i][3] + value[i][4]);
        }
        spintaylor_ends(row, n, &h);
        w.nodes = n;
        end_row(r, j, VALID, index, out);
    }
}

// The MSA angles of the rows with LAL's fallback, a thread a row: those of the MSA route beside the solve (route), those
// of LAL's rule on the solve after the finish. Each such row goes to the list of its kind for precessing_msa_nodes.
__global__ void precessing_msa(PrecessingTables t, PrecessingRows r, const int* count, bool route) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= *count || (route ? r.kind[j] != 2 : r.valid[j] != ROW_FALLBACK)) return;
    const PrecessingPoint& p = r.point[j];
    xphm::xphm_setup(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, &r.waveform[j].w, 2);
    const int which = route ? 0 : 1;
    r.msa_list[which * r.max_rows + atomicAdd(&r.msa_count[which], 1)] = j;
}

// The MSA angles of the listed rows as nodes (xphm_st.h), a block a row of the list: the threads share the points of
// the nodes, then the nodes (xphm_st.h: msa_span, msa_node). The rows of LAL's rule on the solve end here
// (those of the MSA route end in the finish).
constexpr int MSA_THREADS = 128;

__global__ void __launch_bounds__(MSA_THREADS) precessing_msa_nodes(PrecessingTables t, PrecessingRows r, bool route,
                                                                    const int* index, float* out) {
    static_assert(xphm::MSA_NODES <= MSA_THREADS, "a thread for each node");
    __shared__ double point[xphm::MSA_POINTS][4];
    const int which = route ? 0 : 1, n = r.msa_count[which], k = threadIdx.x;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int j = r.msa_list[which * r.max_rows + i];
        xphm::XPHMST& w = r.waveform[j];
        const xphm::NodeSlots slots = row_slots(t, r, j);
        const xphm::MsaSpan span = xphm::msa_span(w.row);
        for (int e = k; e < xphm::MSA_POINTS; e += MSA_THREADS) xphm::msa_point(w.w.msa, span, e, point[e]);
        __syncthreads();
        if (k < xphm::MSA_NODES) xphm::msa_node(span, point, k, slots);
        if (k == 0 && !route) {
            xphm::msa_nodes_head(slots, &w);
            end_row(r, j, xphm::VALID, index, out);
        }
        __syncthreads();
    }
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
    if (status == xphm::VALID && r.waveform[j].msa)     // the MSA angles as nodes, in this thread (a rare row)
        xphm::msa_nodes(node_slots(r.pool + precessing_pool_nodes(t) * place, xphm::MAX_CAPACITY), &r.waveform[j]);
    else out[index[j]] = -INFINITY;
}

// The co-precessing modes of each (row, edge), a block a row with the modes of the row in shared memory: hl (rows,
// n_edges, COPR_STRIDE) float pairs, five modes and a pad
constexpr int COPR_THREADS = 96, EDGE_THREADS = 160, COPR_STRIDE = 6;

// which: COPR_ALL (the rows with a waveform), COPR_SOLVE (on the side stream beside the solve: the rows to solve, whose
// modes do not depend on it), COPR_MSA (after the finish: the rows that took LAL's fallback to the MSA angles, whose
// modes it set up again)
enum { COPR_ALL, COPR_SOLVE, COPR_MSA };

__global__ void __launch_bounds__(COPR_THREADS) copr32_kernel(PrecessingTables t, PrecessingRows r, const int* count,
                                                              int which) {
    __shared__ xphm::Modes modes;
    __shared__ xphm::ModesT<float> modes32;     // the single-precision copy, for the parts in single precision
    const int j = blockIdx.x;
    if (j >= *count) return;
    const int v = r.valid[j];
    if (which == COPR_SOLVE ? r.kind[j] != 1 : (v != ROW_VALID || (which == COPR_MSA && !r.waveform[j].msa))) return;
    const xphm::XPHM& w = r.waveform[j].w;
    {
        const double* src = reinterpret_cast<const double*>(&w.modes);
        double* dst = reinterpret_cast<double*>(&modes);
        float* dst32 = reinterpret_cast<float*>(&modes32);
        for (int i = threadIdx.x; i < (int)(sizeof(xphm::Modes) / sizeof(double)); i += blockDim.x) {
            const double v = src[i];
            dst[i] = v;
            dst32[i] = (float)v;
        }
    }
    __syncthreads();
    const xphm::MassPowers mass = which == COPR_SOLVE ? xphm::mass_powers(w.m_sec) : r.mass[j];
    const double amp0 = w.amp0, mf_cut = w.mf_cut;
    for (int e = threadIdx.x; e < t.n_edges; e += blockDim.x) {
        xphm::Cf hl[COPR_STRIDE] = {};
        precessing_copr32(modes, modes32, amp0, mf_cut, mass, t.powers + xphm::EDGE_POWERS * e, hl);
        float4* o = reinterpret_cast<float4*>(r.hl + ((size_t)j * t.n_edges + e) * COPR_STRIDE);
        o[0] = make_float4(hl[0].re, hl[0].im, hl[1].re, hl[1].im);
        o[1] = make_float4(hl[2].re, hl[2].im, hl[3].re, hl[3].im);
        o[2] = make_float4(hl[4].re, hl[4].im, 0.f, 0.f);
    }
}

// Of a row, for its edges (the block's shared memory)
struct EdgeRow {
    double m, inv_third, inv, mf_cut;           // of the mass powers, and the cut of the twist
    double dt[MAX_DETECTORS];                   // the arrival time at each detector
    float fp[MAX_DETECTORS], fx[MAX_DETECTORS]; // F+ and Fx with the rotation of the polarisations in them, over d_L
};

constexpr int EDGE_MIN_BLOCKS = 5;      // the blocks of edge32_kernel a multiprocessor for the SpinTaylor rows (at most 80
                                        // registers a thread; the MSA angles need more)

// The edges of each row from its modes (copr32_kernel), a block a row: the head of the angles, the row's values and the
// places of its nodes in shared memory, the coefficients of the nodes in device memory. MSA: the MSA angles of the MSA
// waveform; otherwise the SpinTaylor nodes (LAL's fallback to the MSA angles has them as nodes too:
// precessing_msa_nodes).
//
// Every load of a thread's part of the set-up is made first, then the stores and the values: a store or an operation
// that needs a loaded value stops the warp until it is there, and in turn the waits were one after the other. The rows
// go from the last, so that the first blocks read the modes that copr32_kernel wrote last (still in L2).
template <bool MSA>
__global__ void __launch_bounds__(EDGE_THREADS, MSA ? 1 : EDGE_MIN_BLOCKS) edge32_kernel(PrecessingTables t, PrecessingRows r,
                                                                               const int* count) {
    using xphm::Cf;
    extern __shared__ double edge_shared[];
    __shared__ xphm::SpinTaylorHead head;
    __shared__ xphm::Row32 c;
    __shared__ xphm::Nodes slot;
    __shared__ EdgeRow er;
    const int n = *count;
    if ((int)blockIdx.x >= n) return;
    const int j = n - 1 - (int)blockIdx.x, k = threadIdx.x, E = t.n_edges, ndet = t.n_detectors;
    const xphm::XPHMST& w = r.waveform[j];
    // the words of the head, of the row's single-precision values and of the nodes, one a thread
    constexpr int NH = MSA ? 0 : (int)(sizeof(xphm::SpinTaylorHead) / sizeof(double));
    constexpr int NR = (int)(sizeof(xphm::Row32) / sizeof(double)), NN = MSA ? 0 : (int)(sizeof(xphm::Nodes) / sizeof(double));
    static_assert(NH + NR + NN <= EDGE_THREADS, "edge32_kernel: a thread for each word of the row");
    const double* src = nullptr;
    double* dst = nullptr;
    if (k < NH) {
        src = reinterpret_cast<const double*>(&w.head) + k;
        dst = reinterpret_cast<double*>(&head) + k;
    } else if (k < NH + NR) {
        src = reinterpret_cast<const double*>(&r.row32[j]) + (k - NH);
        dst = reinterpret_cast<double*>(&c) + (k - NH);
    } else if (k < NH + NR + NN) {
        src = reinterpret_cast<const double*>(&w.nodes) + (k - NH - NR);
        dst = reinterpret_cast<double*>(&slot) + (k - NH - NR);
    }
    const double l_word = src ? *src : 0.0;
    const int d = k - 1;            // threads 1 .. n_detectors: the detectors; thread 0: the mass and the cut
    const PrecessingExtrinsic& x = r.extrinsic[j];
    const xphm::MassPowers& mass = r.mass[j];
    double l0 = 0.0, l1 = 0.0, l2 = 0.0, l3 = 0.0, l4 = 0.0, l5 = 0.0;
    if (k == 0) {
        l0 = mass.m; l1 = mass.inv_third; l2 = mass.inv; l3 = w.w.mf_cut;
    } else if (d < ndet) {
        l0 = x.f_plus[d]; l1 = x.f_cross[d]; l2 = x.dt[d]; l3 = x.inv_d; l4 = r.row32[j].c2z_d; l5 = r.row32[j].s2z_d;
    }
    // the places of the nodes from the row's own slots (a row solved again has its nodes in the pool: see below)
    double* su0 = edge_shared;
    double* su1 = edge_shared + PRECESSING_CAPACITY;
    const double* base = r.nodes + precessing_row_nodes(t) * j;
    const int kc = k < PRECESSING_CAPACITY ? k : 0;
    const double l_su0 = MSA ? 0.0 : base[kc], l_su1 = MSA ? 0.0 : base[PRECESSING_CAPACITY + kc];
    const int c0 = MSA ? 0 : w.nodes.count0, c1 = MSA ? 0 : w.nodes.count1;
    const bool own = MSA || w.nodes.u0 == base;
    const bool valid = r.valid[j] == ROW_VALID;
    if (!valid) return;
    if (dst) *dst = l_word;
    if (!MSA && own) {
        if (k < c0) su0[k] = l_su0;
        if (k < c1) su1[k] = l_su1;
        for (int i = k + EDGE_THREADS; i < c0; i += EDGE_THREADS) su0[i] = base[i];
        for (int i = k + EDGE_THREADS; i < c1; i += EDGE_THREADS) su1[i] = base[PRECESSING_CAPACITY + i];
    }
    if (k == 0) {
        er.m = l0; er.inv_third = l1; er.inv = l2; er.mf_cut = l3;
    } else if (d < ndet) {
        er.fp[d] = (float)((l0 * l4 - l1 * l5) * l3);
        er.fx[d] = (float)((l0 * l5 + l1 * l4) * l3);
        er.dt[d] = l2;
    }
    __syncthreads();
    xphm::Nodes nodes;
    if (!MSA) {
        nodes = slot;
        if (own) {
            nodes.u0 = su0;
            nodes.u1 = su1;
        }
        int probes = 0;             // enough steps of the search for the larger count
        while ((1 << probes) < (c0 > c1 ? c0 : c1)) ++probes;
        nodes.probes = probes;
    }
    float2* u = reinterpret_cast<float2*>(r.u + precessing_row_u(t) * j);   // (detector, mode, edge)
    const float2* wc = reinterpret_cast<const float2*>(t.weights32);         // (detector, edge, 6)
    for (int e = k; e < E; e += EDGE_THREADS) {
        const double* pw = t.powers + xphm::EDGE_POWERS * e;
        const double f = pw[0], mf = f * er.m;
        if (!(mf <= er.mf_cut)) {           // above the cut of the twist the modes are zero
#pragma unroll
            for (int q = 0; q < MAX_DETECTORS; q++)
                if (q < ndet)
#pragma unroll
                    for (int m = 0; m < xphm::N_MODES; m++) u[(size_t)(q * xphm::N_MODES + m) * E + e] = make_float2(0.f, 0.f);
            continue;
        }
        const double it = pw[2] * er.inv_third, inv = pw[4] * er.inv;
        Cf hl[xphm::N_MODES];
        {
            const float4* hp = reinterpret_cast<const float4*>(r.hl + ((size_t)j * E + e) * COPR_STRIDE);
            const float4 a = hp[0], b = hp[1], cc = hp[2];
            hl[0] = {a.x, a.y}; hl[1] = {a.z, a.w}; hl[2] = {b.x, b.y}; hl[3] = {b.z, b.w}; hl[4] = {cc.x, cc.y};
        }
        Cf rot[MAX_DETECTORS];              // exp(-2 pi i f dt) of each detector
#pragma unroll
        for (int q = 0; q < MAX_DETECTORS; q++)
            if (q < ndet) rot[q] = xphm::phasor32(-f * er.dt[q]);
#pragma unroll 1
        for (int mp = 1; mp <= 4; ++mp) {
            // (2 pi / m')^(-1/3): u at the angle frequency 2 Mf / m' from (Mf)^(-1/3)
            const double ku = mp == 1 ? 0.5419260701392891 : mp == 2 ? 0.6827840632552957
                            : mp == 3 ? 0.781592641796772 : 0.8602540138280996;
            const xphm::Ang32 a = MSA ? xphm::msa_angles32(w.w.msa, mf, mp)
                                      : xphm::angles32(head, nodes, c, mf * (2.0 / mp), ku * it, inv * (0.5 * mp), mp);
            xphm::twist32(c, a, mp, [&](int m, Cf hp, Cf hc) {
                const Cf he = xphm::cmul(hl[m], a.e);
#pragma unroll
                for (int q = 0; q < MAX_DETECTORS; q++) {
                    if (q >= ndet) break;
                    const Cf C = {er.fp[q] * hp.re + er.fx[q] * hc.re, er.fp[q] * hp.im + er.fx[q] * hc.im};
                    const float2 wq = wc[((size_t)q * E + e) * COPR_STRIDE + m];
                    const Cf v = xphm::cmul(xphm::cmul(he, C), xphm::cmul(Cf{wq.x, wq.y}, rot[q]));
                    u[(size_t)(q * xphm::N_MODES + m) * E + e] = make_float2(v.re, v.im);
                }
            });
        }
    }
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
    float* sums = r.sums + ((size_t)j * t.n_detectors + d) * sums_stride(t);
    for (int i = threadIdx.x; i < precessing_sums_size(t); i += blockDim.x) sums[sums_place(t, i)] = precessing_sum(t, hb, mom, i);
}

// The phases, in four steps (phase_select, phase_scan, phase_item, phase_finish): the calibration terms of all rows are
// items of one launch, so that the rows with many phases near the largest value and those with few share the device.
__global__ void __launch_bounds__(128) phase_select(PrecessingTables t, PrecessingRows r, const int* count) {
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (j >= *count) return;
    if (r.valid[j] != ROW_VALID) {
        if (lane == 0) r.list_count[j] = 0;
        return;
    }
    const int size = sums_stride(t);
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

// Groups g0 .. g0 + ng - 1 of 7 floats (a constant, then the cosine and sine coefficients of harmonics 1..3) at the phase
// e, from the 4-float loads that hold them (g0 a multiple of 4: a call starts on a 16-byte boundary)
__device__ __forceinline__ void item_groups7(const float4* P4, int g0, int ng, const float* e, float* out) {
    const int i0 = 7 * g0 / 4, i1 = (7 * (g0 + ng) + 3) / 4;
    float f[28];
#pragma unroll
    for (int i = 0; i < 7; ++i)
        if (i < i1 - i0) {
            const float4 v = P4[i0 + i];
            f[4 * i] = v.x;
            f[4 * i + 1] = v.y;
            f[4 * i + 2] = v.z;
            f[4 * i + 3] = v.w;
        }
#pragma unroll
    for (int g = 0; g < 4; ++g)
        if (g < ng) {
            const float* a = f + 7 * g;
            float v = a[0];
#pragma unroll
            for (int m = 1; m < 4; ++m) v += a[2 * m - 1] * e[2 * (m - 1)] - a[2 * m] * e[2 * (m - 1) + 1];
            out[g] = v;
        }
}

// The projections of an item at the phase e from the aligned record of its (row, detector), by 4-float loads; zero
// beyond n_nodes. FULL: n_nodes is MAX_NODES (the indices are constants)
template <bool FULL>
__device__ __forceinline__ void item_projections(const PrecessingTables& t, const float* rec, const float* e, float* z_re,
                                                 float* z_im, float* hh, float* H) {
    constexpr int N = MAX_NODES, NP = N * (N + 1) / 2;
    const int n = FULL ? N : t.n_nodes;
    const float4* Y4 = reinterpret_cast<const float4*>(rec + 16);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float re = 0.f, im = 0.f;
        if (j < n) {
            const float4 a = Y4[2 * j], b = Y4[2 * j + 1];
            const float y[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                re += y[2 * g] * e[2 * g] - y[2 * g + 1] * e[2 * g + 1];
                im += y[2 * g] * e[2 * g + 1] + y[2 * g + 1] * e[2 * g];
            }
        }
        z_re[j] = re;
        z_im[j] = im;
    }
    float hv[N + 3] = {}, hq[NP + 3] = {};
#pragma unroll
    for (int g0 = 0; g0 < N; g0 += 4)
        if (g0 < n) item_groups7(reinterpret_cast<const float4*>(rec + sums_t0(t)), g0, min(4, n - g0), e, hv + g0);
    const int np = FULL ? NP : n * (n + 1) / 2;
#pragma unroll
    for (int g0 = 0; g0 < NP; g0 += 4)
        if (g0 < np) item_groups7(reinterpret_cast<const float4*>(rec + sums_q0(t)), g0, min(4, np - g0), e, hq + g0);
#pragma unroll
    for (int j = 0; j < N; ++j) hh[j] = j < n ? hv[j] : 0.f;
    int q = 0;
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int k = j; k < N; ++k) {
            float v = 0.f;
            if (k < n) v = hq[q++];
            H[k * (k + 1) / 2 + j] = v;
        }
}

// A thread an item: the items of row j are (detector, listed phase), D offset[j] .. D offset[j + 1] - 1. A block has
// a run of consecutive items, which mostly read the same sums.
template <bool FULL>
__global__ void __launch_bounds__(ITEM_THREADS, 6) phase_item(PrecessingTables t, PrecessingRows r, const int* count) {
    const int D = t.n_detectors, rows = *count;
    const long total = (long)r.list_offset[rows] * D;
    const long per = (total + (long)gridDim.x * ITEM_THREADS - 1) / ((long)gridDim.x * ITEM_THREADS);
    const long end = min(total, ((long)blockIdx.x + 1) * per * ITEM_THREADS);
    const int size = sums_stride(t);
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
        float z_re[MAX_NODES], z_im[MAX_NODES], hh[MAX_NODES], H[MAX_NODES * (MAX_NODES + 1) / 2], out[2];
        const float* rec = r.sums + ((size_t)j * D + d) * size;
        item_projections<FULL>(t, rec, t.phasors + 8 * i, z_re, z_im, hh, H);
        calibration_factor(t, d, z_re, z_im, hh, H, out);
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

// The density of a batch of rows; with params (and the MSA angles), the likelihood of a batch of physical points, with
// the linear-free shift of each to shift (precessing_front_physical)
inline void precessing_batch_density(cudaStream_t stream, const PrecessingStreams& ps, const Chart& c,
                                     const PrecessingTables& t, const PrecessingRows& r, const float* rows,
                                     const int* count, const int* index, int max_rows, int d, float* out,
                                     int item_blocks, const AcctTables& at, const double* params = nullptr,
                                     float* shift = nullptr) {
    const unsigned blocks = (max_rows + 63) / 64;
    if (params) precessing_front_physical<<<blocks, 64, 0, stream>>>(t, r, params, count, index, out, shift);
    else if (t.waveform == XPHM_SPINTAYLOR) precessing_front<true><<<blocks, 64, 0, stream>>>(c, t, r, rows, count, index, d, out);
    else precessing_front<false><<<blocks, 64, 0, stream>>>(c, t, r, rows, count, index, d, out);
    const int msa_blocks = item_blocks / ITEM_GRID * 4;     // 4 blocks a multiprocessor for the listed MSA rows
    if (t.waveform == XPHM_SPINTAYLOR) {
        cudaMemsetAsync(r.msa_count, 0, 3 * sizeof(int), stream);         // and end_count after them
        cudaEventRecord(ps.fork, stream);         // the shift, the modes and their values at the edges beside the solve
        cudaStreamWaitEvent(ps.side, ps.fork, 0);
        precessing_shift_rows<<<blocks, 64, 0, ps.side>>>(c, t, r, count);
        precessing_modes<<<blocks, 64, 0, ps.side>>>(t, r, count);
        precessing_msa<<<blocks, 64, 0, ps.side>>>(t, r, count, true);
        precessing_msa_nodes<<<msa_blocks, MSA_THREADS, 0, ps.side>>>(t, r, true, index, out);
        copr32_kernel<<<max_rows, COPR_THREADS, 0, ps.side>>>(t, r, count, COPR_SOLVE);
        cudaEventRecord(ps.join, ps.side);
        const int half = (max_rows + SOLVE_LANES - 1) / SOLVE_LANES;
        precessing_solve<<<2 * half, SOLVE_LANES, SOLVE_SHARED, stream>>>(t, r, count, half);
        if (t.spintaylor.lal_end) {             // LAL's end of the inspiral angles (the high-precision option)
            precessing_end<<<(max_rows + 31) / 32, 32, 0, stream>>>(t, r, count);
            precessing_end_list<<<(max_rows + 31) / 32, 32, 0, stream>>>(t, r);
        }
        precessing_finish<<<max_rows, TABLE_THREADS, 0, stream>>>(t, r, count, index, out);
        // the side stream ends before the rows that set up their modes again (the finish takes nothing of it, so the
        // join comes after the finish)
        cudaStreamWaitEvent(stream, ps.join, 0);
        precessing_msa<<<blocks, 64, 0, stream>>>(t, r, count, false);
        precessing_msa_nodes<<<msa_blocks, MSA_THREADS, 0, stream>>>(t, r, false, index, out);
        cudaMemsetAsync(r.pool_next, 0, sizeof(int), stream);
        precessing_resolve<<<(max_rows + 63) / 64, 64, 0, stream>>>(c, t, r, rows, count, index, d, out);
    }
    precessing_valid<<<blocks, 64, 0, stream>>>(r, count, index, out);
    // the rows of the MSA waveform, or of the MSA fallback (their modes are set up after the finish), or all
    copr32_kernel<<<max_rows, COPR_THREADS, 0, stream>>>(t, r, count,
                                                        t.waveform == XPHM_SPINTAYLOR ? COPR_MSA : COPR_ALL);
    if (t.waveform == XPHM_SPINTAYLOR)
        edge32_kernel<false><<<max_rows, EDGE_THREADS, sizeof(double) * 2 * PRECESSING_CAPACITY, stream>>>(t, r, count);
    else
        edge32_kernel<true><<<max_rows, EDGE_THREADS, 0, stream>>>(t, r, count);
    const int n_int = t.n_nodes > 0 ? t.n_nodes - 1 : 0;
    const size_t acc_bytes = sizeof(float) * ((size_t)t.n_bins * N_HARMONICS + (size_t)n_int * N_MOMENTS);
    if (at.constants) {         // the sums of many rows (sums_gpu.cuh)
        acct_kernel<<<dim3((max_rows + 31) / 32, n_int * t.n_detectors), ACCT_THREADS, ACCT_SHARED, stream>>>(
            t, at, r.u, count, r.moments);
        acct_sums<<<dim3(max_rows, t.n_detectors), ACCT_SUMS_THREADS, sizeof(float) * n_int * N_MOMENTS, stream>>>(
            t, at, r.moments, count, r.sums);
    } else {
        precessing_acc<<<max_rows * t.n_detectors, ACC_THREADS, acc_bytes, stream>>>(t, r, count);
    }
    const unsigned warps = (max_rows + 3) / 4;
    phase_select<<<warps, 128, 0, stream>>>(t, r, count);
    phase_scan<<<1, 1024, 0, stream>>>(r, count);
    if (t.n_nodes == MAX_NODES) phase_item<true><<<item_blocks, ITEM_THREADS, 0, stream>>>(t, r, count);
    else phase_item<false><<<item_blocks, ITEM_THREADS, 0, stream>>>(t, r, count);
    phase_finish<<<warps, 128, 0, stream>>>(t, r, count, index, out);
}

}  // namespace gwsl
