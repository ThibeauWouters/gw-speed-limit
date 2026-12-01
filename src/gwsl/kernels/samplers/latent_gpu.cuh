// The nested sampler of gwsl.latent on the GPU: a whole stage as one CUDA graph, whose while node runs the iterations
// until the stopping rule, with latent.h's loop (latent_stage and CpuMover) as kernels on the device. The candidates
// of the moves are those of moves.h with the same random numbers, so that the chain is the CPU's up to the rounding of
// the densities and of the sums of the fits.
//
// An iteration (put_iteration):
//   begin_iteration       the K lowest points die (the dead points, the evidence, ln X and L*); the survivors are split
//                         into two halves at random, and each walker starts at a random survivor and takes the fits
//                         to the half that its start is not in
//   fit_halves            the ellipsoid of each half's survivors (the latent slice move)
//   fit_modes             k-means on each half's survivors and an ellipsoid for each mode (the independence move)
//   slice_moves_ahead     the moves of every latent slice tick of the iteration, which need only the walkers' random
//                         numbers, on a side stream beside the fits
//   independence_ahead    the candidates of every independence tick (they do not depend on the walker's point), on a
//                         side stream after the modes
//   the ticks             a tick is a move of every walker (the head, then the blocks; with adaptive blocks, block j > 1
//                         in an if node whose condition is the budget): gather_rows makes the candidates of the tick
//                         and puts the valid ones in a batch of rows (their number on the device), the density of the
//                         batch is one call of the density's entry for rows, and accept_moves takes each walker's move
//   adapt_*               the budget of blocks of the next iteration from the median jump of the walkers
//   sort_new, merge_new   the new points sorted and merged with the survivors (the live set stays sorted)
//   stopping_rule         the condition of the while node
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <string>
#include <type_traits>
#include <vector>

#include "samplers/latent.h"
#include "likelihood/aligned_gpu.cuh"

namespace gwsl {

// The state of a stage on the device
struct LatentState {
    int iteration;                   // the iterations done
    float lstar;                     // the likelihood constraint of this iteration
    double log_z, log_x;
    double budget, smooth, jump;     // adaptive blocks: the budget, the smoothed ln(jump / target), the last median jump
};

// What the kernels of a stage share: the settings and the device's arrays
struct LatentArgs {
    int N, K, S, d, n_modes, n_mirrors, max_iter, n_blocks;
    uint32_t mode_mask;
    double width, radius, dlogz;
    double min_blocks, target, smooth, factor;      // adaptive blocks
    uint64_t seed;
    const double* mirrors;           // (n_mirrors, 4)
    LatentState* state;
    float *live_u, *live_l;          // (N, d), (N): the live set in ascending order
    float *next_u, *next_l;          // the merge's copy
    float *dead_u, *dead_l;          // (max_iter K, d), (max_iter K)
    // the halves of the survivors
    int* half;                       // (M) the half of each survivor
    int* members;                    // (2, M) the survivors of each half, in order
    int* n_members;                  // (2)
    HalfFits* fits;                  // (2)
    double* masked;                  // (2, M, d) the members in the coordinates of the modes
    int* label;                      // (2, M) their modes
    // the walkers
    int *start, *other, *inside;     // (K) the survivor it starts at, the half of its fits, its count of ellipsoids
    float *x, *lx;                   // (K, d), (K)
    // the candidates of a tick, and their densities
    float *cand, *lc;                // (K S, d), (K S)
    // the moves made ahead of the ticks
    double* slice_moves;             // (latent slice ticks, K S, d)
    double* chi;                     // (CHI_SERIES) the series of the chi CDF of d (chi_series)
    float* ind_points;               // (independence ticks, K S, d)
    int *ind_valid, *ind_inside;     // (independence ticks, K S)
    // the batch of rows of the density
    float* rows;                     // (K S, d)
    int *index, *count, *counters;   // (K S) the candidate of each row; (1) the rows; (2) the slots taken, blocks done
    // the end of the iteration and the adaptive blocks
    float* new_l;                    // (K) the new points' densities, sorted
    int* new_index;                  // (K) and which walker
    float *white, *log_nn;           // (N, d) the live set whitened, (N) ln of the distance to its nearest neighbour
};

__device__ __forceinline__ double log_add(double a, double b) {     // stage.h's log_add_exp
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return fmax(a, b) + log1p(exp(-fabs(a - b)));
}

__global__ void start_latent(LatentState* state, const float* log_x0, double budget) {
    *state = LatentState{0, 0.0f, -INFINITY, (double)*log_x0, budget, NAN, 0.0};
}

// ------------------------------------------------------------------------------------------- the start of an iteration
// The K lowest points of the sorted live set die: the dead points, the evidence and ln X (the terms of the deaths
// X_i (1 - e^{-1/(N - i)}) L_i with ln X_i from a scan, and their log-sum-exp), and L*. The survivors are split into
// halves at random (the members of each in order, by a scan), and walker k starts at a random survivor and uses the
// fits to the other half. One block of 1024 threads.
__global__ void __launch_bounds__(1024) begin_iteration(LatentArgs a) {
    __shared__ int part[2][1024];
    __shared__ double scan[1024], top[1024];
    const int t = threadIdx.x, N = a.N, K = a.K, M = N - K, d = a.d, it = a.state->iteration;
    const double log_x = a.state->log_x, log_z = a.state->log_z;
    const long dead = (long)it * K;
    for (long i = t; i < (long)K * d; i += 1024) a.dead_u[dead * d + i] = a.live_u[i];
    for (int i = t; i < K; i += 1024) a.dead_l[dead + i] = a.live_l[i];
    {
        const int per = (K + 1023) / 1024, i0 = t * per, i1 = min(K, i0 + per);
        double c = 0.0;
        for (int i = i0; i < i1; i++) c += 1.0 / (double)(N - i);
        scan[t] = c;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {                       // inclusive scan
            const double v = t >= o ? scan[t - o] : 0.0;
            __syncthreads();
            scan[t] += v;
            __syncthreads();
        }
        double before = scan[t] - c, m = -INFINITY;
        for (int i = i0; i < i1; i++) {
            m = fmax(m, (double)a.live_l[i] + log_x - before);
            before += 1.0 / (double)(N - i);
        }
        top[t] = m;
        __syncthreads();
        for (int o = 512; o > 0; o >>= 1) {
            if (t < o) top[t] = fmax(top[t], top[t + o]);
            __syncthreads();
        }
        const double largest = top[0];
        __syncthreads();
        before = scan[t] - c;
        double e = 0.0;
        for (int i = i0; i < i1; i++) {
            const double n = (double)(N - i);
            e += exp((double)a.live_l[i] + log_x - before + log(-expm1(-1.0 / n)) - largest);
            before += 1.0 / n;
        }
        top[t] = e;
        __syncthreads();
        for (int o = 512; o > 0; o >>= 1) {
            if (t < o) top[t] += top[t + o];
            __syncthreads();
        }
        if (t == 0) {
            if (largest > -INFINITY) a.state->log_z = log_add(log_z, largest + log(top[0]));
            a.state->log_x = log_x - scan[1023];
            a.state->lstar = a.live_l[K - 1];
        }
    }
    // the halves (latent.h's keys: survivor j)
    const int per = (M + 1023) / 1024, j0 = t * per, j1 = min(M, j0 + per);
    int c[2] = {0, 0};
    for (int j = j0; j < j1; j++) {
        const int h = u01(a.seed, 11, it, j, 0) < 0.5 ? 0 : 1;
        a.half[j] = h;
        c[h]++;
    }
    part[0][t] = c[0];
    part[1][t] = c[1];
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int v0 = t >= o ? part[0][t - o] : 0, v1 = t >= o ? part[1][t - o] : 0;
        __syncthreads();
        part[0][t] += v0;
        part[1][t] += v1;
        __syncthreads();
    }
    int place[2] = {part[0][t] - c[0], part[1][t] - c[1]};
    for (int j = j0; j < j1; j++) {
        const int h = a.half[j];
        a.members[h * M + place[h]++] = j;
    }
    if (t == 1023) {
        a.n_members[0] = part[0][1023];
        a.n_members[1] = part[1][1023];
    }
    // the walkers
    for (int k = t; k < K; k += 1024) {
        const int j = min(M - 1, (int)(u01(a.seed, 12, it, k, 0) * M));
        a.start[k] = j;
        a.other[k] = 1 - a.half[j];
        for (int i = 0; i < d; i++) a.x[(size_t)k * d + i] = a.live_u[(size_t)(K + j) * d + i];
        a.lx[k] = a.live_l[K + j];
    }
}

// The packed entries (a <= b) of a symmetric d x d matrix: entry e is (a, b)
__device__ __forceinline__ void packed_entry(int e, int d, int& a, int& b) {
    a = 0;
    int r = e;
    while (r >= d - a) {
        r -= d - a;
        a++;
    }
    b = a + r;
}

// The ellipsoid of each half's survivors (a block for each half): the mean and the covariance by partial sums in a
// fixed order, and the Cholesky factor (finish_ellipsoid) on one thread
__global__ void __launch_bounds__(1024) fit_halves(LatentArgs a) {
    constexpr int MEAN_PARTS = 64, COV_PARTS = 9;
    __shared__ double partial[1024], mean[MAX_DIMENSIONS], cov[MAX_DIMENSIONS * MAX_DIMENSIONS];
    const int h = blockIdx.x, t = threadIdx.x, d = a.d, K = a.K, M = a.N - K, n = a.n_members[h];
    const int n_entries = d * (d + 1) / 2;
    const int* members = a.members + h * M;
    auto point = [&](int i) { return a.live_u + (size_t)(K + members[i]) * d; };
    if (t < d * MEAN_PARTS) {
        const int c = t / MEAN_PARTS, p = t % MEAN_PARTS;
        double s = 0.0;
        for (int i = p; i < n; i += MEAN_PARTS) s += point(i)[c];
        partial[t] = s;
    }
    __syncthreads();
    if (t < d) {
        double s = 0.0;
        for (int p = 0; p < MEAN_PARTS; p++) s += partial[t * MEAN_PARTS + p];
        mean[t] = s / max(n, 1);
    }
    __syncthreads();
    if (t < n_entries * COV_PARTS) {
        const int e = t / COV_PARTS, p = t % COV_PARTS;
        int r, c;
        packed_entry(e, d, r, c);
        double s = 0.0;
        for (int i = p; i < n; i += COV_PARTS) {
            const float* x = point(i);
            s += (x[c] - mean[c]) * (x[r] - mean[r]);
        }
        partial[t] = s;
    }
    __syncthreads();
    if (t < n_entries) {
        int r, c;
        packed_entry(t, d, r, c);
        double s = 0.0;
        for (int p = 0; p < COV_PARTS; p++) s += partial[t * COV_PARTS + p];
        s /= max(n - 1, 1);
        cov[r * d + c] = s;
        cov[c * d + r] = s;
    }
    __syncthreads();
    if (t == 0) {
        Ellipsoid& e = a.fits[h].whole;
        for (int i = 0; i < d; i++) e.mean[i] = mean[i];
        finish_ellipsoid(e, cov, n, d, d + 1);
    }
}

// The modes of each half's survivors (a block for each half): k-means with 8 rounds from n_modes of its points at
// random, in the coordinates of the mask, and an ellipsoid for each mode of more than 2 d points (finish_ellipsoid),
// with the share of each mode (mode_shares). The sums over the points by partial sums in a fixed order; those of the
// covariances in the order of the points.
__global__ void __launch_bounds__(1024) fit_modes(LatentArgs a) {
    constexpr int PARTS = 1024 / (MAX_MODES * MAX_DIMENSIONS);
    __shared__ double centre[MAX_MODES][MAX_DIMENSIONS], mode_mean[MAX_MODES][MAX_DIMENSIONS], partial[1024];
    __shared__ double cov[MAX_MODES][MAX_DIMENSIONS * MAX_DIMENSIONS];
    __shared__ int partial_count[1024], size[MAX_MODES];
    const int h = blockIdx.x, t = threadIdx.x, d = a.d, K = a.K, M = a.N - K, n = a.n_members[h];
    const int n_modes = a.n_modes, it = a.state->iteration, n_entries = d * (d + 1) / 2;
    const int* members = a.members + h * M;
    double* y = a.masked + (size_t)h * M * d;
    int* label = a.label + h * M;
    auto point = [&](int i) { return a.live_u + (size_t)(K + members[i]) * d; };
    for (int i = t; i < n; i += 1024)
        for (int c = 0; c < d; c++) y[(size_t)i * d + c] = ((a.mode_mask >> c) & 1u) ? (double)point(i)[c] : 0.0;
    __syncthreads();
    if (t < n_modes * d) {
        const int m = t / d, c = t % d, i = max(0, min(n - 1, (int)(u01(a.seed, 14, it, h, m) * n)));
        centre[m][c] = n > 0 ? y[(size_t)i * d + c] : 0.0;
    }
    __syncthreads();
    for (int round = 0; round < 8; round++) {
        for (int i = t; i < n; i += 1024) {
            int best_mode = 0;
            double best = INFINITY;
            for (int m = 0; m < n_modes; m++) {
                double q = 0.0;
                for (int c = 0; c < d; c++) {
                    const double e = y[(size_t)i * d + c] - centre[m][c];
                    q += e * e;
                }
                if (q < best) {
                    best = q;
                    best_mode = m;
                }
            }
            label[i] = best_mode;
        }
        __syncthreads();
        if (t < n_modes * d * PARTS) {
            const int m = t / (d * PARTS), c = (t / PARTS) % d, p = t % PARTS;
            double s = 0.0;
            int count = 0;
            for (int i = p; i < n; i += PARTS)
                if (label[i] == m) {
                    s += y[(size_t)i * d + c];
                    count++;
                }
            partial[t] = s;
            partial_count[t] = count;
        }
        __syncthreads();
        if (t < n_modes * d) {
            const int m = t / d, c = t % d;
            double s = 0.0;
            int count = 0;
            for (int p = 0; p < PARTS; p++) {
                s += partial[t * PARTS + p];
                count += partial_count[t * PARTS + p];
            }
            if (count > 0) centre[m][c] = s / count;          // an empty mode keeps its centre
            if (c == 0) size[m] = count;
        }
        __syncthreads();
    }
    if (t < n_modes * d * PARTS) {                             // the mean of each mode, in the cube
        const int m = t / (d * PARTS), c = (t / PARTS) % d, p = t % PARTS;
        double s = 0.0;
        for (int i = p; i < n; i += PARTS)
            if (label[i] == m) s += point(i)[c];
        partial[t] = s;
    }
    __syncthreads();
    if (t < n_modes * d) {
        const int m = t / d, c = t % d;
        double s = 0.0;
        for (int p = 0; p < PARTS; p++) s += partial[t * PARTS + p];
        mode_mean[m][c] = s / max(size[m], 1);
    }
    __syncthreads();
    if (t < n_modes * n_entries) {
        const int m = t / n_entries;
        int r, c;
        packed_entry(t % n_entries, d, r, c);
        double s = 0.0;
        for (int i = 0; i < n; i++)
            if (label[i] == m) {
                const float* x = point(i);
                s += (x[c] - mode_mean[m][c]) * (x[r] - mode_mean[m][r]);
            }
        s /= max(size[m] - 1, 1);
        cov[m][r * d + c] = s;
        cov[m][c * d + r] = s;
    }
    __syncthreads();
    if (t < n_modes) {
        Ellipsoid& e = a.fits[h].modes[t];
        for (int c = 0; c < d; c++) e.mean[c] = mode_mean[t][c];
        finish_ellipsoid(e, cov[t], size[t], d, 2 * d);
    }
    __syncthreads();
    if (t == 0) mode_shares(a.fits[h], n_modes);
}

// ------------------------------------------------------------------------------------------- the moves made ahead
// The ticks of one kind in the schedule of an iteration: their places, and the place of each tick among them
struct AheadTicks {
    int n_slice, n_independence;
    int slice_tick[64], independence_tick[64];
};

constexpr int AHEAD_BLOCK = 128;

GWSL_HD size_t slice_ahead_bytes(int S) {
    return sizeof(double) * ((size_t)(AHEAD_BLOCK / S) * slice_draw_count(S) + CHI_SERIES);
}

// The moves of every latent slice tick of the iteration (block: tick g, AHEAD_BLOCK / S walkers): the random numbers
// of the block's walkers drawn once into shared memory with the series of the chi CDF, then a thread for each
// candidate (slice_ball, slice_move)
__global__ void __launch_bounds__(AHEAD_BLOCK) slice_moves_ahead(LatentArgs a, AheadTicks ticks) {
    extern __shared__ double draws[];
    const int S = a.S, W = AHEAD_BLOCK / S, n_draws = slice_draw_count(S), t = threadIdx.x;
    const int it = a.state->iteration, blocks = (a.K + W - 1) / W;
    const int g = blockIdx.x / blocks, k0 = (blockIdx.x % blocks) * W, tick = ticks.slice_tick[g];
    for (int i = t; i < W * n_draws; i += AHEAD_BLOCK) {
        const int k = k0 + i / n_draws;
        draws[i] = k < a.K ? slice_draw(a.seed, tick, it, k, i % n_draws) : 0.5;
    }
    double* series = draws + W * n_draws;
    for (int i = t; i < CHI_SERIES; i += AHEAD_BLOCK) series[i] = a.chi[i];
    __syncthreads();
    const int w = t / S, j = t % S, k = k0 + w;
    if (w >= W || k >= a.K) return;
    const double* mine = draws + w * n_draws;
    const SliceBall b = slice_ball(mine, a.d, a.width, series);
    slice_move(b, mine, j, a.d, a.slice_moves + (((size_t)g * a.K + k) * S + j) * a.d, series);
}

// The candidates of every independence tick of the iteration: a thread for each (tick, walker, candidate)
__global__ void independence_ahead(LatentArgs a, AheadTicks ticks) {
    const size_t KS = (size_t)a.K * a.S, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ticks.n_independence * KS) return;
    const int q = (int)(i / KS), r = (int)(i % KS), k = r / a.S, j = r % a.S;
    a.ind_valid[i] = independence_candidate(a.seed, ticks.independence_tick[q], a.state->iteration, k, j,
                                            a.fits[a.other[k]], a.n_modes, a.d, a.radius, a.ind_points + i * a.d,
                                            a.ind_inside + i);
}

// ------------------------------------------------------------------------------------------- the ticks
// The candidates of a tick for gather_rows: whether candidate i is valid (its point at points + i d)
struct MirrorTick {                  // a candidate a walker (moves.h: mirror_candidate)
    static constexpr int SHARED = 1;
    Chart chart;
    int tick;
    __device__ void setup(const LatentArgs&, double*) const {}
    __device__ bool operator()(const LatentArgs& a, int i, int it, const double*) const {
        return mirror_candidate(a.seed, tick, it, i, chart, a.mirrors, a.n_mirrors, a.x + (size_t)i * a.d, a.d,
                                a.cand + (size_t)i * a.d);
    }
};

struct SliceTick {                   // the walker's point plus the move made ahead (slice_candidate)
    static constexpr int SHARED = 2 * MAX_DIMENSIONS * MAX_DIMENSIONS;
    int g;                           // the place of the tick among the latent slice ticks
    __device__ void setup(const LatentArgs& a, double* chol) const {    // the factors of both halves
        const int dd = a.d * a.d;
        for (int i = threadIdx.x; i < 2 * dd; i += blockDim.x) chol[i] = a.fits[i / dd].whole.chol[i % dd];
        __syncthreads();
    }
    __device__ bool operator()(const LatentArgs& a, int i, int, const double* chol) const {
        const int k = i / a.S, h = a.other[k];
        return slice_candidate(chol + h * a.d * a.d, a.fits[h].whole.ok, a.x + (size_t)k * a.d,
                               a.slice_moves + ((size_t)g * a.K * a.S + i) * a.d, a.d, a.cand + (size_t)i * a.d);
    }
};

// The candidates made ahead, and the walker's count of ellipsoids for accept_moves. No row for a candidate that
// accept_moves cannot take: those of a walker in no ellipsoid, and those whose count of ellipsoids fails the test of
// accept_moves for every count the walker can have by then (n > m and u n >= m, m the largest of the walker's count
// and the counts of the candidates before it). That test does not read the density.
struct IndependenceTick {
    static constexpr int SHARED = 1;
    int q, tick;                     // the place of the tick among the independence ticks, and in the schedule
    __device__ void setup(const LatentArgs&, double*) const {}
    __device__ bool operator()(const LatentArgs& a, int i, int it, const double*) const {
        const int k = i / a.S, j = i % a.S;
        const size_t o = (size_t)q * a.K * a.S;
        const int n_walker = inside_count(a.fits[a.other[k]].modes, a.n_modes, a.x + (size_t)k * a.d, a.d, a.radius);
        if (j == 0) a.inside[k] = n_walker;
        if (!a.ind_valid[o + i] || n_walker == 0) return false;
        const int n = a.ind_inside[o + i];
        int m = n_walker;
        for (int jj = 0; jj < j; jj++) m = max(m, a.ind_inside[o + (size_t)k * a.S + jj]);
        return !(n > m && !(u01(a.seed, 3000 + tick, it, k, j) * n < m));
    }
};

// The candidates of a tick (R of them) and the batch of the valid ones: each takes its row by a warp's atomic and its
// thread copies the point there; the last block to finish publishes the number of rows and sets the counters back.
// The rows are in the order of the blocks' timing, but each value goes back to its candidate (index).
template <class Tick>
__global__ void __launch_bounds__(128) gather_rows(LatentArgs a, Tick tick, int R, const float* points) {
    __shared__ double shared[Tick::SHARED];
    __shared__ int last;
    tick.setup(a, shared);
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32, it = a.state->iteration;
    bool valid = false;
    if (i < R) {
        a.lc[i] = -INFINITY;
        valid = tick(a, i, it, shared);
    }
    const unsigned votes = __ballot_sync(FULL_WARP, valid);
    int base = 0;
    if (lane == 0 && votes) base = atomicAdd(&a.counters[0], __popc(votes));
    base = __shfl_sync(FULL_WARP, base, 0);
    if (valid) {
        const int slot = base + __popc(votes & ((1u << lane) - 1u));
        a.index[slot] = i;
        for (int c = 0; c < a.d; c++) a.rows[(size_t)slot * a.d + c] = points[(size_t)i * a.d + c];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&a.counters[1], 1) == (int)gridDim.x - 1;
    }
    __syncthreads();
    if (last && threadIdx.x == 0) {
        __threadfence();
        *a.count = atomicAdd(&a.counters[0], 0);
        a.counters[0] = 0;
        a.counters[1] = 0;
    }
}

// The walkers' moves of a tick (a thread for each), as CpuMover::move: the mirror move if its candidate is above L*;
// the independence move, Metropolis in turn over the candidates with the counts of ellipsoids; the latent slice move,
// the first candidate above L*
__global__ void accept_moves(LatentArgs a, char kind, int tick, int q, const float* points) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= a.K) return;
    const int S = a.S, d = a.d, it = a.state->iteration;
    const float lstar = a.state->lstar;
    auto take = [&](size_t i) {
        for (int c = 0; c < d; c++) a.x[(size_t)k * d + c] = points[i * d + c];
        a.lx[k] = a.lc[i];
    };
    if (kind == 'M') {
        if (a.lc[k] > lstar) take(k);
    } else if (kind == 'I') {
        const int* n_inside = a.ind_inside + (size_t)q * a.K * S;
        int current = a.inside[k];
        for (int j = 0; j < S; j++) {
            const size_t i = (size_t)k * S + j;
            const int n = n_inside[i];
            if (current > 0 && a.lc[i] > lstar && (n <= current || u01(a.seed, 3000 + tick, it, k, j) * n < current)) {
                take(i);
                current = n;
            }
        }
    } else {
        for (int j = 0; j < S; j++) {
            const size_t i = (size_t)k * S + j;
            if (a.lc[i] > lstar) {
                take(i);
                break;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------- the adaptive blocks
// The budget of blocks of the next iteration: the median over the walkers of their jump (start to end of the
// iteration's moves) whitened by the ellipsoid of half 0 (or 1), over the geometric mean distance of a live point to
// its nearest neighbour in that metric; the median from a histogram of log2 of the ratio in 1/16 of an octave
__device__ __forceinline__ int adapt_half(const LatentArgs& a) {
    return a.fits[0].whole.ok ? 0 : (a.fits[1].whole.ok ? 1 : -1);
}

__device__ __forceinline__ void whiten(const Ellipsoid& e, const float* x, const float* x0, const double* mean, int d,
                                       float* y) {
    double v[MAX_DIMENSIONS];
    for (int i = 0; i < d; i++) {
        double s = (double)x[i] - (x0 ? (double)x0[i] : mean[i]);
        for (int j = 0; j < i; j++) s -= e.chol[i * d + j] * v[j];
        v[i] = s / e.chol[i * d + i];
        y[i] = (float)v[i];
    }
}

__global__ void adapt_white(LatentArgs a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, h = adapt_half(a);
    if (i >= a.N || h < 0) return;
    const Ellipsoid& e = a.fits[h].whole;
    whiten(e, a.live_u + (size_t)i * a.d, nullptr, e.mean, a.d, a.white + (size_t)i * a.d);
}

__global__ void __launch_bounds__(128) adapt_nearest(LatentArgs a) {
    __shared__ float tile[128 * MAX_DIMENSIONS];
    const int i = blockIdx.x * blockDim.x + threadIdx.x, d = a.d;
    float y[MAX_DIMENSIONS];
    for (int c = 0; c < d; c++) y[c] = i < a.N ? a.white[(size_t)i * d + c] : 0.0f;
    float best = INFINITY;
    for (int j0 = 0; j0 < a.N; j0 += 128) {
        __syncthreads();
        for (int q = threadIdx.x; q < 128 * d; q += 128) {
            const int j = j0 + q / d;
            tile[q] = j < a.N ? a.white[(size_t)j * d + q % d] : INFINITY;
        }
        __syncthreads();
        const int nj = min(128, a.N - j0);
        for (int jj = 0; jj < nj; jj++) {
            float r2 = 0.0f;
            for (int c = 0; c < d; c++) {
                const float z = y[c] - tile[jj * d + c];
                r2 += z * z;
            }
            if (r2 > 0.0f && r2 < best) best = r2;
        }
    }
    if (i < a.N) a.log_nn[i] = isfinite(best) ? 0.5f * logf(best) : NAN;
}

__global__ void __launch_bounds__(1024) adapt_budget(LatentArgs a) {
    constexpr int BINS = 256;                    // log2 of the relative jump, 1/16 of an octave from 2^-8 to 2^8
    __shared__ int histogram[BINS];
    __shared__ float sum[1024];
    __shared__ int count[1024];
    const int t = threadIdx.x, h = adapt_half(a), d = a.d;
    if (t < BINS) histogram[t] = 0;
    float s = 0.0f;
    int n = 0;
    for (int i = t; i < a.N; i += 1024) {
        const float v = a.log_nn[i];
        if (isfinite(v)) {
            s += v;
            n++;
        }
    }
    sum[t] = s;
    count[t] = n;
    __syncthreads();
    for (int o = 512; o > 0; o >>= 1) {
        if (t < o) {
            sum[t] += sum[t + o];
            count[t] += count[t + o];
        }
        __syncthreads();
    }
    if (h < 0 || count[0] < 8) return;
    const float log_nn = sum[0] / count[0];      // ln of the geometric mean distance
    for (int k = t; k < a.K; k += 1024) {
        float y[MAX_DIMENSIONS];
        whiten(a.fits[h].whole, a.x + (size_t)k * d, a.live_u + (size_t)(a.K + a.start[k]) * d, nullptr, d, y);
        float r2 = 0.0f;
        for (int c = 0; c < d; c++) r2 += y[c] * y[c];
        const float l2 = r2 > 0.0f ? (0.5f * logf(r2) - log_nn) * 1.4426950f : -1e9f;
        atomicAdd(&histogram[min(BINS - 1, max(0, (int)floorf((l2 + 8.0f) * 16.0f)))], 1);
    }
    __syncthreads();
    if (t == 0) {
        int total = 0;
        for (int b = 0; b < BINS; b++) total += histogram[b];
        if (total < 8) return;
        int c = 0, b = 0;
        for (; b < BINS - 1; b++) {
            c += histogram[b];
            if (2 * c >= total) break;
        }
        LatentState& st = *a.state;
        const double median = exp2((b + 0.5) / 16.0 - 8.0), ratio = log(fmax(median, 1e-6) / a.target);
        st.smooth = isnan(st.smooth) ? ratio : (1.0 - a.smooth) * st.smooth + a.smooth * ratio;
        const double budget = st.smooth > 0.0 ? st.budget / a.factor : st.budget * a.factor;
        st.budget = fmin(fmax(budget, a.min_blocks), (double)a.n_blocks);
        st.jump = median;
    }
}

// The condition of the if node of block j (> 1) of the iteration: the blocks of the budget (latent.h's)
__global__ void block_condition(LatentArgs a, cudaGraphConditionalHandle handle, int j) {
    const int n_blocks = min(a.n_blocks, max((int)a.min_blocks, (int)ceil(a.state->budget - 1e-6)));
    cudaGraphSetConditional(handle, j <= n_blocks ? 1u : 0u);
}

// ------------------------------------------------------------------------------------------- the end of an iteration
// The K new points sorted by their density (bitonic, one block; ties in the order of the walkers), then merged with
// the survivors, which are sorted already: a new point goes before a survivor of the same density, as in the stable
// sort of latent.h, whose live set has the new points first
__global__ void __launch_bounds__(1024) sort_new(LatentArgs a, int P) {
    extern __shared__ float keys[];
    int* order = reinterpret_cast<int*>(keys + P);
    const int t = threadIdx.x, K = a.K;
    for (int i = t; i < P; i += 1024) {
        keys[i] = i < K ? a.lx[i] : INFINITY;
        order[i] = i;
    }
    __syncthreads();
    for (int size = 2; size <= P; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < P; i += 1024) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = (i & size) == 0;
                    const float x = keys[i], y = keys[j];
                    const bool swap = up ? (x > y || (x == y && order[i] > order[j]))
                                         : (x < y || (x == y && order[i] < order[j]));
                    if (swap) {
                        keys[i] = y;
                        keys[j] = x;
                        const int o = order[i];
                        order[i] = order[j];
                        order[j] = o;
                    }
                }
            }
            __syncthreads();
        }
    for (int i = t; i < K; i += 1024) {
        a.new_l[i] = keys[i];
        a.new_index[i] = order[i];
    }
}

__global__ void merge_new(LatentArgs a) {
    const int N = a.N, K = a.K, d = a.d, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* survivors = a.live_l + K;
    int lo = 0, hi, rank;
    const float* from;
    float key;
    if (i < K) {                     // new point i of the sorted ones: after the survivors below it
        key = a.new_l[i];
        from = a.x + (size_t)a.new_index[i] * d;
        hi = N - K;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (survivors[mid] < key) lo = mid + 1;
            else hi = mid;
        }
        rank = i + lo;
    } else {                         // a survivor: after the new points below it or equal
        key = survivors[i - K];
        from = a.live_u + (size_t)i * d;
        hi = K;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (a.new_l[mid] <= key) lo = mid + 1;
            else hi = mid;
        }
        rank = (i - K) + lo;
    }
    for (int c = 0; c < d; c++) a.next_u[(size_t)rank * d + c] = from[c];
    a.next_l[rank] = key;
}

__global__ void copy_live(LatentArgs a) {
    const size_t n = (size_t)a.N * a.d;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        a.live_u[i] = a.next_u[i];
        if (i < (size_t)a.N) a.live_l[i] = a.next_l[i];
    }
}

// The stopping rule (latent.h's: the live points' share of the evidence; at most max_iter iterations), and the
// condition of the while node; after an iteration (count), its count first
__global__ void stopping_rule(LatentArgs a, cudaGraphConditionalHandle handle, int count) {
    __shared__ double partial[32];
    const int t = threadIdx.x, N = a.N;
    const double top = a.live_l[N - 1];
    double s = 0.0;
    for (int i = t; i < N; i += 32) s += exp((double)a.live_l[i] - top);
    partial[t] = s;
    __syncwarp();
    if (t == 0) {
        double total = 0.0;
        for (int i = 0; i < 32; i++) total += partial[i];
        LatentState& st = *a.state;
        if (count) st.iteration++;
        const double live = top + log(total) - log((double)N) + st.log_x;
        const bool go = st.iteration < a.max_iter && log_add(st.log_z, live) - st.log_z > a.dlogz;
        cudaGraphSetConditional(handle, go ? 1u : 0u);
    }
}

// ------------------------------------------------------------------------------------------- the graph
// The moves of an iteration: the head, then n_blocks blocks (latent.h's; no mirror moves without mirror planes)
inline std::string latent_schedule(std::string head, std::string block, int n_blocks, int n_mirrors) {
    if (n_mirrors == 0) {
        head.erase(std::remove(head.begin(), head.end(), 'M'), head.end());
        block.erase(std::remove(block.begin(), block.end(), 'M'), block.end());
    }
    std::string schedule = head;
    for (int b = 0; b < n_blocks; b++) schedule += block;
    return schedule;
}

// The memory of a stage on the device, from take(bytes): returns false if some could not be had
template <class Take>
bool latent_memory(LatentArgs& a, int n_slice, int n_independence, Take take) {
    const size_t N = a.N, K = a.K, M = N - K, S = a.S, d = a.d, KS = K * S;
    bool ok = true;
    auto get = [&](auto*& p, size_t n) {
        void* q = take(sizeof(*p) * std::max<size_t>(n, 1));
        ok = ok && q;
        p = static_cast<std::remove_reference_t<decltype(p)>>(q);
    };
    get(a.state, 1);
    get(a.next_u, N * d);
    get(a.next_l, N);
    get(a.half, M);
    get(a.members, 2 * M);
    get(a.n_members, 2);
    get(a.fits, 2);
    get(a.masked, 2 * M * d);
    get(a.label, 2 * M);
    get(a.start, K);
    get(a.other, K);
    get(a.inside, K);
    get(a.x, K * d);
    get(a.lx, K);
    get(a.cand, KS * d);
    get(a.lc, KS);
    get(a.slice_moves, n_slice * KS * d);
    get(a.chi, CHI_SERIES);
    get(a.ind_points, n_independence * KS * d);
    get(a.ind_valid, n_independence * KS);
    get(a.ind_inside, n_independence * KS);
    get(a.rows, KS * d);
    get(a.index, KS);
    get(a.count, 1);
    get(a.counters, 2);
    get(a.new_l, K);
    get(a.new_index, K);
    get(a.white, N * d);
    get(a.log_nn, N);
    return ok;
}

// The streams of the graph's capture: the iterations (one level above the least priority), the side streams of the
// moves made ahead (the least), the bodies of the blocks; and the events of the side streams' fork and join
struct LatentStreams {
    cudaStream_t main = nullptr, body = nullptr, blocks = nullptr, side[2] = {nullptr, nullptr};
    cudaEvent_t fork[2] = {nullptr, nullptr}, join[2] = {nullptr, nullptr};

    bool make() {
        if (main) return true;
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        const int above = greatest < least ? least - 1 : least;
        bool ok = cudaStreamCreateWithPriority(&main, cudaStreamNonBlocking, above) == cudaSuccess
                  && cudaStreamCreateWithPriority(&body, cudaStreamNonBlocking, above) == cudaSuccess
                  && cudaStreamCreateWithPriority(&blocks, cudaStreamNonBlocking, above) == cudaSuccess;
        for (int i = 0; i < 2; i++)
            ok = ok && cudaStreamCreateWithPriority(&side[i], cudaStreamNonBlocking, least) == cudaSuccess
                 && cudaEventCreateWithFlags(&fork[i], cudaEventDisableTiming) == cudaSuccess
                 && cudaEventCreateWithFlags(&join[i], cudaEventDisableTiming) == cudaSuccess;
        return ok;
    }
};

// A conditional node (an if or while node, with its handle) after the work captured on stream so far; the capture of
// its body starts on body_stream. Returns false if it could not be made.
inline bool begin_conditional(cudaStream_t stream, cudaStream_t body_stream, cudaGraphConditionalNodeType type,
                              cudaGraphConditionalHandle handle) {
    cudaStreamCaptureStatus status;
    cudaGraph_t graph;
    const cudaGraphNode_t* dependencies;
    size_t n_dependencies;
#if CUDART_VERSION >= 13000
    if (cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &dependencies, nullptr, &n_dependencies)
        != cudaSuccess)
        return false;
#else
    if (cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, &graph, &dependencies, nullptr, &n_dependencies)
        != cudaSuccess)
        return false;
#endif
    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = type;
    params.conditional.size = 1;
    cudaGraphNode_t node;
#if CUDART_VERSION >= 13000
    if (cudaGraphAddNode(&node, graph, dependencies, nullptr, n_dependencies, &params) != cudaSuccess) return false;
    if (cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies) != cudaSuccess)
        return false;
#else
    if (cudaGraphAddNode(&node, graph, dependencies, n_dependencies, &params) != cudaSuccess) return false;
    if (cudaStreamUpdateCaptureDependencies(stream, &node, 1, cudaStreamSetCaptureDependencies) != cudaSuccess)
        return false;
#endif
    return cudaStreamBeginCaptureToGraph(body_stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                         cudaStreamCaptureModeRelaxed) == cudaSuccess;
}

// A handle of the graph captured on stream
inline bool capture_handle(cudaStream_t stream, cudaGraphConditionalHandle* handle) {
    cudaStreamCaptureStatus status;
    cudaGraph_t graph;
#if CUDART_VERSION >= 13000
    if (cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, nullptr, nullptr, nullptr) != cudaSuccess)
        return false;
#else
    if (cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, &graph, nullptr, nullptr, nullptr) != cudaSuccess)
        return false;
#endif
    return cudaGraphConditionalHandleCreate(handle, graph, 0u, 0u) == cudaSuccess;
}

// One stage of the sampler (latent_stage of latent.h) on the device: a has the settings and the memory (latent_memory),
// with live_u, live_l, dead_u and dead_l those of the caller; u0, l0 and log_x0 are on the device. density(stream, rows,
// count, index, max_rows, out) puts the launch of the density of a batch of rows (out[index[j]] for row j < *count).
// head and block are latent.h's (without mirror moves when there are no mirror planes); adapt: adaptive blocks, from
// initial_blocks. The graph is launched on stream; the number of iterations goes to iterations (on the device).
template <class Density>
bool latent_stage_gpu(cudaStream_t stream, LatentArgs a, const Chart& chart, std::string head, std::string block,
                      bool adapt, double initial_blocks, const float* u0, const float* l0, const float* log_x0,
                      int* iterations, Density density) {
    static LatentStreams streams;
    if (!streams.make()) return false;
    const std::string schedule = latent_schedule(head, block, a.n_blocks, a.n_mirrors);
    if (a.n_mirrors == 0) {
        head.erase(std::remove(head.begin(), head.end(), 'M'), head.end());
        block.erase(std::remove(block.begin(), block.end(), 'M'), block.end());
    }
    AheadTicks ticks = {};
    std::vector<int> place(schedule.size(), 0);
    for (int t = 0; t < (int)schedule.size(); t++) {
        if (schedule[t] == 'G') {
            if (ticks.n_slice == 64) return false;
            place[t] = ticks.n_slice;
            ticks.slice_tick[ticks.n_slice++] = t;
        } else if (schedule[t] == 'I') {
            if (ticks.n_independence == 64) return false;
            place[t] = ticks.n_independence;
            ticks.independence_tick[ticks.n_independence++] = t;
        }
    }
    const int K = a.K, KS = a.K * a.S, W = AHEAD_BLOCK / a.S;
    int P = 1;
    while (P < K) P <<= 1;
    const size_t sort_bytes = (size_t)P * (sizeof(float) + sizeof(int)), ahead_bytes = slice_ahead_bytes(a.S);
    bool ok = cudaFuncSetAttribute(sort_new, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sort_bytes) == cudaSuccess
              && cudaFuncSetAttribute(slice_moves_ahead, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ahead_bytes)
                     == cudaSuccess
              && cudaFuncSetAttribute(sort_live, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(sizeof(float) * a.N))
                     == cudaSuccess;
    if (!ok) return false;

    // a tick on stream s: the candidates and their batch, the density, the walkers' moves
    auto put_tick = [&](cudaStream_t s, int t) {
        const char kind = schedule[t];
        const int R = kind == 'M' ? K : KS, blocks = (R + 127) / 128;
        const float* points = a.cand;
        if (kind == 'M') {
            gather_rows<<<blocks, 128, 0, s>>>(a, MirrorTick{chart, t}, R, points);
        } else if (kind == 'G') {
            gather_rows<<<blocks, 128, 0, s>>>(a, SliceTick{place[t]}, R, points);
        } else {
            points = a.ind_points + (size_t)place[t] * KS * a.d;
            gather_rows<<<blocks, 128, 0, s>>>(a, IndependenceTick{place[t], t}, R, points);
        }
        density(s, a.rows, a.count, a.index, R, a.lc);
        accept_moves<<<(K + 127) / 128, 128, 0, s>>>(a, kind, t, kind == 'I' ? place[t] : 0, points);
    };

    static double series[CHI_SERIES];             // the series of the chi CDF (host memory that outlives the copy)
    chi_series(a.d, series);
    cudaMemcpyAsync(a.chi, series, sizeof(series), cudaMemcpyHostToDevice, stream);
    cudaStream_t main = streams.main, body = streams.body;
    if (cudaStreamBeginCapture(main, cudaStreamCaptureModeRelaxed) != cudaSuccess) return false;
    StageBuffers sort{a.N, K, a.d, 0, 0, 0.0, 0, const_cast<float*>(u0), const_cast<float*>(l0), a.live_u, a.live_l};
    sort_live<<<(a.N + 31) / 32, SORT_THREADS, sizeof(float) * a.N, main>>>(sort);
    start_latent<<<1, 1, 0, main>>>(a.state, log_x0, adapt ? initial_blocks : (double)a.n_blocks);
    cudaMemsetAsync(a.counters, 0, 2 * sizeof(int), main);
    cudaGraphConditionalHandle loop;
    ok = capture_handle(main, &loop);
    if (ok) stopping_rule<<<1, 32, 0, main>>>(a, loop, 0);
    ok = ok && begin_conditional(main, body, cudaGraphCondTypeWhile, loop);
    if (ok) {
        // the body: an iteration
        begin_iteration<<<1, 1024, 0, body>>>(a);
        fit_halves<<<2, 1024, 0, body>>>(a);
        if (ticks.n_slice) {             // after the fit of the halves, so that the blocks of the fits go first
            cudaEventRecord(streams.fork[0], body);
            cudaStreamWaitEvent(streams.side[0], streams.fork[0], 0);
            slice_moves_ahead<<<ticks.n_slice * ((K + W - 1) / W), AHEAD_BLOCK, ahead_bytes, streams.side[0]>>>(a, ticks);
            cudaEventRecord(streams.join[0], streams.side[0]);
        }
        fit_modes<<<2, 1024, 0, body>>>(a);
        if (ticks.n_independence) {
            cudaEventRecord(streams.fork[1], body);
            cudaStreamWaitEvent(streams.side[1], streams.fork[1], 0);
            const size_t n = (size_t)ticks.n_independence * KS;
            independence_ahead<<<(unsigned)((n + 127) / 128), 128, 0, streams.side[1]>>>(a, ticks);
            cudaEventRecord(streams.join[1], streams.side[1]);
        }
        const int n_first = (int)(head.size() + block.size());
        bool joined[2] = {ticks.n_slice == 0, ticks.n_independence == 0};
        auto join = [&](int which) {
            if (!joined[which]) cudaStreamWaitEvent(body, streams.join[which], 0);
            joined[which] = true;
        };
        if (adapt && a.n_blocks > 1) {
            // the head and the first block, then block j in an if node whose condition is the budget; the moves made
            // ahead joined before them
            join(0);
            join(1);
            // the head and the first block in an if node too, whose condition is always true, as the reference design
            // builds them: a tick that forks to a side stream (the density's) is then captured inside a body whose capture
            // ends before the next begins, so that the side stream is not left in the capture of the iteration
            for (int j = 1; j <= a.n_blocks && ok; j++) {
                cudaGraphConditionalHandle handle;
                ok = capture_handle(body, &handle);
                if (!ok) break;
                block_condition<<<1, 1, 0, body>>>(a, handle, j);
                ok = begin_conditional(body, streams.blocks, cudaGraphCondTypeIf, handle);
                if (!ok) break;
                const int t0 = j == 1 ? 0 : n_first + (j - 2) * (int)block.size();
                for (int t = t0; t < n_first + (j - 1) * (int)block.size(); t++) put_tick(streams.blocks, t);
                cudaGraph_t got;
                ok = cudaStreamEndCapture(streams.blocks, &got) == cudaSuccess;
            }
            adapt_white<<<(a.N + 127) / 128, 128, 0, body>>>(a);
            adapt_nearest<<<(a.N + 127) / 128, 128, 0, body>>>(a);
            adapt_budget<<<1, 1024, 0, body>>>(a);
        } else {
            for (int t = 0; t < (int)schedule.size(); t++) {    // each kind's moves joined before its first tick
                if (schedule[t] == 'G') join(0);
                if (schedule[t] == 'I') join(1);
                put_tick(body, t);
            }
            join(0);
            join(1);
        }
        sort_new<<<1, 1024, sort_bytes, body>>>(a, P);
        merge_new<<<(a.N + 255) / 256, 256, 0, body>>>(a);
        copy_live<<<128, 256, 0, body>>>(a);
        stopping_rule<<<1, 32, 0, body>>>(a, loop, 1);
        cudaGraph_t got;
        ok = cudaStreamEndCapture(body, &got) == cudaSuccess && ok;
    }
    cudaGraph_t graph = nullptr;
    ok = cudaStreamEndCapture(main, &graph) == cudaSuccess && ok;
    cudaGraphExec_t exec = nullptr;
    ok = ok && cudaGraphInstantiateWithFlags(&exec, graph, cudaGraphInstantiateFlagUseNodePriority) == cudaSuccess
         && cudaGraphLaunch(exec, stream) == cudaSuccess;
    if (exec) cudaGraphExecDestroy(exec);                   // freed when the launch completes
    if (graph) cudaGraphDestroy(graph);
    if (ok) cudaMemcpyAsync(iterations, &a.state->iteration, sizeof(int), cudaMemcpyDeviceToDevice, stream);
    return ok;
}

}  // namespace gwsl
