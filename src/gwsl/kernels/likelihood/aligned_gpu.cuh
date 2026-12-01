// The DE stage on the GPU in stages: the walkers of a block of threads (a group) take their moves together, in rounds
// in which each step of the density is spread over the threads in the way that suits it, with shared memory between
// the steps:
//
//   scalar  a thread is a candidate point (a slot): the phase part of the waveform's set-up (warp 0), its amplitude
//           part (warp 1), the chart and the prior (warp 2), the detectors' responses (warp 3)
//   edges   a warp is a slot, and its threads hold consecutive edges of the bins: the waveform at the edges, the
//           linear-free shift, the phasors and the bins of each detector, and the sums of the calibration's local basis
//   solve   a thread is a block (detector, amplitude or phase) of a slot's calibration marginal (marginal.h:
//           band_solve); then a thread for each walker takes its moves (accept) and its next candidates (propose)
//
// with a barrier after each. A walker has CANDIDATES slots. With three, they are its next move inside the unit cube
// (slot 0), and the move after it from the point before (slot 1: the next move if slot 0 is rejected) and from the
// point of slot 0 (slot 2: if it is accepted), so that a round takes two moves of its chain. A move outside the cube is
// rejected without an evaluation, as in de.h. Move q of a walker is draw q of its counter-based stream, which a service
// warp draws while the others compute the edges, so the chain is that of the walker's loop in cpu.cc and only the order
// of the evaluations differs.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

#include "density/density.h"
#include "samplers/stage.h"

namespace gwsl {

constexpr unsigned FULL_WARP = 0xffffffffu;
constexpr int QUEUE = 16;              // the moves of a walker drawn ahead of it
constexpr int LOCAL_NODES = 10;        // the nodes of the marginal in the local basis
constexpr int SUM_THREADS = 3;         // the threads that share the sums of a B-spline
constexpr int WINDOW = 6;              // the B-splines of a thread's window (the window form of the local basis's sums)

// The tables of the calibration in the local basis of the B-splines (marginal.h: band_solve), made on the host
struct LocalCalibration {
    std::vector<int> first;         // (n_detectors, n_bins): the first B-spline that does not vanish in the bin
    std::vector<float> weights;     // (n_detectors, n_bins, BAND): the B-splines first .. first + 3 at the bin
    float precision[MAX_DETECTORS][2][MAX_NODES][BAND];   // A^T Sigma^-1 A of each block: (j, j + k), k = 0 .. 3
    float node_map[MAX_DETECTORS][2][MAX_NODES][5];       // A_(k, k - 2 .. k + 2) / sigma_k
    float log_variance_sum;         // ln det Sigma - 2 n_blocks ln |det A|
};

// The cubic B-splines at x that do not vanish there (the last interval includes its end; x outside the knots
// extrapolates the end intervals, as the spline does); returns the first of them
inline int bsplines_at(const double* knots, int n, double x, double* out) {
    int mu = 3;
    while (mu < n - 1 && x >= knots[mu + 1]) mu++;
    out[0] = 1.0;
    for (int d = 1; d <= 3; d++) {                 // de Boor's recursion
        double saved = 0.0;
        for (int r = 0; r < d; r++) {
            double right = knots[mu + r + 1] - x, left = x - knots[mu + 1 + r - d], q = out[r] / (right + left);
            out[r] = saved + right * q;
            saved = left * q;
        }
        out[d] = saved;
    }
    return mu - 3;
}

// The tables of the local basis from those of the likelihood (on the host, after finish_tables); false if the basis
// of the tables is not such a spline (then the node basis is used)
inline bool local_calibration(const Tables& t, LocalCalibration& out) {
    const int n = t.n_nodes, nb = t.n_active - 1;
    if (n < 5 || n > MAX_NODES) return false;
    double knots[MAX_NODES + 4], A[MAX_NODES][MAX_NODES] = {}, values[BAND];
    for (int i = 0; i < 4; i++) {
        knots[i] = 0.0;
        knots[n + i] = (double)(n - 1);
    }
    for (int i = 4; i < n; i++) knots[i] = (double)(i - 2);
    for (int k = 0; k < n; k++) {                  // the nodes are at 0 .. n - 1 in these units
        int j0 = bsplines_at(knots, n, (double)k, values);
        for (int i = 0; i < BAND; i++) A[k][j0 + i] = values[i];
        for (int j = 0; j < n; j++)
            if ((j < k - 2 || j > k + 2) && A[k][j] != 0.0) return false;
    }
    out.first.assign((size_t)t.n_detectors * t.n_bins, 0);
    out.weights.assign((size_t)t.n_detectors * t.n_bins * BAND, 0.0f);
    for (int d = 0; d < t.n_detectors; d++)
        for (int b = 0; b < nb; b++) {
            const float* s = t.basis + ((size_t)d * t.n_bins + b) * n;
            double x = 0.0, B[MAX_NODES];
            for (int k = 0; k < n; k++) x += (double)k * (double)s[k];      // the spline through the node numbers
            int j0 = bsplines_at(knots, n, x, values);
            for (int j = 0; j < n; j++) {
                B[j] = 0.0;
                for (int k = 0; k < n; k++) B[j] += (double)s[k] * A[k][j];
                bool inside = j >= j0 && j < j0 + BAND;
                if (!inside && std::fabs(B[j]) > 1e-5) return false;
                if (inside && std::fabs(B[j] - values[j - j0]) > 1e-5) return false;
            }
            out.first[(size_t)d * t.n_bins + b] = j0;
            for (int i = 0; i < BAND; i++) out.weights[((size_t)d * t.n_bins + b) * BAND + i] = (float)B[j0 + i];
        }
    double log_variances = 0.0;
    std::memset(out.precision, 0, sizeof(out.precision));
    std::memset(out.node_map, 0, sizeof(out.node_map));
    for (int d = 0; d < t.n_detectors; d++)
        for (int part = 0; part < 2; part++) {
            const float* s2 = t.variances + (2 * d + part) * n;
            for (int j = 0; j < n; j++)
                for (int l = j; l < n; l++) {
                    double p = 0.0;
                    for (int k = 0; k < n; k++) p += A[k][l] * A[k][j] / (double)s2[k];
                    if (l - j < BAND) out.precision[d][part][j][l - j] = (float)p;
                    else if (p != 0.0) return false;
                }
            for (int k = 0; k < n; k++) {
                log_variances += std::log((double)s2[k]);
                for (int i = 0; i < 5; i++) {
                    int j = k - 2 + i;
                    out.node_map[d][part][k][i] = (j >= 0 && j < n) ? (float)(A[k][j] / std::sqrt((double)s2[k])) : 0.0f;
                }
            }
        }
    double log_det = 0.0;                          // ln |det A|, by elimination with partial pivoting
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++)
            if (std::fabs(A[r][c]) > std::fabs(A[p][c])) p = r;
        if (A[p][c] == 0.0) return false;
        for (int j = 0; j < n; j++) std::swap(A[c][j], A[p][j]);
        log_det += std::log(std::fabs(A[c][c]));
        for (int r = c + 1; r < n; r++) {
            double f = A[r][c] / A[c][c];
            for (int j = c; j < n; j++) A[r][j] -= f * A[c][j];
        }
    }
    out.log_variance_sum = (float)(log_variances - 2.0 * (2 * t.n_detectors) * log_det);
    return true;
}


__device__ __forceinline__ float warp_total(float x) {
    for (int o = 16; o > 0; o /= 2) x += __shfl_xor_sync(FULL_WARP, x, o);
    return x;
}

// The tables of the staged form on the device. The records of the edges and the bins are in the order in which the
// threads of a warp read them: thread l holds the edges l epl .. (l + 1) epl - 1 and the bins that start there, and the
// record of its j-th edge is at place 32 j + l, so that the threads read consecutive records in each step. The places
// beyond the active edges hold the last of them with no weight.
struct StageTables {
    int epl, places;                   // the edges of a thread, and 32 epl
    float f_max;                       // the highest frequency of the edges
    int calibration;                   // 1: the calibration marginal, in the local basis
    int shared_basis;                  // 1: the detectors have the same local basis (its tables are detector 0's)
    int at_once;                       // the detectors whose bins a slot's scratch holds: all (shared basis), or one
    int window;                        // 1: the sums of the local basis in the window form (many edges a thread)
    float log_variance_sum;            // of the local basis
    const float4* edges;               // (3, places): the powers of f (two records, N_POWERS), and 1 / A_fid, the phase
                                       // of the fiducial, 2 pi f and the weight of the edge in the linear-free shift
    const float4* bins;                // (n_detectors, 2, places): the bin that starts at the edge, as the reference
                                       // design has it: its part of <d | h> before the detector's factor is
                                       // alpha r_b + beta r_b+1 (alpha, beta complex: the first record), its part of
                                       // <h | h> U- |r_b|^2 + U+ |r_b+1|^2 + V Re(r_b conj(r_b+1)) (the second, whose
                                       // last value is 2 pi f of the edge)
    const float4* weights;             // (n_detectors, nodes, places): B-splines j .. j + 3 at bin b, zero beyond
    const int4* ranges;                // (n_detectors, nodes): the bins [lo, hi) in which B-spline j does not vanish
    // the window form, as the reference design has it for many edges a thread: thread l adds its bins' parts into the
    // sums of a window of WINDOW B-splines first .. first + WINDOW - 1, in registers
    const float4* window_weights;      // (n_detectors, places, 2): the window's B-splines at the bin, by place
    const int4* window_first;          // (n_detectors, 32): the first B-spline of thread l's window
    const int4* window_lanes;          // (n_detectors, nodes): the threads [la, lb) whose windows hold B-spline j
    const float* precision;            // (n_detectors, 2, nodes, BAND): the prior's band in the local basis
    const float* node_map;             // (n_detectors, 2, nodes, 5)
};

// The tables of the staged form on the host, in one buffer of 16-byte records; false if the calibration's basis is not
// the spline of the local basis
struct StageTablesHost {
    std::vector<float4> data;
    size_t edges, bins, weights, ranges, window_weights, window_first, window_lanes, precision, node_map;
    StageTables t;
};

// host: the tables of the likelihood (finish_tables, fill_powers) with host copies of the edges, widths, bins, basis
// and variances
inline bool stage_tables(const Tables& host, StageTablesHost& out) {
    const int ne = host.n_active, nd = host.n_detectors, n = host.n_nodes;
    StageTables& s = out.t;
    s.epl = (ne + 31) / 32;
    s.places = 32 * s.epl;
    s.calibration = n > 0;
    LocalCalibration local;
    if (s.calibration && (n != LOCAL_NODES || !local_calibration(host, local))) return false;
    s.log_variance_sum = s.calibration ? local.log_variance_sum : 0.0f;
    s.f_max = 0.0f;
    const int P = s.places, nb = ne - 1;
    auto& d = out.data;
    d.clear();
    auto take = [&](size_t records) {
        size_t at = d.size();
        d.resize(at + records, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return at;
    };
    out.edges = take(3 * (size_t)P);
    for (int e = 0; e < P; e++) {
        const int place = 32 * (e % s.epl) + e / s.epl;
        const int from = e < ne ? e : ne - 1;                    // beyond the active edges: the last one, no weight
        const float* p = host.powers + N_POWERS * from;
        const float* x = host.edges + 4 * from;
        float4* r = &d[out.edges];
        r[place] = make_float4(p[0], p[1], p[2], p[3]);
        r[P + place] = make_float4(p[4], p[5], p[6], 0.0f);
        r[2 * P + place] = make_float4(e < ne ? x[1] : 0.0f, e < ne ? x[2] : 0.0f, (2.0f * PI) * x[0], e < ne ? x[3] : 0.0f);
        s.f_max = fmaxf(s.f_max, x[0]);
    }
    out.bins = take(2 * (size_t)nd * P);
    for (int det = 0; det < nd; det++)
        for (int place = 0; place < P; place++) d[out.bins + (size_t)(2 * det + 1) * P + place].w = d[out.edges + 2 * P + place].z;
    for (int det = 0; det < nd; det++)
        for (int b = 0; b < nb; b++) {
            const int place = 32 * (b % s.epl) + b / s.epl;
            // with r0 = (r_b + r_b+1) / 2 and r1 = (r_b+1 - r_b) / width, the bin's terms r0 A0 + r1 A1 and
            // B0 |r0|^2 + 2 B1 Re(r0 conj(r1)) + B2 |r1|^2 (bin_terms) in the values at the edges
            const float* y = host.bins + 7 * ((size_t)det * host.n_bins + b);
            const double iw = 1.0 / (double)host.widths[b], a0r = y[0], a0i = y[1], a1r = y[2], a1i = y[3];
            const double B0 = y[4], B1 = y[5], B2 = y[6];
            d[out.bins + (size_t)(2 * det) * P + place] =
                make_float4((float)(0.5 * a0r - iw * a1r), (float)(0.5 * a0i - iw * a1i), (float)(0.5 * a0r + iw * a1r),
                            (float)(0.5 * a0i + iw * a1i));
            d[out.bins + (size_t)(2 * det + 1) * P + place] =
                make_float4((float)(0.25 * B0 - iw * B1 + iw * iw * B2), (float)(0.25 * B0 + iw * B1 + iw * iw * B2),
                            (float)(0.5 * B0 - 2.0 * iw * iw * B2), d[out.edges + 2 * P + place].z);
        }
    out.weights = take(s.calibration ? (size_t)nd * n * P : 0);
    out.ranges = take(s.calibration ? (size_t)nd * n : 0);
    s.window = s.calibration && s.epl > 2;
    out.window_weights = take(s.window ? (size_t)nd * P * 2 : 0);
    out.window_first = take(s.window ? (size_t)nd * 32 : 0);
    out.window_lanes = take(s.window ? (size_t)nd * n : 0);
    out.precision = take(s.calibration ? (size_t)nd * 2 * n * BAND / 4 : 0);
    out.node_map = take(s.calibration ? ((size_t)nd * 2 * n * 5 + 3) / 4 : 0);
    // whether each detector's basis is that of the one before
    s.shared_basis = s.calibration && std::equal(local.first.begin() + host.n_bins, local.first.end(), local.first.begin())
                     && std::equal(local.weights.begin() + (size_t)host.n_bins * BAND, local.weights.end(),
                                   local.weights.begin());
    s.at_once = 1;
    if (s.calibration) {
        for (int det = 0; det < nd; det++) {
            int lo[MAX_NODES], hi[MAX_NODES];
            for (int j = 0; j < n; j++) lo[j] = nb, hi[j] = 0;
            for (int b = 0; b < nb; b++) {
                const int j0 = local.first[(size_t)det * host.n_bins + b];
                const float* w = &local.weights[((size_t)det * host.n_bins + b) * BAND];
                for (int i = 0; i < BAND; i++) {
                    const int j = j0 + i;
                    float v[BAND] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int k = 0; i + k < BAND; k++) v[k] = w[i + k];
                    d[out.weights + ((size_t)det * n + j) * P + b] = make_float4(v[0], v[1], v[2], v[3]);
                    lo[j] = std::min(lo[j], b);
                    hi[j] = std::max(hi[j], b + 1);
                }
            }
            for (int j = 0; j < n; j++) {
                int4 range = make_int4(lo[j] < hi[j] ? lo[j] : 0, lo[j] < hi[j] ? hi[j] : 0, 0, 0);
                std::memcpy(&d[out.ranges + (size_t)det * n + j], &range, sizeof(range));
            }
            if (!s.window) continue;
            // the windows: a thread's bins must need at most WINDOW B-splines, else the form is not used
            int la[MAX_NODES], lb[MAX_NODES];
            for (int j = 0; j < n; j++) la[j] = 32, lb[j] = 0;
            int4* first = reinterpret_cast<int4*>(&d[out.window_first + (size_t)det * 32]);
            for (int l = 0; l < 32; l++) {
                int w_lo = n, w_hi = -1;
                for (int b = l * s.epl; b < std::min((l + 1) * s.epl, nb); b++) {
                    const int j0 = local.first[(size_t)det * host.n_bins + b];
                    w_lo = std::min(w_lo, j0);
                    w_hi = std::max(w_hi, j0 + BAND - 1);
                }
                first[l] = make_int4(0, 0, 0, 0);
                if (w_hi < 0) continue;                          // a thread without bins
                if (w_hi - w_lo >= WINDOW) s.window = 0;
                w_lo = std::min(w_lo, n - WINDOW);
                first[l].x = w_lo;
                for (int j = w_lo; j < w_lo + WINDOW; j++) la[j] = std::min(la[j], l), lb[j] = std::max(lb[j], l + 1);
                for (int b = l * s.epl; b < std::min((l + 1) * s.epl, nb); b++) {
                    const int j0 = local.first[(size_t)det * host.n_bins + b], place = 32 * (b % s.epl) + b / s.epl;
                    const float* w = &local.weights[((size_t)det * host.n_bins + b) * BAND];
                    float v[2 * 4] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int i = 0; i < BAND; i++)
                        if (j0 + i - w_lo >= 0 && j0 + i - w_lo < WINDOW) v[j0 + i - w_lo] = w[i];
                    d[out.window_weights + ((size_t)det * P + place) * 2] = make_float4(v[0], v[1], v[2], v[3]);
                    d[out.window_weights + ((size_t)det * P + place) * 2 + 1] = make_float4(v[4], v[5], v[6], v[7]);
                }
            }
            int4* lanes = reinterpret_cast<int4*>(&d[out.window_lanes + (size_t)det * n]);
            for (int j = 0; j < n; j++) lanes[j] = lb[j] > la[j] ? make_int4(la[j], lb[j], 0, 0) : make_int4(0, 0, 0, 0);
        }
        std::memcpy(&d[out.precision], local.precision, sizeof(float) * nd * 2 * n * BAND);
        std::memcpy(&d[out.node_map], local.node_map, sizeof(float) * nd * 2 * n * 5);
    }
    return true;
}

// The pointers of the device's copy of the buffer (base)
inline void stage_pointers(StageTablesHost& h, const float4* base) {
    h.t.edges = base + h.edges;
    h.t.bins = base + h.bins;
    h.t.weights = base + h.weights;
    h.t.ranges = reinterpret_cast<const int4*>(base + h.ranges);
    h.t.window_weights = base + h.window_weights;
    h.t.window_first = reinterpret_cast<const int4*>(base + h.window_first);
    h.t.window_lanes = reinterpret_cast<const int4*>(base + h.window_lanes);
    h.t.precision = reinterpret_cast<const float*>(base + h.precision);
    h.t.node_map = reinterpret_cast<const float*>(base + h.node_map);
}

// ------------------------------------------------------------------------------------------- the state of a group
// NW walkers with CANDIDATES slots each, and EDGE_WARPS warps that take the slots in turn in the edge stage; a service
// warp after them
template <int NW, int CANDIDATES, int EDGE_WARPS = NW * CANDIDATES>
struct Group {
    static constexpr int WALKERS = NW, SLOTS = NW * CANDIDATES, EDGES = EDGE_WARPS, WARPS = EDGE_WARPS + 1;
    static_assert(WARPS >= 4 && EDGE_WARPS <= SLOTS, "the scalar stage needs four warps (the service warp may be one)");
    static_assert(SLOTS <= 32, "a thread of the scalar stage is a slot");
    // the scalar stage's results, by slot: the parts of the set-up, the chart, and the responses at the time before
    // the linear-free shift with their derivatives in the sidereal time
    Waveform phase[SLOTS], amplitude[SLOTS];
    MassPowers powers[SLOTS];
    ChartPoint point[SLOTS];
    Response response[SLOTS][MAX_DETECTORS][2];
    // the edge stage's: z (Re, Im), <h | h>, and 1 if the point is inside the prior; the sums of the local basis
    float4 sums[SLOTS];
    float4 factor[SLOTS][MAX_DETECTORS];     // the detectors' factors f (Re, Im) and |f|^2
    float4 local[SLOTS][MAX_DETECTORS][LOCAL_NODES][2];
    // the solve stage's
    BlockSums blocks[SLOTS][2 * MAX_DETECTORS];
    float worst[SLOTS][2 * MAX_DETECTORS];
    float out[SLOTS];
    // the candidates, and the move of each
    float candidate[SLOTS][MAX_DIMENSIONS];
    int has[SLOTS], move_of[SLOTS];
    // the chains: the points, their densities, the moves taken, the moves drawn, and whether the chain is done
    float x[NW][MAX_DIMENSIONS], lx[NW];
    int done[NW], ready[NW], finished[NW];
    DrawnMove queue[NW][QUEUE];
};

// The shared memory of a group: its state, then the scratch of each slot (the ratio and phase difference of the edges,
// and the bins of a detector)
GWSL_HD size_t slot_scratch_bytes(const StageTables& s) {
    return (size_t)s.places * sizeof(float2)
           + (s.window ? (size_t)32 * WINDOW * 2 * sizeof(float4) : (size_t)s.places * s.at_once * sizeof(float4));
}

template <class G>
GWSL_HD size_t group_bytes(const StageTables& s) {
    return (sizeof(G) + 15) / 16 * 16 + (size_t)G::EDGES * slot_scratch_bytes(s);
}

#ifdef GWSL_PROFILE
// clock cycles of the stages of a round on the first thread of the first group, and of the parts of the stages on
// the first thread of a warp of the first group (PART_MARK), for a development build
__device__ unsigned long long stage_cycles[4], part_cycles[16];
#define STAGE_MARK(k)                                                                                               \
    if (blockIdx.x == 0 && threadIdx.x == 0) {                                                                      \
        long long now_ = clock64();                                                                                 \
        stage_cycles[k] += (unsigned long long)(now_ - mark_);                                                      \
        mark_ = now_;                                                                                               \
    }
#define PART_START long long part_ = clock64();
#define PART_MARK(k)                                                                                                \
    if (blockIdx.x == 0 && threadIdx.x % 32 == 0) {                                                                 \
        long long now_ = clock64();                                                                                 \
        atomicAdd(&part_cycles[k], (unsigned long long)(now_ - part_));                                             \
        part_ = now_;                                                                                               \
    }
#else
#define STAGE_MARK(k)
#define PART_START
#define PART_MARK(k)
#endif

// The groups (walkers, candidates of a walker, edge warps), in the order of preference, and the detectors whose bins a
// slot holds at once: the first whose shared memory the GPU has (-1 if none). Groups of 5 walkers, as the reference
// design has them. Groups of 9 walkers (their 27 slots on 14 edge warps, one wave of the RTX 4500's multiprocessors for
// 512 walkers) are not the reference's: GWSL_WIDE_GROUPS=1 takes them when they need fewer waves.
enum { GROUP_WIDE, GROUP_TREE, GROUP_SINGLE, GROUP_SMALL };
using WideGroup = Group<9, 3, 14>;
using TreeGroup = Group<5, 3>;
using SingleGroup = Group<5, 1>;
using SmallGroup = Group<3, 1>;

inline int choose_group(StageTables& s, int n_detectors, int walkers = 0) {
    int device = 0, limit = 0, processors = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
    auto waves = [&](int nw) { return ((walkers + nw - 1) / nw + processors - 1) / processors; };
    const bool wide = walkers > 0 && getenv("GWSL_WIDE_GROUPS") && waves(9) < waves(5);
    for (int group = wide ? GROUP_WIDE : GROUP_TREE; group <= GROUP_SMALL; group++)
        for (int all = 1; all >= 0; all--) {
            if (all && !(s.shared_basis && n_detectors > 1 && !s.window)) continue;
            s.at_once = all ? n_detectors : 1;
            const size_t bytes = group == GROUP_WIDE ? group_bytes<WideGroup>(s)
                               : group == GROUP_TREE ? group_bytes<TreeGroup>(s)
                               : group == GROUP_SINGLE ? group_bytes<SingleGroup>(s) : group_bytes<SmallGroup>(s);
            if (bytes <= (size_t)limit) return group;
        }
    s.at_once = 1;
    return -1;
}

// ------------------------------------------------------------------------------------------------- the stages
// Scalar stage: a thread is a slot; the waveform's set-up in two parts, the chart, and the responses
template <class G>
__device__ __forceinline__ void scalar_stage(const Chart& c, const Tables& t, G& g, int warp, int lane) {
    if (warp > 3 || lane >= G::SLOTS || !g.has[lane]) return;
    PART_START
    const float* u = g.candidate[lane];
    if (warp == 2) {
        g.point[lane] = chart_point(c, t, u);
        PART_MARK(2)
        return;
    }
    if (warp == 3) {
        float p[N_PARAMETERS];
        chart_sky(c, u, p);
        const float gmst = response_gmst(t, extrinsic_scalars(p, 0.0f));
        for (int d = 0; d < t.n_detectors; d++) {
            g.response[lane][d][0] = response(t, d, p[RA], p[DEC], p[PSI], gmst);
            g.response[lane][d][1] = response_rate(t, d, p[RA], p[DEC], p[PSI], gmst);
        }
        PART_MARK(11)
        return;
    }
    float p[N_PARAMETERS];
    chart_intrinsic(c, u, p);
    if (warp == 0) {
        Waveform w = setup_waveform<PHASE_PART>(t, p);
        g.phase[lane] = w;
        g.powers[lane] = mass_powers(w.model.bbh);
        PART_MARK(0)
    } else {
        g.amplitude[lane] = setup_waveform<AMPLITUDE_PART>(t, p);
        PART_MARK(1)
    }
}

// The phasor of the ratio at an edge for a detector's time offset dt (as bins_by_detector)
__device__ __forceinline__ void edge_phasor(float2 value, float two_pi_f, float dt, float* re, float* im) {
    float s, c;
    sin_cos(value.y - two_pi_f * dt, &s, &c);
    *re = value.x * c;
    *im = value.x * s;
}

// The sums of the local basis of the detectors first .. first + count - 1 (count > 1 when they have the same basis)
// from their bins in the slot's scratch, one detector's after the other: the threads (j, k), k < 3, share the bins of
// B-spline j, and the first of them gets the sums by shuffles and stores them
__device__ __forceinline__ void local_basis_sums(const StageTables& s, int first, int count, const float4* bins,
                                                 float4 (*out)[LOCAL_NODES][2], int lane) {
    __syncwarp();
    const int j = lane / SUM_THREADS, k = lane - j * SUM_THREADS;
    float v[MAX_DETECTORS][7];
#pragma unroll
    for (int d = 0; d < MAX_DETECTORS; d++)
#pragma unroll
        for (int i = 0; i < 7; i++) v[d][i] = 0.0f;
    if (j < LOCAL_NODES) {
        const int4 r = s.ranges[first * LOCAL_NODES + j];
        const int n = r.y - r.x, b0 = r.x + n * k / SUM_THREADS, b1 = r.x + n * (k + 1) / SUM_THREADS;
        const float4* w = s.weights + (size_t)(first * LOCAL_NODES + j) * s.places;
        for (int b = b0; b < b1; b++) {
            const float4 wb = w[b];
#pragma unroll
            for (int d = 0; d < MAX_DETECTORS; d++) {
                if (d >= count) break;
                const float4 y = bins[d * s.places + b];
                const float hs = wb.x * y.z;
                v[d][0] += wb.x * y.x;
                v[d][1] += wb.x * y.y;
                v[d][2] += hs;
                v[d][3] += hs * wb.x;
                v[d][4] += hs * wb.y;
                v[d][5] += hs * wb.z;
                v[d][6] += hs * wb.w;
            }
        }
    }
#pragma unroll
    for (int d = 0; d < MAX_DETECTORS; d++) {
        if (d >= count) break;
#pragma unroll
        for (int i = 0; i < 7; i++)
            v[d][i] = v[d][i] + __shfl_down_sync(FULL_WARP, v[d][i], 1) + __shfl_down_sync(FULL_WARP, v[d][i], 2);
        if (j < LOCAL_NODES && k == 0) {
            out[first + d][j][0] = make_float4(v[d][0], v[d][1], v[d][2], 0.0f);
            out[first + d][j][1] = make_float4(v[d][3], v[d][4], v[d][5], v[d][6]);
        }
    }
    __syncwarp();
}

// The window form of the local basis's sums (the reference design's, for many edges a thread): a thread adds its
// bins' parts, before the detector's factor, into the sums of the B-splines of its window, in registers (window_add);
// then the window sums go through the slot's scratch, B-spline j at place j mod WINDOW of the thread's row
// (window_store), and the threads (j, k), k < 3, add those of the threads whose windows hold B-spline j (window_gather)
struct WindowSums {
    float l[3][WINDOW], b[WINDOW][BAND];
};

__device__ __forceinline__ void window_zero(WindowSums& s) {
#pragma unroll
    for (int i = 0; i < WINDOW; i++) {
        s.l[0][i] = s.l[1][i] = s.l[2][i] = 0.0f;
#pragma unroll
        for (int k = 0; k < BAND; k++) s.b[i][k] = 0.0f;
    }
}

__device__ __forceinline__ void window_add(WindowSums& s, float4 wa, float4 wb, float re, float im, float h) {
    const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int i = 0; i < WINDOW; i++) {
        const float hs = w[i] * h;
        s.l[0][i] += w[i] * re;
        s.l[1][i] += w[i] * im;
        s.l[2][i] += hs;
#pragma unroll
        for (int k = 0; k < BAND; k++)
            if (i + k < WINDOW) s.b[i][k] += hs * w[i + k];
    }
}

__device__ __forceinline__ void window_store(const WindowSums& s, float4* scratch, int first, int lane) {
    const int r = first % WINDOW;
#pragma unroll
    for (int i = 0; i < WINDOW; i++) {
        const int p = lane * WINDOW + (r + i < WINDOW ? r + i : r + i - WINDOW);
        scratch[2 * p] = make_float4(s.l[0][i], s.l[1][i], s.l[2][i], 0.0f);
        scratch[2 * p + 1] = make_float4(s.b[i][0], s.b[i][1], s.b[i][2], s.b[i][3]);
    }
}

__device__ __forceinline__ void window_gather(const StageTables& s, int d, const float4* scratch, float4 (*out)[2],
                                              int lane) {
    __syncwarp();
    const int j = lane / SUM_THREADS, k = lane - j * SUM_THREADS;
    float v[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (j < LOCAL_NODES) {
        const int4 r = s.window_lanes[d * LOCAL_NODES + j];
        const int n = r.y - r.x, l0 = r.x + n * k / SUM_THREADS, l1 = r.x + n * (k + 1) / SUM_THREADS, at = j % WINDOW;
        for (int l = l0; l < l1; l++) {
            const float4 a = scratch[2 * (l * WINDOW + at)], q = scratch[2 * (l * WINDOW + at) + 1];
            v[0] += a.x;
            v[1] += a.y;
            v[2] += a.z;
            v[3] += q.x;
            v[4] += q.y;
            v[5] += q.z;
            v[6] += q.w;
        }
    }
    for (int i = 0; i < 7; i++) v[i] = v[i] + __shfl_down_sync(FULL_WARP, v[i], 1) + __shfl_down_sync(FULL_WARP, v[i], 2);
    if (j < LOCAL_NODES && k == 0) {
        out[j][0] = make_float4(v[0], v[1], v[2], 0.0f);
        out[j][1] = make_float4(v[3], v[4], v[5], v[6]);
    }
    __syncwarp();
}

// Edge stage: a warp is a slot
// WINDOW_FORM: the local basis's sums in the window form (s.window), a separate kernel so that the other form does not
// carry the window's registers. EPL > 0: the edges of a thread are EPL (s.epl), and their values are in registers, as
// the reference design has them for two (EPL = 0: in the slot's scratch, as it has them for many)
template <bool WINDOW_FORM, int EPL, class G>
__device__ __forceinline__ void edge_stage(const Chart& c, const Tables& t, const StageTables& s, G& g, float* scratch,
                                           int slot, int lane) {
    if (!g.has[slot]) return;
    PART_START
    const ChartPoint& x = g.point[slot];
    if (!x.inside) {
        if (lane == 0) g.sums[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    // the set-up in registers, as the reference design unpacks it: the stores to the scratch below do not then make the
    // compiler read it again
    const Waveform& wp = g.phase[slot];
    const Waveform& wa = g.amplitude[slot];
    const PhenomD bp = wp.model.bbh, ba = wa.model.bbh;
    const MassPowers m = g.powers[slot];
    const bool merger_ringdown = !(s.f_max < bp.f2 && s.f_max < ba.f4);
    float2* values = reinterpret_cast<float2*>(scratch);               // (places): the ratio and phase difference
    float4* bins = reinterpret_cast<float4*>(values + s.places);       // (at_once, places): the bins, in their order
    const float4* edge_a = s.edges;
    const float4* edge_b = s.edges + s.places;
    const float4* edge_c = s.edges + 2 * s.places;
    const int epl = EPL > 0 ? EPL : s.epl;
    float2 kept[EPL > 0 ? EPL : 1];                          // EPL > 0: the values of the thread's edges
    float sum = 0.0f;
    for (int j = 0; j < epl; j++) {
        const int place = 32 * j + lane;
        const float4 a = edge_a[place], b = edge_b[place], e = edge_c[place];
        float amplitude, phase;
        const float p[N_POWERS] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        if (wp.tidal) nrtidal_fast(wp.model, wa.model, m, p, &amplitude, &phase, merger_ringdown);
        else phenomd_fast(bp, ba, m, p, &amplitude, &phase, merger_ringdown);
        const float dphi = phase - e.y;
        const float2 value = make_float2(amplitude * t.inv_scale * e.x, dphi);
        if (EPL > 0) kept[j] = value;
        else values[place] = value;
        sum += e.w * dphi;
    }
    PART_MARK(3)
    const float shift = linear_free_shift(t, warp_total(sum));
    if (!time_inside(c, x, shift)) {
        if (lane == 0) g.sums[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const Extrinsic ex = extrinsic_scalars(x.p, shift);
    const float gmst_shift = OMEGA_EARTH * shift;     // the change of the sidereal time of the responses
    PART_MARK(4)
    float z_re = 0.0f, z_im = 0.0f, h = 0.0f;
    for (int d = 0; d < t.n_detectors; d++) {
        const Response r0 = g.response[slot][d][0], rate = g.response[slot][d][1];
        const Response r = {r0.f_plus + gmst_shift * rate.f_plus, r0.f_cross + gmst_shift * rate.f_cross,
                            r0.delay + gmst_shift * rate.delay};
        const float dt = (ex.t_c + r.delay) - t.detectors[13 * d + 12];
        const float f_re = r.f_plus * ex.plus * ex.inv_distance, f_im = -r.f_cross * ex.cos_iota * ex.inv_distance;
        const float f2 = f_re * f_re + f_im * f_im;
        if (lane == 0) g.factor[slot][d] = make_float4(f_re, f_im, f2, 0.0f);
        const float4* y = s.bins + (size_t)(2 * d) * s.places;
        float y_re = 0.0f, y_im = 0.0f, y_h = 0.0f;           // the detector's sums before its factor
        WindowSums window;
        if (WINDOW_FORM) window_zero(window);
        const float4* window_weights = s.window_weights + (size_t)d * s.places * 2;
        float4 uv = y[s.places + lane];                       // of the bin that starts at the edge; w: 2 pi f of the edge
        float lower_re, lower_im;
        edge_phasor(EPL > 0 ? kept[0] : values[lane], uv.w, dt, &lower_re, &lower_im);
        const float next_re = __shfl_down_sync(FULL_WARP, lower_re, 1), next_im = __shfl_down_sync(FULL_WARP, lower_im, 1);
        for (int j = 0; j < epl; j++) {
            const int place = 32 * j + lane;
            const float4 ab = y[place], ub = uv;
            float upper_re = next_re, upper_im = next_im;
            if (j + 1 < epl) {
                uv = y[s.places + place + 32];
                edge_phasor(EPL > 0 ? kept[j + 1 < epl ? j + 1 : 0] : values[place + 32], uv.w, dt, &upper_re, &upper_im);
            }
            const float b_re = ab.x * lower_re - ab.y * lower_im + ab.z * upper_re - ab.w * upper_im;
            const float b_im = ab.x * lower_im + ab.y * lower_re + ab.z * upper_im + ab.w * upper_re;
            const float b_h = ub.x * (lower_re * lower_re + lower_im * lower_im)
                            + ub.y * (upper_re * upper_re + upper_im * upper_im)
                            + ub.z * (lower_re * upper_re + lower_im * upper_im);
            y_re += b_re;
            y_im += b_im;
            y_h += b_h;
            if (WINDOW_FORM)
                window_add(window, window_weights[2 * place], window_weights[2 * place + 1], b_re, b_im, b_h);
            else if (s.calibration)
                bins[(s.at_once > 1 ? d * s.places : 0) + lane * epl + j] = make_float4(b_re, b_im, b_h, 0.0f);
            lower_re = upper_re;
            lower_im = upper_im;
        }
        z_re += f_re * y_re - f_im * y_im;
        z_im += f_re * y_im + f_im * y_re;
        h += f2 * y_h;
        PART_MARK(5)
        if (WINDOW_FORM) {
            window_store(window, bins, s.window_first[d * 32 + lane].x, lane);
            window_gather(s, d, bins, g.local[slot][d], lane);
        } else if (s.calibration && s.at_once == 1) {
            local_basis_sums(s, d, 1, bins, g.local[slot], lane);
        }
        PART_MARK(6)
    }
    if (s.calibration && s.at_once > 1) local_basis_sums(s, 0, t.n_detectors, bins, g.local[slot], lane);
    z_re = warp_total(z_re);
    z_im = warp_total(z_im);
    h = warp_total(h);
    if (lane == 0) g.sums[slot] = make_float4(z_re, z_im, h, 1.0f);
}

// The layout of the solve stage: a thread is a block of a slot, and the slots of a walker are in one warp
struct SolveLayout {
    int per_slot, slots_per_warp, walkers_per_warp, warps;
};

template <int CANDIDATES>
__device__ __forceinline__ SolveLayout solve_layout(const StageTables& s, const Tables& t, int slots) {
    SolveLayout l;
    l.per_slot = s.calibration ? 2 * t.n_detectors : 1;
    l.walkers_per_warp = 32 / l.per_slot / CANDIDATES;
    l.slots_per_warp = l.walkers_per_warp * CANDIDATES;
    l.warps = (slots + l.slots_per_warp - 1) / l.slots_per_warp;
    return l;
}

// Solve stage: the calibration marginal of each slot and its density (g.out)
template <class G>
__device__ __forceinline__ void solve_stage(const Chart& c, const Tables& t, const StageTables& s, G& g,
                                            const SolveLayout& l, int warp, int lane) {
    PART_START
    const int k = lane / l.per_slot, blk = lane - k * l.per_slot, slot = warp * l.slots_per_warp + k;
    const bool mine = k < l.slots_per_warp && slot < G::SLOTS && g.has[slot];
    const float4 z = g.sums[mine ? slot : 0];
    const bool active = mine && z.w != 0.0f;
    const float az = sqrtf(z.x * z.x + z.y * z.y);
    float log_l = 0.0f;
    if (s.calibration) {
        float xg[LOCAL_NODES], xv[LOCAL_NODES], xw[LOCAL_NODES];
        if (active)
        {
            const float4 f = g.factor[slot][blk / 2];
            g.blocks[slot][blk] = band_solve<LOCAL_NODES>(&g.local[slot][blk / 2][0][0].x,
                                                          s.precision + blk * LOCAL_NODES * BAND, blk & 1,
                                                          i1_over_i0(az), z.x / az, z.y / az, xg, xv, xw, f.x, f.y, f.z);
        }
        __syncwarp();
        PART_MARK(7)
        MarginalTerms terms;
        if (active) {
            terms = marginal_terms(z.x, z.y, z.z, g.blocks[slot], l.per_slot, s.log_variance_sum);
            g.worst[slot][blk] = band_worst<LOCAL_NODES>(s.node_map + blk * LOCAL_NODES * 5, xg, xv, xw, terms.y0,
                                                        terms.y1);
        }
        __syncwarp();
        PART_MARK(8)
        if (active && blk == 0) {
            float worst = 0.0f;
            for (int i = 0; i < l.per_slot; i++) worst = fmaxf(worst, g.worst[slot][i]);
            log_l = terms.ok && worst < t.calibration_shift_max ? terms.out : terms.log_l0;
        }
    } else if (active) {
        log_l = log_i0(az) - 0.5f * z.z;
    }
    if (mine && blk == 0) {
        float out = active ? log_l + g.point[slot].log_prior + c.log_volume : -INFINITY;
        g.out[slot] = out == out ? out : -INFINITY;
    }
    __syncwarp();
    PART_MARK(9)
}

// The density of the candidates of a group (g.candidate, g.has) in g.out; every thread of the group calls it
template <bool WINDOW_FORM, int EPL, class G>
__device__ __forceinline__ void evaluate(const Chart& c, const Tables& t, const StageTables& s, G& g, float* scratch,
                                         const SolveLayout& l, int warp, int lane) {
    scalar_stage(c, t, g, warp, lane);
    __syncthreads();
    for (int slot = warp; warp < G::EDGES && slot < G::SLOTS; slot += G::EDGES)
        edge_stage<WINDOW_FORM, EPL>(c, t, s, g, scratch + warp * (slot_scratch_bytes(s) / 4), slot, lane);
    __syncthreads();
    if (warp < l.warps) solve_stage(c, t, s, g, l, warp, lane);
    __syncthreads();
}

// ------------------------------------------------------------------------------------------------- the moves
// The state of a stage whose iterations run on the device (iteration_loop below)
struct StageState {
    int iteration;                     // the iterations done
    float lstar;                       // the likelihood constraint of the next
    double log_z, log_x;
};

// What the walkers of an iteration start from (stage.h's Iteration on the device), and where they end; with state, the
// iteration (state's count less one) and the constraint are read from it
struct WalkerArgs {
    int K, d, n_steps, n_pairs, iteration;
    float lstar;
    uint64_t seed;
    const StageState* state;
    const float* starts;
    const float* start_l;
    const float* donors;
    const int* start;
    float* out_u;
    float* out_l;
};

// The service warp: thread (w, k) draws move made + k of walker w, for the moves up to QUEUE ahead of those taken
template <class G>
__device__ __forceinline__ void draw_moves(G& g, const WalkerArgs& a, const Random& stream, int& made, int done,
                                           bool on, int w, int k) {
    const int per = 32 / G::WALKERS;
    const int n = on ? min(per, min(a.n_steps, done + QUEUE) - made) : 0;
    if (k < n) {
        Random r = stream;
        r.counter = (uint32_t)((made + k) * move_draws(a.d));
        const DEMove m = draw_move(r, a.n_pairs, a.d);
        g.queue[w][(made + k) % QUEUE] = drawn_move(m, a.donors, a.d);
    }
    if (n > 0) made += n;
}

// The candidates of walker w for the next round, from the moves that are drawn: slot 0, its next move inside the cube;
// with three candidates, slot 1, the inside move after it from the same point, and slot 2, that from slot 0's point.
// The moves outside the cube before slot 0 are taken here when no inside move is ready.
template <class G>
__device__ __forceinline__ void propose_candidates(G& g, int n_steps, int d, bool live, int w) {
    constexpr int C = G::SLOTS / G::WALKERS;
    const int s0 = g.done[w], ready = g.ready[w], b = w * C;
    for (int k = 0; k < C; k++) g.has[b + k] = 0;
    int s = s0;
    bool found = false;
    while (live && s < n_steps && s < ready) {
        if (propose(g.queue[w][s % QUEUE], g.x[w], d, g.candidate[b])) {
            found = true;
            break;
        }
        s++;
    }
    if (!found) {
        g.done[w] = s;
        g.finished[w] = !live || s >= n_steps;
        return;
    }
    g.move_of[b] = s;
    g.has[b] = 1;
    if (C == 3) {
        for (int k = 1; k < 3; k++) {          // from the point before (k = 1) and from slot 0's point (k = 2)
            const float* from = k == 1 ? g.x[w] : g.candidate[b];
            int s2 = s + 1;
            bool inside = false;
            while (s2 < n_steps && s2 < ready) {
                if (propose(g.queue[w][s2 % QUEUE], from, d, g.candidate[b + k])) {
                    inside = true;
                    break;
                }
                s2++;
            }
            g.move_of[b + k] = s2;
            g.has[b + k] = inside;
        }
    }
}

// The moves of walker w that its candidates decide, in the order of its chain
template <class G>
__device__ __forceinline__ void accept_moves(G& g, float lstar, int d, int w) {
    constexpr int C = G::SLOTS / G::WALKERS;
    const int b = w * C;
    if (!g.has[b]) return;
    const bool first = g.out[b] > lstar;
    int take = first ? b : -1, done = g.move_of[b] + 1;
    if (C == 3) {
        const int n = first ? b + 2 : b + 1;   // the second move, from the point that the first leaves
        if (g.has[n]) {
            if (g.out[n] > lstar) take = n;
            done = g.move_of[n] + 1;
        } else {
            done = g.move_of[n];
        }
    }
    if (take >= 0) {
        for (int i = 0; i < d; i++) g.x[w][i] = g.candidate[take][i];
        g.lx[w] = g.out[take];
    }
    g.done[w] = done;
}

template <class G>
__device__ __forceinline__ bool any_walking(const G& g) {
    int any = 0;
    for (int w = 0; w < G::WALKERS; w++) any |= !g.finished[w];
    return any != 0;
}

// ------------------------------------------------------------------------------------------------- the kernels
template <int NW, int CANDIDATES, int EDGE_WARPS = NW * CANDIDATES, bool WINDOW_FORM = false, int EPL = 0>
__global__ void __launch_bounds__(32 * (EDGE_WARPS + 1))
    staged_walkers(Chart c, Tables t, StageTables global_tables, WalkerArgs a) {
    using G = Group<NW, CANDIDATES, EDGE_WARPS>;
    extern __shared__ float4 shared_memory[];
    G& g = *reinterpret_cast<G*>(shared_memory);
    float* scratch = reinterpret_cast<float*>(shared_memory + (sizeof(G) + 15) / 16);
    const StageTables& s = global_tables;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const SolveLayout l = solve_layout<CANDIDATES>(s, t, G::SLOTS);
    // the thread of each walker in the solve stage, and the threads of the service warp
    const int per_walker = CANDIDATES * l.per_slot;
    const int solve_walker = warp * l.walkers_per_warp + lane / per_walker;
    const bool walker_thread = warp < l.warps && lane % per_walker == 0 && lane / per_walker < l.walkers_per_warp
                               && solve_walker < NW;
    const bool service = warp == G::EDGES && lane < NW * (32 / NW);
    const int w = service ? lane % NW : min(solve_walker, NW - 1), k = lane / NW;
    const int global = blockIdx.x * NW + w;
    const bool live = global < a.K;
    const int iteration = a.state ? a.state->iteration - 1 : a.iteration;   // the bookkeeping has counted it
    const float lstar = a.state ? a.state->lstar : a.lstar;
    const Random stream(stream_key(a.seed, (uint64_t)iteration + 1, (uint64_t)min(global, a.K - 1)));
    int made = 0;                                       // service thread: the moves of its walker drawn
#ifdef GWSL_PROFILE
    long long mark_ = clock64();
#endif
    if (walker_thread) {
        const int from = live ? a.start[global] : 0;
        for (int i = 0; i < a.d; i++) g.x[w][i] = a.starts[(size_t)from * a.d + i];
        g.lx[w] = a.start_l[from];
        g.done[w] = 0;
        g.ready[w] = 0;
        g.finished[w] = !live;
        for (int i = 0; i < CANDIDATES; i++) g.has[w * CANDIDATES + i] = 0;
    }
    __syncthreads();
    if (service) {
        for (int pass = 0; pass < 2; pass++) draw_moves(g, a, stream, made, 0, live, w, k);
        if (k == 0) g.ready[w] = made;
    }
    __syncthreads();
    if (walker_thread) propose_candidates(g, a.n_steps, a.d, live, w);
    __syncthreads();
    // every round takes a move of each walker that is not done, or draws moves for it: a bound on the rounds that
    // cannot be reached is a guard against a fault
    for (int round = 0; any_walking(g) && round < 4 * a.n_steps + 64; round++) {
        int done = 0;
        bool on = false;
        if (service) {
            done = g.done[w];
            on = !g.finished[w];
        }
        scalar_stage(c, t, g, warp, lane);
        __syncthreads();
        STAGE_MARK(0)
        for (int slot = warp; warp < G::EDGES && slot < G::SLOTS; slot += G::EDGES)
            edge_stage<WINDOW_FORM, EPL>(c, t, s, g, scratch + warp * (slot_scratch_bytes(s) / 4), slot, lane);
        if (service) {
            for (int pass = 0; pass < (32 / NW < 4 ? 2 : 1); pass++) draw_moves(g, a, stream, made, done, on, w, k);
            if (k == 0) g.ready[w] = made;
        }
        __syncthreads();
        STAGE_MARK(1)
        if (warp < l.warps) {
            solve_stage(c, t, s, g, l, warp, lane);
            PART_START
            if (walker_thread) {
                accept_moves(g, lstar, a.d, w);
                propose_candidates(g, a.n_steps, a.d, live, w);
            }
            PART_MARK(10)
        }
        __syncthreads();
        STAGE_MARK(2)
#ifdef GWSL_PROFILE
        if (blockIdx.x == 0 && threadIdx.x == 0) stage_cycles[3]++;
#endif
    }
    if (walker_thread && live) {
        for (int i = 0; i < a.d; i++) a.out_u[(size_t)global * a.d + i] = g.x[w][i];
        a.out_l[global] = g.lx[w];
    }
}

// The density at n points of the cube, a point to a slot
template <int NW, int CANDIDATES, int EDGE_WARPS = NW * CANDIDATES, bool WINDOW_FORM = false, int EPL = 0>
__global__ void __launch_bounds__(32 * (EDGE_WARPS + 1))
    staged_density(Chart c, Tables t, StageTables global_tables, const float* u, int n, int d, float* out) {
    using G = Group<NW, CANDIDATES, EDGE_WARPS>;
    extern __shared__ float4 shared_memory[];
    G& g = *reinterpret_cast<G*>(shared_memory);
    float* scratch = reinterpret_cast<float*>(shared_memory + (sizeof(G) + 15) / 16);
    const StageTables& s = global_tables;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = blockIdx.x * G::SLOTS + lane;
    const SolveLayout l = solve_layout<CANDIDATES>(s, t, G::SLOTS);
    const bool loads = warp == 0 && lane < G::SLOTS;
    if (loads) {
        bool inside = j < n;
        for (int i = 0; i < d; i++) {
            const float v = j < n ? u[(size_t)j * d + i] : 0.5f;
            g.candidate[lane][i] = v;
            inside = inside && v > 0.0f && v < 1.0f;
        }
        g.has[lane] = inside;
    }
    __syncthreads();
    evaluate<WINDOW_FORM, EPL>(c, t, s, g, scratch, l, warp, lane);
    if (loads && j < n) out[j] = g.has[lane] ? g.out[lane] : -INFINITY;
}

// The density of a batch of rows whose number is on the device (count), a row to a slot: row j is the point rows[j],
// and its value goes to out[index[j]]. Blocks past the count leave at once, so that the launch can be made for the
// largest batch (a node of a graph whose batches are made on the device).
template <int NW, int CANDIDATES, int EDGE_WARPS = NW * CANDIDATES, bool WINDOW_FORM = false, int EPL = 0>
__global__ void __launch_bounds__(32 * (EDGE_WARPS + 1))
    staged_batch(Chart c, Tables t, StageTables global_tables, const float* rows, const int* count, const int* index,
                 int d, float* out) {
    using G = Group<NW, CANDIDATES, EDGE_WARPS>;
    const int n = *count;
    if ((int)blockIdx.x * G::SLOTS >= n) return;       // the whole block
    extern __shared__ float4 shared_memory[];
    G& g = *reinterpret_cast<G*>(shared_memory);
    float* scratch = reinterpret_cast<float*>(shared_memory + (sizeof(G) + 15) / 16);
    const StageTables& s = global_tables;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = blockIdx.x * G::SLOTS + lane;
    const SolveLayout l = solve_layout<CANDIDATES>(s, t, G::SLOTS);
    const bool loads = warp == 0 && lane < G::SLOTS;
    if (loads) {
        bool inside = j < n;
        for (int i = 0; i < d; i++) {
            const float v = j < n ? rows[(size_t)j * d + i] : 0.5f;
            g.candidate[lane][i] = v;
            inside = inside && v > 0.0f && v < 1.0f;
        }
        g.has[lane] = inside;
    }
    __syncthreads();
    evaluate<WINDOW_FORM, EPL>(c, t, s, g, scratch, l, warp, lane);
    if (loads && j < n) out[index[j]] = g.has[lane] ? g.out[lane] : -INFINITY;
}

// The launch of staged_batch for a group (choose_group) on rows of up to max_rows points
template <class G, int NW, int C>
inline void launch_batch(cudaStream_t stream, const Chart& c, const Tables& t, const StageTables& s, const float* rows,
                         const int* count, const int* index, int max_rows, int d, float* out) {
    const size_t bytes = group_bytes<G>(s);
    auto kernel = s.window ? staged_batch<NW, C, NW * C, true>
                           : s.epl == 2 ? staged_batch<NW, C, NW * C, false, 2> : staged_batch<NW, C, NW * C, false>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    kernel<<<(max_rows + G::SLOTS - 1) / G::SLOTS, 32 * G::WARPS, bytes, stream>>>(c, t, s, rows, count, index, d, out);
}

inline void staged_batch_density(int group, cudaStream_t stream, const Chart& c, const Tables& t, const StageTables& s,
                                 const float* rows, const int* count, const int* index, int max_rows, int d,
                                 float* out) {
    if (group == GROUP_TREE) launch_batch<TreeGroup, 5, 3>(stream, c, t, s, rows, count, index, max_rows, d, out);
    else if (group == GROUP_SINGLE) launch_batch<SingleGroup, 5, 1>(stream, c, t, s, rows, count, index, max_rows, d, out);
    else launch_batch<SmallGroup, 3, 1>(stream, c, t, s, rows, count, index, max_rows, d, out);
}

// ------------------------------------------------------------------------------------- the iterations on the device
// stage.h's loop on the device: the live set sorted, the bookkeeping of an iteration (the stopping rule, the dead points,
// the evidence, the pairs of survivors and the starts of the walkers) and the walkers, as a CUDA graph whose while node
// runs the iterations until the stopping rule. The sort is stage.h's (ascending, ties in the order of the points, NaN
// as -inf); the evidence is the same sums in double precision, those over the points in a fixed tree order.
struct StageBuffers {
    int N, K, d, H, max_iter;
    double dlogz;
    uint64_t seed;
    float* u;                          // (N, d): the live set, the walkers' points first, then the survivors
    float* l;
    float* su;                         // the live set sorted
    float* sl;
    float* starts;                     // (H, d), as stage.h's Iteration
    float* start_l;
    float* donors;
    int* start;
    float* dead_u;                     // (max_iter K, d)
    float* dead_l;
    StageState* state;
};

constexpr int SORT_THREADS = 256, BOOK_THREADS = 1024;

// The rank of the points of block b (32 b .. 32 b + 31) among all, its threads splitting the comparisons in 8 parts
__global__ void __launch_bounds__(SORT_THREADS) sort_live(StageBuffers b) {
    extern __shared__ float keys[];
    __shared__ int rank[32];
    for (int i = threadIdx.x; i < b.N; i += blockDim.x) {
        const float v = b.l[i];
        keys[i] = v == v ? v : -INFINITY;
    }
    if (threadIdx.x < 32) rank[threadIdx.x] = 0;
    __syncthreads();
    const int e = threadIdx.x % 32, part = threadIdx.x / 32, i = blockIdx.x * 32 + e;
    const int parts = SORT_THREADS / 32, per = (b.N + parts - 1) / parts;
    if (i < b.N) {
        const float k = keys[i];
        int n = 0;
        for (int j = part * per; j < min(b.N, (part + 1) * per); j++) n += (keys[j] < k) | ((keys[j] == k) & (j < i));
        atomicAdd(&rank[e], n);
    }
    __syncthreads();
    if (part == 0 && i < b.N) {
        const int r = rank[e];
        for (int c = 0; c < b.d; c++) b.su[(size_t)r * b.d + c] = b.u[(size_t)i * b.d + c];
        b.sl[r] = keys[i];
    }
}

__device__ double block_total(double x, double* shared) {          // the same order on every call
    for (int o = 16; o > 0; o /= 2) x += __shfl_xor_sync(FULL_WARP, x, o);
    __syncthreads();
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = x;
    __syncthreads();
    double s = 0.0;
    for (int w = 0; w < (int)blockDim.x / 32; w++) s += shared[w];
    __syncthreads();
    return s;
}

__device__ double block_largest(double x, double* shared) {
    for (int o = 16; o > 0; o /= 2) x = fmax(x, __shfl_xor_sync(FULL_WARP, x, o));
    __syncthreads();
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = x;
    __syncthreads();
    double s = -INFINITY;
    for (int w = 0; w < (int)blockDim.x / 32; w++) s = fmax(s, shared[w]);
    __syncthreads();
    return s;
}

__device__ double add_log(double a, double b) {                    // stage.h's log_add_exp
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return fmax(a, b) + log1p(exp(-fabs(a - b)));
}

// The bookkeeping of an iteration (one block of BOOK_THREADS threads, K <= BOOK_THREADS), and the condition of the
// while node: whether the iterations go on
__global__ void __launch_bounds__(BOOK_THREADS) bookkeeping(StageBuffers b, cudaGraphConditionalHandle handle) {
    __shared__ double shared[BOOK_THREADS / 32];
    __shared__ double scan[BOOK_THREADS];
    const int tid = threadIdx.x, N = b.N, K = b.K, d = b.d;
    const StageState s = *b.state;
    // the stopping rule: the evidence of the live set against that of the dead points
    const double top = b.sl[N - 1];
    double part = 0.0;
    for (int i = tid; i < N; i += blockDim.x) part += exp((double)b.sl[i] - top);
    const double live = top + log(block_total(part, shared)) - log((double)N) + s.log_x;
    const bool go = s.iteration < b.max_iter && add_log(s.log_z, live) - s.log_z > b.dlogz;
    if (!go) {
        if (tid == 0) cudaGraphSetConditional(handle, 0u);
        return;
    }
    const int it = s.iteration;
    for (int i = tid; i < K * d; i += blockDim.x) b.dead_u[(size_t)it * K * d + i] = b.su[i];
    for (int j = tid; j < K; j += blockDim.x) b.dead_l[(size_t)it * K + j] = b.sl[j];
    // the dead points' terms: ln X before each, from the prefix sums of -1 / (N - j)
    const double dlx = tid < K ? -1.0 / (double)(N - tid) : 0.0;
    scan[tid] = dlx;
    __syncthreads();
    for (int o = 1; o < BOOK_THREADS; o *= 2) {                    // inclusive scan
        const double v = tid >= o ? scan[tid - o] : 0.0;
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }
    const double before = scan[tid] - dlx, total = scan[K - 1];
    const double term = tid < K ? (double)b.sl[tid] + s.log_x + before + log(-expm1(dlx)) : -INFINITY;
    const double top_term = block_largest(fmax(term, s.log_z), shared);
    double log_z = -INFINITY;
    if (top_term > -INFINITY) {
        const double sum = block_total(tid < K ? exp(term - top_term) : 0.0, shared) + exp(s.log_z - top_term);
        log_z = top_term + log(sum);
    }
    // the pairs of survivors: one side starts the walkers, the other gives the donors; the survivors stay
    const int side = (int)(split_mix(stream_key(b.seed, 0xB0B0ull, (uint64_t)it)) & 1u);
    for (int i = tid; i < 2 * b.H * d; i += blockDim.x) {
        const int row = i / d, c = i - row * d, h = row / 2, k = row % 2;
        const float x = b.su[(size_t)(K + row) * d + c];
        if (k == side) b.starts[(size_t)h * d + c] = x;
        else b.donors[(size_t)h * d + c] = x;
    }
    for (int h = tid; h < b.H; h += blockDim.x) b.start_l[h] = b.sl[K + 2 * h + side];
    for (int k = tid; k < K; k += blockDim.x)
        b.start[k] = (int)(split_mix(stream_key(b.seed, 0x57A27ull + (uint64_t)it, (uint64_t)k)) % (uint64_t)b.H);
    for (int i = tid; i < (N - K) * d; i += blockDim.x) b.u[(size_t)K * d + i] = b.su[(size_t)K * d + i];
    for (int i = tid; i < N - K; i += blockDim.x) b.l[K + i] = b.sl[K + i];
    if (tid == 0) {
        StageState next = {it + 1, b.sl[K - 1], log_z, s.log_x + total};
        *b.state = next;
        cudaGraphSetConditional(handle, 1u);
    }
}

__global__ void start_stage(StageState* state, const float* log_x0) {
    *state = StageState{0, 0.0f, -INFINITY, (double)*log_x0};
}

// Runs a stage on stream: the graph of its iterations, whose first node is the walkers' kernel (walkers: its launch, with
// pointers to arguments that the caller keeps). Returns false if the graph could not be made.
inline bool iteration_loop(cudaStream_t stream, const StageBuffers& b, const cudaKernelNodeParams& walkers) {
    cudaGraph_t graph = nullptr, body;
    cudaGraphExec_t exec = nullptr;
    cudaGraphConditionalHandle handle;
    bool ok = cudaGraphCreate(&graph, 0) == cudaSuccess
              && cudaGraphConditionalHandleCreate(&handle, graph, 0u, cudaGraphCondAssignDefault) == cudaSuccess;
    StageBuffers args = b;
    void* sort_args[] = {&args};
    void* book_args[] = {&args, &handle};
    cudaKernelNodeParams sort = {}, book = {};
    sort.func = (void*)sort_live;
    sort.gridDim = dim3((b.N + 31) / 32);
    sort.blockDim = dim3(SORT_THREADS);
    sort.sharedMemBytes = sizeof(float) * b.N;
    sort.kernelParams = sort_args;
    book.func = (void*)bookkeeping;
    book.gridDim = dim3(1);
    book.blockDim = dim3(BOOK_THREADS);
    book.kernelParams = book_args;
    cudaGraphNode_t first_sort, first_book, loop, walk, again_sort, again_book;
    ok = ok && cudaFuncSetAttribute(sort_live, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sort.sharedMemBytes)
                   == cudaSuccess;
    ok = ok && cudaGraphAddKernelNode(&first_sort, graph, nullptr, 0, &sort) == cudaSuccess;
    ok = ok && cudaGraphAddKernelNode(&first_book, graph, &first_sort, 1, &book) == cudaSuccess;
    cudaGraphNodeParams conditional = {};
    conditional.type = cudaGraphNodeTypeConditional;
    conditional.conditional.handle = handle;
    conditional.conditional.type = cudaGraphCondTypeWhile;
    conditional.conditional.size = 1;
#if CUDART_VERSION >= 13000
    ok = ok && cudaGraphAddNode(&loop, graph, &first_book, nullptr, 1, &conditional) == cudaSuccess;
#else
    ok = ok && cudaGraphAddNode(&loop, graph, &first_book, 1, &conditional) == cudaSuccess;
#endif
    if (ok) {
        body = conditional.conditional.phGraph_out[0];
        ok = cudaGraphAddKernelNode(&walk, body, nullptr, 0, &walkers) == cudaSuccess
             && cudaGraphAddKernelNode(&again_sort, body, &walk, 1, &sort) == cudaSuccess
             && cudaGraphAddKernelNode(&again_book, body, &again_sort, 1, &book) == cudaSuccess;
    }
    ok = ok && cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && cudaGraphLaunch(exec, stream) == cudaSuccess;
    if (exec) cudaGraphExecDestroy(exec);                 // freed when the launch completes
    if (graph) cudaGraphDestroy(graph);
    return ok;
}

}  // namespace gwsl
