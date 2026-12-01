// The DE stage on the GPU in stages: the walkers of a block of threads (a group) take their moves together, in rounds
// in which each step of the density is spread over the threads in the way that suits it, with shared memory between
// the steps:
//
//   scalar  a thread is a candidate point (a slot): the phase part of the waveform's set-up (warp 0), its amplitude
//           part (warp 1), the chart and the prior (warp 2), the detectors' responses (warp 3)
//   edges   a warp is a slot, and its threads hold consecutive edges of the bins: the waveform at the edges, the
//           linear-free shift, the phasors and the bins of each detector, and the sums of the calibration's local basis
//   solve   a thread is a block (detector, amplitude or phase) of a slot's calibration marginal (likelihood.h:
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

#include "density.h"
#include "stage.h"

namespace gwsl {

constexpr unsigned FULL_WARP = 0xffffffffu;
constexpr int QUEUE = 16;              // the moves of a walker drawn ahead of it
constexpr int LOCAL_NODES = 10;        // the nodes of the marginal in the local basis
constexpr int SUM_THREADS = 3;         // the threads that share the sums of a B-spline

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
    int bins_padded;                   // the bins of a detector in the tables of the local basis
    float log_variance_sum;            // of the local basis
    const float4* edges;               // (3, places): the powers of f (two records, N_POWERS), and 1 / A_fid, the phase
                                       // of the fiducial, 2 pi f and the weight of the edge in the linear-free shift
    const float4* bins;                // (n_detectors, 2, places): the summary data of the bin that starts at the edge
    const float4* weights;             // (n_detectors, nodes, bins_padded): B-splines j .. j + 3 at the bin, zero beyond
    const int4* ranges;                // (n_detectors, nodes): the bins [lo, hi) in which B-spline j does not vanish
    const float* precision;            // (n_detectors, 2, nodes, BAND): the prior's band in the local basis
    const float* node_map;             // (n_detectors, 2, nodes, 5)
};

// The tables of the staged form on the host, in one buffer of 16-byte records; false if the calibration's basis is not
// the spline of the local basis
struct StageTablesHost {
    std::vector<float4> data;
    size_t edges, bins, weights, ranges, precision, node_map;     // the offsets of the parts, in records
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
    s.bins_padded = s.places;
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
        r[P + place] = make_float4(p[4], p[5], p[6], e < nb ? p[7] : 0.0f);
        r[2 * P + place] = make_float4(e < ne ? x[1] : 0.0f, e < ne ? x[2] : 0.0f, (2.0f * PI) * x[0], e < ne ? x[3] : 0.0f);
        s.f_max = fmaxf(s.f_max, x[0]);
    }
    out.bins = take(2 * (size_t)nd * P);
    for (int det = 0; det < nd; det++)
        for (int b = 0; b < nb; b++) {
            const int place = 32 * (b % s.epl) + b / s.epl;
            const float* y = host.bins + 7 * ((size_t)det * host.n_bins + b);
            d[out.bins + (size_t)(2 * det) * P + place] = make_float4(y[0], y[1], y[2], y[3]);
            d[out.bins + (size_t)(2 * det + 1) * P + place] = make_float4(y[4], y[5], y[6], 0.0f);
        }
    out.weights = take(s.calibration ? (size_t)nd * n * P : 0);
    out.ranges = take(s.calibration ? (size_t)nd * n : 0);
    out.precision = take(s.calibration ? (size_t)nd * 2 * n * BAND / 4 : 0);
    out.node_map = take(s.calibration ? ((size_t)nd * 2 * n * 5 + 3) / 4 : 0);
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
    h.t.precision = reinterpret_cast<const float*>(base + h.precision);
    h.t.node_map = reinterpret_cast<const float*>(base + h.node_map);
}

// ------------------------------------------------------------------------------------------- the state of a group
template <int NW, int CANDIDATES>
struct Group {
    static constexpr int WALKERS = NW, SLOTS = NW * CANDIDATES;
    static_assert(SLOTS >= 3 && SLOTS <= 32, "the scalar stage needs four warps");
    // the scalar stage's results, by slot: the parts of the set-up, the chart, and the responses at the time before
    // the linear-free shift with their derivatives in the sidereal time
    Waveform phase[SLOTS], amplitude[SLOTS];
    MassPowers powers[SLOTS];
    ChartPoint point[SLOTS];
    Response response[SLOTS][MAX_DETECTORS][2];
    // the edge stage's: z (Re, Im), <h | h>, and 1 if the point is inside the prior; the sums of the local basis
    float4 sums[SLOTS];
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
GWSL_HD size_t slot_scratch_bytes(const StageTables& s) { return (size_t)s.places * (sizeof(float2) + sizeof(float4)); }

template <int NW, int CANDIDATES>
GWSL_HD size_t group_bytes(const StageTables& s) {
    return (sizeof(Group<NW, CANDIDATES>) + 15) / 16 * 16 + (size_t)NW * CANDIDATES * slot_scratch_bytes(s);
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

// The sizes of the groups (walkers, candidates of a walker), in the order of preference; the first whose shared memory
// the GPU has (-1 if none)
enum { GROUP_TREE, GROUP_SINGLE, GROUP_SMALL };

inline int choose_group(const StageTables& s) {
    int device = 0, limit = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (group_bytes<5, 3>(s) <= (size_t)limit) return GROUP_TREE;
    if (group_bytes<5, 1>(s) <= (size_t)limit) return GROUP_SINGLE;
    if (group_bytes<3, 1>(s) <= (size_t)limit) return GROUP_SMALL;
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

// The sums of the local basis of detector d from its bins (in the slot's scratch): the threads (j, k), k < 3, share
// the bins of B-spline j, and the first of them stores the sums
__device__ __forceinline__ void local_basis_sums(const StageTables& s, int d, const float4* bins, float4 (*out)[2],
                                                 int lane) {
    __syncwarp();
    const int j = lane / SUM_THREADS, k = lane - j * SUM_THREADS;
    float v[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (j < LOCAL_NODES) {
        const int4 r = s.ranges[d * LOCAL_NODES + j];
        const int n = r.y - r.x, b0 = r.x + n * k / SUM_THREADS, b1 = r.x + n * (k + 1) / SUM_THREADS;
        const float4* w = s.weights + (size_t)(d * LOCAL_NODES + j) * s.bins_padded;
        for (int b = b0; b < b1; b++) {
            const float4 wb = w[b], y = bins[b];
            const float hs = wb.x * y.z;
            v[0] += wb.x * y.x;
            v[1] += wb.x * y.y;
            v[2] += hs;
            v[3] += hs * wb.x;
            v[4] += hs * wb.y;
            v[5] += hs * wb.z;
            v[6] += hs * wb.w;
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
template <class G>
__device__ __forceinline__ void edge_stage(const Chart& c, const Tables& t, const StageTables& s, G& g, float* scratch,
                                           int slot, int lane) {
    if (!g.has[slot]) return;
    PART_START
    const ChartPoint& x = g.point[slot];
    if (!x.inside) {
        if (lane == 0) g.sums[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const Waveform& wp = g.phase[slot];
    const Waveform& wa = g.amplitude[slot];
    const MassPowers& m = g.powers[slot];
    const bool merger_ringdown = !(s.f_max < wp.model.bbh.f2 && s.f_max < wa.model.bbh.f4);
    float2* values = reinterpret_cast<float2*>(scratch);               // (places): the ratio and phase difference
    float4* bins = reinterpret_cast<float4*>(values + s.places);       // (places): a detector's bins, in their order
    const float4* edge_a = s.edges;
    const float4* edge_b = s.edges + s.places;
    const float4* edge_c = s.edges + 2 * s.places;
    float sum = 0.0f;
    for (int j = 0; j < s.epl; j++) {
        const int place = 32 * j + lane;
        const float4 a = edge_a[place], b = edge_b[place], e = edge_c[place];
        const float p[N_POWERS] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float amplitude, phase;
        if (wp.tidal) nrtidal_fast(wp.model, wa.model, m, p, &amplitude, &phase, merger_ringdown);
        else phenomd_fast(wp.model.bbh, wa.model.bbh, m, p, &amplitude, &phase, merger_ringdown);
        const float dphi = phase - e.y;
        values[place] = make_float2(amplitude * t.inv_scale * e.x, dphi);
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
        const float4* y = s.bins + (size_t)(2 * d) * s.places;
        float lower_re, lower_im;
        edge_phasor(values[lane], edge_c[lane].z, dt, &lower_re, &lower_im);
        const float next_re = __shfl_down_sync(FULL_WARP, lower_re, 1), next_im = __shfl_down_sync(FULL_WARP, lower_im, 1);
        for (int j = 0; j < s.epl; j++) {
            const int place = 32 * j + lane;
            float upper_re = next_re, upper_im = next_im;
            if (j + 1 < s.epl) edge_phasor(values[place + 32], edge_c[place + 32].z, dt, &upper_re, &upper_im);
            const float4 y0 = y[place], y1 = y[s.places + place];
            const float yb[7] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z};
            float o[3];
            bin_terms(yb, edge_b[place].w, lower_re, lower_im, upper_re, upper_im, f_re, f_im, f2, o);
            z_re += o[0];
            z_im += o[1];
            h += o[2];
            if (s.calibration) bins[lane * s.epl + j] = make_float4(o[0], o[1], o[2], 0.0f);
            lower_re = upper_re;
            lower_im = upper_im;
        }
        PART_MARK(5)
        if (s.calibration) local_basis_sums(s, d, bins, g.local[slot][d], lane);
        PART_MARK(6)
    }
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
            g.blocks[slot][blk] = band_solve<LOCAL_NODES>(&g.local[slot][blk / 2][0][0].x,
                                                          s.precision + blk * LOCAL_NODES * BAND, blk & 1,
                                                          i1_over_i0(az), z.x / az, z.y / az, xg, xv, xw);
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
template <class G>
__device__ __forceinline__ void evaluate(const Chart& c, const Tables& t, const StageTables& s, G& g, float* scratch,
                                         const SolveLayout& l, int warp, int lane) {
    scalar_stage(c, t, g, warp, lane);
    __syncthreads();
    if (warp < G::SLOTS) edge_stage(c, t, s, g, scratch + warp * (slot_scratch_bytes(s) / 4), warp, lane);
    __syncthreads();
    if (warp < l.warps) solve_stage(c, t, s, g, l, warp, lane);
    __syncthreads();
}

// ------------------------------------------------------------------------------------------------- the moves
// What the walkers of an iteration start from (stage.h's Iteration on the device), and where they end
struct WalkerArgs {
    int K, d, n_steps, n_pairs, iteration;
    float lstar;
    uint64_t seed;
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
template <int NW, int CANDIDATES>
__global__ void __launch_bounds__(32 * (NW * CANDIDATES + 1))
    staged_walkers(Chart c, Tables t, StageTables s, WalkerArgs a) {
    using G = Group<NW, CANDIDATES>;
    extern __shared__ float4 shared_memory[];
    G& g = *reinterpret_cast<G*>(shared_memory);
    float* scratch = reinterpret_cast<float*>(shared_memory + (sizeof(G) + 15) / 16);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const SolveLayout l = solve_layout<CANDIDATES>(s, t, G::SLOTS);
    // the thread of each walker in the solve stage, and the threads of the service warp
    const int per_walker = CANDIDATES * l.per_slot;
    const int solve_walker = warp * l.walkers_per_warp + lane / per_walker;
    const bool walker_thread = warp < l.warps && lane % per_walker == 0 && lane / per_walker < l.walkers_per_warp
                               && solve_walker < NW;
    const bool service = warp == G::SLOTS && lane < NW * (32 / NW);
    const int w = service ? lane % NW : min(solve_walker, NW - 1), k = lane / NW;
    const int global = blockIdx.x * NW + w;
    const bool live = global < a.K;
    const Random stream(stream_key(a.seed, (uint64_t)a.iteration + 1, (uint64_t)min(global, a.K - 1)));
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
    while (any_walking(g)) {
        int done = 0;
        bool on = false;
        if (service) {
            done = g.done[w];
            on = !g.finished[w];
        }
        scalar_stage(c, t, g, warp, lane);
        __syncthreads();
        STAGE_MARK(0)
        if (warp < G::SLOTS) edge_stage(c, t, s, g, scratch + warp * (slot_scratch_bytes(s) / 4), warp, lane);
        if (service) {
            draw_moves(g, a, stream, made, done, on, w, k);
            if (k == 0) g.ready[w] = made;
        }
        __syncthreads();
        STAGE_MARK(1)
        if (warp < l.warps) {
            solve_stage(c, t, s, g, l, warp, lane);
            PART_START
            if (walker_thread) {
                accept_moves(g, a.lstar, a.d, w);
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
template <int NW, int CANDIDATES>
__global__ void __launch_bounds__(32 * (NW * CANDIDATES + 1))
    staged_density(Chart c, Tables t, StageTables s, const float* u, int n, int d, float* out) {
    using G = Group<NW, CANDIDATES>;
    extern __shared__ float4 shared_memory[];
    G& g = *reinterpret_cast<G*>(shared_memory);
    float* scratch = reinterpret_cast<float*>(shared_memory + (sizeof(G) + 15) / 16);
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
    evaluate(c, t, s, g, scratch, l, warp, lane);
    if (loads && j < n) out[j] = g.has[lane] ? g.out[lane] : -INFINITY;
}

}  // namespace gwsl
