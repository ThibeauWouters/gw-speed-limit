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
    int local_records;                 // the records of the tables of the local basis's sums (plans .. weights)
    int local_shared;                  // 1: a group copies them to its shared memory
    float log_variance_sum;            // of the local basis
    const float4* edges;               // (3, places): the powers of f (two records, N_POWERS), and 1 / A_fid, the phase
                                       // of the fiducial, 2 pi f and the weight of the edge in the linear-free shift
    const float4* bins;                // (n_detectors, 2, places): the summary data of the bin that starts at the edge
    const int4* plans;                 // (n_detectors, 32): thread k's B-spline j, its bins [b0, b1) in the sums, and
                                       // the place of its first weights
    const int4* lanes;                 // (n_detectors, nodes): the threads [first, first + n) of B-spline j
    const float4* weights;             // the B-splines j .. j + 3 at the bins of the threads, in their order
    const float* precision;            // (n_detectors, 2, nodes, BAND): the prior's band in the local basis
    const float* node_map;             // (n_detectors, 2, nodes, 5)
};

// The tables of the staged form on the host, in one buffer of 16-byte records; false if the calibration's basis is not
// the spline of the local basis
struct StageTablesHost {
    std::vector<float4> data;
    size_t edges, bins, plans, lanes, weights, precision, node_map;     // the offsets of the parts, in records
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
    s.local_shared = 0;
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
    // the sums of the local basis: the threads of each B-spline in proportion to its bins (at least one), its bins
    // split evenly between them, and the weights of the bins in the order of the threads
    int lo[MAX_DETECTORS][MAX_NODES], count[MAX_DETECTORS][MAX_NODES], threads[MAX_DETECTORS][MAX_NODES];
    size_t pairs = 0;
    for (int det = 0; s.calibration && det < nd; det++) {
        int hi[MAX_NODES], total = 0, used = 0;
        for (int j = 0; j < n; j++) lo[det][j] = nb, hi[j] = 0;
        for (int b = 0; b < nb; b++)
            for (int i = 0, j0 = local.first[(size_t)det * host.n_bins + b]; i < BAND; i++) {
                lo[det][j0 + i] = std::min(lo[det][j0 + i], b);
                hi[j0 + i] = std::max(hi[j0 + i], b + 1);
            }
        for (int j = 0; j < n; j++) {
            count[det][j] = std::max(hi[j] - lo[det][j], 0);
            total += count[det][j];
        }
        int* th = threads[det];
        const int* ct = count[det];
        for (int j = 0; j < n; j++) {
            th[j] = ct[j] > 0 ? std::max(1, (int)(32.0 * ct[j] / std::max(total, 1))) : 0;
            used += th[j];
        }
        while (used > 32) {                        // too many: take one from the B-spline with the fewest bins a thread
            int best = -1;
            for (int j = 0; j < n; j++)
                if (th[j] > 1 && (best < 0 || ct[j] * th[best] < ct[best] * th[j])) best = j;
            th[best]--;
            used--;
        }
        while (used < 32) {                        // spare threads: to the B-spline with the most bins a thread
            int best = 0;
            for (int j = 1; j < n; j++)
                if (ct[j] * th[best] > ct[best] * th[j]) best = j;
            if (ct[best] == 0) break;
            th[best]++;
            used++;
        }
        pairs += total;
    }
    out.plans = take(s.calibration ? (size_t)nd * 32 : 0);
    out.lanes = take(s.calibration ? (size_t)nd * n : 0);
    out.weights = take(pairs);
    out.precision = take(s.calibration ? (size_t)nd * 2 * n * BAND / 4 : 0);
    out.node_map = take(s.calibration ? ((size_t)nd * 2 * n * 5 + 3) / 4 : 0);
    s.local_records = (int)(out.precision - out.plans);
    if (s.calibration) {
        size_t at = 0;                             // the next pair
        for (int det = 0; det < nd; det++) {
            int4* plan = reinterpret_cast<int4*>(&d[out.plans + (size_t)det * 32]);
            int4* lane_of = reinterpret_cast<int4*>(&d[out.lanes + (size_t)det * n]);
            for (int k = 0; k < 32; k++) plan[k] = make_int4(0, 0, 0, (int)at);
            for (int j = 0, k = 0; j < n; j++) {
                lane_of[j] = make_int4(k, threads[det][j], 0, 0);
                for (int i = 0; i < threads[det][j]; i++, k++) {
                    const int b0 = lo[det][j] + count[det][j] * i / threads[det][j];
                    const int b1 = lo[det][j] + count[det][j] * (i + 1) / threads[det][j];
                    plan[k] = make_int4(j, b0, b1, (int)at);
                    for (int b = b0; b < b1; b++, at++) {     // B-splines j .. j + 3 at the bin, zero beyond
                        const int j0 = local.first[(size_t)det * host.n_bins + b];
                        const float* w = &local.weights[((size_t)det * host.n_bins + b) * BAND];
                        float v[BAND] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int m = 0; j - j0 + m < BAND; m++) v[m] = w[j - j0 + m];
                        d[out.weights + at] = make_float4(v[0], v[1], v[2], v[3]);
                    }
                }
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
    h.t.plans = reinterpret_cast<const int4*>(base + h.plans);
    h.t.lanes = reinterpret_cast<const int4*>(base + h.lanes);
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
    return (size_t)s.places * sizeof(float2) + (size_t)(s.places > 64 ? s.places : 64) * sizeof(float4);
}

template <class G>
GWSL_HD size_t group_bytes(const StageTables& s) {
    return (sizeof(G) + 15) / 16 * 16 + (s.local_shared ? 16 * (size_t)s.local_records : 0)
           + (size_t)G::EDGES * slot_scratch_bytes(s);
}

// The tables of the local basis's sums in the group's shared memory (after its state) if it holds them, and the
// slots' scratch after them; returns the group's tables
template <class G>
__device__ __forceinline__ StageTables group_tables(const StageTables& s, float4* shared, float*& scratch) {
    float4* local = shared + (sizeof(G) + 15) / 16;
    scratch = reinterpret_cast<float*>(local + (s.local_shared ? s.local_records : 0));
    if (!s.local_shared) return s;
    const float4* from = reinterpret_cast<const float4*>(s.plans);
    for (int i = threadIdx.x; i < s.local_records; i += blockDim.x) local[i] = from[i];
    StageTables h = s;
    h.plans = reinterpret_cast<const int4*>(local);
    h.lanes = reinterpret_cast<const int4*>(local + (reinterpret_cast<const float4*>(s.lanes) - from));
    h.weights = local + (s.weights - from);
    return h;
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

// The groups (walkers, candidates of a walker, edge warps), in the order of preference: the first whose shared memory
// the GPU has (-1 if none). Groups of 9 walkers (their 27 slots on 14 edge warps) come first when the walkers need
// fewer waves of them than of groups of 5 on the GPU's multiprocessors (walkers: 0 for the density, which has no waves).
enum { GROUP_WIDE, GROUP_TREE, GROUP_SINGLE, GROUP_SMALL };
using WideGroup = Group<9, 3, 14>;
using TreeGroup = Group<5, 3>;
using SingleGroup = Group<5, 1>;
using SmallGroup = Group<3, 1>;

inline int choose_group(StageTables& s, int walkers = 0) {
    int device = 0, limit = 0, processors = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device);
    auto waves = [&](int nw) { return ((walkers + nw - 1) / nw + processors - 1) / processors; };
    const bool wide = walkers > 0 && waves(9) < waves(5);
    for (int group = wide ? GROUP_WIDE : GROUP_TREE; group <= GROUP_SMALL; group++)
        for (int local = s.calibration; local >= 0; local--) {
            s.local_shared = local;
            const size_t bytes = group == GROUP_WIDE ? group_bytes<WideGroup>(s)
                               : group == GROUP_TREE ? group_bytes<TreeGroup>(s)
                               : group == GROUP_SINGLE ? group_bytes<SingleGroup>(s) : group_bytes<SmallGroup>(s);
            if (bytes <= (size_t)limit) return group;
        }
    s.local_shared = 0;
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

// The sums of the local basis of detector d from its bins (in the slot's scratch, which holds at least 64 records):
// each thread takes a run of the bins of one B-spline (s.plans: the B-splines have threads in proportion to their
// bins), and the first threads add the parts of their B-splines in order
__device__ __forceinline__ void local_basis_sums(const StageTables& s, int d, float4* bins, float4 (*out)[2], int lane) {
    __syncwarp();
    const int4 plan = s.plans[d * 32 + lane];
    const float4* w = s.weights + plan.w - plan.y;
    float v[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = plan.y; b < plan.z; b++) {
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
    __syncwarp();
    bins[2 * lane] = make_float4(v[0], v[1], v[2], 0.0f);
    bins[2 * lane + 1] = make_float4(v[3], v[4], v[5], v[6]);
    __syncwarp();
    if (lane < LOCAL_NODES) {
        const int4 l = s.lanes[d * LOCAL_NODES + lane];
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), q = a;
        for (int k = l.x; k < l.x + l.y; k++) {
            const float4 x = bins[2 * k], y = bins[2 * k + 1];
            a.x += x.x;
            a.y += x.y;
            a.z += x.z;
            q.x += y.x;
            q.y += y.y;
            q.z += y.z;
            q.w += y.w;
        }
        out[lane][0] = a;
        out[lane][1] = q;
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
    for (int slot = warp; warp < G::EDGES && slot < G::SLOTS; slot += G::EDGES)
        edge_stage(c, t, s, g, scratch + warp * (slot_scratch_bytes(s) / 4), slot, lane);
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
template <int NW, int CANDIDATES, int EDGE_WARPS = NW * CANDIDATES>
__global__ void __launch_bounds__(32 * (EDGE_WARPS + 1))
    staged_walkers(Chart c, Tables t, StageTables global_tables, WalkerArgs a) {
    using G = Group<NW, CANDIDATES, EDGE_WARPS>;
    extern __shared__ float4 shared_memory[];
    G& g = *reinterpret_cast<G*>(shared_memory);
    float* scratch;
    const StageTables s = group_tables<G>(global_tables, shared_memory, scratch);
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
            edge_stage(c, t, s, g, scratch + warp * (slot_scratch_bytes(s) / 4), slot, lane);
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
template <int NW, int CANDIDATES, int EDGE_WARPS = NW * CANDIDATES>
__global__ void __launch_bounds__(32 * (EDGE_WARPS + 1))
    staged_density(Chart c, Tables t, StageTables global_tables, const float* u, int n, int d, float* out) {
    using G = Group<NW, CANDIDATES, EDGE_WARPS>;
    extern __shared__ float4 shared_memory[];
    G& g = *reinterpret_cast<G*>(shared_memory);
    float* scratch;
    const StageTables s = group_tables<G>(global_tables, shared_memory, scratch);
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
