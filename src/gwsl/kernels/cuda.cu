// The binned likelihood as an XLA custom call on the GPU: one warp of 32 threads for each point, which share the
// items of each step of likelihood.h (the edges, the bins, the moments), with the sums over them reduced across the
// warp; the last step, the marginalisation, runs on the first thread of the warp. The workspace of the points is
// scratch memory from XLA. The density and the DE stage run in the staged form of aligned_gpu.cuh.
//
// Built as the reference design's kernels are, with nvcc -O3 -arch=<the GPU's> -use_fast_math, from the CUDA toolkit of the
// runtime that JAX uses (12.9 here).
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <vector>

#include "bindings.h"
#include "density/density.h"
#include "samplers/latent_gpu.cuh"
#include "likelihood/precessing_gpu.cuh"
#include "samplers/stage.h"
#include "likelihood/aligned_gpu.cuh"

namespace gwsl {

constexpr int WARPS = 4;    // the points of a block

__device__ float warp_sum(float x) {
    for (int o = 16; o > 0; o /= 2) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__global__ void likelihood_kernel(Tables t, const float* params, int n, float* memory, float* out, float* out_shift) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.x * WARPS + threadIdx.x / 32;
    if (j >= n) return;                                   // the whole warp leaves together
    const float* p = params + N_PARAMETERS * j;
    Workspace ws = workspace(t, memory + (size_t)j * workspace_size(t));
    Waveform w = setup_waveform(t, p);
    float sum = 0.0f;
    for (int e = lane; e < t.n_edges; e += 32) sum += edge(t, w, e, ws.edges + 2 * e);
    float s = linear_free_shift(t, warp_sum(sum));
    __syncwarp();
    Extrinsic x = extrinsic(t, p, s);
    for (int i = lane; i < t.n_detectors * t.n_bins; i += 32) bin(t, x, ws.edges, i, ws.bins + 3 * i);
    __syncwarp();
    for (int m = lane; m < n_moments(t); m += 32) ws.moments[m] = moment(t, ws.bins, m);
    __syncwarp();
    if (lane == 0) {
        out[j] = marginalise(t, ws.moments);
        out_shift[j] = s;
    }
}

static ffi::Error likelihood_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats params, Floats edges,
                                  Floats widths, Floats bins, Floats detectors, Floats basis, Floats variances,
                                  Floats qnm_ringdown, Floats qnm_damping, float f_ref, float df, float gmst,
                                  float inv_scale, float shift_max, float calibration_shift_max, int32_t waveform,
                                  ffi::ResultBuffer<ffi::F32> log_likelihood, ffi::ResultBuffer<ffi::F32> shift) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    ffi::Error error = check(t, params);
    if (error.failure()) return error;
    const int n = (int)params.dimensions()[0];
    if (n == 0) return ffi::Error::Success();
    auto memory = scratch.Allocate(sizeof(float) * (size_t)n * workspace_size(t), sizeof(float));
    if (!memory.has_value()) return ffi::Error::Internal("could not allocate the workspace");
    likelihood_kernel<<<(n + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(
        t, params.typed_data(), n, static_cast<float*>(*memory), log_likelihood->typed_data(), shift->typed_data());
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}


// ------------------------------------------------------------------------------------------------ the DE stage
// The density of a point on the 32 threads of a warp: every thread computes the chart and the set-up of the
// waveform, the threads share the edges, the bins and the moments, and the first thread marginalises. All threads
// return the same value.
// The calibration marginal with a block (detector, amplitude or phase) on each of the first threads of the warp; every
// thread returns the same value
__device__ float warp_marginalise(const Tables& t, const float* moments, int lane) {
    const float z_re = moments[0], z_im = moments[1], h = moments[2];
    const float az = sqrtf(z_re * z_re + z_im * z_im);
    const float log_l0 = log_i0(az) - 0.5f * h;
    if (t.n_nodes != 10) {                      // the general form, on the first thread
        float out = lane == 0 ? marginalise(t, moments) : 0.0f;
        return __shfl_sync(0xffffffffu, out, 0);
    }
    constexpr int N = 10;
    const float r = i1_over_i0(az), r_prime = 1.0f - r / az - r * r;
    const int n_blocks = 2 * t.n_detectors;
    float xg[N], xv[N], xw[N];
    BlockSums s = {0, 0, 0, 0, 0, 0, 0, 0, true};
    if (lane < n_blocks) s = block_solve<N>(t, moments, lane, r, z_re / az, z_im / az, xg, xv, xw);
    float sums[8] = {s.uvv, s.uvw, s.uwv, s.uww, s.uvg, s.uwg, s.gg, s.log_diag};
    for (int i = 0; i < 8; i++) sums[i] = warp_sum(sums[i]);
    const bool positive = __all_sync(0xffffffffu, s.positive);
    if (!positive) return log_l0;
    const float C0 = r / az, C1 = r_prime;
    const float K00 = 1.0f - C0 * sums[0], K01 = -C0 * sums[1], K10 = -C1 * sums[2], K11 = 1.0f - C1 * sums[3];
    const float det_k = K00 * K11 - K01 * K10;
    const float r0 = C0 * sums[4], r1 = C1 * sums[5];
    const float y0 = (K11 * r0 - K01 * r1) / det_k, y1 = (K00 * r1 - K10 * r0) / det_k;
    float worst = lane < n_blocks ? block_worst<N>(t, lane, xg, xv, xw, y0, y1) : 0.0f;
    for (int o = 16; o > 0; o /= 2) worst = fmaxf(worst, __shfl_xor_sync(0xffffffffu, worst, o));
    const float log_det = t.log_variance_sum + 2.0f * sums[7] + logf(fmaxf(det_k, 1e-30f));
    const float out = log_l0 + 0.5f * (sums[6] + sums[4] * y0 + sums[5] * y1) - 0.5f * log_det;
    const bool ok = det_k > 0.0f && worst < t.calibration_shift_max && isfinite(out);
    return ok ? out : log_l0;
}

#ifdef GWSL_PROFILE
// clock cycles of each phase of warp_density (the first thread of each warp), for a development build
__device__ unsigned long long profile_cycles[8];
#define PROFILE_MARK(k) if (lane == 0) { long long now_ = clock64(); atomicAdd(&profile_cycles[k], (unsigned long long)(now_ - mark_)); mark_ = now_; }
#else
#define PROFILE_MARK(k)
#endif

__device__ float warp_density(const Chart& c, const Tables& t, const float* u, const Workspace& ws, int lane) {
#ifdef GWSL_PROFILE
    long long mark_ = clock64();
#endif
    for (int i = 0; i < c.n_dimensions; i++)
        if (!(u[i] > 0.0f && u[i] < 1.0f)) return -INFINITY;
    ChartPoint x = chart_point(c, t, u);
    if (!x.inside) return -INFINITY;
    PROFILE_MARK(0)
    Waveform w = setup_waveform(t, x.p);
    const MassPowers m = mass_powers(w.model.bbh);
    PROFILE_MARK(1)
    float sum = 0.0f;
    for (int e = lane; e < t.n_active; e += 32) {
        float amplitude, phase;
        if (w.tidal) nrtidal_fast(w.model, m, t.powers + N_POWERS * e, &amplitude, &phase);
        else phenomd_fast(w.model.bbh, m, t.powers + N_POWERS * e, &amplitude, &phase);
        ws.edges[2 * e] = amplitude * t.inv_scale * t.edges[4 * e + 1];
        ws.edges[2 * e + 1] = phase - t.edges[4 * e + 2];
        sum += t.edges[4 * e + 3] * ws.edges[2 * e + 1];
    }
    float shift = linear_free_shift(t, warp_sum(sum));
    PROFILE_MARK(2)
    if (!time_inside(c, x, shift)) return -INFINITY;
    __syncwarp();
    Extrinsic e = extrinsic(t, x.p, shift);
    const int nb = t.n_active - 1;
    for (int i = lane; i < t.n_detectors * nb; i += 32) {
        int d = i / nb, b = i - d * nb;
        bin(t, e, ws.edges, d * t.n_bins + b, ws.bins + 3 * (d * t.n_bins + b));
    }
    __syncwarp();
    PROFILE_MARK(3)
    for (int k = lane; k < n_moments(t); k += 32) ws.moments[k] = moment(t, ws.bins, k);
    __syncwarp();
    PROFILE_MARK(4)
    float out = warp_marginalise(t, ws.moments, lane) + x.log_prior + c.log_volume;
    PROFILE_MARK(5)
    return out == out ? out : -INFINITY;
}

// The walkers of an iteration: a warp each, which takes its n_steps moves; every thread of the warp draws the same
// random numbers, so they agree on every move without exchanging them
__global__ void evolve_kernel(Chart c, Tables t, int K, int d, int n_steps, int n_pairs, float lstar, uint64_t seed,
                              int iteration, const float* starts, const float* start_l, const float* donors,
                              const int* start, float* memory, float* out_u, float* out_l) {
    const int lane = threadIdx.x % 32;
    const int w = blockIdx.x * WARPS + threadIdx.x / 32;
    if (w >= K) return;
    Workspace ws = workspace(t, memory + (size_t)w * workspace_size(t));
    float x[MAX_DIMENSIONS], proposal[MAX_DIMENSIONS];
    for (int i = 0; i < d; i++) x[i] = starts[(size_t)start[w] * d + i];
    float lx = start_l[start[w]];
    Random r(stream_key(seed, (uint64_t)iteration + 1, (uint64_t)w));
    for (int s = 0; s < n_steps; s++) {
        DEMove m = draw_move(r, n_pairs, d);
        if (!propose(m, x, donors, d, proposal)) continue;
        float lp = warp_density(c, t, proposal, ws, lane);
        if (lp > lstar) {
            for (int i = 0; i < d; i++) x[i] = proposal[i];
            lx = lp;
        }
    }
    if (lane == 0) {
        for (int i = 0; i < d; i++) out_u[(size_t)w * d + i] = x[i];
        out_l[w] = lx;
    }
}


// The tables of the device: the values that finish_tables computes, from host copies, and the powers of f on the
// device (in memory from XLA's scratch); with stage, also the tables of the staged form (aligned_gpu.cuh), if they can
// be made (*staged)
static ffi::Error device_tables(cudaStream_t stream, ffi::ScratchAllocator& scratch, Tables& t,
                                StageTables* stage = nullptr, bool* staged = nullptr) {
    std::vector<float> edges(4 * t.n_edges), widths(t.n_bins), variances(2 * t.n_detectors * t.n_nodes);
    std::vector<float> bins, basis;
    cudaMemcpyAsync(edges.data(), t.edges, sizeof(float) * edges.size(), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(widths.data(), t.widths, sizeof(float) * widths.size(), cudaMemcpyDeviceToHost, stream);
    if (!variances.empty())
        cudaMemcpyAsync(variances.data(), t.variances, sizeof(float) * variances.size(), cudaMemcpyDeviceToHost, stream);
    if (stage) {
        bins.resize((size_t)7 * t.n_detectors * t.n_bins);
        basis.resize((size_t)t.n_detectors * t.n_bins * t.n_nodes);
        cudaMemcpyAsync(bins.data(), t.bins, sizeof(float) * bins.size(), cudaMemcpyDeviceToHost, stream);
        if (!basis.empty())
            cudaMemcpyAsync(basis.data(), t.basis, sizeof(float) * basis.size(), cudaMemcpyDeviceToHost, stream);
    }
    cudaStreamSynchronize(stream);
    Tables host = t;
    host.edges = edges.data();
    host.widths = widths.data();
    host.variances = variances.data();
    host.bins = bins.data();
    host.basis = basis.data();
    finish_tables(host);
    std::vector<float> powers((size_t)t.n_edges * N_POWERS);
    fill_powers(host, powers.data());
    StageTablesHost stage_host;
    const bool made = stage && stage_tables(host, stage_host);
    const size_t n_powers = (powers.size() + 3) / 4, n_stage = made ? stage_host.data.size() : 0;
    auto memory = scratch.Allocate(sizeof(float4) * (n_powers + n_stage), sizeof(float4));
    if (!memory.has_value()) return ffi::Error::Internal("could not allocate the tables");
    float4* base = static_cast<float4*>(*memory);
    cudaMemcpyAsync(base, powers.data(), sizeof(float) * powers.size(), cudaMemcpyHostToDevice, stream);
    if (made) {
        cudaMemcpyAsync(base + n_powers, stage_host.data.data(), sizeof(float4) * n_stage, cudaMemcpyHostToDevice, stream);
        stage_pointers(stage_host, base + n_powers);
        *stage = stage_host.t;
    }
    if (staged) *staged = made;
    host.edges = t.edges;
    host.widths = t.widths;
    host.variances = t.variances;
    host.bins = t.bins;
    host.basis = t.basis;
    host.powers = reinterpret_cast<float*>(base);
    t = host;
    return ffi::Error::Success();
}

template <class G, int NW, int C, int E>
static void launch_walkers(cudaStream_t stream, const Chart& c, const Tables& t, const StageTables& s,
                           const WalkerArgs& a) {
    const size_t bytes = group_bytes<G>(s);
    auto kernel = s.window ? staged_walkers<NW, C, E, true> : s.epl == 2 ? staged_walkers<NW, C, E, false, 2>
                                                                          : staged_walkers<NW, C, E, false>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    kernel<<<(a.K + NW - 1) / NW, 32 * G::WARPS, bytes, stream>>>(c, t, s, a);
}

// The launch of the walkers' kernel as a node of a graph; args holds pointers to c, t, s and a
template <class G, int NW, int C, int E>
static cudaKernelNodeParams walker_node(const StageTables& s, int K, void** args) {
    cudaKernelNodeParams p = {};
    auto kernel = s.window ? staged_walkers<NW, C, E, true> : s.epl == 2 ? staged_walkers<NW, C, E, false, 2>
                                                                          : staged_walkers<NW, C, E, false>;
    p.func = (void*)kernel;
    p.gridDim = dim3((K + NW - 1) / NW);
    p.blockDim = dim3(32 * G::WARPS);
    p.sharedMemBytes = (unsigned)group_bytes<G>(s);
    p.kernelParams = args;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)p.sharedMemBytes);
    return p;
}

static cudaKernelNodeParams walkers_node(int group, const StageTables& s, int K, void** args) {
    if (group == GROUP_WIDE) return walker_node<WideGroup, 9, 3, 14>(s, K, args);
    if (group == GROUP_TREE) return walker_node<TreeGroup, 5, 3, 15>(s, K, args);
    if (group == GROUP_SINGLE) return walker_node<SingleGroup, 5, 1, 5>(s, K, args);
    return walker_node<SmallGroup, 3, 1, 3>(s, K, args);
}

static void walkers(int group, cudaStream_t stream, const Chart& c, const Tables& t, const StageTables& s,
                    const WalkerArgs& a) {
    if (group == GROUP_WIDE) launch_walkers<WideGroup, 9, 3, 14>(stream, c, t, s, a);
    else if (group == GROUP_TREE) launch_walkers<TreeGroup, 5, 3, 15>(stream, c, t, s, a);
    else if (group == GROUP_SINGLE) launch_walkers<SingleGroup, 5, 1, 5>(stream, c, t, s, a);
    else launch_walkers<SmallGroup, 3, 1, 3>(stream, c, t, s, a);
}

template <class G, int NW, int C>
static void launch_density(cudaStream_t stream, const Chart& c, const Tables& t, const StageTables& s, const float* u,
                           int n, int d, float* out) {
    const size_t bytes = group_bytes<G>(s);
    auto kernel = s.window ? staged_density<NW, C, NW * C, true>
                           : s.epl == 2 ? staged_density<NW, C, NW * C, false, 2> : staged_density<NW, C, NW * C, false>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
    kernel<<<(n + G::SLOTS - 1) / G::SLOTS, 32 * G::WARPS, bytes, stream>>>(c, t, s, u, n, d, out);
}

__global__ void density_kernel(Chart c, Tables t, const float* u, int n, int d, float* memory, float* out) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.x * WARPS + threadIdx.x / 32;
    if (j >= n) return;
    Workspace ws = workspace(t, memory + (size_t)j * workspace_size(t));
    float x[MAX_DIMENSIONS];
    for (int i = 0; i < d; i++) x[i] = u[(size_t)j * d + i];
    float value = warp_density(c, t, x, ws, lane);
    if (lane == 0) out[j] = value;
}

static ffi::Error density_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats points, Floats chart,
                               Floats edges, Floats widths, Floats bins, Floats detectors, Floats basis,
                               Floats variances, Floats qnm_ringdown, Floats qnm_damping, float f_ref, float df,
                               float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                               int32_t waveform, ffi::ResultBuffer<ffi::F32> out) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    StageTables stage;
    bool staged = false;
    ffi::Error error = device_tables(stream, scratch, t, &stage, &staged);
    if (error.failure()) return error;
    const int group = staged && !getenv("GWSL_WARP_STAGE") ? choose_group(stage, t.n_detectors) : -1;
    std::vector<float> chart_host(CHART_SIZE);
    cudaMemcpyAsync(chart_host.data(), chart.typed_data(), sizeof(float) * CHART_SIZE, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    Chart c = chart_from(chart_host.data());
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (n == 0) return ffi::Error::Success();
    if (group == GROUP_TREE) {
        launch_density<TreeGroup, 5, 3>(stream, c, t, stage, points.typed_data(), n, d, out->typed_data());
    } else if (group == GROUP_SINGLE) {
        launch_density<SingleGroup, 5, 1>(stream, c, t, stage, points.typed_data(), n, d, out->typed_data());
    } else if (group == GROUP_SMALL) {
        launch_density<SmallGroup, 3, 1>(stream, c, t, stage, points.typed_data(), n, d, out->typed_data());
    } else {
        auto memory = scratch.Allocate(sizeof(float) * (size_t)n * workspace_size(t), sizeof(float));
        if (!memory.has_value()) return ffi::Error::Internal("could not allocate the workspace");
        density_kernel<<<(n + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(c, t, points.typed_data(), n, d,
                                                                          static_cast<float*>(*memory),
                                                                          out->typed_data());
    }
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

static ffi::Error de_stage_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats u0, Floats l0,
                                Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart, Floats edges,
                                Floats widths, Floats bins, Floats detectors, Floats basis, Floats variances,
                                Floats qnm_ringdown, Floats qnm_damping, float f_ref, float df, float gmst,
                                float inv_scale, float shift_max, float calibration_shift_max, int32_t waveform,
                                int32_t n_delete, int32_t n_steps, int32_t max_iter, float dlogz,
                                ffi::ResultBuffer<ffi::S32> iterations, ffi::ResultBuffer<ffi::F32> live_u,
                                ffi::ResultBuffer<ffi::F32> live_l, ffi::ResultBuffer<ffi::F32> dead_u,
                                ffi::ResultBuffer<ffi::F32> dead_l) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    StageTables stage;
    bool staged = false;
    ffi::Error error = device_tables(stream, scratch, t, &stage, &staged);
    if (error.failure()) return error;
    const int group = staged && !getenv("GWSL_WARP_STAGE") ? choose_group(stage, t.n_detectors, n_delete) : -1;
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1], K = n_delete, H = (N - K) / 2;
    // the inputs on the host
    std::vector<float> chart_host(CHART_SIZE), u(N * d), l(N), lx0(1);
    uint32_t words[2];
    cudaMemcpyAsync(chart_host.data(), chart.typed_data(), sizeof(float) * CHART_SIZE, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(u.data(), u0.typed_data(), sizeof(float) * N * d, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(l.data(), l0.typed_data(), sizeof(float) * N, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(lx0.data(), log_x0.typed_data(), sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(words, seed_words.typed_data(), sizeof(words), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    Chart c = chart_from(chart_host.data());
    if (d != c.n_dimensions || H < 2) return ffi::Error::InvalidArgument("bad sizes");
    const uint64_t seed = ((uint64_t)words[0] << 32) | words[1];
    // the device memory of the iterations
    auto take = [&](size_t n) { return scratch.Allocate(sizeof(float) * n, sizeof(float)); };
    auto starts = take((size_t)H * d), start_l = take(H), donors = take((size_t)H * d), start = take(K);
    auto memory = take((size_t)K * workspace_size(t)), out_u = take((size_t)K * d), out_l = take(K);
    if (!starts || !start_l || !donors || !start || !memory || !out_u || !out_l)
        return ffi::Error::Internal("could not allocate the stage's memory");
    if (group >= 0 && K <= BOOK_THREADS && sizeof(float) * N <= 48 * 1024 && !getenv("GWSL_HOST_LOOP")) {
        // the iterations on the device (aligned_gpu.cuh: iteration_loop): no copies to the host
        auto u_live = take((size_t)N * d), l_live = take(N), su = take((size_t)N * d), sl = take(N);
        auto state = scratch.Allocate(sizeof(StageState), sizeof(double));
        if (!u_live || !l_live || !su || !sl || !state) return ffi::Error::Internal("could not allocate the stage's memory");
        StageBuffers b{N, K, d, H, max_iter, (double)dlogz, seed, static_cast<float*>(*u_live),
                       static_cast<float*>(*l_live), static_cast<float*>(*su), static_cast<float*>(*sl),
                       static_cast<float*>(*starts), static_cast<float*>(*start_l), static_cast<float*>(*donors),
                       static_cast<int*>(*start), dead_u->typed_data(), dead_l->typed_data(),
                       static_cast<StageState*>(*state)};
        cudaMemcpyAsync(b.u, u0.typed_data(), sizeof(float) * N * d, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(b.l, l0.typed_data(), sizeof(float) * N, cudaMemcpyDeviceToDevice, stream);
        start_stage<<<1, 1, 0, stream>>>(b.state, log_x0.typed_data());
        WalkerArgs a{K, d, n_steps, H, 0, 0.0f, seed, b.state, b.starts, b.start_l, b.donors, b.start, b.u, b.l};
        void* args[] = {&c, &t, &stage, &a};
#ifdef GWSL_PROFILE
        cudaEvent_t begin, end;
        cudaEventCreate(&begin);
        cudaEventCreate(&end);
        cudaEventRecord(begin, stream);
        unsigned long long zeros[16] = {0};
        cudaMemcpyToSymbol(stage_cycles, zeros, sizeof(unsigned long long) * 4);
#endif
        if (!iteration_loop(stream, b, walkers_node(group, stage, K, args)))
            return ffi::Error::Internal("could not run the stage's graph");
        cudaMemcpyAsync(live_u->typed_data(), b.su, sizeof(float) * N * d, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(live_l->typed_data(), b.sl, sizeof(float) * N, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(iterations->typed_data(), &b.state->iteration, sizeof(int), cudaMemcpyDeviceToDevice, stream);
#ifdef GWSL_PROFILE
        cudaEventRecord(end, stream);
        cudaEventSynchronize(end);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, begin, end);
        unsigned long long cycles[4];
        cudaMemcpyFromSymbol(cycles, stage_cycles, sizeof(cycles));
        fprintf(stderr, "staged (group %d, first group): scalar %llu edges %llu solve %llu cycles in %llu rounds\n",
                group, cycles[0], cycles[1], cycles[2], cycles[3]);
        fprintf(stderr, "stage: the graph of the iterations in %.1f ms\n", ms);
#endif
        cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
        return ffi::Error::Success();
    }
    std::vector<float> dead_u_host((size_t)max_iter * K * d), dead_l_host((size_t)max_iter * K), lu(N * d), ll(N);
#ifdef GWSL_PROFILE
    cudaEvent_t before, after;
    cudaEventCreate(&before);
    cudaEventCreate(&after);
    float kernel_ms = 0.0f;
    auto host_start = std::chrono::steady_clock::now();
#endif
    auto evolve = [&](const Iteration& it, float* u_new, float* l_new) {
        cudaMemcpyAsync(*starts, it.starts, sizeof(float) * H * d, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(*start_l, it.start_l, sizeof(float) * H, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(*donors, it.donors, sizeof(float) * H * d, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(*start, it.start, sizeof(int) * K, cudaMemcpyHostToDevice, stream);
#ifdef GWSL_PROFILE
        cudaEventRecord(before, stream);
#endif
        if (group >= 0) {
            WalkerArgs a{K, d, n_steps, it.n_pairs, it.index, it.lstar, seed, nullptr, static_cast<float*>(*starts),
                         static_cast<float*>(*start_l), static_cast<float*>(*donors), static_cast<int*>(*start),
                         static_cast<float*>(*out_u), static_cast<float*>(*out_l)};
            walkers(group, stream, c, t, stage, a);
        } else {
            evolve_kernel<<<(K + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(
                c, t, K, d, n_steps, it.n_pairs, it.lstar, seed, it.index, static_cast<float*>(*starts),
                static_cast<float*>(*start_l), static_cast<float*>(*donors), static_cast<int*>(*start),
                static_cast<float*>(*memory), static_cast<float*>(*out_u), static_cast<float*>(*out_l));
        }
#ifdef GWSL_PROFILE
        cudaEventRecord(after, stream);
#endif
        cudaMemcpyAsync(u_new, *out_u, sizeof(float) * K * d, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(l_new, *out_l, sizeof(float) * K, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
#ifdef GWSL_PROFILE
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, before, after);
        kernel_ms += ms;
#endif
    };
#ifdef GWSL_PROFILE
    unsigned long long zero[8] = {0};
    cudaMemcpyToSymbol(profile_cycles, zero, sizeof(zero));
    cudaMemcpyToSymbol(stage_cycles, zero, sizeof(unsigned long long) * 4);
    unsigned long long zeros[16] = {0};
    cudaMemcpyToSymbol(part_cycles, zeros, sizeof(zeros));
#endif
    int n_it = de_stage(N, d, K, max_iter, dlogz, seed, lx0[0], u.data(), l.data(), dead_u_host.data(),
                        dead_l_host.data(), lu.data(), ll.data(), evolve);
#ifdef GWSL_PROFILE
    unsigned long long cycles[8];
    cudaMemcpyFromSymbol(cycles, profile_cycles, sizeof(cycles));
    fprintf(stderr, "profile (cycles of warp 0s, summed): chart %llu set-up %llu edges %llu bins %llu moments %llu marginal %llu\n",
            cycles[0], cycles[1], cycles[2], cycles[3], cycles[4], cycles[5]);
    cudaMemcpyFromSymbol(cycles, stage_cycles, sizeof(unsigned long long) * 4);
    fprintf(stderr, "staged (group %d, first group): scalar %llu edges %llu solve %llu cycles in %llu rounds\n", group,
            cycles[0], cycles[1], cycles[2], cycles[3]);
    unsigned long long parts[16];
    cudaMemcpyFromSymbol(parts, part_cycles, sizeof(parts));
    fprintf(stderr, "parts (summed over the warps of the first group, per round): phase set-up %.0f, amplitude set-up %.0f, chart %.0f | edges %.0f, shift and response %.0f, bins %.0f, local sums %.0f | band solve %.0f, marginal %.0f, out %.0f, moves %.0f | responses %.0f\n",
            parts[0] / (double)cycles[3], parts[1] / (double)cycles[3], parts[2] / (double)cycles[3], parts[3] / (double)cycles[3], parts[4] / (double)cycles[3], parts[5] / (double)cycles[3], parts[6] / (double)cycles[3], parts[7] / (double)cycles[3], parts[8] / (double)cycles[3], parts[9] / (double)cycles[3], parts[10] / (double)cycles[3], parts[11] / (double)cycles[3]);
    fprintf(stderr, "stage: %d iterations, %.1f ms in the walkers' kernels, %.1f ms in all\n", n_it, kernel_ms,
            1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - host_start).count());
#endif
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    cudaMemcpyAsync(iterations->typed_data(), &n_it, sizeof(int), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(live_u->typed_data(), lu.data(), sizeof(float) * N * d, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(live_l->typed_data(), ll.data(), sizeof(float) * N, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dead_u->typed_data(), dead_u_host.data(), sizeof(float) * dead_u_host.size(),
                    cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dead_l->typed_data(), dead_l_host.data(), sizeof(float) * dead_l_host.size(),
                    cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    return ffi::Error::Success();
}



// ------------------------------------------------------------------------------------------------ the latent sampler
// The density of a batch of rows in the warp form (when the tables of the staged form cannot be made): a warp a row,
// rows past the count on the device leave at once
__global__ void warp_batch(Chart c, Tables t, const float* rows, const int* count, const int* index, int d,
                           float* memory, float* out) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.x * WARPS + threadIdx.x / 32;
    if (j >= *count) return;
    Workspace ws = workspace(t, memory + (size_t)j * workspace_size(t));
    float x[MAX_DIMENSIONS];
    for (int i = 0; i < d; i++) x[i] = rows[(size_t)j * d + i];
    const float value = warp_density(c, t, x, ws, lane);
    if (lane == 0) out[index[j]] = value;
}

// The sampler settings of a latent stage on the GPU, after the arguments of the call
#define GWSL_LATENT_SETTINGS                                                                                         \
    int32_t n_delete, int32_t n_candidates, int32_t n_modes, int32_t n_blocks, int32_t max_iter, int32_t mode_mask,  \
        int32_t adapt, float width, float rscale, float dlogz, float initial_blocks, float min_blocks, float target, \
        float smooth, float factor, std::string_view head, std::string_view block,                                   \
        ffi::ResultBuffer<ffi::S32> iterations, ffi::ResultBuffer<ffi::F32> live_u,                                  \
        ffi::ResultBuffer<ffi::F32> live_l, ffi::ResultBuffer<ffi::F32> dead_u, ffi::ResultBuffer<ffi::F32> dead_l
#define GWSL_LATENT_SETTING_NAMES                                                                                    \
    n_delete, n_candidates, n_modes, n_blocks, max_iter, mode_mask, adapt, width, rscale, dlogz, initial_blocks,     \
        min_blocks, target, smooth, factor, head, block, iterations, live_u, live_l, dead_u, dead_l

using BatchDensity = std::function<void(cudaStream_t, const float*, const int*, const int*, int, float*)>;

// One stage of the sampler of gwsl.latent on the GPU (latent_gpu.cuh): the whole loop in one graph. make(c, d,
// max_rows, take) gives the density of a batch of rows (empty if it could not take its memory)
template <class Make>
static ffi::Error latent_stage_with(cudaStream_t stream, ffi::ScratchAllocator& scratch, Floats u0, Floats l0,
                                    Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart, Floats mirrors,
                                    GWSL_LATENT_SETTINGS, Make make) {
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1], K = n_delete, S = n_candidates;
    std::vector<float> chart_host(CHART_SIZE), planes_f(mirrors.element_count());
    uint32_t words[2];
    if (chart.element_count() != CHART_SIZE) return ffi::Error::InvalidArgument("the chart has the wrong size");
    cudaMemcpyAsync(chart_host.data(), chart.typed_data(), sizeof(float) * CHART_SIZE, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(words, seed_words.typed_data(), sizeof(words), cudaMemcpyDeviceToHost, stream);
    if (!planes_f.empty())
        cudaMemcpyAsync(planes_f.data(), mirrors.typed_data(), sizeof(float) * planes_f.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    Chart c = chart_from(chart_host.data());
    if (d != c.n_dimensions || K < 1 || N - K < 2 || S < 1 || S > MAX_CANDIDATES || n_modes < 1 || n_modes > MAX_MODES
        || n_blocks < 1 || K > 4096 || N > 12288)
        return ffi::Error::InvalidArgument("bad sizes");
    std::vector<double> planes(planes_f.begin(), planes_f.end());
    LatentArgs a = {};
    a.N = N;
    a.K = K;
    a.S = S;
    a.d = d;
    a.n_modes = n_modes;
    a.n_mirrors = (int)planes.size() / 4;
    a.max_iter = max_iter;
    a.n_blocks = n_blocks;
    a.mode_mask = (uint32_t)mode_mask;
    a.width = width;
    a.radius = (double)rscale * sqrt(d + 2.0);
    a.dlogz = dlogz;
    a.min_blocks = min_blocks;
    a.target = target;
    a.smooth = smooth;
    a.factor = factor;
    a.seed = ((uint64_t)words[0] << 32) | words[1];
    a.live_u = live_u->typed_data();
    a.live_l = live_l->typed_data();
    a.dead_u = dead_u->typed_data();
    a.dead_l = dead_l->typed_data();
    const std::string schedule = latent_schedule(std::string(head), std::string(block), n_blocks, a.n_mirrors);
    if (schedule.find_first_not_of("MIG") != std::string::npos)
        return ffi::Error::InvalidArgument("the moves are M, I and G");
    const int n_slice = (int)std::count(schedule.begin(), schedule.end(), 'G');
    const int n_independence = (int)std::count(schedule.begin(), schedule.end(), 'I');
    auto take = [&](size_t bytes) -> void* {
        auto memory = scratch.Allocate(bytes, 16);
        return memory.has_value() ? *memory : nullptr;
    };
    double* planes_device = static_cast<double*>(take(sizeof(double) * (planes.size() + 4)));
    BatchDensity density = make(c, d, K * S, take);
    if (!planes_device || !density || !latent_memory(a, n_slice, n_independence, take))
        return ffi::Error::Internal("could not allocate the stage's memory");
    if (!planes.empty())
        cudaMemcpyAsync(planes_device, planes.data(), sizeof(double) * planes.size(), cudaMemcpyHostToDevice, stream);
    a.mirrors = planes_device;
#ifdef GWSL_PROFILE
    cudaEvent_t begin, end;
    cudaEventCreate(&begin);
    cudaEventCreate(&end);
    cudaEventRecord(begin, stream);
#endif
    if (!latent_stage_gpu(stream, a, c, std::string(head), std::string(block), adapt != 0, initial_blocks,
                          u0.typed_data(), l0.typed_data(), log_x0.typed_data(), iterations->typed_data(), density))
        return ffi::Error::Internal("could not run the stage's graph");
#ifdef GWSL_PROFILE
    cudaEventRecord(end, stream);
    cudaEventSynchronize(end);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, begin, end);
    fprintf(stderr, "latent stage: the graph of the iterations in %.1f ms\n", ms);
#endif
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

// The stage with the aligned density: by the staged form (staged_batch_density) or the warp form
static ffi::Error latent_stage_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats u0, Floats l0,
                                    Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart, Floats mirrors,
                                    Floats edges, Floats widths, Floats bins, Floats detectors, Floats basis,
                                    Floats variances, Floats qnm_ringdown, Floats qnm_damping, float f_ref, float df,
                                    float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                                    int32_t waveform, GWSL_LATENT_SETTINGS) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    StageTables stage;
    bool staged = false;
    ffi::Error error = device_tables(stream, scratch, t, &stage, &staged);
    if (error.failure()) return error;
    const int group = staged && !getenv("GWSL_WARP_STAGE") ? choose_group(stage, t.n_detectors) : -1;
    auto make = [&](const Chart& c, int d, int max_rows, auto take) -> BatchDensity {
        float* memory = group < 0 ? static_cast<float*>(take(sizeof(float) * (size_t)max_rows * workspace_size(t))) : nullptr;
        if (group < 0 && !memory) return {};
        return [=](cudaStream_t s, const float* rows, const int* count, const int* index, int n, float* out) {
            if (group >= 0) staged_batch_density(group, s, c, t, stage, rows, count, index, n, d, out);
            else warp_batch<<<(n + WARPS - 1) / WARPS, 32 * WARPS, 0, s>>>(c, t, rows, count, index, d, memory, out);
        };
    };
    return latent_stage_with(stream, scratch, u0, l0, log_x0, seed_words, chart, mirrors, GWSL_LATENT_SETTING_NAMES,
                             make);
}

// ---------------------------------------------------------------------------------------- the precessing handlers
#define GWSL_PRECESSING_ARGUMENTS                                                                                    \
    Words doubles, Floats floats, Floats qnm_ringdown, Floats qnm_damping, int32_t n_detectors, int32_t n_edges,  \
        int32_t n_nodes, int32_t n_phase, int32_t waveform, double f_ref, double gmst, double f_min, double delta_f, \
        double f_top, double tol, float df, float prune, float calibration_shift_max, float shift_max
#define GWSL_PRECESSING_TABLES                                                                                       \
    precessing_tables(doubles, floats, qnm_ringdown, qnm_damping, n_detectors, n_edges, n_nodes, n_phase, waveform,  \
                      f_ref, gmst, f_min, delta_f, f_top, tol, df, prune, calibration_shift_max, shift_max)

// The phasors of the phase grid and the powers of f of the edges on the device (in memory from take)
template <class Take>
static bool precessing_device_tables(cudaStream_t stream, PrecessingTables& t, Take take, AcctTables* at) {
    std::vector<double> f_edges(t.n_edges), powers((size_t)xphm::EDGE_POWERS * t.n_edges);
    std::vector<float> phasors((size_t)8 * t.n_phase);
    cudaMemcpyAsync(f_edges.data(), t.f_edges, sizeof(double) * t.n_edges, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int e = 0; e < t.n_edges; e++) xphm::edge_powers(f_edges[e], powers.data() + xphm::EDGE_POWERS * e);
    precessing_phasors(t.n_phase, phasors.data());
    std::vector<float> variances((size_t)2 * t.n_detectors * t.n_nodes), pre((size_t)2 * t.n_detectors * PRE);
    std::vector<double> weights((size_t)t.n_detectors * 5 * t.n_edges * 2);
    std::vector<float> weights32((size_t)t.n_detectors * t.n_edges * COPR_STRIDE * 2, 0.0f);
    cudaMemcpyAsync(weights.data(), t.weights, sizeof(double) * weights.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int d = 0; d < t.n_detectors; d++)         // a record of the five modes and a pad for each (detector, edge)
        for (int k = 0; k < 5; k++)
            for (int e = 0; e < t.n_edges; e++)
                for (int c = 0; c < 2; c++)
                    weights32[(((size_t)d * t.n_edges + e) * COPR_STRIDE + k) * 2 + c] =
                        (float)weights[(((size_t)d * 5 + k) * t.n_edges + e) * 2 + c];
    if (t.n_nodes > 0) {
        cudaMemcpyAsync(variances.data(), t.variances, sizeof(float) * variances.size(), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        precessing_pre(t, variances.data(), pre.data());
    }
    double* p = static_cast<double*>(take(sizeof(double) * powers.size()));
    float* q = static_cast<float*>(take(sizeof(float) * phasors.size()));
    float* v = static_cast<float*>(take(sizeof(float) * pre.size()));
    float* w32 = static_cast<float*>(take(sizeof(float) * weights32.size()));
    if (!p || !q || !v || !w32) return false;
    cudaMemcpyAsync(w32, weights32.data(), sizeof(float) * weights32.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(p, powers.data(), sizeof(double) * powers.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(q, phasors.data(), sizeof(float) * phasors.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(v, pre.data(), sizeof(float) * pre.size(), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);     // the host copies go out of scope
    t.powers = p;
    t.phasors = q;
    t.pre = v;
    t.weights32 = w32;
    // the constants of acct_kernel, where phi is the spline basis that its Chebyshev moments assume
    *at = AcctTables{};
    if (t.n_nodes > 1 && !getenv("GWSL_NO_ACCT")) {
        const size_t D = t.n_detectors, B = t.n_bins;
        std::vector<float> widths(B), a0(D * 5 * B * 2), a1(a0.size()), b0(D * 25 * B * 2), b1(b0.size()), b2(b0.size()),
            phi(D * B * N_PHI), range(D * t.n_nodes), k1((size_t)(t.n_nodes - 1) * N_PHI * t.n_nodes),
            kk((size_t)(t.n_nodes - 1) * N_PHI_PAIRS * (t.n_nodes * (t.n_nodes + 1) / 2));
        auto get = [&](std::vector<float>& h, const float* dev) {
            cudaMemcpyAsync(h.data(), dev, sizeof(float) * h.size(), cudaMemcpyDeviceToHost, stream);
        };
        get(widths, t.widths);
        get(a0, t.a0);
        get(a1, t.a1);
        get(b0, t.b0);
        get(b1, t.b1);
        get(b2, t.b2);
        get(phi, t.phi);
        get(range, t.range);
        get(k1, t.k1);
        get(kk, t.kk);
        cudaStreamSynchronize(stream);
        std::vector<float> constants;
        std::vector<int> order;
        int longest = 0;
        const double worst = acct_constants(t, widths.data(), a0.data(), a1.data(), b0.data(), b1.data(), b2.data(),
                                            phi.data(), range.data(), constants, order, &longest);
        if (worst < 1e-6) {
            std::vector<int2> k1_list, kq_list;
            std::vector<int> k1_n, kq_n;
            acct_lists(t, k1.data(), kk.data(), k1_list, k1_n, kq_list, kq_n);
            float4* c = static_cast<float4*>(take(sizeof(float) * constants.size()));
            int* o = static_cast<int*>(take(sizeof(int) * order.size()));
            int2* l1 = static_cast<int2*>(take(sizeof(int2) * k1_list.size()));
            int2* lq = static_cast<int2*>(take(sizeof(int2) * kq_list.size()));
            int* n1 = static_cast<int*>(take(sizeof(int) * k1_n.size()));
            int* nq = static_cast<int*>(take(sizeof(int) * kq_n.size()));
            if (!c || !o || !l1 || !lq || !n1 || !nq) return false;
            cudaMemcpyAsync(c, constants.data(), sizeof(float) * constants.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(o, order.data(), sizeof(int) * order.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(l1, k1_list.data(), sizeof(int2) * k1_list.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(lq, kq_list.data(), sizeof(int2) * kq_list.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(n1, k1_n.data(), sizeof(int) * k1_n.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(nq, kq_n.data(), sizeof(int) * kq_n.size(), cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);
            *at = AcctTables{c, o, longest, l1, n1, lq, nq};
        } else {
            fprintf(stderr, "precessing: phi is not the spline basis of acct_kernel (difference %g)\n", worst);
        }
    }
    return true;
}

// The density of a batch of rows of the precessing likelihood (precessing_gpu.cuh), with the memory of max_rows rows
template <class Take>
static BatchDensity precessing_density_of(cudaStream_t stream, const Chart& c, PrecessingTables t, int d, int max_rows,
                                          Take take, PrecessingRows* rows_out = nullptr) {
    AcctTables at;
    if (!precessing_device_tables(stream, t, take, &at)) return {};
    void* base = take(precessing_rows_bytes(t, max_rows));
    if (!base) return {};
    const PrecessingRows r = precessing_rows(t, max_rows, base);
    cudaMemsetAsync(r.tally, 0, 4 * sizeof(unsigned long long), stream);
    if (rows_out) *rows_out = r;
    const size_t acc_bytes = sizeof(float) * ((size_t)t.n_bins * N_HARMONICS + (size_t)(t.n_nodes > 0 ? t.n_nodes - 1 : 0) * N_MOMENTS);
    if (cudaFuncSetAttribute(precessing_acc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)acc_bytes) != cudaSuccess)
        return {};
    if (cudaFuncSetAttribute(precessing_solve, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SOLVE_SHARED)
        != cudaSuccess)
        return {};
    int device = 0, sms = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    const int item_blocks = (sms > 0 ? sms : 60) * ITEM_GRID;
    // the modes beside the solve on a side stream (GWSL_ONE_STREAM: on the front's)
    static PrecessingStreams streams;
    PrecessingStreams ps;
    if (!getenv("GWSL_ONE_STREAM")) {
        if (!streams.make()) return {};
        ps = streams;
    }
    return [=](cudaStream_t s, const float* rows, const int* count, const int* index, int n, float* out) {
        precessing_batch_density(s, ps, c, t, r, rows, count, index, n, d, out, item_blocks, at);
    };
}

__global__ void identity_rows(int n, int* count, int* index) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j == 0) *count = n;
    if (j < n) index[j] = j;
}

static ffi::Error precessing_density_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats points,
                                          Floats chart, GWSL_PRECESSING_ARGUMENTS,
                                          ffi::ResultBuffer<ffi::F32> log_density_out) {
    PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    if (chart.element_count() != CHART_SIZE) return ffi::Error::InvalidArgument("the chart has the wrong size");
    std::vector<float> chart_host(CHART_SIZE);
    cudaMemcpyAsync(chart_host.data(), chart.typed_data(), sizeof(float) * CHART_SIZE, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const Chart c = chart_from(chart_host.data());
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (d != c.n_dimensions || !c.precessing) return ffi::Error::InvalidArgument("the points do not fit the chart");
    if (n == 0) return ffi::Error::Success();
    auto take = [&](size_t bytes) -> void* {
        auto memory = scratch.Allocate(bytes, 16);
        return memory.has_value() ? *memory : nullptr;
    };
    int* rows = static_cast<int*>(take(sizeof(int) * (n + 1)));
    BatchDensity density = precessing_density_of(stream, c, t, d, n, take);
    if (!rows || !density) return ffi::Error::Internal("could not allocate the memory of the density");
    identity_rows<<<(n + 127) / 128, 128, 0, stream>>>(n, rows, rows + 1);
    density(stream, points.typed_data(), rows, rows + 1, n, log_density_out->typed_data());
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

static ffi::Error precessing_latent_stage_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats u0, Floats l0,
                                               Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart,
                                               Floats mirrors, GWSL_PRECESSING_ARGUMENTS, GWSL_LATENT_SETTINGS) {
    PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    PrecessingRows r = {};
    auto make = [&](const Chart& c, int d, int max_rows, auto take) -> BatchDensity {
        if (!c.precessing) return {};
        return precessing_density_of(stream, c, t, d, max_rows, take, &r);
    };
    error = latent_stage_with(stream, scratch, u0, l0, log_x0, seed_words, chart, mirrors, GWSL_LATENT_SETTING_NAMES,
                              make);
    if (r.tally && t.waveform == XPHM_SPINTAYLOR) {    // how often a solve filled the slots of a row
        unsigned long long tally[4] = {0, 0, 0, 0};
        cudaMemcpyAsync(tally, r.tally, sizeof(tally), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        if (tally[0]) fprintf(stderr, "precessing stage: %llu rows filled %d nodes and were solved again; %llu of them "
                              "found no place in the pool\n", tally[0], PRECESSING_CAPACITY, tally[1]);
        if (getenv("GWSL_TALLY"))
            fprintf(stderr, "precessing stage: %llu rows with a waveform, %llu of them with the MSA angles\n", tally[2],
                    tally[3]);
    }
    return error;
}

}  // namespace gwsl

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_likelihood_cuda, gwsl::likelihood_cuda,
                              GWSL_BIND_LIKELIHOOD(xla::ffi::Ffi::Bind()
                                                       .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                                       .Ctx<xla::ffi::ScratchAllocator>()));

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_de_stage_cuda, gwsl::de_stage_cuda,
                              xla::ffi::Ffi::Bind()
                                  .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<xla::ffi::ScratchAllocator>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<xla::ffi::Buffer<xla::ffi::U32>>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Attr<float>("f_ref")
                                  .Attr<float>("df")
                                  .Attr<float>("gmst")
                                  .Attr<float>("inv_scale")
                                  .Attr<float>("shift_max")
                                  .Attr<float>("calibration_shift_max")
                                  .Attr<int32_t>("waveform")
                                  .Attr<int32_t>("n_delete")
                                  .Attr<int32_t>("n_steps")
                                  .Attr<int32_t>("max_iter")
                                  .Attr<float>("dlogz")
                                  .Ret<xla::ffi::Buffer<xla::ffi::S32>>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_density_cuda, gwsl::density_cuda,
                              xla::ffi::Ffi::Bind()
                                  .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<xla::ffi::ScratchAllocator>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Attr<float>("f_ref")
                                  .Attr<float>("df")
                                  .Attr<float>("gmst")
                                  .Attr<float>("inv_scale")
                                  .Attr<float>("shift_max")
                                  .Attr<float>("calibration_shift_max")
                                  .Attr<int32_t>("waveform")
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_latent_stage_cuda, gwsl::latent_stage_cuda,
                              xla::ffi::Ffi::Bind()
                                  .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<xla::ffi::ScratchAllocator>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<xla::ffi::Buffer<xla::ffi::U32>>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Attr<float>("f_ref")
                                  .Attr<float>("df")
                                  .Attr<float>("gmst")
                                  .Attr<float>("inv_scale")
                                  .Attr<float>("shift_max")
                                  .Attr<float>("calibration_shift_max")
                                  .Attr<int32_t>("waveform")
                                  .Attr<int32_t>("n_delete")
                                  .Attr<int32_t>("n_candidates")
                                  .Attr<int32_t>("n_modes")
                                  .Attr<int32_t>("n_blocks")
                                  .Attr<int32_t>("max_iter")
                                  .Attr<int32_t>("mode_mask")
                                  .Attr<int32_t>("adapt")
                                  .Attr<float>("width")
                                  .Attr<float>("rscale")
                                  .Attr<float>("dlogz")
                                  .Attr<float>("initial_blocks")
                                  .Attr<float>("min_blocks")
                                  .Attr<float>("target")
                                  .Attr<float>("smooth")
                                  .Attr<float>("factor")
                                  .Attr<std::string_view>("head")
                                  .Attr<std::string_view>("block")
                                  .Ret<xla::ffi::Buffer<xla::ffi::S32>>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_precessing_density_cuda, gwsl::precessing_density_cuda,
                              GWSL_BIND_PRECESSING(xla::ffi::Ffi::Bind()
                                                       .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                                       .Ctx<xla::ffi::ScratchAllocator>()
                                                       .Arg<gwsl::Floats>()     // points
                                                       .Arg<gwsl::Floats>())    // chart
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_precessing_latent_stage_cuda, gwsl::precessing_latent_stage_cuda,
                              GWSL_BIND_PRECESSING(xla::ffi::Ffi::Bind()
                                                       .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                                       .Ctx<xla::ffi::ScratchAllocator>()
                                                       .Arg<gwsl::Floats>()                       // u0
                                                       .Arg<gwsl::Floats>()                       // l0
                                                       .Arg<gwsl::Floats>()                       // log_x0
                                                       .Arg<xla::ffi::Buffer<xla::ffi::U32>>()    // the seed
                                                       .Arg<gwsl::Floats>()                       // chart
                                                       .Arg<gwsl::Floats>())                      // mirrors
                                  .Attr<int32_t>("n_delete")
                                  .Attr<int32_t>("n_candidates")
                                  .Attr<int32_t>("n_modes")
                                  .Attr<int32_t>("n_blocks")
                                  .Attr<int32_t>("max_iter")
                                  .Attr<int32_t>("mode_mask")
                                  .Attr<int32_t>("adapt")
                                  .Attr<float>("width")
                                  .Attr<float>("rscale")
                                  .Attr<float>("dlogz")
                                  .Attr<float>("initial_blocks")
                                  .Attr<float>("min_blocks")
                                  .Attr<float>("target")
                                  .Attr<float>("smooth")
                                  .Attr<float>("factor")
                                  .Attr<std::string_view>("head")
                                  .Attr<std::string_view>("block")
                                  .Ret<xla::ffi::Buffer<xla::ffi::S32>>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>());
