// The binned likelihood as an XLA custom call on the GPU: one warp of 32 threads for each point, which share the
// items of each step of likelihood.h (the edges, the bins, the moments), with the sums over them reduced across the
// warp; the last step, the marginalisation, runs on the first thread of the warp. The workspace of the points is
// scratch memory from XLA.
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "bindings.h"
#include "density.h"
#include "latent.h"
#include "stage.h"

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
// device (in memory from XLA's scratch)
static ffi::Error device_tables(cudaStream_t stream, ffi::ScratchAllocator& scratch, Tables& t) {
    std::vector<float> edges(4 * t.n_edges), widths(t.n_bins), variances(2 * t.n_detectors * t.n_nodes);
    cudaMemcpyAsync(edges.data(), t.edges, sizeof(float) * edges.size(), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(widths.data(), t.widths, sizeof(float) * widths.size(), cudaMemcpyDeviceToHost, stream);
    if (!variances.empty())
        cudaMemcpyAsync(variances.data(), t.variances, sizeof(float) * variances.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    Tables host = t;
    host.edges = edges.data();
    host.widths = widths.data();
    host.variances = variances.data();
    finish_tables(host);
    std::vector<float> powers((size_t)t.n_edges * N_POWERS);
    fill_powers(host, powers.data());
    auto device_powers = scratch.Allocate(sizeof(float) * powers.size(), sizeof(float));
    if (!device_powers.has_value()) return ffi::Error::Internal("could not allocate the powers");
    cudaMemcpyAsync(*device_powers, powers.data(), sizeof(float) * powers.size(), cudaMemcpyHostToDevice, stream);
    host.edges = t.edges;
    host.widths = t.widths;
    host.variances = t.variances;
    host.powers = static_cast<float*>(*device_powers);
    t = host;
    return ffi::Error::Success();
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
    ffi::Error error = device_tables(stream, scratch, t);
    if (error.failure()) return error;
    std::vector<float> chart_host(CHART_SIZE);
    cudaMemcpyAsync(chart_host.data(), chart.typed_data(), sizeof(float) * CHART_SIZE, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    Chart c = chart_from(chart_host.data());
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (n == 0) return ffi::Error::Success();
    auto memory = scratch.Allocate(sizeof(float) * (size_t)n * workspace_size(t), sizeof(float));
    if (!memory.has_value()) return ffi::Error::Internal("could not allocate the workspace");
    density_kernel<<<(n + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(c, t, points.typed_data(), n, d,
                                                                      static_cast<float*>(*memory), out->typed_data());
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
    ffi::Error error = device_tables(stream, scratch, t);
    if (error.failure()) return error;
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
    std::vector<float> dead_u_host((size_t)max_iter * K * d), dead_l_host((size_t)max_iter * K), lu(N * d), ll(N);
    auto evolve = [&](const Iteration& it, float* u_new, float* l_new) {
        cudaMemcpyAsync(*starts, it.starts, sizeof(float) * H * d, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(*start_l, it.start_l, sizeof(float) * H, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(*donors, it.donors, sizeof(float) * H * d, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(*start, it.start, sizeof(int) * K, cudaMemcpyHostToDevice, stream);
        evolve_kernel<<<(K + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(
            c, t, K, d, n_steps, it.n_pairs, it.lstar, seed, it.index, static_cast<float*>(*starts),
            static_cast<float*>(*start_l), static_cast<float*>(*donors), static_cast<int*>(*start),
            static_cast<float*>(*memory), static_cast<float*>(*out_u), static_cast<float*>(*out_l));
        cudaMemcpyAsync(u_new, *out_u, sizeof(float) * K * d, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(l_new, *out_l, sizeof(float) * K, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    };
#ifdef GWSL_PROFILE
    unsigned long long zero[8] = {0};
    cudaMemcpyToSymbol(profile_cycles, zero, sizeof(zero));
#endif
    int n_it = de_stage(N, d, K, max_iter, dlogz, seed, lx0[0], u.data(), l.data(), dead_u_host.data(),
                        dead_l_host.data(), lu.data(), ll.data(), evolve);
#ifdef GWSL_PROFILE
    unsigned long long cycles[8];
    cudaMemcpyFromSymbol(cycles, profile_cycles, sizeof(cycles));
    fprintf(stderr, "profile (cycles of warp 0s, summed): chart %llu set-up %llu edges %llu bins %llu moments %llu marginal %llu\n",
            cycles[0], cycles[1], cycles[2], cycles[3], cycles[4], cycles[5]);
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


// One stage of the sampler of gwsl.latent (latent.h): the bookkeeping and the proposals on the host, and the
// candidates of each move, for all walkers at once, on the GPU (a warp each)
static ffi::Error latent_stage_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats u0, Floats l0,
                                    Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart, Floats mirrors,
                                    Floats edges, Floats widths, Floats bins, Floats detectors, Floats basis,
                                    Floats variances, Floats qnm_ringdown, Floats qnm_damping, float f_ref, float df,
                                    float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                                    int32_t waveform, int32_t n_delete, int32_t n_candidates, int32_t n_modes,
                                    int32_t n_blocks, int32_t max_iter, int32_t mode_mask, int32_t adapt, float width,
                                    float rscale, float dlogz, float initial_blocks, float min_blocks, float target,
                                    float smooth, float factor, std::string_view head, std::string_view block,
                                    ffi::ResultBuffer<ffi::S32> iterations, ffi::ResultBuffer<ffi::F32> live_u,
                                    ffi::ResultBuffer<ffi::F32> live_l, ffi::ResultBuffer<ffi::F32> dead_u,
                                    ffi::ResultBuffer<ffi::F32> dead_l) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    ffi::Error error = device_tables(stream, scratch, t);
    if (error.failure()) return error;
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1], K = n_delete, S = n_candidates;
    std::vector<float> chart_host(CHART_SIZE), u(N * d), l(N), lx0(1), planes_f(mirrors.element_count());
    uint32_t words[2];
    cudaMemcpyAsync(chart_host.data(), chart.typed_data(), sizeof(float) * CHART_SIZE, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(u.data(), u0.typed_data(), sizeof(float) * N * d, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(l.data(), l0.typed_data(), sizeof(float) * N, cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(lx0.data(), log_x0.typed_data(), sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(words, seed_words.typed_data(), sizeof(words), cudaMemcpyDeviceToHost, stream);
    if (!planes_f.empty())
        cudaMemcpyAsync(planes_f.data(), mirrors.typed_data(), sizeof(float) * planes_f.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    Chart c = chart_from(chart_host.data());
    if (d != c.n_dimensions) return ffi::Error::InvalidArgument("bad sizes");
    const uint64_t seed = ((uint64_t)words[0] << 32) | words[1];
    LatentSettings s{N, n_delete, n_candidates, n_modes, max_iter, std::string(head), std::string(block), n_blocks,
                     width, rscale, dlogz, (uint32_t)mode_mask, adapt != 0, initial_blocks, min_blocks, target, smooth,
                     factor};
    std::vector<double> planes(planes_f.begin(), planes_f.end());
    auto take = [&](size_t n) { return scratch.Allocate(sizeof(float) * n, sizeof(float)); };
    auto points = take((size_t)K * S * d), values = take((size_t)K * S), memory = take((size_t)K * S * workspace_size(t));
    if (!points || !values || !memory) return ffi::Error::Internal("could not allocate the stage's memory");
    auto evaluate = [&](const float* candidates, int K_, int S_, char* valid, float* out, int n, float, bool) {
        // all candidates of the first n of each walker; those not valid are set to -inf after
        const int rows = K_ * S_;
        cudaMemcpyAsync(*points, candidates, sizeof(float) * rows * d, cudaMemcpyHostToDevice, stream);
        density_kernel<<<(rows + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(
            c, t, static_cast<float*>(*points), rows, d, static_cast<float*>(*memory), static_cast<float*>(*values));
        cudaMemcpyAsync(out, *values, sizeof(float) * rows, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        for (int i = 0; i < rows; i++)
            if (i % S_ >= n || !valid[i]) {
                out[i] = -INFINITY;
                valid[i] = 0;
            }
    };
    std::vector<float> dead_u_host((size_t)max_iter * K * d), dead_l_host((size_t)max_iter * K), lu(N * d), ll(N);
    int n_it = latent_stage(s, c, planes, d, seed, lx0[0], u.data(), l.data(), dead_u_host.data(), dead_l_host.data(),
                            lu.data(), ll.data(), evaluate);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    cudaMemcpyAsync(iterations->typed_data(), &n_it, sizeof(int), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(live_u->typed_data(), lu.data(), sizeof(float) * N * d, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(live_l->typed_data(), ll.data(), sizeof(float) * N, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dead_u->typed_data(), dead_u_host.data(), sizeof(float) * dead_u_host.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dead_l->typed_data(), dead_l_host.data(), sizeof(float) * dead_l_host.size(), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    return ffi::Error::Success();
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
