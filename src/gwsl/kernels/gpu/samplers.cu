// The stages of the samplers as XLA custom calls on the GPU: the DE stage of the aligned-spin likelihood (de_gpu.cuh),
// and the latent stage (latent_gpu.cuh) of the aligned-spin and the precessing likelihoods, each a whole stage in one
// call.
#include <algorithm>
#include <chrono>
#include <string>

#include "gpu/common.cuh"
#include "samplers/de_gpu.cuh"
#include "samplers/latent_gpu.cuh"

namespace gwsl {

// ------------------------------------------------------------------------------------------------ the DE stage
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
    if (group == GROUP_TREE) return walker_node<TreeGroup, 5, 3, 15>(s, K, args);
    if (group == GROUP_SINGLE) return walker_node<SingleGroup, 5, 1, 5>(s, K, args);
    return walker_node<SmallGroup, 3, 1, 3>(s, K, args);
}

static void walkers(int group, cudaStream_t stream, const Chart& c, const Tables& t, const StageTables& s,
                    const WalkerArgs& a) {
    if (group == GROUP_TREE) launch_walkers<TreeGroup, 5, 3, 15>(stream, c, t, s, a);
    else if (group == GROUP_SINGLE) launch_walkers<SingleGroup, 5, 1, 5>(stream, c, t, s, a);
    else launch_walkers<SmallGroup, 3, 1, 3>(stream, c, t, s, a);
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
    const int group = staged ? choose_group(stage, t.n_detectors) : -1;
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
    if (group >= 0 && K <= BOOK_THREADS && sizeof(float) * N <= 48 * 1024) {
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
    const int group = staged ? choose_group(stage, t.n_detectors) : -1;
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

static ffi::Error precessing_latent_stage_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats u0, Floats l0,
                                               Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart,
                                               Floats mirrors, GWSL_PRECESSING_ARGUMENTS, GWSL_LATENT_SETTINGS) {
    PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    unsigned long long* tally = nullptr;
    auto make = [&](const Chart& c, int d, int max_rows, auto take) -> BatchDensity {
        if (!c.precessing) return {};
        return precessing_stage_density(stream, c, t, d, max_rows, take, &tally);
    };
    error = latent_stage_with(stream, scratch, u0, l0, log_x0, seed_words, chart, mirrors, GWSL_LATENT_SETTING_NAMES,
                              make);
    if (tally && t.waveform == XPHM_SPINTAYLOR) report_resolves(stream, tally);
    return error;
}

}  // namespace gwsl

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
