// The binned likelihood as an XLA custom call on the GPU: one warp of 32 threads for each point, which share the
// items of each step of aligned.h (the edges, the bins, the moments), with the sums over them reduced across the
// warp; the last step, the marginalisation, runs on the first thread of the warp. The workspace of the points is
// scratch memory from XLA. The density runs in the staged form of aligned_gpu.cuh.
#include "gpu/common.cuh"

namespace gwsl {

// W: the waveform (tables.h), NRTidalWaveform or NSBHWaveform
template <class W>
__global__ void likelihood_kernel(Tables t, const float* params, int n, float* memory, float* out, float* out_shift) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.x * WARPS + threadIdx.x / 32;
    if (j >= n) return;                                   // the whole warp leaves together
    const float* p = params + N_PARAMETERS * j;
    Workspace ws = workspace(t, memory + (size_t)j * workspace_size(t));
    W w;
    setup_waveform(t, p, w);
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
    auto kernel = t.waveform == IMRPHENOMNSBH ? likelihood_kernel<NSBHWaveform> : likelihood_kernel<NRTidalWaveform>;
    kernel<<<(n + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(
        t, params.typed_data(), n, static_cast<float*>(*memory), log_likelihood->typed_data(), shift->typed_data());
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

template <class G, int NW, int C>
static void launch_density(cudaStream_t stream, const Chart& c, const Tables& t, const StageTables& s, const float* u,
                           int n, int d, float* out) {
    const size_t bytes = group_bytes<G>(s);
    auto kernel = s.window ? staged_density<NW, C, true>
                           : s.epl == 2 ? staged_density<NW, C, false, 2> : staged_density<NW, C, false>;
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
                               Floats variances, Floats qnm_ringdown, Floats qnm_damping, Floats scalars,
                               float shift_max, float calibration_shift_max, int32_t waveform,
                               ffi::ResultBuffer<ffi::F32> out) {
    float v[4];                                     // 1 / the scale of the fiducial, f_ref, df and gmst
    host_floats(stream, scalars, v, 4);
    const float inv_scale = v[0], f_ref = v[1], df = v[2], gmst = v[3];
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    StageTables stage;
    bool staged = false;
    ffi::Error error = device_tables(stream, scratch, t, &stage, &staged);
    if (error.failure()) return error;
    const int group = staged ? choose_group(stage, t.n_detectors) : -1;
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

}  // namespace gwsl

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_likelihood_cuda, gwsl::likelihood_cuda,
                              GWSL_BIND_LIKELIHOOD(xla::ffi::Ffi::Bind()
                                                       .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                                       .Ctx<xla::ffi::ScratchAllocator>()));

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
                                  .Arg<gwsl::Floats>()  // (4,): 1 / the scale of the fiducial, f_ref, df, gmst
                                  .Attr<float>("shift_max")
                                  .Attr<float>("calibration_shift_max")
                                  .Attr<int32_t>("waveform")
                                  .Ret<gwsl::Floats>());
