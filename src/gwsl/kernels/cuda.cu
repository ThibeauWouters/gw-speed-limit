// The binned likelihood as an XLA custom call on the GPU: one warp of 32 threads for each point, which share the
// items of each step of likelihood.h (the edges, the bins, the moments), with the sums over them reduced across the
// warp; the last step, the marginalisation, runs on the first thread of the warp. The workspace of the points is
// scratch memory from XLA.
#include <cuda_runtime.h>

#include "bindings.h"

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

}  // namespace gwsl

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_likelihood_cuda, gwsl::likelihood_cuda,
                              GWSL_BIND_LIKELIHOOD(xla::ffi::Ffi::Bind()
                                                       .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                                       .Ctx<xla::ffi::ScratchAllocator>()));
