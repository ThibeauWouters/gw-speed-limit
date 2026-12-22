// The binned likelihood as an XLA custom call on the GPU: one warp of 32 threads for each point, which share the
// items of each step of aligned.h (the edges, the bins, the moments), with the sums over them reduced across the
// warp; the last step, the marginalisation, runs on the first thread of the warp. The workspace of the points is
// scratch memory from XLA. The density runs in the staged form of aligned_gpu.cuh.
#include "gpu/common.cuh"
#include "likelihood/aligned_cpu.h"

namespace gwsl {

// W: the waveform (tables.h), NRTidalWaveform, NSBHWaveform or XasWaveform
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
    auto kernel = t.waveform == IMRPHENOMNSBH ? likelihood_kernel<NSBHWaveform>
                : t.waveform == IMRPHENOMXAS_NRTIDALV3 ? likelihood_kernel<XasWaveform> : likelihood_kernel<NRTidalWaveform>;
    kernel<<<(n + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(
        t, params.typed_data(), n, static_cast<float*>(*memory), log_likelihood->typed_data(), shift->typed_data());
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

// The same likelihood in the fast form, for samplers that make their own points: the waveform from the
// powers of the edges, the active edges alone, and one sine and cosine an edge and detector: the ratio at the upper edge
// of a bin comes from the next thread, by a shuffle. Without calibration the sums stay in registers. t.powers,
// t.n_active and the inverse variances are made once by the caller.
template <class W, bool CALIBRATED>
__global__ void fast_likelihood_kernel(Tables t, const float* params, int n, float* memory, float* out, float* out_shift) {
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.x * WARPS + threadIdx.x / 32;
    if (j >= n) return;
    const float* p = params + N_PARAMETERS * j;
    Workspace ws = workspace(t, memory + (size_t)j * workspace_size(t));
    float sum = 0.0f;
    {
        W w;
        setup_waveform(t, p, w);
        const MassPowers m = waveform_powers(w);
        for (int e = lane; e < t.n_active; e += 32) {
            float amplitude, phase;
            waveform_fast(w, m, t.powers + N_POWERS * e, &amplitude, &phase);
            const float dphi = phase - t.edges[4 * e + 2];
            ws.edges[2 * e] = amplitude * t.inv_scale * t.edges[4 * e + 1];
            ws.edges[2 * e + 1] = dphi;
            sum += t.edges[4 * e + 3] * dphi;
        }
    }
    const float shift = linear_free_shift(t, warp_sum(sum));
    __syncwarp();
    const Extrinsic x = extrinsic(t, p, shift);
    const int nb = t.n_active - 1, next = (lane + 1) % 32;
    float z_re = 0.0f, z_im = 0.0f, h = 0.0f;
    for (int d = 0; d < t.n_detectors; d++) {
        const float dt = (x.t_c + x.response[d].delay) - t.detectors[13 * d + 12];
        const float f_re = x.response[d].f_plus * x.plus * x.inv_distance;
        const float f_im = -x.response[d].f_cross * x.cos_iota * x.inv_distance;
        const float f2 = f_re * f_re + f_im * f_im;
        const float* y = t.bins + 7 * d * t.n_bins;
        auto ratio = [&](int e, float* re, float* im) {
            if (e >= t.n_active) {
                *re = *im = 0.0f;
                return;
            }
            float s, c;
            sin_cos(ws.edges[2 * e + 1] - (2.0f * PI) * t.edges[4 * e] * dt, &s, &c);
            *re = ws.edges[2 * e] * c;
            *im = ws.edges[2 * e] * s;
        };
        float re, im;
        ratio(lane, &re, &im);
        for (int first = 0; first < nb; first += 32) {      // the whole warp in every round, for the shuffles
            const int b = first + lane;
            float re_next, im_next;
            ratio(b + 32, &re_next, &im_next);
            // thread 31 needs the edge of thread 0 of the next round
            const float up_re = __shfl_sync(0xffffffffu, lane == 0 ? re_next : re, next);
            const float up_im = __shfl_sync(0xffffffffu, lane == 0 ? im_next : im, next);
            if (b < nb) {
                float terms[3];
                bin_terms(y + 7 * b, t.powers[N_POWERS * b + POW_INV_WIDTH], re, im, up_re, up_im, f_re, f_im, f2, terms);
                if (CALIBRATED) {
                    float* o = ws.bins + 3 * (d * t.n_bins + b);
                    o[0] = terms[0];
                    o[1] = terms[1];
                    o[2] = terms[2];
                } else {
                    z_re += terms[0];
                    z_im += terms[1];
                    h += terms[2];
                }
            }
            re = re_next;
            im = im_next;
        }
    }
    float value;
    if (CALIBRATED) {
        __syncwarp();
        for (int m = lane; m < n_moments(t); m += 32) ws.moments[m] = moment(t, ws.bins, m);
        __syncwarp();
        value = warp_marginalise(t, ws.moments, lane);
    } else {
        const float moments[3] = {warp_sum(z_re), warp_sum(z_im), warp_sum(h)};
        value = log_i0(sqrtf(moments[0] * moments[0] + moments[1] * moments[1])) - 0.5f * moments[2];
    }
    if (lane == 0) {
        out[j] = value;
        out_shift[j] = shift;
    }
}

template <class W>
static void launch_fast(cudaStream_t stream, const Tables& t, const float* params, int n, float* memory, float* out,
                        float* out_shift) {
    auto kernel = t.n_nodes > 0 ? fast_likelihood_kernel<W, true> : fast_likelihood_kernel<W, false>;
    kernel<<<(n + WARPS - 1) / WARPS, 32 * WARPS, 0, stream>>>(t, params, n, memory, out, out_shift);
}

static ffi::Error fast_likelihood_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats params, Floats edges,
                                       Floats widths, Floats bins, Floats detectors, Floats basis, Floats variances,
                                       Floats qnm_ringdown, Floats qnm_damping, Floats powers, float f_ref, float df,
                                       float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                                       int32_t waveform, int32_t n_active, ffi::Span<const float> variance_values,
                                       ffi::ResultBuffer<ffi::F32> log_likelihood, ffi::ResultBuffer<ffi::F32> shift) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    ffi::Error error = check(t, params);
    if (error.failure()) return error;
    t.n_active = n_active;
    t.powers = powers.typed_data();
    if (t.n_nodes > 0) finish_variances(t, variance_values.begin());
    const int n = (int)params.dimensions()[0];
    if (n == 0) return ffi::Error::Success();
    auto memory = scratch.Allocate(sizeof(float) * (size_t)n * workspace_size(t), sizeof(float));
    if (!memory.has_value()) return ffi::Error::Internal("could not allocate the workspace");
    auto launch = t.waveform == IMRPHENOMNSBH ? launch_fast<NSBHWaveform>
                : t.waveform == IMRPHENOMXAS_NRTIDALV3 ? launch_fast<XasWaveform> : launch_fast<NRTidalWaveform>;
    launch(stream, t, params.typed_data(), n, static_cast<float*>(*memory), log_likelihood->typed_data(), shift->typed_data());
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

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_fast_likelihood_cuda, gwsl::fast_likelihood_cuda,
                              xla::ffi::Ffi::Bind()
                                  .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                  .Ctx<xla::ffi::ScratchAllocator>()
                                  .Arg<gwsl::Floats>()  // params
                                  .Arg<gwsl::Floats>()  // edges
                                  .Arg<gwsl::Floats>()  // widths
                                  .Arg<gwsl::Floats>()  // bins
                                  .Arg<gwsl::Floats>()  // detectors
                                  .Arg<gwsl::Floats>()  // basis
                                  .Arg<gwsl::Floats>()  // variances
                                  .Arg<gwsl::Floats>()  // qnm_ringdown
                                  .Arg<gwsl::Floats>()  // qnm_damping
                                  .Arg<gwsl::Floats>()  // powers
                                  .Attr<float>("f_ref")
                                  .Attr<float>("df")
                                  .Attr<float>("gmst")
                                  .Attr<float>("inv_scale")
                                  .Attr<float>("shift_max")
                                  .Attr<float>("calibration_shift_max")
                                  .Attr<int32_t>("waveform")
                                  .Attr<int32_t>("n_active")
                                  .Attr<xla::ffi::Span<const float>>("variance_values")
                                  .Ret<gwsl::Floats>()   // log_likelihood
                                  .Ret<gwsl::Floats>());  // shift
