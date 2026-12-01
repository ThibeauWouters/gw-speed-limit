// The binned likelihood as an XLA custom call on the CPU: the points are spread over threads with OpenMP, and each
// runs the four steps of likelihood.h in turn.
#include <vector>

#include "bindings.h"

namespace gwsl {

static ffi::Error likelihood_cpu(Floats params, Floats edges, Floats widths, Floats bins, Floats detectors,
                                 Floats basis, Floats variances, Floats qnm_ringdown, Floats qnm_damping, float f_ref,
                                 float df, float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                                 int32_t waveform, ffi::ResultBuffer<ffi::F32> log_likelihood,
                                 ffi::ResultBuffer<ffi::F32> shift) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    ffi::Error error = check(t, params);
    if (error.failure()) return error;
    const int n = (int)params.dimensions()[0];
    const float* p = params.typed_data();
    float* out = log_likelihood->typed_data();
    float* out_shift = shift->typed_data();
#pragma omp parallel
    {
        std::vector<float> memory(workspace_size(t));
        Workspace ws = workspace(t, memory.data());
#pragma omp for schedule(static)
        for (int j = 0; j < n; j++) {
            const float* pj = p + N_PARAMETERS * j;
            Waveform w = setup_waveform(t, pj);
            float sum = 0.0f;
            for (int e = 0; e < t.n_edges; e++) sum += edge(t, w, e, ws.edges + 2 * e);
            float s = linear_free_shift(t, sum);
            Extrinsic x = extrinsic(t, pj, s);
            for (int i = 0; i < t.n_detectors * t.n_bins; i++) bin(t, x, ws.edges, i, ws.bins + 3 * i);
            for (int m = 0; m < n_moments(t); m++) ws.moments[m] = moment(t, ws.bins, m);
            out[j] = marginalise(t, ws.moments);
            out_shift[j] = s;
        }
    }
    return ffi::Error::Success();
}

}  // namespace gwsl

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_likelihood_cpu, gwsl::likelihood_cpu, GWSL_BIND_LIKELIHOOD(xla::ffi::Ffi::Bind()));
