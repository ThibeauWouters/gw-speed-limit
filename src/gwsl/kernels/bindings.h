// The interface between XLA and the likelihood: the arguments, attributes and results of the custom call, shared by
// the CPU and GPU handlers.
#pragma once

#include "likelihood.h"
#include "xla/ffi/api/ffi.h"

namespace gwsl {

namespace ffi = xla::ffi;
using Floats = ffi::Buffer<ffi::F32>;

// The tables of the likelihood from the arguments of the call (see gwsl.kernels for their shapes)
inline Tables tables(const Floats& edges, const Floats& widths, const Floats& bins, const Floats& detectors,
                     const Floats& basis, const Floats& variances, const Floats& qnm_ringdown,
                     const Floats& qnm_damping, float f_ref, float df, float gmst, float inv_scale, float shift_max,
                     float calibration_shift_max, int32_t waveform) {
    Tables t;
    t.waveform = waveform;
    t.edges = edges.typed_data();
    t.widths = widths.typed_data();
    t.bins = bins.typed_data();
    t.detectors = detectors.typed_data();
    t.basis = basis.typed_data();
    t.variances = variances.typed_data();
    t.qnm = QNMTables{qnm_ringdown.typed_data(), qnm_damping.typed_data(), (int)qnm_ringdown.element_count()};
    t.n_edges = (int)edges.dimensions()[0];
    t.n_bins = (int)widths.dimensions()[0];
    t.n_detectors = (int)detectors.dimensions()[0];
    t.n_nodes = (int)basis.dimensions()[2];
    t.f_ref = f_ref;
    t.df = df;
    t.gmst = gmst;
    t.inv_scale = inv_scale;
    t.shift_max = shift_max;
    t.calibration_shift_max = calibration_shift_max;
    t.n_active = t.n_edges;           // until finish_tables (on the host) or the device's own preparation
    t.powers = nullptr;
    t.log_variance_sum = 0.0f;
    return t;
}

inline ffi::Error check(const Tables& t, const Floats& params) {
    if (params.dimensions().size() != 2 || params.dimensions()[1] != N_PARAMETERS)
        return ffi::Error::InvalidArgument("the parameters must be of shape (n, 12)");
    if (t.waveform != IMRPHENOMD && t.waveform != IMRPHENOMD_NRTIDALV2)
        return ffi::Error::InvalidArgument("unknown waveform");
    if (t.n_detectors > MAX_DETECTORS) return ffi::Error::InvalidArgument("too many detectors");
    if (t.n_nodes > MAX_NODES) return ffi::Error::InvalidArgument("too many calibration nodes");
    if (t.n_edges != t.n_bins + 1) return ffi::Error::InvalidArgument("n_edges must be n_bins + 1");
    return ffi::Error::Success();
}

// The arguments, attributes and results of the call, after the context of the handler
#define GWSL_BIND_LIKELIHOOD(binding)                                                                                \
    binding.Arg<gwsl::Floats>()      /* params */                                                                    \
        .Arg<gwsl::Floats>()         /* edges */                                                                     \
        .Arg<gwsl::Floats>()         /* widths */                                                                    \
        .Arg<gwsl::Floats>()         /* bins */                                                                      \
        .Arg<gwsl::Floats>()         /* detectors */                                                                 \
        .Arg<gwsl::Floats>()         /* basis */                                                                     \
        .Arg<gwsl::Floats>()         /* variances */                                                                 \
        .Arg<gwsl::Floats>()         /* qnm_ringdown */                                                              \
        .Arg<gwsl::Floats>()         /* qnm_damping */                                                               \
        .Attr<float>("f_ref")                                                                                        \
        .Attr<float>("df")                                                                                           \
        .Attr<float>("gmst")                                                                                         \
        .Attr<float>("inv_scale")                                                                                    \
        .Attr<float>("shift_max")                                                                                    \
        .Attr<float>("calibration_shift_max")                                                                        \
        .Attr<int32_t>("waveform")                                                                                   \
        .Ret<gwsl::Floats>()         /* log_likelihood */                                                            \
        .Ret<gwsl::Floats>()         /* shift */

}  // namespace gwsl
