// The interface between XLA and the likelihood: the arguments, attributes and results of the custom call, shared by
// the CPU and GPU handlers.
#pragma once

#include "likelihood/precessing.h"
#include "xla/ffi/api/ffi.h"

namespace gwsl {

namespace ffi = xla::ffi;
using Floats = ffi::Buffer<ffi::F32>;
using Words = ffi::Buffer<ffi::U32>;      // doubles passed as their bits, two words each, so that
                                          // they keep their precision where JAX runs with 32-bit types
using Doubles = ffi::Buffer<ffi::F64>;    // the physical parameters of the precessing likelihood, from a density
                                          // traced with JAX's 64-bit types on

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

// The tables of the precessing likelihood from the arguments of the call: doubles (as words) holds f_edges (n_edges), the
// geometry (n_detectors, 13) and the weights of the edges (n_detectors, 5, n_edges, 2); floats holds the widths of the
// bins, A0, A1 (n_detectors, 5, n_bins, 2), B0, B1, B2 (n_detectors, 5, 5, n_bins, 2), the tables of the calibration
// spline (phi, range, K1, KK; see PrecessingTables) and its variances (n_detectors, 2 n_nodes), and the edges, fiducial
// phase and weights of the linear-free shift (n_edges each); see gwsl.kernels.precessing_binned_likelihood. The phasors
// of the phase grid and the powers of f of the edges are made by the caller (precessing_phasors, edge_powers).
inline PrecessingTables precessing_tables(const Words& doubles, const Floats& floats, const Floats& qnm_ringdown,
                                          const Floats& qnm_damping, int32_t n_detectors, int32_t n_edges,
                                          int32_t n_nodes, int32_t n_phase, int32_t waveform, double f_ref, double gmst,
                                          double f_min, double delta_f, double f_top, double tol,
                                          int32_t spintaylor_end, float df, float prune, float calibration_shift_max,
                                          float shift_max) {
    PrecessingTables t;
    t.n_detectors = n_detectors;
    t.n_edges = n_edges;
    t.n_bins = n_edges - 1;
    t.n_nodes = n_nodes;
    t.n_phase = n_phase;
    t.waveform = waveform;
    t.f_ref = f_ref;
    t.gmst = gmst;
    const double* d = reinterpret_cast<const double*>(doubles.typed_data());
    t.f_edges = d;
    t.geometry = t.f_edges + n_edges;
    t.weights = t.geometry + 13 * n_detectors;
    const float* f = floats.typed_data();
    const int B = t.n_bins, D = n_detectors;
    t.widths = f;
    t.a0 = t.widths + B;
    t.a1 = t.a0 + D * 5 * B * 2;
    t.b0 = t.a1 + D * 5 * B * 2;
    t.b1 = t.b0 + D * 25 * B * 2;
    t.b2 = t.b1 + D * 25 * B * 2;
    const int n = n_nodes, n_int = n > 0 ? n - 1 : 0;
    t.phi = t.b2 + D * 25 * B * 2;
    t.range = t.phi + D * B * N_PHI;
    t.k1 = t.range + D * n;
    t.kk = t.k1 + n_int * N_PHI * n;
    t.variances = t.kk + n_int * N_PHI_PAIRS * (n * (n + 1) / 2);
    const float* lf = t.variances + D * 2 * n;
    t.linear_free = {lf, lf + n_edges, lf + 2 * n_edges,
                     QNMTables{qnm_ringdown.typed_data(), qnm_damping.typed_data(), (int)qnm_ringdown.element_count()},
                     (float)f_ref, df, shift_max};
    t.powers = nullptr;
    t.phasors = nullptr;
    t.pre = nullptr;
    t.weights32 = nullptr;
    t.prune = prune;
    t.calibration_shift_max = calibration_shift_max;
    t.spintaylor = {f_min, delta_f, f_top, tol, spintaylor_end == 1};
    return t;
}

inline ffi::Error check(const PrecessingTables& t, const Words& doubles, const Floats& floats) {
    const long B = t.n_bins, D = t.n_detectors, E = t.n_edges;
    if (D < 1 || D > MAX_DETECTORS || t.n_nodes > MAX_NODES || t.n_phase < 1 || t.n_phase > MAX_PHASES)
        return ffi::Error::InvalidArgument("bad sizes of the precessing tables");
    if ((long)doubles.element_count() != 2 * (E + 13 * D + D * 5 * E * 2))
        return ffi::Error::InvalidArgument("the doubles of the precessing tables have the wrong size");
    const long n = t.n_nodes, n_int = n > 0 ? n - 1 : 0;
    if ((long)floats.element_count() != B + 2 * D * 5 * B * 2 + 3 * D * 25 * B * 2 + D * B * N_PHI + D * n
                                            + n_int * N_PHI * n + n_int * N_PHI_PAIRS * (n * (n + 1) / 2) + D * 2 * n + 3 * E)
        return ffi::Error::InvalidArgument("the floats of the precessing tables have the wrong size");
    return ffi::Error::Success();
}

// The powers of f of the edges (xphm::edge_powers)
inline void precessing_powers(const PrecessingTables& t, double* out) {
    for (int e = 0; e < t.n_edges; e++) xphm::edge_powers(t.f_edges[e], out + xphm::EDGE_POWERS * e);
}

// exp(i m phi) for m = 1..4 at the phases 2 pi j / n_phase of the grid, as gwsl.relbin makes them (in double
// precision, then rounded)
inline void precessing_phasors(int n_phase, float* out) {
    for (int j = 0; j < n_phase; j++)
        for (int m = 1; m <= 4; m++) {
            const double a = m * (2.0 * M_PI * j / n_phase);
            out[8 * j + 2 * (m - 1)] = (float)std::cos(a);
            out[8 * j + 2 * (m - 1) + 1] = (float)std::sin(a);
        }
}

// The arguments and attributes of the precessing likelihood, after those of a call
#define GWSL_BIND_PRECESSING(binding)                                                                                \
    binding.Arg<gwsl::Words>()       /* doubles */                                                                   \
        .Arg<gwsl::Floats>()         /* floats */                                                                    \
        .Arg<gwsl::Floats>()         /* qnm_ringdown */                                                              \
        .Arg<gwsl::Floats>()         /* qnm_damping */                                                               \
        .Attr<int32_t>("n_detectors")                                                                                \
        .Attr<int32_t>("n_edges")                                                                                    \
        .Attr<int32_t>("n_nodes")                                                                                    \
        .Attr<int32_t>("n_phase")                                                                                    \
        .Attr<int32_t>("waveform")                                                                                   \
        .Attr<double>("f_ref")                                                                                       \
        .Attr<double>("gmst")                                                                                        \
        .Attr<double>("f_min")                                                                                       \
        .Attr<double>("delta_f")                                                                                     \
        .Attr<double>("f_top")                                                                                       \
        .Attr<double>("tol")                                                                                         \
        .Attr<int32_t>("spintaylor_end")                                                                             \
        .Attr<float>("df")                                                                                           \
        .Attr<float>("prune")                                                                                        \
        .Attr<float>("calibration_shift_max")                                                                        \
        .Attr<float>("shift_max")

}  // namespace gwsl
