// The tables of the binned likelihood of the aligned-spin waveforms (gwsl.kernels.binned_likelihood), and what the
// forms of the likelihood share: the parameters of a point, the workspace of a point, the set-up of the waveform, the
// responses of the detectors and the linear-free time shift.
#pragma once

#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "waveforms/xasnrtidal.h"

namespace gwsl {

constexpr int MAX_DETECTORS = 3;
constexpr int MAX_NODES = 10;                   // the nodes of the calibration spline of a detector
constexpr float OMEGA_EARTH = 7.292115855e-5f;  // [rad / s]
constexpr float SPEED_OF_LIGHT = 299792458.0f;  // [m / s]

// The parameters of a point, in the order of the rows of the input (the tidal deformabilities are ignored for
// IMRPhenomD, and that of body 1, the black hole, for IMRPhenomNSBH)
enum { M_C, Q, CHI_1, CHI_2, LAMBDA_1, LAMBDA_2, D_L, IOTA, RA, DEC, PSI, T_C, N_PARAMETERS };

// The waveform models
enum { IMRPHENOMD, IMRPHENOMD_NRTIDALV2, IMRPHENOMNSBH, IMRPHENOMXAS_NRTIDALV3, N_WAVEFORMS };

// The data of the binned likelihood for a fiducial (built in gwsl.kernels from gwsl.relbin's summary data)
struct Tables {
    const float* edges;       // (n_edges, 4): f, 1 / A_fiducial (0 where it vanishes), phase of the fiducial,
                              // weight of the edge in the linear-free time shift
    const float* widths;      // (n_bins,): the width of each bin [Hz]
    const float* bins;        // (n_detectors, n_bins, 7): Re A0, Im A0, Re A1, Im A1, B0, B1, B2
    const float* detectors;   // (n_detectors, 13): the response tensor, the vertex [m], the fiducial's arrival time [s]
    const float* basis;       // (n_detectors, n_bins, n_nodes): the calibration spline at the centres of the bins
    const float* variances;   // (n_detectors, 2, n_nodes): the prior variances of the amplitude and phase at the nodes
    QNMTables qnm;
    int waveform;                               // the waveform model (above)
    int n_edges, n_bins, n_detectors, n_nodes;  // n_nodes = 0: no calibration
    float f_ref, df, gmst, inv_scale;           // inv_scale: 1 / the largest amplitude of the fiducial
    float shift_max;                            // the bound of the linear-free time shift [s]; 0: no shift
    float calibration_shift_max;                // the validity bound of the calibration expansion [sigma]
    float log_variance_sum;                     // sum of ln sigma^2 over all nodes (set by finish_tables)
    const float* powers;                        // (n_edges, N_POWERS): the powers of f of each edge (fill_powers)
    float inverse_variances[2 * MAX_DETECTORS * MAX_NODES];   // 1 / sigma^2 and 1 / sigma of each node (finish_tables)
    float inverse_sigmas[2 * MAX_DETECTORS * MAX_NODES];
    int n_active;                               // the edges below the fiducial's cutoff (set by finish_tables)
};

// What the calibration marginal needs from the prior variances (on the host)
inline void finish_variances(Tables& t, const float* variances) {
    double s = 0.0;
    for (int i = 0; i < 2 * t.n_detectors * t.n_nodes; i++) {
        s += log((double)variances[i]);
        t.inverse_variances[i] = (float)(1.0 / (double)variances[i]);
        t.inverse_sigmas[i] = (float)(1.0 / sqrt((double)variances[i]));
    }
    t.log_variance_sum = (float)s;
}

// The values of the tables that are computed from the others once
inline void finish_tables(Tables& t) {
    t.n_active = 0;                             // the edges up to the last at which the fiducial does not vanish
    for (int e = 0; e < t.n_edges; e++)
        if (t.edges[4 * e + 1] > 0.0f) t.n_active = e + 1;
    if (t.n_active < 2) t.n_active = t.n_edges;
    t.powers = nullptr;
    finish_variances(t, t.variances);
}

// The layout of the workspace of one point
struct Workspace {
    float* edges;    // (n_edges, 2): amplitude ratio, phase difference
    float* bins;     // (n_detectors, n_bins, 3): Re and Im of the contribution to <d | h>, contribution to <h | h>
    float* moments;  // (n_moments,)
};

GWSL_HD int n_moments(const Tables& t) {
    int n = t.n_nodes;
    return 3 + (n > 0 ? t.n_detectors * (3 * n + n * (n + 1) / 2) : 0);
}

GWSL_HD int workspace_size(const Tables& t) {
    return 2 * t.n_edges + 3 * t.n_detectors * t.n_bins + n_moments(t);
}

GWSL_HD Workspace workspace(const Tables& t, float* base) {
    Workspace w;
    w.edges = base;
    w.bins = w.edges + 2 * t.n_edges;
    w.moments = w.bins + 3 * t.n_detectors * t.n_bins;
    return w;
}

// The waveform of a point: IMRPhenomD (model.bbh) or IMRPhenomD_NRTidalv2 on top of it (model)
struct NRTidalWaveform {
    NRTidal model;
    bool tidal;
};

// or IMRPhenomNSBH, or IMRPhenomXAS_NRTidalv3. They are types, and what runs on the GPU is compiled for each: a thread there keeps its set-up in
// registers, which has no place for that of another waveform.
struct NSBHWaveform {
    NSBH model;
};
struct XasWaveform {
    XasNRTidal model;
};

// PARTS: the parts of the set-up to compute (phenomd.h)
template <int PARTS = BOTH_PARTS>
GWSL_HD void setup_waveform(const Tables& t, const float* p, NRTidalWaveform& w) {
    w.tidal = t.waveform == IMRPHENOMD_NRTIDALV2;
    if (w.tidal)
        w.model = nrtidal_setup<PARTS>(p[M_C], p[Q], p[CHI_1], p[CHI_2], p[LAMBDA_1], p[LAMBDA_2], t.f_ref, t.df, t.qnm);
    else
        w.model.bbh = phenomd_setup<PARTS>(p[M_C], p[Q], p[CHI_1], p[CHI_2], t.f_ref, t.df, t.qnm);
}

template <int PARTS = BOTH_PARTS>
GWSL_HD void setup_waveform(const Tables& t, const float* p, NSBHWaveform& w) {
    w.model = nsbh_setup<PARTS>(p[M_C], p[Q], p[CHI_1], p[CHI_2], p[LAMBDA_2], t.f_ref, t.qnm);
}

template <int PARTS = BOTH_PARTS>
GWSL_HD void setup_waveform(const Tables& t, const float* p, XasWaveform& w) {
    xas_setup<PARTS, float>(p[M_C], p[Q], p[CHI_1], p[CHI_2], p[LAMBDA_1], p[LAMBDA_2], t.f_ref, &w.model.phase,
                            &w.model.amplitude);
}

// The amplitude and phase at the frequency f
GWSL_HD void waveform_at(const NRTidalWaveform& w, float f, float* amplitude, float* phase) {
    if (w.tidal) nrtidal_amplitude_phase(w.model, f, amplitude, phase);
    else phenomd_amplitude_phase(w.model.bbh, f, amplitude, phase);
}

GWSL_HD void waveform_at(const NSBHWaveform& w, float f, float* amplitude, float* phase) {
    nsbh_amplitude_phase(w.model, f, amplitude, phase);
}

GWSL_HD void waveform_at(const XasWaveform& w, float f, float* amplitude, float* phase) {
    xas_amplitude_phase(w.model, f, amplitude, phase);
}

// The fast form, at the powers p of a frequency
GWSL_HD void waveform_fast(const NRTidalWaveform& w, const MassPowers& m, const float* p, float* amplitude, float* phase) {
    if (w.tidal) nrtidal_fast(w.model, m, p, amplitude, phase);
    else phenomd_fast(w.model.bbh, m, p, amplitude, phase);
}

GWSL_HD void waveform_fast(const NSBHWaveform& w, const MassPowers&, const float* p, float* amplitude, float* phase) {
    nsbh_at(w.model.phase, w.model.amplitude, p, amplitude, phase);
}

GWSL_HD void waveform_fast(const XasWaveform& w, const MassPowers&, const float* p, float* amplitude, float* phase) {
    *amplitude = xas_amplitude_at(w.model.amplitude, p);
    *phase = xas_phase_at(w.model.phase, p);
}

GWSL_HD MassPowers waveform_powers(const NRTidalWaveform& w) { return mass_powers(w.model.bbh); }
GWSL_HD MassPowers waveform_powers(const NSBHWaveform&) { return MassPowers{}; }
GWSL_HD MassPowers waveform_powers(const XasWaveform&) { return MassPowers{}; }

// A model of numbers only (PhenomDT, NRTidalT, NSBHT) rounded from double to single precision
template <template <class> class Model>
inline void round_to_single(const Model<double>& from, Model<float>& to) {
    static_assert(sizeof(Model<double>) == 2 * sizeof(Model<float>), "a model of numbers only");
    const double* a = reinterpret_cast<const double*>(&from);
    float* b = reinterpret_cast<float*>(&to);
    for (size_t i = 0; i < sizeof(Model<float>) / sizeof(float); i++) b[i] = (float)a[i];
}

// The waveform of a point on the CPU: model, nsbh or xas, by its kind
struct Waveform {
    NRTidal model;
    NSBH nsbh;
    XasNRTidal xas;
    int kind;
};

// The set-up of the CPU: in double precision from parameters in double precision (chart_intrinsic), then rounded to
// single precision for the edges
inline Waveform setup_waveform_double(const Tables& t, const double* p) {
    Waveform w;
    w.kind = t.waveform;
    if (w.kind == IMRPHENOMNSBH) {
        round_to_single(nsbh_setup<BOTH_PARTS, double>(p[M_C], p[Q], p[CHI_1], p[CHI_2], p[LAMBDA_2], (double)t.f_ref,
                                                       t.qnm), w.nsbh);
        return w;
    }
    if (w.kind == IMRPHENOMXAS_NRTIDALV3) {
        XasNRTidalT<double> xas;
        xas_setup<BOTH_PARTS, double>(p[M_C], p[Q], p[CHI_1], p[CHI_2], p[LAMBDA_1], p[LAMBDA_2], (double)t.f_ref, &xas.phase,
                                      &xas.amplitude);
        round_to_single(xas, w.xas);
        return w;
    }
    NRTidalT<double> model = {};
    if (w.kind == IMRPHENOMD_NRTIDALV2)
        model = nrtidal_setup<BOTH_PARTS, double>(p[M_C], p[Q], p[CHI_1], p[CHI_2], p[LAMBDA_1], p[LAMBDA_2],
                                                  (double)t.f_ref, (double)t.df, t.qnm);
    else
        model.bbh = phenomd_setup<BOTH_PARTS, double>(p[M_C], p[Q], p[CHI_1], p[CHI_2], (double)t.f_ref,
                                                      (double)t.df, t.qnm);
    round_to_single(model, w.model);
    return w;
}

template <class R>
struct ResponseT {
    R f_plus, f_cross, delay;
};
using Response = ResponseT<float>;

// The antenna patterns and time delay of a detector with this response tensor and vertex [m] (gwsl.detectors.response)
template <class R>
GWSL_HD ResponseT<R> detector_response(const R* tensor, const R* vertex, R ra, R dec, R psi, R gmst) {
    R phi = ra - gmst, theta = R(PI_DOUBLE) / R(2.0) - dec;
    R sin_phi = math::sin(phi), cos_phi = math::cos(phi), sin_theta = math::sin(theta), cos_theta = math::cos(theta);
    R sin_psi = math::sin(psi), cos_psi = math::cos(psi);
    R u[3] = {cos_phi * cos_theta, cos_theta * sin_phi, -sin_theta};
    R v[3] = {-sin_phi, cos_phi, R(0.0)};
    R m[3], n[3];
    for (int i = 0; i < 3; i++) {
        m[i] = -u[i] * sin_psi - v[i] * cos_psi;
        n[i] = -u[i] * cos_psi + v[i] * sin_psi;
    }
    ResponseT<R> r = {R(0.0), R(0.0), R(0.0)};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            r.f_plus += tensor[3 * i + j] * (m[i] * m[j] - n[i] * n[j]);
            r.f_cross += tensor[3 * i + j] * (m[i] * n[j] + n[i] * m[j]);
        }
    R direction[3] = {sin_theta * cos_phi, sin_theta * sin_phi, cos_theta};
    r.delay = -(direction[0] * vertex[0] + direction[1] * vertex[1] + direction[2] * vertex[2]) / R(299792458.0);
    return r;
}

// The antenna patterns and time delay of detector d
GWSL_HD Response response(const Tables& t, int d, float ra, float dec, float psi, float gmst) {
    return detector_response(t.detectors + 13 * d, t.detectors + 13 * d + 9, ra, dec, psi, gmst);
}

// The derivative of the response of detector d with respect to the sidereal time. The GPU moves the response by the
// linear-free shift of the time to first order: the shift moves the sidereal time by less than 4e-6 rad, so that the
// second order is below 1e-11 of the response.
GWSL_HD Response response_rate(const Tables& t, int d, float ra, float dec, float psi, float gmst) {
    const float* tensor = t.detectors + 13 * d;
    const float* vertex = tensor + 9;
    float phi = ra - gmst, theta = PI / 2.0f - dec;
    float sin_phi = sinf(phi), cos_phi = cosf(phi), sin_theta = sinf(theta), cos_theta = cosf(theta);
    float sin_psi = sinf(psi), cos_psi = cosf(psi);
    float u[3] = {cos_phi * cos_theta, cos_theta * sin_phi, -sin_theta};
    float v[3] = {-sin_phi, cos_phi, 0.0f};
    // the derivatives with respect to phi = ra - gmst, whose derivative with respect to gmst is -1
    float du[3] = {-sin_phi * cos_theta, cos_theta * cos_phi, 0.0f};
    float dv[3] = {-cos_phi, -sin_phi, 0.0f};
    float m[3], n[3], dm[3], dn[3];
    for (int i = 0; i < 3; i++) {
        m[i] = -u[i] * sin_psi - v[i] * cos_psi;
        n[i] = -u[i] * cos_psi + v[i] * sin_psi;
        dm[i] = -du[i] * sin_psi - dv[i] * cos_psi;
        dn[i] = -du[i] * cos_psi + dv[i] * sin_psi;
    }
    Response r = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            r.f_plus -= tensor[3 * i + j] * (dm[i] * m[j] + m[i] * dm[j] - dn[i] * n[j] - n[i] * dn[j]);
            r.f_cross -= tensor[3 * i + j] * (dm[i] * n[j] + m[i] * dn[j] + dn[i] * m[j] + n[i] * dm[j]);
        }
    float direction[3] = {-sin_theta * sin_phi, sin_theta * cos_phi, 0.0f};
    r.delay = (direction[0] * vertex[0] + direction[1] * vertex[1] + direction[2] * vertex[2]) / SPEED_OF_LIGHT;
    return r;
}

// What the bins of a point need besides the edges: the time of arrival with the linear-free shift, and the detector
// response
struct Extrinsic {
    float t_c, cos_iota, plus, inv_distance;
    Response response[MAX_DETECTORS];
};

// The linear-free time shift from the sum of the edges' terms (gwsl.coordinates.linear_free_shift)
GWSL_HD float linear_free_shift(const Tables& t, float sum) {
    if (t.shift_max <= 0.0f) return 0.0f;
    float s = sum / (2.0f * PI);
    return fminf(fmaxf(s, -t.shift_max), t.shift_max);
}

// The extrinsic values without the responses, and the sidereal time of the responses (extrinsic)
GWSL_HD Extrinsic extrinsic_scalars(const float* p, float shift) {
    Extrinsic x;
    x.t_c = p[T_C] + shift;
    x.cos_iota = cosf(p[IOTA]);
    x.plus = 0.5f * (1.0f + x.cos_iota * x.cos_iota);
    x.inv_distance = 1.0f / p[D_L];
    return x;
}

GWSL_HD float response_gmst(const Tables& t, const Extrinsic& x) { return t.gmst + OMEGA_EARTH * x.t_c; }

GWSL_HD Extrinsic extrinsic(const Tables& t, const float* p, float shift) {
    Extrinsic x = extrinsic_scalars(p, shift);
    float gmst = response_gmst(t, x);
    for (int d = 0; d < t.n_detectors; d++) x.response[d] = response(t, d, p[RA], p[DEC], p[PSI], gmst);
    return x;
}

// The powers of f of every edge, for the fast form (n_edges * N_POWERS floats)
inline void fill_powers(Tables& t, float* out) {
    for (int e = 0; e < t.n_edges; e++) {
        edge_powers(t.edges[4 * e], out + N_POWERS * e);
        if (t.waveform == IMRPHENOMXAS_NRTIDALV3)
            out[N_POWERS * e + xas::POW_TIDES] = (float)pow((double)t.edges[4 * e], 5.78 / 3.0);
        out[N_POWERS * e + POW_INV_WIDTH] = e < t.n_bins ? 1.0f / t.widths[e] : 0.0f;
    }
    t.powers = out;
}

}  // namespace gwsl
