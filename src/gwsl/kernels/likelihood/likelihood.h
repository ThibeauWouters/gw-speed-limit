// The binned likelihood of the seventh rung, for one set of parameters, in single precision.
//
// The computation for a set of parameters is split into four steps, each a loop over independent items, such that
// the CPU (cpu.cc) runs the loops in turn and the GPU (cuda.cu) spreads each over the 32 threads of a warp:
//
//   1. the edges of the bins: the waveform's amplitude ratio to the fiducial and phase difference to it, and their
//      contribution to the linear-free time shift;
//   2. the bins of each detector: the contributions to <d | h> and <h | h>;
//   3. the sums over the bins that the marginalisation needs ("moments");
//   4. the marginalisation over the phase and the calibration, from the moments.
//
// Steps 1 to 3 write to a workspace of each set of parameters, whose layout is given by Workspace. Everything follows
// gwsl.relbin.float32_binned_likelihood, gwsl.coordinates.linear_free_shift and gwsl.calibration.marginal.
#pragma once

#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "waveforms/nrtidal.h"

namespace gwsl {

constexpr int MAX_DETECTORS = 3;
constexpr int MAX_NODES = 10;                   // the nodes of the calibration spline of a detector
constexpr float OMEGA_EARTH = 7.292115855e-5f;  // [rad / s]
constexpr float SPEED_OF_LIGHT = 299792458.0f;  // [m / s]

// The parameters of a point, in the order of the rows of the input (the tidal deformabilities are ignored for
// IMRPhenomD)
enum { M_C, Q, CHI_1, CHI_2, LAMBDA_1, LAMBDA_2, D_L, IOTA, RA, DEC, PSI, T_C, N_PARAMETERS };

// The waveform models
enum { IMRPHENOMD, IMRPHENOMD_NRTIDALV2 };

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
    int waveform;                               // IMRPHENOMD or IMRPHENOMD_NRTIDALV2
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

// The values of the tables that are computed from the others once
inline void finish_tables(Tables& t) {
    t.n_active = 0;                             // the edges up to the last at which the fiducial does not vanish
    for (int e = 0; e < t.n_edges; e++)
        if (t.edges[4 * e + 1] > 0.0f) t.n_active = e + 1;
    if (t.n_active < 2) t.n_active = t.n_edges;
    t.powers = nullptr;
    double s = 0.0;
    for (int i = 0; i < 2 * t.n_detectors * t.n_nodes; i++) {
        s += log((double)t.variances[i]);
        t.inverse_variances[i] = (float)(1.0 / (double)t.variances[i]);
        t.inverse_sigmas[i] = (float)(1.0 / sqrt((double)t.variances[i]));
    }
    t.log_variance_sum = (float)s;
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

// --------------------------------------------------------------------------------------------------- step 1: edges

// The waveform of a point: IMRPhenomD, or IMRPhenomD_NRTidalv2 on top of it
struct Waveform {
    NRTidal model;
    bool tidal;
};

// PARTS: the parts of the set-up to compute (phenomd.h)
template <int PARTS = BOTH_PARTS>
GWSL_HD Waveform setup_waveform(const Tables& t, const float* p) {
    Waveform w;
    w.tidal = t.waveform == IMRPHENOMD_NRTIDALV2;
    if (w.tidal)
        w.model = nrtidal_setup<PARTS>(p[M_C], p[Q], p[CHI_1], p[CHI_2], p[LAMBDA_1], p[LAMBDA_2], t.f_ref, t.df, t.qnm);
    else
        w.model.bbh = phenomd_setup<PARTS>(p[M_C], p[Q], p[CHI_1], p[CHI_2], t.f_ref, t.df, t.qnm);
    return w;
}

// A model of numbers only (PhenomDT, NRTidalT) rounded from double to single precision
template <template <class> class Model>
inline void round_to_single(const Model<double>& from, Model<float>& to) {
    static_assert(sizeof(Model<double>) == 2 * sizeof(Model<float>), "a model of numbers only");
    const double* a = reinterpret_cast<const double*>(&from);
    float* b = reinterpret_cast<float*>(&to);
    for (size_t i = 0; i < sizeof(Model<float>) / sizeof(float); i++) b[i] = (float)a[i];
}

// The set-up of the CPU: in double precision from parameters in double precision (chart_intrinsic), then rounded to
// single precision for the edges
inline Waveform setup_waveform_double(const Tables& t, const double* p) {
    Waveform w;
    w.tidal = t.waveform == IMRPHENOMD_NRTIDALV2;
    NRTidalT<double> model = {};
    if (w.tidal)
        model = nrtidal_setup<BOTH_PARTS, double>(p[M_C], p[Q], p[CHI_1], p[CHI_2], p[LAMBDA_1], p[LAMBDA_2],
                                                  (double)t.f_ref, (double)t.df, t.qnm);
    else
        model.bbh = phenomd_setup<BOTH_PARTS, double>(p[M_C], p[Q], p[CHI_1], p[CHI_2], (double)t.f_ref,
                                                      (double)t.df, t.qnm);
    round_to_single(model, w.model);
    return w;
}

// The amplitude ratio and phase difference to the fiducial at edge e; returns the edge's term of the linear-free
// shift (times 2 pi).
GWSL_HD float edge(const Tables& t, const Waveform& w, int e, float* out) {
    const float* x = t.edges + 4 * e;
    float amplitude, phase;
    if (w.tidal) nrtidal_amplitude_phase(w.model, x[0], &amplitude, &phase);
    else phenomd_amplitude_phase(w.model.bbh, x[0], &amplitude, &phase);
    out[0] = amplitude * t.inv_scale * x[1];
    out[1] = phase - x[2];
    return x[3] * out[1];
}

// ---------------------------------------------------------------------------------------------- step 2: the bins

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

// The contributions of bin b of detector d to <d | h> and <h | h> (item i = d n_bins + b)
GWSL_HD void bin(const Tables& t, const Extrinsic& x, const float* edges, int i, float* out) {
    int d = i / t.n_bins, b = i - d * t.n_bins;
    const float* y = t.bins + 7 * i;
    float t_0 = t.detectors[13 * d + 12];
    float dt = (x.t_c + x.response[d].delay) - t_0;
    float r[2][2];                                               // the ratio at the two edges: real, imaginary
    for (int k = 0; k < 2; k++) {
        const float* e = edges + 2 * (b + k);
        float angle = e[1] - (2.0f * PI) * t.edges[4 * (b + k)] * dt;
        r[k][0] = e[0] * cosf(angle);
        r[k][1] = e[0] * sinf(angle);
    }
    float inv_width = 1.0f / t.widths[b];
    float r0[2] = {0.5f * (r[1][0] + r[0][0]), 0.5f * (r[1][1] + r[0][1])};
    float r1[2] = {(r[1][0] - r[0][0]) * inv_width, (r[1][1] - r[0][1]) * inv_width};
    // factor = (F_+ (1 + cos^2 iota) / 2 - i F_x cos iota) / d_L
    float f_re = x.response[d].f_plus * x.plus * x.inv_distance, f_im = -x.response[d].f_cross * x.cos_iota * x.inv_distance;
    float s_re = r0[0] * y[0] - r0[1] * y[1] + r1[0] * y[2] - r1[1] * y[3];
    float s_im = r0[0] * y[1] + r0[1] * y[0] + r1[0] * y[3] + r1[1] * y[2];
    out[0] = f_re * s_re - f_im * s_im;
    out[1] = f_re * s_im + f_im * s_re;
    out[2] = (f_re * f_re + f_im * f_im)
           * (y[4] * (r0[0] * r0[0] + r0[1] * r0[1]) + 2.0f * y[5] * (r0[0] * r1[0] + r0[1] * r1[1])
              + y[6] * (r1[0] * r1[0] + r1[1] * r1[1]));
}

// ---------------------------------------------------------------------------------------------- step 3: moments
//
// 0, 1, 2: Re and Im of z = sum <d | h> and sum <h | h> over the bins of all detectors. With calibration, then for
// each detector: Re S^T z_d, Im S^T z_d, S^T h_d, and the upper triangle of S^T diag(h_d) S, where S is the spline
// basis at the bins.

GWSL_HD float moment(const Tables& t, const float* bins, int m) {
    const int nb = t.n_active - 1;
    if (m < 3) {
        float s = 0.0f;
        for (int d = 0; d < t.n_detectors; d++)
            for (int b = 0; b < nb; b++) s += bins[3 * (d * t.n_bins + b) + (m == 2 ? 2 : m)];
        return s;
    }
    int n = t.n_nodes, per = 3 * n + n * (n + 1) / 2;
    m -= 3;
    int d = m / per;
    m -= d * per;
    const float* basis = t.basis + d * t.n_bins * n;
    const float* z = bins + 3 * d * t.n_bins;
    float s = 0.0f;
    if (m < 3 * n) {                           // a projection: component (m / n) of the bins onto node (m % n)
        int c = m / n, k = m - c * n;
        for (int b = 0; b < nb; b++) s += basis[b * n + k] * z[3 * b + c];
        return s;
    }
    m -= 3 * n;                                // the entry (k, l), l >= k, of the upper triangle, row by row
    int k = 0;
    while (m >= n - k) {
        m -= n - k;
        k++;
    }
    int l = k + m;
    for (int b = 0; b < nb; b++) s += basis[b * n + k] * z[3 * b + 2] * basis[b * n + l];
    return s;
}

// ------------------------------------------------------------------------------------------- step 4: marginalise

GWSL_HD float rsqrtf_portable(float x) { return 1.0f / sqrtf(x); }

// ln I_0(x) and I_1(x) / I_0(x), x >= 0
GWSL_HD float log_i0(float x) {
    if (x > 12.0f) {
        float r = 1.0f / x;
        float s = 1.0f + r * (0.125f + r * (9.0f / 128.0f + r * (225.0f / 3072.0f + r * (11025.0f / 98304.0f))));
        return x - 0.5f * logf(2.0f * PI * x) + logf(s);
    }
    float y = 0.25f * x * x, term = 1.0f, s = 1.0f;
    for (int k = 1; k < 40 && term > 1e-8f * s; k++) {
        term *= y / (float)(k * k);
        s += term;
    }
    return logf(s);
}

GWSL_HD float i1_over_i0(float x) {
    if (x > 12.0f) {
        float r = 1.0f / x;
        return 1.0f - r * (0.5f + r * (0.125f + r * (0.125f + r * (25.0f / 128.0f))));
    }
    float y = 0.25f * x * x, t0 = 1.0f, s0 = 1.0f, t1 = 0.5f * x, s1 = 0.5f * x;
    for (int k = 1; k < 40 && t0 > 1e-8f * s0; k++) {
        t0 *= y / (float)(k * k);
        s0 += t0;
        t1 *= y / (float)(k * (k + 1));
        s1 += t1;
    }
    return s1 / s0;
}

// ln I_0(x) and I_1(x) / I_0(x) in double precision (the CPU's marginal)
GWSL_HD double log_i0_double(double x) {
    if (x > 12.0) {
        const double r = 1.0 / x;
        return x - 0.5 * log(2.0 * PI_DOUBLE * x) + log(1.0 + r * (0.125 + r * (9.0 / 128 + r * (225.0 / 3072 + r * (11025.0 / 98304)))));
    }
    double y = 0.25 * x * x, term = 1.0, s = 1.0;
    for (int k = 1; k < 60; k++) {
        term *= y / (double)(k * k);
        s += term;
        if (term < 1e-17 * s) break;
    }
    return log(s);
}

GWSL_HD double i1_over_i0_double(double x) {
    if (x > 12.0) {
        const double r = 1.0 / x;
        return 1.0 - 0.5 * r - 0.125 * r * r - 0.125 * r * r * r - (25.0 / 128.0) * r * r * r * r;
    }
    double y = 0.25 * x * x, t0 = 1.0, s0 = 1.0, t1 = 0.5 * x, s1 = 0.5 * x;
    for (int k = 1; k < 60; k++) {
        t0 *= y / (double)(k * k);
        s0 += t0;
        t1 *= y / (double)(k * (k + 1));
        s1 += t1;
        if (t0 < 1e-17 * s0) break;
    }
    return s1 / s0;
}

// The Cholesky factor L (lower, row-major n x n) of a symmetric matrix A; returns false if A is not positive definite
GWSL_HD bool cholesky(float* a, int n) {
    for (int j = 0; j < n; j++) {
        float s = a[j * n + j];
        for (int k = 0; k < j; k++) s -= a[j * n + k] * a[j * n + k];
        if (!(s > 0.0f)) return false;
        float l = sqrtf(s);
        a[j * n + j] = l;
        for (int i = j + 1; i < n; i++) {
            float v = a[i * n + j];
            for (int k = 0; k < j; k++) v -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = v / l;
        }
    }
    return true;
}

// Solve L L^T x = b in place
GWSL_HD void cholesky_solve(const float* l, int n, float* b) {
    for (int i = 0; i < n; i++) {
        float v = b[i];
        for (int k = 0; k < i; k++) v -= l[i * n + k] * b[k];
        b[i] = v / l[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        float v = b[i];
        for (int k = i + 1; k < n; k++) v -= l[k * n + i] * b[k];
        b[i] = v / l[i * n + i];
    }
}

// The log likelihood, marginalised over the phase and, with calibration, over the calibration (the second-order
// expansion of gwsl.calibration.marginal, with its fallback to the likelihood at the mean of the prior)
GWSL_HD float marginalise(const Tables& t, const float* moments) {
    float z_re = moments[0], z_im = moments[1], h = moments[2];
    float az = sqrtf(z_re * z_re + z_im * z_im);
    float log_l0 = log_i0(az) - 0.5f * h;
    if (t.n_nodes == 0) return log_l0;

    int n = t.n_nodes, per = 3 * n + n * (n + 1) / 2, n_blocks = 2 * t.n_detectors;
    float u_re = z_re / az, u_im = z_im / az;
    float r = i1_over_i0(az), r_prime = 1.0f - r / az - r * r;
    float C[2] = {r / az, r_prime};
    // for each block (amplitude, phase of each detector) and node: g, and the two columns v, w of U
    float g[2 * MAX_DETECTORS * MAX_NODES], v[2 * MAX_DETECTORS * MAX_NODES], w[2 * MAX_DETECTORS * MAX_NODES];
    float dg[2 * MAX_DETECTORS * MAX_NODES], dv[2 * MAX_DETECTORS * MAX_NODES], dw[2 * MAX_DETECTORS * MAX_NODES];
    float log_det = 0.0f, block[MAX_NODES * MAX_NODES];
    for (int d = 0; d < t.n_detectors; d++) {
        const float* m = moments + 3 + d * per;
        const float* gram = m + 3 * n;
        for (int k = 0; k < n; k++) {
            // dz_A = conj(u) (S^T z)_k; dz_phi = -i dz_A
            float a_re = u_re * m[k] + u_im * m[n + k], a_im = u_re * m[n + k] - u_im * m[k];
            int ia = 2 * d * n + k, ip = ia + n;
            w[ia] = a_re;
            v[ia] = a_im;
            w[ip] = a_im;
            v[ip] = -a_re;
            g[ia] = r * w[ia] - m[2 * n + k];
            g[ip] = r * w[ip];
        }
        for (int part = 0; part < 2; part++) {
            const float* s2 = t.variances + (2 * d + part) * n;
            for (int k = 0, idx = 0; k < n; k++)
                for (int l = k; l < n; l++, idx++) block[k * n + l] = block[l * n + k] = gram[idx];
            for (int k = 0; k < n; k++) {
                block[k * n + k] += 1.0f / s2[k];
                log_det += logf(s2[k]);
            }
            if (!cholesky(block, n)) return log_l0;
            for (int k = 0; k < n; k++) log_det += 2.0f * logf(block[k * n + k]);
            int o = (2 * d + part) * n;
            for (int k = 0; k < n; k++) {
                dg[o + k] = g[o + k];
                dv[o + k] = v[o + k];
                dw[o + k] = w[o + k];
            }
            cholesky_solve(block, n, dg + o);
            cholesky_solve(block, n, dv + o);
            cholesky_solve(block, n, dw + o);
        }
    }
    // the rank-two correction: K = I - C (U^T M^-1 U), shift = M^-1 g + M^-1 U K^-1 C U^T M^-1 g
    int size = n_blocks * n;
    float utdu[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}}, utdg[2] = {0.0f, 0.0f};
    for (int i = 0; i < size; i++) {
        utdu[0][0] += v[i] * dv[i];
        utdu[0][1] += v[i] * dw[i];
        utdu[1][0] += w[i] * dv[i];
        utdu[1][1] += w[i] * dw[i];
        utdg[0] += v[i] * dg[i];
        utdg[1] += w[i] * dg[i];
    }
    float K[2][2] = {{1.0f - C[0] * utdu[0][0], -C[0] * utdu[0][1]}, {-C[1] * utdu[1][0], 1.0f - C[1] * utdu[1][1]}};
    float det_k = K[0][0] * K[1][1] - K[0][1] * K[1][0];
    float rhs[2] = {C[0] * utdg[0], C[1] * utdg[1]};
    float y[2] = {(K[1][1] * rhs[0] - K[0][1] * rhs[1]) / det_k, (K[0][0] * rhs[1] - K[1][0] * rhs[0]) / det_k};
    log_det += logf(fmaxf(det_k, 1e-30f));
    float g_shift = 0.0f, worst = 0.0f;
    for (int i = 0; i < size; i++) {
        float shift = dg[i] + dv[i] * y[0] + dw[i] * y[1];
        g_shift += g[i] * shift;
        int d = i / (2 * n), part = (i / n) % 2, k = i % n;
        float sigma = sqrtf(t.variances[(2 * d + part) * n + k]);
        worst = fmaxf(worst, fabsf(shift) / sigma);
    }
    float out = log_l0 + 0.5f * g_shift - 0.5f * log_det;
    bool ok = det_k > 0.0f && worst < t.calibration_shift_max && isfinite(out);
    return ok ? out : log_l0;
}

}  // namespace gwsl

namespace gwsl {

// The moments in one pass over the bins (the form for one thread, the CPU): with the products of the spline basis
// stored bin by bin (calibration_products), the inner loops over the nodes and the pairs of nodes vectorise.
constexpr int PAIRS = MAX_NODES * (MAX_NODES + 1) / 2;
constexpr int PAIRS_PADDED = 56;
constexpr int NODES_PADDED = 16;

// For each detector and bin: S_k S_l for l >= k, row by row (the order of the moments), and S_k, padded
inline void calibration_products(const Tables& t, float* pairs, float* nodes) {
    const int n = t.n_nodes;
    for (int d = 0; d < t.n_detectors; d++)
        for (int b = 0; b < t.n_bins; b++) {
            const float* s = t.basis + (d * t.n_bins + b) * n;
            float* p = pairs + (size_t)(d * t.n_bins + b) * PAIRS_PADDED;
            float* q = nodes + (size_t)(d * t.n_bins + b) * NODES_PADDED;
            for (int i = 0; i < PAIRS_PADDED; i++) p[i] = 0.0f;
            for (int i = 0; i < NODES_PADDED; i++) q[i] = 0.0f;
            for (int k = 0, idx = 0; k < n; k++) {
                q[k] = s[k];
                for (int l = k; l < n; l++, idx++) p[idx] = s[k] * s[l];
            }
        }
}

inline void moments_by_bin(const Tables& t, const float* pairs, const float* nodes, const float* bins, float* moments) {
    const int n = t.n_nodes, per = 3 * n + n * (n + 1) / 2;
    float z_re = 0.0f, z_im = 0.0f, h = 0.0f;
    for (int d = 0; d < t.n_detectors; d++) {
        alignas(32) float gram[PAIRS_PADDED] = {0}, a[NODES_PADDED] = {0}, b_[NODES_PADDED] = {0}, c[NODES_PADDED] = {0};
        const float* z = bins + 3 * d * t.n_bins;
        for (int b = 0; b < t.n_active - 1; b++) {
            const float x = z[3 * b], y = z[3 * b + 1], w = z[3 * b + 2];
            const float* p = pairs + (size_t)(d * t.n_bins + b) * PAIRS_PADDED;
            const float* s = nodes + (size_t)(d * t.n_bins + b) * NODES_PADDED;
#pragma omp simd
            for (int i = 0; i < PAIRS_PADDED; i++) gram[i] += p[i] * w;
#pragma omp simd
            for (int k = 0; k < NODES_PADDED; k++) {
                a[k] += s[k] * x;
                b_[k] += s[k] * y;
                c[k] += s[k] * w;
            }
            z_re += x;
            z_im += y;
            h += w;
        }
        if (n == 0) continue;
        float* m = moments + 3 + d * per;
        for (int k = 0; k < n; k++) {
            m[k] = a[k];
            m[n + k] = b_[k];
            m[2 * n + k] = c[k];
        }
        for (int i = 0; i < n * (n + 1) / 2; i++) m[3 * n + i] = gram[i];
    }
    moments[0] = z_re;
    moments[1] = z_im;
    moments[2] = h;
}

}  // namespace gwsl

namespace gwsl {

// The contributions of a bin to <d | h> (Re, Im) and to <h | h>, from its summary data y (7 values), its 1 / width, the
// ratio to the fiducial at its edges (lower, upper) with their phasors, and the detector's factor f and |f|^2
GWSL_HD void bin_terms(const float* y, float inv_width, float lower_re, float lower_im, float upper_re, float upper_im,
                       float f_re, float f_im, float f2, float* out) {
    const float r0r = 0.5f * (upper_re + lower_re), r0i = 0.5f * (upper_im + lower_im);
    const float r1r = (upper_re - lower_re) * inv_width, r1i = (upper_im - lower_im) * inv_width;
    const float s_re = r0r * y[0] - r0i * y[1] + r1r * y[2] - r1i * y[3];
    const float s_im = r0r * y[1] + r0i * y[0] + r1r * y[3] + r1i * y[2];
    out[0] = f_re * s_re - f_im * s_im;
    out[1] = f_re * s_im + f_im * s_re;
    out[2] = f2 * (y[4] * (r0r * r0r + r0i * r0i) + 2.0f * y[5] * (r0r * r1r + r0i * r1i) + y[6] * (r1r * r1r + r1i * r1i));
}

// The bins of every detector (step 2) in the form for one thread: the phasor of each edge once for each detector, in
// a loop that vectorises, then the bins. scratch holds 2 n_edges floats.
inline void bins_by_detector(const Tables& t, const Extrinsic& x, const float* edges, float* scratch, float* out) {
    const int ne = t.n_active, nb = t.n_active - 1, stride = t.n_bins;
    float* re = scratch;
    float* im = scratch + ne;
    for (int d = 0; d < t.n_detectors; d++) {
        const float dt = (x.t_c + x.response[d].delay) - t.detectors[13 * d + 12];
#pragma omp simd
        for (int e = 0; e < ne; e++) {
            float s, c;
            sin_cos(edges[2 * e + 1] - (2.0f * PI) * t.edges[4 * e] * dt, &s, &c);
            re[e] = edges[2 * e] * c;
            im[e] = edges[2 * e] * s;
        }
        const float f_re = x.response[d].f_plus * x.plus * x.inv_distance;
        const float f_im = -x.response[d].f_cross * x.cos_iota * x.inv_distance;
        const float f2 = f_re * f_re + f_im * f_im;
        const float* y = t.bins + 7 * d * stride;
        float* o = out + 3 * d * stride;
#pragma omp simd
        for (int b = 0; b < nb; b++)
            bin_terms(y + 7 * b, t.powers[N_POWERS * b + POW_INV_WIDTH], re[b], im[b], re[b + 1], im[b + 1], f_re, f_im,
                      f2, o + 3 * b);
    }
}

}  // namespace gwsl

namespace gwsl {

// marginalise for a fixed number of nodes N, in the form for one thread: the Cholesky factor of each block in packed
// storage with the reciprocals of its diagonal, and the three right-hand sides (g, v, w) solved in one pass. The same
// arithmetic as marginalise. Table is Tables, or ExactTables for the exact likelihood of the refits (exact.h), whose
// moments and prior variances are in double precision.
template <int N, class Table, class Moment>
GWSL_HD double marginalise_nodes(const Table& t, const Moment* moments) {
    // the form of the CPU: each block (detector, amplitude or phase) factorised and solved in turn in double
    // precision, the factor in packed storage with the reciprocals of its diagonal and the three right-hand sides
    // solved together
    constexpr int P = N * (N + 1) / 2, PER = 3 * N + P;
    const double z_re = moments[0], z_im = moments[1], h = moments[2];
    const double az = sqrt(z_re * z_re + z_im * z_im);
    const double log_l0 = log_i0_double(az) - 0.5 * h;
    const double u_re = z_re / az, u_im = z_im / az;
    const double r = i1_over_i0_double(az), r_prime = 1.0 - r / az - r * r;
    double uvv = 0.0, uvw = 0.0, uww = 0.0, uvg = 0.0, uwg = 0.0, gg = 0.0, log_det = 0.0;
    double xg[2 * MAX_DETECTORS][N], xv[2 * MAX_DETECTORS][N], xw[2 * MAX_DETECTORS][N];
    for (int d = 0; d < t.n_detectors; d++) {
        const Moment* m = moments + 3 + d * PER;
        const Moment* gram = m + 3 * N;
        for (int part = 0; part < 2; part++) {
            const int blk = 2 * d + part;
            double g[N], v[N], w[N], L[P], inv[N];
            for (int k = 0; k < N; k++) {
                const double a_re = u_re * m[k] + u_im * m[N + k], a_im = u_re * m[N + k] - u_im * m[k];
                w[k] = part == 0 ? a_re : a_im;
                v[k] = part == 0 ? a_im : -a_re;
                g[k] = part == 0 ? r * a_re - m[2 * N + k] : r * a_im;
            }
            for (int i = 0, src = 0; i < N; i++)
                for (int j = i; j < N; j++, src++) L[j * (j + 1) / 2 + i] = gram[src];
            for (int k = 0; k < N; k++) L[k * (k + 1) / 2 + k] += (double)t.inverse_variances[blk * N + k];
            double det = 1.0;
            for (int j = 0; j < N; j++) {
                double a = L[j * (j + 1) / 2 + j];
                for (int k = 0; k < j; k++) a -= L[j * (j + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
                if (!(a > 0.0)) return log_l0;
                const double l = sqrt(a);
                L[j * (j + 1) / 2 + j] = l;
                inv[j] = 1.0 / l;
                det *= l;
                for (int i = j + 1; i < N; i++) {
                    double b = L[i * (i + 1) / 2 + j];
                    for (int k = 0; k < j; k++) b -= L[i * (i + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
                    L[i * (i + 1) / 2 + j] = b * inv[j];
                }
            }
            log_det += 2.0 * log(det);
            for (int i = 0; i < N; i++) {
                double a1 = g[i], a2 = v[i], a3 = w[i];
                for (int k = 0; k < i; k++) {
                    const double lk = L[i * (i + 1) / 2 + k];
                    a1 -= lk * xg[blk][k];
                    a2 -= lk * xv[blk][k];
                    a3 -= lk * xw[blk][k];
                }
                xg[blk][i] = a1 * inv[i];
                xv[blk][i] = a2 * inv[i];
                xw[blk][i] = a3 * inv[i];
            }
            for (int i = N - 1; i >= 0; i--) {
                double a1 = xg[blk][i], a2 = xv[blk][i], a3 = xw[blk][i];
                for (int k = i + 1; k < N; k++) {
                    const double lk = L[k * (k + 1) / 2 + i];
                    a1 -= lk * xg[blk][k];
                    a2 -= lk * xv[blk][k];
                    a3 -= lk * xw[blk][k];
                }
                xg[blk][i] = a1 * inv[i];
                xv[blk][i] = a2 * inv[i];
                xw[blk][i] = a3 * inv[i];
            }
            for (int k = 0; k < N; k++) {
                gg += g[k] * xg[blk][k];
                uvv += v[k] * xv[blk][k];
                uvw += v[k] * xw[blk][k];
                uww += w[k] * xw[blk][k];
                uvg += v[k] * xg[blk][k];
                uwg += w[k] * xg[blk][k];
            }
        }
    }
    const double c0 = r / az, c1 = r_prime;
    const double k00 = 1.0 - c0 * uvv, k01 = -c0 * uvw, k10 = -c1 * uvw, k11 = 1.0 - c1 * uww;
    const double det_k = k00 * k11 - k01 * k10;
    const double r0 = c0 * uvg, r1 = c1 * uwg;
    const double y0 = (k11 * r0 - k01 * r1) / det_k, y1 = (-k10 * r0 + k00 * r1) / det_k;
    double worst = 0.0;
    for (int blk = 0; blk < 2 * t.n_detectors; blk++)
        for (int k = 0; k < N; k++)
            worst = fmax(worst, fabs(xg[blk][k] + xv[blk][k] * y0 + xw[blk][k] * y1) * t.inverse_sigmas[blk * N + k]);
    const double out = log_l0 + 0.5 * (gg + uvg * y0 + uwg * y1)
                     - 0.5 * ((double)t.log_variance_sum + log_det + log(fmax(det_k, 1e-30)));
    const bool ok = det_k > 0.0 && worst < t.calibration_shift_max && isfinite(out);
    return ok ? out : log_l0;
}

}  // namespace gwsl



namespace gwsl {

// marginalise with the specialised form where there is one
GWSL_HD float marginalise_fast(const Tables& t, const float* moments) {
    if (t.n_nodes == 10) return marginalise_nodes<10>(t, moments);
    return marginalise(t, moments);
}

}  // namespace gwsl

namespace gwsl {

// The powers of f of every edge, for the fast form (n_edges * N_POWERS floats)
inline void fill_powers(Tables& t, float* out) {
    for (int e = 0; e < t.n_edges; e++) {
        edge_powers(t.edges[4 * e], out + N_POWERS * e);
        out[N_POWERS * e + POW_INV_WIDTH] = e < t.n_bins ? 1.0f / t.widths[e] : 0.0f;
    }
    t.powers = out;
}

// Step 1 in the form for one thread: the active edges in a loop that vectorises; the edges above the fiducial's
// cutoff have no weight in the bins or in the linear-free shift. Returns the sum of the edges' terms of the shift.
inline float edges_fast(const Tables& t, const Waveform& w, float* out) {
    const MassPowers m = mass_powers(w.model.bbh);
    float sum = 0.0f;
    if (w.tidal) {
#pragma omp simd reduction(+ : sum)
        for (int e = 0; e < t.n_active; e++) {
            float amplitude, phase;
            nrtidal_fast(w.model, m, t.powers + N_POWERS * e, &amplitude, &phase);
            out[2 * e] = amplitude * t.inv_scale * t.edges[4 * e + 1];
            out[2 * e + 1] = phase - t.edges[4 * e + 2];
            sum += t.edges[4 * e + 3] * out[2 * e + 1];
        }
    } else {
#pragma omp simd reduction(+ : sum)
        for (int e = 0; e < t.n_active; e++) {
            float amplitude, phase;
            phenomd_fast(w.model.bbh, m, t.powers + N_POWERS * e, &amplitude, &phase);
            out[2 * e] = amplitude * t.inv_scale * t.edges[4 * e + 1];
            out[2 * e + 1] = phase - t.edges[4 * e + 2];
            sum += t.edges[4 * e + 3] * out[2 * e + 1];
        }
    }
    return sum;
}

}  // namespace gwsl

namespace gwsl {

// The calibration marginal split by block, for the GPU, where each block is on its own thread of a warp: the block's
// factorisation and solves (block_solve), the sums of the blocks combined across the threads, then each block's part of
// the validity bound (block_worst). The same arithmetic as marginalise_nodes.
struct BlockSums {
    float uvv, uvw, uwv, uww, uvg, uwg, gg, log_diag;
    bool positive;
};

template <int N>
GWSL_HD BlockSums block_solve(const Tables& t, const float* moments, int blk, float r, float u_re, float u_im,
                              float* xg, float* xv, float* xw) {
    constexpr int P = N * (N + 1) / 2, PER = 3 * N + P;
    const int d = blk >> 1, part = blk & 1;
    const float* m = moments + 3 + d * PER;
    const float* gram = m + 3 * N;
    float g[N], v[N], w[N], L[P], inv[N];
    for (int k = 0; k < N; k++) {
        float a_re = u_re * m[k] + u_im * m[N + k], a_im = u_re * m[N + k] - u_im * m[k];
        w[k] = part == 0 ? a_re : a_im;
        v[k] = part == 0 ? a_im : -a_re;
        g[k] = part == 0 ? r * a_re - m[2 * N + k] : r * a_im;
    }
    for (int i = 0, src = 0; i < N; i++)
        for (int j = i; j < N; j++, src++) L[j * (j + 1) / 2 + i] = gram[src];
    const float* inv_s2 = t.inverse_variances + blk * N;
    for (int k = 0; k < N; k++) L[k * (k + 1) / 2 + k] += inv_s2[k];
    BlockSums s = {0, 0, 0, 0, 0, 0, 0, 0, true};
    float prod = 1.0f;
    for (int j = 0; j < N; j++) {
        float a = L[j * (j + 1) / 2 + j];
        for (int k = 0; k < j; k++) a -= L[j * (j + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
        if (!(a > 0.0f)) {
            s.positive = false;
            a = 1.0f;
        }
        float l = sqrtf(a);
        inv[j] = 1.0f / l;
        prod *= l;
        for (int i = j + 1; i < N; i++) {
            float b = L[i * (i + 1) / 2 + j];
            for (int k = 0; k < j; k++) b -= L[i * (i + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
            L[i * (i + 1) / 2 + j] = b * inv[j];
        }
    }
    s.log_diag = logf(prod);
    for (int i = 0; i < N; i++) {
        float a1 = g[i], a2 = v[i], a3 = w[i];
        for (int k = 0; k < i; k++) {
            float lk = L[i * (i + 1) / 2 + k];
            a1 -= lk * xg[k];
            a2 -= lk * xv[k];
            a3 -= lk * xw[k];
        }
        xg[i] = a1 * inv[i];
        xv[i] = a2 * inv[i];
        xw[i] = a3 * inv[i];
    }
    for (int i = N - 1; i >= 0; i--) {
        float a1 = xg[i], a2 = xv[i], a3 = xw[i];
        for (int k = i + 1; k < N; k++) {
            float lk = L[k * (k + 1) / 2 + i];
            a1 -= lk * xg[k];
            a2 -= lk * xv[k];
            a3 -= lk * xw[k];
        }
        xg[i] = a1 * inv[i];
        xv[i] = a2 * inv[i];
        xw[i] = a3 * inv[i];
    }
    for (int k = 0; k < N; k++) {
        s.uvv += v[k] * xv[k];
        s.uvw += v[k] * xw[k];
        s.uwv += w[k] * xv[k];
        s.uww += w[k] * xw[k];
        s.uvg += v[k] * xg[k];
        s.uwg += w[k] * xg[k];
        s.gg += g[k] * xg[k];
    }
    return s;
}

template <int N>
GWSL_HD float block_worst(const Tables& t, int blk, const float* xg, const float* xv, const float* xw, float y0,
                          float y1) {
    float worst = 0.0f;
    for (int k = 0; k < N; k++)
        worst = fmaxf(worst, fabsf(xg[k] + xv[k] * y0 + xw[k] * y1) * t.inverse_sigmas[blk * N + k]);
    return worst;
}

}  // namespace gwsl

namespace gwsl {

// ------------------------------------------------------------------------------ the calibration in a local basis
// The spline basis S of the calibration (gwsl.calibration.spline_basis: bilby's not-a-knot cubic spline through the
// values at n nodes equally spaced in log f) is S = B A^-1, where B are the n cubic B-splines on the knots at the nodes
// without the second and the second-to-last (four times at each end), and A is B at the nodes. In the coefficients
// c = A^-1 x of the B-splines, four functions do not vanish in a bin, so the sums over the bins of a detector are a band
// of width 3, and so is each block of the marginal (marginalise_nodes) in these coordinates:
//     D = B^T H B + A^T Sigma^-1 A = A^T M A,
// with A a band of width 2 and the right-hand sides mapped by A^T. Then g^T M^-1 g = g_B^T D^-1 g_B, ln det M =
// ln det D - 2 ln |det A|, and the shift of the node values, whose size the validity bound checks, is x = A D^-1 g_B.
constexpr int BAND = 4;             // the B-splines that do not vanish at a frequency
constexpr int LOCAL_SUMS = 8;       // the sums of a B-spline j: B^T z (Re, Im), B^T h, (unused), (B^T H B)_(j, j .. j + 3)

struct LocalCalibration {
    std::vector<int> first;         // (n_detectors, n_bins): the first B-spline that does not vanish in the bin
    std::vector<float> weights;     // (n_detectors, n_bins, BAND): the B-splines first .. first + 3 at the bin
    float precision[MAX_DETECTORS][2][MAX_NODES][BAND];   // A^T Sigma^-1 A of each block: (j, j + k), k = 0 .. 3
    float node_map[MAX_DETECTORS][2][MAX_NODES][5];       // A_(k, k - 2 .. k + 2) / sigma_k
    float log_variance_sum;         // ln det Sigma - 2 n_blocks ln |det A|
};

// The cubic B-splines at x that do not vanish there (the last interval includes its end; x outside the knots
// extrapolates the end intervals, as the spline does); returns the first of them
inline int bsplines_at(const double* knots, int n, double x, double* out) {
    int mu = 3;
    while (mu < n - 1 && x >= knots[mu + 1]) mu++;
    out[0] = 1.0;
    for (int d = 1; d <= 3; d++) {                 // de Boor's recursion
        double saved = 0.0;
        for (int r = 0; r < d; r++) {
            double right = knots[mu + r + 1] - x, left = x - knots[mu + 1 + r - d], q = out[r] / (right + left);
            out[r] = saved + right * q;
            saved = left * q;
        }
        out[d] = saved;
    }
    return mu - 3;
}

// The tables of the local basis from those of the likelihood (on the host, after finish_tables); false if the basis
// of the tables is not such a spline (then the node basis is used)
inline bool local_calibration(const Tables& t, LocalCalibration& out) {
    const int n = t.n_nodes, nb = t.n_active - 1;
    if (n < 5 || n > MAX_NODES) return false;
    double knots[MAX_NODES + 4], A[MAX_NODES][MAX_NODES] = {}, values[BAND];
    for (int i = 0; i < 4; i++) {
        knots[i] = 0.0;
        knots[n + i] = (double)(n - 1);
    }
    for (int i = 4; i < n; i++) knots[i] = (double)(i - 2);
    for (int k = 0; k < n; k++) {                  // the nodes are at 0 .. n - 1 in these units
        int j0 = bsplines_at(knots, n, (double)k, values);
        for (int i = 0; i < BAND; i++) A[k][j0 + i] = values[i];
        for (int j = 0; j < n; j++)
            if ((j < k - 2 || j > k + 2) && A[k][j] != 0.0) return false;
    }
    out.first.assign((size_t)t.n_detectors * t.n_bins, 0);
    out.weights.assign((size_t)t.n_detectors * t.n_bins * BAND, 0.0f);
    for (int d = 0; d < t.n_detectors; d++)
        for (int b = 0; b < nb; b++) {
            const float* s = t.basis + ((size_t)d * t.n_bins + b) * n;
            double x = 0.0, B[MAX_NODES];
            for (int k = 0; k < n; k++) x += (double)k * (double)s[k];      // the spline through the node numbers
            int j0 = bsplines_at(knots, n, x, values);
            for (int j = 0; j < n; j++) {
                B[j] = 0.0;
                for (int k = 0; k < n; k++) B[j] += (double)s[k] * A[k][j];
                bool inside = j >= j0 && j < j0 + BAND;
                if (!inside && std::fabs(B[j]) > 1e-5) return false;
                if (inside && std::fabs(B[j] - values[j - j0]) > 1e-5) return false;
            }
            out.first[(size_t)d * t.n_bins + b] = j0;
            for (int i = 0; i < BAND; i++) out.weights[((size_t)d * t.n_bins + b) * BAND + i] = (float)B[j0 + i];
        }
    double log_variances = 0.0;
    std::memset(out.precision, 0, sizeof(out.precision));
    std::memset(out.node_map, 0, sizeof(out.node_map));
    for (int d = 0; d < t.n_detectors; d++)
        for (int part = 0; part < 2; part++) {
            const float* s2 = t.variances + (2 * d + part) * n;
            for (int j = 0; j < n; j++)
                for (int l = j; l < n; l++) {
                    double p = 0.0;
                    for (int k = 0; k < n; k++) p += A[k][l] * A[k][j] / (double)s2[k];
                    if (l - j < BAND) out.precision[d][part][j][l - j] = (float)p;
                    else if (p != 0.0) return false;
                }
            for (int k = 0; k < n; k++) {
                log_variances += std::log((double)s2[k]);
                for (int i = 0; i < 5; i++) {
                    int j = k - 2 + i;
                    out.node_map[d][part][k][i] = (j >= 0 && j < n) ? (float)(A[k][j] / std::sqrt((double)s2[k])) : 0.0f;
                }
            }
        }
    double log_det = 0.0;                          // ln |det A|, by elimination with partial pivoting
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++)
            if (std::fabs(A[r][c]) > std::fabs(A[p][c])) p = r;
        if (A[p][c] == 0.0) return false;
        for (int j = 0; j < n; j++) std::swap(A[c][j], A[p][j]);
        log_det += std::log(std::fabs(A[c][c]));
        for (int r = c + 1; r < n; r++) {
            double f = A[r][c] / A[c][c];
            for (int j = c; j < n; j++) A[r][j] -= f * A[c][j];
        }
    }
    out.log_variance_sum = (float)(log_variances - 2.0 * (2 * t.n_detectors) * log_det);
    return true;
}

// The factorisation and the solves of one block (detector, amplitude or phase) of the marginal in the local basis, as
// block_solve in the node basis: sums are the detector's LOCAL_SUMS sums of each B-spline, precision the block's band of
// A^T Sigma^-1 A (N x BAND); xg, xv, xw receive D^-1 (g, v, w). The sums may be those of the bins before the detector's
// factor f (f_re, f_im) and |f|^2 (f2), which then multiply them here.
template <int N>
GWSL_HD BlockSums band_solve(const float* sums, const float* precision, int part, float r, float u_re, float u_im,
                             float* xg, float* xv, float* xw, float f_re = 1.0f, float f_im = 0.0f, float f2 = 1.0f) {
    float g[N], v[N], w[N], L[N][BAND], inv[N];    // L[j][k]: the element (j + k, j) of the factor
    GWSL_UNROLL
    for (int k = 0; k < N; k++) {
        const float* m = sums + LOCAL_SUMS * k;
        const float z_re = f_re * m[0] - f_im * m[1], z_im = f_re * m[1] + f_im * m[0];
        float a_re = u_re * z_re + u_im * z_im, a_im = u_re * z_im - u_im * z_re;
        w[k] = part == 0 ? a_re : a_im;
        v[k] = part == 0 ? a_im : -a_re;
        g[k] = part == 0 ? r * a_re - f2 * m[2] : r * a_im;
        GWSL_UNROLL
        for (int i = 0; i < BAND; i++) L[k][i] = f2 * m[4 + i] + precision[BAND * k + i];
    }
    BlockSums s = {0, 0, 0, 0, 0, 0, 0, 0, true};
    float prod = 1.0f;
    GWSL_UNROLL
    for (int j = 0; j < N; j++) {
        float a = L[j][0];
        GWSL_UNROLL
        for (int k = (j > 3 ? j - 3 : 0); k < j; k++) a -= L[k][j - k] * L[k][j - k];
        if (!(a > 0.0f)) {
            s.positive = false;
            a = 1.0f;
        }
        float l = sqrtf(a);
        L[j][0] = l;
        inv[j] = 1.0f / l;
        prod *= l;
        GWSL_UNROLL
        for (int i = j + 1; i < N && i < j + BAND; i++) {
            float b = L[j][i - j];
            GWSL_UNROLL
            for (int k = (i > 3 ? i - 3 : 0); k < j; k++) b -= L[k][i - k] * L[k][j - k];
            L[j][i - j] = b * inv[j];
        }
    }
    s.log_diag = logf(prod);
    GWSL_UNROLL
    for (int i = 0; i < N; i++) {
        float a1 = g[i], a2 = v[i], a3 = w[i];
        GWSL_UNROLL
        for (int k = (i > 3 ? i - 3 : 0); k < i; k++) {
            float lk = L[k][i - k];
            a1 -= lk * xg[k];
            a2 -= lk * xv[k];
            a3 -= lk * xw[k];
        }
        xg[i] = a1 * inv[i];
        xv[i] = a2 * inv[i];
        xw[i] = a3 * inv[i];
    }
    GWSL_UNROLL
    for (int i = N - 1; i >= 0; i--) {
        float a1 = xg[i], a2 = xv[i], a3 = xw[i];
        GWSL_UNROLL
        for (int k = i + 1; k < N && k < i + BAND; k++) {
            float lk = L[i][k - i];
            a1 -= lk * xg[k];
            a2 -= lk * xv[k];
            a3 -= lk * xw[k];
        }
        xg[i] = a1 * inv[i];
        xv[i] = a2 * inv[i];
        xw[i] = a3 * inv[i];
    }
    GWSL_UNROLL
    for (int k = 0; k < N; k++) {
        s.uvv += v[k] * xv[k];
        s.uvw += v[k] * xw[k];
        s.uwv += w[k] * xv[k];
        s.uww += w[k] * xw[k];
        s.uvg += v[k] * xg[k];
        s.uwg += w[k] * xg[k];
        s.gg += g[k] * xg[k];
    }
    return s;
}

// A block's part of the validity bound: the largest shift of its node values, x = A D^-1 (g + U y), in prior sigmas
template <int N>
GWSL_HD float band_worst(const float* node_map, const float* xg, const float* xv, const float* xw, float y0, float y1) {
    float c[N], worst = 0.0f;
    GWSL_UNROLL
    for (int j = 0; j < N; j++) c[j] = xg[j] + xv[j] * y0 + xw[j] * y1;
    GWSL_UNROLL
    for (int k = 0; k < N; k++) {
        float x = 0.0f;
        GWSL_UNROLL
        for (int i = 0; i < 5; i++) {
            int j = k - 2 + i;
            if (j >= 0 && j < N) x += node_map[5 * k + i] * c[j];
        }
        worst = fmaxf(worst, fabsf(x));
    }
    return worst;
}

// The log likelihood from z = sum <d | h>, sum <h | h> and the sums of the blocks (BlockSums, in the order of the
// detectors, amplitude then phase), as marginalise_nodes; worst(y0, y1) gives the largest node shift of all blocks
struct MarginalTerms {
    float log_l0, y0, y1, out;
    bool ok;                        // the expansion holds, apart from the validity bound
};

GWSL_HD MarginalTerms marginal_terms(float z_re, float z_im, float h, const BlockSums* blocks, int n_blocks,
                                     float log_variance_sum) {
    MarginalTerms m;
    const float az = sqrtf(z_re * z_re + z_im * z_im);
    m.log_l0 = log_i0(az) - 0.5f * h;
    const float r = i1_over_i0(az), r_prime = 1.0f - r / az - r * r;
    float uvv = 0.0f, uvw = 0.0f, uwv = 0.0f, uww = 0.0f, uvg = 0.0f, uwg = 0.0f, gg = 0.0f, log_diag = 0.0f;
    bool positive = true;
    for (int i = 0; i < n_blocks; i++) {
        uvv += blocks[i].uvv;
        uvw += blocks[i].uvw;
        uwv += blocks[i].uwv;
        uww += blocks[i].uww;
        uvg += blocks[i].uvg;
        uwg += blocks[i].uwg;
        gg += blocks[i].gg;
        log_diag += blocks[i].log_diag;
        positive = positive && blocks[i].positive;
    }
    const float C0 = r / az, C1 = r_prime;
    const float K00 = 1.0f - C0 * uvv, K01 = -C0 * uvw, K10 = -C1 * uwv, K11 = 1.0f - C1 * uww;
    const float det_k = K00 * K11 - K01 * K10;
    const float r0 = C0 * uvg, r1 = C1 * uwg;
    m.y0 = (K11 * r0 - K01 * r1) / det_k;
    m.y1 = (K00 * r1 - K10 * r0) / det_k;
    const float log_det = log_variance_sum + 2.0f * log_diag + logf(fmaxf(det_k, 1e-30f));
    m.out = m.log_l0 + 0.5f * (gg + uvg * m.y0 + uwg * m.y1) - 0.5f * log_det;
    m.ok = positive && det_k > 0.0f && isfinite(m.out);
    return m;
}

// The sums of the local basis of one detector over its bins (n_active - 1 of them), from the bins' contributions (3
// values each, as bins_by_detector gives them): out holds n_nodes x LOCAL_SUMS values
inline void local_sums(const Tables& t, const LocalCalibration& local, int d, const float* bins, float* out) {
    for (int i = 0; i < t.n_nodes * LOCAL_SUMS; i++) out[i] = 0.0f;
    for (int b = 0; b < t.n_active - 1; b++) {
        const float* y = bins + 3 * ((size_t)d * t.n_bins + b);
        const int j0 = local.first[(size_t)d * t.n_bins + b];
        const float* wb = &local.weights[((size_t)d * t.n_bins + b) * BAND];
        for (int i = 0; i < BAND; i++) {
            float* o = out + LOCAL_SUMS * (j0 + i);
            const float hs = wb[i] * y[2];
            o[0] += wb[i] * y[0];
            o[1] += wb[i] * y[1];
            o[2] += hs;
            for (int k = 0; i + k < BAND; k++) o[4 + k] += hs * wb[i + k];
        }
    }
}

// The marginal in the local basis on one thread, from the bins (a check of the GPU's form, which computes the same
// sums and blocks on many threads)
template <int N>
inline float marginalise_local(const Tables& t, const LocalCalibration& local, const float* bins) {
    float z_re = 0.0f, z_im = 0.0f, h = 0.0f;
    for (int d = 0; d < t.n_detectors; d++)
        for (int b = 0; b < t.n_active - 1; b++) {
            z_re += bins[3 * (d * t.n_bins + b)];
            z_im += bins[3 * (d * t.n_bins + b) + 1];
            h += bins[3 * (d * t.n_bins + b) + 2];
        }
    const float az = sqrtf(z_re * z_re + z_im * z_im), r = i1_over_i0(az);
    float sums[MAX_NODES * LOCAL_SUMS], xg[2 * MAX_DETECTORS][N], xv[2 * MAX_DETECTORS][N], xw[2 * MAX_DETECTORS][N];
    BlockSums blocks[2 * MAX_DETECTORS];
    for (int d = 0; d < t.n_detectors; d++) {
        local_sums(t, local, d, bins, sums);
        for (int part = 0; part < 2; part++)
            blocks[2 * d + part] = band_solve<N>(sums, &local.precision[d][part][0][0], part, r, z_re / az, z_im / az,
                                                 xg[2 * d + part], xv[2 * d + part], xw[2 * d + part]);
    }
    MarginalTerms m = marginal_terms(z_re, z_im, h, blocks, 2 * t.n_detectors, local.log_variance_sum);
    float worst = 0.0f;
    for (int i = 0; i < 2 * t.n_detectors; i++)
        worst = fmaxf(worst, band_worst<N>(&local.node_map[i / 2][i % 2][0][0], xg[i], xv[i], xw[i], m.y0, m.y1));
    return m.ok && worst < t.calibration_shift_max ? m.out : m.log_l0;
}

}  // namespace gwsl
