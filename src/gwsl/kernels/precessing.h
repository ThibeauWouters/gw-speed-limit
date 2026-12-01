// The binned likelihood of IMRPhenomXPHM, marginalised over the reference phase and the calibration, for one point:
// gwsl.relbin.precessing_binned_likelihood with single=True and its calibration marginal at each phase
// (gwsl.calibration.phase_terms).
//
// The waveform is in double precision (xphm/xphm.h with the MSA angles, or xphm/xphm_st.h with the SpinTaylor
// angles), and so is the ratio u_k of each mode in each detector to the fiducial's at each edge of the bins; from u_k
// on, as in the JAX likelihood, everything is in single precision:
//
//   1. the edges: u_k(f) = (h_k / h'_k) (C_k / C'_k) exp(-2 pi i f (T - T')) kappa / d_L for the five modes, with C_k the
//      twist as the detector sees it (see gwsl.relbin);
//   2. the bins: the contributions of each bin to <d | R_a> for the four groups a of modes with the same m', and to the
//      Gram matrix <R_a | R_b>. The phase phi enters the likelihood as exp(i m' phi), so the Gram matrix enters only
//      through its harmonics H_k = sum_{b - a = k} <R_a | R_b>, k = 0..3: 15 real values a bin with the four z_a;
//   3. the sums over the bins, and with calibration their projections on the spline basis of each detector;
//   4. ln L on the grid of N phases from the harmonics, then, at the phases within `prune` of the largest value, the
//      Gaussian integral over the calibration of each detector (two Cholesky factorisations of the size of the spline,
//      the amplitude and the phase), and the sum over the grid. A phase more than `prune` below the largest is
//      e^(-prune) of it and does not need the calibration term.
#pragma once

#include "likelihood.h"
#include "xphm/xphm_st.h"

namespace gwsl {

constexpr int N_GROUPS = 4;               // the groups of modes with m' = 1, 2, 3, 4
constexpr int N_HARMONICS = 15;           // a bin: z_a (4 complex), H_0 (real), H_1..H_3 (complex)
constexpr int MAX_PHASES = 4096;

enum { XPHM_MSA, XPHM_SPINTAYLOR };       // the precession angles of the waveform

// The linear-free time shift of the sampling coordinates (gwsl.coordinates.linear_free_shift): the (2, 2) mode of
// IMRPhenomD at the components of the spins along the orbital angular momentum, against that of the fiducial, in
// single precision
struct LinearFree {
    const float* f_edges;           // (n_edges,)
    const float* phase;             // (n_edges,): of the fiducial
    const float* weights;           // (n_edges,): the weight of each edge in the shift, times 2 pi
    QNMTables qnm;
    float f_ref, df, shift_max;
};

GWSL_HD float precessing_shift(const LinearFree& l, int n_edges, float M_c, float q, float chi_1, float chi_2) {
    if (l.shift_max <= 0.0f) return 0.0f;
    const PhenomD w = phenomd_setup(M_c, q, chi_1, chi_2, l.f_ref, l.df, l.qnm);
    float sum = 0.0f;
    for (int e = 0; e < n_edges; e++) {
        float amplitude, phase;
        phenomd_amplitude_phase(w, l.f_edges[e], &amplitude, &phase);
        sum += l.weights[e] * (phase - l.phase[e]);
    }
    return fminf(fmaxf(sum / (2.0f * PI), -l.shift_max), l.shift_max);
}

// The tables of a fiducial (see gwsl.kernels.precessing_binned_likelihood for their layout)
struct PrecessingTables {
    int n_detectors, n_edges, n_bins, n_nodes, n_phase, waveform;
    double f_ref, gmst;
    const double* f_edges;          // (n_edges,)
    const double* geometry;         // (n_detectors, 13): the response tensor, the vertex [m], the fiducial's T' - t_trigger
    const double* weights;          // (n_detectors, 5, n_edges, 2): kappa / (h'_k C'_k), zero where h'_k is
    const float* widths;            // (n_bins,)
    const float* a0;                // (n_detectors, 5, n_bins, 2): A0 / kappa
    const float* a1;
    const float* b0;                // (n_detectors, 5, 5, n_bins, 2): B0 / kappa^2
    const float* b1;
    const float* b2;
    const float* basis;             // (n_detectors, n_bins, n_nodes): the calibration spline at the centres of the bins
    const float* variances;         // (n_detectors, 2 n_nodes): of the amplitude and of the phase at the nodes
    const float* phasors;           // (n_phase, 4, 2): exp(i m phi) at each phase of the grid
    float prune, calibration_shift_max;
    xphm::SpinTaylorSettings spintaylor;
    LinearFree linear_free;
};

// A point: the physical parameters of the waveform and the detectors (t_c with its linear-free shift)
struct PrecessingPoint {
    double m_1, m_2, chi_1[3], chi_2[3], iota, d_L, ra, dec, psi, t_c;
};

// The memory of one thread
struct PrecessingWorkspace {
    float* u;                       // (n_detectors, 5, n_edges, 2)
    float* bins;                    // (n_bins, N_HARMONICS) of one detector
    float* sums;                    // (n_detectors, N_HARMONICS + 15 n_nodes + 7 n_nodes (n_nodes + 1) / 2)
    float* log_l;                   // (n_phase,)
    xphm::NodeSlots slots;          // the nodes of the SpinTaylor angles
};

GWSL_HD int precessing_sums_size(const PrecessingTables& t) {
    const int n = t.n_nodes;
    return N_HARMONICS + (n > 0 ? 15 * n + 7 * n * (n + 1) / 2 : 0);
}

// The floats and doubles of the workspace of one thread
GWSL_HD int precessing_floats(const PrecessingTables& t) {
    return t.n_detectors * 5 * t.n_edges * 2 + t.n_bins * N_HARMONICS + t.n_detectors * precessing_sums_size(t)
         + t.n_phase;
}

GWSL_HD long precessing_doubles(const PrecessingTables& t, int capacity) {
    return t.waveform == XPHM_SPINTAYLOR ? 2L * capacity * (1 + xphm::NODE + xphm::NODE_T) : 0;
}

GWSL_HD PrecessingWorkspace precessing_workspace(const PrecessingTables& t, float* f, double* d, int capacity) {
    PrecessingWorkspace w;
    w.u = f;
    w.bins = w.u + t.n_detectors * 5 * t.n_edges * 2;
    w.sums = w.bins + t.n_bins * N_HARMONICS;
    w.log_l = w.sums + t.n_detectors * precessing_sums_size(t);
    w.slots = {{d, d + capacity},
               {d + 2 * capacity, d + (2 + xphm::NODE) * capacity},
               {d + (2 + 2 * xphm::NODE) * capacity, d + (2 + 2 * xphm::NODE + xphm::NODE_T) * capacity},
               capacity};
    return w;
}

// The antenna patterns and time delay of detector d, in double precision (gwsl.detectors.response)
GWSL_HD void response_double(const double* geometry, double ra, double dec, double psi, double gmst, double* f_plus,
                             double* f_cross, double* delay) {
    const double* tensor = geometry;
    const double* vertex = geometry + 9;
    const double phi = ra - gmst, theta = M_PI / 2.0 - dec;
    const double u[3] = {cos(phi) * cos(theta), cos(theta) * sin(phi), -sin(theta)};
    const double v[3] = {-sin(phi), cos(phi), 0.0};
    double m[3], n[3];
    for (int i = 0; i < 3; i++) {
        m[i] = -u[i] * sin(psi) - v[i] * cos(psi);
        n[i] = -u[i] * cos(psi) + v[i] * sin(psi);
    }
    *f_plus = *f_cross = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            *f_plus += tensor[3 * i + j] * (m[i] * m[j] - n[i] * n[j]);
            *f_cross += tensor[3 * i + j] * (m[i] * n[j] + n[i] * m[j]);
        }
    const double direction[3] = {sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)};
    *delay = -(direction[0] * vertex[0] + direction[1] * vertex[1] + direction[2] * vertex[2]) / 299792458.0;
}

// --------------------------------------------------------------------------------------------- step 1: the edges
// The ratios u of the modes at the edges, in every detector; false where the point has no waveform
GWSL_HD bool precessing_edges(const PrecessingTables& t, const PrecessingPoint& p, const PrecessingWorkspace& ws) {
    xphm::XPHM msa;
    xphm::XPHMST st;
    if (t.waveform == XPHM_SPINTAYLOR) {
        int status;
        status = xphm::xphm_st_setup(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, t.spintaylor, ws.slots, &st);
        if (status != xphm::VALID) return false;
    } else {
        xphm::xphm_setup(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, &msa);
    }
    double f_plus[MAX_DETECTORS], f_cross[MAX_DETECTORS], dt[MAX_DETECTORS];
    const double gmst = t.gmst + (double)OMEGA_EARTH * p.t_c;
    for (int d = 0; d < t.n_detectors; d++) {
        double delay;
        response_double(t.geometry + 13 * d, p.ra, p.dec, p.psi, gmst, &f_plus[d], &f_cross[d], &delay);
        dt[d] = p.t_c + delay - t.geometry[13 * d + 12];
    }
    const double inv_d = 1.0 / p.d_L;
    for (int e = 0; e < t.n_edges; e++) {
        const double f = t.f_edges[e];
        xphm::Complex h[xphm::N_MODES], tp[xphm::N_MODES], tx[xphm::N_MODES];
        if (t.waveform == XPHM_SPINTAYLOR) xphm::xphm_st_pieces(st, f, h, tp, tx);
        else xphm::xphm_pieces(msa, f, h, tp, tx);
        for (int d = 0; d < t.n_detectors; d++) {
            const xphm::Complex rotation = xphm::phasor(-2.0 * M_PI * f * dt[d]);
            for (int k = 0; k < xphm::N_MODES; k++) {
                const double* w = t.weights + 2 * ((size_t)(d * xphm::N_MODES + k) * t.n_edges + e);
                const xphm::Complex c = {f_plus[d] * tp[k].re + f_cross[d] * tx[k].re,
                                         f_plus[d] * tp[k].im + f_cross[d] * tx[k].im};
                const xphm::Complex v = xphm::cmul(xphm::cmul(xphm::cmul(h[k], c), xphm::Complex{w[0] * inv_d, w[1] * inv_d}),
                                                   rotation);
                float* out = ws.u + 2 * ((size_t)(d * xphm::N_MODES + k) * t.n_edges + e);
                out[0] = (float)v.re;
                out[1] = (float)v.im;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------- step 2: the bins
// The group (m' - 1) of each mode (2, 1), (2, 2), (3, 2), (3, 3), (4, 4)
GWSL_HD int mode_group(int k) {
    return k == 0 ? 0 : (k <= 2 ? 1 : k - 1);
}

// The harmonics of bin b of detector d: Re z_a, Im z_a (a = 0..3), H_0, then Re H_k, Im H_k (k = 1..3)
GWSL_HD void precessing_bin(const PrecessingTables& t, const PrecessingWorkspace& ws, int d, int b, float* out) {
    const int E = t.n_edges, B = t.n_bins;
    const float inv_width = 1.0f / t.widths[b];
    float u0[5][2], u1[5][2];
    for (int k = 0; k < 5; k++) {
        const float* lo = ws.u + 2 * ((size_t)(d * 5 + k) * E + b);
        const float* hi = lo + 2;
        u0[k][0] = 0.5f * (hi[0] + lo[0]);
        u0[k][1] = 0.5f * (hi[1] + lo[1]);
        u1[k][0] = (hi[0] - lo[0]) * inv_width;
        u1[k][1] = (hi[1] - lo[1]) * inv_width;
    }
    for (int c = 0; c < N_HARMONICS; c++) out[c] = 0.0f;
    // z_k = u0 A0 + u1 A1 (gwsl.relbin: no conjugate)
    for (int k = 0; k < 5; k++) {
        const float* p0 = t.a0 + 2 * ((size_t)(d * 5 + k) * B + b);
        const float* p1 = t.a1 + 2 * ((size_t)(d * 5 + k) * B + b);
        const int g = mode_group(k);
        out[2 * g] += u0[k][0] * p0[0] - u0[k][1] * p0[1] + u1[k][0] * p1[0] - u1[k][1] * p1[1];
        out[2 * g + 1] += u0[k][0] * p0[1] + u0[k][1] * p0[0] + u1[k][0] * p1[1] + u1[k][1] * p1[0];
    }
    // g_kl = conj(u0_k) u0_l B0 + conj(u0_k) u1_l B1 + conj(u1_k) u0_l B1 + conj(u1_k) u1_l B2, Hermitian, so the pairs
    // with group(l) >= group(k) give the harmonics
    auto cj = [](const float* a, const float* b, float* o) {        // conj(a) b
        o[0] = a[0] * b[0] + a[1] * b[1];
        o[1] = a[0] * b[1] - a[1] * b[0];
    };
    for (int k = 0; k < 5; k++)
        for (int l = 0; l < 5; l++) {
            const int dk = mode_group(l) - mode_group(k);
            if (dk < 0) continue;
            const size_t o = 2 * (((size_t)(d * 5 + k) * 5 + l) * B + b);
            float p[4][2], s[2] = {0.0f, 0.0f};
            cj(u0[k], u0[l], p[0]);
            cj(u0[k], u1[l], p[1]);
            cj(u1[k], u0[l], p[2]);
            cj(u1[k], u1[l], p[3]);
            const float* m[4] = {t.b0 + o, t.b1 + o, t.b1 + o, t.b2 + o};
            for (int i = 0; i < 4; i++) {
                s[0] += p[i][0] * m[i][0] - p[i][1] * m[i][1];
                s[1] += p[i][0] * m[i][1] + p[i][1] * m[i][0];
            }
            if (dk == 0) {
                out[8] += s[0];
            } else {
                out[7 + 2 * dk] += s[0];
                out[8 + 2 * dk] += s[1];
            }
        }
}

// ------------------------------------------------------------------------------------------- step 3: the sums
// The sums of detector d: the harmonics over the bins (N_HARMONICS); with calibration then, for each node j, the
// projections of z_a (8) and of the harmonics of H (7) on the spline, and for each pair of nodes j <= k those of H (7)
GWSL_HD void precessing_sums(const PrecessingTables& t, const PrecessingWorkspace& ws, int d, float* out) {
    const int n = t.n_nodes, size = precessing_sums_size(t);
    for (int i = 0; i < size; i++) out[i] = 0.0f;
    for (int b = 0; b < t.n_bins; b++) {
        float* h = ws.bins + (size_t)b * N_HARMONICS;
        precessing_bin(t, ws, d, b, h);
        for (int c = 0; c < N_HARMONICS; c++) out[c] += h[c];
        if (n == 0) continue;
        const float* s = t.basis + ((size_t)d * t.n_bins + b) * n;
        float* y = out + N_HARMONICS;
        float* q = y + 15 * n;
        for (int j = 0; j < n; j++) {
            for (int c = 0; c < 8; c++) y[15 * j + c] += s[j] * h[c];
            for (int c = 0; c < 7; c++) y[15 * j + 8 + c] += s[j] * h[8 + c];
        }
        for (int j = 0, r = 0; j < n; j++)
            for (int k = j; k < n; k++, r++) {
                const float sjk = s[j] * s[k];
                for (int c = 0; c < 7; c++) q[7 * r + c] += sjk * h[8 + c];
            }
    }
}

// --------------------------------------------------------------------------------------------- step 4: the phases
// Re(sum_a z_a e_a) - (H_0 + 2 Re sum_k H_k e_k) / 2 at the phase with exp(i m phi) = e[m - 1]
GWSL_HD float phase_value(const float* h, const float* e) {
    float v = -0.5f * h[8];
    for (int a = 0; a < 4; a++) v += h[2 * a] * e[2 * a] - h[2 * a + 1] * e[2 * a + 1];
    for (int k = 1; k < 4; k++) v -= h[7 + 2 * k] * e[2 * (k - 1)] - h[8 + 2 * k] * e[2 * (k - 1) + 1];
    return v;
}

// The calibration term of detector d at the phase e (gwsl.calibration.phase_terms), 0 where the expansion is not
// valid
GWSL_HD float calibration_term(const PrecessingTables& t, const float* sums, int d, const float* e) {
    const int n = t.n_nodes;
    const float* y = sums + N_HARMONICS;
    const float* q = y + 15 * n;
    float z_re[MAX_NODES], z_im[MAX_NODES], hh[MAX_NODES], h[MAX_NODES * MAX_NODES];
    for (int j = 0; j < n; j++) {
        const float* yj = y + 15 * j;
        float re = 0.0f, im = 0.0f;
        for (int a = 0; a < 4; a++) {
            re += yj[2 * a] * e[2 * a] - yj[2 * a + 1] * e[2 * a + 1];
            im += yj[2 * a] * e[2 * a + 1] + yj[2 * a + 1] * e[2 * a];
        }
        z_re[j] = re;
        z_im[j] = im;
        float v = yj[8];
        for (int k = 1; k < 4; k++) v += 2.0f * (yj[7 + 2 * k] * e[2 * (k - 1)] - yj[8 + 2 * k] * e[2 * (k - 1) + 1]);
        hh[j] = v;
    }
    for (int j = 0, r = 0; j < n; j++)
        for (int k = j; k < n; k++, r++) {
            const float* qr = q + 7 * r;
            float v = qr[0];
            for (int m = 1; m < 4; m++) v += 2.0f * (qr[2 * m - 1] * e[2 * (m - 1)] - qr[2 * m] * e[2 * (m - 1) + 1]);
            h[j * n + k] = h[k * n + j] = v;
        }
    float out = 0.0f;
    bool ok = true;
    for (int block = 0; block < 2; block++) {
        const float* s2 = t.variances + (size_t)d * 2 * n + block * n;
        float l[MAX_NODES * MAX_NODES], g[MAX_NODES], x[MAX_NODES];
        for (int i = 0; i < n * n; i++) l[i] = h[i];
        for (int j = 0; j < n; j++) {
            l[j * n + j] += 1.0f / s2[j];
            g[j] = block == 0 ? z_re[j] - hh[j] : -z_im[j];
        }
        if (!cholesky(l, n)) return 0.0f;
        float quad = 0.0f, log_det = 0.0f, log_s2 = 0.0f;
        for (int i = 0; i < n; i++) {           // x = L^-1 g
            float v = g[i];
            for (int k = 0; k < i; k++) v -= l[i * n + k] * x[k];
            x[i] = v / l[i * n + i];
            quad += x[i] * x[i];
            log_det += logf(l[i * n + i]);
            log_s2 += logf(s2[i]);
        }
        out += 0.5f * quad - log_det - 0.5f * log_s2;
        for (int i = n - 1; i >= 0; i--) {      // the shift L^-T x, against the bound of the expansion
            float v = x[i];
            for (int k = i + 1; k < n; k++) v -= l[k * n + i] * x[k];
            x[i] = v / l[i * n + i];
            ok = ok && fabsf(x[i]) / sqrtf(s2[i]) < t.calibration_shift_max;
        }
    }
    return ok && out == out && fabsf(out) < INFINITY ? out : 0.0f;
}

// The log likelihood of a point; -inf where it has no waveform
GWSL_HD float precessing_log_likelihood(const PrecessingTables& t, const PrecessingPoint& p,
                                        const PrecessingWorkspace& ws) {
    if (!precessing_edges(t, p, ws)) return -INFINITY;
    const int size = precessing_sums_size(t);
    float total[N_HARMONICS];
    for (int c = 0; c < N_HARMONICS; c++) total[c] = 0.0f;
    for (int d = 0; d < t.n_detectors; d++) {
        float* s = ws.sums + (size_t)d * size;
        precessing_sums(t, ws, d, s);
        for (int c = 0; c < N_HARMONICS; c++) total[c] += s[c];
    }
    float top = -INFINITY;
    for (int i = 0; i < t.n_phase; i++) {
        ws.log_l[i] = phase_value(total, t.phasors + 8 * i);
        top = fmaxf(top, ws.log_l[i]);
    }
    if (t.n_nodes > 0) {
        const float keep = top - t.prune;
        for (int i = 0; i < t.n_phase; i++) {
            if (!(ws.log_l[i] > keep)) continue;
            for (int d = 0; d < t.n_detectors; d++)
                ws.log_l[i] += calibration_term(t, ws.sums + (size_t)d * size, d, t.phasors + 8 * i);
        }
        top = -INFINITY;
        for (int i = 0; i < t.n_phase; i++) top = fmaxf(top, ws.log_l[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < t.n_phase; i++) sum += expf(ws.log_l[i] - top);
    const float out = top + logf(sum) - logf((float)t.n_phase);
    return out == out && out < INFINITY ? out : -INFINITY;
}

}  // namespace gwsl
