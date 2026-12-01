// The binned likelihood of IMRPhenomXPHM, marginalised over the reference phase and the calibration, for one point:
// gwsl.relbin.precessing_binned_likelihood with single=True and its calibration marginal at each phase
// (gwsl.calibration.phase_terms).
//
// The waveform is in double precision (xphm/xphm.h with the MSA angles, or xphm/xphm_st.h with the SpinTaylor
// angles), and so is the ratio u_k of each mode in each detector to the fiducial's at each edge of the bins; from u_k
// on, as in the JAX likelihood, everything is in single precision. The computation has four steps:
//
//   1. the edges: u_k(f) = (h_k / h'_k) (C_k / C'_k) exp(-2 pi i f (T - T')) kappa / d_L for the five modes, with C_k the
//      twist as the detector sees it (see gwsl.relbin), from the powers of f of each edge made once, with nothing
//      computed above the cut of the twist (where the modes are zero), and the nodes of the SpinTaylor angles followed
//      along the edges;
//   2. the bins: the contributions of each bin to z_a = <d | R_a> for the four groups a of modes with the same m', and
//      to the Gram matrix <R_a | R_b>. The phase phi enters as exp(i m' phi), so the Gram matrix enters only through
//      its harmonics G_k = sum_{b - a = k} <R_a | R_b>, k = 0..3 (with G_1..3 counted twice, for their conjugates):
//      15 real values a bin;
//   3. the sums: over the bins, and with calibration their projections on the spline of each detector. The spline is a
//      cubic in each interval between its nodes, S_bj = sum_m phi_m(b) K1[i][m][j] with the four functions phi of the
//      place of bin b in its interval i, so that a sum of S_j v over the bins is a sum of the moments of v with the
//      four phi in each interval, and a sum of S_j S_k v one of the moments with the ten products of two phi;
//   4. the phases: ln L on the grid of N phases from the harmonics, then, at the phases within `prune` of the largest
//      value (e^(-prune) of it beyond), the Gaussian integral over the calibration of each detector, two Cholesky
//      factorisations of the size of the spline (the amplitude and the phase), and the sum over the grid.
#pragma once

#include "likelihood.h"
#include "xphm/edge32.h"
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
    const float* phi;               // (n_detectors, n_bins, 4): the functions of the place of each bin in its interval
    const float* range;             // (n_detectors, n_nodes): the first bin of each interval, and the end of the last
    const float* k1;                // (n_nodes - 1, 4, n_nodes): S_bj = sum_m phi_m(b) K1[i][m][j]
    const float* kk;                // (n_nodes - 1, 10, n_pairs): S_bj S_bk = sum_(m <= m') phi_m phi_m' KK[i][mm'][jk]
    const float* variances;         // (n_detectors, 2 n_nodes): of the amplitude and of the phase at the nodes
    const float* phasors;           // (n_phase, 4, 2): exp(i m phi) at each phase of the grid
    const double* powers;           // (n_edges, xphm::EDGE_POWERS): the powers of f of each edge
    const float* weights32;         // the weights in single precision (the GPU's edges)
    const float* pre;               // (n_detectors, 2, PRE): the prior's terms of each block of the calibration (the GPU)
    float prune, calibration_shift_max;
    xphm::SpinTaylorSettings spintaylor;
    LinearFree linear_free;
};

// A point: the physical parameters of the waveform and the detectors (t_c with its linear-free shift)
struct PrecessingPoint {
    double m_1, m_2, chi_1[3], chi_2[3], iota, d_L, ra, dec, psi, t_c;
};

constexpr int N_PHI = 4, N_PHI_PAIRS = 10;    // the functions of the place in an interval, and their products
constexpr int N_MOMENTS = N_PHI * N_HARMONICS + N_PHI_PAIRS * 7;   // the moments of an interval

GWSL_HD int n_pairs(const PrecessingTables& t) {
    return t.n_nodes * (t.n_nodes + 1) / 2;
}

// The sums of one detector: the harmonics over the bins (N_HARMONICS); with calibration then the projections of the z_a
// on the spline (8 a node), those of the G_k (7 a node), and those of the G_k on the products of two nodes j <= k (7 a
// pair)
GWSL_HD int precessing_sums_size(const PrecessingTables& t) {
    return N_HARMONICS + (t.n_nodes > 0 ? 15 * t.n_nodes + 7 * n_pairs(t) : 0);
}

// The memory of one thread
struct PrecessingWorkspace {
    float* u;                       // (n_detectors, 5, n_edges, 2)
    float* bins;                    // (n_bins, N_HARMONICS) of one detector
    float* moments;                 // (n_nodes - 1, N_MOMENTS) of one detector
    float* sums;                    // (n_detectors, precessing_sums_size)
    float* log_l;                   // (n_phase,)
    xphm::NodeSlots slots;          // the nodes of the SpinTaylor angles
};

// The floats and doubles of the workspace of one thread
GWSL_HD int precessing_floats(const PrecessingTables& t) {
    return t.n_detectors * 5 * t.n_edges * 2 + t.n_bins * N_HARMONICS + (t.n_nodes > 0 ? (t.n_nodes - 1) * N_MOMENTS : 0)
         + t.n_detectors * precessing_sums_size(t) + t.n_phase;
}

GWSL_HD long precessing_doubles(const PrecessingTables& t, int capacity) {
    return t.waveform == XPHM_SPINTAYLOR ? 2L * capacity * (1 + xphm::NODE + xphm::NODE_T) : 0;
}

GWSL_HD PrecessingWorkspace precessing_workspace(const PrecessingTables& t, float* f, double* d, int capacity) {
    PrecessingWorkspace w;
    w.u = f;
    w.bins = w.u + t.n_detectors * 5 * t.n_edges * 2;
    w.moments = w.bins + t.n_bins * N_HARMONICS;
    w.sums = w.moments + (t.n_nodes > 0 ? (t.n_nodes - 1) * N_MOMENTS : 0);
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
    const double phi = ra - gmst, theta = xphm::PI / 2.0 - dec;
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
// What the edges of a point need besides its waveform: the detectors' response, and the arrival times against the
// fiducial's
struct PrecessingExtrinsic {
    double f_plus[MAX_DETECTORS], f_cross[MAX_DETECTORS], dt[MAX_DETECTORS], inv_d;
};

// The extrinsic part of a point
GWSL_HD void precessing_extrinsic(const PrecessingTables& t, const PrecessingPoint& p, PrecessingExtrinsic* x) {
    const double gmst = t.gmst + (double)OMEGA_EARTH * p.t_c;
    for (int d = 0; d < t.n_detectors; d++) {
        double delay;
        response_double(t.geometry + 13 * d, p.ra, p.dec, p.psi, gmst, &x->f_plus[d], &x->f_cross[d], &delay);
        x->dt[d] = p.t_c + delay - t.geometry[13 * d + 12];
    }
    x->inv_d = 1.0 / p.d_L;
}

// The waveform of a point (the MSA angles in w.w with w.msa set, or the SpinTaylor angles), and its extrinsic part;
// xphm::VALID, or the status of a solve that gave no waveform (FULL: a side filled the slots; with larger slots the
// solve gives the same nodes)
GWSL_HD int precessing_setup(const PrecessingTables& t, const PrecessingPoint& p, const xphm::NodeSlots& slots,
                             xphm::XPHMST* w, PrecessingExtrinsic* x) {
    if (t.waveform == XPHM_SPINTAYLOR) {
        const int status = xphm::xphm_st_setup(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref,
                                               t.spintaylor, slots, w);
        if (status != xphm::VALID) return status;
    } else {
        xphm::xphm_setup(p.m_1, p.m_2, p.chi_1, p.chi_2, 1.0, p.iota, 0.0, t.f_ref, &w->w);
        w->msa = true;
    }
    precessing_extrinsic(t, p, x);
    return xphm::VALID;
}

// The ratios u of the five modes at edge e in every detector, to u (laid out as PrecessingWorkspace.u)
GWSL_HD void precessing_edge(const PrecessingTables& t, const xphm::XPHMST& w, const PrecessingExtrinsic& x,
                             xphm::EdgeState* state, int e, float* u) {
    const double f = t.f_edges[e];
    const double* powers = t.powers + xphm::EDGE_POWERS * e;
    xphm::Complex h[xphm::N_MODES], tp[xphm::N_MODES], tx[xphm::N_MODES];
    const bool below = xphm::xphm_st_edge(w, state, powers, h, tp, tx);
    for (int d = 0; d < t.n_detectors; d++) {
        const xphm::Complex rotation = xphm::phasor(-2.0 * xphm::PI * f * x.dt[d]);
        for (int k = 0; k < xphm::N_MODES; k++) {
            float* out = u + 2 * ((size_t)(d * xphm::N_MODES + k) * t.n_edges + e);
            if (!below) {
                out[0] = out[1] = 0.0f;
                continue;
            }
            const double* wc = t.weights + 2 * ((size_t)(d * xphm::N_MODES + k) * t.n_edges + e);
            const xphm::Complex c = {x.f_plus[d] * tp[k].re + x.f_cross[d] * tx[k].re,
                                     x.f_plus[d] * tp[k].im + x.f_cross[d] * tx[k].im};
            const xphm::Complex v = xphm::cmul(xphm::cmul(xphm::cmul(h[k], c), xphm::Complex{wc[0] * x.inv_d, wc[1] * x.inv_d}),
                                               rotation);
            out[0] = (float)v.re;
            out[1] = (float)v.im;
        }
    }
}

// precessing_edge in mixed precision (xphm/edge32.h), as the GPU computes it, in two parts: the co-precessing modes hl of
// an edge (precessing_copr32), and their twist and products with the response, the weights and the time shifts
// (precessing_twist32), with the angles of the SpinTaylor nodes (head, nodes) or of the MSA (msa, where not null)
GWSL_HD bool precessing_copr32(const xphm::Modes& modes, const xphm::ModesT<float>& modes32, double amp0, double mf_cut,
                               const xphm::MassPowers& mass, const double* powers, xphm::Cf* hl) {
    const xphm::Fq q = xphm::fq_of(mass, powers);
    if (!(q.mf <= mf_cut)) return false;        // above the cut of the twist the modes are zero
    xphm::copr32(modes, modes32, amp0, q, hl);
    return true;
}

// The response of each detector with the rotation of the polarisations in it, over d_L, in single precision
GWSL_HD void response32(const PrecessingTables& t, const xphm::Row32& c, const PrecessingExtrinsic& x, float* fp, float* fx) {
    for (int d = 0; d < t.n_detectors; d++) {
        fp[d] = (float)((x.f_plus[d] * c.c2z_d - x.f_cross[d] * c.s2z_d) * x.inv_d);
        fx[d] = (float)((x.f_plus[d] * c.s2z_d + x.f_cross[d] * c.c2z_d) * x.inv_d);
    }
}

GWSL_HD void precessing_twist32(const PrecessingTables& t, const xphm::SpinTaylorHead& head, const xphm::Nodes& nodes,
                                const xphm::Msa* msa, const xphm::Row32& c, const PrecessingExtrinsic& x,
                                const float* fp, const float* fx, const xphm::MassPowers& mass, double mf_cut,
                                const xphm::Cf* hl, int e, float* u) {
    using xphm::Cf;
    const double f = t.f_edges[e];
    const xphm::Fq q = xphm::fq_of(mass, t.powers + xphm::EDGE_POWERS * e);
    auto out = [&](int d, int k) { return u + 2 * ((size_t)(d * xphm::N_MODES + k) * t.n_edges + e); };
    if (!(q.mf <= mf_cut)) {
        for (int d = 0; d < t.n_detectors; d++)
            for (int k = 0; k < xphm::N_MODES; k++) out(d, k)[0] = out(d, k)[1] = 0.0f;
        return;
    }
    Cf rot[MAX_DETECTORS];
#pragma unroll
    for (int d = 0; d < MAX_DETECTORS; d++)
        if (d < t.n_detectors) rot[d] = xphm::phasor32(-f * x.dt[d]);
    auto put = [&](int k, Cf hp, Cf hc, const xphm::Ang32& a) {
        const Cf he = xphm::cmul(hl[k], a.e);
#pragma unroll
        for (int d = 0; d < MAX_DETECTORS; d++) {
            if (d >= t.n_detectors) break;
            const Cf C = {fp[d] * hp.re + fx[d] * hc.re, fp[d] * hp.im + fx[d] * hc.im};
            const float* wc = t.weights32 + 2 * ((size_t)(d * xphm::N_MODES + k) * t.n_edges + e);
            const Cf v = xphm::cmul(xphm::cmul(he, C), xphm::cmul(Cf{wc[0], wc[1]}, rot[d]));
            out(d, k)[0] = v.re;
            out(d, k)[1] = v.im;
        }
    };
    // (2 pi / m')^(-1/3): u at the angle frequency 2 Mf / m' from (Mf)^(-1/3)
    constexpr double scale[4] = {0.5419260701392891, 0.6827840632552957, 0.781592641796772, 0.8602540138280996};
#pragma unroll 1
    for (int mp = 1; mp <= 4; ++mp) {
        const xphm::Ang32 a = msa ? xphm::msa_angles32(*msa, q.mf, mp)
                                  : xphm::angles32(head, nodes, c, q.mf * (2.0 / mp), scale[mp - 1] * q.it,
                                                   q.inv * (0.5 * mp), mp);
        xphm::twist32(c, a, mp, [&](int k, Cf hp, Cf hc) { put(k, hp, hc, a); });
    }
}

GWSL_HD void precessing_edge32(const PrecessingTables& t, const xphm::XPHMST& w, const xphm::Row32& c,
                               const PrecessingExtrinsic& x, const xphm::MassPowers& mass, int e, float* u) {
    xphm::Cf hl[xphm::N_MODES];
    xphm::ModesT<float> modes32;
    xphm::modes_float(w.w.modes, &modes32);
    precessing_copr32(w.w.modes, modes32, w.w.amp0, w.w.mf_cut, mass, t.powers + xphm::EDGE_POWERS * e, hl);
    float fp[MAX_DETECTORS], fx[MAX_DETECTORS];
    response32(t, c, x, fp, fx);
    precessing_twist32(t, w.head, w.nodes, w.msa ? &w.w.msa : nullptr, c, x, fp, fx, mass, w.w.mf_cut, hl, e, u);
}

// The edges of a point in turn (the CPU); false where it has no waveform
GWSL_HD bool precessing_edges(const PrecessingTables& t, const PrecessingPoint& p, const PrecessingWorkspace& ws) {
    xphm::XPHMST w;
    PrecessingExtrinsic x;
    if (precessing_setup(t, p, ws.slots, &w, &x) != xphm::VALID) return false;
    xphm::EdgeState state = xphm::xphm_st_edges(w);
    for (int e = 0; e < t.n_edges; e++) precessing_edge(t, w, x, &state, e, ws.u);
    return true;
}

// ---------------------------------------------------------------------------------------------- step 2: the bins
// The group (m' - 1) of each mode (2, 1), (2, 2), (3, 2), (3, 3), (4, 4)
GWSL_HD int mode_group(int k) {
    return k == 0 ? 0 : (k <= 2 ? 1 : k - 1);
}

// The harmonics of bin b of detector d: Re z_a, Im z_a (a = 0..3), G_0, then Re 2 G_k, Im 2 G_k (k = 1..3)
GWSL_HD void precessing_bin(const PrecessingTables& t, const float* u_all, int d, int b, float* out) {
    const int E = t.n_edges, B = t.n_bins;
    const float inv_width = 1.0f / t.widths[b];
    float u0[5][2], u1[5][2];
    for (int k = 0; k < 5; k++) {
        const float* lo = u_all + 2 * ((size_t)(d * 5 + k) * E + b);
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
                out[7 + 2 * dk] += 2.0f * s[0];
                out[8 + 2 * dk] += 2.0f * s[1];
            }
        }
}

// ------------------------------------------------------------------------------------------- step 3: the sums
// Moment r of interval iv of detector d from the harmonics hb of its bins: of a harmonic with one of the four phi,
// or of a harmonic of G with a product of two phi
GWSL_HD float precessing_moment(const PrecessingTables& t, int d, const float* hb, int iv, int r) {
    const float* phi = t.phi + (size_t)d * t.n_bins * N_PHI;
    const float* range = t.range + (size_t)d * t.n_nodes;
    const int b0 = (int)range[iv], b1 = (int)range[iv + 1];
    float s = 0.0f;
    if (r < N_PHI * N_HARMONICS) {
        const int f = r / N_HARMONICS, c = r % N_HARMONICS;
        for (int b = b0; b < b1; b++) s += phi[b * N_PHI + f] * hb[(size_t)b * N_HARMONICS + c];
    } else {
        const int c = 8 + (r - N_PHI * N_HARMONICS) % 7;
        int f = 0, rest = (r - N_PHI * N_HARMONICS) / 7;
        while (rest >= N_PHI - f) rest -= N_PHI - f++;
        const int f2 = f + rest;
        for (int b = b0; b < b1; b++) s += phi[b * N_PHI + f] * phi[b * N_PHI + f2] * hb[(size_t)b * N_HARMONICS + c];
    }
    return s;
}

// Sum i of a detector (precessing_sums_size) from the moments of its intervals (with calibration), or from the
// harmonics of its bins (without): phi_0 + phi_1 = 1 gives the plain sums, K1 the projections on the nodes, KK those on
// the pairs of nodes
GWSL_HD float precessing_sum(const PrecessingTables& t, const float* hb, const float* mom, int i) {
    const int n = t.n_nodes, n_int = n - 1;
    float s = 0.0f;
    if (n == 0) {
        for (int b = 0; b < t.n_bins; b++) s += hb[(size_t)b * N_HARMONICS + i];
        return s;
    }
    const int y = N_HARMONICS, tt = y + 8 * n, qq = tt + 7 * n;
    if (i < y) {
        for (int iv = 0; iv < n_int; iv++) s += mom[iv * N_MOMENTS + i] + mom[iv * N_MOMENTS + N_HARMONICS + i];
    } else if (i < qq) {
        const bool z = i < tt;
        const int q = z ? i - y : i - tt, per = z ? 8 : 7, j = q / per, c = (z ? 0 : 8) + q % per;
        for (int iv = 0; iv < n_int; iv++)
            for (int f = 0; f < N_PHI; f++) s += t.k1[(iv * N_PHI + f) * n + j] * mom[iv * N_MOMENTS + f * N_HARMONICS + c];
    } else {
        const int q = (i - qq) / 7, c = (i - qq) % 7;
        for (int iv = 0; iv < n_int; iv++)
            for (int p = 0; p < N_PHI_PAIRS; p++)
                s += t.kk[(iv * N_PHI_PAIRS + p) * n_pairs(t) + q] * mom[iv * N_MOMENTS + N_PHI * N_HARMONICS + p * 7 + c];
    }
    return s;
}

// The sums of detector d (precessing_sums_size), in turn
GWSL_HD void precessing_sums(const PrecessingTables& t, const PrecessingWorkspace& ws, int d, float* out) {
    float* hb = ws.bins;
    for (int b = 0; b < t.n_bins; b++) precessing_bin(t, ws.u, d, b, hb + (size_t)b * N_HARMONICS);
    for (int iv = 0; iv < t.n_nodes - 1; iv++)
        for (int r = 0; r < N_MOMENTS; r++) ws.moments[iv * N_MOMENTS + r] = precessing_moment(t, d, hb, iv, r);
    for (int i = 0; i < precessing_sums_size(t); i++) out[i] = precessing_sum(t, hb, ws.moments, i);
}

// --------------------------------------------------------------------------------------------- step 4: the phases
// Re(sum_a z_a e_a) - (G_0 + Re sum_k 2 G_k e_k) / 2 at the phase with exp(i m phi) = e[m - 1]
GWSL_HD float phase_value(const float* h, const float* e) {
    float v = -0.5f * h[8];
    for (int a = 0; a < 4; a++) v += h[2 * a] * e[2 * a] - h[2 * a + 1] * e[2 * a + 1];
    for (int k = 1; k < 4; k++) v -= 0.5f * (h[7 + 2 * k] * e[2 * (k - 1)] - h[8 + 2 * k] * e[2 * (k - 1) + 1]);
    return v;
}

// The calibration term of detector d at the phase e (gwsl.calibration.phase_terms), with the matrices packed as lower
// triangles; 0 where the expansion is not valid
GWSL_HD float calibration_term(const PrecessingTables& t, const float* sums, int d, const float* e) {
    const int n = t.n_nodes;
    const float* Y = sums + N_HARMONICS;
    const float* T = Y + 8 * n;
    const float* Q = T + 7 * n;
    float z_re[MAX_NODES], z_im[MAX_NODES], hh[MAX_NODES], H[MAX_NODES * (MAX_NODES + 1) / 2];
    for (int j = 0; j < n; j++) {
        float re = 0.0f, im = 0.0f;
        for (int a = 0; a < 4; a++) {
            const float yr = Y[j * 8 + 2 * a], yi = Y[j * 8 + 2 * a + 1];
            re += yr * e[2 * a] - yi * e[2 * a + 1];
            im += yr * e[2 * a + 1] + yi * e[2 * a];
        }
        z_re[j] = re;
        z_im[j] = im;
        float v = T[j * 7];
        for (int k = 1; k < 4; k++) v += T[j * 7 + 2 * k - 1] * e[2 * (k - 1)] - T[j * 7 + 2 * k] * e[2 * (k - 1) + 1];
        hh[j] = v;
    }
    for (int j = 0, q = 0; j < n; j++)
        for (int k = j; k < n; k++, q++) {
            float v = Q[q * 7];
            for (int m = 1; m < 4; m++) v += Q[q * 7 + 2 * m - 1] * e[2 * (m - 1)] - Q[q * 7 + 2 * m] * e[2 * (m - 1) + 1];
            H[k * (k + 1) / 2 + j] = v;
        }
    float term = 0.0f;
    bool good = true;
    for (int block = 0; block < 2; block++) {
        const float* s2 = t.variances + (size_t)d * 2 * n + block * n;
        float L[MAX_NODES * (MAX_NODES + 1) / 2], x[MAX_NODES], shift[MAX_NODES];
        for (int i = 0; i < n * (n + 1) / 2; i++) L[i] = H[i];
        for (int j = 0; j < n; j++) {
            L[j * (j + 1) / 2 + j] += 1.0f / s2[j];
            x[j] = block == 0 ? z_re[j] - hh[j] : -z_im[j];
        }
        bool positive = true;
        for (int j = 0; j < n; j++) {
            float s = L[j * (j + 1) / 2 + j];
            for (int k = 0; k < j; k++) s -= L[j * (j + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
            positive = positive && s > 0.0f;
            s = sqrtf(fmaxf(s, 1e-30f));
            L[j * (j + 1) / 2 + j] = s;
            const float is = 1.0f / s;
            for (int r = j + 1; r < n; r++) {
                float v = L[r * (r + 1) / 2 + j];
                for (int k = 0; k < j; k++) v -= L[r * (r + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
                L[r * (r + 1) / 2 + j] = v * is;
            }
        }
        good = good && positive;
        float quad = 0.0f, log_det = 0.0f, log_s2 = 0.0f;
        for (int r = 0; r < n; r++) {       // x = L^-1 g
            float v = x[r];
            for (int k = 0; k < r; k++) v -= L[r * (r + 1) / 2 + k] * x[k];
            x[r] = v / L[r * (r + 1) / 2 + r];
            quad += x[r] * x[r];
            log_det += logf(L[r * (r + 1) / 2 + r]);
            log_s2 += logf(s2[r]);
        }
        term += 0.5f * quad - log_det - 0.5f * log_s2;
        for (int r = n - 1; r >= 0; r--) {  // the shift L^-T x, against the bound of the expansion
            float v = x[r];
            for (int k = r + 1; k < n; k++) v -= L[k * (k + 1) / 2 + r] * shift[k];
            shift[r] = v / L[r * (r + 1) / 2 + r];
            if (!(fabsf(shift[r]) * (1.0f / sqrtf(s2[r])) < t.calibration_shift_max)) good = false;
        }
    }
    return good && term == term && fabsf(term) < INFINITY ? term : 0.0f;
}

// The prior's terms of the two blocks (amplitude, phase) of the calibration of each detector, for calibration_blocks:
// 1 / sigma^2 and 1 / sigma of each node, and the sum of log sigma^2
constexpr int PRE = 2 * MAX_NODES + 1;

inline void precessing_pre(const PrecessingTables& t, const float* variances, float* pre) {
    for (int b = 0; b < 2 * t.n_detectors; b++) {
        const float* s2 = variances + (size_t)b * t.n_nodes;
        float* o = pre + (size_t)b * PRE;
        float ls = 0.0f;
        for (int r = 0; r < MAX_NODES; r++) {
            o[r] = r < t.n_nodes ? 1.0f / s2[r] : 0.0f;
            o[MAX_NODES + r] = r < t.n_nodes ? 1.0f / sqrtf(s2[r]) : 0.0f;
            if (r < t.n_nodes) ls += logf(s2[r]);
        }
        o[2 * MAX_NODES] = ls;
    }
}

// calibration_term in the form of the reference design's phase items: the two blocks of detector d apart (out[0], out[1]:
// each NaN where its expansion is not valid), the loops unrolled to MAX_NODES so that the matrices stay in registers,
// and the factorisation by reciprocal square roots, with the log-determinant from log2 of the pivots (the rounding of
// the term changes by a few 1e-7 relative). z_re, z_im, hh, H: the projections at the phase (zero beyond n_nodes).
GWSL_HD void calibration_factor(const PrecessingTables& t, int d, const float* z_re, const float* z_im, const float* hh,
                                const float* H, float* out) {
    constexpr int N = MAX_NODES, NP = N * (N + 1) / 2;
    const int n = t.n_nodes;
#pragma unroll
    for (int block = 0; block < 2; block++) {
        const float* pre = t.pre + (size_t)(d * 2 + block) * PRE;
        float L[NP], x[N], shift[N], ir[N];
#pragma unroll
        for (int i = 0; i < NP; i++) L[i] = H[i];
#pragma unroll
        for (int j = 0; j < N; j++) {
            L[j * (j + 1) / 2 + j] += j < n ? pre[j] : 1.0f;
            x[j] = j < n ? (block == 0 ? z_re[j] - hh[j] : -z_im[j]) : 0.0f;
        }
        bool good = true;
        float lg = 0.0f;            // the sum of log2 L_jj^2
#pragma unroll
        for (int j = 0; j < N; j++) {
            float s = L[j * (j + 1) / 2 + j];
#pragma unroll
            for (int k = 0; k < j; k++) s -= L[j * (j + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
            good = good && s > 0.0f;
            const float sp = fmaxf(s, 1e-30f);
#ifdef __CUDA_ARCH__
            const float rs = rsqrtf(sp);
            if (j < n) lg += __log2f(sp);
#else
            const float rs = 1.0f / sqrtf(sp);
            if (j < n) lg += log2f(sp);
#endif
            L[j * (j + 1) / 2 + j] = sp * rs;
            ir[j] = rs;
#pragma unroll
            for (int r = j + 1; r < N; r++) {
                float v = L[r * (r + 1) / 2 + j];
#pragma unroll
                for (int k = 0; k < j; k++) v -= L[r * (r + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
                L[r * (r + 1) / 2 + j] = v * rs;
            }
        }
        float quad = 0.0f;
#pragma unroll
        for (int r = 0; r < N; r++) {       // x = L^-1 g
            float v = x[r];
#pragma unroll
            for (int k = 0; k < r; k++) v -= L[r * (r + 1) / 2 + k] * x[k];
            x[r] = v * ir[r];
            quad += x[r] * x[r];
        }
        const float term = 0.5f * quad - (0.5f * 0.69314718056f) * lg - 0.5f * pre[2 * MAX_NODES];
#pragma unroll
        for (int r = N - 1; r >= 0; r--) {  // the shift L^-T x, against the bound of the expansion
            float v = x[r];
#pragma unroll
            for (int k = r + 1; k < N; k++) v -= L[k * (k + 1) / 2 + r] * shift[k];
            shift[r] = v * ir[r];
            if (r < n && !(fabsf(shift[r]) * pre[MAX_NODES + r] < t.calibration_shift_max)) good = false;
        }
        out[block] = good ? term : NAN;
    }
}

// ln L on the grid of phases and its log mean, from the sums of every detector (sums, n_detectors x
// precessing_sums_size), in turn; log_l: n_phase floats of scratch
GWSL_HD float precessing_phases(const PrecessingTables& t, const float* sums, float* log_l) {
    const int size = precessing_sums_size(t);
    float total[N_HARMONICS];
    for (int c = 0; c < N_HARMONICS; c++) {
        total[c] = 0.0f;
        for (int d = 0; d < t.n_detectors; d++) total[c] += sums[(size_t)d * size + c];
    }
    float top = -INFINITY;
    for (int i = 0; i < t.n_phase; i++) {
        log_l[i] = phase_value(total, t.phasors + 8 * i);
        top = fmaxf(top, log_l[i]);
    }
    if (t.n_nodes > 0) {
        const float keep = top - t.prune;
        for (int i = 0; i < t.n_phase; i++) {
            if (!(log_l[i] > keep)) continue;
            float add = 0.0f;
            for (int d = 0; d < t.n_detectors; d++) add += calibration_term(t, sums + (size_t)d * size, d, t.phasors + 8 * i);
            log_l[i] += add;
        }
        top = -INFINITY;
        for (int i = 0; i < t.n_phase; i++) top = fmaxf(top, log_l[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < t.n_phase; i++) sum += expf(log_l[i] - top);
    const float out = top + logf(sum) - logf((float)t.n_phase);
    return out == out && out < INFINITY ? out : -INFINITY;
}

// The log likelihood of a point; -inf where it has no waveform
GWSL_HD float precessing_log_likelihood(const PrecessingTables& t, const PrecessingPoint& p,
                                        const PrecessingWorkspace& ws) {
    if (!precessing_edges(t, p, ws)) return -INFINITY;
    const int size = precessing_sums_size(t);
    for (int d = 0; d < t.n_detectors; d++) precessing_sums(t, ws, d, ws.sums + (size_t)d * size);
    return precessing_phases(t, ws.sums, ws.log_l);
}

}  // namespace gwsl
