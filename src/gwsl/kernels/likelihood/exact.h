// The exact likelihood of the refits of the fiducial (gwsl.likelihood.calibrated_likelihood) on the CPU, in double
// precision: the waveform at every frequency of the data, and the sums that the calibration marginal needs with the
// spline basis at each frequency. The candidates of a refit are spread over the threads, one at a time.
#pragma once

#include <math.h>

#include <vector>

#include "likelihood/marginal.h"
#include "likelihood/tables.h"
#include "waveforms/xphm/xphm_st.h"

namespace gwsl {

constexpr int EXACT_NODES = 10;   // the nodes of the calibration splines of the exact likelihood

struct ExactTables {
    int n_frequencies, n_detectors, n_nodes;
    const double* f;              // the frequencies of the data [Hz]
    const double* data;           // (n_detectors, n_frequencies, 2): conj(d) 4 df / S, with d and S calibrated
    const double* weight;         // (n_detectors, n_frequencies): 4 df / S
    const double* basis;          // (n_detectors, n_frequencies, n_nodes): the spline basis at each frequency
    const double* detectors;      // (n_detectors, 12): the response tensor and the vertex [m]
    double df, f_ref, t_trigger, gmst;
    QNMTables qnm;
    int waveform;                 // the waveform model (tables.h)
    // the prior of the calibration (as Tables has it, for marginalise_nodes)
    double inverse_variances[2 * MAX_DETECTORS * MAX_NODES], inverse_sigmas[2 * MAX_DETECTORS * MAX_NODES];
    double log_variance_sum, calibration_shift_max;
};

inline void finish_exact_tables(ExactTables& t, const double* variances) {
    double s = 0.0;
    for (int i = 0; i < 2 * t.n_detectors * t.n_nodes; i++) {
        t.inverse_variances[i] = 1.0 / variances[i];
        t.inverse_sigmas[i] = 1.0 / sqrt(variances[i]);
        s += log(variances[i]);
    }
    t.log_variance_sum = s;
}

// The parameters of a candidate, in this order (without the tidal deformabilities for IMRPhenomD, and with that of the
// neutron star alone, in the place of the first, for IMRPhenomNSBH)
enum { EX_M_C, EX_Q, EX_CHI_1, EX_CHI_2, EX_LAMBDA_1, EX_LAMBDA_2 };

// The log likelihood of one candidate p: M_c, q, chi_1, chi_2, (the deformabilities,) d_L, iota, ra, dec, psi, t_c
inline double exact_log_likelihood(const ExactTables& t, const double* p) {
    constexpr int N = EXACT_NODES, P = N * (N + 1) / 2, PER = 3 * N + P;
    const bool tidal = t.waveform == IMRPHENOMD_NRTIDALV2, nsbh = t.waveform == IMRPHENOMNSBH;
    const bool xas = t.waveform == IMRPHENOMXAS_NRTIDALV3;
    const double* x = p + (tidal || xas ? 6 : nsbh ? 5 : 4);
    const double d_L = x[0], iota = x[1], ra = x[2], dec = x[3], psi = x[4], t_c = x[5];
    NRTidalT<double> w;
    NSBHT<double> w_nsbh;
    XasNRTidalT<double> w_xas;
    if (xas)
        xas_setup<BOTH_PARTS, double>(p[EX_M_C], p[EX_Q], p[EX_CHI_1], p[EX_CHI_2], p[EX_LAMBDA_1], p[EX_LAMBDA_2], t.f_ref,
                                      &w_xas.phase, &w_xas.amplitude);
    else if (nsbh)
        w_nsbh = nsbh_setup<BOTH_PARTS, double>(p[EX_M_C], p[EX_Q], p[EX_CHI_1], p[EX_CHI_2], p[EX_LAMBDA_1], t.f_ref,
                                                t.qnm);
    else if (tidal)
        w = nrtidal_setup<BOTH_PARTS, double>(p[EX_M_C], p[EX_Q], p[EX_CHI_1], p[EX_CHI_2], p[EX_LAMBDA_1],
                                              p[EX_LAMBDA_2], t.f_ref, t.df, t.qnm);
    else
        w.bbh = phenomd_setup<BOTH_PARTS, double>(p[EX_M_C], p[EX_Q], p[EX_CHI_1], p[EX_CHI_2], t.f_ref, t.df, t.qnm);
    const double cos_iota = cos(iota), plus = 0.5 * (1.0 + cos_iota * cos_iota);
    double moments[3 + MAX_DETECTORS * PER] = {0.0};
    for (int d = 0; d < t.n_detectors; d++) {
        const double* tensor = t.detectors + 12 * d;
        const ResponseT<double> r =
            detector_response(tensor, tensor + 9, ra, dec, psi, t.gmst + 7.292115855e-5 * t_c);
        const double time = t.t_trigger + t_c + r.delay;
        const double f_re = r.f_plus * plus / d_L, f_im = -r.f_cross * cos_iota / d_L;
        double* m = moments + 3 + d * PER;
        double* gram = m + 3 * N;
        for (int k = 0; k < t.n_frequencies; k++) {
            const double f = t.f[k];
            double amplitude, phase;
            if (xas) xas_amplitude_phase(w_xas, f, &amplitude, &phase);
            else if (nsbh) nsbh_amplitude_phase(w_nsbh, f, &amplitude, &phase);
            else if (tidal) nrtidal_amplitude_phase(w, f, &amplitude, &phase);
            else phenomd_amplitude_phase(w.bbh, f, &amplitude, &phase);
            const double angle = phase - 2.0 * PI_DOUBLE * f * time;
            const double h0_re = amplitude * cos(angle), h0_im = amplitude * sin(angle);
            const double h_re = f_re * h0_re - f_im * h0_im, h_im = f_re * h0_im + f_im * h0_re;
            const double* y = t.data + 2 * ((size_t)d * t.n_frequencies + k);
            const double z_re = y[0] * h_re - y[1] * h_im, z_im = y[0] * h_im + y[1] * h_re;
            const double hh = t.weight[(size_t)d * t.n_frequencies + k] * (h_re * h_re + h_im * h_im);
            moments[0] += z_re;
            moments[1] += z_im;
            moments[2] += hh;
            const double* s = t.basis + ((size_t)d * t.n_frequencies + k) * N;
            for (int i = 0; i < N; i++) {
                m[i] += s[i] * z_re;
                m[N + i] += s[i] * z_im;
                m[2 * N + i] += s[i] * hh;
            }
            for (int i = 0, idx = 0; i < N; i++) {
                const double hs = hh * s[i];
                for (int j = i; j < N; j++, idx++) gram[idx] += hs * s[j];
            }
        }
    }
    return marginalise_nodes<N>(t, moments);
}

// The log likelihood of n candidates (n, n_parameters); -inf where it is not finite
inline void exact_log_likelihoods(const ExactTables& t, int n, int n_parameters, const double* candidates,
                                  double* out) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
        const double value = exact_log_likelihood(t, candidates + (size_t)i * n_parameters);
        out[i] = isfinite(value) ? value : -INFINITY;
    }
}

// ------------------------------------------------------------------------------------------------ IMRPhenomXPHM
// The exact likelihood of gwsl.likelihood.precessing_likelihood with the calibration marginal at each phase, for the
// refits of the fiducial: the five modes and their twist at every frequency of the data, the sums of each detector over
// the frequencies (the four groups of modes with the same m', and their products, with the spline basis), then ln L on
// the grid of phases, the calibration term at the phases within `prune` of the largest value, and the log mean over the
// grid. Everything in double precision.
struct ExactPrecessing {
    int spintaylor;                 // the SpinTaylor angles (else MSA)
    xphm::SpinTaylorSettings settings;
    int n_phase;
    double prune;
};

// The parameters of a candidate, in this order
enum { XP_M1, XP_M2, XP_CHI1, XP_CHI2 = XP_CHI1 + 3, XP_IOTA = XP_CHI2 + 3, XP_D_L, XP_RA, XP_DEC, XP_PSI, XP_T_C, XP_COUNT };

// The sums of one detector: Re, Im z_a (a = 0..3), G_0, Re, Im 2 G_k (k = 1..3); then of each node j the 8 of z_a S_j
// and the 7 of G S_j; then of each pair j <= k the 7 of G S_j S_k (the layout of precessing_sums_size)
constexpr int XP_HARMONICS = 15, XP_PAIRS = EXACT_NODES * (EXACT_NODES + 1) / 2;
constexpr int XP_SUMS = XP_HARMONICS + 15 * EXACT_NODES + 7 * XP_PAIRS;

// ln L at the phase with exp(i m phi) = e[2 (m - 1)] + i e[2 m - 1] from the harmonics h (phase_value)
inline double exact_phase_value(const double* h, const double* e) {
    double v = -0.5 * h[8];
    for (int a = 0; a < 4; a++) v += h[2 * a] * e[2 * a] - h[2 * a + 1] * e[2 * a + 1];
    for (int k = 1; k < 4; k++) v -= 0.5 * (h[7 + 2 * k] * e[2 * (k - 1)] - h[8 + 2 * k] * e[2 * (k - 1) + 1]);
    return v;
}

// The calibration term of detector d at the phase e (calibration_term); false where the expansion is not valid
inline bool exact_calibration_term(const ExactTables& t, const double* sums, int d, const double* e, double* term) {
    constexpr int N = EXACT_NODES;
    const double* Y = sums + XP_HARMONICS;
    const double* T = Y + 8 * N;
    const double* Q = T + 7 * N;
    double z_re[N], z_im[N], hh[N], H[XP_PAIRS];
    for (int j = 0; j < N; j++) {
        double re = 0.0, im = 0.0;
        for (int a = 0; a < 4; a++) {
            const double yr = Y[j * 8 + 2 * a], yi = Y[j * 8 + 2 * a + 1];
            re += yr * e[2 * a] - yi * e[2 * a + 1];
            im += yr * e[2 * a + 1] + yi * e[2 * a];
        }
        z_re[j] = re;
        z_im[j] = im;
        double v = T[j * 7];
        for (int k = 1; k < 4; k++) v += T[j * 7 + 2 * k - 1] * e[2 * (k - 1)] - T[j * 7 + 2 * k] * e[2 * (k - 1) + 1];
        hh[j] = v;
    }
    for (int j = 0, q = 0; j < N; j++)
        for (int k = j; k < N; k++, q++) {
            double v = Q[q * 7];
            for (int m = 1; m < 4; m++) v += Q[q * 7 + 2 * m - 1] * e[2 * (m - 1)] - Q[q * 7 + 2 * m] * e[2 * (m - 1) + 1];
            H[k * (k + 1) / 2 + j] = v;
        }
    *term = 0.0;
    for (int block = 0; block < 2; block++) {
        const double* is2 = t.inverse_variances + (size_t)(d * 2 + block) * N;
        const double* is = t.inverse_sigmas + (size_t)(d * 2 + block) * N;
        double L[XP_PAIRS], x[N], shift[N], log_s2 = 0.0;
        for (int i = 0; i < XP_PAIRS; i++) L[i] = H[i];
        for (int j = 0; j < N; j++) {
            L[j * (j + 1) / 2 + j] += is2[j];
            x[j] = block == 0 ? z_re[j] - hh[j] : -z_im[j];
            log_s2 -= log(is2[j]);
        }
        double log_det = 0.0;
        for (int j = 0; j < N; j++) {
            double s = L[j * (j + 1) / 2 + j];
            for (int k = 0; k < j; k++) s -= L[j * (j + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
            if (!(s > 0.0)) return false;
            s = sqrt(s);
            L[j * (j + 1) / 2 + j] = s;
            log_det += log(s);
            for (int r = j + 1; r < N; r++) {
                double v = L[r * (r + 1) / 2 + j];
                for (int k = 0; k < j; k++) v -= L[r * (r + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
                L[r * (r + 1) / 2 + j] = v / s;
            }
        }
        double quad = 0.0;
        for (int r = 0; r < N; r++) {
            double v = x[r];
            for (int k = 0; k < r; k++) v -= L[r * (r + 1) / 2 + k] * x[k];
            x[r] = v / L[r * (r + 1) / 2 + r];
            quad += x[r] * x[r];
        }
        for (int r = N - 1; r >= 0; r--) {
            double v = x[r];
            for (int k = r + 1; k < N; k++) v -= L[k * (k + 1) / 2 + r] * shift[k];
            shift[r] = v / L[r * (r + 1) / 2 + r];
            if (!(fabs(shift[r]) * is[r] < t.calibration_shift_max)) return false;
        }
        *term += 0.5 * quad - log_det - 0.5 * log_s2;
    }
    return isfinite(*term);
}

// The log likelihood of one candidate p (XP_COUNT values); memory: the nodes of the SpinTaylor solve, which grows
inline double exact_precessing_log_likelihood(const ExactTables& t, const ExactPrecessing& x, const double* p,
                                              std::vector<double>& memory) {
    using namespace xphm;
    constexpr int N = EXACT_NODES;
    XPHMST w;
    if (x.spintaylor) {
        int status, capacity = 256;
        for (;;) {          // a full slot is solved again with twice the slots (the nodes do not depend on them)
            memory.assign((size_t)2 * capacity * (1 + NODE + NODE_T), 0.0);
            double* m = memory.data();
            const NodeSlots slots = {{m, m + capacity},
                                     {m + 2 * capacity, m + (2 + NODE) * capacity},
                                     {m + (2 + 2 * NODE) * capacity, m + (2 + 2 * NODE + NODE_T) * capacity},
                                     capacity};
            status = xphm_st_setup(p[XP_M1], p[XP_M2], p + XP_CHI1, p + XP_CHI2, 1.0, p[XP_IOTA], 0.0, t.f_ref,
                                   x.settings, slots, &w);
            if (status != FULL) break;
            capacity *= 2;
        }
        if (status != VALID) return -INFINITY;
    } else {
        xphm_setup(p[XP_M1], p[XP_M2], p + XP_CHI1, p + XP_CHI2, 1.0, p[XP_IOTA], 0.0, t.f_ref, &w.w);
        w.msa = true;
    }
    const double inv_d = 1.0 / p[XP_D_L];
    std::vector<double> sums((size_t)t.n_detectors * XP_SUMS, 0.0);
    for (int d = 0; d < t.n_detectors; d++) {
        const double* tensor = t.detectors + 12 * d;
        const ResponseT<double> r = detector_response(tensor, tensor + 9, p[XP_RA], p[XP_DEC], p[XP_PSI],
                                                      t.gmst + 7.292115855e-5 * p[XP_T_C]);
        const double time = t.t_trigger + p[XP_T_C] + r.delay;
        double* S = sums.data() + (size_t)d * XP_SUMS;
        double* Y = S + XP_HARMONICS;
        double* T = Y + 8 * N;
        double* Q = T + 7 * N;
        for (int k = 0; k < t.n_frequencies; k++) {
            const double f = t.f[k];
            Complex h[N_MODES], tp[N_MODES], tx[N_MODES];
            if (x.spintaylor) xphm_st_pieces<double>(w, f, h, tp, tx);
            else xphm_pieces<double>(w.w, f, h, tp, tx);
            const Complex shift = phasor(-2.0 * xphm::PI * f * time);
            double R[4][2] = {{0.0}};
            for (int m = 0; m < N_MODES; m++) {
                if (!(isfinite(h[m].re) && isfinite(h[m].im))) return -INFINITY;
                const Complex c = {r.f_plus * tp[m].re + r.f_cross * tx[m].re, r.f_plus * tp[m].im + r.f_cross * tx[m].im};
                const Complex v = cmul(cmul(h[m], c), shift);
                const int g = m == 0 ? 0 : (m <= 2 ? 1 : m - 1);
                R[g][0] += v.re * inv_d;
                R[g][1] += v.im * inv_d;
            }
            const double* y = t.data + 2 * ((size_t)d * t.n_frequencies + k);
            const double wk = t.weight[(size_t)d * t.n_frequencies + k];
            double hk[XP_HARMONICS] = {0.0};
            for (int a = 0; a < 4; a++) {           // z_a = data R_a
                hk[2 * a] = y[0] * R[a][0] - y[1] * R[a][1];
                hk[2 * a + 1] = y[0] * R[a][1] + y[1] * R[a][0];
            }
            for (int a = 0; a < 4; a++)             // g_ab = conj(R_a) R_b w, with b >= a
                for (int b = a; b < 4; b++) {
                    const double re = (R[a][0] * R[b][0] + R[a][1] * R[b][1]) * wk;
                    const double im = (R[a][0] * R[b][1] - R[a][1] * R[b][0]) * wk;
                    const int dk = b - a;
                    if (dk == 0) {
                        hk[8] += re;
                    } else {
                        hk[7 + 2 * dk] += 2.0 * re;
                        hk[8 + 2 * dk] += 2.0 * im;
                    }
                }
            for (int c = 0; c < XP_HARMONICS; c++) S[c] += hk[c];
            const double* sb = t.basis + ((size_t)d * t.n_frequencies + k) * N;
            for (int j = 0; j < N; j++) {
                for (int c = 0; c < 8; c++) Y[j * 8 + c] += sb[j] * hk[c];
                for (int c = 0; c < 7; c++) T[j * 7 + c] += sb[j] * hk[8 + c];
            }
            for (int j = 0, q = 0; j < N; j++)
                for (int l = j; l < N; l++, q++) {
                    const double sjl = sb[j] * sb[l];
                    for (int c = 0; c < 7; c++) Q[q * 7 + c] += sjl * hk[8 + c];
                }
        }
    }
    // the grid of phases, then the calibration term within prune of the largest value
    std::vector<double> log_l(x.n_phase);
    double top = -INFINITY;
    double total[XP_HARMONICS] = {0.0};
    for (int d = 0; d < t.n_detectors; d++)
        for (int c = 0; c < XP_HARMONICS; c++) total[c] += sums[(size_t)d * XP_SUMS + c];
    auto phase_of = [&](int i, double* e) {
        for (int m = 1; m <= 4; m++) {
            const double a = m * (2.0 * xphm::PI * i / x.n_phase);
            e[2 * (m - 1)] = cos(a);
            e[2 * (m - 1) + 1] = sin(a);
        }
    };
    for (int i = 0; i < x.n_phase; i++) {
        double e[8];
        phase_of(i, e);
        log_l[i] = exact_phase_value(total, e);
        top = fmax(top, log_l[i]);
    }
    if (!isfinite(top)) return -INFINITY;
    const double keep = top - x.prune;
    double top2 = -INFINITY;
    for (int i = 0; i < x.n_phase; i++) {
        if (!(log_l[i] < keep)) {
            double e[8];
            phase_of(i, e);
            for (int d = 0; d < t.n_detectors; d++) {
                double term;
                if (exact_calibration_term(t, sums.data() + (size_t)d * XP_SUMS, d, e, &term)) log_l[i] += term;
            }
        }
        top2 = fmax(top2, log_l[i]);
    }
    double sum = 0.0;
    for (int i = 0; i < x.n_phase; i++) sum += exp(log_l[i] - top2);
    return top2 + log(sum) - log((double)x.n_phase);
}

// The log likelihoods of n candidates (n, XP_COUNT), spread over the threads; -inf where not finite
inline void exact_precessing_log_likelihoods(const ExactTables& t, const ExactPrecessing& x, int n,
                                             const double* candidates, double* out) {
#pragma omp parallel
    {
        std::vector<double> memory;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; i++) {
            const double value = exact_precessing_log_likelihood(t, x, candidates + (size_t)i * XP_COUNT, memory);
            out[i] = isfinite(value) ? value : -INFINITY;
        }
    }
}

}  // namespace gwsl
