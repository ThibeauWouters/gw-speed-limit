// The exact likelihood of the refits of the fiducial (gwsl.likelihood.calibrated_likelihood) on the CPU, in double
// precision: the waveform at every frequency of the data, and the sums that the calibration marginal needs with the
// spline basis at each frequency. The candidates of a refit are spread over the threads, one at a time.
#pragma once

#include <math.h>

#include "likelihood.h"
#include "nrtidal.h"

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
    int tidal;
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

// The parameters of a candidate, in this order (without the tidal deformabilities for IMRPhenomD)
enum { EX_M_C, EX_Q, EX_CHI_1, EX_CHI_2, EX_LAMBDA_1, EX_LAMBDA_2 };

// The log likelihood of one candidate p: M_c, q, chi_1, chi_2, (lambda_1, lambda_2,) d_L, iota, ra, dec, psi, t_c
inline double exact_log_likelihood(const ExactTables& t, const double* p) {
    constexpr int N = EXACT_NODES, P = N * (N + 1) / 2, PER = 3 * N + P;
    const double* x = p + (t.tidal ? 6 : 4);
    const double d_L = x[0], iota = x[1], ra = x[2], dec = x[3], psi = x[4], t_c = x[5];
    NRTidalT<double> w;
    if (t.tidal)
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
            if (t.tidal) nrtidal_amplitude_phase(w, f, &amplitude, &phase);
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

}  // namespace gwsl
