// IMRPhenomD_NRTidalv2 as ripple computes it: IMRPhenomD with the quadrupole-monopole terms of neutron stars in its
// inspiral phase (phenomd.h), and on top of it the tidal phase and amplitude of NRTidalv2 (1905.06011), the 3.5PN
// spin-squared and spin-cubed terms, and a Planck taper of the amplitude above the merger. The exact model is on a
// template of its precision (single for the samplers, double for the refits); the fast forms are in single precision.
#pragma once

#include "waveforms/phenomd.h"

namespace gwsl {

// The quadrupole and octupole parameters of a star from its tidal deformability (LALSimUniversalRelations, with its
// own fit below lambda = 1)
template <class R>
GWSL_HD R universal_relation(const R* c, R x) {
    return c[0] + c[1] * x + c[2] * x * x + c[3] * x * x * x + c[4] * x * x * x * x;
}

template <class R>
GWSL_HD void quadrupole_octupole(R lambda, R* quadrupole, R* octupole) {
    const R quad[5] = {R(0.1940), R(0.09163), R(0.04812), R(-4.283e-3), R(1.245e-4)};
    const R oct[5] = {R(0.003131), R(2.071), R(-0.7152), R(0.2458), R(-0.03309)};
    R log_q;
    if (lambda < R(1.0)) {
        *quadrupole = R(1.0) + lambda * (R(0.427688866723244) + lambda * (R(-0.324336526985068) + lambda * R(0.1107439432180572)));
        log_q = math::log(*quadrupole);
    } else {
        log_q = universal_relation(quad, math::log(lambda));
        *quadrupole = math::exp(log_q);
    }
    *octupole = math::exp(universal_relation(oct, log_q));
}

template <class R>
struct NRTidalT {
    PhenomDT<R> bbh;
    R kappa, X1, X2;
    R f_merger;          // where the Planck taper starts [Hz]
    R amplitude_0;       // the prefactor of the tidal amplitude at 1 Mpc
    R spin;              // the 3.5PN spin-squared and spin-cubed terms of the phase, times 3 / (128 eta)
};
using NRTidal = NRTidalT<float>;

// PARTS: the parts of the set-up to compute (phenomd.h)
template <int PARTS = BOTH_PARTS, class R = float>
GWSL_HD NRTidalT<R> nrtidal_setup(R M_c, R q, R chi_1, R chi_2, R lambda_1, R lambda_2, R f_ref, R df,
                                  const QNMTables& qnm) {
    constexpr bool PHASE = PARTS & PHASE_PART, AMPLITUDE = PARTS & AMPLITUDE_PART;
    const R pi = R(PI_DOUBLE), mtsun = R(4.925490947641267e-6), mrsun = R(1.476625038050124729627979840144936351e3);
    NRTidalT<R> w;
    R quad_1 = R(1.0), oct_1 = R(1.0), quad_2 = R(1.0), oct_2 = R(1.0);     // the amplitude does not read them
    if (PHASE) {
        quadrupole_octupole(lambda_1, &quad_1, &oct_1);
        quadrupole_octupole(lambda_2, &quad_2, &oct_2);
    }
    w.bbh = phenomd_setup<PARTS, R>(M_c, q, chi_1, chi_2, f_ref, df, qnm, quad_1 - R(1.0), quad_2 - R(1.0));
    R m_1 = w.bbh.m_1, m_2 = w.bbh.m_2, M = m_1 + m_2;
    R X1 = m_1 / M, X2 = m_2 / M;
    w.kappa = (R(3.0) / R(13.0)) * ((R(1.0) + R(12.0) * X2 / X1) * math::pow(X1, R(5.0)) * lambda_1
                                    + (R(1.0) + R(12.0) * X1 / X2) * math::pow(X2, R(5.0)) * lambda_2);
    // the spin terms use the masses in seconds, as ripple does
    R m1_s = m_1 * mtsun, m2_s = m_2 * mtsun, M_s = m1_s + m2_s;
    w.X1 = m1_s / M_s;
    w.X2 = m2_s / M_s;
    if (AMPLITUDE) {
        // the merger frequency (eq. 11 of 1804.02235)
        R k = w.kappa;
        R Q_0 = R(0.3586) * math::pow(m1_s / m2_s, R(-0.5));
        R m_omega = Q_0 * (R(1.0) + R(3.35411203e-2) * k + R(4.31460284e-5) * k * k)
                  / (R(1.0) + R(7.54224145e-2) * k + R(2.23626859e-4) * k * k);
        w.f_merger = m_omega / (M * mtsun) / (R(2.0) * pi);
        w.amplitude_0 = R(2.0) * math::sqrt(R(5.0) / (R(64.0) * pi)) * M * mrsun * M * mtsun / R(3.085677581491367e22)
                      * R(2.0) * math::sqrt(pi / R(5.0));
    }
    if (PHASE) {
        R x1 = w.X1, x2 = w.X2, x1s = x1 * x1, x2s = x2 * x2;
        R c1s = chi_1 * chi_1, c2s = chi_2 * chi_2, dq_1 = quad_1 - R(1.0), dq_2 = quad_2 - R(1.0);
        R do_1 = oct_1 - R(1.0), do_2 = oct_2 - R(1.0);
        R ss = R(-400.0) * pi * dq_1 * c1s * x1s - R(400.0) * pi * dq_2 * c2s * x2s;
        R sss = R(10.0) * ((x1s + R(308.0) / R(3.0) * x1) * chi_1 + (x2s - R(89.0) / R(3.0) * x2) * chi_2) * dq_1 * x1s * c1s
              + R(10.0) * ((x2s + R(308.0) / R(3.0) * x2) * chi_2 + (x1s - R(89.0) / R(3.0) * x1) * chi_1) * dq_2 * x2s * c2s
              - R(440.0) * do_1 * x1 * x1s * c1s * chi_1 - R(440.0) * do_2 * x2 * x2s * c2s * chi_2;
        w.spin = R(3.0) / (R(128.0) * w.bbh.eta) * (ss + sss);
    }
    return w;
}

template <class R>
GWSL_HD R planck_taper(R f, R f_start) {
    R f_end = R(1.2) * f_start;
    if (f < f_start) return R(1.0);
    if (f > f_end) return R(0.0);
    return R(1.0) - R(1.0) / (math::exp((f_end - f_start) / (f - f_start) + (f_end - f_start) / (f - f_end)) + R(1.0));
}

template <class R>
GWSL_HD void nrtidal_amplitude_phase(const NRTidalT<R>& w, R f, R* amplitude, R* phase) {
    R a_bbh, phase_bbh;
    phenomd_amplitude_phase(w.bbh, f, &a_bbh, &phase_bbh);
    R x = math::pow(R(PI_DOUBLE) * w.bbh.M_s * f, R(2.0) / R(3.0));
    R x_32 = math::pow(x, R(1.5)), x_52 = math::pow(x, R(2.5));
    // the tidal amplitude (eq. 24 of 1905.06011)
    R poly = (R(1.0) + R(4.157407407407407) * x + R(2519.111111111111) * math::pow(x, R(2.89)))
           / (R(1.0) + R(13477.8073677) * math::pow(x, R(4.0)));
    R a_tidal = R(-9.0) * w.kappa * math::pow(x, R(13.0) / R(4.0)) * poly * w.amplitude_0;
    *amplitude = planck_taper(f, w.f_merger) * (a_bbh + a_tidal);
    // the tidal phase (eq. 17)
    R num = R(1.0) - R(12.615214237993088) * x + R(19.0537346970349) * x_32 - R(21.166863146081035) * x * x
          + R(90.55082156324926) * x_52 - R(60.25357801943598) * x * x * x;
    R den = R(1.0) - R(15.111207827736678) * x + R(22.195327350624694) * x_32 + R(8.064109635305156) * x * x;
    R psi_tidal = -w.kappa * R(2.4375) / (w.X1 * w.X2) * x_52 * (num / den);
    *phase = phase_bbh - psi_tidal - w.spin * x;
}

}  // namespace gwsl

namespace gwsl {

// The tidal terms of the fast forms on top of IMRPhenomD's amplitude and phase (a_bbh, phase_bbh): x = (pi M f)^(2/3)
// = v^2 from the powers; the phase from the phase part of the set-up (w), the amplitude from the amplitude part (wa)
GWSL_HD void nrtidal_terms(const NRTidal& w, const NRTidal& wa, const MassPowers& m, float f, float log_f, float f13,
                           float a_bbh, float phase_bbh, float* amplitude, float* phase) {
    const float v = m.pi_m13 * f13, log_v = (m.log_pi_m + log_f) / 3.0f;
    const float x = v * v, x_32 = x * v, x_52 = x_32 * x, x4 = x * x * x * x;
    const float x_289 = poly_exp(2.89f * 2.0f * log_v), x_134 = x * x * x * sqrtf(v);
    const float poly = (1.0f + 4.157407407407407f * x + 2519.111111111111f * x_289) / (1.0f + 13477.8073677f * x4);
    const float a_tidal = -9.0f * wa.kappa * x_134 * poly * wa.amplitude_0;
    const float f_end = 1.2f * wa.f_merger;
    const float taper = f < wa.f_merger ? 1.0f
                      : (f > f_end ? 0.0f
                                   : 1.0f - 1.0f / (poly_exp((f_end - wa.f_merger) / (f - wa.f_merger)
                                                             + (f_end - wa.f_merger) / (f - f_end)) + 1.0f));
    *amplitude = taper * (a_bbh + a_tidal);
    const float num = 1.0f - 12.615214237993088f * x + 19.0537346970349f * x_32 - 21.166863146081035f * x * x
                    + 90.55082156324926f * x_52 - 60.25357801943598f * x * x * x;
    const float den = 1.0f - 15.111207827736678f * x + 22.195327350624694f * x_32 + 8.064109635305156f * x * x;
    *phase = phase_bbh + w.kappa * 2.4375f / (w.X1 * w.X2) * x_52 * (num / den) - w.spin * x;
}

// nrtidal_amplitude_phase in the fast form of phenomd.h
GWSL_HD void nrtidal_fast(const NRTidal& w, const NRTidal& wa, const MassPowers& m, const float* p, float* amplitude,
                          float* phase, bool merger_ringdown = true) {
    float a_bbh, phase_bbh;
    phenomd_fast(w.bbh, wa.bbh, m, p, &a_bbh, &phase_bbh, merger_ringdown);
    nrtidal_terms(w, wa, m, p[POW_F], p[POW_LOG_F], p[POW_F13], a_bbh, phase_bbh, amplitude, phase);
}

GWSL_HD void nrtidal_fast(const NRTidal& w, const MassPowers& m, const float* p, float* amplitude, float* phase) {
    nrtidal_fast(w, w, m, p, amplitude, phase);
}

}  // namespace gwsl
