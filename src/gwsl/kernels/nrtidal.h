// IMRPhenomD_NRTidalv2 in single precision, as ripple computes it: IMRPhenomD with the quadrupole-monopole terms of
// neutron stars in its inspiral phase (phenomd.h), and on top of it the tidal phase and amplitude of NRTidalv2
// (1905.06011), the 3.5PN spin-squared and spin-cubed terms, and a Planck taper of the amplitude above the merger.
#pragma once

#include "phenomd.h"

namespace gwsl {

constexpr float MRSUN = 1.476625038050124729627979840144936351e3f;   // G M_sun / c^2 [m]
constexpr float MPC_M = 3.085677581491367e22f;                          // [m]

// The quadrupole and octupole parameters of a star from its tidal deformability (LALSimUniversalRelations, with its
// own fit below lambda = 1)
GWSL_HD float universal_relation(const float* c, float x) {
    return c[0] + c[1] * x + c[2] * x * x + c[3] * x * x * x + c[4] * x * x * x * x;
}

GWSL_HD void quadrupole_octupole(float lambda, float* quadrupole, float* octupole) {
    const float quad[5] = {0.1940f, 0.09163f, 0.04812f, -4.283e-3f, 1.245e-4f};
    const float oct[5] = {0.003131f, 2.071f, -0.7152f, 0.2458f, -0.03309f};
    float log_q;
    if (lambda < 1.0f) {
        *quadrupole = 1.0f + lambda * (0.427688866723244f + lambda * (-0.324336526985068f + lambda * 0.1107439432180572f));
        log_q = logf(*quadrupole);
    } else {
        log_q = universal_relation(quad, logf(lambda));
        *quadrupole = expf(log_q);
    }
    *octupole = expf(universal_relation(oct, log_q));
}

struct NRTidal {
    PhenomD bbh;
    float kappa, X1, X2;
    float f_merger;          // where the Planck taper starts [Hz]
    float amplitude_0;       // the prefactor of the tidal amplitude at 1 Mpc
    float spin;              // the 3.5PN spin-squared and spin-cubed terms of the phase, times 3 / (128 eta)
};

// PARTS: the parts of the set-up to compute (phenomd.h)
template <int PARTS = BOTH_PARTS>
GWSL_HD NRTidal nrtidal_setup(float M_c, float q, float chi_1, float chi_2, float lambda_1, float lambda_2, float f_ref,
                              float df, const QNMTables& qnm) {
    constexpr bool PHASE = PARTS & PHASE_PART, AMPLITUDE = PARTS & AMPLITUDE_PART;
    NRTidal w;
    float quad_1 = 1.0f, oct_1 = 1.0f, quad_2 = 1.0f, oct_2 = 1.0f;     // the amplitude does not read them
    if (PHASE) {
        quadrupole_octupole(lambda_1, &quad_1, &oct_1);
        quadrupole_octupole(lambda_2, &quad_2, &oct_2);
    }
    w.bbh = phenomd_setup<PARTS>(M_c, q, chi_1, chi_2, f_ref, df, qnm, quad_1 - 1.0f, quad_2 - 1.0f);
    float m_1 = w.bbh.m_1, m_2 = w.bbh.m_2, M = m_1 + m_2;
    float X1 = m_1 / M, X2 = m_2 / M;
    w.kappa = (3.0f / 13.0f) * ((1.0f + 12.0f * X2 / X1) * powf(X1, 5.0f) * lambda_1
                                + (1.0f + 12.0f * X1 / X2) * powf(X2, 5.0f) * lambda_2);
    // the spin terms use the masses in seconds, as ripple does
    float m1_s = m_1 * MTSUN, m2_s = m_2 * MTSUN, M_s = m1_s + m2_s;
    w.X1 = m1_s / M_s;
    w.X2 = m2_s / M_s;
    if (AMPLITUDE) {
        // the merger frequency (eq. 11 of 1804.02235)
        float k = w.kappa;
        float Q_0 = 0.3586f * powf(m1_s / m2_s, -0.5f);
        float m_omega = Q_0 * (1.0f + 3.35411203e-2f * k + 4.31460284e-5f * k * k)
                      / (1.0f + 7.54224145e-2f * k + 2.23626859e-4f * k * k);
        w.f_merger = m_omega / (M * MTSUN) / (2.0f * PI);
        w.amplitude_0 = 2.0f * sqrtf(5.0f / (64.0f * PI)) * M * MRSUN * M * MTSUN / MPC_M * 2.0f * sqrtf(PI / 5.0f);
    }
    if (PHASE) {
        float x1 = w.X1, x2 = w.X2, x1s = x1 * x1, x2s = x2 * x2;
        float c1s = chi_1 * chi_1, c2s = chi_2 * chi_2, dq_1 = quad_1 - 1.0f, dq_2 = quad_2 - 1.0f;
        float do_1 = oct_1 - 1.0f, do_2 = oct_2 - 1.0f;
        float ss = -400.0f * PI * dq_1 * c1s * x1s - 400.0f * PI * dq_2 * c2s * x2s;
        float sss = 10.0f * ((x1s + 308.0f / 3.0f * x1) * chi_1 + (x2s - 89.0f / 3.0f * x2) * chi_2) * dq_1 * x1s * c1s
                  + 10.0f * ((x2s + 308.0f / 3.0f * x2) * chi_2 + (x1s - 89.0f / 3.0f * x1) * chi_1) * dq_2 * x2s * c2s
                  - 440.0f * do_1 * x1 * x1s * c1s * chi_1 - 440.0f * do_2 * x2 * x2s * c2s * chi_2;
        w.spin = 3.0f / (128.0f * w.bbh.eta) * (ss + sss);
    }
    return w;
}

GWSL_HD float planck_taper(float f, float f_start) {
    float f_end = 1.2f * f_start;
    if (f < f_start) return 1.0f;
    if (f > f_end) return 0.0f;
    return 1.0f - 1.0f / (expf((f_end - f_start) / (f - f_start) + (f_end - f_start) / (f - f_end)) + 1.0f);
}

GWSL_HD void nrtidal_amplitude_phase(const NRTidal& w, float f, float* amplitude, float* phase) {
    float a_bbh, phase_bbh;
    phenomd_amplitude_phase(w.bbh, f, &a_bbh, &phase_bbh);
    float x = powf(PI * w.bbh.M_s * f, 2.0f / 3.0f);
    float x_32 = powf(x, 1.5f), x_52 = powf(x, 2.5f);
    // the tidal amplitude (eq. 24 of 1905.06011)
    float poly = (1.0f + 4.157407407407407f * x + 2519.111111111111f * powf(x, 2.89f)) / (1.0f + 13477.8073677f * powf(x, 4.0f));
    float a_tidal = -9.0f * w.kappa * powf(x, 13.0f / 4.0f) * poly * w.amplitude_0;
    *amplitude = planck_taper(f, w.f_merger) * (a_bbh + a_tidal);
    // the tidal phase (eq. 17)
    float num = 1.0f - 12.615214237993088f * x + 19.0537346970349f * x_32 - 21.166863146081035f * x * x
              + 90.55082156324926f * x_52 - 60.25357801943598f * x * x * x;
    float den = 1.0f - 15.111207827736678f * x + 22.195327350624694f * x_32 + 8.064109635305156f * x * x;
    float psi_tidal = -w.kappa * 2.4375f / (w.X1 * w.X2) * x_52 * (num / den);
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
