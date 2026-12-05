// IMRPhenomXPHM with the precession angles of the multiple-scale analysis (MSA, PrecVersion 223, LAL's default), as
// gwsl.xphm computes it with ripple: the co-precessing (2, 1), (2, 2), (3, 2), (3, 3) and (4, 4) modes of IMRPhenomXHM
// (modes.h), twisted up with the MSA angles (msa.h, twist.h).
//
// xphm_setup computes everything that depends only on the source, once; xphm_pieces then gives the five modes and
// their twist factors at one frequency, with no state, so that a CPU loop over the frequencies and the threads of a
// GPU, one for each frequency, call it alike. The pieces are those of gwsl.xphm.mode_pieces: h_k, the co-precessing
// mode (-1)^l h_lm at the distance of the source, divided by 2 and zero above the cut of the twist, and t_plus_k,
// t_cross_k, its twist factors, such that h_+ = sum_k h_k t_plus_k and h_x = sum_k h_k t_cross_k, in the order
// (2, 1), (2, 2), (3, 2), (3, 3), (4, 4). The modes with m' = 1, 2, 2, 3, 4 are multiplied by exp(i m' phi_ref) when
// the reference phase changes, which the likelihood can use to marginalise over it.
//
// The final spin of the remnant, which sets the ringdown, is PhenomXPFinalSpinMod 3 by default (that of LAL's
// PrecVersion 223: the spins averaged over the precession cycle), or 2 (the in-plane spins at f_ref, which LAL keeps
// where the SpinTaylor angles of PrecVersion 320 fall back to these angles; see gwsl.xphm_st). As in ripple, the final
// spin of option 2 is not limited to 1 here.
//
// Everything is in double precision. The phase of the inspiral is thousands of radians at the lowest frequencies and
// must be found to a small fraction of a radian, and the MSA angles come from the roots of a cubic that are close
// together for nearly aligned spins, where the precision of the inputs is amplified many times; single precision is not
// enough for either. The twist factors are of order one and are a template on the real type (twist.h).
#pragma once

#include "waveforms/xphm/modes_setup.h"
#include "waveforms/xphm/msa.h"
#include "waveforms/xphm/twist.h"

namespace gwsl {
namespace xphm {

// What a frequency needs of a source
struct XPHM {
    double m_sec;           // the total mass [s], as LAL rounds it
    double amp0;            // the amplitude at the distance of the source
    double mf_cut;          // the cut of the twist in Mf
    Modes modes;
    Observer observer;
    Msa msa;
};

// LAL's total mass in seconds: the masses to SI and back
GWSL_HD double lal_m_sec(double m1, double m2) {
    return ((m1 * MSUN) / MSUN + (m2 * MSUN) / MSUN) * MTSUN;
}

// The cut of the twist in Mf (ripple's mf_twist_cutoff, as LAL rounds it)
GWSL_HD double twist_cut(double eta, double chi1, double chi2, double m_sec) {
    const double delta = sqrt(fmax(1.0 - 4.0 * eta, 0.0));
    const double chi_eff = 0.5 * (1.0 + delta) * chi1 + 0.5 * (1.0 - delta) * chi2;
    return ((chi_eff > 0.99 ? 0.33 : 0.3) / m_sec) * m_sec;
}

// The final spins of PhenomXPFinalSpinMod 3: the aligned final spin with the precession-averaged spins (ripple's
// build_pWF22 with msa_SAv2). The ringdown and damping frequencies of the (2, 2) mode take it through ripple's chip,
// which is zero where the averaged final spin is below the aligned one.
GWSL_HD FinalSpin final_spin_averaged(const fits::Base& b, const MsaAverages& m) {
    const double a = final_spin_aligned(b.eta, b.chi1, b.chi2);
    const double mm1 = 0.5 * (1.0 + b.delta), mm2 = 0.5 * (1.0 - b.delta);
    const double l_final = a - mm1 * mm1 * b.chi1 - mm2 * mm2 * b.chi2;
    const double a_prec = sqrt(m.s_av2 + l_final * l_final + 2.0 * l_final * (m.s1l + m.s2l));
    const double chip = sqrt(fmax(a_prec * a_prec - a * a, 0.0)) / (mm1 * mm1), perp = chip * mm1 * mm1;
    return {copysign(1.0, a) * sqrt(perp * perp + a * a), copysign(1.0, a) * a_prec};
}

// The final spin of PhenomXPFinalSpinMod 2: the aligned final spin with the in-plane spins at f_ref
GWSL_HD FinalSpin final_spin_in_plane(const fits::Base& b, double m1, double m2, const double* chi1, const double* chi2) {
    const double a = final_spin_aligned(b.eta, b.chi1, b.chi2);
    const double ma = m1 / (m1 + m2), mb = m2 / (m1 + m2), mm1 = 0.5 * (1.0 + b.delta);
    const double sx = chi1[0] * ma * ma + chi2[0] * mb * mb, sy = chi1[1] * ma * ma + chi2[1] * mb * mb;
    const double perp = sqrt(sx * sx + sy * sy) / (ma * ma) * mm1 * mm1;
    const double af = copysign(1.0, a) * sqrt(perp * perp + a * a);
    return {af, af};
}

// The source. m1 >= m2: the detector-frame masses [solar masses]; chi1, chi2: the dimensionless spins in LAL's frame
// at f_ref (L along z, the line of sight in the x-z plane); distance [Mpc]; inclination: of L to the line of sight at
// f_ref; phi_ref: the reference phase; f_ref [Hz]; final_spin_mod: 3 or 2 (see above).
GWSL_HD void xphm_setup(double m1, double m2, const double* chi1, const double* chi2, double distance,
                        double inclination, double phi_ref, double f_ref, XPHM* w, int final_spin_mod = 3) {
    const double total = m1 + m2;
    const fits::Base b = base_of(m1, m2, chi1[2], chi2[2]);
    w->m_sec = lal_m_sec(m1, m2);
    w->amp0 = total * MRSUN * total * MTSUN / (distance * MPC);
    w->mf_cut = twist_cut(m1 * m2 / (total * total), chi1[2], chi2[2], w->m_sec);
    const JFrame frame = j_frame(m1, m2, chi1, chi2, phi_ref, inclination, f_ref, true);
    harmonics(frame.theta_jn, w->observer.y);
    w->observer.cos_2zeta = cos(2.0 * frame.zeta);
    w->observer.sin_2zeta = sin(2.0 * frame.zeta);
    MsaAverages averages;
    msa_setup(m1, m2, chi1, chi2, f_ref, frame.kappa, frame.phi_j, &w->msa, &averages);
    const FinalSpin af = final_spin_mod == 3 ? final_spin_averaged(b, averages)
                                             : final_spin_in_plane(b, m1, m2, chi1, chi2);
    modes_setup(m1, m2, chi1[2], chi2[2], f_ref, af, &w->modes);
}

// The sign (-1)^l of mode k, which the pieces carry
GWSL_HD double mode_sign(int k) {
    return k == 2 || k == 3 ? -1.0 : 1.0;
}

// The co-precessing modes h_k at the powers x of Mf, below the cut of the twist
GWSL_HD void xphm_coprecessing_at(const XPHM& w, const Powers& x, Complex* h) {
    modes_at(w.modes, x, h);
    for (int k = 0; k < N_MODES; ++k) {
        const double s = mode_sign(k) * w.amp0 / 2.0;
        h[k] = {s * h[k].re, s * h[k].im};
    }
}

// The co-precessing modes h_k at the frequency f [Hz] (zero above the cut of the twist)
GWSL_HD void xphm_coprecessing(const XPHM& w, double f, Complex* h) {
    const double Mf = f * w.m_sec;
    if (!(Mf <= w.mf_cut)) {
        for (int k = 0; k < N_MODES; ++k) h[k] = {0.0, 0.0};
        return;
    }
    xphm_coprecessing_at(w, powers_of(Mf), h);
}

// The pieces at the frequency f [Hz]: h, t_plus, t_cross, each N_MODES values
template <class T = double>
GWSL_HD void xphm_pieces(const XPHM& w, double f, Complex* h, Complex* t_plus, Complex* t_cross) {
    xphm_coprecessing(w, f, h);
    const double Mf = f * w.m_sec;
    Angles a;
    for (int j = 0; j < 4; ++j) {
        double alpha;
        msa_angles(w.msa, Mf, j + 1, &alpha, &a.epsilon[j], &a.cos_beta[j]);
        a.exp_alpha[j] = phasor(alpha);
    }
    twist_factors<T>(w.observer, a, t_plus, t_cross);
}

// ------------------------------------------------------------------------------------------------- along the edges
// The likelihood evaluates the pieces at the same frequencies (the edges of its bins) for every source: the powers of
// f that the modes need are made once for each edge, and those of Mf from them and the powers of the total mass of a
// source, without a cube root or a logarithm for each edge.
constexpr int EDGE_POWERS = 6;      // f, f^(1/3), f^(-1/3), log f, 1 / f, f^(-7/6)

GWSL_HD void edge_powers(double f, double* p) {
    const double t = cbrt(f);
    p[0] = f;
    p[1] = t;
    p[2] = 1.0 / t;
    p[3] = log(f);
    p[4] = 1.0 / f;
    p[5] = 1.0 / (f * sqrt(t));
}

struct MassPowers {
    double m, third, inv_third, log, inv, m76;  // M, M^(1/3), M^(-1/3), log M, 1 / M, M^(-7/6) [s]
};

GWSL_HD MassPowers mass_powers(double m_sec) {
    const double t = cbrt(m_sec);
    return {m_sec, t, 1.0 / t, log(m_sec), 1.0 / m_sec, 1.0 / (m_sec * sqrt(t))};
}

// The powers of Mf at an edge, and (Mf)^(-1/3)
GWSL_HD Powers edge_powers_of_mf(const MassPowers& m, const double* p, double* inv_third) {
    *inv_third = p[2] * m.inv_third;
    return {p[0] * m.m, p[1] * m.third, p[3] + m.log, p[4] * m.inv, p[5] * m.m76};
}

// The pieces at an edge with powers p of f; false (and nothing computed) above the cut of the twist, where the modes
// are zero
template <class T = double>
GWSL_HD bool xphm_edge(const XPHM& w, const MassPowers& m, const double* p, Complex* h, Complex* t_plus,
                       Complex* t_cross) {
    double inv_third;
    const Powers x = edge_powers_of_mf(m, p, &inv_third);
    if (!(x.mf <= w.mf_cut)) return false;
    xphm_coprecessing_at(w, x, h);
    Angles a;
    for (int j = 0; j < 4; ++j) {
        double alpha;
        msa_angles(w.msa, x.mf, j + 1, &alpha, &a.epsilon[j], &a.cos_beta[j]);
        a.exp_alpha[j] = phasor(alpha);
    }
    twist_factors<T>(w.observer, a, t_plus, t_cross);
    return true;
}

}  // namespace xphm
}  // namespace gwsl
