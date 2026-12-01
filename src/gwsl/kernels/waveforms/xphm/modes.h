// The co-precessing modes of IMRPhenomXPHM, in double precision: the (2, 2) mode of IMRPhenomXAS and the (2, 1),
// (3, 3), (4, 4) and (3, 2) modes of IMRPhenomXHM, the last with the mixing of its ringdown with the (2, 2) mode.
//
// The modes are those of ripple's XLALSimIMRPhenomXHMGethlmModes with phi0 = 0 (gwsl.ripple_st, IMRPhenomXHM.py).
// They are computed in two steps: modes_setup (modes_setup.h) finds the coefficients of each mode in each of its
// regions of frequency (struct Modes) from the parameters of a source, and modes_at (here) evaluates the five modes at
// one frequency from them, with few operations.
#pragma once

#include "waveforms/xphm/fits.h"

namespace gwsl {
namespace xphm {

// One term of a co-precessing mode: (re + i im) exp(i phase). A mode without mixing is one term with im = 0; the
// (3, 2) mode has two terms in its ringdown. The phase is kept as an angle, so that a caller can rotate it further
// before it takes the exponential.
struct Term {
    double re, im, phase;
};

GWSL_HD Complex term_value(const Term& t) {
    return cmul(Complex{t.re, t.im}, phasor(t.phase));
}

// ------------------------------------------------------------------------------------------------- the (2, 2) mode
// h_22(Mf) = amplitude(Mf) exp(i (t0 Mf + phase(Mf) + phi_ref)), as IMRPhenomXAS.Phase and .Amp. Each region is a
// Heaviside step of ripple (1/2 at its bound), so that a frequency at a bound takes the mean of the two regions, as in
// ripple. Above Mf = 0.3 the mode is zero.
constexpr double XAS_CUT = 0.3;

template <class T>
struct Mode22T {
    T t0, phi_ref;                      // the linear term of the phase and the constant that aligns it at f_ref
    T phase_f1, phase_f2;               // the bounds of the regions of the phase ...
    T amp_f1, amp_f2;                   // ... and of the amplitude
    T f_ring, f_damp;
    T phase_ins[12];                    // the inspiral phase: sum_k phase_ins[k] s^(k - 5), s = Mf^(1/3) ...
    T phase_ins_log[3];                 // ... plus log Mf (c_5 + c_6 s + c_8 s^3)
    T phase_int[7];                     // the intermediate phase (xas_phase_int)
    T phase_rd[6];                      // the merger-ringdown phase (xas_phase_rd)
    T amp_ins[10];                      // the inspiral amplitude: Mf^(-7/6) sum_k amp_ins[k] s^k
    T amp_int[5];                       // the intermediate amplitude: 1 / (a polynomial in Mf)
    T amp_rd[3];                        // the ringdown amplitude: Mf^(-7/6) exp(-x g0) g1 / (x^2 + g2), x = Mf - f_ring
};
using Mode22 = Mode22T<double>;

GWSL_HD double heaviside(double x) {
    return x > 0.0 ? 1.0 : (x < 0.0 ? 0.0 : 0.5);
}

GWSL_HD double xas_phase_ins(const Mode22& m, double s, double log_f) {
    const double* c = m.phase_ins;
    double p = c[11];
    for (int k = 10; k >= 0; --k) p = p * s + c[k];
    const double* l = m.phase_ins_log;
    const double s2 = s * s;
    return p / (s2 * s2 * s) + log_f * (l[0] + s * (l[1] + s2 * l[2]));
}

// b0 f + b1 log f - b2 / f - b3 / (2 f^2) - b4 / (3 f^3) + the Lorentzian term + the shift to the inspiral
GWSL_HD double xas_phase_int(const Mode22& m, double f, double log_f, double inv) {
    const double* c = m.phase_int;
    const double x = (f - m.f_ring) / (2.0 * m.f_damp);
    return c[0] * f + c[1] * log_f + inv * (c[2] + inv * (c[3] + inv * c[4])) + c[5] * atan(x) + c[6];
}

// c0 f + 1.5 c1 f^(2/3) - c2 / f - c4 / (3 f^3) + the Lorentzian term + the shift to the intermediate region
GWSL_HD double xas_phase_rd(const Mode22& m, double f, double s, double inv) {
    const double* c = m.phase_rd;
    const double x = (f - m.f_ring) / m.f_damp;
    return c[0] * f + c[1] * s * s + inv * (c[2] + inv * inv * c[3]) + c[4] * atan(x) + c[5];
}

GWSL_HD Term xas_mode22(const Mode22& m, const Powers& x) {
    const double f = x.mf;
    const double cut = heaviside(XAS_CUT - f);
    const double linear = m.t0 * f + m.phi_ref;
    if (cut == 0.0) return Term{0.0, 0.0, linear};
    const double p_ins = heaviside(m.phase_f1 - f);
    const double p_int = heaviside(f - m.phase_f1) * heaviside(m.phase_f2 - f);
    const double p_rd = heaviside(f - m.phase_f2) * cut;
    const double a_ins = heaviside(m.amp_f1 - f);
    const double a_int = heaviside(f - m.amp_f1) * heaviside(m.amp_f2 - f);
    const double a_rd = heaviside(f - m.amp_f2) * cut;
    const double s = x.third;
    double phase = 0.0;
    if (p_ins != 0.0) phase += p_ins * xas_phase_ins(m, s, x.log);
    if (p_int != 0.0) phase += p_int * xas_phase_int(m, f, x.log, x.inv);
    if (p_rd != 0.0) phase += p_rd * xas_phase_rd(m, f, s, x.inv);
    double amp = 0.0;
    if (a_ins != 0.0) {
        const double* c = m.amp_ins;
        double p = c[9];
        for (int k = 8; k >= 0; --k) p = p * s + c[k];
        amp += a_ins * p * x.m76;
    }
    if (a_int != 0.0) {     // ripple's f^(7/6) / polynomial times f^(-7/6)
        const double* d = m.amp_int;
        amp += a_int / (d[0] + f * (d[1] + f * (d[2] + f * (d[3] + f * d[4]))));
    }
    if (a_rd != 0.0) {
        const double* g = m.amp_rd;
        const double dx = f - m.f_ring;
        amp += a_rd * exp(-dx * g[0]) * g[1] / (dx * dx + g[2]) * x.m76;
    }
    return Term{amp, 0.0, linear + phase};
}

// ------------------------------------------------------------------------------------ the (2, 1), (3, 3), (4, 4) modes
// h_lm = amplitude exp(i phase), each in three regions of its phase and four of its amplitude
template <class T>
struct ModeHMT {
    T phase_f_in, phase_f_im;           // the bounds of the regions of the phase
    T f_ring, f_damp;
    T phase_ins[12];                    // the inspiral phase: sum_k phase_ins[k] t^(k - 5), t = Mf^(1/3) ...
    T phase_ins_log[3];                 // ... plus log Mf (l_0 + l_1 t + l_2 Mf)
    T phase_int[5];                     // the intermediate phase: c0 Mf + c1 log Mf - c2 / Mf - (c4 / 3) / Mf^3 + cl atan
    T phase_rd[4];                      // the ringdown phase: c1 Mf + c, - a2 / Mf + al atan
    T phase_shift;                      // the constant that aligns the mode with the (2, 2) mode
    T amp_f_in, amp_f_im;               // the bounds of the regions of the amplitude
    T amp_pn[14];                       // the inspiral amplitude: |sum_k amp_pn[k] t^k| (complex coefficients) ...
    T amp_rho[3];                       // ... plus the pseudo-PN terms t^7, t^8, t^9; all times Mf^(-7/6)
    T amp_int[8];                       // the intermediate amplitude: Mf^(-7/6) sum_j amp_int[j] Mf^j
    T rd_numerator, rd_lambda, rd_dfd;        // the ringdown: numerator / (exp(lambda x / dfd) (x^2 + dfd^2))
    T f_fall, amp_fall, fall_slope;           // above f_fall: amp_fall exp(-slope (Mf - f_fall))
};
using ModeHM = ModeHMT<double>;

enum { PHASE_C0, PHASE_C1, PHASE_C2, PHASE_C4_3, PHASE_CL };       // ModeHM.phase_int
enum { RD_C1, RD_C, RD_A2, RD_AL };                                 // ModeHM.phase_rd

GWSL_HD Term xhm_mode(const ModeHM& m, const Powers& x) {
    const double Mf = x.mf, t = x.third;
    double phase;
    if (Mf < m.phase_f_in) {        // the (2, 2) inspiral series, rescaled, with the linear terms
        const double* c = m.phase_ins;
        double s = c[11];
        for (int q = 10; q >= 0; --q) s = s * t + c[q];
        const double t2 = t * t;
        const double* l = m.phase_ins_log;
        phase = s / (t2 * t2 * t) + x.log * (l[0] + l[1] * t + l[2] * Mf);
    } else if (Mf < m.phase_f_im) {
        const double* c = m.phase_int;
        const double inv = x.inv;
        phase = c[PHASE_C0] * Mf + c[PHASE_C1] * x.log - c[PHASE_C2] * inv - c[PHASE_C4_3] * (inv * inv * inv)
              + c[PHASE_CL] * atan((Mf - m.f_ring) / m.f_damp);
    } else {
        const double* c = m.phase_rd;
        phase = c[RD_C1] * Mf - c[RD_A2] * x.inv + c[RD_AL] * atan((Mf - m.f_ring) / m.f_damp) + c[RD_C];
    }
    phase += m.phase_shift;

    double amp;
    if (Mf < m.amp_f_in) {
        const double* c = m.amp_pn;
        double re = c[12], im = c[13];
        for (int k = 5; k >= 0; --k) {
            re = re * t + c[2 * k];
            im = im * t + c[2 * k + 1];
        }
        const double* r = m.amp_rho;
        const double t3 = t * t * t, t7 = t3 * t3 * t;
        amp = (sqrt(re * re + im * im) + ((r[2] * t + r[1]) * t + r[0]) * t7) * x.m76;
    } else if (Mf < m.amp_f_im) {
        const double* c = m.amp_int;
        double s = c[7];
        for (int j = 6; j >= 0; --j) s = s * Mf + c[j];
        amp = s * x.m76;
    } else if (Mf < m.f_fall) {
        const double dfr = Mf - m.f_ring, dfd = m.rd_dfd;
        amp = m.rd_numerator / (exp(m.rd_lambda * dfr / dfd) * (dfr * dfr + dfd * dfd));
    } else {
        amp = m.amp_fall * exp(-m.fall_slope * (Mf - m.f_fall));
    }
    return Term{amp, 0.0, phase};
}

// -------------------------------------------------------------------------------------------------- the (3, 2) mode
// ripple's _compute_32_hlm at one frequency. Below the ringdown the mode is one term; in the ringdown it is the sum of
// the spheroidal (3, 2) part and the part that the (2, 2) mode mixes into it, each with its mixing coefficient.
template <class T>
struct Mode32T {
    T f_in, f_match_in, f_im;           // the end of the inspiral amplitude and phase, the start of the ringdown
    T amp_norm, pn_gf;
    T amp_pn[14];                       // the inspiral amplitude: amp_norm Mf^(-7/6) (pn_gf |PN| + pseudo-PN terms)
    T rho[3], inv_cbrt_f_in;
    T tf2[10];                          // the inspiral phase: the TaylorF2 terms of the (2, 2) mode ...
    T sigma[4];                         // ... and its pseudo-PN terms
    T ins_scale, ins_linear, ins_const;
    T amp_int[8];                       // the intermediate amplitude: Mf^(-7/6) sum_j amp_int[j] Mf^j
    T phase_int[7];                     // the intermediate phase: c0, cl, c1, c2, c4, c3, const
    T f_ring, f_damp;                   // of the (3, 2) mode
    T rd_linear, rd_const;              // the ringdown phase shared by both parts
    T mu22[2];                          // the mixing coefficient of the (2, 2) part (conjugate) ...
    T a22_f_ring, a22_gamma_r, a22_gamma_d2, a22_gamma_d13;            // ... its amplitude ...
    T p22_c0, p22_c1, p22_c2, p22_c4_3, p22_cl_fd, p22_f_ring, p22_f_damp, p22_beta0, p22_beta1, p22_inv_eta;
    T t0, phi_ref;                      // ... and its phase
    T mu32[2];                          // the mixing coefficient of the spheroidal part (conjugate) ...
    T f_aux, f_fall;                    // ... its amplitude: a cubic below f_aux, a Lorentzian to f_fall, then a fall
    T aux[4];
    T lor_numerator, lor_lambda, lor_dfd, amp_fall, fall_slope;
    T s_phi0, s_alpha0, s_alpha2, s_alpha4, s_alpha_l;                 // ... and its phase
};
using Mode32 = Mode32T<double>;

enum { P32_C0, P32_CL, P32_C1, P32_C2, P32_C4, P32_C3, P32_CONST };  // Mode32.phase_int

// The terms of h_32 at Mf; returns their count (1 or 2)
GWSL_HD int mode32(const Mode32& m, const Powers& x, Term* terms) {
    const double Mf = x.mf, f13 = x.third, inv = x.inv, fm76 = x.m76;
    if (Mf >= m.f_im) {
        const double shared = m.rd_linear * Mf + m.rd_const;
        // the (2, 2) part: conj(mu322) amp22 amp_norm Mf^(-7/6) exp(i phi22). The (2, 2) phase is in its merger-ringdown
        // region here: its start 0.6 (0.5 f_ring + f_ISCO) + ... is below f_ring22 - f_damp22 / 2.
        const double d22 = Mf - m.a22_f_ring;
        const double amp22 = exp(-d22 * m.a22_gamma_r) * m.a22_gamma_d13 / (d22 * d22 + m.a22_gamma_d2);
        const double a22 = amp22 * m.amp_norm * fm76;
        double phi22 = 0.0;
        if (Mf < XAS_CUT) {
            const double mrd = m.p22_c0 * Mf + 1.5 * m.p22_c1 * (f13 * f13) - m.p22_c2 * inv
                             - m.p22_c4_3 * (inv * inv * inv) + m.p22_cl_fd * atan((Mf - m.p22_f_ring) / m.p22_f_damp);
            phi22 = m.p22_inv_eta * (mrd + m.p22_beta0 + m.p22_beta1 * Mf);
        }
        terms[0] = {m.mu22[0] * a22, m.mu22[1] * a22, phi22 + m.t0 * Mf + m.phi_ref + shared};
        // the spheroidal part: conj(mu323) amp_lm exp(i phi_lm)
        double amp_lm;
        if (Mf < m.f_aux) {
            amp_lm = m.aux[0] + m.aux[1] * Mf + m.aux[2] * (Mf * Mf) + m.aux[3] * (Mf * Mf * Mf);
        } else if (Mf < m.f_fall) {
            const double dfr = Mf - m.f_ring, dfd = m.lor_dfd;
            amp_lm = m.lor_numerator * exp(-dfr * m.lor_lambda / dfd) / (dfr * dfr + dfd * dfd);
        } else {
            amp_lm = m.amp_fall * exp(-m.fall_slope * (Mf - m.f_fall));
        }
        const double phi_lm = m.s_phi0 + m.s_alpha0 * Mf - m.s_alpha2 * inv - (1.0 / 3.0) * m.s_alpha4 * (inv * inv * inv)
                            + m.s_alpha_l * atan((Mf - m.f_ring) / m.f_damp);
        terms[1] = {m.mu32[0] * amp_lm, m.mu32[1] * amp_lm, phi_lm + shared};
        return 2;
    }

    double amp;
    if (Mf < m.f_in) {
        const double f23 = f13 * f13, f43 = Mf * f13, f53 = Mf * f23, f2 = Mf * Mf;
        const double* pn = m.amp_pn;
        const double re = pn[0] + f13 * pn[2] + f23 * pn[4] + Mf * pn[6] + f43 * pn[8] + f53 * pn[10] + f2 * pn[12];
        const double im = pn[1] + f13 * pn[3] + f23 * pn[5] + Mf * pn[7] + f43 * pn[9] + f53 * pn[11] + f2 * pn[13];
        const double r = Mf / m.f_in, r13 = f13 * m.inv_cbrt_f_in, r2 = r * r;
        const double rescaled = m.pn_gf * sqrt(re * re + im * im) + m.rho[0] * (r2 * r13) + m.rho[1] * (r2 * r13 * r13)
                              + m.rho[2] * (r2 * r);
        amp = m.amp_norm * fm76 * rescaled;
    } else {
        double poly = 0.0, power = 1.0;
        for (int j = 0; j < 8; ++j) {
            poly += m.amp_int[j] * power;
            power *= Mf;
        }
        amp = fm76 * poly;
    }

    double phase;
    if (Mf < m.f_match_in) {        // (m / 2) / eta phi22_ins(Mf) + (LambdaPN + C1INSP) Mf + CINSP + the shift
        const double f23 = f13 * f13, f43 = Mf * f13, f53 = Mf * f23, f2 = Mf * Mf;
        const double f73 = f2 * f13, f83 = f2 * f23, f3 = f2 * Mf, f103 = f3 * f13, f113 = f3 * f23;
        const double lf = x.log;
        const double* t = m.tf2;
        const double tf2 = t[0] + t[1] * f23 + t[2] * Mf + t[3] * f43 + t[4] * f53 * lf + t[5] * f2 + t[6] * f2 * lf
                         + t[7] * f73 + t[8] * f83 + t[9] * f83 * lf;
        const double ins = tf2 + (m.sigma[0] * f83 + m.sigma[1] * f3 + m.sigma[2] * f103 + m.sigma[3] * f113);
        phase = ins * m.ins_scale / f53 + m.ins_linear * Mf + m.ins_const;
    } else {
        const double* c = m.phase_int;
        phase = c[P32_C0] * Mf + c[P32_CL] * atan((Mf - m.f_ring) / m.f_damp) + c[P32_C1] * x.log - c[P32_C2] * inv
              - (1.0 / 3.0) * c[P32_C4] * (inv * inv * inv) - 0.5 * c[P32_C3] * (inv * inv) + c[P32_CONST];
    }
    terms[0] = {amp, 0.0, phase};
    return 1;
}

// The five co-precessing modes of a source
template <class T>
struct ModesT {
    Mode22T<T> m22;
    ModeHMT<T> m21, m33, m44;
    Mode32T<T> m32;
};
using Modes = ModesT<double>;

// The coefficients of the modes in single precision, for the parts of the GPU's edges that take them in single precision
// (xphm/edge32.h): a conversion for each row, not for each edge (a conversion is double-precision work)
GWSL_HD void modes_float(const Modes& m, ModesT<float>* f) {
    const double* a = reinterpret_cast<const double*>(&m);
    float* b = reinterpret_cast<float*>(f);
    for (int i = 0; i < (int)(sizeof(Modes) / sizeof(double)); ++i) b[i] = (float)a[i];
}

// The modes (2, 1), (2, 2), (3, 2), (3, 3), (4, 4) at the frequency of x, as ripple's h_lm with phi0 = 0 (without the
// sign (-1)^l and the amplitude at the distance of the source)
GWSL_HD void modes_at(const Modes& m, const Powers& x, Complex* h) {
    Term t32[2];
    const int n32 = mode32(m.m32, x, t32);
    h[0] = term_value(xhm_mode(m.m21, x));
    h[1] = term_value(xas_mode22(m.m22, x));
    h[2] = term_value(t32[0]);
    if (n32 > 1) h[2] = cadd(h[2], term_value(t32[1]));
    h[3] = term_value(xhm_mode(m.m33, x));
    h[4] = term_value(xhm_mode(m.m44, x));
}

}  // namespace xphm
}  // namespace gwsl
