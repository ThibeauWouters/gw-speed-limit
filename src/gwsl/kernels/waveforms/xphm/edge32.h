// The pieces of IMRPhenomXPHM at the edges of the bins of the likelihood in mixed precision, as the reference design
// computes them on the GPU (its copr32 and edge32 kernels). The model is that of xphm.h and xphm_st.h (the same
// expressions); only the precision of each step differs:
//
//   double precision   the phases (the series of each mode, gamma, alpha_MRD, f t), the place in a node and its
//                      quartics, 1 +- cos(beta), and the reduction of each phase to a turn
//   single precision   the rotations (phasor32), the amplitudes, the direction of (l_x, l_y) (a reciprocal square root,
//                      no arctangent), beta_MRD, the twist, and the products
//
// The double-precision functions of the modes and angles are bound by the double-precision pipe of a GPU, while most
// of their results are of order one and go to the single-precision ratios u of the likelihood.
//
// The twist of each group of modes with the same m' is that of twist_factors (twist.h) written with the rotated spinor
// of the line of sight: the two Wigner sums of a mode are the entries (l, +-m') of the rotation matrix D^l of
// U = Uy(-theta_JN) Uz(-alpha) Uy(beta), which are monomials of the first row (u1, u2) of U, and u1^2, u2^2, u1 u2,
// u1 conj(u2) and |u1|^2 need only exp(i alpha) and cos^2, sin^2, cos sin of beta / 2 and of theta_JN / 2.
#pragma once

#include "waveforms/xphm/xphm_st.h"

namespace gwsl {
namespace xphm {

using Cf = CplxT<float>;
constexpr double INV_2PI = 0.15915494309189533576888376337251436;

// exp(2 pi i turns) in single precision: the turn to (-1/2, 1/2] in double precision (exact), then to the nearest
// quarter and the series of sine (to x^9) and cosine (to x^8) on (-pi/4, pi/4] (errors below 2e-9 and 3e-8)
GWSL_HD Cf phasor32(double turns) {
    constexpr double MAGIC = 0x1.8p52;
    const double k = (turns + MAGIC) - MAGIC;          // the nearest integer
    const float f = (float)(turns - k) * 4.0f;         // in quarter turns
    const float qf = rintf(f);
    const float x = (f - qf) * 1.5707963267948966f, x2 = x * x;
    const float sn = x * fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.7557319e-6f, -1.9841270e-4f), 8.3333333e-3f),
                                      -1.6666667e-1f), 1.0f);
    const float cs = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, 2.4801587e-5f, -1.3888889e-3f), 4.1666667e-2f), -0.5f), 1.0f);
    const int q = (int)qf & 3;                          // rotate (cs, sn) by q quarter turns
    const float cr = (q & 1) ? sn : cs, sr = (q & 1) ? cs : sn;
    return {(q == 1 || q == 2) ? -cr : cr, q >= 2 ? -sr : sr};
}

// (x, y) / |(x, y)|: exp(i atan2(y, x)). A vector too short for single-precision squares takes the arctangent.
GWSL_HD Cf unit32(double x, double y) {
    const float fx = (float)x, fy = (float)y, r2 = fx * fx + fy * fy;
    if (r2 > 1e-30f) {
#ifdef __CUDA_ARCH__
        const float ri = rsqrtf(r2);
#else
        const float ri = 1.0f / sqrtf(r2);
#endif
        return {fx * ri, fy * ri};
    }
    const double a = atan2(y, x);
    return {(float)cos(a), (float)sin(a)};
}

// The powers of Mf of one edge
struct Fq {
    double mf, t, it, log, inv, it5;    // Mf, Mf^(1/3), Mf^(-1/3), log Mf, 1 / Mf, Mf^(-5/3)
    float mff, tf, m76f;                // Mf, Mf^(1/3), Mf^(-7/6)
};

GWSL_HD Fq fq_of(const MassPowers& m, const double* p) {
    Fq x;
    x.mf = p[0] * m.m;
    x.t = p[1] * m.third;
    x.it = p[2] * m.inv_third;
    x.log = p[3] + m.log;
    x.inv = p[4] * m.inv;
    const double it2 = x.it * x.it;
    x.it5 = it2 * it2 * x.it;
    x.mff = (float)x.mf;
    x.tf = (float)x.t;
    x.m76f = (float)(p[5] * m.m76);
    return x;
}

// One term of a mode: (re + i im) exp(i phase), its amplitude in single precision
struct Term32 {
    float re, im;
    double phase;
};

// xas_mode22 (modes.h)
GWSL_HD Term32 xas22_32(const Mode22& m, const Mode22T<float>& g32, const Fq& x) {
    const double f = x.mf, s = x.t;
    const double cut = heaviside(XAS_CUT - f);
    const double linear = m.t0 * f + m.phi_ref;
    if (cut == 0.0) return {0.f, 0.f, linear};
    const double p_ins = heaviside(m.phase_f1 - f);
    const double p_int = heaviside(f - m.phase_f1) * heaviside(m.phase_f2 - f);
    const double p_rd = heaviside(f - m.phase_f2) * cut;
    const double a_ins = heaviside(m.amp_f1 - f);
    const double a_int = heaviside(f - m.amp_f1) * heaviside(m.amp_f2 - f);
    const double a_rd = heaviside(f - m.amp_f2) * cut;
    const float dfr = (float)(f - m.f_ring), f_damp = g32.f_damp;
    double phase = 0.0;
    if (p_ins != 0.0) {
        const double* c = m.phase_ins;
        double p = c[11];
        #pragma unroll 1
        for (int k = 10; k >= 0; --k) p = p * s + c[k];
        const double* l = m.phase_ins_log;
        phase += p_ins * (p * x.it5 + x.log * (l[0] + s * (l[1] + (s * s) * l[2])));
    }
    if (p_int != 0.0) {
        const double* c = m.phase_int;
        const double at = (double)atanf(dfr * (0.5f / f_damp));
        phase += p_int * (c[0] * f + c[1] * x.log + x.inv * (c[2] + x.inv * (c[3] + x.inv * c[4])) + c[5] * at + c[6]);
    }
    if (p_rd != 0.0) {
        const double* c = m.phase_rd;
        const double at = (double)atanf(dfr / f_damp);
        phase += p_rd * (c[0] * f + c[1] * s * s + x.inv * (c[2] + x.inv * x.inv * c[3]) + c[4] * at + c[5]);
    }
    float amp = 0.f;
    if (a_ins != 0.0) {
        const float* c = g32.amp_ins;
        float p = c[9];
        #pragma unroll 1
        for (int k = 8; k >= 0; --k) p = p * x.tf + c[k];
        amp += (float)a_ins * p * x.m76f;
    }
    if (a_int != 0.0) {
        const double* d = m.amp_int;
        amp += (float)a_int / (float)(d[0] + f * (d[1] + f * (d[2] + f * (d[3] + f * d[4]))));
    }
    if (a_rd != 0.0) {
        const float* g = g32.amp_rd;
        amp += (float)a_rd * expf(-dfr * g[0]) * g[1] / (dfr * dfr + g[2]) * x.m76f;
    }
    return {amp, 0.f, linear + phase};
}

// xhm_mode (modes.h)
GWSL_HD Term32 xhm_32(const ModeHM& m, const ModeHMT<float>& g32, const Fq& x) {
    const double Mf = x.mf, t = x.t;
    const float dfr = (float)(Mf - m.f_ring), f_damp = g32.f_damp;
    double phase;
    if (Mf < m.phase_f_in) {
        const double* c = m.phase_ins;
        double s = c[11];
        #pragma unroll 1
        for (int q = 10; q >= 0; --q) s = s * t + c[q];
        const double* l = m.phase_ins_log;
        phase = s * x.it5 + x.log * (l[0] + l[1] * t + l[2] * Mf);
    } else if (Mf < m.phase_f_im) {
        const double* c = m.phase_int;
        const double inv = x.inv;
        phase = c[PHASE_C0] * Mf + c[PHASE_C1] * x.log - c[PHASE_C2] * inv - c[PHASE_C4_3] * (inv * inv * inv)
              + c[PHASE_CL] * (double)atanf(dfr / f_damp);
    } else {
        const double* c = m.phase_rd;
        phase = c[RD_C1] * Mf - c[RD_A2] * x.inv + c[RD_AL] * (double)atanf(dfr / f_damp) + c[RD_C];
    }
    phase += m.phase_shift;
    float amp;
    if (Mf < m.amp_f_in) {
        const float* c = g32.amp_pn;
        const float tf = x.tf;
        float re = c[12], im = c[13];
        #pragma unroll 1
        for (int k = 5; k >= 0; --k) {
            re = re * tf + c[2 * k];
            im = im * tf + c[2 * k + 1];
        }
        const float* r = g32.amp_rho;
        const float t3 = tf * tf * tf, t7 = t3 * t3 * tf;
        amp = (sqrtf(re * re + im * im) + ((r[2] * tf + r[1]) * tf + r[0]) * t7) * x.m76f;
    } else if (Mf < m.amp_f_im) {
        const double* c = m.amp_int;
        double s = c[7];
        #pragma unroll 1
        for (int j = 6; j >= 0; --j) s = s * Mf + c[j];
        amp = (float)s * x.m76f;
    } else if (Mf < m.f_fall) {
        const float dfd = g32.rd_dfd;
        amp = g32.rd_numerator / (expf(g32.rd_lambda * dfr / dfd) * (dfr * dfr + dfd * dfd));
    } else {
        amp = g32.amp_fall * expf(-g32.fall_slope * (float)(Mf - m.f_fall));
    }
    return {amp, 0.f, phase};
}

// mode32 (modes.h)
GWSL_HD int m32_32(const Mode32& m, const Mode32T<float>& g32, const Fq& x, Term32* terms) {
    const double Mf = x.mf, f13 = x.t, inv = x.inv;
    const float fm76 = x.m76f, Mff = x.mff, f13f = x.tf;
    auto at32 = [&]() { return (double)atanf((float)(Mf - m.f_ring) / g32.f_damp); };
    if (Mf >= m.f_im) {
        const double shared = m.rd_linear * Mf + m.rd_const;
        const float d22 = (float)(Mf - m.a22_f_ring);
        const float amp22 = expf(-d22 * g32.a22_gamma_r) * g32.a22_gamma_d13 / (d22 * d22 + g32.a22_gamma_d2);
        const float a22 = amp22 * g32.amp_norm * fm76;
        double phi22 = 0.0;
        if (Mf < XAS_CUT) {
            const double mrd = m.p22_c0 * Mf + 1.5 * m.p22_c1 * (f13 * f13) - m.p22_c2 * inv - m.p22_c4_3 * (inv * inv * inv)
                             + m.p22_cl_fd * (double)atanf((float)(Mf - m.p22_f_ring) / g32.p22_f_damp);
            phi22 = m.p22_inv_eta * (mrd + m.p22_beta0 + m.p22_beta1 * Mf);
        }
        terms[0] = {g32.mu22[0] * a22, g32.mu22[1] * a22, phi22 + m.t0 * Mf + m.phi_ref + shared};
        float amp_lm;
        if (Mf < m.f_aux) {
            amp_lm = (float)(m.aux[0] + Mf * (m.aux[1] + Mf * (m.aux[2] + Mf * m.aux[3])));
        } else if (Mf < m.f_fall) {
            const float dfr = (float)(Mf - m.f_ring), dfd = g32.lor_dfd;
            amp_lm = g32.lor_numerator * expf(-dfr * g32.lor_lambda / dfd) / (dfr * dfr + dfd * dfd);
        } else {
            amp_lm = g32.amp_fall * expf(-g32.fall_slope * (float)(Mf - m.f_fall));
        }
        const double phi_lm = m.s_phi0 + m.s_alpha0 * Mf - m.s_alpha2 * inv - (1.0 / 3.0) * m.s_alpha4 * (inv * inv * inv)
                            + m.s_alpha_l * at32();
        terms[1] = {g32.mu32[0] * amp_lm, g32.mu32[1] * amp_lm, phi_lm + shared};
        return 2;
    }
    float amp;
    if (Mf < m.f_in) {
        const float f23 = f13f * f13f, f43 = Mff * f13f, f53 = Mff * f23, f2 = Mff * Mff;
        float pn[14];
        for (int i = 0; i < 14; ++i) pn[i] = g32.amp_pn[i];
        const float re = pn[0] + f13f * pn[2] + f23 * pn[4] + Mff * pn[6] + f43 * pn[8] + f53 * pn[10] + f2 * pn[12];
        const float im = pn[1] + f13f * pn[3] + f23 * pn[5] + Mff * pn[7] + f43 * pn[9] + f53 * pn[11] + f2 * pn[13];
        const float xx = Mff / g32.f_in, x13 = f13f * g32.inv_cbrt_f_in, x2 = xx * xx;
        const float rescaled = g32.pn_gf * sqrtf(re * re + im * im) + g32.rho[0] * (x2 * x13)
                             + g32.rho[1] * (x2 * x13 * x13) + g32.rho[2] * (x2 * xx);
        amp = g32.amp_norm * fm76 * rescaled;
    } else {
        const double* c = m.amp_int;
        double poly = c[7];
        #pragma unroll 1
        for (int j = 6; j >= 0; --j) poly = poly * Mf + c[j];
        amp = fm76 * (float)poly;
    }
    double phase;
    if (Mf < m.f_match_in) {
        const double f23 = f13 * f13, f43 = Mf * f13, f53 = Mf * f23, f2 = Mf * Mf;
        const double f73 = f2 * f13, f83 = f2 * f23, f3 = f2 * Mf, f103 = f3 * f13, f113 = f3 * f23;
        const double lf = x.log;
        const double* t = m.tf2;
        const double tf2 = t[0] + t[1] * f23 + t[2] * Mf + t[3] * f43 + t[4] * f53 * lf + t[5] * f2 + t[6] * f2 * lf
                         + t[7] * f73 + t[8] * f83 + t[9] * f83 * lf;
        const double ins = tf2 + (m.sigma[0] * f83 + m.sigma[1] * f3 + m.sigma[2] * f103 + m.sigma[3] * f113);
        phase = ins * m.ins_scale * x.it5 + m.ins_linear * Mf + m.ins_const;
    } else {
        const double* c = m.phase_int;
        phase = c[P32_C0] * Mf + c[P32_CL] * at32() + c[P32_C1] * x.log - c[P32_C2] * inv
              - (1.0 / 3.0) * c[P32_C4] * (inv * inv * inv) - 0.5 * c[P32_C3] * (inv * inv) + c[P32_CONST];
    }
    terms[0] = {amp, 0.f, phase};
    return 1;
}

// The five co-precessing modes of an edge below the cut of the twist (xphm_coprecessing_at)
GWSL_HD void copr32(const Modes& modes, const ModesT<float>& g32, double amp0, const Fq& x, Cf* hl) {
    const float scale = (float)amp0 * 0.5f;
    auto real_value = [](const Term32& t, float s) {
        const Cf z = phasor32(t.phase * INV_2PI);
        const float a = s * t.re;
        return Cf{a * z.re, a * z.im};
    };
    auto value = [](const Term32& t, float s) { return cmul(Cf{s * t.re, s * t.im}, phasor32(t.phase * INV_2PI)); };
    Term32 t32[2];
    const int n32 = m32_32(modes.m32, g32.m32, x, t32);
    hl[0] = real_value(xhm_32(modes.m21, g32.m21, x), scale);
    hl[1] = real_value(xas22_32(modes.m22, g32.m22, x), scale);
    if (n32 > 1) {
        const Cf a = value(t32[0], -scale), b = value(t32[1], -scale);
        hl[2] = {a.re + b.re, a.im + b.im};
    } else {
        hl[2] = real_value(t32[0], -scale);
    }
    hl[3] = real_value(xhm_32(modes.m33, g32.m33, x), -scale);
    hl[4] = real_value(xhm_32(modes.m44, g32.m44, x), scale);
}

// ------------------------------------------------------------------------------------------------------ the angles
// Of a group m': exp(i alpha), exp(-i m' epsilon), and cos^2, sin^2, |cos sin| of beta / 2
struct Ang32 {
    Cf z, e;
    float c2, s2, cs;
};

// Of a source, for its edges
struct Row32 {
    double cE;              // F_ref + epsilon_0: -m' epsilon = m' (F - cE)
    Cf zoff;                // exp(i alpha_offset)
    float kappa, hb[3];     // of beta_MRD
    bool off_pi;
    float q0, q1, q2;       // cos^2, sin^2 and sqrt(cos sin) of theta_JN / 2, from the harmonics
    double c2z_d, s2z_d;    // the rotation of the polarisations
    double shift, alpha_off;    // of the row of the solve (SpinTaylorRow)
};

GWSL_HD Row32 row32_of(const XPHMST& w) {
    Row32 r;
    r.cE = w.head.F_ref + w.row.eps0;
    r.zoff = phasor32(w.row.alpha_off * INV_2PI);
    r.kappa = (float)w.row.kappa;
    for (int i = 0; i < 3; ++i) r.hb[i] = (float)w.head.beta[i];
    r.off_pi = w.head.beta[3] != 0.0;
    const double cc = sqrt(w.w.observer.y[Y2 + 4] * (1.0 / 0.6307831305050401));
    const double ss = sqrt(w.w.observer.y[Y2] * (1.0 / 0.6307831305050401));
    r.q0 = (float)cc;
    r.q1 = (float)ss;
    r.q2 = (float)sqrt(cc * ss);
    r.c2z_d = w.w.observer.cos_2zeta;
    r.s2z_d = w.w.observer.sin_2zeta;
    r.shift = w.row.shift;
    r.alpha_off = w.row.alpha_off;
    return r;
}

GWSL_HD int node_index_near(const Nodes& n, double u, int side, int j) {
    const double* nu = n.u(side);
    const int count = n.count(side);
    const bool lo = j == 0 || (side == 0 ? nu[j] <= u : nu[j] >= u);
    const bool hi = j + 1 >= count || !(side == 0 ? nu[j + 1] <= u : nu[j + 1] >= u);
    return lo && hi ? j : node_index(n, u, side);
}

// The SpinTaylor angles of group mp at the angle frequency mf, with u = (pi mf)^(-1/3) and 1 / mf (spintaylor_rotation)
GWSL_HD Ang32 angles32(const SpinTaylorHead& h, const Nodes& n, const Row32& c, double mf, double u, double inv_mf,
                       int mp) {
    Ang32 o;
    int side_h = -1, j_h = 0;
    if (mf < h.f_trans) {
        side_h = u > n.u_ref ? 0 : 1;
        j_h = node_index(n, u, side_h);
        const double* q = n.c(side_h) + (long)j_h * NODE;
        const double th = (u - n.u(side_h)[j_h]) * q[0];
        const double* a = q + 2;
        const double lx = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4])));
        const double ly = a[5] + th * (a[6] + th * (a[7] + th * (a[8] + th * a[9])));
        const double lz = a[10] + th * (a[11] + th * (a[12] + th * (a[13] + th * a[14])));
        o.z = cmul(unit32(lx, ly), c.zoff);
        o.c2 = (float)(fabs(1.0 + lz) * 0.5);
        o.s2 = (float)(fabs(1.0 - lz) * 0.5);
        o.cs = sqrtf(o.c2 * o.s2);
    } else {
        const double i2 = inv_mf * inv_mf;
        o.z = phasor32((c.alpha_off - (h.alpha[0] + i2 * (h.alpha[2] + i2 * h.alpha[1]))) * INV_2PI);
        if (h.flat) {
            const float cb = (float)h.cos_sign;
            o.c2 = fabsf(1.f + cb) * 0.5f;
            o.s2 = fabsf(1.f - cb) * 0.5f;
            o.cs = 0.f;
        } else {        // beta = small + (0 or pi): the half angles without the difference 1 - cos(beta)
            const float i1 = (float)inv_mf;
            const float small = expf(-(float)mf * c.kappa) * i1 * i1 * (c.hb[0] + i1 * (c.hb[1] + i1 * c.hb[2]));
            const float sh = sinf(0.5f * small), ch = cosf(0.5f * small);
            const float cbh = c.off_pi ? -sh : ch, sbh = c.off_pi ? ch : sh;
            o.c2 = cbh * cbh;
            o.s2 = sbh * sbh;
            o.cs = fabsf(cbh * sbh);
        }
    }
    // gamma at mf + shift: u there by its series when shift / mf is small
    const double d = c.shift * inv_mf, mfd = mf + c.shift;
    const double ud = d < 0.03 ? u * (1.0 - d * (1.0 / 3 - d * (2.0 / 9 - d * (14.0 / 81 - d * (35.0 / 243)))))
                               : inv_cbrt(PI * mfd);
    const double km = mp * INV_2PI;
    if (mfd <= h.f_switch) {
        const int side = ud > n.u_ref ? 0 : 1;
        const int j = side == side_h ? node_index_near(n, ud, side, j_h) : node_index(n, ud, side);
        const double* q = n.c(side) + (long)j * NODE;
        const double th = (ud - n.u(side)[j]) * q[0];
        const double *a = q + 2, *b = q + 17;
        const double lx = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4])));
        const double ly = a[5] + th * (a[6] + th * (a[7] + th * (a[8] + th * a[9])));
        const double g = b[0] + th * (b[1] + th * (b[2] + th * (b[3] + th * b[4])));
        Cf v = unit32(lx, ly);                  // exp(-i s theta), s the chart sign
        if (q[1] > 0.0) v.im = -v.im;
        Cf vm = v;
        if (mp >= 2) {
            const Cf v2 = cmul(v, v);
            vm = mp == 2 ? v2 : mp == 3 ? cmul(v2, v) : cmul(v2, v2);
        }
        o.e = cmul(phasor32((g - c.cE) * km), vm);
    } else {
        const double i1 = PI * (ud * ud * ud);
        o.e = phasor32(((h.F_switch - mrd_integral(h, i1 * i1)) - c.cE) * km);
    }
    return o;
}

// The MSA angles of group mp at the angle frequency mf (xphm_edge), in the form of angles32
GWSL_HD Ang32 msa_angles32(const Msa& msa, double mf, int mp) {
    double alpha, epsilon, cos_beta;
    msa_angles(msa, mf, mp, &alpha, &epsilon, &cos_beta);
    Ang32 o;
    o.z = phasor32(alpha * INV_2PI);
    o.e = phasor32(-mp * epsilon * INV_2PI);
    o.c2 = (float)(fabs(1.0 + cos_beta) * 0.5);
    o.s2 = (float)(fabs(1.0 - cos_beta) * 0.5);
    o.cs = sqrtf(o.c2 * o.s2);
    return o;
}

// -------------------------------------------------------------------------------------------------------- the twist
constexpr float TW22 = 0.6307831305050401f, TW21 = 1.2615662610100802f, TW32 = 0.7463526651802308f,
                TW325 = 3.731763325901154f, TW33 = 1.8281831978578629f, TW44 = 4.478115991081385f;

// (hp, hc) of twist_mode from the two sums: even l: minus + star, i (minus - star); odd l: minus - star, i (minus + star)
GWSL_HD void twist_pair(Cf star, Cf minus, bool odd, Cf* hp, Cf* hc) {
    const float sr = odd ? -star.re : star.re, si = odd ? -star.im : star.im;
    *hp = {minus.re + sr, minus.im + si};
    *hc = {si - minus.im, minus.re - sr};
}

// The twist (hp, hc) of the modes of group mp from its angles (q0, q1, q2 of the row), each given to put(k, hp, hc)
template <class Put>
GWSL_HD void twist32(const Row32& c, const Ang32& a, int mp, Put put) {
    const float zr = a.z.re, zi = a.z.im;
    const float tp = c.q0 * a.c2, tq = c.q1 * a.s2, tr = 2.f * c.q2 * a.cs, tp2 = c.q0 * a.s2, tq2 = c.q1 * a.c2;
    const Cf A = {(tp + tq) * zr + tr, (tp - tq) * zi}, B = {(tp2 + tq2) * zr - tr, (tp2 - tq2) * zi};    // u1^2, u2^2
    Cf hp, hc;
    if (mp == 1) {
        const Cf C = {(c.q1 - c.q0) * a.cs * zr + c.q2 * (a.c2 - a.s2), -a.cs * zi};                        // u1 u2
        const Cf st = cmul(A, C), mi = cmul(C, B);
        twist_pair({TW21 * st.re, TW21 * st.im}, {TW21 * mi.re, -TW21 * mi.im}, false, &hp, &hc);
        put(0, hp, hc);
        return;
    }
    const Cf A2 = cmul(A, A), B2 = cmul(B, B);      // u1^4; u2^4 (the second sum has its conjugate)
    if (mp == 2) {
        twist_pair({TW22 * A2.re, TW22 * A2.im}, {TW22 * B2.re, -TW22 * B2.im}, false, &hp, &hc);
        put(1, hp, hc);
        const float n1 = tp + tq + tr * zr, n2 = 1.f - n1;                                                  // |u1|^2, |u2|^2
        const float ws = TW32 * n1 - TW325 * n2, wm = TW325 * n1 - TW32 * n2;
        twist_pair({ws * A2.re, ws * A2.im}, {wm * B2.re, -wm * B2.im}, true, &hp, &hc);
        put(2, hp, hc);
        return;
    }
    const Cf H = {(c.q1 - c.q0) * a.cs + c.q2 * (a.c2 - a.s2) * zr, c.q2 * zi};                            // u1 conj(u2)
    const Cf B2c = {B2.re, -B2.im};
    if (mp == 3) {
        const Cf st = cmul(A2, H), mi = cmul(B2c, H);
        twist_pair({-TW33 * st.re, -TW33 * st.im}, {TW33 * mi.re, TW33 * mi.im}, true, &hp, &hc);
        put(3, hp, hc);
        return;
    }
    const Cf H2 = cmul(H, H), st = cmul(A2, H2), mi = cmul(B2c, H2);
    twist_pair({TW44 * st.re, TW44 * st.im}, {TW44 * mi.re, TW44 * mi.im}, false, &hp, &hc);
    put(4, hp, hc);
}

}  // namespace xphm
}  // namespace gwsl
