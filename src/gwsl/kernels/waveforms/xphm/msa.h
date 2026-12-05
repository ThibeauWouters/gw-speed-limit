// The precession angles of IMRPhenomXPHM from the multiple-scale analysis (MSA) of the spins, PrecVersion 223, in
// double precision: alpha, epsilon and cos(beta) of a mode with azimuthal number m' at a frequency.
//
// msa_setup makes the constants of a source (IMRPhenomX_Initialize_MSA_System with expansion order 5, and the offsets
// of the angles at f_ref), and msa_angles evaluates the angles (IMRPhenomX_Return_phi_zeta_costhetaL_MSA), as in
// ripple's compute_msa_precession_setup and compute_evolved_spin_given_setup (gwsl.ripple_st, IMRPhenomX/
// initialize_MSA_system.py and LALSimIMRPhenomX_precession.py). We rewrite some of ripple's steps in forms that give
// the same values with fewer transcendental functions or less loss of precision:
//   - the roots of the cubic of the spin magnitude come from one sine and cosine, and the pair of roots that collide
//     from a quadratic after the isolated root is divided out;
//   - the Jacobi sn of the nutation comes from the arithmetic-geometric mean (as GSL's gsl_sf_elljac_e);
//   - the MSA corrections of phi_z and zeta are in closed form with one sine and cosine and two arctangents (see
//     msa_corrections), which also removes the loss of precision of ripple's form where S_-^2 - (J - L)^2 goes to zero
//     (there one unit in the last place of S_-^2 moved ripple's angles by up to 3e-7 rad);
//   - the incomplete elliptic integral of psi0 is Carlson's R_F (as GSL's gsl_sf_ellint_F); ripple integrates it with
//     the trapezoidal rule on 1000 points, which differs from the exact value by up to about 1e-7 rad.
#pragma once

#include "waveforms/xphm/common.h"

namespace gwsl {
namespace xphm {

// The constants of the MSA angles of a source
struct Msa {
    double eta, eta2, eta3, eta4, inv_eta;
    double s_av, s_av2, inv_s_av, inv_s_av2;    // the spin magnitude averaged over a nutation cycle
    double q, delta;                            // m2 / m1 < 1 and (1 - q) / (1 + q)
    double alpha_offset, epsilon_offset;        // the offsets that put the angles in the J frame at f_ref
    double c1, c1_over_eta;
    double s_eff, dot_s1_ln, dot_s2_ln, s0_norm, s1_norm2, s2_norm2;
    double psi0, psi1, psi2, g0;                // the phase of the nutation
    double omega_z[6], phi_z0;                  // the coefficients of phi_z ...
    double omega_zeta[6], zeta0;                // ... and of zeta
    double l_coef[5];                           // the 3PN orbital angular momentum
    // the values of the constants above that every frequency uses (msa_hoist)
    double b2, b0, c1_, c2_, c3_, d1, d2, d3;   // the cubic of the spin magnitude, as polynomials in L and J^2 - L^2
    double j[6];                                // phi_z: J (j0 / v^2 + j1 / v + j2 + j3 v + j4 v^2 + j5 v^3) ...
    double log1, log2;                          // ... plus two logarithms
    double z[6];                                // zeta: eta times omega_zeta
};

// Clip that keeps a NaN, as jnp.clip
GWSL_HD double clip(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

// acos as XLA computes it (jnp.arccos)
GWSL_HD double xla_acos(double x) {
    return atan2(sqrt((1.0 - x) * (1.0 + x)), x);
}

// jnp.nan_to_num(x, nan=0.0): NaN gives 0 and an infinity the largest finite value of its sign
GWSL_HD double nan_to_num(double x) {
    if (x != x) return 0.0;
    if (x == INFINITY) return 1.7976931348623157e308;
    if (x == -INFINITY) return -1.7976931348623157e308;
    return x;
}

// One Newton step on y^3 = x with the exact residual (fma gives the exact error of a product): from a seed within a
// few units in the last place, the correctly rounded cube root, as ripple's cbrt_cr
GWSL_HD double cbrt_refine(double x, double y) {
    const double y2 = y * y, e2 = fma(y, y, -y2), y3 = y2 * y, e3 = fma(y2, y, -y3);
    const double residual = (y3 - x) + (e3 + e2 * y);
    if (y2 == 0.0) return y;
    return y - residual / (3.0 * y2);
}

GWSL_HD double cbrt_cr(double x) {
    return cbrt_refine(x, cbrt(x));
}

// The values of the constants that every frequency uses: the coefficients of the spin cubic as polynomials in L and
// J^2 - L^2, phi_z as J times a polynomial in v and 1 / v plus two logarithms, and zeta with eta in its coefficients
GWSL_HD void msa_hoist(Msa* r) {
    const double S1 = r->s1_norm2, S2 = r->s2_norm2, q = r->q, delta = r->delta, eta = r->eta, Seff = r->s_eff;
    const double inv_q = 1.0 / q, omq = (1.0 - q) * inv_q, dS = S1 - S2;
    // B = (L^2 + S1) q + 2 L Seff - 2 J^2 - S1 - S2 + (L^2 + S2) / q, with J^2 = L^2 + (J^2 - L^2)
    r->b2 = q + inv_q - 2.0;
    r->b0 = S1 * q - S1 - S2 + S2 * inv_q;
    // C = (J^2 - L^2)^2 - 2 L Seff (J^2 - L^2) - 2 omq L^2 (S1 - q S2) + 4 eta L^2 Seff^2 - 2 delta dS Seff L
    //     + 2 omq (q S1 - S2) J^2
    r->c1_ = 2.0 * omq * (q * S1 - S2);
    r->c2_ = 2.0 * omq * ((q * S1 - S2) - (S1 - q * S2)) + 4.0 * eta * Seff * Seff;
    r->c3_ = -2.0 * delta * dS * Seff;
    // D = omq (S2 - q S1) (J^2 - L^2)^2 + delta^2 dS^2 L^2 / eta + 2 delta L Seff dS (J^2 - L^2)
    r->d1 = omq * (S2 - q * S1);
    r->d2 = delta * delta * (dS * dS) * r->inv_eta;
    r->d3 = 2.0 * delta * Seff * dS;
    // phi_z (IMRPhenomX_Return_phiz_MSA): each term collected by its powers of v
    const double inveta = r->inv_eta, eta2 = r->eta2, eta4 = r->eta4, c1 = r->c1;
    const double SAv = r->s_av, SAv2 = r->s_av2, invSAv = r->inv_s_av, invSAv2 = r->inv_s_av2;
    const double c12 = c1 * c1, inveta2 = inveta * inveta, inveta3 = inveta2 * inveta, inveta4 = inveta2 * inveta2;
    const double invSAv3 = invSAv2 * invSAv, invSAv4 = invSAv2 * invSAv2, invSAv5 = invSAv4 * invSAv;
    const double* w = r->omega_z;
    const double g = c12 - eta2 * SAv2;
    r->j[0] = w[0] * inveta4 * (-eta4 * (1.0 / 3.0));
    r->j[1] = w[0] * inveta4 * (-c1 * eta2 * (1.0 / 6.0)) + w[1] * (-0.5 * inveta2 * eta2);
    r->j[2] = w[0] * inveta4 * (0.5 * c12 - SAv2 * eta2 * (1.0 / 3.0)) + w[1] * (-0.5 * inveta2 * c1) - w[2];
    r->j[3] = w[3] + w[4] * (0.5 * invSAv2 * c1) - w[5] * (0.5 * c12 * invSAv4 - eta2 * invSAv2 * (1.0 / 3.0));
    r->j[4] = w[4] * (0.5 * invSAv2 * SAv2) + w[5] * (c1 * invSAv2 * (1.0 / 6.0));
    r->j[5] = w[5] * (1.0 / 3.0);
    r->log1 = w[0] * (-0.5 * c1 * inveta) * (c12 * inveta4 - SAv2 * inveta2) + w[1] * (0.5 * inveta3 * g)
            - w[2] * (c1 * inveta) - w[3] * eta;
    r->log2 = w[2] * SAv + w[3] * (c1 * invSAv) - w[4] * (0.5 * invSAv3 * g) + w[5] * (0.5 * c1 * invSAv5 * g);
    for (int k = 0; k < 6; ++k) r->z[k] = eta * r->omega_zeta[k];
}

// sn(u | m)^2 from the arithmetic-geometric mean (gsl_sf_elljac_e): one sine and cosine, then multiplications,
// additions and divisions. The input is m1 = 1 - m, so that m1 keeps its precision for m near 1. The loop stops at
// GSL's tolerance: 5 steps for m1 = 1e-2, 7 for m1 = 1e-12 (and below 2 DBL_EPSILON, GSL's limit of m = 1).
constexpr int AGM_STEPS = 10;

GWSL_HD double jacobi_sn2(double u, double m1) {
    // GSL's limit m = 1 (|m - 1| < 2 DBL_EPSILON): sn = tanh(u). The mean below does not converge there (nu stays 0)
    // and gives 0 / 0. It is reached where two roots of the cubic of the spin magnitude coincide, S3^2 = S_-^2, as for
    // spins almost along the orbital angular momentum with the secondary's opposite (e.g. the first fiducial of a weak
    // event, which has tilts of 1e-3 and pi - 1e-3).
    if (m1 < 4.440892098500626e-16) {
        const double t = tanh(u);
        return t * t;
    }
    double mu[AGM_STEPS + 1], nu[AGM_STEPS + 1];
    mu[0] = 1.0;
    nu[0] = sqrt(m1);
    double mu_n = 1.0;
    int n = 0;
    for (int i = 0; i < AGM_STEPS; ++i) {
        if (!(fabs(mu[i] - nu[i]) > 8.881784197001252e-16 * (mu[i] + nu[i]))) break;
        mu[i + 1] = 0.5 * (mu[i] + nu[i]);
        nu[i + 1] = sqrt(mu[i] * nu[i]);
        mu_n = mu[i + 1];
        n = i + 1;
    }
    const double s = sin(u * mu_n), c = cos(u * mu_n);
    // GSL takes the form of the cotangent when |sin| >= |cos|, so that t stays <= 1
    const bool tangent = fabs(s) < fabs(c);
    double t = mu_n * ((tangent ? s : c) / (tangent ? c : s));
    // GSL: r = t^2 / mu_(i+1), t *= d, d = (r + nu_i) / (r + mu_i); the new d is (t^2 + nu_i mu_(i+1)) /
    // (t^2 + mu_i mu_(i+1)), one division
    double d = 1.0;
    for (int i = AGM_STEPS - 1; i >= 0; --i) {
        if (i < n) {
            const double t2 = t * t;
            t *= d;
            d = fma(nu[i], mu[i + 1], t2) / fma(mu[i], mu[i + 1], t2);
        }
    }
    // sn = sign(cos) t / (d hypot(1, t)), or sign(sin) / hypot(1, t)
    const double t2 = t * t;
    return (tangent ? t2 : 1.0) / ((tangent ? d * d : 1.0) * (1.0 + t2));
}

// The three roots S3^2 <= S_-^2 <= S_+^2 of the cubic of the spin magnitude (IMRPhenomX_Return_Roots_MSA). The input
// J2mL2 = J^2 - L^2 is exact, without the subtraction.
GWSL_HD void msa_roots(const Msa& r, double L, double J2mL2, double* S32, double* Smi2, double* Spl2) {
    const double Seff2L = 2.0 * r.s_eff * L, L2 = L * L;
    constexpr double third = 1.0 / 3.0;
    const double B = fma(r.b2, L2, Seff2L) - 2.0 * J2mL2 + r.b0;
    const double C = J2mL2 * (J2mL2 + (r.c1_ - Seff2L)) + L * fma(r.c2_, L, r.c3_);
    const double D = J2mL2 * fma(r.d1, J2mL2, r.d3 * L) + r.d2 * L2;
    const double B2 = B * B, B3 = B2 * B, BC = B * C;
    const double p = C - B2 * third;
    const double qc = (2.0 / 27.0) * B3 - BC * third + D;
    // with m3 = -p / 3 > 0 and k = 1 / sqrt(m3): sqrt(m3) = m3 k and 1.5 qc / (p sqrt(m3)) = -qc k^3 / 2. Other m3 (NaN,
    // zero or negative) take ripple's form.
    const double m3 = -p * third;
    double sqrtarg, acosarg;
    if (m3 > 0.0) {
        const double k = 1.0 / sqrt(m3);
        sqrtarg = m3 * k;
        acosarg = clip(-0.5 * qc * (k * k * k), -1.0, 1.0);
    } else {
        sqrtarg = sqrt(m3);
        acosarg = clip(1.5 * qc / (p * sqrtarg), -1.0, 1.0);
    }
    const double theta = xla_acos(acosarg) * third;
    const double s1 = r.dot_s1_ln, s2 = r.dot_s2_ln;
    const bool invalid = theta != theta || sqrtarg != sqrtarg || s1 == 1.0 || s2 == 1.0 || s1 == -1.0 || s2 == -1.0
                      || r.s1_norm2 == 0.0 || r.s2_norm2 == 0.0;
    if (invalid) {
        *Smi2 = r.s0_norm * r.s0_norm;
        *Spl2 = *Smi2 + 1e-9;
        *S32 = 0.0;
        return;
    }
    // theta is in [0, pi / 3]. The roots in increasing order are 2 sqrtarg cos(x) - B / 3 for x = theta + 2 pi / 3,
    // theta - 2 pi / 3 and theta. The upper pair is the closer pair for theta >= pi / 6, that is for acosarg <= 0. The
    // isolated root comes from one sine and cosine, with cos(theta + 2 pi / 3) = -c / 2 - (sqrt 3 / 2) s.
    const double s = sin(theta), c = cos(theta);
    const bool upper_pair_collides = acosarg <= 0.0;
    const double r_iso = 2.0 * sqrtarg * (upper_pair_collides ? -0.5 * c - 0.8660254037844386 * s : c) - B * third;
    // the pair that collides comes from the quadratic factor left after dividing out the isolated root
    const double sum_direct = -B - r_iso;
    const double prod_direct = C - r_iso * sum_direct;
    const bool r_iso_dominates = fabs(r_iso) > fabs(sum_direct);
    const double inv_r_iso = 1.0 / (r_iso_dominates ? r_iso : 1.0);
    const double prod_deflated = -D * inv_r_iso;
    const double sum_deflated = (C - prod_deflated) * inv_r_iso;
    const double pair_sum = r_iso_dominates ? sum_deflated : sum_direct;
    const double pair_prod = r_iso_dominates ? prod_deflated : prod_direct;
    const double disc = pair_sum * pair_sum - 4.0 * pair_prod;
    const double pair_diff = sqrt(disc < 0.0 ? 0.0 : disc);     // keeps a NaN
    const double pair_hi = 0.5 * (pair_sum + pair_diff), pair_lo = 0.5 * (pair_sum - pair_diff);
    *S32 = upper_pair_collides ? r_iso : pair_lo;
    *Smi2 = fabs(upper_pair_collides ? pair_lo : pair_hi);
    *Spl2 = fabs(upper_pair_collides ? pair_hi : r_iso);
}

// The MSA corrections to phi_z and zeta (IMRPhenomX_Return_MSA_Corrections_MSA) in closed form. Let a = J - L,
// b = J + L, eps = S+^2 - S-^2, w = 1 - Seff v, A = S+^2 - a^2, As = S-^2 - a^2, B = b^2 - S+^2, Cs = b^2 - S-^2,
// ga = a^2 - S3^2, gb = b^2 - S3^2, ka = a^2 - 2 eta Seff a - delta (S1^2 - S2^2), and f(x) = (x - S3^2)(x - S-^2)
// (x - S+^2) the cubic. For eps > 0 these identities are exact:
//   d0 = A B, d0 + d2 + d4 = As Cs, sqrt|d2^2 - 4 d0 d4| = 4 L J eps, nc = As / A, nd = Cs / B,
//   the correction of zeta = Cphi - Dphi, f(a^2) = ga A As = L^2 ka^2 / eta,
//   c0 eps^2 + c2 eps A + c4 A^2 = 3 J L v^5 w eps^2 ka, and the same with -B and kb for b.
// Thus, with Tc = atan(tan psi) - atan(sqrt|nc| tan psi) and Td the same with nd,
//   Cphi = sign(A w) sqrt|ga| Tc / sqrt(S+^2 - S3^2),  Dphi = -sign(ga Cs w) sqrt|gb| Td / sqrt(S+^2 - S3^2).
// For eps < 0 ripple's two terms change places, and both corrections have the factor -sign(ga). ripple's form divides
// ka by sqrt|As|, and both go to zero together where As touches zero; here ga As = L^2 ka^2 / (eta A) gives the smaller
// of ga and As without cancellation. inv_ps = 1 / (S+^2 - S3^2).
GWSL_HD void msa_corrections(const Msa& r, double v, double L, double a, double b, double psi, double Spl2, double Smi2,
                             double S32, double inv_ps, double* phiz_corr, double* zeta_corr) {
    const double w = 1.0 - r.s_eff * v;
    const double eps = Spl2 - Smi2;
    const double A = fma(-a, a, Spl2), B = fma(b, b, -Spl2);
    const double Cs = fma(b, b, -Smi2), gb = fma(b, b, -S32);
    const double As_direct = fma(-a, a, Smi2), ga_direct = fma(a, a, -S32);
    const double ka = a * (a - 2.0 * r.eta * r.s_eff) - r.delta * (r.s1_norm2 - r.s2_norm2);
    const double ga_As = L * ka * ka / (v * A);      // L^2 / eta = L / v
    const bool near_s3 = fabs(As_direct) > fabs(ga_direct);
    const double quotient = ga_As / (near_s3 ? As_direct : ga_direct);
    const double ga = near_s3 ? quotient : ga_direct;
    const double As = near_s3 ? As_direct : quotient;
    const double kc = As == 0.0 ? 0.0 : fabs(As) / sqrt(fabs(As * A));     // sqrt|As / A|
    const double kd = Cs == 0.0 ? 0.0 : fabs(Cs) / sqrt(fabs(Cs * B));     // sqrt|Cs / B|
    // atan(x) - atan(k x) = atan((1 - k) x / (1 + k x^2)) for k >= 0. With x = tan psi this is
    // atan((1 - k) s c / (c^2 + k s^2)), which also wraps psi as ripple's atan(tan psi). 1 - k = (1 - k^2) / (1 + k), with
    // 1 - kc^2 = eps / A for A As >= 0 (thus ga >= 0) and 1 - kd^2 = -eps / B for B Cs >= 0.
    const double s = sin(psi), c = cos(psi);
    const double sc = s * c, c2 = c * c, s2 = s * s;
    const bool pc = ga >= 0.0, pd = B * Cs >= 0.0;
    const double Tc = atan((pc ? eps : 1.0 - kc) * sc / ((pc ? A * (1.0 + kc) : 1.0) * (c2 + kc * s2)));
    const double Td = atan((pd ? -eps : 1.0 - kd) * sc / ((pd ? B * (1.0 + kd) : 1.0) * (c2 + kd * s2)));
    const double ra = sqrt(fabs(ga) * inv_ps), rb = sqrt(fabs(gb) * inv_ps);
    const bool neg_c = (A < 0.0) != (w < 0.0);
    const bool neg_d = !(((ga < 0.0) != (Cs < 0.0)) != (w < 0.0));
    const double Cphi = (neg_c ? -ra : ra) * Tc;
    const double Dphi = (neg_d ? -rb : rb) * Td;
    const double sign = (eps > 0.0 || ga < 0.0) ? 1.0 : -1.0;
    const double x = sign * (Cphi + Dphi), y = sign * (Cphi - Dphi);
    *phiz_corr = x != x ? 0.0 : x;
    *zeta_corr = y != y ? 0.0 : y;
}

// phi_z (IMRPhenomX_Return_phiz_MSA): J times a polynomial in v and 1 / v, plus two logarithms
GWSL_HD double msa_phiz(const Msa& r, double v, double inv_v, double J) {
    const double eta = r.eta, c1 = r.c1;
    const double log1 = log(fabs(c1 + eta * (J + eta * inv_v)));     // c1 + J eta + eta L
    const double log2 = log(fabs(c1 + v * (J * r.s_av + r.s_av2)));
    const double poly = fma(inv_v, fma(inv_v, r.j[0], r.j[1]), r.j[2]) + v * fma(v, fma(v, r.j[5], r.j[4]), r.j[3]);
    return nan_to_num(fma(J, poly, fma(r.log1, log1, r.log2 * log2)) + r.phi_z0);
}

// zeta (IMRPhenomX_Return_zeta_MSA)
GWSL_HD double msa_zeta(const Msa& r, double v, double inv_v, double log_v) {
    const double inner = fma(inv_v, fma(inv_v, fma(inv_v, r.z[0], r.z[1]), r.z[2]),
                             fma(r.z[3], log_v, v * fma(v, r.z[5], r.z[4])));
    return nan_to_num(inner + r.zeta0);
}

// alpha, epsilon and cos(beta) at v, with log_v = log(v) (IMRPhenomX_Return_phi_zeta_costhetaL_MSA)
GWSL_HD void msa_angles_v(const Msa& r, double v, double log_v, double* alpha, double* epsilon, double* cos_beta) {
    const double eta = r.eta, SAv2 = r.s_av2, c1_over_eta = r.c1_over_eta;
    const double inv_v = 1.0 / v;
    const double L = eta * inv_v;
    // J^2 - L^2 = 2 L c1 / eta + S_av^2 without the subtraction, then J - L = (J^2 - L^2) / (J + L)
    const double J2mL2 = fma(2.0 * L, c1_over_eta, SAv2);
    const double J = sqrt(L * L + J2mL2);
    const double b = J + L, a = J2mL2 / b;
    const double v2 = v * v;
    const double* k = r.l_coef;
    const double L3 = L * (1.0 + v2 * (k[0] + v * k[1] + v2 * (k[2] + v * k[3] + v2 * k[4])));
    const double J3_2 = L3 * L3 + 2.0 * L3 * c1_over_eta + SAv2;
    double S32, Smi2, Spl2;
    msa_roots(r, L, J2mL2, &S32, &Smi2, &Spl2);
    const double psi = r.psi0 - 0.75 * r.g0 * r.delta * (1.0 + r.psi1 * v + r.psi2 * v2) * (inv_v * inv_v * inv_v);
    // |S|^2 from the Jacobi sn (eqs. 23 and 25 of arXiv:1703.03967), with m = (S-^2 - S+^2) / (S3^2 - S+^2) and
    // 1 - m = (S-^2 - S3^2) / (S+^2 - S3^2)
    const double inv_ps = 1.0 / (Spl2 - S32);
    double sn2 = 0.0;
    if (!(fabs(Smi2 - Spl2) < 1e-5)) sn2 = jacobi_sn2(psi, (Smi2 - S32) * inv_ps);
    const double S2 = Spl2 + (Smi2 - Spl2) * sn2;
    double phiz_corr = 0.0, zeta_corr = 0.0;
    if (fabs(Smi2 - Spl2) > 1.0e-5) msa_corrections(r, v, L, a, b, psi, Spl2, Smi2, S32, inv_ps, &phiz_corr, &zeta_corr);
    *alpha = (msa_phiz(r, v, inv_v, J) + phiz_corr) - r.alpha_offset;
    *epsilon = (msa_zeta(r, v, inv_v, log_v) + zeta_corr) - r.epsilon_offset;
    *cos_beta = clip(0.5 * (J3_2 + L3 * L3 - S2) / (L3 * sqrt(J3_2)), -1.0, 1.0);
}

// alpha, epsilon and cos(beta) of the mode with azimuthal number m' at the geometric frequency Mf
// (compute_evolved_spin_given_setup). Above Mf = 0.33 all three are 0, as in ripple.
GWSL_HD void msa_angles(const Msa& r, double Mf, int m, double* alpha, double* epsilon, double* cos_beta) {
    if (!(Mf <= 0.33)) {
        *alpha = *epsilon = *cos_beta = 0.0;
        return;
    }
    const double v = cbrt_cr(PI * Mf * (2.0 / m));     // LAL's grouping of the argument
    msa_angles_v(r, v, log(v), alpha, epsilon, cos_beta);
}

// ------------------------------------------------------------------------------------------------------ the set-up
// Carlson's R_F by duplication. 9 steps take the three arguments to within 4e-6 of their mean, and the series has the
// error of that to the power 6.
GWSL_HD double carlson_rf(double x, double y, double z) {
    for (int i = 0; i < 9; ++i) {
        const double sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        const double lambda = sx * (sy + sz) + sy * sz;
        x = 0.25 * (x + lambda);
        y = 0.25 * (y + lambda);
        z = 0.25 * (z + lambda);
    }
    const double mu = (x + y + z) * (1.0 / 3.0), inv = 1.0 / mu;
    const double dx = 1.0 - x * inv, dy = 1.0 - y * inv, dz = -(dx + dy);
    const double e2 = dx * dy - dz * dz, e3 = dx * dy * dz;
    return (1.0 + (e2 * (1.0 / 24.0) - 0.1 - e3 * (3.0 / 44.0)) * e2 + e3 * (1.0 / 14.0)) / sqrt(mu);
}

// The incomplete elliptic integral of the first kind F(phi, k) with s = sin(phi), |phi| <= pi / 2, k2 = k^2
// (gsl_sf_ellint_F)
GWSL_HD double ellint_f(double s, double k2) {
    return s * carlson_rf(1.0 - s * s, 1.0 - k2 * (s * s), 1.0);
}

// The precession-averaged projections of the spins on L, which the final spin of PhenomXPFinalSpinMod 3 uses
struct MsaAverages {
    double s_av2, s1l, s2l;
};

// The constants of the MSA angles of a source. m1 >= m2 [solar masses]; chi1, chi2: the spins in the frame of L at
// f_ref; kappa, phi_j: of the J frame of PrecVersion 223 (frame.h).
GWSL_HD void msa_setup(double m1_in, double m2_in, const double* chi1, const double* chi2, double f_ref, double kappa,
                       double phi_j, Msa* r, MsaAverages* averages = nullptr) {
    *r = Msa{};
    // LAL's masses: to SI and back, eta from the difference of the masses, q from the mass fractions
    const double m1si = m1_in * MSUN, m2si = m2_in * MSUN, m1 = m1si / MSUN, m2 = m2si / MSUN, total = m1 + m2;
    const double dm = fabs((m1 - m2) / total), eta = fmin(fabs(0.25 * (1.0 - dm * dm)), 0.25);
    const double x1 = m1 / total, x2 = m2 / total, total_si = m1 * MSUN + m2 * MSUN;
    const double eta2 = eta * eta, eta3 = eta * eta2, eta4 = eta * eta3, inveta = 1.0 / eta;
    const double q = x2 / x1, delta = (1.0 - q) / (1.0 + q), q2 = q * q;
    // the spins with their dimensions, in the frame with L along z
    const double f1 = eta / q, f2 = eta * q;
    const double ax = chi1[0] * f1, ay = chi1[1] * f1, az = chi1[2] * f1;
    const double bx = chi2[0] * f2, by = chi2[1] * f2, bz = chi2[2] * f2;
    const double s1n = sqrt(ax * ax + ay * ay + az * az), s2n = sqrt(bx * bx + by * by + bz * bz);
    const double v0 = cbrt_cr(PI * (m1si + m2si) * (G_SI / C_SI) / (C_SI * C_SI) * f_ref), v02 = v0 * v0;
    const double L0 = eta / v0;
    const double dotS1L = az, dotS2L = bz, dotS1S2 = ax * bx + ay * by + az * bz;
    const double Seff = (1.0 + q) * dotS1L + (1.0 + 1.0 / q) * dotS2L;
    const double sx = ax + bx, sy = ay + by, sz = az + bz, S0n2 = sx * sx + sy * sy + sz * sz;
    // |chi| m^2 with the mass fractions of LAL's precession struct
    double S1n2, S2n2;
    {
        const double c1 = sqrt(chi1[0] * chi1[0] + chi1[1] * chi1[1] + chi1[2] * chi1[2]);
        const double c2 = sqrt(chi2[0] * chi2[0] + chi2[1] * chi2[1] + chi2[2] * chi2[2]);
        const double a = m1si / total_si, b = m2si / total_si, n1 = fabs(c1) * (a * a), n2 = fabs(c2) * (b * b);
        S1n2 = n1 * n1;
        S2n2 = n2 * n2;
    }
    auto beta = [&](double a, double b) { return dotS1L * (a + b * q) + dotS2L * (a + b / q); };
    r->eta = eta;
    r->eta2 = eta2;
    r->eta3 = eta3;
    r->eta4 = eta4;
    r->inv_eta = inveta;
    r->q = q;
    r->delta = delta;
    r->s_eff = Seff;
    r->dot_s1_ln = dotS1L / s1n;
    r->dot_s2_ln = dotS2L / s2n;
    r->s0_norm = sqrt(S0n2);
    r->s1_norm2 = S1n2;
    r->s2_norm2 = S2n2;
    // the 3PN orbital angular momentum (LALSimInspiralFDPrecAngles_internals.c)
    r->l_coef[0] = 1.5 + eta * (1.0 / 6.0);
    r->l_coef[1] = beta(-14.0 / 6.0, -1.5);
    r->l_coef[2] = 27.0 / 8.0 + eta * (-19.0 / 8.0) + eta * eta * (1.0 / 24.0);
    r->l_coef[3] = beta(-5.5 + (133.0 / 72.0) * eta, -33.0 / 8.0 + 1.75 * eta);
    r->l_coef[4] = 135.0 / 16.0 + (-6889.0 / 144.0 + 41.0 / 24.0 * PI * PI) * eta + (31.0 / 24.0) * eta * eta
                 + (7.0 / 1296.0) * eta * eta * eta;

    // the roots of the spin cubic at f_ref; J^2 - L^2 = S^2 + 2 L S_z has no subtraction
    msa_hoist(r);
    const double J2mL2 = S0n2 + 2.0 * L0 * sz;
    double S32, Smi2, Spl2;
    msa_roots(*r, L0, J2mL2, &S32, &Smi2, &Spl2);
    const double SAv2 = 0.5 * (Spl2 + Smi2), SAv = sqrt(SAv2);
    const double c1 = 0.5 * (J2mL2 - SAv2) / L0 * eta, c12 = c1 * c1, c1n = c1 / eta, c1n2 = c1n * c1n;
    r->s_av = SAv;
    r->s_av2 = SAv2;
    r->inv_s_av = 1.0 / SAv;
    r->inv_s_av2 = 1.0 / SAv2;
    r->c1 = c1;
    r->c1_over_eta = c1n;
    if (averages) {     // eqs. A9 - A14 of arXiv:1703.03967, zero at equal masses as in ripple
        const double omq2 = 1.0 - q * q;
        averages->s_av2 = SAv2;
        averages->s1l = omq2 == 0.0 ? 0.0 : (c1 * (1.0 + q) - q * eta * Seff) / (eta * omq2);
        averages->s2l = omq2 == 0.0 ? 0.0 : -q * (c1 * (1.0 + q) - eta * Seff) / (eta * omq2);
    }

    // d omega / d t as an inverse polynomial: g0 .. g4 (appendix A of arXiv:1703.03967)
    double g0, g2, g3, g4;
    {
        const double a0 = eta * (96.0 / 5.0);
        const double a2 = eta * (-1486.0 / 35.0 + eta * (-264.0 / 5.0));
        const double a3 = eta * (384.0 * PI / 5.0 + beta(-904.0 / 5.0, -120.0));
        const double sigma = inveta * ((-494.0 / 5.0) * dotS1S2 - (-1442.0 / 5.0) * dotS1L * dotS2L);
        const double tau = (q * (S1n2 * (-233.0 / 5.0) - (-719.0 / 5.0) * dotS1L * dotS1L)
                            + ((-233.0 / 5.0) * S2n2 - (-719.0 / 5.0) * dotS2L * dotS2L) / q)
                         / eta;
        const double a4 = eta * (34103.0 / 945.0 + eta * (13661.0 / 105.0 + eta * (944.0 / 15.0)) + sigma + tau);
        const double a02 = a0 * a0, a03 = a02 * a0;
        g0 = 1.0 / a0;
        g2 = -(a2 / a02);
        g3 = -(a3 / a02);
        g4 = -(a4 * a0 - a2 * a2) / a03;
    }
    // psi1 and psi2 (appendix C); at equal masses delta psi1 has the limit 0
    const double delta2 = delta * delta, Seff2 = Seff * Seff;
    const double psi1 = delta2 > 0.0 ? 3.0 * (2.0 * eta2 * Seff - c1) / (eta * delta2) : 0.0;
    double psi2;
    {
        const double opq2 = (1.0 + q) * (1.0 + q), omq2 = (1.0 - q) * (1.0 - q), omqq = (1.0 - q2) * (1.0 - q2);
        const double omq4 = omq2 * omq2;
        const double d1 = 4.0 * c1n2 * opq2, d2 = 8.0 * c1n * q * (1.0 + q) * Seff, d3 = 4.0 * (omqq * S1n2 - q2 * Seff2);
        const double d4 = 4.0 * c1n2 * q2 * opq2, d5 = 8.0 * c1n * q2 * (1.0 + q) * Seff;
        const double d6 = 4.0 * (omqq * S2n2 - q2 * Seff2);
        const double big = sqrt(fabs((d1 - d2 - d3) * (d4 - d5 - d6)));
        const double u1 = 3.0 * g2 / g0, u2 = omq4 > 0.0 ? 0.75 * opq2 / omq4 : 0.0, u3 = -20.0 * c1n2 * q2 * opq2;
        const double u4 = 2.0 * omqq * (q * (2.0 + q) * S1n2 + (1.0 + 2.0 * q) * S2n2 - 2.0 * q * SAv2);
        const double u5 = 2.0 * q2 * (7.0 + 6.0 * q + 7.0 * q2) * 2.0 * c1n * Seff;
        const double u6 = 2.0 * q2 * (3.0 + 4.0 * q + 3.0 * q2) * Seff2, u7 = q * big;
        psi2 = u1 + u2 * (u3 + u4 + u5 - u6 + u7);
    }
    r->g0 = g0;
    r->psi1 = psi1;
    r->psi2 = psi2;

    // the coefficients of Omega_z and Omega_zeta (appendix D), expansion order 5: the last of each is zero
    {
        const double Rm = Spl2 - Smi2, Rm2 = Rm * Rm, cp = Spl2 * eta2 - c12, cm = Smi2 * eta2 - c12;
        const double root = sqrt(fabs(cp * cm));
        const double a1dD = 0.5 + 0.75 / eta, a2dD = -0.75 * Seff / eta;
        const double D2 = (cp - root) / eta2, D4 = -0.5 * Rm * root / eta2 - cp / eta4 * (root - cp);
        const double S0m = S1n2 - S2n2;
        const double aw = -3.0 * (1.0 + q) / q
                        * (2.0 * (1.0 + q) * eta2 * Seff * c1 - (1.0 + q) * c12 + (1.0 - q) * eta2 * S0m);
        const double cw = 3.0 / 32.0 / eta * Rm2, dw = 4.0 * cp - 4.0 * D2 * eta2, hw = -2.0 * (2.0 * D2 - Rm) * c1;
        const double fw = Rm * D2 - D4 - 0.25 * Rm2, gw = 3.0 / 16.0 / eta2 / eta * Rm2 * (c1 - eta2 * Seff);
        const double adD = aw / dw, hdD = hw / dw, cdD = cw / dw, fdD = fw / dw, gdD = gw / dw;
        const double hdD2 = hdD * hdD, adDfdD = adD * fdD, adDfdDhdD = adDfdD * hdD, adDhdD2 = adD * hdD2;
        const double z0 = a1dD + adD;
        const double z1 = a2dD - adD * Seff - adD * hdD;
        const double z2 = adD * hdD * Seff + cdD - adD * fdD + adD * hdD2;
        const double z3 = (adDfdD - cdD - adDhdD2) * (Seff + hdD) + adDfdDhdD;
        const double z4 = (cdD + adDhdD2 - 2.0 * adDfdD) * (hdD * Seff + hdD2 - fdD) - adD * fdD * fdD;
        r->omega_z[0] = 3.0 * g0 * z0;
        r->omega_z[1] = 3.0 * g0 * z1;
        r->omega_z[2] = 3.0 * (g0 * z2 + g2 * z0);
        r->omega_z[3] = 3.0 * (g0 * z3 + g2 * z1 + g3 * z0);
        r->omega_z[4] = 3.0 * (g0 * z4 + g2 * z2 + g3 * z1 + g4 * z0);
        r->omega_z[5] = 0.0;
        const double k = c1 / eta2;
        const double y0 = z0, y1 = z1 + z0 * k, y2 = z2 + z1 * k, y3 = z3 + z2 * k + gdD;
        const double y4 = z4 + z3 * k - gdD * Seff - gdD * hdD;
        r->omega_zeta[0] = -g0 * y0;
        r->omega_zeta[1] = -1.5 * g0 * y1;
        r->omega_zeta[2] = -3.0 * (g0 * y2 + g2 * y0);
        r->omega_zeta[3] = 3.0 * (g0 * y3 + g2 * y1 + g3 * y0);
        r->omega_zeta[4] = 3.0 * (g0 * y4 + g2 * y2 + g3 * y1 + g4 * y0);
        r->omega_zeta[5] = 0.0;
    }

    // psi0: the phase of the nutation at f_ref, from the place of S^2 between its roots (eq. 51)
    double psi0 = 0.0;
    if (!(fabs(Smi2 - Spl2) < 1.0e-5)) {
        const double k2 = (Smi2 - Spl2) / (S32 - Spl2), b = (S0n2 - Spl2) / (Smi2 - Spl2);
        const double volume = L0 * (ax * by - ay * bx);     // (L x S1) . S2
        const double sign = sign_of(volume);
        const double bb = (b > 1.0 && b - 1.0 < 0.00001) ? 1.0 : (b < 0.0 && b > -0.00001) ? 0.0 : b;
        const double psi_v0 = -0.75 * g0 * delta * (1.0 + psi1 * v0 + psi2 * v02) / (v02 * v0);
        psi0 = ellint_f(sign * sqrt(bb), k2) - psi_v0;
    }
    r->psi0 = psi0;

    // phi_z and zeta are zero at f_ref: their values there with the offsets zero; then the offsets of alpha and
    // epsilon to the J frame (Get_alphaepsilon_atfref, m' = 2)
    msa_hoist(r);
    double alpha, epsilon, cos_beta;
    msa_angles_v(*r, v0, log(v0), &alpha, &epsilon, &cos_beta);
    r->phi_z0 = -alpha;
    r->zeta0 = -epsilon;
    const double vr = cbrt_cr(PI * (total * MTSUN) * f_ref);
    msa_angles_v(*r, vr, log(vr), &alpha, &epsilon, &cos_beta);
    r->alpha_offset = alpha - (PI - kappa);
    r->epsilon_offset = epsilon - (phi_j - PI);
}

}  // namespace xphm
}  // namespace gwsl
