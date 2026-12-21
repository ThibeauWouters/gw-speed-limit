// IMRPhenomNSBH (1905.07179) as ripple and LAL compute it: a black hole (body 1) and a neutron star (body 2).
//
// The phase is that of IMRPhenomD (phenomd.h) with the final spin of the NSBH remnant (1903.11622), the quadrupole of
// the neutron star, and the tidal phase of NRTidalv2 (nrtidal.h) for the star alone. Its time is aligned as in LAL, by
// the derivative of the ringdown phase at the end of the model, M f = 0.2 (LAL with f_max = 0; IMRPhenomD aligns it at
// its peak).
//
// The amplitude is that of IMRPhenomC (1005.3306) with the corrections of 1509.00512 for the disruption of the star.
// With x = M f and v = (pi x)^(1/3) it is
//
//   A = amp_0 x^(-7/6) [ sqrt((re^2 + im^2) / |X|) w_1 + pm x^2 w_2 + rd / ((x - x_rd)^2 + width) (1 - w_2) ],
//
// where re, im and X are polynomials in v (the PN amplitude and the derivative of the frequency), and the windows are
// w_i = 1 / (1 + exp(rate (x - x_i))). LAL's three windows are two here: the ringdown's opens where that of the
// pre-merger term closes, or the ringdown term vanishes (a disrupted star).
//
// The set-up folds everything that does not depend on the frequency into the coefficients, with the alignment of the
// time and the phase: the phase of each of the three regions of IMRPhenomD is then one polynomial in v (nsbh_at), with
// log v and an arctangent. The same formula serves the samplers in single precision and the refits in double precision.
#pragma once

#include "waveforms/nrtidal.h"

namespace gwsl {

// What the amplitude needs besides the total mass
template <class R>
struct NSBHAmplitudeT {
    R re[6];                 // the real part of the PN amplitude: v^2 .. v^6, and v^6 log v
    R im;                    // its imaginary part: v^5 (that of v^6 is a constant, PN_IM6)
    R X[6];                  // the derivative of the frequency: v^2 .. v^7 (v^6 log v: a constant, PN_X6_LOG)
    R pm, rd, x_rd, width;   // the pre-merger and ringdown terms
    R rate;                  // the windows
    R split;                 // rate (x_1 + x_2) / 2, the exponent of the two windows' common exponential at x = 0
    R e_1, e_2;              // and the factors of each window's to it
    R amp_0;                 // the prefactor at 1 Mpc, with the power of the total mass in x^(-7/6)
};
using NSBHAmplitude = NSBHAmplitudeT<float>;

// What the phase needs. The powers of v are named by their exponent: the inspiral's are v^-5, v^-3, ... v^6.
template <class R>
struct NSBHPhaseT {
    R M_s, v_1, iv_1, log_v_1;       // x = M_s f, v = v_1 f^(1/3), 1 / v = iv_1 f^(-1/3), log v = log_v_1 + log(f) / 3
    R low[4];                        // the inspiral: v^-5, v^-3, v^-2, v^-1
    R high[7];                       // v^0 .. v^6
    R log_0, log_1;                  // log v and v log v
    R mid[4];                        // the intermediate region: 1, x, log v, v^-9
    R end[5];                        // the merger-ringdown: 1, x, v^-3, f^(3/4) and atan(y)
    R y_0, y_1;                      // y = y_1 x - y_0
    R f1, f2;                        // the frequencies between the regions [Hz]
    R tides;                         // the prefactor of the tidal phase
};
using NSBHPhase = NSBHPhaseT<float>;

constexpr double PN_IM6 = 4.28 * 3.14159265358979323846 / 1.05;
constexpr double PN_X6_LOG = -2.0 * 856.0 / 105.0;

// 1 / (1 + exp(x)), with x bounded so that nothing overflows in single precision
template <class R>
GWSL_HD R nsbh_window(R x) {
    return R(1.0) / (R(1.0) + math::exp(math::fmin(math::fmax(x, R(-80.0)), R(80.0))));
}

// The compactness of a neutron star from its tidal deformability (XLALSimNSBH_compactness_from_lambda)
template <class R>
GWSL_HD R nsbh_compactness(R lambda) {
    if (lambda > R(1.0)) {
        R l = math::log(lambda);
        return R(0.360) + l * (R(-0.0355) + l * R(0.000705));
    }
    return R(0.5) + lambda * lambda * (R(3.0 * 0.360 + 0.0355 - 1.5) + lambda * R(-2.0 * 0.360 - 0.0355 + 1.0));
}

// The radius of the last stable orbit of a Kerr black hole, in its mass (XLALSimNSBH_rKerrISCO); near a = 0, where the
// closed form cancels, its series
template <class R>
GWSL_HD R nsbh_isco_radius(R a) {
    if (math::fabs(a) < R(1e-2))
        return R(6.0) + a * (R(-3.265986323710904) + a * (R(-0.3888888888888889) + a * (R(-0.19656399170482295)
               + a * (R(-0.12397119341563786) + a * R(-0.08746677622335336)))));
    R z1 = R(1.0) + math::cbrt(R(1.0) - a * a) * (math::cbrt(R(1.0) + a) + math::cbrt(R(1.0) - a));
    R z2 = math::sqrt(R(3.0) * a * a + z1 * z1);
    R root = math::sqrt(math::fmax((R(3.0) - z1) * (R(3.0) + z1 + R(2.0) * z2), R(0.0)));
    return a > R(0.0) ? R(3.0) + z2 - root : R(3.0) + z2 + root;
}

// The correction xi to the radius at which the star sheds mass (XLALSimNSBH_xi_tide, eq. 8 of 1509.00512), divided by
// mu = q C. With y = sqrt(xi / mu) and k = q / mu^3 it is the largest root of
//   y^10 - 3 y^8 + 2 a y^7 - 3 k (y^4 - 2 y^2 + a^2) = 0,
// between the radius of the photon orbit (k -> 0: y^3 - 3 y + 2 a = 0, here to 1e-4 as a polynomial in sqrt(1 - a)) and
// (3 k)^(1/6) (k -> infinity). Halley's method from the sixth root of the sum of their sixth powers is exact to 1e-10
// in at most five steps for every spin and for k from 5e-4 to 2000 (mass ratios up to 100, deformabilities from 0 to 5000).
template <class R>
GWSL_HD R nsbh_tidal_radius(R a, R k) {
    R s = math::sqrt(math::fmax(R(1.0) - a, R(0.0)));
    R photon = R(1.0) + s * (R(0.81636733) + s * (R(-0.10912167) + s * (R(0.03047737) + s * R(-0.00565351))));
    R p2 = photon * photon;
    R y = math::cbrt(math::sqrt(p2 * p2 * p2 + R(3.0) * k));
    for (int i = 0; i < 5; i++) {
        R y2 = y * y, y4 = y2 * y2, y6 = y4 * y2;
        R P = y6 * (y4 - R(3.0) * y2 + R(2.0) * a * y) - R(3.0) * k * (y4 - R(2.0) * y2 + a * a);
        R d = y6 * (R(10.0) * y2 * y - R(24.0) * y + R(14.0) * a) - R(12.0) * k * (y2 * y - y);
        R d2 = y4 * y * (R(90.0) * y2 * y - R(168.0) * y + R(84.0) * a) - R(12.0) * k * (R(3.0) * y2 - R(1.0));
        R den = R(2.0) * d * d - P * d2;
        if (den == R(0.0)) break;
        const R step = R(2.0) * P * d / den;
        y -= step;
        if (math::fabs(step) < R(1e-5) * y) break;       // the convergence is cubic
    }
    return y * y;
}

// The factor by which the star's disruption changes the final mass or spin of the remnant (1903.11622, eqs. 4 to 6)
template <class R>
GWSL_HD R nsbh_remnant_factor(R nu, R a, R lambda, const R* p) {
    if (a < R(-0.5) || (a < R(0.0) && nu < R(0.188))) return R(1.0);
    R p0 = ((p[0] * a + p[1]) + (p[2] * a + p[3]) * nu) * nu;
    R p1 = ((p[4] * a + p[5]) + (p[6] * a + p[7]) * nu) * nu;
    R p2 = ((p[8] * a + p[9]) + (p[10] * a + p[11]) * nu) * nu;
    R den = R(1.0) + lambda * p2 * p2;
    return math::fmin((R(1.0) + lambda * p0 + lambda * lambda * p1) / (den * den), R(1.0));
}

// The final spin of the remnant: that of a binary black hole (1611.00332, eq. 16, with no spin on body 2), times the
// factor of the disruption. X1, X2: the masses over the total mass.
template <class R>
GWSL_HD R nsbh_final_spin(R X1, R X2, R chi_1, R lambda) {
    const R fit[12] = {R(-5.44187381e-03), R(7.91165608e-03), R(2.33362046e-02), R(2.47764497e-02),
                       R(-8.56844797e-07), R(-2.81727682e-06), R(6.61290966e-06), R(4.28979016e-05),
                       R(-3.04174272e-02), R(2.54889050e-01), R(1.47549350e-01), R(-4.27905832e-01)};
    R eta = X1 * X2, eta2 = eta * eta, eta3 = eta2 * eta, delta = X1 - X2;
    R S = chi_1 * X1 * X1 / (X1 * X1 + X2 * X2);
    constexpr double f11 = 4.409160174224525, f12 = 0.5118334706832706, f21 = 8.77367320110712, f22 = -32.060648277652994,
                     f31 = 22.830033250479833, f32 = -153.83722669033995, f50 = 1.8804718791591157,
                     f51 = -4.770246856212403;
    R orbital = (R(2.0 * 1.7320508075688772) * eta + R(5.24 * 3.8326341618708577) * eta2
                 + R(1.3 * -9.487364155598392) * eta3) / (R(1.0) + R(2.88 * 2.5134875145648374) * eta);
    R spin = R(-0.194 * 1.0009563702914628) * S
                 * (R(f11) * eta + R(f12) * eta2 + R(64.0 - 16.0 * f11 - 4.0 * f12) * eta3)
           + R(0.0851 * 0.7877509372255369) * S * S
                 * (R(f21) * eta + R(f22) * eta2 + R(64.0 - 16.0 * f21 - 4.0 * f22) * eta3)
           + R(0.00954 * 0.6540138407185817) * S * S * S
                 * (R(f31) * eta + R(f32) * eta2 + R(64.0 - 16.0 * f31 - 4.0 * f32) * eta3);
    R den = R(1.0) + R(-0.579 * 0.8396665722805308) * S
                         * (R(f50) + R(f51) * eta + R(64.0 - 64.0 * f50 - 16.0 * f51) * eta3);
    R unequal = R(0.3223660562764661) * delta * eta2 * (R(1.0) + R(9.332575956437443) * eta) * chi_1
              + R(2.3170397514509933) * S * delta * eta3 * (R(1.0) + R(-3.2624649875884852) * eta) * chi_1
              + R(-0.059808322561702126) * eta3 * chi_1 * chi_1;
    return (orbital + spin / den + unequal + chi_1 * X1 * X1) * nsbh_remnant_factor(eta, chi_1, lambda, fit);
}

// The final mass over the total mass (1611.00332, eq. 27, times the factor)
template <class R>
GWSL_HD R nsbh_final_mass(R X1, R X2, R chi_1, R lambda) {
    const R fit[12] = {R(-1.83417425e-03), R(2.39226041e-03), R(4.29407902e-03), R(9.79775571e-03),
                       R(2.33868869e-07), R(-8.28090025e-07), R(-1.64315549e-06), R(8.08340931e-06),
                       R(-2.00726981e-02), R(1.31986011e-01), R(6.50754064e-02), R(-1.42749961e-01)};
    R eta = X1 * X2, eta2 = eta * eta, delta = X1 - X2;
    R S = chi_1 * X1 * X1 / (X1 * X1 + X2 * X2);
    constexpr double f10 = 1.8083565298668276, f11 = 15.738082204419655, f20 = 4.271313308472851, f30 = 31.08987570280556,
                     f31 = -243.6299258830685, f50 = 1.5673498395263061, f51 = -0.5808669012986468;
    R even = eta * (R(1.0 - 2.0 / 3.0 * 1.4142135623730951) + eta * (R(0.5609904135313374)
             + eta * (R(-0.84667563764404) + eta * R(3.145145224278187))));
    R spin = R(1.0) + R(0.346 * -0.2091189048177395) * S * (R(f10) + R(f11) * eta + R(16.0 - 16.0 * f10 - 4.0 * f11) * eta2)
           + R(0.211 * -0.19709136361080587) * S * S * (R(f20) + R(16.0 - 16.0 * f20) * eta2)
           + R(0.128 * -0.1588185739358418) * S * S * S * (R(f30) + R(f31) * eta + R(16.0 - 16.0 * f30 - 4.0 * f31) * eta2);
    R den = R(1.0) + R(-0.212 * 2.9852925538232014) * S * (R(f50) + R(f51) * eta + R(16.0 - 16.0 * f50 - 4.0 * f51) * eta2);
    R radiated = even * spin / den + R(-0.09803730445895877) * delta * eta2 * (R(1.0) + R(-3.2283713377939134) * eta) * chi_1
               + R(-0.01978238971523653) * S * delta * eta * (R(1.0) + R(-4.91667749015812) * eta) * chi_1
               + R(0.01118530335431078) * eta2 * eta * chi_1 * chi_1;
    return (R(1.0) - radiated) * nsbh_remnant_factor(eta, chi_1, lambda, fit);
}

// The quadrupole parameter of the star (XLALSimInspiralEOSQfromLambda, not the fit of NRTidalv2)
template <class R>
GWSL_HD R nsbh_quadrupole(R lambda) {
    const R c[5] = {R(0.194), R(0.0936), R(0.0474), R(-0.00421), R(0.000123)};
    return lambda < R(0.5) ? R(1.0) : math::exp(universal_relation(c, math::log(lambda)));
}

// The phase part. final_spin: that of the remnant (nsbh_final_spin).
template <class R>
GWSL_HD NSBHPhaseT<R> nsbh_phase_setup(R M_c, R q, R chi_1, R chi_2, R lambda_2, R f_ref, const QNMTables& qnm,
                                       R final_spin) {
    const R pi = R(PI_DOUBLE);
    const PhenomDT<R> d = phenomd_setup<PHASE_PART, R>(M_c, q, chi_1, chi_2, f_ref, R(1.0), qnm, R(0.0),
                                                       nsbh_quadrupole(lambda_2) - R(1.0), &final_spin, R(0.2));
    const R* c = d.c;
    const R* p = d.phi;
    NSBHPhaseT<R> w;
    w.M_s = d.M_s;
    w.v_1 = math::cbrt(pi * d.M_s);
    w.iv_1 = R(1.0) / w.v_1;
    w.log_v_1 = math::log(w.v_1);
    w.f1 = d.f1;
    w.f2 = d.f2;
    // the sign of the phase, its alignment, and the pi of LAL's negative amplitude
    const R inv_eta = R(1.0) / d.eta, pref = R(-3.0 / 128.0) * inv_eta;
    const R zero = d.psi_ref - d.t_0 * d.Mf_ref + pi;
    w.low[0] = pref;
    w.low[1] = pref * p[PHI2];
    w.low[2] = pref * p[PHI3];
    w.low[3] = pref * (p[PHI4] + d.quadrupole[0]);
    w.high[0] = pref * p[PHI5] + pi / R(4.0) + zero;
    w.high[1] = pref * (p[PHI6] + d.quadrupole[1]);
    w.high[2] = pref * p[PHI7];
    w.high[3] = (d.t_0 - c[7] * inv_eta) * R(1.0 / PI_DOUBLE);
    w.high[4] = R(-0.75 * 0.21733691746289932) * c[8] * inv_eta;         // pi^(-4/3)
    w.high[5] = R(-0.6 * 0.1483941836006992) * c[9] * inv_eta;          // pi^(-5/3)
    w.high[6] = R(-0.5 / (PI_DOUBLE * PI_DOUBLE)) * c[10] * inv_eta;
    w.log_0 = pref * p[PHI5_LOG];
    w.log_1 = pref * p[PHI6_LOG];
    w.mid[0] = zero - d.beta_0 + c[12] * inv_eta * R(1.1447298858494002);     // log x = 3 log v - log pi
    w.mid[1] = d.t_0 - c[11] * inv_eta - d.beta_1;
    w.mid[2] = R(-3.0) * c[12] * inv_eta;
    w.mid[3] = c[13] * inv_eta * R(PI_DOUBLE * PI_DOUBLE * PI_DOUBLE / 3.0);
    w.end[0] = zero - d.alpha_0;
    w.end[1] = d.t_0 - c[14] * inv_eta - d.alpha_1;
    w.end[2] = c[15] * inv_eta * pi;
    w.end[3] = R(-4.0 / 3.0) * c[16] * inv_eta * math::sqrt(d.M_s * math::sqrt(d.M_s));
    w.end[4] = -c[17] * inv_eta;
    w.y_1 = R(1.0) / (d.f_damping * d.M_s);
    w.y_0 = c[18] * d.f_ringdown * d.M_s * w.y_1;
    // NRTidalv2 for the star alone: 39 / 16 kappa / (X_1 X_2), kappa = 3 / 13 (1 + 12 X_1 / X_2) X_2^5 lambda_2
    const R X1 = R(1.0) / (R(1.0) + q), X2 = q * X1, X2_2 = X2 * X2;
    w.tides = R(2.4375 * 3.0 / 13.0) * (X2 + R(12.0) * X1) * X2_2 * X2 * lambda_2 / X1;
    return w;
}

// The amplitude part (IMRPhenomNSBH_Core and ComputeIMRPhenomNSBHParams). chi_f: the final spin of the remnant.
template <class R>
GWSL_HD NSBHAmplitudeT<R> nsbh_amplitude_setup(R M_c, R q, R chi_1, R chi_2, R lambda, R chi_f) {
    const R pi = R(PI_DOUBLE), pi2 = R(PI_DOUBLE * PI_DOUBLE);
    NSBHAmplitudeT<R> w;
    R X1 = R(1.0) / (R(1.0) + q), X2 = q * X1, eta = X1 * X2, eta2 = eta * eta, eta3 = eta2 * eta;
    R chi = X1 * chi_1 + X2 * chi_2, chi2 = chi * chi, chi3 = chi2 * chi;

    // IMRPhenomC: the derivative of the frequency (over its Newtonian term) and the PN amplitude
    w.X[0] = R(-7.43 / 3.36) - R(11.0 / 4.0) * eta;
    w.X[1] = R(4.0) * pi - R(11.3 / 1.2) * chi + R(19.0 / 3.0) * eta * chi;
    w.X[2] = R(3.4103 / 1.8144) + R(5.0) * chi2 + eta * (R(13.661 / 2.016) - chi2 / R(8.0)) + R(5.9 / 1.8) * eta2;
    w.X[3] = -pi * (R(41.59 / 6.72) + R(189.0 / 8.0) * eta) - chi * (R(31.571 / 1.008) - R(116.5 / 2.4) * eta)
           + chi * (R(2.0 * 21.863 / 1.008) * eta - R(79.0 / 3.0) * eta2) - R(0.75) * chi3 + R(2.25) * eta * chi3;
    w.X[4] = R(164.47322263 / 1.39708800 - 17.12 * 0.5772156649015329 / 1.05 - 8.56 * 2.772588722239781 / 1.05)
           + R(16.0 / 3.0) * pi2 + eta * (R(45.1 / 4.8) * pi2 - R(561.98689 / 2.17728)) + R(5.41 / 8.96) * eta2
           - R(5.605 / 2.592) * eta3 - R(80.0 / 3.0) * pi * chi
           + R(2.0) * eta * chi * (R(20.0 / 3.0) * pi - R(113.5 / 3.6) * chi) + chi2 * (R(64.153 / 1.008) - R(45.7 / 3.6) * eta)
           - chi2 * (R(7.87 / 1.44) * eta - R(30.37 / 1.44) * eta2);
    w.X[5] = -pi * (R(4.415 / 4.032) - R(358.675 / 6.048) * eta - R(91.495 / 1.512) * eta2)
           - chi * (R(252.9407 / 2.7216) - R(845.827 / 6.048) * eta + R(415.51 / 8.64) * eta2)
           + R(2.0) * chi * (R(158.0239 / 5.4432) * eta - R(451.597 / 6.048) * eta2 + R(20.45 / 4.32) * eta3
                             + R(107.0 / 6.0) * eta * chi2 - R(5.0 / 24.0) * eta2 * chi2)
           + R(12.0) * pi * chi2 - chi3 * (R(150.5 / 2.4) + eta / R(8.0))
           + chi3 * (R(10.1 / 2.4) * eta + R(3.0 / 8.0) * eta2);
    w.re[0] = (R(-107.0) + R(55.0) * eta) / R(42.0);
    w.re[1] = R(2.0) * pi - R(4.0 / 3.0) * chi + R(4.0 / 3.0) * eta * chi;
    w.re[2] = R(-2.173 / 1.512) - eta * (R(10.69 / 2.16) - R(2.0) * chi2) + R(2.047 / 1.512) * eta2;
    w.re[3] = pi * (R(-10.7 / 2.1) + R(3.4 / 2.1) * eta);
    w.re[4] = R(270.27409 / 6.46800 - 8.56 * 0.5772156649015329 / 1.05 - 4.28 * 2.772588722239781 / 1.05)
            + R(2.0 / 3.0) * pi2 + eta * (R(4.1 / 9.6) * pi2 - R(27.8185 / 3.3264)) - R(20.261 / 2.772) * eta2
            + R(11.4635 / 9.9792) * eta3;
    w.re[5] = R(-2.0 * 428.0 / 105.0);
    w.im = R(-24.0) * eta;
    // and its fits gamma_1, delta_1 and delta_2, with the bounds of IMRPhenomNSBH_Core
    R gamma_1 = R(4.149) * chi - R(4.070) * chi2 - R(87.52) * eta * chi - R(48.97) * eta + R(666.5) * eta2;
    R delta_1 = R(-5.472e-2) * chi + R(2.094e-2) * chi2 + R(0.3554) * eta * chi + R(0.1151) * eta + R(0.9640) * eta2;
    R delta_2 = R(-1.235) * chi + R(0.3423) * chi2 + R(6.062) * eta * chi + R(5.949) * eta - R(10.69) * eta2;
    gamma_1 = math::fmax(gamma_1, R(0.0));
    delta_1 = math::fmax(delta_1, R(0.0));
    delta_2 = math::fmax(delta_2, R(1.0e-4));

    // the star: its compactness, the frequency at which it is disrupted and the mass of the torus
    R C = nsbh_compactness(lambda), mu = C / q, free = R(1.0) - R(2.0) * C;
    R xi_mu = nsbh_tidal_radius(chi_1, R(1.0) / (q * mu * mu * mu));
    R torus = math::fmax(R(0.296) * xi_mu * mu * free - R(0.171) * mu * nsbh_isco_radius(chi_1), R(0.0));
    R r = xi_mu * free, orbit = pi * math::fabs(chi_1 + r * math::sqrt(math::fmax(r, R(0.0))));
    R f_tide = (R(1.0) + q) / math::fmax(orbit, R(1e-6) * (R(1.0) + q));     // at most 1e6 (infinite for a black hole)

    // the remnant: its (2, 2) quasi-normal mode (1810.03550, eq. 22)
    R M_f = nsbh_final_mass(X1, X2, chi_1, lambda);
    R s = math::sqrt(math::log(R(2.0) - chi_f) / R(1.0986122886681098));
    R omega_re = R(1.0) + s * (R(1.5578 * -0.9716951714319944) + s * (R(1.9510 * 0.9351247621611791)
                 + s * (R(2.0997 * -0.9282959825664986) + s * (R(1.4109 * 0.9327298564213314) + s * R(0.4106 * -0.9406035493418802)))));
    R omega_im = s * (R(1.5578 * 0.23623821413087936) + s * (R(1.9510 * -0.3543186125410268)
                 + s * (R(2.0997 * 0.3718421288005153) + s * (R(1.4109 * -0.3605759489209486) + s * R(0.4106 * 0.339506940968012)))));
    R f_rd = omega_re / (R(2.0) * pi * M_f), quality = omega_re / omega_im / R(2.0), f_rd_t = R(0.99 * 0.98) * f_rd;

    // the corrections of the merger
    R ratio = (f_tide - f_rd_t) / f_rd_t, ratio2 = ratio * ratio, lambda2 = lambda * lambda, root_eta = math::sqrt(eta);
    bool star = lambda > R(1.0), has_torus = torus > R(0.0), disrupted = f_tide < f_rd;
    R sigma = (star ? R(1.62496 * 0.5) * nsbh_window(-(ratio - R(0.0188092)) * R(8.0 / 0.338737))
                    : delta_2 - (delta_2 - R(0.81248)) * (R(2.0) * lambda - lambda2)) * f_rd / quality;
    R x_d = torus + R(0.424912) * C + R(0.363604) * root_eta - R(0.0605591) * chi_1;
    R x_d2 = torus - R(0.132754) * C + R(0.576669) * root_eta
           - chi_1 * (R(0.0603749) + chi_1 * (R(0.0601185) + chi_1 * R(0.0729134)));
    R inspiral_torus = R(1.29971) - R(1.61724) * x_d, sigma_torus = R(0.137722) - R(0.293237) * x_d2;
    R x_nd = ratio2 - R(0.571505) * C - R(0.00508451) * chi_1, x_nd2 = ratio2 - R(0.657424) * C - R(0.0259977) * chi_1;
    R ringdown = nsbh_window(-(x_nd - R(-0.0796251)) * R(8.0 / 0.0801192));
    R sigma_nd = nsbh_window((x_nd2 - R(-0.206465)) * R(8.0 / 0.226844));
    R sigma_tide, x_1, x_2;                                  // the centres of the windows
    if (disrupted) {
        R inspiral = math::fmin(inspiral_torus, R(1.0));
        R base = (R(1.0) - q) * f_rd_t;                      // 1 - 1 / q of LAL, whose q is m_1 / m_2
        x_1 = inspiral * (has_torus ? f_tide : base + inspiral * f_tide * q);
        x_2 = has_torus ? f_tide : base + f_tide * q;
        sigma_tide = has_torus ? sigma_torus : R(0.5) * (sigma_torus + sigma_nd);
        ringdown = R(0.0);
    } else {
        x_2 = star ? f_rd_t : (R(1.0) - R(0.02) * lambda + R(0.01) * lambda2) * R(0.98) * f_rd;
        x_1 = (has_torus ? inspiral_torus : R(1.0)) * x_2;
        sigma_tide = sigma_nd;
    }
    w.rate = R(8.0) / (R(0.015) + sigma_tide);
    w.split = w.rate * R(0.5) * (x_1 + x_2);
    R half = math::fmin(math::fmax(w.rate * R(0.5) * (x_2 - x_1), R(-30.0)), R(30.0));
    w.e_1 = math::exp(half);
    w.e_2 = R(1.0) / w.e_1;

    // the prefactors: the PN amplitude A_N v^2 sqrt(pi / (1.5 v dx/dt)) is a_n x^(-7/6) times its polynomials
    R a_n = R(8.0) * eta * math::sqrt(pi / R(5.0)) * math::sqrt(pi / (R(1.5 * 64.0 / 5.0) * eta)) * R(0.2630218421750395);
    w.pm = (star ? R(1.25) : R(1.0) + R(0.5) * lambda - R(0.25) * lambda2) * gamma_1 / a_n;
    w.rd = ringdown * delta_1 * sigma * sigma / a_n;
    w.x_rd = f_rd;
    w.width = R(0.25) * sigma * sigma;
    R M = M_c / math::pow(eta, R(0.6)), M_s = M * R(4.925490947641267e-6);       // and M_s^(-7/6) of x^(-7/6)
    w.amp_0 = a_n * R(2.0) * math::sqrt(R(5.0) / (R(64.0) * pi)) * (M * R(1.476625038050124729627979840144936351e3 / 3.085677581491367e22))
            / math::sqrt(math::cbrt(M_s));
    return w;
}

// The two parts
template <class R>
struct NSBHT {
    NSBHPhaseT<R> phase;
    NSBHAmplitudeT<R> amplitude;
};
using NSBH = NSBHT<float>;

template <int PARTS = BOTH_PARTS, class R = float>
GWSL_HD NSBHT<R> nsbh_setup(R M_c, R q, R chi_1, R chi_2, R lambda_2, R f_ref, const QNMTables& qnm) {
    NSBHT<R> w;
    const R X1 = R(1.0) / (R(1.0) + q), final_spin = nsbh_final_spin(X1, q * X1, chi_1, lambda_2);
    if (PARTS & PHASE_PART) w.phase = nsbh_phase_setup(M_c, q, chi_1, chi_2, lambda_2, f_ref, qnm, final_spin);
    if (PARTS & AMPLITUDE_PART) w.amplitude = nsbh_amplitude_setup(M_c, q, chi_1, chi_2, lambda_2, final_spin);
    return w;
}

namespace math {                             // the exponential and arctangent of the edges, by precision
GWSL_HD float edge_exp(float x) { return poly_exp(x); }
GWSL_HD double edge_exp(double x) { return ::exp(x); }
GWSL_HD float edge_atan(float x) { return poly_atan(x); }
GWSL_HD double edge_atan(double x) { return ::atan(x); }
}  // namespace math

// The regions of the phase that nsbh_at computes: all of them, or those that the frequencies reach
enum { NSBH_INSPIRAL, NSBH_INTERMEDIATE, NSBH_ALL };

// The amplitude at 1 Mpc and the phase, h = amplitude exp(i phase), from the powers p of the frequency (edge_powers).
// regions: NSBH_INSPIRAL if f < f1, NSBH_INTERMEDIATE if f < f2, else NSBH_ALL.
template <class R>
GWSL_HD void nsbh_at(const NSBHPhaseT<R>& w, const NSBHAmplitudeT<R>& a, const R* p, R* amplitude, R* phase,
                     int regions = NSBH_ALL) {
    const R f = p[POW_F], x = w.M_s * f, v = w.v_1 * p[POW_F13], iv = w.iv_1 * p[POW_FM13];
    const R log_v = w.log_v_1 + p[POW_LOG_F] * R(1.0 / 3.0);
    const R v2 = v * v, v3 = v2 * v, v5 = v3 * v2, iv2 = iv * iv, iv3 = iv2 * iv;
    // the phase
    R psi = iv * (w.low[3] + iv * (w.low[2] + iv * (w.low[1] + iv2 * w.low[0])))
          + (w.high[0] + w.log_0 * log_v
             + v * (w.high[1] + w.log_1 * log_v
                    + v * (w.high[2] + v * (w.high[3] + v * (w.high[4] + v * (w.high[5] + v * w.high[6]))))));
    if (regions >= NSBH_INTERMEDIATE) {
        const R middle = w.mid[0] + w.mid[1] * x + w.mid[2] * log_v + w.mid[3] * iv3 * iv3 * iv3;
        psi = f < w.f1 ? psi : middle;
    }
    if (regions >= NSBH_ALL) {
        const R end = w.end[0] + w.end[1] * x + w.end[2] * iv3 + w.end[3] * p[POW_F34]
                    + w.end[4] * math::edge_atan(w.y_1 * x - w.y_0);
        psi = f < w.f2 ? psi : end;
    }
    const R num = R(1.0) + v2 * (R(-12.615214237993088) + v * (R(19.0537346970349) + v * (R(-21.166863146081035)
                         + v * (R(90.55082156324926) + v * R(-60.25357801943598)))));
    const R den = R(1.0) + v2 * (R(-15.111207827736678) + v * (R(22.195327350624694) + v * R(8.064109635305156)));
    *phase = psi + w.tides * v5 * num / den;
    // the amplitude
    const R re = R(1.0) + v2 * (a.re[0] + v * (a.re[1] + v * (a.re[2] + v * (a.re[3] + v * (a.re[4] + a.re[5] * log_v)))));
    const R im = v5 * (a.im + R(PN_IM6) * v);
    const R X = math::fabs(R(1.0) + v2 * (a.X[0] + v * (a.X[1] + v * (a.X[2] + v * (a.X[3] + v * (a.X[4] + R(PN_X6_LOG) * log_v
                                                                                                + v * a.X[5]))))));
    // the exponents are bounded such that no product leaves the range of a float
    const R e = math::edge_exp(math::fmin(math::fmax(a.rate * x - a.split, R(-50.0)), R(50.0)));
    const R u = x - a.x_rd, d_rd = u * u + a.width;
    *amplitude = a.amp_0 * p[POW_FM76]
               * (math::sqrt((re * re + im * im) / X) / (R(1.0) + e * a.e_1)
                  + (a.pm * x * x * d_rd + a.rd * e * a.e_2) / (d_rd * (R(1.0) + e * a.e_2)));
}

// The same at the frequency f [Hz], of which it computes the powers
template <class R>
GWSL_HD void nsbh_amplitude_phase(const NSBHT<R>& w, R f, R* amplitude, R* phase) {
    R p[N_POWERS];
    p[POW_F] = f;
    p[POW_LOG_F] = math::log(f);
    p[POW_F13] = math::cbrt(f);
    p[POW_FM13] = R(1.0) / p[POW_F13];
    p[POW_F34] = math::pow(f, R(0.75));
    p[POW_FM76] = math::pow(f, R(-7.0 / 6.0));
    nsbh_at(w.phase, w.amplitude, p, amplitude, phase);
}

}  // namespace gwsl
