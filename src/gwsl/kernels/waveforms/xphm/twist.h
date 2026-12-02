// The twist of the co-precessing modes of IMRPhenomXPHM into the frame of the observer: the Wigner-d matrices of the
// precession angles and the harmonics of the line of sight, as ripple's twist_21 .. twist_44 (gwsl.ripple_st,
// IMRPhenomX/IMRPhenomXPHM.py).
//
// For each mode, twist_factors gives the two factors t_plus and t_cross such that h_+ = sum_modes h_lm t_plus and
// h_x = sum_modes h_lm t_cross, with the rotation by exp(-i m' epsilon) and the rotation of the polarisations by zeta
// in them. The Wigner sums are a template on the real type: double by default; float gives the twist in single
// precision, its values being of order one.
#pragma once

#include "waveforms/xphm/frame.h"

namespace gwsl {
namespace xphm {

constexpr int N_MODES = 5;     // (2, 1), (2, 2), (3, 2), (3, 3), (4, 4), with m' = 1, 2, 2, 3, 4

// The powers 0..4 of c^2 = cos^2(beta / 2) = (1 + cos beta) / 2, s^2 = sin^2(beta / 2) = (1 - cos beta) / 2 and
// cs = sin(beta) / 2. Each entry d^l_{m, m'} is homogeneous of degree 2 l in c and s, so each of its monomials c^a s^b
// has a + b even and is (cs)^k (c^2)^i (s^2)^j: these powers give every entry with one square root (ripple: two).
template <class T>
struct HalfPowers {
    T c2[5], s2[5], cs[5];
};

template <class T>
GWSL_HD HalfPowers<T> half_powers(double cos_beta) {
    const T c2 = (T)(fabs(1.0 + cos_beta) / 2.0), s2 = (T)(fabs(1.0 - cos_beta) / 2.0);
    const T cs = (T)sqrt((double)c2 * (double)s2);
    HalfPowers<T> p;
    p.c2[0] = p.s2[0] = p.cs[0] = T(1.0);
    for (int n = 1; n < 5; ++n) {
        p.c2[n] = p.c2[n - 1] * c2;
        p.s2[n] = p.s2[n - 1] * s2;
        p.cs[n] = p.cs[n - 1] * cs;
    }
    return p;
}

// c^a s^b with a + b even
template <class T>
GWSL_HD T monomial(const HalfPowers<T>& p, int a, int b) {
    const int k = a < b ? a : b;
    return p.cs[k] * p.c2[(a - k) / 2] * p.s2[(b - k) / 2];
}

// The Wigner-d entries d^l_{m, m'} for m = -l..l, as ripple's arrays d22, d21, d33, d32 and d44
template <int L, int MP, class T>
GWSL_HD void wigner(const HalfPowers<T>& p, T* d) {
    auto M = [&](int a, int b) { return monomial(p, a, b); };
    if (L == 2 && MP == 2) {
        d[0] = M(0, 4);
        d[1] = T(2.0) * M(1, 3);
        d[2] = T(sqrt(6.0)) * M(2, 2);
        d[3] = T(2.0) * M(3, 1);
        d[4] = M(4, 0);
    } else if (L == 2 && MP == 1) {
        d[0] = T(2.0) * M(1, 3);
        d[1] = T(3.0) * M(2, 2) - M(0, 4);
        d[2] = T(sqrt(6.0)) * (M(3, 1) - M(1, 3));
        d[3] = M(4, 0) - T(3.0) * M(2, 2);
        d[4] = T(-2.0) * M(3, 1);
    } else if (L == 3 && MP == 3) {
        d[0] = M(0, 6);
        d[1] = T(sqrt(6.0)) * M(1, 5);
        d[2] = T(sqrt(15.0)) * M(2, 4);
        d[3] = T(2.0 * sqrt(5.0)) * M(3, 3);
        d[4] = T(sqrt(15.0)) * M(4, 2);
        d[5] = T(sqrt(6.0)) * M(5, 1);
        d[6] = M(6, 0);
    } else if (L == 3 && MP == 2) {
        d[0] = T(sqrt(6.0)) * M(1, 5);
        d[1] = T(5.0) * M(2, 4) - M(0, 6);
        d[2] = T(sqrt(10.0)) * (T(2.0) * M(3, 3) - M(1, 5));
        d[3] = T(sqrt(30.0)) * (M(4, 2) - M(2, 4));
        d[4] = T(sqrt(10.0)) * (M(5, 1) - T(2.0) * M(3, 3));
        d[5] = M(6, 0) - T(5.0) * M(4, 2);
        d[6] = T(-1.0 * sqrt(6.0)) * M(5, 1);
    } else {    // L == 4 && MP == 4
        d[0] = M(0, 8);
        d[1] = T(2.0 * sqrt(2.0)) * M(1, 7);
        d[2] = T(2.0 * sqrt(7.0)) * M(2, 6);
        d[3] = T(2.0 * sqrt(14.0)) * M(3, 5);
        d[4] = T(sqrt(70.0)) * M(4, 4);
        d[5] = T(2.0 * sqrt(14.0)) * M(5, 3);
        d[6] = T(2.0 * sqrt(7.0)) * M(6, 2);
        d[7] = T(2.0 * sqrt(2.0)) * M(7, 1);
        d[8] = M(8, 0);
    }
}

// exp(i m alpha) for m = -4..4 (at index m + 4) from exp(i alpha), by powers
template <class T>
GWSL_HD void alpha_powers(CplxT<T> e, CplxT<T>* z) {
    z[4] = {T(1.0), T(0.0)};
    z[5] = e;
    for (int m = 2; m <= 4; ++m) z[4 + m] = cmul(z[3 + m], e);
    for (int m = 1; m <= 4; ++m) z[4 - m] = cconj(z[4 + m]);
}

// The sum over m of one mode (ripple's twist_lm): its plus and cross factors before the rotation by epsilon and zeta.
// z: exp(i m alpha), m = -4..4; y: the harmonics -2Y_lm(theta_JN, 0) for m = -l..l.
//
// ripple sums minus = sum conj(z_m) a_m and star = sum z_m b_m with the real weights a_m = d^l_{-m,-m'} y_m and
// b_m = d^l_{m,m'} y_m. With z_m = x + i y,
//   even l: hp = minus + star = sum x (a + b) + i y (b - a),  hc = i (minus - star) = sum y (a + b) + i x (a - b);
//   odd l:  hp = minus - star = sum x (a - b) - i y (a + b),  hc = i (minus + star) = sum y (a - b) + i x (a + b);
// so that each m costs two products and four multiply-adds.
template <int L, int MP, class T>
GWSL_HD void twist_mode(const CplxT<T>* z, const HalfPowers<T>& p, const double* y, CplxT<T>* hp, CplxT<T>* hc) {
    T d[2 * L + 1];
    wigner<L, MP>(p, d);
    // d^l_{-m,-m'} = (-1)^(l + m') (-1)^i d^l_{m,m'}[2 l - i]
    const T sign = ((L + MP) % 2 == 0) ? T(1.0) : T(-1.0);
    T xs = T(0.0), xd = T(0.0), ys = T(0.0), yd = T(0.0);
    for (int i = 0; i <= 2 * L; ++i) {
        const CplxT<T> zm = z[4 + i - L];       // exp(i m alpha), m = i - L
        const T a = (((i % 2 == 0) ? sign : -sign) * d[2 * L - i]) * T(y[i]);
        const T b = d[i] * T(y[i]);
        const T s = a + b, t = a - b;
        xs = fma(zm.re, s, xs);
        xd = fma(zm.re, t, xd);
        ys = fma(zm.im, s, ys);
        yd = fma(zm.im, t, yd);
    }
    if (L % 2 == 0) {
        *hp = {xs, -yd};
        *hc = {ys, xd};
    } else {
        *hp = {xd, -ys};
        *hc = {yd, xs};
    }
}

// The precession angles of the modes with m' = 1..4 at one frequency: exp(i alpha), epsilon, cos(beta)
struct Angles {
    Complex exp_alpha[4];
    double epsilon[4], cos_beta[4];
};

// The observer: the harmonics of the line of sight in the J frame, and the rotation of the polarisations
struct Observer {
    double y[N_HARMONICS];
    double cos_2zeta, sin_2zeta;
};

// The twist factors of the five modes from the angles
template <class T = double>
GWSL_HD void twist_factors(const Observer& o, const Angles& a, Complex* t_plus, Complex* t_cross) {
    for (int mp = 1; mp <= 4; ++mp) {
        const int j = mp - 1;
        CplxT<T> z[9], hp = {}, hc = {};
        alpha_powers(CplxT<T>{(T)a.exp_alpha[j].re, (T)a.exp_alpha[j].im}, z);
        const HalfPowers<T> powers = half_powers<T>(a.cos_beta[j]);
        const Complex e = phasor(-mp * a.epsilon[j]);
        auto put = [&](int k) {
            const Complex p = {(double)hp.re, (double)hp.im}, c = {(double)hc.re, (double)hc.im};
            t_plus[k] = cmul(Complex{o.cos_2zeta * p.re + o.sin_2zeta * c.re, o.cos_2zeta * p.im + o.sin_2zeta * c.im}, e);
            t_cross[k] = cmul(Complex{o.cos_2zeta * c.re - o.sin_2zeta * p.re, o.cos_2zeta * c.im - o.sin_2zeta * p.im}, e);
        };
        if (mp == 1) {
            twist_mode<2, 1>(z, powers, o.y + Y2, &hp, &hc);
            put(0);
        } else if (mp == 2) {
            twist_mode<2, 2>(z, powers, o.y + Y2, &hp, &hc);
            put(1);
            twist_mode<3, 2>(z, powers, o.y + Y3, &hp, &hc);
            put(2);
        } else if (mp == 3) {
            twist_mode<3, 3>(z, powers, o.y + Y3, &hp, &hc);
            put(3);
        } else {
            twist_mode<4, 4>(z, powers, o.y + Y4, &hp, &hc);
            put(4);
        }
    }
}

}  // namespace xphm
}  // namespace gwsl
