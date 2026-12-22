// IMRPhenomXAS_NRTidalv3 as ripple and LAL compute it: the (2, 2) mode of IMRPhenomXAS (2001.11412), with the tidal
// phase of NRTidalv3 (2311.07456), the tidal amplitude and spin-squared and -cubed terms of NRTidalv2 (1905.06011), and
// a Planck taper of the amplitude above the merger.
//
// The time and phase are aligned as in LAL: with G the phase of IMRPhenomXAS minus the tidal and spin terms,
//   phase = G(f) - G(f_ref) - G'(f_merger) (f - f_ref) + pi / 4.
// Three things differ from ripple and LAL, so that the phase at a frequency does not depend on the other frequencies:
//   - they align at the smaller of f_merger and the last frequency of the array, which is a shift of the time;
//   - they freeze the tidal phase after its first minimum above 0.9 f_merger. For neutron stars it has one below the end
//     of the taper in about 3% of the cases, and freezing it changes the phase, times the taper, by at most 0.02 rad;
//   - they replace the tidal phase by its PN form from 1.15 to 1.35 f_merger, where the amplitude is already tapered: at
//     most 2e-5 rad times the taper.
//
// As in the fast forms of phenomd.h and nsbh.h, every power of M f is a power of M, folded into the coefficients by the
// set-up together with the alignment and the spin terms, times a power of f, from a table (edge_powers): the phase and
// amplitude of each region are a polynomial in t = f^(1/3) with a logarithm or an arctangent. The tides cost an
// exponential and a division. The same formulae serve the samplers in single precision and the refits in double.
//
// The set-up is that of xphm/modes_setup.h in a form that keeps its accuracy in single precision: two of its three
// linear systems are Vandermonde (Newton's divided differences), and the intermediate amplitude is a quartic on
// [0, 1] with its middle as a node, which has a closed form.
#pragma once

#include "waveforms/nsbh.h"
#include "waveforms/xas_fits.h"

namespace gwsl {

template <class R>
struct XasPhaseT {
    R ins[12];               // the inspiral: sum_k ins[k] t^(k - 5) ...
    R log[3];                // ... + log f (log[0] + log[1] t + log[2] f)
    R mid[7];                // the intermediate region: 1, f, log f, 1 / f, 1 / f^2, 1 / f^3, atan(y / 2)
    R end[6];                // the merger-ringdown: 1, f, t^2, 1 / f, 1 / f^3, atan(y)
    R spin[3];               // the spin terms of the last two regions: 1 / t, t, t^2
    R y_0, y_1;              // y = y_1 f - y_0, the frequency from the ringdown's in units of its damping
    R f1, f2;                // the frequencies between the regions [Hz]
    R num_1[6], den_1[2];    // the tides of star 1: t^5 (num[0] + t^2 (num[1] + t num[2] + ...)) / (1 + t^2 (den[0] + t den[1]))
    R num_2[6], den_2[2];
    R love[3];               // times the enhancement of the Love number: love[0] + love[1] f + love[2] / (1 + e), ...
    R rate, start;           // ... with e = exp(start - rate f)
};
using XasPhase = XasPhaseT<float>;

template <class R>
struct XasAmplitudeT {
    R ins[10];               // the inspiral: f^(-7/6) sum_k ins[k] t^k
    R mid[5], x_0, x_1;      // the intermediate region: 1 / (a quartic in x = x_1 f - x_0)
    R rate, peak, width, f_ring;     // the ringdown: f^(-7/6) peak exp(-rate df) / (df^2 + width), df = f - f_ring
    R f1, f2;                // the frequencies between the regions [Hz]
    R tides, x1, x289, x4;   // the tides: tides f^(13/6) (1 + x1 t^2 + x289 f^(5.78/3)) / (1 + x4 t^8)
    R f_merger, inv_taper;   // the taper: from f_merger over 1 / inv_taper = 0.2 f_merger
};
using XasAmplitude = XasAmplitudeT<float>;

// XasNRTidal: a model of numbers only (see round_to_single, tables.h)
template <class R>
struct XasNRTidalT {
    XasPhaseT<R> phase;
    XasAmplitudeT<R> amplitude;
};
using XasNRTidal = XasNRTidalT<float>;

namespace xas {

GWSL_HD float fast_exp(float x) { return poly_exp(x); }
GWSL_HD double fast_exp(double x) { return ::exp(x); }
GWSL_HD float fast_atan(float x) { return poly_atan(x); }
GWSL_HD double fast_atan(double x) { return ::atan(x); }

// ---------------------------------------------------------------------------------------------- at one frequency
// The powers of f that the model needs: the table of phenomd.h, with f^(5.78/3) (POW_TIDES) in the place of f^(3/4),
// which only IMRPhenomD needs
constexpr int POW_TIDES = POW_F34;

template <class R>
GWSL_HD R inspiral(const XasPhaseT<R>& w, R f, R log_f, R t, R it) {
    const R* c = w.ins;
    const R it2 = it * it;
    // the terms of negative powers in 1 / t, the others in t
    const R low = it * (c[4] + it * (c[3] + it * (c[2] + it2 * c[0])));
    const R high = c[5] + t * (c[6] + t * (c[7] + t * (c[8] + t * (c[9] + t * (c[10] + t * c[11])))));
    return low + high + log_f * (w.log[0] + w.log[1] * t + w.log[2] * f);
}

template <class R>
GWSL_HD R intermediate(const XasPhaseT<R>& w, R f, R log_f, R i_f) {
    const R* c = w.mid;
    const R y = w.y_1 * f - w.y_0;
    return c[0] + c[1] * f + c[2] * log_f + i_f * (c[3] + i_f * (c[4] + i_f * c[5])) + c[6] * fast_atan(R(0.5) * y);
}

template <class R>
GWSL_HD R merger_ringdown(const XasPhaseT<R>& w, R f, R t, R i_f) {
    const R* c = w.end;
    return c[0] + c[1] * f + c[2] * t * t + i_f * (c[3] + i_f * i_f * c[4]) + c[5] * fast_atan(w.y_1 * f - w.y_0);
}

template <class R>
GWSL_HD R star(const R* c, R t) {
    return c[0] + t * t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))));
}

template <class R>
GWSL_HD R tidal_phase(const XasPhaseT<R>& w, R f, R t) {
    const R t2 = t * t;
    const R d_1 = R(1.0) + t2 * (w.den_1[0] + t * w.den_1[1]), d_2 = R(1.0) + t2 * (w.den_2[0] + t * w.den_2[1]);
    const R e = R(1.0) + fast_exp(w.start - w.rate * f);
    return t2 * f * (star(w.num_1, t) * d_2 + star(w.num_2, t) * d_1) * ((w.love[0] + w.love[1] * f) * e + w.love[2])
         / (d_1 * d_2 * e);
}

}  // namespace xas

// The regions that a frequency can be in: only the inspiral of both the phase and the amplitude, below the taper
// (f < xas_simple(w)); also the intermediate ones and the taper (below the merger-ringdown); all of them
enum { XAS_INSPIRAL, XAS_INTERMEDIATE, XAS_ALL };

// The phase at the frequency of the powers p
template <class R>
GWSL_HD R xas_phase_at(const XasPhaseT<R>& w, const R* p, int regions = XAS_ALL) {
    const R f = p[POW_F], t = p[POW_F13], it = p[POW_FM13];
    const R tides = xas::tidal_phase(w, f, t);
    R phase = R(0.0);
    if (regions == XAS_INSPIRAL) return xas::inspiral(w, f, p[POW_LOG_F], t, it) + tides;
#ifdef __CUDA_ARCH__
    // the threads of a warp have adjacent frequencies, so that nearly all warps are in one region
    if (f < w.f1) return xas::inspiral(w, f, p[POW_LOG_F], t, it) + tides;
#endif
    phase = xas::intermediate(w, f, p[POW_LOG_F], p[POW_INV_F]);
    if (regions == XAS_ALL) phase = f < w.f2 ? phase : xas::merger_ringdown(w, f, t, p[POW_INV_F]);
    phase += w.spin[0] * it + t * (w.spin[1] + t * w.spin[2]);
#ifndef __CUDA_ARCH__
    const R inspiral = xas::inspiral(w, f, p[POW_LOG_F], t, it);
    phase = f < w.f1 ? inspiral : phase;
#endif
    return phase + tides;
}

// The amplitude at 1 Mpc at the frequency of the powers p
template <class R>
GWSL_HD R xas_amplitude_at(const XasAmplitudeT<R>& w, const R* p, int regions = XAS_ALL) {
    const R f = p[POW_F], t = p[POW_F13], t2 = t * t, t4 = t2 * t2;
    const R tides = w.tides * f * f * f * t * (R(1.0) + w.x1 * t2 + w.x289 * p[xas::POW_TIDES]) / (R(1.0) + w.x4 * t4 * t4);
    const R* c = w.ins;
    const R inspiral = c[0] + t2 * (c[2] + t * (c[3] + t * (c[4] + t * (c[5] + t * (c[6] + t * (c[7] + t * (c[8] + t * c[9])))))));
    if (regions == XAS_INSPIRAL) return p[POW_FM76] * (inspiral + tides);
    R a = p[POW_FM76] * inspiral;
#ifdef __CUDA_ARCH__
    if (f >= w.f1)
#endif
    {
        const R x = w.x_1 * f - w.x_0;
        const R* d = w.mid;
        R b = R(1.0) / (d[0] + x * (d[1] + x * (d[2] + x * (d[3] + x * d[4]))));
        if (regions == XAS_ALL) {
            const R df = f - w.f_ring;
            b = f < w.f2 ? b : p[POW_FM76] * w.peak * xas::fast_exp(-w.rate * df) / (df * df + w.width);
        }
        a = f < w.f1 ? a : b;
    }
    a += p[POW_FM76] * tides;
    // the taper 1 / (1 + exp(-1 / z - 1 / (z - 1)))
#ifdef __CUDA_ARCH__
    if (f > w.f_merger)
#endif
    {
        const R z = (f - w.f_merger) * w.inv_taper;
        const R in = z > R(0.0) && z < R(1.0) ? z : R(0.5);
        const R taper = R(1.0) / (R(1.0) + xas::fast_exp((R(1.0) - R(2.0) * in) / (in * (in - R(1.0)))));
        a = z <= R(0.0) ? a : (z < R(1.0) ? a * taper : R(0.0));
    }
    return a;
}

// Below this frequency XAS_INSPIRAL is enough
template <class R>
GWSL_HD R xas_simple(const XasPhaseT<R>& w, const XasAmplitudeT<R>& a) {
    return math::fmin(w.f1, math::fmin(a.f1, a.f_merger));
}

template <class R>
GWSL_HD void xas_powers(R f, R* p) {
    p[POW_F] = f;
    p[POW_LOG_F] = math::log(f);
    p[POW_F13] = math::cbrt(f);
    p[POW_FM13] = R(1.0) / p[POW_F13];
    p[xas::POW_TIDES] = math::exp(R(5.78 / 3.0) * p[POW_LOG_F]);
    p[POW_FM76] = R(1.0) / (f * math::sqrt(p[POW_F13]));
    p[POW_INV_F] = R(1.0) / f;
}

// The amplitude at 1 Mpc and the phase at the frequency f [Hz]
template <class R>
GWSL_HD void xas_amplitude_phase(const XasNRTidalT<R>& w, R f, R* amplitude, R* phase) {
    R p[N_POWERS];
    xas_powers(f, p);
    *amplitude = xas_amplitude_at(w.amplitude, p);
    *phase = xas_phase_at(w.phase, p);
}

// ---------------------------------------------------------------------------------------------------- the set-up
namespace xas {

// The coefficients of the polynomial of degree N - 1 through the N points (x, y), in y: Newton's divided differences,
// then the expansion of Newton's form
template <int N, class R>
GWSL_HD void interpolate(const R* x, R* y) {
    GWSL_UNROLL
    for (int k = 1; k < N; k++)
        GWSL_UNROLL
        for (int i = N - 1; i >= k; i--) y[i] = (y[i] - y[i - 1]) / (x[i] - x[i - k]);
    GWSL_UNROLL
    for (int k = N - 2; k >= 0; k--)
        GWSL_UNROLL
        for (int i = k; i < N - 1; i++) y[i] -= x[k] * y[i + 1];
}

// The phase of IMRPhenomXAS in the powers of the frequency f [Hz], without the constant and the linear term that align
// it; f_ring, f_damp, f_meco, f_isco: M f. m13 = M^(1/3) with M in seconds.
template <class R>
GWSL_HD void phase_setup(R eta, R delta, R s, R s_tot, R chi_1, R chi_2, R M, R m13, R log_m, R f_ring, R f_damp, R f_meco,
                         R f_isco, XasPhaseT<R>& w) {
    const R i_eta = R(1.0) / eta, dchi = chi_1 - chi_2, dd = dchi * delta;
    const R i_m13 = R(1.0) / m13, i_m = R(1.0) / M, i_damp = R(1.0) / f_damp;
    // the inspiral: the PN coefficients, and four pseudo-PN ones from the slope at four frequencies
    R pn[10];
    xas_tf2(eta, delta, chi_1, chi_2, pn);
    {
        const R low = R(0.0026), width = R(1.020) * f_meco - low;
        R v[4] = {xas_phase_cv<0>(eta, s, dchi, dd), xas_phase_cv<1>(eta, s, dchi, dd), xas_phase_cv<2>(eta, s, dchi, dd),
                  xas_phase_cv<3>(eta, s, dchi, dd)};
        v[0] += v[2];
        v[1] += v[2];
        v[3] += v[2];
        const R x[4] = {R(0.13750688670741412 /* 0.0026^(1/3) */), math::cbrt(low + R(0.25) * width), math::cbrt(low + R(0.75) * width),
                        math::cbrt(low + width)};
        interpolate<4>(x, v);
        const R c[12] = {pn[0], R(0.0), pn[1], pn[2], pn[3], pn[4] * log_m, pn[5] + pn[6] * log_m, pn[7],
                         pn[8] + pn[9] * log_m + R(-5.0 / 3.0) * v[0], R(-5.0 / 4.0) * v[1], -v[2], R(-5.0 / 6.0) * v[3]};
        const R norm = R(-0.0034779886781413872) * i_eta;
        R power = norm * i_m13 * i_m13 * i_m13 * i_m13 * i_m13;
        GWSL_UNROLL
        for (int k = 0; k < 12; k++) {
            w.ins[k] = c[k] * power;
            power *= m13;
        }
        w.log[0] = norm * pn[4];
        w.log[1] = norm * pn[6] * m13;
        w.log[2] = norm * pn[9] * M;
    }
    // the merger-ringdown: the slope r_0 + r_1 u^(-1/3) + r_2 u^(-2) + r_3 u^(-4) + l / (1 + y^2), u = f / f_ring and
    // y = (f - f_ring) / f_damp, from its value at five frequencies
    const R f_im = R(0.6) * (R(0.5) * f_ring + f_isco), i_ring = R(1.0) / f_ring;
    const R v_3 = xas_phase_cv<11>(eta, s_tot, dchi, dd), v_1 = xas_phase_cv<9>(eta, s_tot, dchi, dd) + v_3;
    const R v_0 = xas_phase_cv<8>(eta, s_tot, dchi, dd) + v_1;
    R r[5], lorentzian;
    {
        const R width = f_ring + R(1.25) * f_damp - f_im;
        const R f[5] = {f_ring, f_im, f_im + R(0.14644660940672627) * width, f_im + R(0.5) * width, f_im + width};
        const R v[5] = {v_3, v_0, v_1, xas_phase_cv<10>(eta, s_tot, dchi, dd) + v_3, xas_phase_cv<12>(eta, s_tot, dchi, dd) + v_3};
        // at f_ring every basis function is 1: that row is subtracted from the others
        R a[4][5];
        GWSL_UNROLL
        for (int i = 0; i < 4; i++) {
            const R iu = f_ring / f[i + 1], y = (f[i + 1] - f_ring) * i_damp, iu2 = iu * iu;
            a[i][0] = math::cbrt(iu) - R(1.0);
            a[i][1] = iu2 - R(1.0);
            a[i][2] = iu2 * iu2 - R(1.0);
            a[i][3] = -y * y / (R(1.0) + y * y);
            a[i][4] = v[i + 1] - v[0];
        }
        GWSL_UNROLL
        for (int k = 0; k < 3; k++)
            GWSL_UNROLL
            for (int i = k + 1; i < 4; i++) {
                const R q = a[i][k] / a[k][k];
                GWSL_UNROLL
                for (int j = k + 1; j < 5; j++) a[i][j] -= q * a[k][j];
            }
        r[4] = a[3][4] / a[3][3];
        r[3] = (a[2][4] - a[2][3] * r[4]) / a[2][2];
        r[2] = (a[1][4] - a[1][3] * r[4] - a[1][2] * r[3]) / a[1][1];
        r[1] = (a[0][4] - a[0][3] * r[4] - a[0][2] * r[3] - a[0][1] * r[2]) / a[0][0];
        r[0] = v[0] - r[1] - r[2] - r[3] - r[4];
        lorentzian = r[4];                          // cL / f_damp^2 of IMRPhenomXAS
    }
    // the intermediate region: the slope as a quartic in q = f_ring / f, and a Lorentzian, from its value at five
    // frequencies between the bounds of the region
    const R df = (f_im - f_meco) * R(0.03), f_1 = f_meco - df, f_2 = f_im + R(0.5) * df;
    w.f1 = f_1 * i_m;
    w.f2 = f_2 * i_m;
    R slope;                                         // of the inspiral at f1, in M f
    {
        const R f = w.f1, t = math::cbrt(f), it = R(1.0) / t, log_f = math::log(f);
        const R* c = w.ins;
        R d = R(0.0);
        GWSL_UNROLL
        for (int k = 11; k > 5; k--) d = d * t + R(k - 5) / R(3.0) * c[k];
        d = d * t;                                   // sum_{k > 5} (k - 5) / 3 c_k t^(k - 5)
        d += it * (R(-1.0 / 3.0) * c[4] + it * (R(-2.0 / 3.0) * c[3] + it * (-c[2] + it * it * R(-5.0 / 3.0) * c[0])));
        d += w.log[0] + w.log[1] * t * (R(1.0) + log_f / R(3.0)) + w.log[2] * f * (R(1.0) + log_f);
        slope = d / f * i_m;
    }
    const R width = f_2 - f_1;
    const R f[5] = {f_1, f_1 + R(0.14644660940672627) * width, f_1 + R(0.5) * width, f_1 + R(0.8535533905932737) * width, f_2};
    const R v_int_2 = xas_phase_cv<5>(eta, s_tot, dchi, dd) + v_3;
    R b[5] = {slope * eta, R(0.75) * (xas_phase_cv<4>(eta, s_tot, dchi, dd) + v_3) + R(0.25) * xas_phase_cv<6>(eta, s_tot, dchi, dd),
              v_int_2, xas_phase_cv<7>(eta, s_tot, dchi, dd) + v_int_2, v_0};
    R q[5];
    GWSL_UNROLL
    for (int i = 0; i < 5; i++) {
        const R y = (f[i] - f_ring) * i_damp;
        q[i] = f_ring / f[i];
        b[i] -= R(4.0) * lorentzian / (R(4.0) + y * y);
    }
    interpolate<5>(q, b);
    // the integrals of the slopes, in f [Hz]
    const R F = f_ring * i_m;
    w.y_1 = M * i_damp;
    w.y_0 = f_ring * i_damp;
    const R scale = i_eta;
    w.mid[1] = scale * b[0] * M;
    w.mid[2] = scale * b[1] * f_ring;
    w.mid[3] = -scale * b[2] * f_ring * F;
    w.mid[4] = R(-1.0 / 2.0) * scale * b[3] * f_ring * F * F;
    w.mid[5] = R(-1.0 / 3.0) * scale * b[4] * f_ring * F * F * F;
    w.mid[6] = scale * R(2.0) * lorentzian * f_damp;
    const R c_ring = math::cbrt(F);
    w.end[1] = scale * r[0] * M;
    w.end[2] = scale * R(1.5) * r[1] * M * c_ring;
    w.end[3] = -scale * r[2] * f_ring * F;
    w.end[4] = R(-1.0 / 3.0) * scale * r[3] * f_ring * F * F * F;
    w.end[5] = scale * lorentzian * f_damp;
    // the shifts that make the phase and its slope continuous: the slopes agree by construction at f1 (the first of
    // the five frequencies) and at f2 up to the difference of the two fits
    w.mid[0] = w.end[0] = R(0.0);
    {
        const R t1 = math::cbrt(w.f1), l1 = math::log(w.f1), i1 = R(1.0) / w.f1;
        w.mid[0] = inspiral(w, w.f1, l1, t1, R(1.0) / t1) - intermediate(w, w.f1, l1, i1);
        const R iu = f_ring / f_2, y = (f_2 - f_ring) * i_damp, iu2 = iu * iu;
        const R d_mid = v_0;                         // the slope of the intermediate region at f2
        const R d_end = r[0] + r[1] * math::cbrt(iu) + r[2] * iu2 + r[3] * iu2 * iu2 + r[4] / (R(1.0) + y * y);
        w.end[1] += scale * (d_mid - d_end) * M;
        const R t2 = math::cbrt(w.f2), i2 = R(1.0) / w.f2;
        w.end[0] = intermediate(w, w.f2, math::log(w.f2), i2) - merger_ringdown(w, w.f2, t2, i2);
    }
}

// The slope of phase_setup's phase at f [Hz]
template <class R>
GWSL_HD R phase_slope(const XasPhaseT<R>& w, R f) {
    const R t = math::cbrt(f), it = R(1.0) / t, log_f = math::log(f), i_f = R(1.0) / f, y = w.y_1 * f - w.y_0;
    if (f < w.f1) {
        const R* c = w.ins;
        R d = R(0.0);
        GWSL_UNROLL
        for (int k = 11; k > 5; k--) d = d * t + R(k - 5) / R(3.0) * c[k];
        d = d * t;
        d += it * (R(-1.0 / 3.0) * c[4] + it * (R(-2.0 / 3.0) * c[3] + it * (-c[2] + it * it * R(-5.0 / 3.0) * c[0])));
        d += w.log[0] + w.log[1] * t * (R(1.0) + log_f / R(3.0)) + w.log[2] * f * (R(1.0) + log_f);
        return d * i_f;
    }
    if (f < w.f2) {
        const R* c = w.mid;
        return c[1] + i_f * (c[2] - i_f * (c[3] + i_f * (R(2.0) * c[4] + i_f * R(3.0) * c[5]))) + c[6] * R(2.0) * w.y_1 / (R(4.0) + y * y);
    }
    const R* c = w.end;
    return c[1] + R(2.0 / 3.0) * c[2] * it - i_f * i_f * (c[3] + R(3.0) * i_f * i_f * c[4]) + c[5] * w.y_1 / (R(1.0) + y * y);
}

// The slope of tidal_phase at f [Hz]
template <class R>
GWSL_HD R tidal_slope(const XasPhaseT<R>& w, R f) {
    const R t = math::cbrt(f), t2 = t * t;
    auto one = [&](const R* n, const R* d, R* slope) {
        const R num = star(n, t), den = R(1.0) + t2 * (d[0] + t * d[1]);
        const R d_num = t * (R(2.0) * n[1] + t * (R(3.0) * n[2] + t * (R(4.0) * n[3] + t * (R(5.0) * n[4] + t * R(6.0) * n[5]))));
        const R d_den = t * (R(2.0) * d[0] + R(3.0) * t * d[1]);
        const R t4 = t2 * t2, i = R(1.0) / den;
        *slope = t4 * i * (R(5.0) * num + t * (d_num - num * d_den * i));
        return t4 * t * num * i;
    };
    R d_1, d_2;
    const R sum = one(w.num_1, w.den_1, &d_1) + one(w.num_2, w.den_2, &d_2);
    const R e = math::exp(w.start - w.rate * f), g = R(1.0) / (R(1.0) + e);
    return (d_1 + d_2) / (R(3.0) * t2) * (w.love[0] + w.love[1] * f + w.love[2] * g) + sum * (w.love[1] + w.love[2] * w.rate * e * g * g);
}

// The tidal phase of one star of mass fraction X (Y: of the other) in t = f^(1/3), with v_1 = (pi M)^(1/3)
template <class R>
GWSL_HD void star_setup(R X, R Y, R lambda, R v_1, R* num, R* den) {
    const R pi = R(PI_DOUBLE), X2 = X * X, X3 = X2 * X, d = R(11.0) * X - R(12.0), i_d = R(1.0) / d;
    const R kappa = R(3.0) * Y * X2 * X2 * lambda;
    const R c_newton = R(-3.0) * d / (R(16.0) * X * Y * Y);
    const R c_1 = (R(-1300.0) * X3 + R(11430.0) * X2 + R(4595.0) * X - R(15895.0)) * i_d / R(672.0);
    const R c_2 = (X * (R(216234195.0) + X * (R(874828080.0) + X * (R(791891100.0) + X * (R(-102135600.0) + X * R(22861440.0)))))
                   - R(1939869350.0)) * i_d / R(27433728.0);
    const R c_52 = -pi * (R(10520.0) * X3 - R(7598.0) * X2 + R(22415.0) * X - R(27719.0)) * i_d / R(672.0);
    const R c_32 = -pi;
    const R k = math::exp(R(-8.08155404e-03) * math::log(kappa + R(1.0))), x = math::exp(R(-1.13695919) * math::log(X));
    const R n_52 = R(-9.40654388e+02) + R(6.26517157e+02) * X + R(5.53629706e+02) * k + R(8.84823087e+01) * x;
    const R n_3 = R(4.05483848e+02) - R(4.25525054e+02) * X - R(1.92004957e+02) * k - R(5.10967553e+01) * x;
    const R d_1 = R(3.80343306) - R(25.2026996) * X - R(3.08054443) * x;
    const R d_32 = -(c_52 + c_32 * d_1 - n_52) / c_1;
    const R v2 = v_1 * v_1, v3 = v2 * v_1, f = c_newton * kappa * v2 * v3;
    num[0] = f;
    num[1] = f * (c_1 + d_1) * v2;
    num[2] = f * (c_32 + d_32) * v3;
    num[3] = f * (c_2 + c_1 * d_1) * v2 * v2;
    num[4] = f * n_52 * v2 * v3;
    num[5] = f * n_3 * v3 * v3;
    den[0] = d_1 * v2;
    den[1] = d_32 * v3;
}

}  // namespace xas

// PARTS: the parts of the set-up to compute (phenomd.h)
template <int PARTS = BOTH_PARTS, class R = float>
GWSL_HD void xas_setup(R M_c, R q, R chi_1, R chi_2, R lambda_1, R lambda_2, R f_ref, XasPhaseT<R>* phase,
                       XasAmplitudeT<R>* amplitude) {
    constexpr bool PHASE = PARTS & PHASE_PART, AMPLITUDE = PARTS & AMPLITUDE_PART;
    const R pi = R(PI_DOUBLE);
    const R X1 = R(1.0) / (R(1.0) + q), X2 = q * X1, eta = X1 * X2, delta = X1 - X2;
    const R M = M_c * R(4.925490947641267e-6) * math::exp(R(-0.6) * math::log(eta));       // [s]
    const R m13 = math::cbrt(M), v_1 = R(1.4645918875615231) * m13;                        // (pi M)^(1/3)
    const R s = (X1 * chi_1 + X2 * chi_2 - R(38.0 / 113.0) * eta * (chi_1 + chi_2)) / (R(1.0) - R(76.0 / 113.0) * eta);
    const R s_tot = (X1 * X1 * chi_1 + X2 * X2 * chi_2) / (X1 * X1 + X2 * X2);
    // the remnant, and the frequencies M f of the minimum energy circular orbit and the last stable orbit
    const R a = xas::final_spin_aligned(eta, delta, chi_1, chi_2);
    const R i_mass = R(1.0) / (R(1.0) - xas::radiated_energy(eta, delta, chi_1, chi_2));
    const R f_ring = xas::qnm_ring22(a) * i_mass, f_damp = xas::qnm_damp22(a) * i_mass;
    const R f_meco = xas::meco_frequency(eta, delta, chi_1, chi_2);
    const R radius = nsbh_isco_radius(a), f_isco = R(1.0) / (pi * (radius * math::sqrt(radius) + a));
    const R i_m = R(1.0) / M;
    // the merger frequency (eq. 41 of 2311.07456, 2210.16366)
    const R kappa_eff = R(3.0) * eta * (X1 * X1 * X1 * lambda_1 + X2 * X2 * X2 * lambda_2), x = delta * delta;
    const R merger = R(0.22) * eta * (R(1.0) + R(0.80) * x)
        * (R(1.0) + R(0.25) * (R(1.0) - R(1.99) * x) * (X1 * X1 * chi_1 + X2 * X2 * chi_2))
        * (R(1.0) + kappa_eff * (R(0.0485) * (R(1.0) + R(1.80) * x) + kappa_eff * R(0.00000586) * (R(1.0) + R(599.99) * x)))
        / (R(1.0) + kappa_eff * (R(0.10) * (R(1.0) + R(7.80) * x) + kappa_eff * R(0.000186) * (R(1.0) + R(84.76) * x)));
    const R f_merger = merger * i_m;
    const R kappa = R(3.0 / 13.0) * ((X1 + R(12.0) * X2) * X1 * X1 * X1 * X1 * lambda_1 + (X2 + R(12.0) * X1) * X2 * X2 * X2 * X2 * lambda_2);
    if (PHASE) {
        XasPhaseT<R>& w = *phase;
        xas::phase_setup(eta, delta, s, s_tot, chi_1, chi_2, M, m13, math::log(M), f_ring, f_damp, f_meco, f_isco, w);
        // the spin terms of the quadrupole and octupole of the stars
        R quad_1, oct_1, quad_2, oct_2;
        quadrupole_octupole(lambda_1, &quad_1, &oct_1);
        quadrupole_octupole(lambda_2, &quad_2, &oct_2);
        const R x1s = X1 * X1, x2s = X2 * X2;
        const R q_1 = (quad_1 - R(1.0)) * chi_1 * chi_1 * x1s, q_2 = (quad_2 - R(1.0)) * chi_2 * chi_2 * x2s;
        const R o_1 = (oct_1 - R(1.0)) * chi_1 * chi_1 * chi_1 * x1s * X1, o_2 = (oct_2 - R(1.0)) * chi_2 * chi_2 * chi_2 * x2s * X2;
        const R c_2 = R(-50.0) * (q_1 + q_2);
        const R c_3 = (R(4703.5 / 8.4) + R(2935.0 / 6.0) * X1 - R(120.0) * x1s) * q_1
                    + (R(4703.5 / 8.4) + R(2935.0 / 6.0) * X2 - R(120.0) * x2s) * q_2;
        const R c_35 = R(-400.0) * pi * (q_1 + q_2)
                     + R(10.0) * ((x1s + R(308.0 / 3.0) * X1) * chi_1 + (x2s - R(89.0 / 3.0) * X2) * chi_2) * q_1
                     + R(10.0) * ((x2s + R(308.0 / 3.0) * X2) * chi_2 + (x1s - R(89.0 / 3.0) * X1) * chi_1) * q_2
                     - R(440.0) * (o_1 + o_2);
        const R prefactor = R(3.0 / 128.0) / eta;
        w.spin[0] = -prefactor * c_2 / v_1;
        w.spin[1] = -prefactor * c_3 * v_1;
        w.spin[2] = -prefactor * c_35 * v_1 * v_1;
        // the tides
        const R s_1 = R(1.273000423) + (R(3.64169971e-03) + R(1.76144380e-03) / q) * kappa;
        const R s_2 = R(2.78793291e+01) + (R(1.18175396e-02) - R(5.39996790e-03) / q) * kappa;
        const R s_3 = R(1.42449682e-01) + (R(-1.70505852e-05) + R(3.38040594e-05) / q) * kappa;
        const R g = R(1.0) / (R(1.0) + math::exp(-s_2 * s_3)), h = R(1.0) - g;          // g = e / (1 + e), h = 1 / (1 + e)
        w.start = s_2 * s_3;
        w.rate = R(2.0) * s_2 * pi * M;
        w.love[0] = R(1.0) - (s_1 - R(1.0)) * h;
        w.love[1] = -(s_1 - R(1.0)) * w.rate * g * h;
        w.love[2] = s_1 - R(1.0);
        xas::star_setup(X1, X2, lambda_1, v_1, w.num_1, w.den_1);
        xas::star_setup(X2, X1, lambda_2, v_1, w.num_2, w.den_2);
        // the alignment, into the coefficients of every region
        auto spin_at = [&](R t) { return w.spin[0] / t + t * (w.spin[1] + t * w.spin[2]); };
        const R t_m = math::cbrt(f_merger);
        const R slope = xas::phase_slope(w, f_merger) + xas::tidal_slope(w, f_merger)
            + (-w.spin[0] / t_m + t_m * (w.spin[1] + R(2.0) * t_m * w.spin[2])) / (R(3.0) * f_merger);
        R p[N_POWERS];
        xas_powers(f_ref, p);
        const R base = f_ref < w.f1 ? xas::inspiral(w, f_ref, p[POW_LOG_F], p[POW_F13], p[POW_FM13])
                     : (f_ref < w.f2 ? xas::intermediate(w, f_ref, p[POW_LOG_F], p[POW_INV_F])
                                     : xas::merger_ringdown(w, f_ref, p[POW_F13], p[POW_INV_F]));
        const R constant = slope * f_ref + pi / R(4.0) - base - spin_at(p[POW_F13]) - xas::tidal_phase(w, f_ref, p[POW_F13]);
        w.ins[5] += constant;
        w.ins[8] -= slope;
        w.mid[0] += constant;
        w.mid[1] -= slope;
        w.end[0] += constant;
        w.end[1] -= slope;
        w.ins[4] += w.spin[0];
        w.ins[6] += w.spin[1];
        w.ins[7] += w.spin[2];
    }
    if (AMPLITUDE) {
        XasAmplitudeT<R>& w = *amplitude;
        const R dchi = chi_1 - chi_2, dd = dchi * delta;
        const R amp_0 = R(2.0 * 0.15769578262626002 /* sqrt(5 / (64 pi)) */) * M * M / R(3.085677581491367e22 / 299792458.0);
        const R norm = amp_0 * math::sqrt(R(2.0 / 3.0) * eta) * R(0.8263074871107581);   // times (M f)^(-7/6)
        const R i_m76 = i_m / math::sqrt(m13), scale = norm * i_m76;                      // times f^(-7/6)
        // the inspiral, with three pseudo-PN coefficients from fitted values at 0.5, 0.75 and 1 f_1
        const R f_1 = f_meco + R(0.25) * (f_isco - f_meco), t_1 = math::cbrt(f_1);
        R c[10] = {R(1.0), R(0.0)};
        xas::xas_amp_pn(eta, eta * eta, delta, chi_1, chi_2, c + 2);
        {
            const R v0 = xas::xas_amp_cv<0>(eta, s, dchi, dd), v1 = xas::xas_amp_cv<1>(eta, s, dchi, dd),
                    v2 = xas::xas_amp_cv<2>(eta, s, dchi, dd);
            const R i_1 = R(1.0) / (f_1 * f_1 * t_1);
            c[7] = (R(193.23732329876773) * v0 - R(147.86916939486497) * v1 + R(38.227640426112686) * v2) * i_1;
            c[8] = (R(-405.9225177333216) * v0 + R(334.17264854592605) * v1 - R(90.23877138864735) * v2) * i_1 / t_1;
            c[9] = (R(212.6851944345539) * v0 - R(186.3034791510611) * v1 + R(53.011130962534665) * v2) * i_1 / (t_1 * t_1);
        }
        // the ringdown
        const R g_2 = xas::xas_amp_cv<4>(eta, s_tot, dchi, dd), g_3 = xas::xas_amp_cv<5>(eta, s_tot, dchi, dd), w_d = f_damp * g_3;
        const R f_4 = math::fabs(f_ring + (g_2 <= R(1.0) ? w_d * (math::sqrt(R(1.0) - g_2 * g_2) - R(1.0)) / g_2 : -w_d / g_2));
        const R u = f_4 - f_ring, den = u * u + w_d * w_d, rd = xas::xas_amp_cv<6>(eta, s_tot, dchi, dd);     // its value at f_4
        const R rate = g_2 / w_d;
        // the intermediate region: (M f)^(7/6) / amplitude as a quartic in x = (f - f_1) / (f_4 - f_1), from the values and
        // slopes at its ends and a fitted value at its middle
        const R h = f_4 - f_1;
        {
            R value = R(0.0), d_value = R(0.0);
            GWSL_UNROLL
            for (int k = 9; k >= 0; k--) {
                d_value = d_value * t_1 + R(k) / R(3.0) * c[k];
                value = value * t_1 + c[k];
            }
            const R i_1 = f_1 * math::sqrt(t_1) / value, i_4 = f_4 * math::sqrt(math::cbrt(f_4)) / rd;
            const R y_1 = i_1, d_1 = h * i_1 * (R(7.0 / 6.0) - d_value / value) / f_1;
            const R y_4 = i_4, d_4 = h * i_4 * (R(7.0 / 6.0) / f_4 + rate + R(2.0) * u / den);
            const R y_2 = R(1.0) / xas::xas_amp_cv<3>(eta, s_tot, dchi, dd);
            const R A = y_4 - y_1 - d_1, B = d_4 - d_1, C = R(16.0) * (y_2 - y_1) - R(8.0) * d_1;
            const R i_norm = R(1.0) / norm, k_2 = C + B - R(5.0) * A, k_3 = C - A - R(3.0) * k_2;
            w.mid[0] = y_1 * i_norm;
            w.mid[1] = d_1 * i_norm;
            w.mid[2] = k_2 * i_norm;
            w.mid[3] = k_3 * i_norm;
            w.mid[4] = (A - k_2 - k_3) * i_norm;
        }
        R power = scale;
        GWSL_UNROLL
        for (int k = 0; k < 10; k++) {
            w.ins[k] = c[k] * power;
            power *= m13;
        }
        w.x_0 = f_1 / h;
        w.x_1 = M / h;
        w.f1 = f_1 * i_m;
        w.f2 = f_4 * i_m;
        w.f_ring = f_ring * i_m;
        w.rate = rate * M;
        w.width = w_d * w_d * i_m * i_m;
        w.peak = scale * rd * den * math::exp(u * rate) * i_m * i_m;
        // the tides (eq. 24 of 1905.06011), in x = (pi M f)^(2/3)
        const R v2 = v_1 * v_1, v4 = v2 * v2;
        w.tides = R(-9.0) * kappa * amp_0 * R(2.0 * 0.7926654595212022 /* sqrt(pi / 5) */) * v4 * v2 * math::sqrt(v_1);
        w.x1 = R(4.157407407407407) * v2;
        w.x289 = R(2519.111111111111) * math::exp(R(5.78) * math::log(v_1));
        w.x4 = R(13477.8073677) * v4 * v4;
        w.f_merger = f_merger;
        w.inv_taper = R(5.0) / f_merger;
    }
}

}  // namespace gwsl
