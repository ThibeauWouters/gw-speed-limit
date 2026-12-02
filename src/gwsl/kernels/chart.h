// The density of the samplers, ln(L pi V), at a point of the unit cube: the map from the cube to the sampling
// coordinates and to the physical parameters, and the prior with the Jacobian of that map, as gwsl.coordinates
// (SamplingCoordinates) and gwsl.prior (Prior, TidalPrior) compute them, for the aligned-spin waveforms.
//
// The coordinates of the cube are, in order,
//   aligned spins, sampled sky:  M_c, ln q, chi_eff, cumchidiff, d_hat, iota, zenith, azimuth, psi, tau
//   tidal, fixed sky:            M_c, ln q, chi_eff, cumchidiff, lambda_1, lambda_2, d_hat, iota, psi, tau
// where tau is the arrival time at the first detector (sampled sky) or at the centre of the Earth (fixed sky) before
// the linear-free shift, which the likelihood gives (likelihood.h).
#pragma once

#include <algorithm>
#include <cmath>

#include "likelihood.h"

namespace gwsl {

constexpr int MAX_DIMENSIONS = 14;            // 10 for the aligned-spin charts, 14 for a precessing one
constexpr double PI_D = 3.14159265358979323846;

struct Chart {
    int tidal;                                   // 1: tidal prior with a fixed sky
    int n_dimensions;
    float lo[MAX_DIMENSIONS], width[MAX_DIMENSIONS];
    float log_volume;                            // of the box
    float log_constant;                          // the constant terms of the log prior
    float a_max;                                 // the largest spin magnitude
    float M_c[2], q_min, d_L[2], t[2];           // the bounds of the prior (t: t_det or, with a fixed sky, t_c)
    float t_c[2];                                // the bounds of t_c (sampled sky)
    float lambda_max;
    float basis[9];                              // the sky basis of the prior (row-major), the zenith along the baseline
    float gmst;                                  // the sidereal time of the trigger (the prior's sky)
    float ra, dec;                               // the fixed sky
    float vertex[3];                             // of the first detector [m]
    float weights[MAX_DETECTORS];                // the network weights of d_hat
};

// The physical parameters of a cube point (before the linear-free shift), and what the density needs besides
struct ChartPoint {
    float p[N_PARAMETERS];                       // the parameters of the likelihood, with t_c before the shift
    float log_prior;                             // the log prior and log Jacobian, without the bounds of the time
    float tau;                                   // the time coordinate before the shift
    bool inside;                                 // inside the prior, apart from the bounds of the time
};

GWSL_HD float log_aligned_spin(float chi, float a_max) {
    return logf(-logf(fmaxf(fabsf(chi), 1e-30f) / a_max) / (2.0f * a_max));
}

// sqrt(sum_det w_det |F_+ (1 + cos^2 iota) / 2 - i F_x cos iota|^2), at the prior's sidereal time
GWSL_HD float network_response(const Chart& c, const Tables& t, float ra, float dec, float psi, float iota) {
    float ci = cosf(iota), plus = 0.5f * (1.0f + ci * ci), r2 = 0.0f;
    for (int d = 0; d < t.n_detectors; d++) {
        Response r = response(t, d, ra, dec, psi, c.gmst);
        r2 += c.weights[d] * ((r.f_plus * plus) * (r.f_plus * plus) + (r.f_cross * ci) * (r.f_cross * ci));
    }
    return sqrtf(r2);
}

// The spins along the line of constant chi_eff, and the ends of the line (lo, hi) for chi_2
template <class R>
GWSL_HD void spins_on_line(const Chart& c, R q, R chi_eff, R cum, R* chi_1, R* chi_2, R* lo, R* hi) {
    R a = c.a_max;
    *lo = math::fmax(-a, ((R(1.0) + q) * chi_eff - a) / q);
    *hi = math::fmin(a, ((R(1.0) + q) * chi_eff + a) / q);
    *chi_2 = *lo + cum * (*hi - *lo);
    *chi_1 = (R(1.0) + q) * chi_eff - q * *chi_2;
}

// The parameters of a cube point that the waveform's set-up reads (M_c, q, the spins and the deformabilities), as
// chart_point computes them; the CPU computes them in double precision for the set-up (setup_waveform_double)
template <class R>
GWSL_HD void chart_intrinsic(const Chart& c, const float* u, R* p) {
    R x[6];
    const int n = c.tidal ? 6 : 4;
    for (int i = 0; i < n; i++) x[i] = R(c.lo[i]) + R(c.width[i]) * R(u[i]);
    R lo, hi;
    p[M_C] = x[0];
    p[Q] = math::exp(x[1]);
    spins_on_line(c, p[Q], x[2], x[3], &p[CHI_1], &p[CHI_2], &lo, &hi);
    p[LAMBDA_1] = c.tidal ? x[4] : R(0.0);
    p[LAMBDA_2] = c.tidal ? x[5] : R(0.0);
}

// The sky of a sampled point: the unit vector n towards the source in the Earth's frame, and its right ascension and
// declination
GWSL_HD void sky_of(const Chart& c, float zenith, float azimuth, float* n, float* ra, float* dec) {
    float sz = sinf(zenith), k3[3] = {sz * cosf(azimuth), sz * sinf(azimuth), cosf(zenith)};
    for (int i = 0; i < 3; i++) n[i] = c.basis[3 * i] * k3[0] + c.basis[3 * i + 1] * k3[1] + c.basis[3 * i + 2] * k3[2];
    *ra = fmodf(atan2f(n[1], n[0]) + c.gmst, 2.0f * PI);
    if (*ra < 0.0f) *ra += 2.0f * PI;
    *dec = asinf(fminf(fmaxf(n[2], -1.0f), 1.0f));
}

// t_c from the time coordinate: the arrival at the first detector less its delay (sampled sky), or itself
GWSL_HD float arrival_t_c(const Chart& c, float tau, const float* n) {
    return c.tidal ? tau : tau + (n[0] * c.vertex[0] + n[1] * c.vertex[1] + n[2] * c.vertex[2]) / SPEED_OF_LIGHT;
}

// The parameters of a cube point that the detectors' responses read (ra, dec, psi, and t_c before the shift), as
// chart_point computes them
GWSL_HD void chart_sky(const Chart& c, const float* u, float* p) {
    const int k = c.n_dimensions - 4;                  // zenith, azimuth (sampled sky), psi, tau
    float x[4];
    for (int i = 0; i < 4; i++) x[i] = c.lo[k + i] + c.width[k + i] * u[k + i];
    float n[3] = {0.0f, 0.0f, 0.0f};
    p[RA] = c.ra;
    p[DEC] = c.dec;
    if (!c.tidal) sky_of(c, x[0], x[1], n, &p[RA], &p[DEC]);
    p[PSI] = x[2];
    p[T_C] = arrival_t_c(c, x[3], n);
}

GWSL_HD ChartPoint chart_point(const Chart& c, const Tables& t, const float* u) {
    ChartPoint out;
    float x[MAX_DIMENSIONS];
    for (int i = 0; i < c.n_dimensions; i++) x[i] = c.lo[i] + c.width[i] * u[i];
    float M_c = x[0], lnq = x[1], chi_eff = x[2], cum = x[3];
    int k = 4;
    float lambda_1 = 0.0f, lambda_2 = 0.0f;
    if (c.tidal) {
        lambda_1 = x[k++];
        lambda_2 = x[k++];
    }
    float d_hat = x[k++], iota = x[k++];
    float zenith = 0.0f, azimuth = 0.0f;
    if (!c.tidal) {
        zenith = x[k++];
        azimuth = x[k++];
    }
    float psi = x[k++], tau = x[k++];

    // the spins along the line of constant chi_eff
    float q = expf(lnq), a = c.a_max, lo, hi, chi_1, chi_2;
    spins_on_line(c, q, chi_eff, cum, &chi_1, &chi_2, &lo, &hi);
    // the sky
    float ra = c.ra, dec = c.dec;
    float n[3] = {0.0f, 0.0f, 0.0f};
    if (!c.tidal) sky_of(c, zenith, azimuth, n, &ra, &dec);
    float scale = powf(M_c, 5.0f / 6.0f) * network_response(c, t, ra, dec, psi, iota);
    float d_L = d_hat * scale;

    out.p[M_C] = M_c;
    out.p[Q] = q;
    out.p[CHI_1] = chi_1;
    out.p[CHI_2] = chi_2;
    out.p[LAMBDA_1] = lambda_1;
    out.p[LAMBDA_2] = lambda_2;
    out.p[D_L] = d_L;
    out.p[IOTA] = iota;
    out.p[RA] = ra;
    out.p[DEC] = dec;
    out.p[PSI] = psi;
    out.tau = tau;
    out.p[T_C] = arrival_t_c(c, tau, n);

    bool inside = (lnq < 0.0f) & (d_hat > 0.0f) & (cum > 0.0f) & (cum < 1.0f);
    inside &= (M_c > c.M_c[0]) & (M_c < c.M_c[1]) & (q > c.q_min) & (q < 1.0f) & (fabsf(chi_1) < a) & (fabsf(chi_2) < a);
    inside &= (d_L > c.d_L[0]) & (d_L < c.d_L[1]) & (iota > 0.0f) & (iota < PI) & (psi > 0.0f) & (psi < PI);
    if (c.tidal) inside &= (lambda_1 > 0.0f) & (lambda_1 < c.lambda_max) & (lambda_2 > 0.0f) & (lambda_2 < c.lambda_max);
    else inside &= (zenith > 0.0f) & (zenith < PI) & (azimuth > 0.0f) & (azimuth < 2.0f * PI);
    out.inside = inside;

    float lp = logf(M_c) + 0.4f * log1pf(q) - 1.2f * lnq + log_aligned_spin(chi_1, a) + log_aligned_spin(chi_2, a)
             + 2.0f * logf(d_L) + logf(sinf(iota)) + c.log_constant;
    if (!c.tidal) lp += logf(sinf(zenith));
    // the Jacobian of the map from the sampling coordinates
    lp += lnq + logf((1.0f + q) * (hi - lo)) + logf(scale);
    out.log_prior = lp;
    return out;
}

// Whether the time is inside the prior, once the shift is known
GWSL_HD bool time_inside(const Chart& c, const ChartPoint& x, float shift) {
    float t = x.tau + shift;
    bool ok = (t > c.t[0]) & (t < c.t[1]);
    if (!c.tidal) {
        float t_c = x.p[T_C] + shift;
        ok &= (t_c > c.t_c[0]) & (t_c < c.t_c[1]);
    }
    return ok;
}

}  // namespace gwsl

namespace gwsl {

// The chart from a flat array (the layout of gwsl.kernels.chart_array)
GWSL_HD Chart chart_from(const float* a) {
    Chart c;
    int k = 0;
    c.tidal = (int)a[k++];
    c.n_dimensions = (int)a[k++];
    for (int i = 0; i < MAX_DIMENSIONS; i++) c.lo[i] = a[k++];
    for (int i = 0; i < MAX_DIMENSIONS; i++) c.width[i] = a[k++];
    c.log_volume = a[k++];
    c.log_constant = a[k++];
    c.a_max = a[k++];
    c.M_c[0] = a[k++];
    c.M_c[1] = a[k++];
    c.q_min = a[k++];
    c.d_L[0] = a[k++];
    c.d_L[1] = a[k++];
    c.t[0] = a[k++];
    c.t[1] = a[k++];
    c.t_c[0] = a[k++];
    c.t_c[1] = a[k++];
    c.lambda_max = a[k++];
    for (int i = 0; i < 9; i++) c.basis[i] = a[k++];
    c.gmst = a[k++];
    c.ra = a[k++];
    c.dec = a[k++];
    for (int i = 0; i < 3; i++) c.vertex[i] = a[k++];
    for (int i = 0; i < MAX_DETECTORS; i++) c.weights[i] = a[k++];
    return c;
}

constexpr int CHART_SIZE = 2 + 2 * MAX_DIMENSIONS + 13 + 9 + 3 + 3 + MAX_DETECTORS;

}  // namespace gwsl

namespace gwsl {

// The image of a cube point across the plane of a mirror move (a row of gwsl.coordinates.mirror_planes: the unit
// normal, and the shift of the polarisation angle or -1 to draw it from w): the image of the sky direction and of the
// polarisation, and the inclination reflected about pi / 2 (sampled sky only), as SamplingCoordinates.mirror. Returns
// the log of the Jacobian of the map in the cube, which the polar angle of the sky contributes.
GWSL_HD double mirror_point(const Chart& c, const float* u, const double* move, double w, float* out) {
    const int IOTA_ = 5, ZENITH = 6, AZIMUTH = 7, PSI_ = 8;
    auto coordinate = [&](int i) { return (double)c.lo[i] + (double)c.width[i] * (double)u[i]; };
    const double zenith = coordinate(ZENITH), azimuth = coordinate(AZIMUTH), psi = coordinate(PSI_);
    const double sz = sin(zenith), k[3] = {sz * cos(azimuth), sz * sin(azimuth), cos(zenith)};
    double n[3], m[3];
    for (int i = 0; i < 3; i++) n[i] = c.basis[3 * i] * k[0] + c.basis[3 * i + 1] * k[1] + c.basis[3 * i + 2] * k[2];
    auto frame = [](const double* v, double* a, double* b) {
        double st = fmax(hypot(v[0], v[1]), 1e-30), cp = v[0] / st, sp = v[1] / st;
        a[0] = cp * v[2]; a[1] = sp * v[2]; a[2] = -st;
        b[0] = -sp; b[1] = cp; b[2] = 0.0;
    };
    double a[3], b[3];
    frame(n, a, b);
    for (int i = 0; i < 3; i++) m[i] = -a[i] * sin(psi) - b[i] * cos(psi);
    const double dn = 2.0 * (n[0] * move[0] + n[1] * move[1] + n[2] * move[2]);
    const double dm = 2.0 * (m[0] * move[0] + m[1] * move[1] + m[2] * move[2]);
    for (int i = 0; i < 3; i++) {
        n[i] -= dn * move[i];
        m[i] -= dm * move[i];
    }
    double k2[3];
    for (int i = 0; i < 3; i++) k2[i] = c.basis[i] * n[0] + c.basis[3 + i] * n[1] + c.basis[6 + i] * n[2];
    const double zenith2 = acos(fmin(fmax(k2[2], -1.0), 1.0));
    double azimuth2 = fmod(atan2(k2[1], k2[0]), 2.0 * PI_D);
    if (azimuth2 < 0.0) azimuth2 += 2.0 * PI_D;
    frame(n, a, b);
    double psi2;
    if (move[3] < 0.0) {
        psi2 = PI_D * w;
    } else {
        psi2 = fmod(atan2(-(m[0] * a[0] + m[1] * a[1] + m[2] * a[2]), -(m[0] * b[0] + m[1] * b[1] + m[2] * b[2])) + move[3], PI_D);
        if (psi2 < 0.0) psi2 += PI_D;
    }
    for (int i = 0; i < c.n_dimensions; i++) out[i] = u[i];
    auto put = [&](int i, double v) { out[i] = (float)((v - (double)c.lo[i]) / (double)c.width[i]); };
    put(ZENITH, zenith2);
    put(AZIMUTH, azimuth2);
    put(PSI_, psi2);
    put(IOTA_, PI_D - coordinate(IOTA_));
    return log(fabs(sz)) - log(fmax(fabs(sin(zenith2)), 1e-30));
}

}  // namespace gwsl
