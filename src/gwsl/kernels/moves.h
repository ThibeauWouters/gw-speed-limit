// The moves of the latent sampler (gwsl.latent) for one walker or one candidate, shared by the loop on the CPU
// (latent.h) and the kernels on the GPU (cuda.cu): counter-based random numbers, ellipsoids, and the candidates of the
// independence, latent slice and mirror moves. Everything here is double precision; the points are single precision.
#pragma once

#include "chart.h"
#include "de.h"

namespace gwsl {

constexpr int MAX_MODES = 8;
constexpr int MAX_CANDIDATES = 16;

// A uniform number in (0, 1) from a key of four integers and an index
GWSL_HD double u01(uint64_t seed, uint64_t a, uint64_t b, uint64_t c, uint64_t i) {
    const uint64_t h = split_mix(seed ^ split_mix(a * 0x100000001B3ull
                                                   ^ split_mix(b * 0x9E3779B97F4A7C15ull ^ split_mix(c * 0xD6E8FEB86659FD93ull + i))));
    return ((double)(h >> 11) + 0.5) * 0x1.0p-53;
}

// The standard normal quantile (Wichura's AS241, relative error about 1e-16 over (0, 1))
GWSL_HD double normal_quantile(double p) {
    const double q = p - 0.5;
    if (fabs(q) <= 0.425) {
        const double r = 0.180625 - q * q;
        return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r
                        + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r
                     + 133.14166789178437745) * r + 3.387132872796366608)
               / (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r
                      + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r
                    + 42.313330701600911252) * r + 1.0);
    }
    double r = sqrt(-log(q < 0 ? p : 1.0 - p)), value;
    if (r <= 5.0) {
        r -= 1.6;
        value = (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r
                     + 1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r
                  + 4.6303378461565452959) * r + 1.42343711074968357734)
              / (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r
                     + 0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r
                   + 2.05319162663775882187) * r + 1.0);
    } else {
        r -= 5.0;
        value = (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r
                     + 0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r
                  + 5.4637849111641143699) * r + 6.6579046435011037772)
              / (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r
                     + 7.868691311456132591e-4) * r + 0.0148753612908506148525) * r + 0.13692988092273580531) * r
                   + 0.59983220655588793769) * r + 1.0);
    }
    return q < 0 ? -value : value;
}

constexpr double TINY_D = 2.2250738585072014e-308;      // the least normal double
constexpr double EPS_D = 2.220446049250313e-16;         // the double's epsilon
constexpr int CHI_SERIES = 65;                          // the terms of the series of the chi CDF below its mode

// The coefficients of the series of ln P(d / 2, x) below x = d / 2: c_n = c_{n-1} / (d / 2 + n), c_0 = 1. The GPU
// takes them from a table made on the host (chi_series), with the same divisions.
GWSL_HD void chi_series(int d, double* c) {
    c[0] = 1.0;
    for (int n = 1; n < CHI_SERIES; n++) c[n] = c[n - 1] / (d / 2.0 + n);
}

// The series in Horner's form, the highest power first
GWSL_HD double series_value(const double* c, int n, double x) {
    double value = 0.0;
    for (int i = n - 1; i >= 0; i--) value = value * x + c[i];
    return value;
}

// ln of the CDF of the chi distribution with d degrees of freedom at the radius, for d = 3 and 6 to 8: a series of 21
// terms below x = 2 (x = radius^2 / 2), the closed form of the upper tail above
GWSL_HD double chi_log_cdf_low(double radius, int d) {
    const double a = d / 2.0, x = radius * radius / 2.0;
    double c[21];
    c[0] = 1.0;
    for (int n = 1; n < 21; n++) c[n] = c[n - 1] / (a + n);
    const double lower = d * log(fmax(radius, TINY_D)) - a * log(2.0) - lgamma(a + 1) - x
                         + log(series_value(c, 21, fmin(x, 2.0)));
    double upper;
    if (d == 6 || d == 8) {
        double tail = 1 + x + x * x / 2;
        if (d == 8) tail = tail + x * x * x / 6;
        upper = exp(-x) * tail;
    } else {
        const double y = radius / sqrt(2.0), tail = d == 3 ? 1.0 : 1 + 2 * x / 3 + 4 * x * x / 15;
        upper = erfc(y) + 2 / sqrt(PI_D) * y * exp(-x) * tail;
    }
    upper = log1p(-fmin(upper, 1 - EPS_D));
    return x <= 2 ? lower : upper;
}

// The same for the other d: the series of CHI_SERIES terms (series: chi_series of d, or null to make them) below
// x = d / 2, the closed form of the upper tail above
GWSL_HD double chi_log_cdf_closed(double radius, int d, const double* series) {
    const double a = d / 2.0, x = radius * radius / 2.0;
    double c[CHI_SERIES];
    if (!series) {
        chi_series(d, c);
        series = c;
    }
    const double lower = d * log(fmax(radius, TINY_D)) - a * log(2.0) - lgamma(a + 1) - x
                         + log(series_value(series, CHI_SERIES, fmin(x, a)));
    double term = 1.0, tail = 1.0, upper;
    if (d % 2 == 0) {
        for (int k = 1; k < d / 2; k++) {
            term = term * x / k;
            tail = tail + term;
        }
        upper = exp(-x) * tail;
    } else {
        for (int j = 1; j < (d - 1) / 2; j++) {
            term = term * 2 * x / (2 * j + 1);
            tail = tail + term;
        }
        const double y = radius / sqrt(2.0);
        upper = erfc(y) + 2 / sqrt(PI_D) * y * exp(-x) * tail;
    }
    upper = log1p(-fmin(upper, 1 - EPS_D));
    return x <= a ? lower : upper;
}

GWSL_HD double chi_log_cdf(double radius, int d, const double* series) {
    if (d == 2) {
        const double x = radius * radius / 2;
        const double small = 2 * log(fmax(radius, TINY_D)) - log(2.0)
                             + log1p(-x / 2 + x * x / 6 - x * x * x / 24 + x * x * x * x / 120);
        return x < 1e-3 ? small : log(-expm1(-fmax(x, TINY_D)));
    }
    if (d == 3 || d == 6 || d == 7 || d == 8) return chi_log_cdf_low(radius, d);
    return chi_log_cdf_closed(radius, d, series);
}

// A point uniform in the unit cube (d) to a point uniform in the unit ball (gwsl.latent.cube_to_ball): the normal
// quantiles of the coordinates, scaled to the radius whose share of the ball is the chi CDF of their norm. series:
// chi_series of d, or null.
GWSL_HD void cube_to_ball(const double* u, int d, double* out, const double* series = nullptr) {
    if (d == 1) {
        out[0] = 2 * u[0] - 1;
        return;
    }
    double square = 0.0;
    for (int i = 0; i < d; i++) {
        out[i] = normal_quantile(fmin(fmax(u[i], TINY_D), 1 - EPS_D / 2));
        square += out[i] * out[i];
    }
    double scale;
    if (square > 0) {
        const double rho = sqrt(square);
        scale = exp(chi_log_cdf(rho, d, series) / d - log(rho));
    } else {
        scale = exp(-log(2.0) / 2 - lgamma(d / 2.0 + 1) / d);
    }
    for (int i = 0; i < d; i++) out[i] *= scale;
}

// An ellipsoid: the mean and the lower Cholesky factor (row-major) of a covariance
struct Ellipsoid {
    double mean[MAX_DIMENSIONS];
    double chol[MAX_DIMENSIONS * MAX_DIMENSIONS];
    double log_volume;          // ln det of the factor (-inf where not ok)
    int ok;
};

// The Cholesky factor of the covariance cov (row-major, d x d) of n points, with the diagonal raised by 1e-12 times
// its largest value; ok if there are more than min_points points and the covariance is positive definite
GWSL_HD void finish_ellipsoid(Ellipsoid& e, const double* cov, int n, int d, int min_points) {
    e.ok = 0;
    e.log_volume = -INFINITY;
    if (n <= min_points) return;
    double mx = 0.0;
    for (int a = 0; a < d; a++) mx = fmax(mx, cov[a * d + a]);
    for (int j = 0; j < d; j++) {
        double s = cov[j * d + j] + 1e-12 * mx;
        for (int k = 0; k < j; k++) s -= e.chol[j * d + k] * e.chol[j * d + k];
        if (!(s > 0.0)) return;
        e.chol[j * d + j] = sqrt(s);
        for (int i = j + 1; i < d; i++) {
            double v = cov[i * d + j];
            for (int k = 0; k < j; k++) v -= e.chol[i * d + k] * e.chol[j * d + k];
            e.chol[i * d + j] = v / e.chol[j * d + j];
        }
    }
    e.ok = 1;
    e.log_volume = 0.0;
    for (int a = 0; a < d; a++) e.log_volume += log(e.chol[a * d + a]);
}

// |L^-1 (x - mean)|^2
GWSL_HD double mahalanobis(const Ellipsoid& e, const float* x, int d) {
    double y[MAX_DIMENSIONS], r = 0.0;
    for (int i = 0; i < d; i++) {
        double a = x[i] - e.mean[i];
        for (int k = 0; k < i; k++) a -= e.chol[i * d + k] * y[k];
        y[i] = a / e.chol[i * d + i];
        r += y[i] * y[i];
    }
    return r;
}

// The number of the ellipsoids of the modes of a half (radius r) that hold x
GWSL_HD int inside_count(const Ellipsoid* modes, int n_modes, const float* x, int d, double radius) {
    int count = 0;
    for (int c = 0; c < n_modes; c++)
        if (modes[c].ok && mahalanobis(modes[c], x, d) <= radius * radius) count++;
    return count;
}

// What the moves of an iteration need about each half of the survivors
struct HalfFits {
    Ellipsoid whole;                     // the ellipsoid of all its survivors (the latent slice move)
    Ellipsoid modes[MAX_MODES];          // the ellipsoid of each mode (the independence move)
    double cdf[MAX_MODES];               // the share of each mode, cumulative (that of its volume)
};

// The shares of the modes from their volumes
GWSL_HD void mode_shares(HalfFits& h, int n_modes) {
    double top = -INFINITY, total = 0.0, run = 0.0;
    for (int c = 0; c < n_modes; c++) top = fmax(top, h.modes[c].log_volume);
    for (int c = 0; c < n_modes; c++) total += h.modes[c].ok ? exp(h.modes[c].log_volume - top) : 0.0;
    for (int c = 0; c < n_modes; c++) {
        run += h.modes[c].ok && total > 0.0 ? exp(h.modes[c].log_volume - top) / total : 0.0;
        h.cdf[c] = run;
    }
}

// Candidate j of walker k in an independence move (tick): a point uniform in the ellipsoid of a mode, taken with the
// share of its volume. Returns whether it is valid (its mode has an ellipsoid and it is inside the cube); n_inside is
// the number of the half's ellipsoids that hold it.
GWSL_HD bool independence_candidate(uint64_t seed, int tick, int it, int k, int j, const HalfFits& h, int n_modes, int d,
                                    double radius, float* out, int* n_inside) {
    double z[2 * MAX_DIMENSIONS], zz = 0.0;
    for (int a = 0; a < d; a += 2) {
        const double r = sqrt(-2.0 * log(u01(seed, 21 + tick, it, k, 32 * j + a)));
        const double angle = 2.0 * PI_D * u01(seed, 21 + tick, it, k, 32 * j + a + 1);
        z[a] = r * cos(angle);
        z[a + 1] = r * sin(angle);
    }
    for (int a = 0; a < d; a++) zz += z[a] * z[a];
    const double scale = radius * pow(u01(seed, 21 + tick, it, k, 32 * j + 30), 1.0 / d) / sqrt(zz);
    const double uc = u01(seed, 21 + tick, it, k, 32 * j + 31);
    int mode = 0;
    while (mode < n_modes - 1 && uc >= h.cdf[mode]) mode++;
    const Ellipsoid& e = h.modes[mode];
    bool ok = e.ok;
    for (int a = 0; a < d; a++) {
        double v = 0.0;
        for (int b = 0; b <= a; b++) v += e.chol[a * d + b] * z[b];
        out[a] = (float)(e.mean[a] + scale * v);
        ok = ok && out[a] > 0.0f && out[a] < 1.0f;
    }
    *n_inside = ok ? inside_count(h.modes, n_modes, out, d, radius) : 1;
    return ok;
}

// A latent slice move (tick) of walker k: a ball of random size (width sqrt(chi^2_{d+2}) in the metric of the half's
// ellipsoid) placed so that the walker is at a uniform place in it, and shrunk towards the walker: candidate j is the
// j-th point of the shrinkage, as if every candidate before it were rejected. The move of each candidate in the
// metric of the ellipsoid depends only on the walker's random numbers (slice_draw: the size at 0 .. d + 1, the
// walker's place at 16 .., the points of the shrinkage at 32 + 16 j ..), so the GPU makes the moves of an iteration
// ahead of its ticks; a candidate is then the walker's point plus its move through the Cholesky factor.
GWSL_HD int slice_draw_count(int n_candidates) { return 32 + 16 * n_candidates; }

GWSL_HD double slice_draw(uint64_t seed, int tick, int it, int k, int i) { return u01(seed, 2000 + tick, it, k, i); }

// The size of the ball, and the place of the walker in it (the size times the ball's point of the place); series:
// chi_series of d, or null (cube_to_ball)
struct SliceBall {
    double size;
    double offset[MAX_DIMENSIONS];
};

GWSL_HD SliceBall slice_ball(const double* draws, int d, double width, const double* series = nullptr) {
    SliceBall b;
    double z2 = 0.0;
    for (int a = 0; a < d + 2; a += 2) {
        const double r2 = -2.0 * log(draws[a]);
        const double angle = 2.0 * PI_D * draws[a + 1];
        z2 += a + 1 < d + 2 ? r2 : r2 * cos(angle) * cos(angle);
    }
    b.size = sqrt(z2) * width;
    double ball[MAX_DIMENSIONS];
    cube_to_ball(draws + 16, d, ball, series);
    for (int a = 0; a < d; a++) b.offset[a] = b.size * ball[a];
    return b;
}

// The move of candidate j in the metric of the ellipsoid: its point of the ball less the walker's
GWSL_HD void slice_move(const SliceBall& b, const double* draws, int j, int d, double* move,
                        const double* series = nullptr) {
    const double* anchor = draws + 16;
    double lo[MAX_DIMENSIONS], hi[MAX_DIMENSIONS], cube[MAX_DIMENSIONS], ball[MAX_DIMENSIONS];
    for (int a = 0; a < d; a++) {
        lo[a] = 0.0;
        hi[a] = 1.0;
    }
    for (int m = 0;; m++) {                     // the shrinkage after the candidates before j
        for (int a = 0; a < d; a++) cube[a] = lo[a] + draws[32 + 16 * m + a] * (hi[a] - lo[a]);
        if (m == j) break;
        for (int a = 0; a < d; a++) {
            if (cube[a] < anchor[a]) lo[a] = cube[a];
            else hi[a] = cube[a];
        }
    }
    cube_to_ball(cube, d, ball, series);
    for (int a = 0; a < d; a++) move[a] = b.size * ball[a] - b.offset[a];
}

// The candidate from the walker's point x and a move (chol: the ellipsoid's factor); valid if the ellipsoid is and the
// point is inside the cube
GWSL_HD bool slice_candidate(const double* chol, bool ellipsoid_ok, const float* x, const double* move, int d,
                             float* out) {
    bool ok = ellipsoid_ok;
    for (int a = 0; a < d; a++) {
        double v = 0.0;
        for (int b = 0; b <= a; b++) v += chol[a * d + b] * move[b];
        out[a] = (float)(x[a] + v);
        ok = ok && out[a] > 0.0f && out[a] < 1.0f;
    }
    return ok;
}

// The candidates of walker k in a latent slice move, all in turn (the CPU's form)
GWSL_HD void slice_candidates(uint64_t seed, int tick, int it, int k, int n_candidates, const Ellipsoid& e,
                              const float* x, int d, double width, float* out, bool* valid) {
    double draws[32 + 16 * MAX_CANDIDATES], move[MAX_DIMENSIONS];
    for (int i = 0; i < slice_draw_count(n_candidates); i++) draws[i] = slice_draw(seed, tick, it, k, i);
    const SliceBall b = slice_ball(draws, d, width);
    for (int j = 0; j < n_candidates; j++) {
        slice_move(b, draws, j, d, move);
        valid[j] = slice_candidate(e.chol, e.ok, x, move, d, out + (size_t)j * d);
    }
}

// The candidate of walker k in a mirror move (tick): its image across a random plane of the network, valid with the
// probability of the Jacobian of the map and if inside the cube
GWSL_HD bool mirror_candidate(uint64_t seed, int tick, int it, int k, const Chart& c, const double* moves, int n_moves,
                              const float* x, int d, float* out) {
    const int j = (int)fmin((double)(n_moves - 1), floor(u01(seed, 1000 + tick, it, k, 0) * n_moves));
    const double log_j = mirror_point(c, x, moves + 4 * j, u01(seed, 1000 + tick, it, k, 2), out);
    bool ok = log(u01(seed, 1000 + tick, it, k, 1)) < log_j;
    for (int a = 0; a < d; a++) ok = ok && out[a] > 0.0f && out[a] < 1.0f;
    return ok;
}

}  // namespace gwsl
