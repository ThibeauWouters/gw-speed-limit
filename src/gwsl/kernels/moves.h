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

// The standard normal quantile (Acklam's rational approximation, refined by one Newton step)
GWSL_HD double normal_quantile(double p) {
    const double a0 = -3.969683028665376e+01, a1 = 2.209460984245205e+02, a2 = -2.759285104469687e+02,
                 a3 = 1.383577518672690e+02, a4 = -3.066479806614716e+01, a5 = 2.506628277459239e+00;
    const double b0 = -5.447609879822406e+01, b1 = 1.615858368580409e+02, b2 = -1.556989798598866e+02,
                 b3 = 6.680131188771972e+01, b4 = -1.328068155288572e+01;
    const double c0 = -7.784894002430293e-03, c1 = -3.223964580411365e-01, c2 = -2.400758277161838e+00,
                 c3 = -2.549732539343734e+00, c4 = 4.374664141464968e+00, c5 = 2.938163982698783e+00;
    const double d0 = 7.784695709041462e-03, d1 = 3.224671290700398e-01, d2 = 2.445134137142996e+00,
                 d3 = 3.754408661907416e+00;
    double x;
    if (p < 0.02425 || p > 1.0 - 0.02425) {
        const double q = sqrt(-2.0 * log(p < 0.5 ? p : 1.0 - p));
        x = (((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5) / ((((d0 * q + d1) * q + d2) * q + d3) * q + 1.0);
        if (p > 0.5) x = -x;
    } else {
        const double q = p - 0.5, r = q * q;
        x = (((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5) * q
          / (((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + 1.0);
    }
    const double e = 0.5 * erfc(-x / sqrt(2.0)) - p;
    return x - e * sqrt(2.0 * PI_D) * exp(0.5 * x * x);
}

// The regularised lower incomplete gamma function P(a, x): the series, or the continued fraction for x > a + 1
GWSL_HD double gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    const double lg = lgamma(a);
    if (x < a + 1.0) {
        double term = 1.0 / a, sum = term;
        for (int n = 1; n < 500 && term > 1e-16 * sum; n++) {
            term *= x / (a + n);
            sum += term;
        }
        return sum * exp(-x + a * log(x) - lg);
    }
    double b = x + 1.0 - a, c = 1e300, d = 1.0 / b, h = d;
    for (int i = 1; i < 500; i++) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (fabs(d) < 1e-300) d = 1e-300;
        c = b + an / c;
        if (fabs(c) < 1e-300) c = 1e-300;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (fabs(del - 1.0) < 1e-16) break;
    }
    return 1.0 - exp(-x + a * log(x) - lg) * h;
}

// A point uniform in the unit cube (d) to a point uniform in the unit ball (gwsl.latent.cube_to_ball)
GWSL_HD void cube_to_ball(const double* u, int d, double* out) {
    double rho2 = 0.0;
    for (int i = 0; i < d; i++) {
        out[i] = normal_quantile(fmin(fmax(u[i], 1e-300), 1.0 - 1e-16));
        rho2 += out[i] * out[i];
    }
    const double rho = sqrt(rho2);
    const double scale = rho > 0.0 ? pow(gamma_p(0.5 * d, 0.5 * rho2), 1.0 / d) / rho : 0.0;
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

// The size of the ball, and the place of the walker in it (the size times the ball's point of the place)
struct SliceBall {
    double size;
    double offset[MAX_DIMENSIONS];
};

GWSL_HD SliceBall slice_ball(const double* draws, int d, double width) {
    SliceBall b;
    double z2 = 0.0;
    for (int a = 0; a < d + 2; a += 2) {
        const double r2 = -2.0 * log(draws[a]);
        const double angle = 2.0 * PI_D * draws[a + 1];
        z2 += a + 1 < d + 2 ? r2 : r2 * cos(angle) * cos(angle);
    }
    b.size = sqrt(z2) * width;
    double ball[MAX_DIMENSIONS];
    cube_to_ball(draws + 16, d, ball);
    for (int a = 0; a < d; a++) b.offset[a] = b.size * ball[a];
    return b;
}

// The move of candidate j in the metric of the ellipsoid: its point of the ball less the walker's
GWSL_HD void slice_move(const SliceBall& b, const double* draws, int j, int d, double* move) {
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
    cube_to_ball(cube, d, ball);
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
