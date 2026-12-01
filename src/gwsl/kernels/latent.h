// The nested sampler of gwsl.latent (latent slice, ellipsoid and mirror moves, with adaptive blocks), as a loop on
// the host that evaluates the densities of the candidates of each move in parallel (the CPU, cpu.cc). The moves are
// those of gwsl.latent; the random numbers are counter-based, keyed by the seed, the iteration, the move and the
// walker, so that a run does not depend on how the work is spread over threads. A latent slice move evaluates a
// walker's candidates in turn and stops at the first above the constraint, which takes the same point as evaluating
// them all.
#pragma once

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "stage.h"

namespace gwsl {

inline uint64_t mix64(uint64_t z) { return split_mix(z); }

// A uniform number in (0, 1) from a key of four integers and an index
inline double u01(uint64_t seed, uint64_t a, uint64_t b, uint64_t c, uint64_t i) {
    const uint64_t h = mix64(seed ^ mix64(a * 0x100000001B3ull ^ mix64(b * 0x9E3779B97F4A7C15ull ^ mix64(c * 0xD6E8FEB86659FD93ull + i))));
    return ((double)(h >> 11) + 0.5) * 0x1.0p-53;
}

// The standard normal quantile (Acklam's rational approximation, refined by one Newton step)
inline double normal_quantile(double p) {
    static const double a[6] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[5] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[4] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                3.754408661907416e+00};
    double q, x;
    if (p < 0.02425) {
        q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p > 1.0 - 0.02425) {
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else {
        q = p - 0.5;
        const double r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
          / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }
    const double e = 0.5 * std::erfc(-x / std::sqrt(2.0)) - p;
    return x - e * std::sqrt(2.0 * M_PI) * std::exp(0.5 * x * x);
}

// The regularised lower incomplete gamma function P(a, x) (series, or continued fraction for x > a + 1)
inline double gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    const double lg = std::lgamma(a);
    if (x < a + 1.0) {
        double term = 1.0 / a, sum = term;
        for (int n = 1; n < 500 && term > 1e-16 * sum; n++) {
            term *= x / (a + n);
            sum += term;
        }
        return sum * std::exp(-x + a * std::log(x) - lg);
    }
    double b = x + 1.0 - a, c = 1e300, d = 1.0 / b, h = d;
    for (int i = 1; i < 500; i++) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-300) d = 1e-300;
        c = b + an / c;
        if (std::fabs(c) < 1e-300) c = 1e-300;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-16) break;
    }
    return 1.0 - std::exp(-x + a * std::log(x) - lg) * h;
}

// A point uniform in the unit cube (d) to a point uniform in the unit ball (as gwsl.latent.cube_to_ball)
inline void cube_to_ball(const double* u, int d, double* out) {
    double rho2 = 0.0;
    for (int i = 0; i < d; i++) {
        out[i] = normal_quantile(std::min(std::max(u[i], 1e-300), 1.0 - 1e-16));
        rho2 += out[i] * out[i];
    }
    const double rho = std::sqrt(rho2);
    const double scale = rho > 0.0 ? std::pow(gamma_p(0.5 * d, 0.5 * rho2), 1.0 / d) / rho : 0.0;
    for (int i = 0; i < d; i++) out[i] *= scale;
}

// An ellipsoid: mean and lower Cholesky factor of a covariance, row-major
struct Ellipsoid {
    std::vector<double> mean, chol;
    bool ok = false;
    double log_volume = -INFINITY;
};

// The ellipsoid of the points x (more than min_points of them), with the covariance's diagonal raised by 1e-12 times
// its largest value
inline Ellipsoid fit_ellipsoid(const std::vector<const float*>& x, int d, int min_points) {
    Ellipsoid e;
    e.mean.assign(d, 0.0);
    e.chol.assign((size_t)d * d, 0.0);
    const int n = (int)x.size();
    if (n <= min_points) return e;
    for (const float* p : x)
        for (int a = 0; a < d; a++) e.mean[a] += p[a];
    for (int a = 0; a < d; a++) e.mean[a] /= n;
    std::vector<double> cov((size_t)d * d, 0.0);
    for (const float* p : x)
        for (int a = 0; a < d; a++)
            for (int b = 0; b <= a; b++) cov[a * d + b] += (p[a] - e.mean[a]) * (p[b] - e.mean[b]);
    double mx = 0.0;
    for (int a = 0; a < d; a++) mx = std::max(mx, cov[a * d + a] / (n - 1));
    for (int j = 0; j < d; j++) {
        double s = cov[j * d + j] / (n - 1) + 1e-12 * mx;
        for (int k = 0; k < j; k++) s -= e.chol[j * d + k] * e.chol[j * d + k];
        if (!(s > 0.0)) return e;
        e.chol[j * d + j] = std::sqrt(s);
        for (int i = j + 1; i < d; i++) {
            double v = cov[i * d + j] / (n - 1);
            for (int k = 0; k < j; k++) v -= e.chol[i * d + k] * e.chol[j * d + k];
            e.chol[i * d + j] = v / e.chol[j * d + j];
        }
    }
    e.ok = true;
    e.log_volume = 0.0;
    for (int a = 0; a < d; a++) e.log_volume += std::log(e.chol[a * d + a]);
    return e;
}

// |L^-1 (x - mean)|^2
inline double mahalanobis(const Ellipsoid& e, const float* x, int d) {
    double y[MAX_DIMENSIONS * 2], r = 0.0;
    for (int i = 0; i < d; i++) {
        double a = x[i] - e.mean[i];
        for (int k = 0; k < i; k++) a -= e.chol[i * d + k] * y[k];
        y[i] = a / e.chol[i * d + i];
        r += y[i] * y[i];
    }
    return r;
}

struct LatentSettings {
    int n_live, n_delete, n_candidates, n_modes, max_iter;
    std::string head, block;
    int n_blocks;
    double width, rscale, dlogz;
    uint32_t mode_mask;                 // the coordinates in which the modes are found (bits)
    bool adapt;
    double initial_blocks, min_blocks, target, smooth, factor;
};

// One stage of the sampler. density(points, K, S, valid, out, n, lstar, lazy) evaluates the first n of the S
// candidates of each of the K walkers (row-major, -inf where not valid), in parallel over the walkers; with lazy, in
// turn up to the first above lstar (the others are not valid). mirrors: rows of (normal, shift), empty for none. Returns the number of iterations; the dead points and the final live set as
// de_stage.
template <class Density>
int latent_stage(const LatentSettings& s, const Chart& chart, const std::vector<double>& mirrors, int d, uint64_t seed,
                 double log_x, const float* u0, const float* l0, float* dead_u, float* dead_l, float* live_u,
                 float* live_l, Density density) {
    const int N = s.n_live, K = s.n_delete, M = N - K, S = s.n_candidates, n_mirrors = (int)mirrors.size() / 4;
    const double radius = s.rscale * std::sqrt(d + 2.0);
    std::vector<float> u(u0, u0 + (size_t)N * d), l(l0, l0 + N), su((size_t)N * d), sl(N);
    std::vector<int> order(N), half(M), start(K);
    std::vector<float> x((size_t)K * d), lx(K), cand((size_t)K * S * d), lc((size_t)K * S);
    std::vector<char> valid((size_t)K * S);
    double log_z = -INFINITY, budget = s.adapt ? s.initial_blocks : s.n_blocks, smooth = NAN;
    std::string head = s.head, block = s.block;            // no mirror moves where there are no mirror planes
    if (n_mirrors == 0) {
        head.erase(std::remove(head.begin(), head.end(), 'M'), head.end());
        block.erase(std::remove(block.begin(), block.end(), 'M'), block.end());
    }
    int it = 0;
    while (true) {
        for (int i = 0; i < N; i++) {
            if (l[i] != l[i]) l[i] = -INFINITY;
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return l[a] < l[b]; });
        for (int r = 0; r < N; r++) {
            std::memcpy(&su[(size_t)r * d], &u[(size_t)order[r] * d], sizeof(float) * d);
            sl[r] = l[order[r]];
        }
        double mx = sl[N - 1], sum = 0.0;
        for (int i = 0; i < N; i++) sum += std::exp((double)sl[i] - mx);
        const double live = mx + std::log(sum) - std::log((double)N) + log_x;
        if (it >= s.max_iter || !(log_add_exp(log_z, live) - log_z > s.dlogz)) break;
        std::memcpy(dead_u + (size_t)it * K * d, su.data(), sizeof(float) * (size_t)K * d);
        std::memcpy(dead_l + (size_t)it * K, sl.data(), sizeof(float) * K);
        double cumulative = 0.0;
        for (int j = 0; j < K; j++) {
            const double dlx = -1.0 / (double)(N - j);
            log_z = log_add_exp(log_z, (double)sl[j] + log_x + cumulative + std::log(-std::expm1(dlx)));
            cumulative += dlx;
        }
        log_x += cumulative;
        const float lstar = sl[K - 1];
        const float* surv = su.data() + (size_t)K * d;
        // the halves, and what is fitted to each: one ellipsoid, and one for each mode
        std::vector<const float*> members[2];
        for (int j = 0; j < M; j++) {
            half[j] = u01(seed, 11, it, j, 0) < 0.5 ? 0 : 1;
            members[half[j]].push_back(surv + (size_t)j * d);
        }
        Ellipsoid whole[2];
        std::vector<Ellipsoid> modes[2];
        std::vector<double> mode_cdf[2];
        for (int h = 0; h < 2; h++) {
            whole[h] = fit_ellipsoid(members[h], d, d + 1);
            const int n = (int)members[h].size(), m = s.n_modes;
            std::vector<double> centres((size_t)m * d);
            auto masked = [&](const float* p, int a) { return ((s.mode_mask >> a) & 1u) ? (double)p[a] : 0.0; };
            for (int c = 0; c < m; c++) {
                const float* p = members[h][std::min(n - 1, (int)(u01(seed, 14, it, h, c) * n))];
                for (int a = 0; a < d; a++) centres[c * d + a] = masked(p, a);
            }
            std::vector<int> label(n);
            for (int round = 0; round < 8; round++) {
                for (int i = 0; i < n; i++) {
                    double best = INFINITY;
                    for (int c = 0; c < m; c++) {
                        double q = 0.0;
                        for (int a = 0; a < d; a++) {
                            const double e = masked(members[h][i], a) - centres[c * d + a];
                            q += e * e;
                        }
                        if (q < best) {
                            best = q;
                            label[i] = c;
                        }
                    }
                }
                std::vector<double> next((size_t)m * d, 0.0);
                std::vector<int> count(m, 0);
                for (int i = 0; i < n; i++) {
                    count[label[i]]++;
                    for (int a = 0; a < d; a++) next[label[i] * d + a] += masked(members[h][i], a);
                }
                for (int c = 0; c < m; c++)
                    if (count[c] > 0)
                        for (int a = 0; a < d; a++) centres[c * d + a] = next[c * d + a] / count[c];
            }
            modes[h].resize(m);
            for (int c = 0; c < m; c++) {
                std::vector<const float*> pts;
                for (int i = 0; i < n; i++)
                    if (label[i] == c) pts.push_back(members[h][i]);
                modes[h][c] = fit_ellipsoid(pts, d, 2 * d);
            }
            double top = -INFINITY, total = 0.0, run = 0.0;
            for (const Ellipsoid& e : modes[h]) top = std::max(top, e.log_volume);
            for (const Ellipsoid& e : modes[h]) total += e.ok ? std::exp(e.log_volume - top) : 0.0;
            mode_cdf[h].resize(m);
            for (int c = 0; c < m; c++) {
                run += modes[h][c].ok && total > 0.0 ? std::exp(modes[h][c].log_volume - top) / total : 0.0;
                mode_cdf[h][c] = run;
            }
        }
        auto inside_count = [&](int h, const float* p) {
            int count = 0;
            for (const Ellipsoid& e : modes[h])
                if (e.ok && mahalanobis(e, p, d) <= radius * radius) count++;
            return count;
        };
        // the walkers
        std::vector<int> other(K);
        for (int k = 0; k < K; k++) {
            start[k] = std::min(M - 1, (int)(u01(seed, 12, it, k, 0) * M));
            other[k] = 1 - half[start[k]];
            std::memcpy(&x[(size_t)k * d], surv + (size_t)start[k] * d, sizeof(float) * d);
            lx[k] = sl[K + start[k]];
        }
        const std::vector<float> x_start = x;
        // the moves of the iteration: the head, then the blocks (as many as the budget with adaptive blocks)
        const int n_blocks = s.adapt ? std::min(s.n_blocks, std::max((int)s.min_blocks, (int)std::ceil(budget - 1e-6))) : s.n_blocks;
        std::string schedule = head;
        for (int b = 0; b < n_blocks; b++) schedule += block;
        for (int tick = 0; tick < (int)schedule.size(); tick++) {
            const char kind = schedule[tick];
            if (kind == 'M') {
                for (int k = 0; k < K; k++) {
                    const int j = std::min(n_mirrors - 1, (int)(u01(seed, 1000 + tick, it, k, 0) * n_mirrors));
                    const double log_j = mirror_point(chart, &x[(size_t)k * d], &mirrors[4 * j], u01(seed, 1000 + tick, it, k, 2), &cand[(size_t)k * S * d]);
                    bool ok = std::log(u01(seed, 1000 + tick, it, k, 1)) < log_j;
                    for (int a = 0; a < d; a++) ok = ok && cand[(size_t)k * S * d + a] > 0.0f && cand[(size_t)k * S * d + a] < 1.0f;
                    valid[(size_t)k * S] = ok;
                }
                density(cand.data(), K, S, valid.data(), lc.data(), 1, lstar, false);
                for (int k = 0; k < K; k++)
                    if (valid[(size_t)k * S] && lc[(size_t)k * S] > lstar) {
                        std::memcpy(&x[(size_t)k * d], &cand[(size_t)k * S * d], sizeof(float) * d);
                        lx[k] = lc[(size_t)k * S];
                    }
            } else if (kind == 'I') {
                std::vector<int> n_cand((size_t)K * S);
#pragma omp parallel for schedule(static)
                for (int k = 0; k < K; k++) {
                    const int h = other[k];
                    for (int j = 0; j < S; j++) {
                        double z[2 * MAX_DIMENSIONS], zz = 0.0;
                        for (int a = 0; a < d; a += 2) {
                            const double r = std::sqrt(-2.0 * std::log(u01(seed, 21 + tick, it, k, 32 * j + a)));
                            const double ang = 2.0 * M_PI * u01(seed, 21 + tick, it, k, 32 * j + a + 1);
                            z[a] = r * std::cos(ang);
                            z[a + 1] = r * std::sin(ang);
                        }
                        for (int a = 0; a < d; a++) zz += z[a] * z[a];
                        const double rad = radius * std::pow(u01(seed, 21 + tick, it, k, 32 * j + 30), 1.0 / d) / std::sqrt(zz);
                        const double uc = u01(seed, 21 + tick, it, k, 32 * j + 31);
                        int md = 0;
                        while (md < s.n_modes - 1 && uc >= mode_cdf[h][md]) md++;
                        const Ellipsoid& e = modes[h][md];
                        float* c = &cand[((size_t)k * S + j) * d];
                        bool ok = e.ok;
                        for (int a = 0; a < d; a++) {
                            double v = 0.0;
                            for (int b = 0; b <= a; b++) v += e.chol[a * d + b] * z[b];
                            c[a] = (float)(e.mean[a] + rad * v);
                            ok = ok && c[a] > 0.0f && c[a] < 1.0f;
                        }
                        valid[(size_t)k * S + j] = ok;
                        n_cand[(size_t)k * S + j] = ok ? inside_count(h, c) : 1;
                    }
                }
                density(cand.data(), K, S, valid.data(), lc.data(), S, lstar, false);
                for (int k = 0; k < K; k++) {
                    int current = inside_count(other[k], &x[(size_t)k * d]);
                    for (int j = 0; j < S; j++) {
                        const size_t i = (size_t)k * S + j;
                        const int nj = n_cand[i];
                        if (current > 0 && valid[i] && lc[i] > lstar
                            && (nj <= current || u01(seed, 3000 + tick, it, k, j) * nj < current)) {
                            std::memcpy(&x[(size_t)k * d], &cand[i * d], sizeof(float) * d);
                            lx[k] = lc[i];
                            current = nj;
                        }
                    }
                }
            } else {  // 'G': the latent slice move
#pragma omp parallel for schedule(static)
                for (int k = 0; k < K; k++) {
                    const Ellipsoid& e = whole[other[k]];
                    const uint64_t key = 2000 + tick;
                    double z2 = 0.0;                      // chi^2 with d + 2 degrees of freedom, from pairs of normals
                    for (int a = 0; a < d + 2; a += 2) {
                        const double r2 = -2.0 * std::log(u01(seed, key, it, k, a));
                        const double ang = 2.0 * M_PI * u01(seed, key, it, k, a + 1);
                        z2 += a + 1 < d + 2 ? r2 : r2 * std::cos(ang) * std::cos(ang);
                    }
                    const double size = std::sqrt(z2) * s.width;
                    double anchor[2 * MAX_DIMENSIONS], ball[2 * MAX_DIMENSIONS], lo[2 * MAX_DIMENSIONS], hi[2 * MAX_DIMENSIONS];
                    double offset[2 * MAX_DIMENSIONS], cube[2 * MAX_DIMENSIONS];
                    for (int a = 0; a < d; a++) {
                        anchor[a] = u01(seed, key, it, k, 16 + a);
                        lo[a] = 0.0;
                        hi[a] = 1.0;
                    }
                    cube_to_ball(anchor, d, ball);
                    for (int a = 0; a < d; a++) offset[a] = size * ball[a];
                    for (int j = 0; j < S; j++) {
                        for (int a = 0; a < d; a++) cube[a] = lo[a] + u01(seed, key, it, k, 32 + 16 * j + a) * (hi[a] - lo[a]);
                        cube_to_ball(cube, d, ball);
                        float* c = &cand[((size_t)k * S + j) * d];
                        bool ok = e.ok;
                        for (int a = 0; a < d; a++) {
                            double v = 0.0;
                            for (int b = 0; b <= a; b++) v += e.chol[a * d + b] * (size * ball[b] - offset[b]);
                            c[a] = (float)(x[(size_t)k * d + a] + v);
                            ok = ok && c[a] > 0.0f && c[a] < 1.0f;
                        }
                        valid[(size_t)k * S + j] = ok;
                        for (int a = 0; a < d; a++) {             // the shrinkage, as if this candidate is rejected
                            if (cube[a] < anchor[a]) lo[a] = cube[a];
                            else hi[a] = cube[a];
                        }
                    }
                }
                density(cand.data(), K, S, valid.data(), lc.data(), S, lstar, true);   // in turn, to the first above L*
                for (int k = 0; k < K; k++)
                    for (int j = 0; j < S; j++) {
                        const size_t i = (size_t)k * S + j;
                        if (valid[i] && lc[i] > lstar) {
                            std::memcpy(&x[(size_t)k * d], &cand[i * d], sizeof(float) * d);
                            lx[k] = lc[i];
                            break;
                        }
                    }
            }
        }
        // the adaptive blocks: the median jump of the walkers over the geometric mean nearest-neighbour distance
        if (s.adapt) {
            const Ellipsoid& e = whole[0].ok ? whole[0] : whole[1];
            if (e.ok) {
                auto white = [&](const float* p, const float* q, double* y) {
                    for (int i = 0; i < d; i++) {
                        double a = (double)p[i] - (q ? (double)q[i] : 0.0);
                        for (int k2 = 0; k2 < i; k2++) a -= e.chol[i * d + k2] * y[k2];
                        y[i] = a / e.chol[i * d + i];
                    }
                };
                std::vector<double> w((size_t)N * d);
                for (int i = 0; i < N; i++) white(&su[(size_t)i * d], nullptr, &w[(size_t)i * d]);
                double log_nn = 0.0;
                int n_nn = 0;
#pragma omp parallel for reduction(+ : log_nn, n_nn) schedule(static)
                for (int i = 0; i < N; i++) {
                    double best = INFINITY;
                    for (int j = 0; j < N; j++) {
                        if (j == i) continue;
                        double r2 = 0.0;
                        for (int a = 0; a < d; a++) {
                            const double q = w[(size_t)i * d + a] - w[(size_t)j * d + a];
                            r2 += q * q;
                        }
                        if (r2 > 0.0 && r2 < best) best = r2;
                    }
                    if (std::isfinite(best)) {
                        log_nn += 0.5 * std::log(best);
                        n_nn++;
                    }
                }
                std::vector<double> jumps(K);
                double y[2 * MAX_DIMENSIONS];
                for (int k = 0; k < K; k++) {
                    white(&x[(size_t)k * d], &x_start[(size_t)k * d], y);
                    double r2 = 0.0;
                    for (int a = 0; a < d; a++) r2 += y[a] * y[a];
                    jumps[k] = std::sqrt(r2);
                }
                std::nth_element(jumps.begin(), jumps.begin() + K / 2, jumps.end());
                const double ratio = std::log(std::max(jumps[K / 2] / std::exp(log_nn / std::max(n_nn, 1)), 1e-6) / s.target);
                smooth = std::isnan(smooth) ? ratio : (1.0 - s.smooth) * smooth + s.smooth * ratio;
                budget = smooth > 0.0 ? budget / s.factor : budget * s.factor;
                budget = std::min(std::max(budget, s.min_blocks), (double)s.n_blocks);
            }
        }
        // the new live set
        std::memcpy(u.data(), x.data(), sizeof(float) * (size_t)K * d);
        std::memcpy(l.data(), lx.data(), sizeof(float) * K);
        std::memcpy(u.data() + (size_t)K * d, surv, sizeof(float) * (size_t)M * d);
        std::memcpy(l.data() + K, sl.data() + K, sizeof(float) * M);
        it++;
    }
    std::memcpy(live_u, su.data(), sizeof(float) * (size_t)N * d);
    std::memcpy(live_l, sl.data(), sizeof(float) * N);
    return it;
}

}  // namespace gwsl
