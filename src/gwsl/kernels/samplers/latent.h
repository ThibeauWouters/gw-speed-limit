// The nested sampler of gwsl.latent (latent slice, ellipsoid and mirror moves, with adaptive blocks), as a loop on
// the host: the bookkeeping of an iteration, the fits to the halves of the survivors and the adaptive budget, with the
// candidates of each move made by the functions of moves.h and their densities evaluated in parallel over the walkers
// (cpu.cc). The GPU runs the same loop on the device (latent_gpu.cuh). The random numbers are counter-based, keyed by
// the seed, the iteration, the move and the walker, so that a run does not depend on how the work is spread.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "samplers/moves.h"
#include "samplers/stage.h"

namespace gwsl {

struct LatentSettings {
    int n_live, n_delete, n_candidates, n_modes, max_iter;
    std::string head, block;
    int n_blocks;
    double width, rscale, dlogz;
    uint32_t mode_mask;                 // the coordinates in which the modes are found (bits)
    bool adapt;
    double initial_blocks, min_blocks, target, smooth, factor;
};

// The ellipsoid of the points p (row pointers)
inline Ellipsoid fit_points(const std::vector<const float*>& p, int d, int min_points) {
    Ellipsoid e;
    const int n = (int)p.size();
    double cov[MAX_DIMENSIONS * MAX_DIMENSIONS] = {0};
    for (int a = 0; a < d; a++) e.mean[a] = 0.0;
    for (const float* x : p)
        for (int a = 0; a < d; a++) e.mean[a] += x[a];
    for (int a = 0; a < d; a++) e.mean[a] /= std::max(n, 1);
    for (const float* x : p)
        for (int a = 0; a < d; a++)
            for (int b = 0; b <= a; b++) cov[a * d + b] += (x[a] - e.mean[a]) * (x[b] - e.mean[b]);
    for (int a = 0; a < d; a++)
        for (int b = 0; b <= a; b++) cov[b * d + a] = cov[a * d + b] /= std::max(n - 1, 1);
    finish_ellipsoid(e, cov, n, d, min_points);
    return e;
}

// The fits to one half of the survivors: its ellipsoid, and k-means (8 rounds, in the coordinates of mask, from
// n_modes of its points at random) with an ellipsoid for each mode of more than 2 d points
inline HalfFits fit_half(const std::vector<const float*>& p, int d, int n_modes, uint32_t mask, uint64_t seed, int it,
                         int h) {
    HalfFits out;
    out.whole = fit_points(p, d, d + 1);
    const int n = (int)p.size();
    auto masked = [&](const float* x, int a) { return ((mask >> a) & 1u) ? (double)x[a] : 0.0; };
    std::vector<double> centres((size_t)n_modes * d);
    for (int c = 0; c < n_modes; c++) {
        const float* x = p[std::min(n - 1, (int)(u01(seed, 14, it, h, c) * n))];
        for (int a = 0; a < d; a++) centres[c * d + a] = masked(x, a);
    }
    std::vector<int> label(n);
    for (int round = 0; round < 8; round++) {
        for (int i = 0; i < n; i++) {
            double best = INFINITY;
            for (int c = 0; c < n_modes; c++) {
                double q = 0.0;
                for (int a = 0; a < d; a++) {
                    const double e = masked(p[i], a) - centres[c * d + a];
                    q += e * e;
                }
                if (q < best) {
                    best = q;
                    label[i] = c;
                }
            }
        }
        std::vector<double> next((size_t)n_modes * d, 0.0);
        std::vector<int> count(n_modes, 0);
        for (int i = 0; i < n; i++) {
            count[label[i]]++;
            for (int a = 0; a < d; a++) next[label[i] * d + a] += masked(p[i], a);
        }
        for (int c = 0; c < n_modes; c++)
            if (count[c] > 0)
                for (int a = 0; a < d; a++) centres[c * d + a] = next[c * d + a] / count[c];
    }
    for (int c = 0; c < n_modes; c++) {
        std::vector<const float*> members;
        for (int i = 0; i < n; i++)
            if (label[i] == c) members.push_back(p[i]);
        out.modes[c] = fit_points(members, d, 2 * d);
    }
    mode_shares(out, n_modes);
    return out;
}

// The median over the walkers of their jump (start to end of the iteration's moves) in the metric of e, over the
// geometric mean of the distance of each live point to its nearest neighbour in that metric
inline double relative_jump(const Ellipsoid& e, const float* live, int N, const float* start, const float* end, int K,
                            int d) {
    auto white = [&](const float* p, const float* q, double* y) {
        for (int i = 0; i < d; i++) {
            double a = (double)p[i] - (q ? (double)q[i] : 0.0);
            for (int k = 0; k < i; k++) a -= e.chol[i * d + k] * y[k];
            y[i] = a / e.chol[i * d + i];
        }
    };
    std::vector<double> w((size_t)N * d);
    for (int i = 0; i < N; i++) white(live + (size_t)i * d, nullptr, &w[(size_t)i * d]);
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
    double y[MAX_DIMENSIONS];
    for (int k = 0; k < K; k++) {
        white(end + (size_t)k * d, start + (size_t)k * d, y);
        double r2 = 0.0;
        for (int a = 0; a < d; a++) r2 += y[a] * y[a];
        jumps[k] = std::sqrt(r2);
    }
    std::nth_element(jumps.begin(), jumps.begin() + K / 2, jumps.end());
    return jumps[K / 2] / std::exp(log_nn / std::max(n_nn, 1));
}

// The moves of the walkers on the CPU: the candidates of a move for all walkers, their densities by density(points,
// K, S, valid, out, n, lstar, lazy) (the first n of the S candidates of each walker, -inf where not valid; with lazy, a
// walker's candidates in turn up to the first above lstar), and the walkers' choice
template <class Density>
struct CpuMover {
    const LatentSettings& s;
    const Chart& chart;
    const std::vector<double>& mirrors;
    int d;
    uint64_t seed;
    Density density;
    const HalfFits* fits = nullptr;
    const int* other = nullptr;
    std::vector<float> x, lx, cand, lc;
    std::vector<char> valid;
    std::vector<int> n_inside, inside;

    CpuMover(const LatentSettings& s_, const Chart& c, const std::vector<double>& m, int d_, uint64_t seed_, Density f)
        : s(s_), chart(c), mirrors(m), d(d_), seed(seed_), density(f) {
        const int K = s.n_delete, S = s.n_candidates;
        x.resize((size_t)K * d);
        lx.resize(K);
        cand.resize((size_t)K * S * d);
        lc.resize((size_t)K * S);
        valid.resize((size_t)K * S);
        n_inside.resize((size_t)K * S);
        inside.resize(K);
    }

    void start(const HalfFits* f, const int* o, const float* x0, const float* l0) {
        fits = f;
        other = o;
        std::memcpy(x.data(), x0, sizeof(float) * x.size());
        std::memcpy(lx.data(), l0, sizeof(float) * lx.size());
    }

    void move(char kind, int tick, int it, float lstar) {
        const int K = s.n_delete, S = s.n_candidates, n_mirrors = (int)mirrors.size() / 4;
        const double radius = s.rscale * std::sqrt(d + 2.0);
        if (kind == 'M') {
            for (int k = 0; k < K; k++)
                valid[(size_t)k * S] = mirror_candidate(seed, tick, it, k, chart, mirrors.data(), n_mirrors,
                                                        &x[(size_t)k * d], d, &cand[(size_t)k * S * d]);
            density(cand.data(), K, S, valid.data(), lc.data(), 1, lstar, false);
            for (int k = 0; k < K; k++)
                if (valid[(size_t)k * S] && lc[(size_t)k * S] > lstar) take(k, (size_t)k * S);
        } else if (kind == 'I') {
            // a walker outside every ellipsoid takes no candidate (below), so its candidates are not evaluated
#pragma omp parallel for schedule(static)
            for (int k = 0; k < K; k++) {
                inside[k] = inside_count(fits[other[k]].modes, s.n_modes, &x[(size_t)k * d], d, radius);
                for (int j = 0; j < S; j++)
                    valid[(size_t)k * S + j] = independence_candidate(seed, tick, it, k, j, fits[other[k]], s.n_modes, d,
                                                                      radius, &cand[((size_t)k * S + j) * d],
                                                                      &n_inside[(size_t)k * S + j])
                                               && inside[k] > 0;
            }
            density(cand.data(), K, S, valid.data(), lc.data(), S, lstar, false);
            for (int k = 0; k < K; k++) {
                // Metropolis in turn: the proposal's density is that of the number of ellipsoids that hold a point
                int current = inside[k];
                for (int j = 0; j < S; j++) {
                    const size_t i = (size_t)k * S + j;
                    const int nj = n_inside[i];
                    if (current > 0 && valid[i] && lc[i] > lstar
                        && (nj <= current || u01(seed, 3000 + tick, it, k, j) * nj < current)) {
                        take(k, i);
                        current = nj;
                    }
                }
            }
        } else {  // 'G': the latent slice move
#pragma omp parallel for schedule(static)
            for (int k = 0; k < K; k++) {
                bool ok[MAX_CANDIDATES];
                slice_candidates(seed, tick, it, k, S, fits[other[k]].whole, &x[(size_t)k * d], d, s.width,
                                 &cand[(size_t)k * S * d], ok);
                for (int j = 0; j < S; j++) valid[(size_t)k * S + j] = ok[j];
            }
            density(cand.data(), K, S, valid.data(), lc.data(), S, lstar, true);
            for (int k = 0; k < K; k++)
                for (int j = 0; j < S; j++) {
                    const size_t i = (size_t)k * S + j;
                    if (valid[i] && lc[i] > lstar) {
                        take(k, i);
                        break;
                    }
                }
        }
    }

    void take(int k, size_t i) {
        std::memcpy(&x[(size_t)k * d], &cand[i * d], sizeof(float) * d);
        lx[k] = lc[i];
    }

    void finish(float* x_out, float* l_out) {
        std::memcpy(x_out, x.data(), sizeof(float) * x.size());
        std::memcpy(l_out, lx.data(), sizeof(float) * lx.size());
    }
};

// One stage of the sampler: the bookkeeping of each iteration, the fits to the halves of the survivors and the
// adaptive budget here, the moves by the mover (CpuMover, or the GPU's). Returns the number of iterations; the dead
// points and the final live set as de_stage.
template <class Mover>
int latent_stage(const LatentSettings& s, int n_mirrors, int d, uint64_t seed, double log_x, const float* u0,
                 const float* l0, float* dead_u, float* dead_l, float* live_u, float* live_l, Mover& mover) {
    const int N = s.n_live, K = s.n_delete, M = N - K;
    std::vector<float> u(u0, u0 + (size_t)N * d), l(l0, l0 + N), su((size_t)N * d), sl(N);
    std::vector<int> order(N), half(M), other(K);
    std::vector<float> x((size_t)K * d), lx(K), x_start((size_t)K * d), l_start(K);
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
        // the halves of the survivors, and the fits to each
        std::vector<const float*> members[2];
        for (int j = 0; j < M; j++) {
            half[j] = u01(seed, 11, it, j, 0) < 0.5 ? 0 : 1;
            members[half[j]].push_back(surv + (size_t)j * d);
        }
        HalfFits fits[2];
        for (int h = 0; h < 2; h++) fits[h] = fit_half(members[h], d, s.n_modes, s.mode_mask, seed, it, h);
        // the walkers: each starts at a random survivor and uses the fits to the other half
        for (int k = 0; k < K; k++) {
            const int start = std::min(M - 1, (int)(u01(seed, 12, it, k, 0) * M));
            other[k] = 1 - half[start];
            std::memcpy(&x_start[(size_t)k * d], surv + (size_t)start * d, sizeof(float) * d);
            l_start[k] = sl[K + start];
        }
        // the moves of the iteration: the head, then the blocks (as many as the budget with adaptive blocks)
        const int n_blocks = s.adapt ? std::min(s.n_blocks, std::max((int)s.min_blocks, (int)std::ceil(budget - 1e-6))) : s.n_blocks;
        std::string schedule = head;
        for (int b = 0; b < n_blocks; b++) schedule += block;
        mover.start(fits, other.data(), x_start.data(), l_start.data());
        for (int tick = 0; tick < (int)schedule.size(); tick++) mover.move(schedule[tick], tick, it, lstar);
        mover.finish(x.data(), lx.data());
        // the adaptive budget of blocks
        if (s.adapt) {
            const Ellipsoid& e = fits[0].whole.ok ? fits[0].whole : fits[1].whole;
            if (e.ok) {
                const double ratio = std::log(std::max(relative_jump(e, su.data(), N, x_start.data(), x.data(), K, d), 1e-6) / s.target);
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
