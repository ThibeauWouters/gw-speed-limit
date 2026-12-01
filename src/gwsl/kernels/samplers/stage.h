// One stage of nested sampling with differential-evolution moves, as gwsl.de's loop: the bookkeeping of each
// iteration on the host (the sort, the deaths, the evidence for the stopping rule, the pairs of survivors and the
// starts of the walkers), and the walkers' moves by a function of the device (de.h: the CPU with OpenMP in cpu.cc,
// the GPU in gpu/samplers.cu). The dead points and the final live set are returned, from which gwsl.de.nested_run computes
// the evidence and the posterior.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

#include "samplers/de.h"

namespace gwsl {

inline double log_add_exp(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    double m = std::max(a, b);
    return m + std::log1p(std::exp(-std::fabs(a - b)));
}

// What the walkers of an iteration start from
struct Iteration {
    int index, n_pairs;              // the iteration, and H: the pairs of survivors
    float lstar;                     // the likelihood constraint
    const float* starts;             // (H, d): one side of each pair
    const float* start_l;            // (H,)
    const float* donors;             // (H, d): the other side
    const int* start;                // (K,): the pair each walker starts from
};

// Runs the stage; evolve(const Iteration&, float* u, float* l) writes the K new points and their densities. Returns
// the number of iterations; dead_u (max_iter K, d) and dead_l (max_iter K) receive the dead points, and live_u, live_l
// the final live set in ascending order.
template <class Evolve>
int de_stage(int N, int d, int K, int max_iter, double dlogz, uint64_t seed, double log_x, const float* u0,
             const float* l0, float* dead_u, float* dead_l, float* live_u, float* live_l, Evolve evolve) {
    const int H = (N - K) / 2;
    std::vector<float> u(u0, u0 + (size_t)N * d), l(l0, l0 + N), su((size_t)N * d), sl(N);
    std::vector<float> starts((size_t)H * d), start_l(H), donors((size_t)H * d);
    std::vector<int> order(N), start(K);
    double log_z = -INFINITY;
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
        double live = mx + std::log(sum) - std::log((double)N) + log_x;
        if (it >= max_iter || !(log_add_exp(log_z, live) - log_z > dlogz)) break;
        std::memcpy(dead_u + (size_t)it * K * d, su.data(), sizeof(float) * (size_t)K * d);
        std::memcpy(dead_l + (size_t)it * K, sl.data(), sizeof(float) * K);
        double cumulative = 0.0;
        for (int j = 0; j < K; j++) {
            double dlx = -1.0 / (double)(N - j);
            log_z = log_add_exp(log_z, (double)sl[j] + log_x + cumulative + std::log(-std::expm1(dlx)));
            cumulative += dlx;
        }
        log_x += cumulative;
        const int side = (int)(split_mix(stream_key(seed, 0xB0B0ull, (uint64_t)it)) & 1u);
        for (int h = 0; h < H; h++)
            for (int k = 0; k < 2; k++) {
                const float* x = &su[(size_t)(K + 2 * h + k) * d];
                if (k == side) {
                    std::memcpy(&starts[(size_t)h * d], x, sizeof(float) * d);
                    start_l[h] = sl[K + 2 * h + k];
                } else {
                    std::memcpy(&donors[(size_t)h * d], x, sizeof(float) * d);
                }
            }
        for (int k = 0; k < K; k++)
            start[k] = (int)(split_mix(stream_key(seed, 0x57A27ull + (uint64_t)it, (uint64_t)k)) % (uint64_t)H);
        std::memcpy(u.data() + (size_t)K * d, su.data() + (size_t)K * d, sizeof(float) * (size_t)(N - K) * d);
        std::memcpy(l.data() + K, sl.data() + K, sizeof(float) * (N - K));
        Iteration iteration{it, H, sl[K - 1], starts.data(), start_l.data(), donors.data(), start.data()};
        evolve(iteration, u.data(), l.data());
        it++;
    }
    std::memcpy(live_u, su.data(), sizeof(float) * (size_t)N * d);
    std::memcpy(live_l, sl.data(), sizeof(float) * N);
    return it;
}

}  // namespace gwsl
