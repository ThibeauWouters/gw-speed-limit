// The nested sampler with differential-evolution moves of gwsl.de, as a loop on the device: the random streams and
// the moves, shared by the CPU (cpu.cc) and the GPU.
//
// Each walker of an iteration has its own counter-based random stream, keyed by the seed, the iteration and the
// walker, so a run does not depend on how the walkers are spread over threads. A move is gwsl.de's: a step along
// the difference of two donors (the other half of the pairs of survivors), scaled by gamma_0 2^U(-3, 1), or by one
// with probability 0.1, along each coordinate with probability 0.9 and at least one, plus a jitter of 1e-4 standard
// normal; it is kept if it stays in the cube and above the likelihood constraint. A move that leaves the cube is not
// evaluated.
#pragma once

#include <stdint.h>

#include "chart.h"

namespace gwsl {

GWSL_HD uint64_t split_mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

GWSL_HD uint32_t low_bias(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

GWSL_HD uint64_t stream_key(uint64_t seed, uint64_t a, uint64_t b) {
    return split_mix(seed ^ split_mix(a * 0x100000001B3ull + b));
}

// A counter-based stream of random numbers
struct Random {
    uint32_t key, counter;
    GWSL_HD explicit Random(uint64_t k) : key((uint32_t)(split_mix(k) >> 32) ^ (uint32_t)split_mix(k)), counter(0) {}
    GWSL_HD uint32_t bits() { return low_bias(key ^ low_bias(counter++ * 0x9E3779B9u + 0x7F4A7C15u)); }
    GWSL_HD float uniform() { return (float)(bits() >> 8) * (1.0f / 16777216.0f); }                 // [0, 1)
    GWSL_HD float uniform_positive() { return (float)((bits() >> 8) + 1) * (1.0f / 16777216.0f); }  // (0, 1]
    GWSL_HD int below(int n) { return (int)(((uint64_t)bits() * (uint32_t)n) >> 32); }               // [0, n)
};

struct DEMove {
    int a, b;               // the donors
    float gamma;
    uint32_t mask;          // the coordinates that move
    float jitter[MAX_DIMENSIONS];
};

// The random numbers that draw_move takes: the move q of a stream starts at its number q move_draws(d)
GWSL_HD int move_draws(int d) { return 5 + d + 2 * ((d + 1) / 2); }

GWSL_HD DEMove draw_move(Random& r, int n_donors, int d) {
    const float gamma_0 = 2.38f / sqrtf(2.0f * fmaxf(1.0f, 0.9f * (float)d));
    DEMove m;
    m.a = r.below(n_donors);
    m.b = m.a + 1 + r.below(n_donors - 1);
    if (m.b >= n_donors) m.b -= n_donors;
    m.mask = 1u << r.below(d);
    m.gamma = gamma_0 * exp2f(-3.0f + 4.0f * r.uniform());
    if (r.uniform() < 0.1f) m.gamma = 1.0f;
    for (int i = 0; i < d; i++) m.mask |= (r.uniform() < 0.9f) ? (1u << i) : 0u;
    for (int i = 0; i < d; i += 2) {
        float radius = 1e-4f * sqrtf(-2.0f * logf(r.uniform_positive())), angle = 2.0f * PI * r.uniform();
        m.jitter[i] = radius * cosf(angle);
        if (i + 1 < d) m.jitter[i + 1] = radius * sinf(angle);
    }
    return m;
}

// A coordinate of a proposal, from the difference of the donors in it
GWSL_HD float move_coordinate(float x, float difference, float gamma, float jitter, bool moves) {
    return moves ? x + gamma * difference + jitter : x;
}

// The proposal of a move from x; returns whether it is inside the unit cube
GWSL_HD bool propose(const DEMove& m, const float* x, const float* donors, int d, float* out) {
    bool inside = true;
    for (int i = 0; i < d; i++) {
        bool moves = (m.mask >> i) & 1u;
        out[i] = moves ? move_coordinate(x[i], donors[m.a * d + i] - donors[m.b * d + i], m.gamma, m.jitter[i], true)
                       : x[i];
        inside = inside && out[i] > 0.0f && out[i] < 1.0f;
    }
    return inside;
}

// A move with the differences of its donors taken, which the GPU draws ahead of the walkers; propose gives the same
// proposals from it
struct DrawnMove {
    float difference[MAX_DIMENSIONS], jitter[MAX_DIMENSIONS];
    float gamma;
    uint32_t mask;
};

GWSL_HD DrawnMove drawn_move(const DEMove& m, const float* donors, int d) {
    DrawnMove out;
    for (int i = 0; i < d; i++) {
        out.difference[i] = donors[m.a * d + i] - donors[m.b * d + i];
        out.jitter[i] = m.jitter[i];
    }
    out.gamma = m.gamma;
    out.mask = m.mask;
    return out;
}

GWSL_HD bool propose(const DrawnMove& m, const float* x, int d, float* out) {
    bool inside = true;
    for (int i = 0; i < d; i++) {
        out[i] = move_coordinate(x[i], m.difference[i], m.gamma, m.jitter[i], (m.mask >> i) & 1u);
        inside = inside && out[i] > 0.0f && out[i] < 1.0f;
    }
    return inside;
}

}  // namespace gwsl
