// Counter-based random numbers, the same on the CPU and the GPU: a stream is keyed by integers (the seed, the
// iteration, the walker, ...) and its numbers by a counter, so that a run does not depend on how the work is spread.
#pragma once

#include <stdint.h>

#include "core/device.h"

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

// A uniform number in (0, 1) from a key of four integers and an index
GWSL_HD double u01(uint64_t seed, uint64_t a, uint64_t b, uint64_t c, uint64_t i) {
    const uint64_t h = split_mix(seed ^ split_mix(a * 0x100000001B3ull
                                                   ^ split_mix(b * 0x9E3779B97F4A7C15ull ^ split_mix(c * 0xD6E8FEB86659FD93ull + i))));
    return ((double)(h >> 11) + 0.5) * 0x1.0p-53;
}

}  // namespace gwsl
