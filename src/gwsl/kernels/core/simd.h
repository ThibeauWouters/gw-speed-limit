// Eight single-precision lanes for the loops of the CPU that run the same arithmetic on eight items (the calibration
// term of eight phases, precessing_cpu.h): GCC's vector extensions, which compile to AVX on x86-64 and to two NEON
// registers on ARM. A Float8 holds eight floats, a Mask8 the result of a comparison in each lane (-1 or 0). The
// functions are branch-free; logf8 is the single-precision polynomial of Cephes (Moshier), as the scalar logf of most
// C libraries.
#pragma once

#include <cfloat>
#include <cmath>

namespace gwsl {

typedef float VecF8 __attribute__((vector_size(32)));
typedef int VecI8 __attribute__((vector_size(32)));

struct Float8 {
    VecF8 v;
};
struct Mask8 {
    VecI8 v;
};

inline Float8 splat(float x) {
    return {VecF8{x, x, x, x, x, x, x, x}};
}
inline Mask8 splat_mask(bool x) {
    const int m = x ? -1 : 0;
    return {VecI8{m, m, m, m, m, m, m, m}};
}

// ------------------------------------------------------------------------------------- arithmetic and comparisons
inline Float8 operator+(Float8 a, Float8 b) { return {a.v + b.v}; }
inline Float8 operator-(Float8 a, Float8 b) { return {a.v - b.v}; }
inline Float8 operator*(Float8 a, Float8 b) { return {a.v * b.v}; }
inline Float8 operator/(Float8 a, Float8 b) { return {a.v / b.v}; }
inline Float8 operator+(Float8 a, float b) { return {a.v + b}; }
inline Float8 operator-(Float8 a, float b) { return {a.v - b}; }
inline Float8 operator*(Float8 a, float b) { return {a.v * b}; }
inline Float8 operator*(float a, Float8 b) { return {a * b.v}; }
inline Float8 operator/(float a, Float8 b) { return {a / b.v}; }
inline Float8 operator-(Float8 a) { return {-a.v}; }

inline Mask8 operator<(Float8 a, Float8 b) { return {a.v < b.v}; }
inline Mask8 operator<(Float8 a, float b) { return {a.v < b}; }
inline Mask8 operator>(Float8 a, float b) { return {a.v > b}; }
inline Mask8 operator<=(Float8 a, float b) { return {a.v <= b}; }
inline Mask8 operator==(Float8 a, float b) { return {a.v == b}; }
inline Mask8 operator!=(Float8 a, Float8 b) { return {a.v != b.v}; }
inline Mask8 operator&(Mask8 a, Mask8 b) { return {a.v & b.v}; }
inline Mask8 operator|(Mask8 a, Mask8 b) { return {a.v | b.v}; }

// a where the mask is set, b elsewhere
inline Float8 select(Mask8 m, Float8 a, Float8 b) {
    return {m.v ? a.v : b.v};
}

inline Float8 bits_to_float(VecI8 x) {
    return {(VecF8)x};
}

// --------------------------------------------------------------------------------------------- elementary functions
inline Float8 sqrtf8(Float8 x) {
    Float8 r;
    for (int i = 0; i < 8; i++) r.v[i] = __builtin_sqrtf(x.v[i]);
    return r;
}

inline Float8 fabsf8(Float8 x) {
    return bits_to_float((VecI8)x.v & 0x7fffffff);
}

inline Mask8 isfinite8(Float8 x) {
    return fabsf8(x) <= FLT_MAX;
}

// The natural logarithm: the exponent, and the series of log(1 + z) of the mantissa in [sqrt(1/2), sqrt(2))
inline Float8 logf8(Float8 x) {
    const VecI8 u = (VecI8)x.v;
    VecI8 e = ((u >> 23) & 0xff) - 126;
    Float8 m = bits_to_float((u & 0x007fffff) | 0x3f000000);
    const Mask8 low = m < 0.70710678118654752f;
    e = e - (low.v & 1);
    m = select(low, m + m - 1.0f, m - 1.0f);
    const Float8 z = m * m;
    Float8 y = ((((((((7.0376836292e-2f * m - 1.1514610310e-1f) * m + 1.1676998740e-1f) * m - 1.2420140846e-1f) * m
                   + 1.4249322787e-1f) * m - 1.6668057665e-1f) * m + 2.0000714765e-1f) * m - 2.4999993993e-1f) * m
               + 3.3333331174e-1f) * m * z;
    const Float8 fe = {__builtin_convertvector(e, VecF8)};
    y = y + fe * -2.12194440e-4f;
    y = y + -0.5f * z;
    Float8 out = m + y + fe * 0.693359375f;
    out = select(x == 0.0f, splat(-INFINITY), out);
    out = select(x == INFINITY, splat(INFINITY), out);
    out = select((x < 0.0f) | (x != x), splat(NAN), out);
    out = select((x > 0.0f) & (x < FLT_MIN), splat(-87.3365447f), out);
    return out;
}

}  // namespace gwsl
