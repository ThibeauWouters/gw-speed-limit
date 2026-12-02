// What the headers of IMRPhenomXPHM share: the qualifiers that let a function compile for the CPU and, with nvcc, for
// the GPU, the physical constants, complex numbers, and the elimination that solves the small linear systems of the
// set-up of the modes.
//
// The waveform is computed in double precision throughout (see xphm.h for why).
#pragma once

#include <math.h>

#ifndef GWSL_HD
#ifdef __CUDACC__
#define GWSL_HD __host__ __device__ __forceinline__
#else
#define GWSL_HD inline
#endif
#endif

namespace gwsl {
namespace xphm {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double MTSUN = 4.925490947641266978197229498498379006e-6;     // G M_sun / c^3 [s]
constexpr double MRSUN = 1.476625038050124729627979840144936351e3;      // G M_sun / c^2 [m]
constexpr double MPC = 3.085677581491367278913937957796471611e22;       // [m]
constexpr double MSUN = 1.988409870698050731911960804878414216e30;      // [kg]
constexpr double G_SI = 6.6743e-11;
constexpr double C_SI = 299792458.0;

// A complex number of a real type T (double, or float where a part of the waveform is in single precision)
template <class T>
struct CplxT {
    T re, im;
};
using Complex = CplxT<double>;

template <class T>
GWSL_HD CplxT<T> cmul(CplxT<T> a, CplxT<T> b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
template <class T>
GWSL_HD CplxT<T> cadd(CplxT<T> a, CplxT<T> b) {
    return {a.re + b.re, a.im + b.im};
}
template <class T>
GWSL_HD CplxT<T> cconj(CplxT<T> a) {
    return {a.re, -a.im};
}

#ifndef __CUDA_ARCH__
// exp(2 pi i j / 1024), j = 0..1023, for phasor_turns
struct PhasorTable {
    double c[1024], s[1024];
    PhasorTable() {
        for (int j = 0; j < 1024; ++j) {
            c[j] = cos(2.0 * PI * j / 1024.0);
            s[j] = sin(2.0 * PI * j / 1024.0);
        }
    }
};
inline const PhasorTable PHASOR_TABLE;

// exp(2 pi i turns) on the CPU, as the reference design's table_sincos: one rounding by a magic number gives the
// nearest 1/1024 of a turn (its index in the table from the low bits) and the exact rest x in steps of the table,
// then a series of degree 4 and 5 in x (error below 1e-18). The turns need |turns| < 2^41.
inline Complex phasor_turns(double turns) {
    constexpr double MAGIC = 0x1.8p52;
    constexpr double STEP = 2.0 * PI / 1024.0, h2 = STEP * STEP, h4 = h2 * h2;
    const double k = fma(turns, 1024.0, MAGIC);
    long long bits;
    __builtin_memcpy(&bits, &k, sizeof bits);
    const int j = (int)(bits & 1023);
    const double x = fma(turns, 1024.0, MAGIC - k), x2 = x * x;
    const double cr = fma(x2, fma(x2, h4 / 24.0, -h2 / 2.0), 1.0);
    const double sr = x * fma(x2, fma(x2, h4 * STEP / 120.0, -h2 * STEP / 6.0), STEP);
    return {fma(PHASOR_TABLE.c[j], cr, -PHASOR_TABLE.s[j] * sr), fma(PHASOR_TABLE.c[j], sr, PHASOR_TABLE.s[j] * cr)};
}
#endif

// exp(i angle): by the table on the CPU (phasor_turns), by cos and sin on the GPU
GWSL_HD Complex phasor(double angle) {
#ifdef __CUDA_ARCH__
    return {cos(angle), sin(angle)};
#else
    return phasor_turns(angle * 0.15915494309189533576888376337251436);
#endif
}

// x mod 2 pi in [0, 2 pi), as Python's %
GWSL_HD double mod_2pi(double x) {
    const double r = fmod(x, 2.0 * PI);
    return r < 0.0 ? r + 2.0 * PI : r;
}

GWSL_HD double sign_of(double x) {
    return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
}

// The powers of the geometric frequency Mf that the five modes share
struct Powers {
    double mf, third, log, inv, m76;     // Mf, Mf^(1/3), log Mf, 1 / Mf, Mf^(-7/6)
};

GWSL_HD Powers powers_of(double mf) {
    const double t = cbrt(mf);
    return {mf, t, log(mf), 1.0 / mf, 1.0 / (mf * sqrt(t))};
}

// The largest linear system of the set-up
constexpr int MAX_SYSTEM = 8;

// Solve a x = b for the first n rows and columns of a, in place (b becomes x): elimination with partial pivoting.
GWSL_HD void solve(int n, double (*a)[MAX_SYSTEM], double* b) {
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i)
            if (fabs(a[i][k]) > fabs(a[p][k])) p = i;
        if (p != k) {
            for (int j = k; j < n; ++j) {
                const double t = a[k][j];
                a[k][j] = a[p][j];
                a[p][j] = t;
            }
            const double t = b[k];
            b[k] = b[p];
            b[p] = t;
        }
        const double inv = 1.0 / a[k][k];
        for (int i = k + 1; i < n; ++i) {
            const double f = a[i][k] * inv;
            for (int j = k + 1; j < n; ++j) a[i][j] -= f * a[k][j];
            b[i] -= f * b[k];
        }
    }
    for (int k = n - 1; k >= 0; --k) {
        double s = b[k];
        for (int j = k + 1; j < n; ++j) s -= a[k][j] * b[j];
        b[k] = s / a[k][k];
    }
}

// A value with its first and second derivative
struct D2 {
    double v, d1, d2;
};

}  // namespace xphm
}  // namespace gwsl
