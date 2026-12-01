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

// exp(i angle)
GWSL_HD Complex phasor(double angle) {
    return {cos(angle), sin(angle)};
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
