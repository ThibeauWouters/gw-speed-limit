// The precession angles of IMRPhenomXPHM from the SpinTaylor equations (LAL's PrecVersion 320), in double precision:
// the orbit-averaged SpinTaylorT4 equations of the spins and the orbital angular momentum, integrated from the
// reference frequency, and the angles alpha, cos(beta) and epsilon at any frequency from that solution.
//
// The physics follows LAL (XLALSimIMRPhenomX_InterpolateAlphaBeta_SpinTaylor and XLALSimInspiralSpinTaylorT4) as
// ripple ports it (gwsl.ripple_st, IMRPhenomX/SpinTaylor_angles.py, SpinTaylor_PN.py); the way the equations are solved
// is ours:
//
//   - The independent variable is u = omega^(-1/3) = 1 / v, omega = pi M f, rather than the time: every PN series is
//     then a polynomial in u, and a precession phase is almost linear in u^3. The state is l = L / |L| (3), the spins
//     s1, s2 (3 each, in units of M^2) and G, the regular part of the minimal-rotation angle in the chart of the
//     hemisphere of l: dG / du = s (l x dl / du)_z / (1 + s l_z) and gamma = G - s alpha, with s = +1 near +J and -1 near
//     -J (the chart changes at an accepted step, when l is 30 degrees into the other hemisphere). With gamma in the
//     state, epsilon needs no quadrature over a grid of frequencies.
//   - The integrator is the explicit Runge-Kutta pair 5(4) of Tsitouras (2011), with its dense output, and an absolute
//     tolerance for each step. solve_side integrates one side: side 0 from f_ref down to below LAL's start of the angles,
//     side 1 from f_ref up to the root of LAL's energy test (or to f_cut). Each accepted step is one node: its start u,
//     1 / h, the chart sign and the quartics in theta = (u - u_start) / h of the dense output of l and G, and in a
//     separate array the quartic of the time (only the end of the inspiral reads it).
//   - The end of the inspiral angles is LAL's: its last 8 time samples and the natural cubic spline through them
//     (spintaylor_table). That spline becomes nodes of the same form as the solve's, so that the angles below the
//     merger have one form. Above, they are LAL's continuation into the merger-ringdown (MRD), which attaches to the
//     spline; gamma there is the integral of cos(beta) d alpha, from a table in q = 1 / Mf^2.
//   - Where LAL's SpinTaylor angles cannot be found (no time samples between its start of the angles and f_ref), LAL
//     takes the MSA angles of PrecVersion 223: spintaylor_row and solve_side decide this route as LAL does, from the
//     same quantities (see there).
//
// The angles agree with ripple's to the tolerance of the integration, not to the rounding of double precision: ripple
// integrates in time with LAL's Runge-Kutta-Fehlberg 4(5), samples the solution on LAL's time grid and integrates gamma
// on a grid of frequencies. Two of LAL's rules depend on the steps of LAL's own integrator:
//   - LAL keeps its time samples up to the end of the step in which its energy test fails, past the root of the test.
//     By default we keep those before the root, as the reference code does. Where LAL has one more sample, its end of
//     the inspiral angles is some 5 to 20% higher in frequency (a few per cent of the sources, errors of up to 2e-2
//     for GW150914-like ones and 3 to 6% for the heaviest). With lal_end (the high-precision option), LAL's last
//     sample is found with LAL's own integration of the last part of the inspiral (spintaylor_end), at some ten times
//     the cost of the heaviest sources;
//   - LAL takes the MSA angles where its backward integration has no time sample (besides the first two, which it
//     drops) between its start of the angles and its end, and keeps a sample past that end when its last step reaches
//     it; we test this on the times of our nodes, which differs for 1 to 2% of the heavy sources, at the boundary.
#pragma once

#include <cstddef>

#include "waveforms/xphm/modes_setup.h"
#include "waveforms/xphm/frame.h"

namespace gwsl {
namespace xphm {

constexpr int NODE = 22;          // the values of a node: 1 / h, the chart sign, the quartics of l_x, l_y, l_z and G
constexpr int NODE_T = 11;        // the values of the time of a node: its quartic, then s1 and s2 at its start
constexpr int TABLE = 48;         // the cells of the table of the MRD part of gamma
constexpr int TAIL = 8;           // LAL's last time samples: the knots of the spline of the end of the inspiral
constexpr int TAIL_NODES = TAIL - 1;             // the nodes of the spline, after the nodes of side 1
constexpr int TAIL_POINTS = 4 * TAIL_NODES + 1;  // the points that their quartics go through
constexpr int MAX_CAPACITY = 2048;               // the largest number of nodes of a side

GWSL_HD double inv_cbrt(double x) {
    return 1.0 / cbrt(x);
}

// ------------------------------------------------------------------------------------------------- the equations
// The coefficients of LAL's XLALSimInspiralSpinTaylorT4Setup (phaseO = 7, spinO = 6, no tides, quadrupole parameters 1)
namespace t4 {
enum {
    ETA, W_NEWT, W /* 8: the non-spinning series */, W_LOG = 10, W3_S1O, W3_S2O, W4_S1S2, W4_S1OS2O, W4_S1S1, W4_S2S2,
    W4_S1OS1O, W4_S2OS2O, W5_S1O, W5_S2O, W6_S1O, W6_S2O, W6_S1S2, W6_S1OS2O, W6_S1S1, W6_S2S2, W6_S1OS1O, W6_S2OS2O,
    S1D3, S2D3, S1D4_QM, S2D4_QM, S1D5, S2D5, S1D6_S2, S2D6_S1, S1D6_S2O, S1D6_S1O, S2D6_S1O, S2D6_S2O, S1D6_QM,
    S2D6_QM, L_1PN, OMEGA_SHIFT_S1, OMEGA_SHIFT_S2, E /* 8: the energy */, E3_S1O = 54, E3_S2O, E4_S1S2, E4_S1OS2O,
    E4_S1S1, E4_S2S2, E4_S1OS1O, E4_S2OS2O, E5_S1O, E5_S2O, E6_S1S2, E6_S1OS2O, E6_S1S1, E6_S2S2, E6_S1OS1O,
    E6_S2OS2O, N_COEF
};
}  // namespace t4

// The coefficients for the masses m1, m2 (only their ratio matters)
GWSL_HD void t4_coefficients(double m1, double m2, double* c) {
    using namespace t4;
    constexpr double euler = 0.577215664901532860606512090082402431;
    const double total = m1 + m2, a = m1 / total, b = m2 / total, eta = a * b, eta2 = eta * eta, pi = PI;
    c[ETA] = eta;
    c[W_NEWT] = 96.0 / 5.0 * eta;
    double* w = c + W;
    w[0] = 1.0;
    w[1] = 0.0;
    w[2] = -(1.0 / 336.0) * (743.0 + 924.0 * eta);
    w[3] = 4.0 * pi;
    w[4] = (34103.0 + 122949.0 * eta + 59472.0 * eta2) / 18144.0;
    w[5] = -(1.0 / 672.0) * pi * (4159.0 + 15876.0 * eta);
    w[6] = 16447.322263 / 139.7088 - 1712.0 / 105.0 * euler - 561.98689 / 2.17728 * eta
         + pi * pi * (16.0 / 3.0 + 451.0 / 48.0 * eta) + 541.0 / 896.0 * eta2 - 5605.0 / 2592.0 * eta2 * eta
         - 856.0 / 105.0 * log(16.0);
    w[7] = (pi / 12096.0) * (-13245.0 + 717350.0 * eta + 731960.0 * eta2);
    c[W_LOG] = -(1712.0 / 105.0);
    // the functions of one mass fraction m, for body 1 (j = 0) and body 2 (j = 1)
    for (int j = 0; j < 2; ++j) {
        const double m = j == 0 ? a : b, i = 1.0 / m, i2 = i * i, m2s = m * m;
        c[W3_S1O + j] = -19.0 / 6.0 - 25.0 / 4.0 * i;
        c[W4_S1S1 + j] = 7.0 / 96.0 * i2 - 2.5 * i2;
        c[W4_S1OS1O + j] = -1.0 / 96.0 * i2 + 7.5 * i2;
        c[W5_S1O + j] = -809.0 / 84.0 * i + 13.795 / 1.008 - 527.0 * m / 24.0 - 79.0 * m2s / 6.0;
        c[W6_S1O + j] = pi * (-37.0 / 3.0 - 151.0 / 6.0 * i);
        c[W6_S1S1 + j] = (101.9 / 6.4 * i2 + 2.51 / 5.76 * i + 13.33 / 5.76) + (-6.59 / 2.24 * i2 + 7.3 / 4.8 * i - 43.0 / 4.0);
        c[W6_S1OS1O + j] = (-49.3 / 6.4 * i2 + 197.47 / 5.76 * i + 56.45 / 5.76)
                         + (19.77 / 2.24 * i2 - 7.3 / 1.6 * i + 129.0 / 4.0);
        c[S1D3 + j] = 3.0 / 2.0 - m - m2s / 2.0;
        c[S1D4_QM + j] = 1.5 * (1.0 - i);
        c[S1D5 + j] = 9.0 / 8.0 - m / 2.0 + 7.0 * m2s / 12.0 - 7.0 * m2s * m / 6.0 - m2s * m2s / 24.0;
        // the averages of the 3PN spin terms: sd6S2 + (sd6S2n + sd6S2v) / 2, -(sd6S2n + sd6S2v) / 2,
        // -(sd6S1n + sd6S1v) / 2
        const double s2 = -1.5 - m, s2n = 1.5 + 2.0 * m + m2s, s2v = 1.5 + m;
        const double s1n = 3.5 - 3.0 * i - 0.5 * m2s, s1v = 3.0 - 1.5 * m - 1.5 * i;
        const double qn = 3.0 * (0.5 * i + 1.0 - m - 0.5 * m2s), qv = 3.0 * (i - 1.0);
        const double other = s2 + 0.5 * (s2n + s2v), other_o = -0.5 * (s2n + s2v), own_o = -0.5 * (s1n + s1v);
        if (j == 0) {
            c[S1D6_S2] = other;
            c[S1D6_S2O] = other_o;
            c[S1D6_S1O] = own_o;
        } else {
            c[S2D6_S1] = other;
            c[S2D6_S1O] = other_o;
            c[S2D6_S2O] = own_o;
        }
        c[S1D6_QM + j] = -0.5 * (qn + qv);
        c[OMEGA_SHIFT_S1 + j] = 0.5 + 1.5 * i;
        c[E3_S1O + j] = 2.0 / 3.0 + 2.0 * i;
        c[E4_S1S1 + j] = 0.5 * i2;
        c[E4_S1OS1O + j] = -1.5 * i2;
        c[E5_S1O + j] = 5.0 / 3.0 + 3.0 * i + 29.0 * m / 9.0 + m2s / 9.0;
        c[E6_S1S1 + j] = (-i2 - 1.0 / 6.0 * i - 0.5) + (1.25 * i2 + 1.25 * i + 5.0 / 12.0);
        c[E6_S1OS1O + j] = (6.0 * i2 - 1.5 * i - 1.1 / 1.8) + (-3.75 * i2 - 3.75 * i - 1.25);
    }
    c[W4_S1S2] = -247.0 / 48.0 / eta;
    c[W4_S1OS2O] = 721.0 / 48.0 / eta;
    c[W6_S1S2] = 108.79 / (6.72 * eta) + 75.25 / 2.88;
    c[W6_S1OS2O] = 162.25 / (2.24 * eta) - 129.31 / 2.88;
    c[L_1PN] = 1.5 + eta / 6.0;
    double* e = c + E;
    e[0] = 1.0;
    e[1] = 0.0;
    e[2] = -(0.75 + eta / 12.0);
    e[3] = 0.0;
    e[4] = -(27.0 / 8.0 - 19.0 / 8.0 * eta + 1.0 / 24.0 * eta2);
    e[5] = 0.0;
    e[6] = -(67.5 / 6.4 - (344.45 / 5.76 - 20.5 / 9.6 * pi * pi) * eta + 15.5 / 9.6 * eta2 + 3.5 / 518.4 * eta2 * eta);
    e[7] = 0.0;
    c[E4_S1S2] = 1.0 / eta;
    c[E4_S1OS2O] = -3.0 / eta;
    c[E6_S1S2] = 2.0 / eta - 11.0 / 6.0;
    c[E6_S1OS2O] = -11.0 / 3.0 / eta + 2.3 / 1.8;
}

// The constants of the equations of a source, with the sums that do not change in a solve: |s1| and |s2| are
// constants of the equations, so their terms go into k4 and k6
template <class T>
struct ConstsT {
    T wn, eta, l1pn;                                        // wdotnewt, eta, L1PN
    T w0, w1, w2, w3, k4, w5, k6, w7, wlog;                 // d omega / dt
    T w3a, w3b, w4s, w4c, w4a, w4b, w5a, w5b, w6a, w6b, w6c, w6s, w6aa, w6bb;
    T a3, aq, a5, a6a, a6b;                                 // d s1 / dt: the factor of l x s1
    T b3, bq, b5, b6a, b6b;                                 // d s2 / dt: the factor of l x s2
    T c1, c2, cs;                                           // the factors of s1 x s2, and their sum
};
using Consts = ConstsT<double>;
constexpr int N_CONSTS = sizeof(Consts) / sizeof(double);

// The constants of a solve where it keeps them: a word each, `stride` apart, with a value of precision T in the first
// half of its word (the shared memory of a GPU lane, or a Consts with stride 1)
template <class T>
struct ConstsRef {
    const double* p;
    int stride;
    GWSL_HD T operator[](int i) const { return *reinterpret_cast<const T*>(p + (long)i * stride); }
};

GWSL_HD ConstsRef<double> consts_ref(const Consts& k) {
    return {reinterpret_cast<const double*>(&k), 1};
}

GWSL_HD Consts consts_of(const double* c, const double* y) {
    using namespace t4;
    const double s1s = y[3] * y[3] + y[4] * y[4] + y[5] * y[5], s2s = y[6] * y[6] + y[7] * y[7] + y[8] * y[8];
    Consts k;
    k.wn = c[W_NEWT];
    k.eta = c[ETA];
    k.l1pn = c[L_1PN];
    k.w0 = c[W];
    k.w1 = c[W + 1];
    k.w2 = c[W + 2];
    k.w3 = c[W + 3];
    k.w5 = c[W + 5];
    k.w7 = c[W + 7];
    k.k4 = c[W + 4] + c[W4_S1S1] * s1s + c[W4_S2S2] * s2s;
    k.k6 = c[W + 6] + c[W6_S1S1] * s1s + c[W6_S2S2] * s2s;
    k.wlog = c[W_LOG];
    k.w3a = c[W3_S1O];
    k.w3b = c[W3_S2O];
    k.w4s = c[W4_S1S2];
    k.w4c = c[W4_S1OS2O];
    k.w4a = c[W4_S1OS1O];
    k.w4b = c[W4_S2OS2O];
    k.w5a = c[W5_S1O];
    k.w5b = c[W5_S2O];
    k.w6a = c[W6_S1O];
    k.w6b = c[W6_S2O];
    k.w6c = c[W6_S1OS2O];
    k.w6s = c[W6_S1S2];
    k.w6aa = c[W6_S1OS1O];
    k.w6bb = c[W6_S2OS2O];
    k.a3 = c[S1D3];
    k.aq = c[S1D4_QM];
    k.a5 = c[S1D5];
    k.a6a = c[S1D6_S1O] + c[S1D6_QM];
    k.a6b = c[S1D6_S2O];
    k.b3 = c[S2D3];
    k.bq = c[S2D4_QM];
    k.b5 = c[S2D5];
    k.b6a = c[S2D6_S1O];
    k.b6b = c[S2D6_S2O] + c[S2D6_QM];
    k.c1 = c[S1D6_S2];
    k.c2 = c[S2D6_S1];
    k.cs = c[S2D6_S1] - c[S1D6_S2];
    return k;
}

// d y / d u of the 10 components at (u, y) in the chart s, with lu = log(u). With v = 1 / u: d omega / dt =
// wdotnewt u^-18 P(u), d s_i / dt = u^-8 (A_i l x s_i + B_i s1 x s2), |L| = eta (u^2 + L1PN) / u, and
// d t / d u = -3 u^14 / (wdotnewt P). series (or null): P; time (or null): d t / d u. k: the constants (ConstsRef).
//
// A GPU warp issues its instructions in program order, and an instruction that needs the one before it waits for it:
// the chains of operations below go side by side, so that the next line seldom needs the last one.
#define GWSL_K(name) k[(int)(offsetof(Consts, name) / sizeof(double))]
template <class T, class KC>
GWSL_HD void rhs(const KC& k, T u, T lu, const T* y, T s, T* f, T* series = nullptr, T* time = nullptr) {
    const T u2 = u * u, u3 = u2 * u, u6 = u3 * u3;
    const T lx = y[0], ly = y[1], lz = y[2];
    const T ax = y[3], ay = y[4], az = y[5], bx = y[6], by = y[7], bz = y[8];
    T ls1 = lx * ax, ls2 = lx * bx, s12 = ax * bx;
    // the cross products l x s1, l x s2, s1 x s2: the nine first products, then the nine differences
    T p1[3] = {ly * az, lz * ax, lx * ay}, p2[3] = {ly * bz, lz * bx, lx * by}, p12[3] = {ay * bz, az * bx, ax * by};
    ls1 += ly * ay;
    ls2 += ly * by;
    s12 += ay * by;
    p1[0] -= lz * ay; p2[0] -= lz * by; p12[0] -= az * by;
    p1[1] -= lx * az; p2[1] -= lx * bz; p12[1] -= ax * bz;
    p1[2] -= ly * ax; p2[2] -= ly * bx; p12[2] -= ay * bx;
    ls1 += lz * az;
    ls2 += lz * bz;
    s12 += az * bz;
    const T l12 = ls1 * ls2, l11 = ls1 * ls1, l22 = ls2 * ls2;
    const T w3 = GWSL_K(w3) + GWSL_K(w3a) * ls1 + GWSL_K(w3b) * ls2;
    const T w5 = GWSL_K(w5) + GWSL_K(w5a) * ls1 + GWSL_K(w5b) * ls2;
    const T m1a = GWSL_K(aq) * ls1 - T(1.5) * ls2, m2a = GWSL_K(bq) * ls2 - T(1.5) * ls1;
    const T m1b = GWSL_K(a6a) * ls1 + GWSL_K(a6b) * ls2, m2b = GWSL_K(b6a) * ls1 + GWSL_K(b6b) * ls2;
    const T w4 = (GWSL_K(k4) + GWSL_K(w4s) * s12) + (GWSL_K(w4c) * l12 + GWSL_K(w4a) * l11) + GWSL_K(w4b) * l22;
    const T w6 = ((GWSL_K(k6) + GWSL_K(w6a) * ls1) + (GWSL_K(w6b) * ls2 + GWSL_K(w6c) * l12))
               + ((GWSL_K(w6s) * s12 + GWSL_K(w6aa) * l11) + (GWSL_K(w6bb) * l22 - GWSL_K(wlog) * lu));
    // the series P and the two spin factors a1, a2 in pairs of terms (three levels, not a chain of seven)
    const T u4 = u2 * u2;
    const T p01 = GWSL_K(w0) * u + GWSL_K(w1), p23 = GWSL_K(w2) * u + w3, p45 = w4 * u + w5, p67 = w6 * u + GWSL_K(w7);
    const T a1h = GWSL_K(a3) * u + m1a, a1l = GWSL_K(a5) * u + m1b, a2h = GWSL_K(b3) * u + m2a, a2l = GWSL_K(b5) * u + m2b;
    const T b1 = T(-0.5) * u2 - GWSL_K(c1), b2 = T(0.5) * u2 + GWSL_K(c2);
    const T e1 = GWSL_K(eta) * (u2 + GWSL_K(l1pn)), qc = T(1.0) + s * lz;
    const T ph = p01 * u2 + p23, pl = p45 * u2 + p67, a1 = a1h * u2 + a1l, a2 = a2h * u2 + a2l;
    const T lp = lx * p12[0] + ly * p12[1] + lz * p12[2];
    const T e1q = e1 * qc, wne = GWSL_K(wn) * e1;
    const T p = ph * u4 + pl;
    const T r = T(1.0) / (wne * p * qc);      // the three quotients share one division
    // the three vectors, one operation of every component at a time
    T g1[3], g2[3], q1[3], q2[3], ql[3];
    for (int i = 0; i < 3; ++i) g1[i] = a1 * p1[i];
    for (int i = 0; i < 3; ++i) g2[i] = a2 * p2[i];
    for (int i = 0; i < 3; ++i) ql[i] = p12[i] - lp * y[i];    // s1 x s2, its part normal to l
    for (int i = 0; i < 3; ++i) q1[i] = g1[i] + b1 * p12[i];
    for (int i = 0; i < 3; ++i) q2[i] = g2[i] + b2 * p12[i];
    for (int i = 0; i < 3; ++i) ql[i] = (g1[i] + g2[i]) + GWSL_K(cs) * ql[i];
    const T ts = T(-3.0) * u6 * e1q * r, tl = T(3.0) * u6 * u * qc * r;
    for (int i = 0; i < 3; ++i) f[3 + i] = ts * q1[i];
    for (int i = 0; i < 3; ++i) f[6 + i] = ts * q2[i];
    for (int i = 0; i < 3; ++i) f[i] = tl * ql[i];  // d l / dt = -(d s1 + d s2) / |L|: its part normal to l
    f[9] = s * (lx * f[1] - ly * f[0]) * (wne * p * r);
    if (series) *series = p;
    if (time) *time = ts * (u4 * u4);
}
#undef GWSL_K

// LAL's energy test times u^7: the PN series of dE / d omega without its factor. The inspiral ends where it becomes
// negative.
GWSL_HD double energy(const double* c, double u, const double* y) {
    using namespace t4;
    const double lx = y[0], ly = y[1], lz = y[2];
    const double ax = y[3], ay = y[4], az = y[5], bx = y[6], by = y[7], bz = y[8];
    const double ls1 = lx * ax + ly * ay + lz * az, ls2 = lx * bx + ly * by + lz * bz;
    const double s12 = ax * bx + ay * by + az * bz, s1s = ax * ax + ay * ay + az * az, s2s = bx * bx + by * by + bz * bz;
    const double e6 = c[E6_S1S2] * s12 + c[E6_S1OS2O] * ls1 * ls2 + c[E6_S1S1] * s1s + c[E6_S2S2] * s2s
                    + c[E6_S1OS1O] * ls1 * ls1 + c[E6_S2OS2O] * ls2 * ls2;
    const double e5 = c[E5_S1O] * ls1 + c[E5_S2O] * ls2;
    const double e4 = c[E4_S1S2] * s12 + c[E4_S1OS2O] * ls1 * ls2 + c[E4_S1S1] * s1s + c[E4_S2S2] * s2s
                    + c[E4_S1OS1O] * ls1 * ls1 + c[E4_S2OS2O] * ls2 * ls2;
    const double e3 = c[E3_S1O] * ls1 + c[E3_S2O] * ls2;
    const double* e = c + E;
    return (((((2.0 * u * u + 4.0 * e[2]) * u + 5.0 * (e[3] + e3)) * u + 6.0 * (e[4] + e4)) * u + 7.0 * (e[5] + e5)) * u
            + 8.0 * (e[6] + e6)) * u
         + 9.0 * e[7];
}

// ---------------------------------------------------------------------------------------------- the row of a source
// Everything the solve and the angles need of a source
struct SpinTaylorRow {
    double y0[9];               // l, s1, s2 at f_ref in the J frame
    double x_ref;               // x = 1 / (pi M f) at f_ref
    double x_lo;                // x at the end of side 0
    double x_cut;               // x at f_cut, LAL's end of the integration
    double x_start;             // x at LAL's start of the angles: the lower of its flow and f_MECO
    double shift;               // the offset of LAL's grid of gamma, in Mf
    double mf_ref;              // Mf at f_ref
    double gx0;                 // the first node of LAL's grid of gamma, in Mf
    double top;                 // the largest Mf at which gamma is needed
    double rd_limit;            // f_RING - f_DAMP of the precessing remnant, in Mf
    double meco;                // 1.02 f_MECO, in Mf
    double kappa;               // 2 pi (f_DAMP(2,1) - f_DAMP(2,2)) of the precessing remnant
    double alpha_off;           // alpha0 - alpha(f_ref)
    double eps0;                // epsilon0
    double dmf;                 // the frequency step of the data, in Mf
    double final_spin;          // the final spin of the modes (PhenomXPFinalSpinMod 2, limited to 1)
    double frame[3];            // kappa, theta_J and phi_J: the rotation from the L frame at f_ref to the J frame
    bool rule;                  // LAL's rule on its first time sample can fail for this source (solve_side tests it)
    bool back;                  // LAL's backward integration may have fewer than 11 samples: side 0 ends at its end
    bool msa;                   // the MSA angles: LAL's fallback where the SpinTaylor angles cannot be found
    double coef[t4::N_COEF];    // the SpinTaylorT4 coefficients
};

// LAL's start of the angles: its flow = (f_min - 3 delta_f) / 2, or f_MECO when that is lower (the heaviest sources)
GWSL_HD double angles_start(double eta, double chi1z, double chi2z, double m_sec, double f_min, double delta_f) {
    return fmin(0.5 * (f_min - 3.0 * delta_f), meco_frequency(eta, chi1z, chi2z) / m_sec);
}

// The row of a source. m1 >= m2 [solar masses]; chi1, chi2: the spins in the L frame at f_ref; f_min, delta_f: the
// lowest frequency and the frequency step of the data, which set LAL's start of the angles and its grid of gamma; f_top:
// the largest frequency of the data [Hz]; lal_end: LAL's last time sample from its own integration (spintaylor_end).
GWSL_HD void spintaylor_row(double m1, double m2, const double* chi1, const double* chi2, double phi_ref,
                            double inclination, double f_ref, double f_min, double delta_f, double f_top, bool lal_end,
                            SpinTaylorRow* row) {
    *row = SpinTaylorRow{};
    const double total = m1 + m2, a = m1 / total, b = m2 / total, eta = a * b, a2 = a * a, b2 = b * b;
    const double m_sec = total * MTSUN;
    t4_coefficients(m1, m2, row->coef);
    // the remnant: of aligned spins for f_cut, with the in-plane spins (PhenomXPFinalSpinMod 2) for the MRD angles
    {
        const double af = final_spin_aligned(eta, chi1[2], chi2[2]), mass = 1.0 - radiated_energy(eta, chi1[2], chi2[2]);
        const double delta = sqrt(fmax(1.0 - 4.0 * eta, 0.0)), qf = 0.5 * (1.0 + delta);
        const double sx = chi1[0] * a2 + chi2[0] * b2, sy = chi1[1] * a2 + chi2[1] * b2;
        const double perp = sqrt(sx * sx + sy * sy) / a2 * qf * qf;
        double afp = copysign(1.0, af) * sqrt(perp * perp + af * af);
        if (fabs(afp) > 1.0) afp = copysign(1.0, afp);
        const double ring_p = qnm_ring22(afp) / mass, damp_p = qnm_damp22(afp) / mass;
        row->final_spin = afp;
        row->x_cut = 1.0 / (PI * (qnm_ring22(af) / mass + 8.0 * qnm_damp22(af) / mass));
        row->rd_limit = ring_p - damp_p;
        row->kappa = 2.0 * PI * (qnm_damp21(afp) / mass - damp_p);
    }
    // the J frame and the state in it
    {
        const JFrame jf = j_frame(m1, m2, chi1, chi2, phi_ref, inclination, f_ref, false);
        const Rotation rk = rotation(-jf.kappa), rt = rotation(-jf.theta_j), rp = rotation(-jf.phi_j);
        auto to_j = [&](Vec3 w) { return rotate_z(rk, rotate_y(rt, rotate_z(rp, w))); };
        const Vec3 l0 = to_j({0.0, 0.0, 1.0}), s1 = to_j({a2 * chi1[0], a2 * chi1[1], a2 * chi1[2]});
        const Vec3 s2 = to_j({b2 * chi2[0], b2 * chi2[1], b2 * chi2[2]});
        const double y[9] = {l0.x, l0.y, l0.z, s1.x, s1.y, s1.z, s2.x, s2.y, s2.z};
        for (int i = 0; i < 9; ++i) row->y0[i] = y[i];
        row->alpha_off = (PI - jf.kappa) - atan2(y[1], y[0]);
        row->eps0 = jf.phi_j - PI;
        row->frame[0] = jf.kappa;
        row->frame[1] = jf.theta_j;
        row->frame[2] = jf.phi_j;
    }
    // the limits of the solve, in x = 1 / omega
    const double meco = meco_frequency(eta, chi1[2], chi2[2]);
    const double f_start = angles_start(eta, chi1[2], chi2[2], m_sec, f_min, delta_f);
    row->x_ref = 1.0 / (PI * m_sec * f_ref);
    row->x_start = 1.0 / (PI * m_sec * f_start);
    // the step of LAL's grid of gamma, from the bound of the chirp time at f_ref (XLALSimInspiralChirpTimeBound)
    {
        const double chi = fabs(fabs(chi1[2]) > fabs(chi2[2]) ? chi1[2] : chi2[2]);
        const double ms = total * MSUN * G_SI / (C_SI * C_SI * C_SI);
        const double k0 = fabs(-5.0 * ms / (256.0 * eta)), k2 = 7.43 / 2.52 + 11.0 / 3.0 * eta, k3 = (226.0 / 15.0) * chi;
        const double k4 = 3.058673 / 0.508032 + 5.429 / 0.504 * eta + 6.17 / 0.72 * eta * eta;
        const double w = cbrt(PI * G_SI * total * MSUN * f_ref) / C_SI, w2 = w * w, w8 = w2 * w2 * w2 * w2;
        const double length = k0 / w8 * (1.0 + (k2 + (k3 + k4 * w) * w) * w2);
        const double step = fmin(1.0 / fmax(4.0, exp2(ceil(log2(length)))), 0.1);
        row->shift = step * (MTSUN * total);
    }
    row->mf_ref = f_ref * MTSUN * total;
    row->gx0 = (f_min - 3.0 * delta_f) * 0.5 * MTSUN * total;
    row->top = 2.0 * f_top * m_sec + 2.0 * row->shift;
    row->meco = 1.020 * meco;
    row->dmf = delta_f * MTSUN * total;
    // LAL's rule on its first time sample (solve_side) can fail only when LAL passes the 0.5 Hz below its start of the
    // angles in less than 2 of its sample intervals. The time here is the leading order, t / M = 5 u^8 / (256 eta);
    // 8 intervals leave a factor 4 for the higher orders. With lal_end, the place where LAL restarts its integration for
    // the end of the inspiral (spintaylor_end) depends on the samples of its backward integration only when that has
    // fewer than 11; 44 intervals from f_ref leave the same factor. Where neither can happen, side 0 ends at the start of
    // the angles (nothing reads the nodes below it), or 2% below f_ref when f_ref is there, so that the side has a length.
    {
        const double x_stop = 1.0 / (PI * m_sec * (f_start - 0.5)), u_stop = cbrt(x_stop), u_start = cbrt(row->x_start);
        const double u_ref = cbrt(row->x_ref), s4 = (u_stop * u_stop) * (u_stop * u_stop);
        const double f4 = (u_start * u_start) * (u_start * u_start), r4 = (u_ref * u_ref) * (u_ref * u_ref);
        const double dt = 5.0 * PI * row->x_cut, lead = 5.0 / (256.0 * eta);
        const bool sure = lead * (s4 * s4 - f4 * f4) >= 8.0 * dt
                       || fabs(f_ref - f_start) < 1.1920929e-7;     // f_ref at the start: LAL has no backward solve
        row->rule = !sure;
        row->back = lal_end && !(lead * (s4 * s4 - r4 * r4) >= 44.0 * dt);
        row->x_lo = row->rule || row->back ? x_stop : 1.0 / (PI * m_sec * fmin(f_start, 0.98 * f_ref));
    }
    // The route: the MSA angles where one of LAL's stopping tests fails at f_ref (the energy test, or d omega / dt that
    // does not rise along the solution), or where f_ref is below LAL's flow or the end of its backward solve is not a
    // frequency (LAL has an error there). solve_side has LAL's other rule, which needs the solution.
    {
        double y[10], y2[10], f[10], p0, p1;
        for (int i = 0; i < 9; ++i) y[i] = row->y0[i];
        y[9] = 0.0;
        const Consts k = consts_of(row->coef, y);
        const double u = cbrt(row->x_ref), sgn = y[2] >= 0.0 ? 1.0 : -1.0, h = -1e-5 * u;
        rhs(consts_ref(k), u, log(u), y, sgn, f, &p0);
        for (int i = 0; i < 10; ++i) y2[i] = y[i] + h * f[i];
        const double u2 = u + h;
        rhs(consts_ref(k), u2, log(u2), y2, sgn, f, &p1);
        // d omega / dt ~ u^-18 P: its value a short way along the solution against its value here
        const double ratio = u / u2, r2 = ratio * ratio, r4 = r2 * r2, r8 = r4 * r4, r18 = r8 * r8 * r2;
        const double flow = 0.5 * (f_min - 3.0 * delta_f);
        row->msa = !(f_ref >= flow) || !(f_start > 0.5) || energy(row->coef, u, y) < 0.0 || !(p1 * r18 > p0);
    }
}

// ------------------------------------------------------------------------------------------------------ the solve
// The nodes of a source: for each side, the start u of each node, its values (NODE) and its time (NODE_T), in memory
// that the caller gives. Side 1 has TAIL_NODES more nodes than its solve, for the end of the inspiral.
struct NodeSlots {
    double* u[2];
    double* c[2];
    double* t[2];
    int capacity;           // the nodes of a slot
};

enum { VALID = 0, NO_SOLVE = 1, FULL = 2, FAILED = 3 };

struct SideResult {
    int count;              // the nodes
    int status;             // VALID, NO_SOLVE (LAL takes the MSA angles), FULL or FAILED
    double u_end;           // the end of the solution: below the start of the angles, the energy root, or f_cut
    double u_ref;
    double t_end;           // the time at u_end from f_ref, in units of the total mass
    double last;            // side 1: the index of the last time sample (dt = 0.5 / f_cut), LAL's after spintaylor_end
};

// The pair 5(4) of Tsitouras: its stages, its error weights and its dense output. The coefficient of theta^(j + 1)
// of component i of the dense output is h sum_s D[s][j] k[s][i] for j = 1..3, and h k[0][i] for j = 0.
struct Tsitouras {
    double a[7][6], c[7], e[7], d[7][3];
};

#define GWSL_TSITOURAS                                                                                                \
    {{{0, 0, 0, 0, 0, 0},                                                                                              \
      {0.161, 0, 0, 0, 0, 0},                                                                                          \
      {-0.008480655492356989, 0.335480655492357, 0, 0, 0, 0},                                                          \
      {2.8971530571054935, -6.359448489975075, 4.3622954328695815, 0, 0, 0},                                           \
      {5.325864828439257, -11.748883564062828, 7.4955393428898365, -0.09249506636175525, 0, 0},                        \
      {5.86145544294642, -12.92096931784711, 8.159367898576159, -0.071584973281401, -0.028269050394068383, 0},         \
      {0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.2900695154360807, 2.324710524099774}},     \
     {0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0},                                                           \
     {0.0017800110522257773, 0.0008164344596567463, -0.007880878010261994, 0.1447110071732629, -0.5823571654525552,    \
      0.45808210592918686, -1.0 / 66.0},                                                                               \
     {{-2.763706197274826, 2.9132554618219126, -1.0530884977290216},                                                   \
      {0.13169999999999998, -0.2234, 0.1017},                                                                          \
      {3.930296236894751, -5.941033872131505, 2.490627285651253},                                                      \
      {-12.411077166933676, 30.338188630282318, -16.548102889244902},                                                  \
      {37.50931341651104, -88.1789048947664, 47.37952196281928},                                                       \
      {-27.896526289197286, 65.09189467479368, -34.87065786149661},                                                    \
      {1.5, -4.0, 2.5}}}

// The table in the constant memory of the GPU, and in ordinary memory for the CPU
#ifdef __CUDACC__
__constant__ const Tsitouras TSITOURAS_DEVICE = GWSL_TSITOURAS;
#endif
inline const Tsitouras TSITOURAS_HOST = GWSL_TSITOURAS;

GWSL_HD const Tsitouras& tsitouras() {
#ifdef __CUDA_ARCH__
    return TSITOURAS_DEVICE;
#else
    return TSITOURAS_HOST;
#endif
}

// The words of the memory of one solve: the 7 stage vectors, the constants and d t / d u of the stages. On the GPU they
// are the lane's words of the block's shared memory, one word for each lane of a warp apart, so that a load of a stage
// does not wait for the cache of the local memory.
constexpr int LANE_WORDS = 70 + N_CONSTS + 7;

// The solve of one side of a source, to its slot. tol: the absolute tolerance of a step, for every component. K: the
// precision of the right-hand side, the sums of the stages, the error estimate and the dense output of l and G (float
// on the GPU, whose double-precision pipe is narrow); the state, u, the step and the time are double precision. lane: the
// LANE_WORDS words of the solve, `stride` apart (a value of precision K in the first half of its word).
template <class K = double>
GWSL_HD SideResult solve_side(const SpinTaylorRow& row, int side, double tol, const NodeSlots& slots, double* lane,
                              int stride) {
    constexpr bool single = sizeof(K) == sizeof(float);
    const Tsitouras& ts = tsitouras();
    const double* c = row.coef;
    double* node_u = slots.u[side];
    double* node_c = slots.c[side];
    double* node_t = slots.t[side];
    const int capacity = slots.capacity - (side == 1 ? TAIL_NODES : 0);     // the nodes of the tail follow side 1's
    double y[10], w[10];
    K f[10], ft;
    auto k = [&](int st, int i) -> K& { return *reinterpret_cast<K*>(lane + (long)(st * 10 + i) * stride); };
    double* cm = lane + 70L * stride;
    double* kt = lane + (70L + N_CONSTS) * stride;  // d t / d u of the stages: no stage needs the time, so it is a sum
                                                    // of these at an accepted step
    for (int i = 0; i < 9; ++i) y[i] = row.y0[i];
    y[9] = 0.0;
    {
        const Consts v = consts_of(c, y);
        const double* q = reinterpret_cast<const double*>(&v);
        for (int i = 0; i < N_CONSTS; ++i) *reinterpret_cast<K*>(cm + (long)i * stride) = (K)q[i];
    }
    const ConstsRef<K> kc = {cm, stride};
    // the right-hand side at (u, the state x), in the precision K
    auto call_rhs = [&](double at, K log_at, const double* x, double chart) {
        K xk[10];
        for (int i = 0; i < 10; ++i) xk[i] = (K)x[i];
        rhs<K>(kc, (K)at, log_at, xk, (K)chart, f, nullptr, &ft);
    };
    double s = y[2] >= 0.0 ? 1.0 : -1.0;
    double u = cbrt(row.x_ref);
    const double u_stop = cbrt(side == 0 ? row.x_lo : row.x_cut), inv_tol = 1.0 / tol;
    double lu = log(u), iu = 1.0 / u;
    call_rhs(u, (K)lu, y, s);
    for (int i = 0; i < 10; ++i) k(0, i) = f[i];
    kt[0] = ft;
    SideResult r = {0, VALID, u_stop, u, 0.0, 0.0};
    double t = 0.0, hu = 0.0;
    bool crossed = false;
    // the first step: a part of a radian of the fastest rotation, as an accepted step of this tolerance has
    double h;
    {
        const double s1s = y[3] * y[3] + y[4] * y[4] + y[5] * y[5], s2s = y[6] * y[6] + y[7] * y[7] + y[8] * y[8];
        double g[9];
        for (int i = 0; i < 9; ++i) g[i] = (double)f[i];
        const double d0 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        const double d1 = (g[3] * g[3] + g[4] * g[4] + g[5] * g[5]) / (s1s + 1e-300);
        const double d2 = (g[6] * g[6] + g[7] * g[7] + g[8] * g[8]) / (s2s + 1e-300);
        h = (side == 0 ? 4.75 : -4.75) * exp(0.2 * log(tol)) / sqrt(fmax(d0, fmax(d1, d2)));
    }
    for (;;) {
        const bool last = !(fabs(h) < fabs(u_stop - u));
        hu = last ? u_stop - u : h;
        // log(u) at the six stages by the series of log(1 + z) (|z| is some percent): the six polynomials side by side
        const double z = hu * iu;
        K zs[6], ls[6];
        for (int st = 0; st < 6; ++st) {
            zs[st] = (K)(ts.c[st + 1] * z);
            ls[st] = K(1.0 / 7) - zs[st] * K(1.0 / 8);
        }
        for (int q = 6; q >= 1; --q)
            for (int st = 0; st < 6; ++st) ls[st] = K(1.0 / q) - zs[st] * ls[st];
        for (int st = 1; st < 7; ++st) {
            // the sum of a stage: one term of every component, then the next term (no chain within a component)
            K a[10];
            for (int i = 0; i < 10; ++i) a[i] = (K)ts.a[st][0] * k(0, i);
            for (int j = 1; j < st; ++j)
                for (int i = 0; i < 10; ++i) a[i] += (K)ts.a[st][j] * k(j, i);
            for (int i = 0; i < 10; ++i) w[i] = y[i] + hu * (double)a[i];
            call_rhs(u + ts.c[st] * hu, (K)lu + zs[st - 1] * ls[st - 1], w, s);
            for (int i = 0; i < 10; ++i) k(st, i) = f[i];
            kt[(long)st * stride] = (double)ft;
        }
        K e[10];
        for (int i = 0; i < 10; ++i) e[i] = (K)ts.e[0] * k(0, i);
        for (int j = 1; j < 7; ++j)
            for (int i = 0; i < 10; ++i) e[i] += (K)ts.e[j] * k(j, i);
        K err = 0;
        for (int i = 0; i < 10; ++i) {
            const K ae = e[i] < 0 ? -e[i] : e[i];
            err = err > ae ? err : ae;
        }
        const double norm = fabs(hu) * (double)err * inv_tol;
        const bool finite = norm == norm && norm < 1e300;
        // 0.9 norm^(-1/5) in [0.2, 5]: single precision is enough for the length of a step
        float factor = 0.2f;
        if (finite) factor = fminf(5.0f, fmaxf(0.2f, 0.9f * expf(-0.2f * logf((float)norm + 1e-30f))));
        if (finite && norm <= 1.0) {
            if (r.count >= capacity) {
                r.status = slots.capacity >= MAX_CAPACITY ? FAILED : FULL;
                break;
            }
            // the node of this step: l and G in the chart of the step (in the precision K), and the time
            double* n = node_c + (long)r.count * NODE;
            node_u[r.count] = u;
            n[0] = 1.0 / hu;
            n[1] = s;
            {
                K d[4][3], k0[4];
                double dt[3];
                const double kt0 = kt[0];
                for (int q = 0; q < 4; ++q) {
                    k0[q] = k(0, q < 3 ? q : 9);
                    for (int j = 0; j < 3; ++j) d[q][j] = (K)ts.d[0][j] * k0[q];
                }
                for (int j = 0; j < 3; ++j) dt[j] = ts.d[0][j] * kt0;
                for (int st = 1; st < 7; ++st) {
                    for (int q = 0; q < 4; ++q) {
                        const K v = k(st, q < 3 ? q : 9);
                        for (int j = 0; j < 3; ++j) d[q][j] += (K)ts.d[st][j] * v;
                    }
                    for (int j = 0; j < 3; ++j) dt[j] += ts.d[st][j] * kt[(long)st * stride];
                }
                for (int q = 0; q < 4; ++q) {
                    double* o = n + 2 + 5 * q;
                    o[0] = y[q < 3 ? q : 9];
                    o[1] = single ? hu * (double)k0[q] : hu * (0.9999999999999998 * (double)k0[q]);
                    for (int j = 0; j < 3; ++j) o[2 + j] = hu * (double)d[q][j];
                }
                double* o = node_t + (long)r.count * NODE_T;
                o[0] = t;
                o[1] = hu * (0.9999999999999998 * kt0);
                for (int j = 0; j < 3; ++j) o[2 + j] = hu * dt[j];
                for (int i = 0; i < 6; ++i) o[5 + i] = y[3 + i];    // the spins at the start of the node
            }
            // the time at the end of the step: the quartic of the node at 1, so that the nodes join
            const double* nt = node_t + (long)r.count * NODE_T;
            const double t_new = t + ((nt[1] + nt[2]) + (nt[3] + nt[4]));
            ++r.count;
            if (side == 1 && energy(c, u + hu, w) < 0.0) {      // the energy test fails in this step
                crossed = true;
                break;
            }
            if (last) {
                r.t_end = t_new;
                break;
            }
            // to the other chart when l is 30 degrees into the other hemisphere
            if (s * w[2] < -0.5) {
                w[9] -= 2.0 * s * atan2(w[1], w[0]);
                f[9] *= -(1.0 + s * w[2]) / (1.0 - s * w[2]);
                s = -s;
            }
            u += hu;
            iu = 1.0 / u;
            lu = log(u);
            t = t_new;
            for (int i = 0; i < 10; ++i) {
                y[i] = w[i];
                k(0, i) = f[i];     // f holds stage 7, the derivative at the new state
            }
            kt[0] = (double)ft;
        }
        h = hu * (double)factor;
        if (!(fabs(h) > 1e-13 * u)) {
            r.status = FAILED;
            break;
        }
    }
    if (crossed) {
        // The root of the energy test in this step, on the dense output: secant steps kept in their bracket. The result
        // is the iterate with the smallest value, since a step after convergence can be a bad one. The root gives only
        // the count of LAL's time samples, so 6 steps are enough.
        double co[9][4];
        for (int i = 0; i < 9; ++i) {
            co[i][0] = hu * (0.9999999999999998 * (double)k(0, i));
            for (int j = 1; j < 4; ++j) {
                double v = 0.0;
                for (int st = 0; st < 7; ++st) v += ts.d[st][j - 1] * (double)k(st, i);
                co[i][j] = hu * v;
            }
        }
        double a = 0.0, b = 1.0, fa = energy(c, u, y), fb = energy(c, u + hu, w);
        double best = 1.0, f_best = fabs(fb);
        for (int it = 0; it < 6; ++it) {
            double th = b - fb * (b - a) / (fb - fa);
            if (!(th > fmin(a, b) && th < fmax(a, b))) th = 0.5 * (a + b);
            double yt[9];
            for (int i = 0; i < 9; ++i) yt[i] = y[i] + th * (co[i][0] + th * (co[i][1] + th * (co[i][2] + th * co[i][3])));
            const double ft2 = energy(c, u + th * hu, yt);
            if (fabs(ft2) < f_best) {
                f_best = fabs(ft2);
                best = th;
            }
            if (ft2 * fb < 0.0) {
                a = b;
                fa = fb;
            } else {
                fa *= 0.5;
            }
            b = th;
            fb = ft2;
        }
        r.u_end = u + best * hu;
        const double* nt = node_t + (long)(r.count - 1) * NODE_T;
        r.t_end = nt[0] + best * (nt[1] + best * (nt[2] + best * (nt[3] + best * nt[4])));
    }
    // LAL's other rule for the MSA angles: its first time sample must be at or below its start of the angles. LAL has
    // backward samples at -k dt (dt = 10 fine steps) down to its stop frequency, and the stitch with the forward series
    // drops k = 0 and 1, so the SpinTaylor angles need a sample k >= 2 between the start of the angles and the stop.
    // This concerns heavy sources, and f_ref near f_min / 2. The test is on the times of this side's own nodes.
    if (side == 0 && r.status == VALID && row.rule) {
        const double dt = 5.0 * PI * row.x_cut, u_start = cbrt(row.x_start), k0 = floor(-r.t_end / dt);
        int j = r.count - 1;
        while (j > 0 && node_u[j] > u_start) --j;
        const double *a = node_t + (long)j * NODE_T, th = (u_start - node_u[j]) * node_c[(long)j * NODE];
        const double t_start = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4])));
        if (!(k0 >= 2.0 && -t_start <= k0 * dt)) r.status = NO_SOLVE;
    }
    // LAL's last time sample, until spintaylor_end finds it: the last before the root of the test
    if (side == 1) r.last = ceil(r.t_end / (0.5 * PI * row.x_cut)) - 1.0;
    return r;
}

// The solve with its words in the memory of the caller's thread
template <class K = double>
GWSL_HD SideResult solve_side(const SpinTaylorRow& row, int side, double tol, const NodeSlots& slots) {
    double lane[LANE_WORDS];
    return solve_side<K>(row, side, tol, slots, lane, 1);
}

// ----------------------------------------------------------------------------------- LAL's end of the inspiral angles
// LAL ends its time samples with the step of its integrator in which one of its stopping tests fails (the energy
// test, as a rule): it keeps the samples up to the end of that step, which passes the root of the test. Near that root
// the frequency rises steeply, and the steps are short, but a sample that falls between the root and the end of the
// step is LAL's last sample, and moves its end of the inspiral angles up by 5 to 20% in frequency. Whether there is
// such a sample depends on where LAL's steps fall, so it is found here with LAL's own integration of that part.
//
// LAL integrates in time with GSL's Runge-Kutta-Fehlberg 4(5) and its standard control (absolute and relative
// tolerances 1e-12), and samples the solution every 5 / f_cut from f_ref, forward and backward (XLALSimInspiral-
// SpinTaylorPNEvolveOrbit). It joins the two series and integrates again, with samples every dt = 0.5 / f_cut, from
// one of the last ten samples (IMRPhenomX_InspiralAngles_SpinTaylor). spintaylor_end finds that sample from the ends of
// the two sides of the solve, takes the state there from the nodes, and runs LAL's integration from it, step for step
// as ripple has it (SpinTaylor_PN.py): the variables are LAL's, phi, omega, LNhat, S1, S2 and E1 in the frame of L at
// f_ref, since the control of the steps takes the error of every component. The samples of the first integrations are
// counted from the root of the test, unless a sample lies so close past it that LAL's last step there may reach it:
// then that integration is run too.

namespace lal {
constexpr int NY = 14;              // phi, omega, LNhat, S1, S2, E1
constexpr double TOL = 1e-12;       // LAL_ST4_ABSOLUTE_TOLERANCE = LAL_ST4_RELATIVE_TOLERANCE
constexpr int FINE_ATTEMPTS = 20000, COARSE_ATTEMPTS = 200000;
}  // namespace lal

// d y / dt of LAL's state (XLALSimInspiralSpinTaylorT4DerivativesAvg, spinO = 6), in LAL's order of the sums
GWSL_HD void lal_rhs(const double* c, const double* y, double* f) {
    using namespace t4;
    const double omega = y[1];
    const double* ln = y + 2;
    const double* s1 = y + 5;
    const double* s2 = y + 8;
    const double* e1 = y + 11;
    const double v = cbrt(omega), v2 = v * v, v11 = omega * omega * omega * v2;
    const double ls1 = ln[0] * s1[0] + ln[1] * s1[1] + ln[2] * s1[2], ls2 = ln[0] * s2[0] + ln[1] * s2[1] + ln[2] * s2[2];
    const double s12 = s1[0] * s2[0] + s1[1] * s2[1] + s1[2] * s2[2];
    const double s1s = s1[0] * s1[0] + s1[1] * s1[1] + s1[2] * s1[2], s2s = s2[0] * s2[0] + s2[1] * s2[1] + s2[2] * s2[2];
    const double wspin6 = c[W6_S1O] * ls1 + c[W6_S2O] * ls2 + c[W6_S1OS2O] * ls1 * ls2 + c[W6_S1S2] * s12
                        + c[W6_S1S1] * s1s + c[W6_S2S2] * s2s + c[W6_S1OS1O] * ls1 * ls1 + c[W6_S2OS2O] * ls2 * ls2;
    const double wspin5 = c[W5_S1O] * ls1 + c[W5_S2O] * ls2;
    const double wspin4 = c[W4_S1S2] * s12 + c[W4_S1OS2O] * ls1 * ls2 + c[W4_S1S1] * s1s + c[W4_S2S2] * s2s
                        + c[W4_S1OS1O] * ls1 * ls1 + c[W4_S2OS2O] * ls2 * ls2;
    const double wspin3 = c[W3_S1O] * ls1 + c[W3_S2O] * ls2;
    const double* w = c + W;
    f[1] = c[W_NEWT] * v11
         * (w[0] + v * (w[1] + v * (w[2] + v * (w[3] + wspin3 + v * (w[4] + wspin4 + v * (w[5] + wspin5
            + v * (w[6] + wspin6 + c[W_LOG] * log(v) + v * w[7])))))));
    const double omega2 = omega * omega, v5 = omega * v2, v7 = omega2 * v, v8 = omega2 * v2;
    const double c1[3] = {ln[1] * s1[2] - ln[2] * s1[1], ln[2] * s1[0] - ln[0] * s1[2], ln[0] * s1[1] - ln[1] * s1[0]};
    const double c2[3] = {ln[1] * s2[2] - ln[2] * s2[1], ln[2] * s2[0] - ln[0] * s2[2], ln[0] * s2[1] - ln[1] * s2[0]};
    const double c12[3] = {s1[1] * s2[2] - s1[2] * s2[1], s1[2] * s2[0] - s1[0] * s2[2], s1[0] * s2[1] - s1[1] * s2[0]};
    const double a1l = c[S1D3] * v5, a2l = c[S2D3] * v5, a1nnl = c[S1D5] * v7, a2nnl = c[S2D5] * v7;
    const double b1 = -1.5 * ls2, b2 = -1.5 * ls1;
    const double q1 = omega2 * c[S1D4_QM] * ls1, q2 = omega2 * c[S2D4_QM] * ls2;
    const double n1 = c[S1D6_S1O] * ls1 + c[S1D6_S2O] * ls2, n2 = c[S2D6_S1O] * ls1 + c[S2D6_S2O] * ls2;
    const double r1 = v8 * (c[S1D6_QM] * ls1), r2 = v8 * (c[S2D6_QM] * ls2);
    double dl[3];
    for (int i = 0; i < 3; ++i) {
        const double d1l = a1l * c1[i], d2l = a2l * c2[i];
        const double d1nl = omega2 * (-0.5 * c12[i] + b1 * c1[i]) + q1 * c1[i];
        const double d2nl = omega2 * (0.5 * c12[i] + b2 * c2[i]) + q2 * c2[i];
        const double d1nnl = a1nnl * c1[i], d2nnl = a2nnl * c2[i];
        const double d1n3l = v8 * (-c[S1D6_S2] * c12[i] + n1 * c1[i]) + r1 * c1[i];
        const double d2n3l = v8 * (c[S2D6_S1] * c12[i] + n2 * c2[i]) + r2 * c2[i];
        f[5 + i] = ((d1l + d1nl) + d1nnl) + d1n3l;
        f[8 + i] = ((d2l + d2nl) + d2nnl) + d2n3l;
        double d = -(d1l + d2l);
        d = d + (-(d1nl + d2nl));
        d = d - (d1nnl + d2nnl);
        dl[i] = d - (d1n3l + d2n3l);
    }
    const double l0 = c[ETA] / v, lmag = l0 + l0 * v2 * c[L_1PN];
    for (int i = 0; i < 3; ++i) dl[i] = dl[i] / lmag;
    const double om[3] = {ln[1] * dl[2] - ln[2] * dl[1], ln[2] * dl[0] - ln[0] * dl[2], ln[0] * dl[1] - ln[1] * dl[0]};
    f[2] = om[1] * ln[2] - om[2] * ln[1];
    f[3] = om[2] * ln[0] - om[0] * ln[2];
    f[4] = om[0] * ln[1] - om[1] * ln[0];
    f[11] = om[1] * e1[2] - om[2] * e1[1];
    f[12] = om[2] * e1[0] - om[0] * e1[2];
    f[13] = om[0] * e1[1] - om[1] * e1[0];
    const double k1 = c[OMEGA_SHIFT_S1], k2 = c[OMEGA_SHIFT_S2];
    const double shift = -0.25 * (k1 * k1 * (s1s - ls1 * ls1) + k2 * k2 * (s2s - ls2 * ls2) + 2.0 * k1 * k2 * (s12 - ls1 * ls2));
    f[0] = omega * (1.0 + omega * omega * shift);
}

// LAL's energy test (XLALSimInspiralSpinTaylorStoppingTest): the PN series of d E / d omega without its factor
GWSL_HD double lal_energy_test(const double* c, const double* y) {
    using namespace t4;
    const double* ln = y + 2;
    const double* s1 = y + 5;
    const double* s2 = y + 8;
    const double v = cbrt(y[1]);
    const double ls1 = ln[0] * s1[0] + ln[1] * s1[1] + ln[2] * s1[2], ls2 = ln[0] * s2[0] + ln[1] * s2[1] + ln[2] * s2[2];
    const double s12 = s1[0] * s2[0] + s1[1] * s2[1] + s1[2] * s2[2];
    const double s1s = s1[0] * s1[0] + s1[1] * s1[1] + s1[2] * s1[2], s2s = s2[0] * s2[0] + s2[1] * s2[1] + s2[2] * s2[2];
    const double e6 = c[E6_S1S2] * s12 + c[E6_S1OS2O] * ls1 * ls2 + c[E6_S1S1] * s1s + c[E6_S2S2] * s2s
                    + c[E6_S1OS1O] * ls1 * ls1 + c[E6_S2OS2O] * ls2 * ls2;
    const double e5 = c[E5_S1O] * ls1 + c[E5_S2O] * ls2;
    const double e4 = c[E4_S1S2] * s12 + c[E4_S1OS2O] * ls1 * ls2 + c[E4_S1S1] * s1s + c[E4_S2S2] * s2s
                    + c[E4_S1OS1O] * ls1 * ls1 + c[E4_S2OS2O] * ls2 * ls2;
    const double e3 = c[E3_S1O] * ls1 + c[E3_S2O] * ls2;
    const double* e = c + E;
    return 2.0 + v * v * (4.0 * e[2] + v * (5.0 * (e[3] + e3) + v * (6.0 * (e[4] + e4)
                          + v * (7.0 * (e[5] + e5) + v * (8.0 * (e[6] + e6) + v * (9.0 * e[7]))))));
}

struct LalEnd {
    bool ok;            // the integration ended as LAL's does, within the attempts
    int samples;        // LAL's time samples, k dt from the start for k = 0 .. samples - 1
    double h;           // the length of the last step
};

// One step of GSL's rkf45 from y with its slope k1: the new state yn, the last stage k6, and rmax of GSL's standard
// control (gsl_odeiv_control_y_new, tolerances 1e-12) of a method of order 5. Returns false where a stage has
// omega <= 0, where LAL's derivatives fail.
GWSL_HD bool lal_step(const double* c, const double* y, const double* k1, double h, double* yn, double* k6, double* rmax) {
    using lal::NY;
    constexpr double ah0 = 1.0 / 4.0, b3[2] = {3.0 / 32.0, 9.0 / 32.0};
    constexpr double b4[3] = {1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0};
    constexpr double b5[4] = {8341.0 / 4104.0, -32832.0 / 4104.0, 29440.0 / 4104.0, -845.0 / 4104.0};
    constexpr double b6[5] = {-6080.0 / 20520.0, 41040.0 / 20520.0, -28352.0 / 20520.0, 9295.0 / 20520.0,
                              -5643.0 / 20520.0};
    constexpr double c1 = 902880.0 / 7618050.0, c3 = 3953664.0 / 7618050.0, c4 = 3855735.0 / 7618050.0;
    constexpr double c5 = -1371249.0 / 7618050.0, c6 = 277020.0 / 7618050.0;
    constexpr double ec1 = 1.0 / 360.0, ec3 = -128.0 / 4275.0, ec4 = -2197.0 / 75240.0, ec5 = 1.0 / 50.0, ec6 = 2.0 / 55.0;
    double k2[NY], k3[NY], k4[NY], k5[NY], yt[NY];
    for (int i = 0; i < NY; ++i) yt[i] = y[i] + ah0 * h * k1[i];
    bool fail = !(yt[1] > 0.0);
    lal_rhs(c, yt, k2);
    for (int i = 0; i < NY; ++i) yt[i] = y[i] + h * (b3[0] * k1[i] + b3[1] * k2[i]);
    fail = fail || !(yt[1] > 0.0);
    lal_rhs(c, yt, k3);
    for (int i = 0; i < NY; ++i) yt[i] = y[i] + h * (b4[0] * k1[i] + b4[1] * k2[i] + b4[2] * k3[i]);
    fail = fail || !(yt[1] > 0.0);
    lal_rhs(c, yt, k4);
    for (int i = 0; i < NY; ++i) yt[i] = y[i] + h * (b5[0] * k1[i] + b5[1] * k2[i] + b5[2] * k3[i] + b5[3] * k4[i]);
    fail = fail || !(yt[1] > 0.0);
    lal_rhs(c, yt, k5);
    for (int i = 0; i < NY; ++i)
        yt[i] = y[i] + h * (b6[0] * k1[i] + b6[1] * k2[i] + b6[2] * k3[i] + b6[3] * k4[i] + b6[4] * k5[i]);
    fail = fail || !(yt[1] > 0.0);
    lal_rhs(c, yt, k6);
    for (int i = 0; i < NY; ++i) yn[i] = y[i] + h * (c1 * k1[i] + c3 * k3[i] + c4 * k4[i] + c5 * k5[i] + c6 * k6[i]);
    fail = fail || !(yn[1] > 0.0);
    double r = 2.2250738585072014e-308;
    for (int i = 0; i < NY; ++i) {
        const double e = h * (ec1 * k1[i] + ec3 * k3[i] + ec4 * k4[i] + ec5 * k5[i] + ec6 * k6[i]);
        r = fmax(r, fabs(e) / fabs(lal::TOL * fabs(yn[i]) + lal::TOL));
    }
    *rmax = r;
    return !fail;
}

// LAL's integration forward from the state y (XLALSimInspiralSpinTaylorPNEvolveOrbit, XLALAdaptiveRungeKutta4Hermite),
// its first step and its samples dt apart, up to the step in which a stopping test fails, and its count of the samples:
// those before the end of that step, and none after the first above omega_end. Times in units of M.
GWSL_HD LalEnd lal_integrate(const double* c, const double* y0, double dt, double omega_end, int attempts) {
    using lal::NY;
    double y[NY], k1[NY], k6[NY], yn[NY];
    for (int i = 0; i < NY; ++i) y[i] = y0[i];
    lal_rhs(c, y, k1);
    LalEnd r = {false, 1, 0.0};
    // the stopping test at the start (d omega / dt against 0 there)
    auto stops = [&](const double* s, double ddomega) {
        const double omega = s[1];
        return omega > omega_end || lal_energy_test(c, s) < 0.0 || omega != omega || cbrt(omega) >= 1.0 || ddomega <= 0.0;
    };
    if (stops(y, k1[1])) {
        r.ok = true;
        return r;
    }
    double prev = k1[1], t = 0.0, t_old = 0.0, h = dt;
    double o_old = 0.0, d_old = 0.0, o_new = 0.0, d6 = 0.0;     // omega and its slopes in the last step (Hermite)
    bool freq = false, ended = false;
    int retries = 6;
    for (int a = 0; a < attempts; ++a) {
        double rmax;
        const bool fail = !lal_step(c, y, k1, h, yn, k6, &rmax);
        // a stage with omega <= 0: LAL's derivatives fail, and LAL tries the step again with h / 10, 6 times at most
        if (fail) {
            if (retries <= 0) {
                ended = true;
                break;
            }
            --retries;
            h /= 10.0;
            continue;
        }
        retries = 6;
        // GSL's standard control: rejection, or the next step
        double h_new = h;
        if (rmax > 1.1) {
            h_new = fmax(0.9 / pow(rmax, 1.0 / 5.0), 0.2) * h;
            if (fabs(h_new) < fabs(h) && (t + h) + h_new != t + h) {     // the step is rejected and tried again
                h = h_new;
                continue;
            }
            h_new = h;
        } else if (rmax < 0.5) {
            h_new = fmin(fmax(0.9 / pow(rmax, 1.0 / 6.0), 1.0), 5.0) * h;
        }
        // the step is taken
        o_old = y[1];
        d_old = k1[1];
        o_new = yn[1];
        d6 = k6[1];
        t_old = t;
        t = t + h;
        r.h = h;
        for (int i = 0; i < NY; ++i) y[i] = yn[i];
        lal_rhs(c, y, k1);
        const double ddomega = k1[1] - prev;
        prev = k1[1];
        freq = y[1] > omega_end;
        if (stops(y, ddomega)) {
            ended = true;
            break;
        }
        h = h_new;
    }
    if (!ended) return r;
    r.ok = true;
    // the samples before the end of the last step, at times that LAL sums up as it goes
    double tk = dt;
    while (tk < t) {
        // the first sample above omega_end, by LAL's cubic Hermite interpolation in the last step, is the last kept
        if (freq && tk >= t_old) {
            const double hs = t - t_old, th = (tk - t_old) / hs;
            const double i0 = 1.0 + th * th * (3.0 - 4.0 * th), i1 = -th * (th - 1.0), i6 = -4.0 * th * th * (th - 1.0);
            const double iend = th * th * (4.0 * th - 3.0);
            if (i0 * o_old + iend * o_new + hs * i1 * d_old + hs * i6 * d6 > omega_end) {
                ++r.samples;
                break;
            }
        }
        ++r.samples;
        tk += dt;
    }
    return r;
}

// The rotation from the J frame of a row to the frame of L at f_ref, LAL's frame of the integration
GWSL_HD Vec3 from_j(const SpinTaylorRow& row, Vec3 v) {
    return rotate_z(rotation(row.frame[2]), rotate_y(rotation(row.frame[1]), rotate_z(rotation(row.frame[0]), v)));
}

// E1 of LAL's state where l is in the J frame (unit) and the minimal-rotation angle G - s alpha is gamma: LAL's E1 is
// carried along l without a rotation about it, cos(psi) e_theta + sin(psi) e_phi with d psi / dt = -cos(beta) d alpha /
// dt = d gamma / dt, and psi = gamma + psi0
GWSL_HD Vec3 e1_of(const double* l, double gamma, double psi0) {
    const double alpha = atan2(l[1], l[0]), sb = sqrt(l[0] * l[0] + l[1] * l[1]), cb = l[2];
    const double ca = cos(alpha), sa = sin(alpha), cp = cos(gamma + psi0), sp = sin(gamma + psi0);
    return {cp * cb * ca - sp * sa, cp * cb * sa + sp * ca, -cp * sb};
}

// LAL's state at the time t from f_ref (units of M) from the nodes of the solve: the node that holds the time, then a
// step of the pair from the start of that node, whose values (and the spins kept with its time) are the state there
GWSL_HD void lal_state_at(const SpinTaylorRow& row, const NodeSlots& slots, const SideResult* r, double t, double psi0,
                          double* y) {
    const int side = t < 0.0 ? 0 : 1, count = r[side].count;
    const double* ct = slots.t[side];
    // the last node that starts at or before t (side 1) or at or after it (side 0, backward in time)
    int j = 0;
    for (int p = 1 << 20; p > 0; p >>= 1) {
        const int q = j + p;
        if (q < count && (side == 1 ? ct[(long)q * NODE_T] <= t : ct[(long)q * NODE_T] >= t)) j = q;
    }
    const double* a = ct + (long)j * NODE_T;
    double th = (t - a[0]) / ((a[1] + a[2]) + (a[3] + a[4]));
    for (int it = 0; it < 6; ++it) {
        const double v = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4]))) - t;
        const double d = a[1] + th * (2.0 * a[2] + th * (3.0 * a[3] + th * 4.0 * a[4]));
        th -= v / d;
    }
    const double* q = slots.c[side] + (long)j * NODE;
    const double u0 = slots.u[side][j], hs = th / q[0], s = q[1];
    double x[10];
    for (int i = 0; i < 3; ++i) x[i] = q[2 + 5 * i];
    for (int i = 0; i < 6; ++i) x[3 + i] = a[5 + i];
    x[9] = q[17];
    const Consts k = consts_of(row.coef, x);
    const Tsitouras& ts = tsitouras();
    double st[6][10], w[10];
    rhs<double>(consts_ref(k), u0, log(u0), x, s, st[0]);
    for (int g = 1; g < 7; ++g) {
        for (int i = 0; i < 10; ++i) {
            double sum = 0.0;
            for (int m = 0; m < g; ++m) sum += ts.a[g][m] * st[m][i];
            w[i] = x[i] + hs * sum;
        }
        if (g < 6) rhs<double>(consts_ref(k), u0 + ts.c[g] * hs, log(u0 + ts.c[g] * hs), w, s, st[g]);
    }
    const double u = u0 + hs;
    const Vec3 ln = from_j(row, {w[0], w[1], w[2]}), s1 = from_j(row, {w[3], w[4], w[5]});
    const Vec3 s2 = from_j(row, {w[6], w[7], w[8]}), e1 = from_j(row, e1_of(w, w[9] - s * atan2(w[1], w[0]), psi0));
    const double v[lal::NY] = {0.0, 1.0 / (u * u * u), ln.x, ln.y, ln.z, s1.x, s1.y, s1.z, s2.x, s2.y, s2.z,
                               e1.x, e1.y, e1.z};
    for (int i = 0; i < lal::NY; ++i) y[i] = v[i];
}

// psi of E1 (e1_of) at f_ref: LAL's E1 is the x axis of the L frame there, and G = 0 in the chart of l there
GWSL_HD double e1_psi0(const SpinTaylorRow& row) {
    const Rotation rk = rotation(-row.frame[0]), rt = rotation(-row.frame[1]), rp = rotation(-row.frame[2]);
    const Vec3 e = rotate_z(rk, rotate_y(rt, rotate_z(rp, {1.0, 0.0, 0.0})));
    const double* l = row.y0;
    const double alpha = atan2(l[1], l[0]), sb = sqrt(l[0] * l[0] + l[1] * l[1]), cb = l[2];
    const double ca = cos(alpha), sa = sin(alpha), s = l[2] >= 0.0 ? 1.0 : -1.0;
    const double et = e.x * cb * ca + e.y * cb * sa - e.z * sb, ep = -e.x * sa + e.y * ca;
    return atan2(ep, et) + s * alpha;
}

// Whether LAL's last time sample can differ from the last before the root of the energy test, so that spintaylor_end
// is needed: where the solve ends at f_cut, and where the first sample past the root lies within reach of LAL's last
// step. That reach is the step of LAL's control at the root (where rmax = 1.1), with its error estimate taken in
// LAL's variables and a phase above any that LAL's integration from its restart reaches there (a larger phase allows
// a larger error, so a longer step), times 1.5, plus 1% of a sample interval. Over 60000 sources of 10 to 500 solar
// masses LAL's last step was at most 1.06 of that step, or below 0.005 of an interval where the steps at the root are
// tiny. The sample just before the root counts too, should LAL's root fall before it. The gate passes 9 to 16% of the
// sources (posterior draws of GW231123 and GW150914, 1000 sources of the tests). h_max (or null): the step of LAL's
// control at the root, for the tests.
GWSL_HD bool spintaylor_end_needed(const SpinTaylorRow& row, const NodeSlots& slots, const SideResult* r,
                                   double* h_max = nullptr) {
    const double dt = 0.5 * PI * row.x_cut, t = r[1].t_end;
    if (h_max) *h_max = 0.0;
    if (!(r[1].u_end != cbrt(row.x_cut))) return true;      // the solve ends at f_cut
    const double k = ceil(t / dt), after = k * dt - t, before = t - (k - 1.0) * dt, margin = 1e-3 * dt;
    if (before < margin) return true;
    double y[lal::NY], k1[lal::NY], yn[lal::NY], k6[lal::NY], rmax;
    lal_state_at(row, slots, r, t, e1_psi0(row), y);
    y[0] = 12.0 * 10.0 * dt * y[1];
    lal_rhs(row.coef, y, k1);
    const double h = 0.02 * dt;
    if (!lal_step(row.coef, y, k1, h, yn, k6, &rmax) || !(rmax > 0.0 && rmax < 1e300)) return true;
    const double reach = h * pow(1.1 / rmax, 0.2);
    if (h_max) *h_max = reach;
    return after < 1.5 * reach + 0.01 * dt;
}

// LAL's last time sample, after the solve of both sides (each VALID): its index from f_ref on the grid of
// dt = 0.5 / f_cut, to r[1].last. Where LAL's integration is not reproduced (it does not end within the attempts), the
// last sample before the root of the test. h_last (or null): the length of LAL's last step, for the tests.
GWSL_HD void spintaylor_end(const SpinTaylorRow& row, const NodeSlots& slots, SideResult* r,
                            double* h_last = nullptr) {
    const double dt = 0.5 * PI * row.x_cut, coarse = 10.0 * dt, omega_end = 1.0 / row.x_cut;
    r[1].last = ceil(r[1].t_end / dt) - 1.0;
    const double psi0 = e1_psi0(row);
    // the samples of the backward and forward integrations from the ends of the sides; the backward ones count only
    // when there are few (row.back), and side 0 then ends where LAL's backward integration does
    const int nb = row.rule || row.back ? (int)fmin(floor(-r[0].t_end / coarse) + 1.0, 1e6) : 1000000;
    int nf = (int)fmax(ceil(r[1].t_end / coarse), 1.0);
    double y[lal::NY];
    LalEnd e = {false, 0, 0.0};
    int m = 0;
    for (int pass = 0; pass < 2; ++pass) {
        // LAL's stitching: it joins the backward samples (all but the first two) and the forward ones, and restarts at
        // the tenth sample from the end of the joined series (or its first)
        const int n = nb + nf - 1, copy = n - 1 - (n - 1 < 9 ? n - 1 : 9);
        m = copy >= nb - 2 ? copy - (nb - 2) : -(nb - 1 - copy);
        lal_state_at(row, slots, r, m * coarse, psi0, y);
        e = lal_integrate(row.coef, y, dt, omega_end, lal::FINE_ATTEMPTS);
        if (!e.ok || pass == 1) break;
        // a forward sample just past the root, within LAL's last steps there: LAL's forward integration decides it
        if (!(nf * coarse - r[1].t_end < 4.0 * e.h)) break;
        double y0[lal::NY];
        const Vec3 s1 = from_j(row, {row.y0[3], row.y0[4], row.y0[5]}), s2 = from_j(row, {row.y0[6], row.y0[7], row.y0[8]});
        const double v[lal::NY] = {0.0, 1.0 / row.x_ref, 0.0, 0.0, 1.0, s1.x, s1.y, s1.z, s2.x, s2.y, s2.z, 1.0, 0.0, 0.0};
        for (int i = 0; i < lal::NY; ++i) y0[i] = v[i];
        const LalEnd f = lal_integrate(row.coef, y0, coarse, omega_end, lal::COARSE_ATTEMPTS);
        if (!f.ok || f.samples == nf) break;
        nf = f.samples;
    }
    if (e.ok) r[1].last = 10.0 * m + e.samples - 1;
    if (h_last) *h_last = e.ok ? e.h : 0.0;
}

// LAL's last time sample of a source with lal_end (xphm_st_setup): spintaylor_end, where spintaylor_end_needed asks for
// it (gate) or always. The arguments are copies and the function is out of line on the CPU (GWSL_HD_OPTION), so that
// the code of the set-up without the option, and its rounding, is that of the set-up before the option.
GWSL_HD_OPTION double spintaylor_last(SpinTaylorRow row, NodeSlots slots, SideResult side0, SideResult side1, bool gate) {
    SideResult r[2] = {side0, side1};
    if (!gate || spintaylor_end_needed(row, slots, r)) spintaylor_end(row, slots, r);
    return r[1].last;
}

// --------------------------------------------------------------------------------------------- l and G at a frequency
// The nodes of a source, to read
// No arrays: a member taken by a side that is not a constant would put the struct in a GPU thread's local memory.
struct Nodes {
    const double *u0, *u1;  // the places of the nodes of each side
    const double *c0, *c1;  // their coefficients
    int count0, count1;
    int probes;             // the steps of the search: log2 of the capacity, or of the larger count
    double u_ref;           // the two sides divide here

    GWSL_HD const double* u(int side) const { return side ? u1 : u0; }
    GWSL_HD const double* c(int side) const { return side ? c1 : c0; }
    GWSL_HD int count(int side) const { return side ? count1 : count0; }
};

GWSL_HD Nodes nodes_of(const NodeSlots& s, int count0, int count1, double u_ref) {
    int probes = 0;
    while ((1 << probes) < s.capacity) ++probes;
    return {s.u[0], s.u[1], s.c[0], s.c[1], count0, count1, probes, u_ref};
}

struct Point {
    double l[3], g, s;      // l, G, the chart sign
    double dl[3];           // d l / d Mf
};

// The node of u on its side. Past the last node of a side the last quartic continues. The search has the same number
// of probes for every u.
GWSL_HD int node_index(const Nodes& n, double u, int side) {
    const double* nu = n.u(side);
    const int count = n.count(side);
    int j = 0;
    for (int p = n.probes - 1; p >= 0; --p) {
        const int t = j + (1 << p);
        if (t < count && (side == 0 ? nu[t] <= u : nu[t] >= u)) j = t;
    }
    return j;
}

GWSL_HD Point node_point_at(const Nodes& n, double u, int side, int j) {
    const double* q = n.c(side) + (long)j * NODE;
    const double th = (u - n.u(side)[j]) * q[0];
    const double slope = -(PI / 3.0) * (u * u) * (u * u) * q[0];    // d / d Mf = (d u / d Mf) (1 / h) d / d theta
    Point r;
    r.s = q[1];
    for (int i = 0; i < 3; ++i) {
        const double* a = q + 2 + 5 * i;
        r.l[i] = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4])));
        r.dl[i] = slope * (a[1] + th * (2.0 * a[2] + th * (3.0 * a[3] + th * 4.0 * a[4])));
    }
    const double* a = q + 17;
    r.g = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4])));
    return r;
}

// l and G at u = (pi Mf)^(-1/3)
GWSL_HD Point node_point(const Nodes& n, double u) {
    const int side = u > n.u_ref ? 0 : 1;
    return node_point_at(n, u, side, node_index(n, u, side));
}

GWSL_HD Point node_point_mf(const Nodes& n, double mf) {
    return node_point(n, inv_cbrt(PI * mf));
}

// a - 2 pi round(a / 2 pi)
GWSL_HD double wrap(double a) {
    return a - 2.0 * PI * rint(a * (0.5 / PI));
}

// -------------------------------------------------------------------------------- the end of the inspiral, the MRD
// What the angles need besides the nodes: the end of the inspiral angles, LAL's MRD continuation, and the table of
// its part of gamma
struct SpinTaylorHead {
    int status;
    int count[2];           // the nodes of side 0 and of side 1
    double u_ref;           // u at f_ref, or at the first sample of the tail if that is below f_ref
    double u_end, t_end;    // u and the time at the end of the solve (the root of the energy test, or f_cut)
    double last;            // the index of the last time sample (LAL's with lal_end, spintaylor_end)
    double x0;              // Mf of the first sample of the tail: the nodes above it are the spline of the tail
    double f_max, f_trans, f_switch;    // LAL's end of the inspiral angles, the start of the MRD angles and of gamma
    double alpha[3];        // alpha_MRD = -(a + b / Mf^4 + c / Mf^2)
    double beta[4];         // beta_MRD = exp(-kappa Mf) (a / Mf^2 + b / Mf^3 + c / Mf^4) + offset
    bool flat;              // cos(beta_MRD) = cos_sign
    double cos_sign;
    double F_ref, F_switch; // F = gamma up to a constant at Mf_ref + shift and at f_switch
    double q0, step, inv_step;          // the grid of the table in q = 1 / Mf^2
    double table[2 * (TABLE + 1)];      // the MRD integral at the nodes of the table, then its derivative in q
};

GWSL_HD double alpha_mrd(const SpinTaylorHead& h, double inv_mf) {
    const double i2 = inv_mf * inv_mf;
    return -(h.alpha[0] + i2 * (h.alpha[2] + i2 * h.alpha[1]));
}

GWSL_HD double cos_beta_mrd(const SpinTaylorHead& h, double kappa, double mf, double i1) {
    if (h.flat) return h.cos_sign;
    return cos(exp(-mf * kappa) * i1 * i1 * (h.beta[0] + i1 * (h.beta[1] + i1 * h.beta[2])) + h.beta[3]);
}

// The integrand of the MRD part of gamma in q = 1 / Mf^2: cos(beta) d alpha / d q (alpha_MRD is a quadratic in q). On the
// GPU cos(beta_MRD) is single precision, since the square root, exp and cos are most of the table's double-precision
// work: beta is a small term plus 0 or pi, so the cosine of the small term, with the sign. The table's values then
// differ by single-precision rounding.
GWSL_HD double mrd_integrand(const SpinTaylorHead& h, double kappa, double q) {
#ifdef __CUDA_ARCH__
    double cb;
    if (h.flat) {
        cb = h.cos_sign;
    } else {
        const float i1 = sqrtf((float)q), mf = 1.0f / i1;
        const float c = cosf(expf(-mf * (float)kappa) * i1 * i1
                             * ((float)h.beta[0] + i1 * ((float)h.beta[1] + i1 * (float)h.beta[2])));
        cb = (double)(h.beta[3] != 0.0 ? -c : c);
    }
    return -cb * (2.0 * h.alpha[1] * q + h.alpha[2]);
#else
    const double i1 = sqrt(q);
    return -cos_beta_mrd(h, kappa, 1.0 / i1, i1) * (2.0 * h.alpha[1] * q + h.alpha[2]);
#endif
}

// The MRD integral of the table at q, by the cubic Hermite interpolation of its cell
GWSL_HD double mrd_integral(const SpinTaylorHead& h, double q) {
    const double t = (q - h.q0) * h.inv_step;
    int i = (int)t;
    i = i < 0 ? 0 : i > TABLE - 1 ? TABLE - 1 : i;
    const double x = t - i, w = h.step;
    const double *v = h.table + i, *d = h.table + TABLE + 1 + i;
    const double x2 = x * x, x3 = x2 * x;
    return (2 * x3 - 3 * x2 + 1) * v[0] + (x3 - 2 * x2 + x) * w * d[0] + (-2 * x3 + 3 * x2) * v[1] + (x3 - x2) * w * d[1];
}

// F = gamma up to a constant at Mf, with u = (pi Mf)^(-1/3): G - s alpha from the nodes up to the switch frequency,
// then minus the MRD integral
GWSL_HD double gamma_F(const SpinTaylorHead& h, const Nodes& n, double mf, double u) {
    if (mf <= h.f_switch) {
        const Point p = node_point(n, u);
        return p.g - p.s * atan2(p.l[1], p.l[0]);
    }
    const double i1 = PI * (u * u * u);     // 1 / Mf
    return h.F_switch - mrd_integral(h, i1 * i1);
}

// LAL has its solution at the times j dt from f_ref, dt = 0.5 / f_cut, up to its stop, and a natural cubic spline of
// alpha and cos(beta) through these samples. f_max is one frequency step of the data below the last sample, and the MRD
// continuation attaches to the spline at 0.97 to 1.00 f_max: in the last intervals, where the natural end of the spline
// is not the solution. Here: the last TAIL samples before the root of the energy test, or LAL's last TAIL samples with
// lal_end (spintaylor_end), from the time of the nodes (the last node holds the whole step that passes the root of the
// test, so LAL's samples past the root are in it), and the spline through them with the slope of the solution at the
// first one. Below the first sample the angles come from the nodes of the solve, which LAL's spline equals there. From
// the first sample, the spline replaces the solution: TAIL_NODES nodes with the quartics of l and G through points of
// the spline.
struct TailSample {
    double x, alpha, cos_beta;  // Mf, atan2(l_y, l_x), l_z
    double dalpha, dcos_beta;   // their slopes in Mf
    double f;                   // F = G - s alpha
    double u;
    int first;                  // the node after the one that holds the sample on side 1 (0: the sample is on side 0)
};

// An interval of the spline: alpha (its value, 3 coefficients in Mf from the start of the interval), cos(beta) (the
// same), the integral of cos(beta) d alpha from the first sample to the start of the interval, and the 6 coefficients
// of that integral in the interval
constexpr int SEGMENT = 15;

struct TailSpline {
    double x[TAIL], u[TAIL];    // the knots; the last u is the end of the nodes of the tail (not below the last knot)
    double seg[TAIL - 1][SEGMENT];
    double f0;                  // F at the first sample, from the nodes
    int first;                  // the first node of the tail in the slot of side 1
};

// Sample k of the TAIL last samples of LAL's time grid
GWSL_HD TailSample tail_sample(const SpinTaylorRow& row, const SpinTaylorHead& h, const Nodes& n,
                               const NodeSlots& slots, int k) {
    const double dt = 0.5 * PI * row.x_cut;
    const double tj = (h.last - (double)(TAIL - 1 - k)) * dt;
    // The node that holds this time. Side 1: one of its last nodes, so the search goes down from the last one. Side 0
    // has the times before f_ref (f_ref is then less than TAIL samples before the end).
    const int side = tj < 0.0 ? 0 : 1;
    const double* c = slots.t[side];
    const int count = n.count(side);
    int j = 0;
    if (side == 1) {
        j = count - 1;
        while (j > 0 && c[(long)j * NODE_T] > tj) --j;
    } else {
        for (int p = n.probes - 1; p >= 0; --p) {
            const int t = j + (1 << p);
            if (t < count && c[(long)t * NODE_T] >= tj) j = t;
        }
    }
    // theta of the time in the quartic of the node: Newton steps from the chord (the time is monotonic)
    const double* a = c + (long)j * NODE_T;
    double th = (tj - a[0]) / ((a[1] + a[2]) + (a[3] + a[4]));
    for (int it = 0; it < 4; ++it) {
        const double v = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4]))) - tj;
        const double d = a[1] + th * (2.0 * a[2] + th * (3.0 * a[3] + th * 4.0 * a[4]));
        th -= v / d;
    }
    // l, its slope in Mf and G there, from the same node
    const double* q = n.c(side) + (long)j * NODE;
    const double u = n.u(side)[j] + th / q[0], slope = -(PI / 3.0) * (u * u) * (u * u) * q[0];
    double l[3], dl[3];
    for (int i = 0; i < 3; ++i) {
        const double* b = q + 2 + 5 * i;
        l[i] = b[0] + th * (b[1] + th * (b[2] + th * (b[3] + th * b[4])));
        dl[i] = slope * (b[1] + th * (2.0 * b[2] + th * (3.0 * b[3] + th * 4.0 * b[4])));
    }
    const double* b = q + 17;
    TailSample r;
    r.u = u;
    r.first = side == 1 ? j + 1 : 0;
    r.x = 1.0 / (PI * u * u * u);
    r.alpha = atan2(l[1], l[0]);
    r.cos_beta = l[2];
    r.dalpha = (l[0] * dl[1] - l[1] * dl[0]) / (l[0] * l[0] + l[1] * l[1] + 1e-300);    // aligned spins: 0, not 0 / 0
    r.dcos_beta = dl[2];
    r.f = (b[0] + th * (b[1] + th * (b[2] + th * (b[3] + th * b[4])))) - q[1] * r.alpha;
    return r;
}

// alpha (without the offset of the row), cos(beta) and their slopes in Mf at an attach frequency of the MRD
// continuation: the spline from its first sample (its end intervals continue), the nodes below it
GWSL_HD void attach_angles(const TailSpline& sp, const Nodes& n, double mf, double* alpha, double* dalpha,
                           double* cos_beta, double* dcos_beta) {
    if (mf < sp.x[0]) {
        const Point p = node_point_mf(n, mf);
        *alpha = atan2(p.l[1], p.l[0]);
        *dalpha = (p.l[0] * p.dl[1] - p.l[1] * p.dl[0]) / (p.l[0] * p.l[0] + p.l[1] * p.l[1] + 1e-300);
        *cos_beta = p.l[2];
        *dcos_beta = p.dl[2];
        return;
    }
    int i = 0;
    for (int k = 1; k < TAIL - 1; ++k) i += mf >= sp.x[k] ? 1 : 0;
    const double *q = sp.seg[i], t = mf - sp.x[i];
    *alpha = q[0] + t * (q[1] + t * (q[2] + t * q[3]));
    *dalpha = q[1] + t * (2.0 * q[2] + t * 3.0 * q[3]);
    *cos_beta = q[4] + t * (q[5] + t * (q[6] + t * q[7]));
    *dcos_beta = q[5] + t * (2.0 * q[6] + t * 3.0 * q[7]);
}

// The spline of the tail from its samples, the end of the inspiral angles and the grid of the table of gamma
GWSL_HD void tail_spline(const SpinTaylorRow& row, const TailSample* sample, TailSpline* spline, SpinTaylorHead* h) {
    TailSpline& sp = *spline;
    // alpha continues from sample to sample (LAL's unwrap); the two splines have the same matrix
    double al[TAIL], cb[TAIL], hh[TAIL - 1], sa[TAIL - 1], sc[TAIL - 1];
    for (int k = 0; k < TAIL; ++k) {
        sp.x[k] = sample[k].x;
        sp.u[k] = sample[k].u;
        cb[k] = sample[k].cos_beta;
    }
    const double* x = sp.x;
    al[0] = sample[0].alpha;
    for (int k = 1; k < TAIL; ++k) al[k] = al[k - 1] + wrap(sample[k].alpha - sample[k - 1].alpha);
    for (int i = 0; i < TAIL - 1; ++i) {
        hh[i] = x[i + 1] - x[i];
        const double r = 1.0 / hh[i];
        sa[i] = (al[i + 1] - al[i]) * r;
        sc[i] = (cb[i + 1] - cb[i]) * r;
    }
    // y'' at the samples: the slope of the solution at the first one, zero at the last one
    double ra[TAIL - 1], rc[TAIL - 1], pivot[TAIL - 1], ma[TAIL], mc[TAIL];
    ra[0] = 6.0 * (sa[0] - sample[0].dalpha);
    rc[0] = 6.0 * (sc[0] - sample[0].dcos_beta);
    pivot[0] = 1.0 / (2.0 * hh[0]);
    for (int i = 1; i < TAIL - 1; ++i) {
        const double w = hh[i - 1] * pivot[i - 1];
        pivot[i] = 1.0 / (2.0 * (hh[i - 1] + hh[i]) - w * hh[i - 1]);
        ra[i] = 6.0 * (sa[i] - sa[i - 1]) - w * ra[i - 1];
        rc[i] = 6.0 * (sc[i] - sc[i - 1]) - w * rc[i - 1];
    }
    ma[TAIL - 1] = mc[TAIL - 1] = 0.0;
    for (int i = TAIL - 2; i >= 0; --i) {
        ma[i] = (ra[i] - hh[i] * ma[i + 1]) * pivot[i];
        mc[i] = (rc[i] - hh[i] * mc[i + 1]) * pivot[i];
    }
    double cum = 0.0;
    for (int i = 0; i < TAIL - 1; ++i) {
        // y = y_i + t (b + t (c + t d)): alpha with b, c, d and cos(beta) with B, C, D
        const double w = hh[i], c = 0.5 * ma[i], C = 0.5 * mc[i];
        const double b = sa[i] - w * (0.5 * ma[i + 1] + ma[i]) * (1.0 / 3), d = (ma[i + 1] - ma[i]) / (6.0 * w);
        const double B = sc[i] - w * (0.5 * mc[i + 1] + mc[i]) * (1.0 / 3), D = (mc[i + 1] - mc[i]) / (6.0 * w);
        const double A = cb[i];
        double* q = sp.seg[i];
        q[0] = al[i];
        q[1] = b;
        q[2] = c;
        q[3] = d;
        q[4] = A;
        q[5] = B;
        q[6] = C;
        q[7] = D;
        // the integral of cos(beta) d alpha from the start of the interval: a polynomial of degree 6
        const double p1 = A * b, p2 = 0.5 * (2.0 * A * c + B * b), p3 = (3.0 * A * d + 2.0 * B * c + C * b) * (1.0 / 3);
        const double p4 = 0.25 * (3.0 * B * d + 2.0 * C * c + D * b), p5 = 0.2 * (3.0 * C * d + 2.0 * D * c);
        const double p6 = 0.5 * D * d;
        q[8] = cum;
        q[9] = p1;
        q[10] = p2;
        q[11] = p3;
        q[12] = p4;
        q[13] = p5;
        q[14] = p6;
        cum += w * (p1 + w * (p2 + w * (p3 + w * (p4 + w * (p5 + w * p6)))));
    }
    sp.f0 = sample[0].f;
    h->x0 = x[0];
    // the end of the inspiral angles: LAL's rule
    double fm = x[TAIL - 1] - row.dmf;
    if (fm > row.rd_limit) fm = row.meco;
    const double ftrans = 0.98 * fm, shift = row.shift;
    h->f_max = fm;
    h->f_trans = ftrans;
    h->f_switch = row.gx0 + (floor((ftrans - row.gx0) / shift) + 1.0) * shift;
    // The nodes of the tail go to the largest frequency that takes an angle below the MRD part. LAL's spline continues
    // its last interval past its last sample; so does the last interval here.
    {
        const double top = 1.0005 * fmax(h->f_switch, ftrans);
        if (top > x[TAIL - 1]) sp.u[TAIL - 1] = inv_cbrt(PI * top);
    }
    // The nodes of the solve stay up to the one that holds the first sample. A first sample below f_ref: side 1 is the
    // tail alone, and the two sides divide at that sample.
    sp.first = sample[0].first;
    if (sp.first == 0) h->u_ref = sp.u[0];
    // the grid of the table of the MRD part of gamma: TABLE cells in q = 1 / Mf^2
    const double top = fmax(row.top, 1.001 * h->f_switch);
    const double q0 = 1.0 / (h->f_switch * h->f_switch), step = (1.0 / (top * top) - q0) / TABLE;
    h->q0 = q0;
    h->step = step;
    h->inv_step = 1.0 / step;
}

// alpha_MRD from alpha and its slope at 0.97 f_max and alpha at 0.99 f_max
GWSL_HD void mrd_alpha(const TailSpline& sp, const Nodes& n, SpinTaylorHead* h) {
    const double fm = h->f_max;
    double a1, da1, a3, skip;
    attach_angles(sp, n, 0.97 * fm, &a1, &da1, &skip, &skip);
    attach_angles(sp, n, 0.99 * fm, &a3, &skip, &skip, &skip);
    const double f1 = 0.97 * fm, f2 = 0.99 * fm, f1s = f1 * f1, f2s = f2 * f2, f14 = f1s * f1s, f24 = f2s * f2s;
    const double alpha1 = -a1, alpha2 = -(a1 + wrap(a3 - a1)), dalpha1 = -da1;
    const double den = 2.0 * (f1s - f2s) * (f1s - f2s);
    h->alpha[0] = (f1s * f1 * (f1 - f2) * (f1 + f2) * dalpha1 + 2.0 * (f14 - 2.0 * f1s * f2s) * alpha1 + 2.0 * f24 * alpha2)
                / den;
    h->alpha[1] = (f14 * f2s * (f1 * (f1 - f2) * (f1 + f2) * dalpha1 + 2.0 * f2s * (-alpha1 + alpha2))) / den;
    h->alpha[2] = (f1s * (f1 * (-f14 + f24) * dalpha1 + 4.0 * f24 * (alpha1 - alpha2))) / den;
}

// beta_MRD from cos(beta) at 0.97 f_max, its value and slope at 0.98 f_max, and its value at f_max
GWSL_HD void mrd_beta(const SpinTaylorRow& row, const TailSpline& sp, const Nodes& n, SpinTaylorHead* h) {
    const double fm = h->f_max, kappa = row.kappa;
    double c1, c2, dc2, cm, skip;
    attach_angles(sp, n, 0.97 * fm, &skip, &skip, &c1, &skip);
    attach_angles(sp, n, 0.98 * fm, &skip, &skip, &c2, &dc2);
    attach_angles(sp, n, fm, &skip, &skip, &cm, &skip);
    const double f1 = 0.97 * fm, f2 = 0.98 * fm, f1s = f1 * f1, f2s = f2 * f2, f14 = f1s * f1s;
    const double ef1 = exp(kappa * f1), ef2 = exp(kappa * f2);
    const bool flat = fabs(c1) > 1.0 || fabs(c2) > 1.0 || fabs(cm) > 1.0;
    const double b1 = acos(fmin(1.0, fmax(-1.0, c1))), k2 = fmin(1.0, fmax(-1.0, c2)), b2 = acos(k2);
    const double arg = 1.0 - k2 * k2, db2 = -dc2 / sqrt(arg <= 0.0 ? 1.0 : arg);
    const double off = cm < 0.0 ? PI : 0.0, den = (f1 - f2) * (f1 - f2);
    const double a = (-(ef1 * f14 * (off - b1))
                      + ef2 * f2s * f2 * (f2 * (-f1 + f2) * db2 + (-(f2 * (3 + f2 * kappa)) + f1 * (4 + f2 * kappa)) * (off - b2)))
                   / den;
    const double b = (2 * ef1 * f14 * f2 * (off - b1)
                      + ef2 * f2s * f2 * ((f1 - f2) * f2 * (f1 + f2) * db2
                                          - (-(f2s * (2 + f2 * kappa)) + f1s * (4 + f2 * kappa)) * (off - b2)))
                   / den;
    const double cc = (-(ef1 * f14 * f2s * (off - b1))
                       + ef2 * f1 * f2s * f2s * (f2 * (-f1 + f2) * db2 + (-(f2 * (2 + f2 * kappa)) + f1 * (3 + f2 * kappa)) * (off - b2)))
                    / den;
    h->beta[0] = flat ? 0.0 : a;
    h->beta[1] = flat ? 0.0 : b;
    h->beta[2] = flat ? 0.0 : cc;
    h->beta[3] = flat ? 0.0 : off;
    h->flat = flat;
    h->cos_sign = cm < 0.0 ? -1.0 : 1.0;
}

// Point p of the tail (p < TAIL_POINTS): l and G of the spline there, G in the chart s = +1. The angles take alpha
// from the direction of (l_x, l_y) only, so these are cos(alpha), sin(alpha). Each interval of the spline has 4 steps of
// equal length in u; the nodes share their end points.
GWSL_HD void tail_point(const TailSpline& sp, int p, double* v) {
    const int i = p == TAIL_POINTS - 1 ? TAIL - 2 : p / 4, r = p - i * 4;
    const double u = sp.u[i] + (sp.u[i + 1] - sp.u[i]) * (r * 0.25);
    const double *q = sp.seg[i], t = 1.0 / (PI * u * u * u) - sp.x[i];
    const double alpha = q[0] + t * (q[1] + t * (q[2] + t * q[3])), cb = q[4] + t * (q[5] + t * (q[6] + t * q[7]));
    const double f = sp.f0 - (q[8] + t * (q[9] + t * (q[10] + t * (q[11] + t * (q[12] + t * (q[13] + t * q[14]))))));
    v[0] = cos(alpha);
    v[1] = sin(alpha);
    v[2] = cb;
    v[3] = f + alpha;
}

// A node from 5 points of equal distance in u of its 4 values (l_x, l_y, l_z, G): 1 / h, the chart s = +1, then the
// 5 coefficients of the quartic through the points of each value
GWSL_HD void fit_node(const double (*f)[4], double hu, double* n) {
    n[0] = 1.0 / hu;
    n[1] = 1.0;
    for (int q = 0; q < 4; ++q) {
        const double f0 = f[0][q], f1 = f[1][q], f2 = f[2][q], f3 = f[3][q], f4 = f[4][q];
        double* o = n + 2 + 5 * q;
        o[0] = f0;
        o[1] = (-25.0 * f0 + 48.0 * f1 - 36.0 * f2 + 16.0 * f3 - 3.0 * f4) * (1.0 / 3);
        o[2] = (70.0 * f0 - 208.0 * f1 + 228.0 * f2 - 112.0 * f3 + 22.0 * f4) * (1.0 / 3);
        o[3] = (-80.0 * f0 + 288.0 * f1 - 384.0 * f2 + 224.0 * f3 - 48.0 * f4) * (1.0 / 3);
        o[4] = (32.0 * f0 - 128.0 * f1 + 192.0 * f2 - 128.0 * f3 + 32.0 * f4) * (1.0 / 3);
    }
}

// F at the switch frequency and at the reference, from the nodes (a reference above the switch frequency: from the
// table)
GWSL_HD void spintaylor_ends(const SpinTaylorRow& row, const Nodes& n, SpinTaylorHead* h) {
    const Point p = node_point_mf(n, h->f_switch);
    h->F_switch = p.g - p.s * atan2(p.l[1], p.l[0]);
    const double mf = row.mf_ref + row.shift;
    if (mf > h->f_switch) {
        h->F_ref = h->F_switch - mrd_integral(*h, 1.0 / (mf * mf));
    } else {
        const Point r = node_point_mf(n, mf);
        h->F_ref = r.g - r.s * atan2(r.l[1], r.l[0]);
    }
}

// The end of the inspiral angles, the MRD continuation and the table of gamma of a source after its solve; h has
// the status, the counts of the nodes, u_ref, u_end and t_end of the solve
GWSL_HD void spintaylor_table(const SpinTaylorRow& row, const NodeSlots& slots, SpinTaylorHead* h) {
    Nodes n = nodes_of(slots, h->count[0], h->count[1], h->u_ref);
    TailSample sample[TAIL];
    TailSpline sp;
    for (int k = 0; k < TAIL; ++k) sample[k] = tail_sample(row, *h, n, slots, k);
    tail_spline(row, sample, &sp, h);
    mrd_alpha(sp, n, h);
    mrd_beta(row, sp, n, h);
    // the nodes of the tail, after the nodes of side 1 that are below its first sample
    double point[TAIL_POINTS][4];
    for (int p = 0; p < TAIL_POINTS; ++p) tail_point(sp, p, point[p]);
    for (int k = 0; k < TAIL_NODES; ++k) {
        const double hu = sp.u[k + 1] - sp.u[k];
        slots.u[1][sp.first + k] = sp.u[k];
        fit_node(point + 4 * k, hu, slots.c[1] + (long)(sp.first + k) * NODE);
    }
    h->count[1] = sp.first + TAIL_NODES;
    n = nodes_of(slots, h->count[0], h->count[1], h->u_ref);
    // the table of the MRD integral: Gauss-Legendre with 4 points in each cell, and the integrand at its nodes
    constexpr double gx[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
    constexpr double gw[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
    double sum = 0.0;
    for (int i = 0; i <= TABLE; ++i) {
        h->table[i] = sum;
        h->table[TABLE + 1 + i] = mrd_integrand(*h, row.kappa, h->q0 + i * h->step);
        if (i == TABLE) break;
        double cell[4];
        for (int r = 0; r < 4; ++r)
            cell[r] = 0.5 * h->step * gw[r] * mrd_integrand(*h, row.kappa, h->q0 + (i + 0.5 + 0.5 * gx[r]) * h->step);
        sum += (cell[0] + cell[1]) + (cell[2] + cell[3]);
    }
    spintaylor_ends(row, n, h);
}

// alpha, cos(beta) and epsilon at the angle frequency mf (the Mf of a mode with m' times 2 / m')
GWSL_HD void spintaylor_angles(const SpinTaylorRow& row, const SpinTaylorHead& h, const Nodes& n, double mf,
                               double* alpha, double* cos_beta, double* epsilon) {
    const double u = inv_cbrt(PI * mf), inv_mf = 1.0 / mf;
    if (mf < h.f_trans) {
        const Point p = node_point(n, u);
        *alpha = atan2(p.l[1], p.l[0]) + row.alpha_off;
        *cos_beta = p.l[2];
    } else {
        *alpha = alpha_mrd(h, inv_mf) + row.alpha_off;
        *cos_beta = cos_beta_mrd(h, row.kappa, mf, inv_mf);
    }
    // gamma on LAL's grid, at mf + shift: u there, (1 + d / mf)^(-1/3), by its series when d / mf is small
    const double d = row.shift * inv_mf;
    const double ud = d < 0.03 ? u * (1.0 - d * (1.0 / 3 - d * (2.0 / 9 - d * (14.0 / 81 - d * (35.0 / 243)))))
                               : inv_cbrt(PI * (mf + row.shift));
    *epsilon = -(gamma_F(h, n, mf + row.shift, ud) - h.F_ref) + row.eps0;
}

// ------------------------------------------------------------------------- the angles along increasing frequencies
// The likelihood evaluates the angles at the edges of its bins in increasing order: a cursor keeps the node of the last
// place of each side, so that the next is found by a step or two rather than a search, and l and G are evaluated
// without the derivatives of l. The node is the one that node_index gives.
struct NodeCursor {
    int side[2];
};

GWSL_HD NodeCursor node_cursor(const Nodes& n) {
    return {{n.count(0) - 1, 0}};
}

// A cursor that finds its first node by the search: for a single place (a GPU thread a frequency)
GWSL_HD NodeCursor node_cursor_unset() {
    return {{-1, -1}};
}

struct NodeValue {
    double l[3], g, s;
};

GWSL_HD NodeValue node_value(const Nodes& n, double u, NodeCursor* cursor) {
    const int side = u > n.u_ref ? 0 : 1;
    const double* nu = n.u(side);
    const int count = n.count(side);
    int j = cursor->side[side];
    if (j < 0) j = node_index(n, u, side);     // a cursor without a place starts from the search
    if (j >= count) j = count - 1;
    if (side == 0) {
        while (j > 0 && nu[j] > u) --j;
        while (j + 1 < count && nu[j + 1] <= u) ++j;
    } else {
        while (j + 1 < count && nu[j + 1] >= u) ++j;
        while (j > 0 && nu[j] < u) --j;
    }
    cursor->side[side] = j;
    const double* q = n.c(side) + (long)j * NODE;
    const double th = (u - nu[j]) * q[0];
    NodeValue r;
    r.s = q[1];
    for (int i = 0; i < 3; ++i) {
        const double* a = q + 2 + 5 * i;
        r.l[i] = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4])));
    }
    const double* a = q + 17;
    r.g = a[0] + th * (a[1] + th * (a[2] + th * (a[3] + th * a[4])));
    return r;
}

// The cursors of the angles of a mode with m': one for alpha and cos(beta), one for gamma (at mf + shift)
struct AngleCursor {
    NodeCursor angles, gamma;
};

// exp(i alpha), cos(beta) and epsilon at the angle frequency mf, with u = (pi mf)^(-1/3) and 1 / mf from the caller:
// spintaylor_angles with exp(i alpha) from the direction of (l_x, l_y) (no arctangent) and the angle of l in gamma in
// single precision
GWSL_HD void spintaylor_rotation(const SpinTaylorRow& row, const SpinTaylorHead& h, const Nodes& n, double mf, double u,
                                 double inv_mf, Complex alpha_offset, AngleCursor* cursor, Complex* exp_alpha,
                                 double* cos_beta, double* epsilon) {
    if (mf < h.f_trans) {
        const NodeValue p = node_value(n, u, &cursor->angles);
        const double r2 = p.l[0] * p.l[0] + p.l[1] * p.l[1];
        if (r2 > 0.0) {
            const double ir = 1.0 / sqrt(r2);
            *exp_alpha = cmul(Complex{p.l[0] * ir, p.l[1] * ir}, alpha_offset);
        } else {
            *exp_alpha = alpha_offset;
        }
        *cos_beta = p.l[2];
    } else {
        *exp_alpha = phasor(alpha_mrd(h, inv_mf) + row.alpha_off);
        *cos_beta = cos_beta_mrd(h, row.kappa, mf, inv_mf);
    }
    const double d = row.shift * inv_mf;
    const double ud = d < 0.03 ? u * (1.0 - d * (1.0 / 3 - d * (2.0 / 9 - d * (14.0 / 81 - d * (35.0 / 243)))))
                               : inv_cbrt(PI * (mf + row.shift));
    double F;
    if (mf + row.shift <= h.f_switch) {
        const NodeValue p = node_value(n, ud, &cursor->gamma);
        F = p.g - p.s * (double)atan2f((float)p.l[1], (float)p.l[0]);
    } else {
        const double i1 = PI * (ud * ud * ud);
        F = h.F_switch - mrd_integral(h, i1 * i1);
    }
    *epsilon = -(F - h.F_ref) + row.eps0;
}

}  // namespace xphm
}  // namespace gwsl
