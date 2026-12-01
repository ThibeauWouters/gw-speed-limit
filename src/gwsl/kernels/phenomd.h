// IMRPhenomD in single precision, as ripple computes it.
//
// The amplitude and phase of the (2, 2) mode at 1 Mpc, face on, following ripple's IMRPhenomD (1508.07253) term by
// term: the same coefficients, the same transition frequencies and the same matching of the phase and the amplitude
// across them, and the same alignment of the time and phase (zero time at the peak, zero phase at the reference
// frequency). The derivatives that ripple takes with jax.grad at the transition frequencies are written out.
//
// The functions compile for the CPU and, with nvcc, for the GPU, and compute in single precision, as the likelihood of
// the third rung does with ripple.
#pragma once

#include <math.h>
#include <string.h>

#ifdef __CUDACC__
#define GWSL_HD __host__ __device__ __forceinline__
#define GWSL_TABLE __constant__ const      // a table that the GPU reads from its constant memory
#define GWSL_UNROLL _Pragma("unroll")      // a loop of a fixed length that the GPU unrolls, so that its arrays are registers
#else
#define GWSL_HD inline __attribute__((always_inline))
#define GWSL_TABLE inline const
#define GWSL_UNROLL
#endif

namespace gwsl {

constexpr float PI = 3.14159265358979323846f;
constexpr float MTSUN = 4.925490947641267e-6f;                   // G M_sun / c^3 [s]
constexpr float EULER_GAMMA = 0.5772156649015329f;
constexpr float MPC_S = 3.085677581491367e22f / 299792458.0f;    // 1 Mpc / c [s]
constexpr float F_CUT = 0.2f;                                    // the end of the model, f M

// sin and cos as polynomials after a reduction to [-pi/4, pi/4] (Cephes; about 1e-7 relative), branch-free so that
// loops over the edges vectorise
GWSL_HD void sin_cos(float x, float* s, float* c) {
    const float big = 12582912.0f;                       // 1.5 2^23: adding and subtracting it rounds to an integer
    float j = (x * 0.63661977236758134f + big) - big;
    float r = ((x - j * 1.5703125f) - j * 4.837512969970703125e-4f) - j * 7.54978995489188216e-8f;
    int q = (int)j;
    float r2 = r * r;
    float sp = r + r * r2 * (-1.6666654611e-1f + r2 * (8.3321608736e-3f + r2 * (-1.9515295891e-4f)));
    float cp = 1.0f - 0.5f * r2 + r2 * r2 * (4.166664568298827e-2f + r2 * (-1.388731625493765e-3f + r2 * 2.443315711809948e-5f));
    float ss = (q & 1) ? cp : sp, cc = (q & 1) ? sp : cp;
    *s = (q & 2) ? -ss : ss;
    *c = ((q + 1) & 2) ? -cc : cc;
}

// ripple's PhenomD_coeff_table: the 19 phenomenological coefficients, each a polynomial in eta and chi_PN - 1
GWSL_TABLE float COEFFICIENTS[19][11] = {
    {3931.89794921875f, -17395.7578125f, 3132.37548828125f, 343965.875f, -1216256.625f, -70698.0078125f, 1383907.125f,
     -3966276.25f, -60017.5234375f, 803515.125f, -2091710.375f},
    {-40105.4765625f, 112253.015625f, 23561.6953125f, -3476180.75f, 11375937.0f, 754313.125f, -13084760.0f, 36444584.0f,
     596226.625f, -7427790.0f, 18928978.0f},
    {83208.3515625f, -191237.71875f, -210916.25f, 8717975.0f, -26914942.0f, -1988980.625f, 30888030.0f, -83908704.0f,
     -1453503.25f, 17063528.0f, -42748660.0f},
    {0.8149838447570801f, 2.5747554302215576f, 1.1610198020935059f, -2.3627772331237793f, 6.77103853225708f,
     0.7570782899856567f, -2.725689649581909f, 7.114037990570068f, 0.1766934096813202f, -0.797869086265564f,
     2.116239070892334f},
    {0.006927402690052986f, 0.030204743146896362f, 0.006308024283498526f, -0.12074130773544312f, 0.26271599531173706f,
     0.0034151773434132338f, -0.10779338330030441f, 0.27098965644836426f, 0.0007374185952357948f,
     -0.027496211230754852f, 0.0733150765299797f},
    {1.010344386100769f, 0.0008993122028186917f, 0.2839491069316864f, -4.049753189086914f, 13.207828521728516f,
     0.10396278649568558f, -7.025059223175049f, 24.784893035888672f, 0.030932024121284485f, -2.6924023628234863f,
     9.609374046325684f},
    {1.3081616163253784f, -0.0055377297103405f, -0.0678291767835617f, -0.668983519077301f, 3.4031479358673096f,
     -0.05296577513217926f, -0.9923793077468872f, 4.820681095123291f, -0.0061341398395597935f, -0.3842925429344177f,
     1.7561753988265991f},
    {2096.552001953125f, 1463.749267578125f, 1312.54931640625f, 18307.330078125f, -43534.14453125f, -833.2889404296875f,
     32047.3203125f, -108609.453125f, 452.2513732910156f, 8353.439453125f, -44531.32421875f},
    {-10114.056640625f, -44631.01171875f, -6541.30859375f, -266959.21875f, 686328.3125f, 3405.63720703125f,
     -437507.71875f, 1631817.125f, -7462.6484375f, -114585.25f, 674402.5f},
    {22933.658203125f, 230960.015625f, 14961.083984375f, 1194018.125f, -3104224.0f, -3038.16650390625f, 1872032.25f,
     -7309145.0f, 42738.23046875f, 467502.03125f, -3064853.5f},
    {-14621.71484375f, -377812.84375f, -9608.6826171875f, -1710892.5f, 4332924.5f, -22366.68359375f, -2501971.75f,
     10274496.0f, -85360.3046875f, -570025.375f, 4396844.5f},
    {97.89747619628906f, -42.65972900390625f, 153.4842071533203f, -1417.0621337890625f, 2752.861328125f,
     138.7406463623047f, -1433.658447265625f, 2857.741943359375f, 41.025108337402344f, -423.68072509765625f,
     850.3594360351562f},
    {-3.2827019691467285f, -9.051384925842285f, -12.415450096130371f, 55.47164535522461f, -106.05110168457031f,
     -11.953044891357422f, 76.80704498291016f, -155.33172607421875f, -3.412926197052002f, 25.572378158569336f,
     -54.40803527832031f},
    {-2.515643063816242e-05f, 1.9750257706618868e-05f, -1.8370670659351163e-05f, 2.1886316972086206e-05f,
     8.250240352936089e-05f, 7.157371328503359e-06f, -5.5780001275707036e-05f, 0.00019142082601319999f,
     5.447166131489212e-06f, -3.2206102332565933e-05f, 7.974016625666991e-05f},
    {43.315147399902344f, 638.6332397460938f, -32.857688903808594f, 2415.893798828125f, -5766.875f,
     -61.854591369628906f, 2953.9677734375f, -8986.291015625f, -21.571435928344727f, 981.2158203125f, -3239.56640625f},
    {-0.07020209729671478f, -0.16269798576831818f, -0.18725146353244781f, 1.1383136510849f, -2.8334195613861084f,
     -0.17137955129146576f, 1.719754934310913f, -4.539717197418213f, -0.0499834381043911f, 0.6062071919441223f,
     -1.6827696561813354f},
    {9.598807334899902f, -397.05438232421875f, 16.202125549316406f, -1574.8287353515625f, 3600.341064453125f,
     27.092430114746094f, -1786.4822998046875f, 5152.91943359375f, 11.17570972442627f, -577.7999267578125f,
     1808.730712890625f},
    {-0.0298948734998703f, 1.4022105932235718f, -0.07356049120426178f, 0.8337006568908691f, 0.22400082647800446f,
     -0.055202871561050415f, 0.5667186379432678f, 0.718693196773529f, -0.015507437288761139f, 0.15750323235988617f,
     0.21076816320419312f},
    {0.9974408149719238f, -0.007884449325501919f, -0.059046901762485504f, 1.3958712816238403f, -4.516631603240967f,
     -0.055853430181741714f, 1.7516579627990723f, -5.990209102630615f, -0.017945336177945137f, 0.5965097546577454f,
     -2.0608880519866943f},
};

// The single- and double-precision forms of the mathematical functions, so that the exact model below computes in
// the precision of its template parameter: the single-precision form calls the single-precision functions
namespace math {
#define GWSL_MATH(name, single) \
    GWSL_HD float name(float x) { return single(x); } \
    GWSL_HD double name(double x) { return ::name(x); }
GWSL_MATH(cbrt, cbrtf)
GWSL_MATH(log, logf)
GWSL_MATH(sqrt, sqrtf)
GWSL_MATH(atan, atanf)
GWSL_MATH(exp, expf)
GWSL_MATH(fabs, fabsf)
GWSL_MATH(floor, floorf)
GWSL_MATH(sin, sinf)
GWSL_MATH(cos, cosf)
#undef GWSL_MATH
GWSL_HD float pow(float x, float y) { return powf(x, y); }
GWSL_HD double pow(double x, double y) { return ::pow(x, y); }
GWSL_HD float fmax(float x, float y) { return fmaxf(x, y); }
GWSL_HD double fmax(double x, double y) { return ::fmax(x, y); }
GWSL_HD float fmin(float x, float y) { return fminf(x, y); }
GWSL_HD double fmin(double x, double y) { return ::fmin(x, y); }
}  // namespace math

constexpr double PI_DOUBLE = 3.14159265358979323846;

// The coefficient table in the precision of the model (the double-precision form is for the CPU)
#include "phenomd_double.inc"
template <class R>
struct Coefficients {
    GWSL_HD static const float* row(int i) { return COEFFICIENTS[i]; }
};
template <>
struct Coefficients<double> {
    static const double* row(int i) { return COEFFICIENTS_DOUBLE[i]; }
};

// The quasi-normal-mode frequencies of the remnant, as tables on a uniform grid of the final spin (ripple's
// QNMData_fRD and QNMData_fdamp), linearly interpolated.
struct QNMTables {
    const float* f_ringdown;
    const float* f_damping;
    int n;
};

template <class R>
GWSL_HD R qnm_interp(const float* table, int n, R a) {
    R t = (a + R(1.0)) * ((R)(n - 1) / R(2.0));
    int i = (int)math::floor(t);
    i = i < 0 ? 0 : (i > n - 2 ? n - 2 : i);
    return table[i] + (t - (R)i) * (table[i + 1] - table[i]);
}

// Everything about the waveform that depends only on its parameters.
template <class R>
struct PhenomDT {
    R m_1, m_2, M_s, eta, chi_1, chi_2;
    R quadrupole[2];                                     // the 2PN and 3PN terms of the quadrupole-monopole phase of
                                                             // neutron stars (IMRPhenomD_NRTidalv2), else zero
    R c[19];                                             // the phenomenological coefficients
    R phi[10];                                           // the TaylorF2 phase: phi_2 .. phi_7 and the logarithms
    R A[7];                                              // the inspiral amplitude: A_2 .. A_6
    R f_ringdown, f_damping;                             // [Hz]
    R f1, f2, f3, f4;                                    // the transition frequencies [Hz]
    R beta_1, beta_0, alpha_1, alpha_0;                  // the matching of the phase
    R delta[5];                                          // the intermediate amplitude
    R t_0, psi_ref, Mf_ref;                              // the alignment of the time and phase
    R amp_0;                                             // the prefactor of the amplitude at 1 Mpc
    R f_cut;                                             // the last frequency of the grid below the end of the model
};

using PhenomD = PhenomDT<float>;

// The TaylorF2 coefficients of the phase
enum { PHI2, PHI3, PHI4, PHI5, PHI5_LOG, PHI6, PHI6_LOG, PHI7 };

template <class R>
GWSL_HD R inspiral_phase(const PhenomDT<R>& w, R Mf, R* derivative) {
    R v = math::cbrt(R(PI_DOUBLE) * Mf), log_v = math::log(v);
    R v2 = v * v, iv = R(1.0) / v, iv2 = iv * iv, iv5 = iv2 * iv2 * iv;
    const R* p = w.phi;
    R tf2 = iv5 + p[PHI2] * iv2 * iv + p[PHI3] * iv2 + p[PHI4] * iv + p[PHI5_LOG] * log_v + p[PHI5]
              + p[PHI6_LOG] * log_v * v + p[PHI6] * v + p[PHI7] * v2;
    R pref = R(3.0) / (R(128.0) * w.eta);
    R m13 = math::cbrt(Mf), m23 = m13 * m13;
    const R* c = w.c;
    R out = tf2 * pref - R(PI_DOUBLE) / R(4.0)
              + (c[7] * Mf + R(0.75) * c[8] * Mf * m13 + R(0.6) * c[9] * Mf * m23 + R(0.5) * c[10] * Mf * Mf) / w.eta
              + pref * (w.quadrupole[0] * iv + w.quadrupole[1] * v);
    if (derivative) {
        // d/dv of the TaylorF2 bracket, times dv/dMf = pi / (3 v^2)
        R d = -R(5.0) * iv5 * iv - R(3.0) * p[PHI2] * iv2 * iv2 - R(2.0) * p[PHI3] * iv2 * iv - p[PHI4] * iv2
                + p[PHI5_LOG] * iv + p[PHI6_LOG] * (log_v + R(1.0)) + p[PHI6] + R(2.0) * p[PHI7] * v;
        d += -w.quadrupole[0] * iv2 + w.quadrupole[1];
        *derivative = d * pref * R(PI_DOUBLE) / (R(3.0) * v2) + (c[7] + c[8] * m13 + c[9] * m23 + c[10] * Mf) / w.eta;
    }
    return out;
}

template <class R>
GWSL_HD R intermediate_phase(const PhenomDT<R>& w, R Mf, R* derivative) {
    const R* c = w.c;
    R i3 = R(1.0) / (Mf * Mf * Mf);
    if (derivative) *derivative = (c[11] + c[12] / Mf + c[13] * i3 / Mf) / w.eta;
    return (c[11] * Mf + c[12] * math::log(Mf) - c[13] * i3 / R(3.0)) / w.eta;
}

template <class R>
GWSL_HD R ringdown_phase(const PhenomDT<R>& w, R Mf, R* derivative) {
    const R* c = w.c;
    R Mf_rd = w.f_ringdown * w.M_s, Mf_damp = w.f_damping * w.M_s;
    R y = (Mf - c[18] * Mf_rd) / Mf_damp;
    R q = math::pow(Mf, R(0.75));
    if (derivative) *derivative = (c[14] + c[15] / (Mf * Mf) + c[16] * q / Mf + c[17] / (Mf_damp * (R(1.0) + y * y))) / w.eta;
    return (c[14] * Mf - c[15] / Mf + R(4.0) * c[16] * q / R(3.0) + c[17] * math::atan(y)) / w.eta;
}

template <class R>
GWSL_HD R inspiral_amplitude(const PhenomDT<R>& w, R Mf, R* derivative) {
    R m13 = math::cbrt(Mf), m23 = m13 * m13, m43 = Mf * m13, m53 = Mf * m23, m2 = Mf * Mf;
    const R* A = w.A;
    const R* c = w.c;
    if (derivative)
        *derivative = (R(2.0) / R(3.0)) * A[2] / m13 + A[3] + (R(4.0) / R(3.0)) * A[4] * m13 + (R(5.0) / R(3.0)) * A[5] * m23
                    + R(2.0) * A[6] * Mf + (R(7.0) / R(3.0)) * c[0] * m43 + (R(8.0) / R(3.0)) * c[1] * m53 + R(3.0) * c[2] * m2;
    return R(1.0) + A[2] * m23 + A[3] * Mf + A[4] * m43 + A[5] * m53 + A[6] * m2 + c[0] * m2 * m13 + c[1] * m2 * m23
         + c[2] * m2 * Mf;
}

template <class R>
GWSL_HD R ringdown_amplitude(const PhenomDT<R>& w, R Mf, R* derivative) {
    const R* c = w.c;
    R s = w.f_damping * w.M_s * c[6], u = Mf - w.f_ringdown * w.M_s, den = u * u + s * s;
    R a = math::exp(-u * c[5] / s) * (s * c[4]) / den;
    if (derivative) *derivative = a * (-c[5] / s - R(2.0) * u / den);
    return a;
}

// The coefficients of the intermediate amplitude, a polynomial of degree four through the inspiral amplitude and its
// derivative at f1, the value c[3] at the midpoint, and the ringdown amplitude and its derivative at f3 (in f M).
template <class R>
GWSL_HD void intermediate_amplitude_coefficients(R f1, R f3, R v1, R v2, R v3, R d1, R d3,
                                                 R* delta) {
    R f2 = R(0.5) * (f1 + f3);
    R f12 = f1 - f2, f13 = f1 - f3, f23 = f2 - f3;
    R f1_2 = f1 * f1, f2_2 = f2 * f2, f3_2 = f3 * f3;
    R f1_3 = f1_2 * f1, f2_3 = f2_2 * f2, f3_3 = f3_2 * f3;
    R f1_4 = f1_3 * f1, f2_4 = f2_3 * f2, f3_4 = f3_3 * f3, f1_5 = f1_4 * f1, f3_5 = f3_4 * f3;
    R den = f12 * f12 * f13 * f13 * f13 * f23 * f23;
    delta[0] = (-(d3 * f1_2 * f12 * f12 * f2 * f13 * f23 * f3) + d1 * f1 * f12 * f2 * f13 * f23 * f23 * f3_2
                + f3_2 * (f2 * f23 * f23 * (-R(4.0) * f1_2 + R(3.0) * f1 * f2 + R(2.0) * f1 * f3 - f2 * f3) * v1
                          + f1_2 * f13 * f13 * f13 * v2)
                + f1_2 * f12 * f12 * f2 * (f1 * f2 - R(2.0) * f1 * f3 - R(3.0) * f2 * f3 + R(4.0) * f3_2) * v3) / den;
    delta[1] = (d3 * f1 * f13 * f23 * (R(2.0) * f2 * f3 + f1 * (f2 + f3))
                - (f3 * (d1 * f12 * f13 * f23 * f23 * (R(2.0) * f1 * f2 + (f1 + f2) * f3)
                         + R(2.0) * f1 * (f3_4 * (v1 - v2) + R(3.0) * f2_4 * (v1 - v3) + f1_4 * (v2 - v3)
                                        + R(4.0) * f2_3 * f3 * (-v1 + v3) + R(2.0) * f1_3 * f3 * (-v2 + v3)
                                        + f1 * (R(2.0) * f3_3 * (-v1 + v2) + R(6.0) * f2_2 * f3 * (v1 - v3)
                                                + R(4.0) * f2_3 * (-v1 + v3)))))
                  / (f12 * f12)) / (f13 * f13 * f13 * f23 * f23);
    delta[2] = (d1 * f12 * f13 * f23 * f23 * (f1 * f2 + R(2.0) * (f1 + f2) * f3 + f3_2)
                - d3 * f12 * f12 * f13 * f23 * (f1_2 + f2 * f3 + R(2.0) * f1 * (f2 + f3))
                - R(4.0) * f1_2 * f2_3 * v1 + R(3.0) * f1 * f2_4 * v1 - R(4.0) * f1 * f2_3 * f3 * v1 + R(3.0) * f2_4 * f3 * v1
                + R(12.0) * f1_2 * f2 * f3_2 * v1 - R(4.0) * f2_3 * f3_2 * v1 - R(8.0) * f1_2 * f3_3 * v1 + f1 * f3_4 * v1
                + f3_5 * v1 + f1_5 * v2 + f1_4 * f3 * v2 - R(8.0) * f1_3 * f3_2 * v2 + R(8.0) * f1_2 * f3_3 * v2
                - f1 * f3_4 * v2 - f3_5 * v2
                - f12 * f12 * (f1_3 + f2 * (R(3.0) * f2 - R(4.0) * f3) * f3 + f1_2 * (R(2.0) * f2 + f3)
                               + f1 * (R(3.0) * f2 - R(4.0) * f3) * (f2 + R(2.0) * f3)) * v3) / den;
    delta[3] = ((d3 * f13 * (R(2.0) * f1 + f2 + f3)) / f23 - (d1 * f13 * (f1 + f2 + R(2.0) * f3)) / f12
                + (R(2.0) * (f3_4 * (-v1 + v2) + R(2.0) * f1_2 * f23 * f23 * (v1 - v3) + R(2.0) * f2_2 * f3_2 * (v1 - v3)
                           + R(2.0) * f1_3 * f3 * (v2 - v3) + f2_4 * (-v1 + v3) + f1_4 * (-v2 + v3)
                           + R(2.0) * f1 * f3 * (f3_2 * (v1 - v2) + f2_2 * (v1 - v3) + R(2.0) * f2 * f3 * (-v1 + v3))))
                  / (f12 * f12 * f23 * f23)) / (f13 * f13 * f13);
    delta[4] = (-(d3 * f12 * f12 * f13 * f23) + d1 * f12 * f13 * f23 * f23 - R(3.0) * f1 * f2_2 * v1 + R(2.0) * f2_3 * v1
                + R(6.0) * f1 * f2 * f3 * v1 - R(3.0) * f2_2 * f3 * v1 - R(3.0) * f1 * f3_2 * v1 + f3_3 * v1 + f1_3 * v2
                - R(3.0) * f1_2 * f3 * v2 + R(3.0) * f1 * f3_2 * v2 - f3_3 * v2
                - f12 * f12 * (f1 + R(2.0) * f2 - R(3.0) * f3) * v3) / den;
}

// The phase at f [Hz] before its alignment, with the matching constants
template <class R>
GWSL_HD R raw_phase(const PhenomDT<R>& w, R f) {
    R Mf = f * w.M_s;
    if (f < w.f1) return inspiral_phase(w, Mf, static_cast<R*>(nullptr));
    if (f < w.f2) return intermediate_phase(w, Mf, static_cast<R*>(nullptr)) + w.beta_1 * Mf + w.beta_0;
    return ringdown_phase(w, Mf, static_cast<R*>(nullptr)) + w.alpha_0 + w.alpha_1 * Mf;
}

// The component masses for a chirp mass and mass ratio, as ripple's Mc_eta_to_ms
template <class R>
GWSL_HD void component_masses(R M_c, R q, R* m_1, R* m_2) {
    R eta = q / ((R(1.0) + q) * (R(1.0) + q));
    R M = M_c / math::pow(eta, R(0.6));
    *m_2 = R(0.5) * (M - math::sqrt(math::fmax(M * M - R(4.0) * M * M * eta, R(0.0))));
    *m_1 = M - *m_2;
}

// The parts of the set-up: the fields that the phase of the waveform reads, and those that its amplitude reads (the
// GPU sets the two parts up on different threads; the fields of the other part are then left unset)
enum { PHASE_PART = 1, AMPLITUDE_PART = 2, BOTH_PARTS = 3 };

// Set up the waveform for its parameters. df is the spacing of the first two frequencies at which the waveform is
// evaluated, which sets where the amplitude is cut, as in ripple. dq_1 and dq_2 are the quadrupole parameters of the
// two bodies minus one (zero for black holes; see nrtidal.h). PARTS: the parts of the set-up to compute.
template <int PARTS = BOTH_PARTS, class R = float>
GWSL_HD PhenomDT<R> phenomd_setup(R M_c, R q, R chi_1, R chi_2, R f_ref, R df, const QNMTables& qnm,
                              R dq_1 = R(0.0), R dq_2 = R(0.0)) {
    constexpr bool PHASE = PARTS & PHASE_PART, AMPLITUDE = PARTS & AMPLITUDE_PART;
    PhenomDT<R> w;
    R m_1, m_2;
    component_masses(M_c, q, &m_1, &m_2);
    R m1_s = m_1 * R(4.925490947641267e-6), m2_s = m_2 * R(4.925490947641267e-6), M_s = m1_s + m2_s;
    R eta = m1_s * m2_s / (M_s * M_s);
    w.m_1 = m_1;
    w.m_2 = m_2;
    w.M_s = M_s;
    w.eta = eta;
    w.chi_1 = chi_1;
    w.chi_2 = chi_2;
    R eta2 = eta * eta, eta3 = eta2 * eta, eta4 = eta3 * eta;

    R seta = math::sqrt(math::fabs(R(1.0) - R(4.0) * eta));
    R chi_pn = R(0.5) * (chi_1 + chi_2) * (R(1.0) - R(76.0) * eta / R(113.0)) + seta * R(0.5) * (chi_1 - chi_2);
    R x = chi_pn - R(1.0);
    // the amplitude reads c[0] to c[6], the phase c[5] to c[18]
    for (int i = AMPLITUDE ? 0 : 5; i < (PHASE ? 19 : 7); i++) {
        const auto* t = Coefficients<R>::row(i);
        w.c[i] = t[0] + t[1] * eta + x * (t[2] + t[3] * eta + t[4] * eta2) + x * x * (t[5] + t[6] * eta + t[7] * eta2)
               + x * x * x * (t[8] + t[9] * eta + t[10] * eta2);
    }

    // the TaylorF2 phase
    R m1M = m1_s / M_s, m2M = m2_s / M_s;
    if (PHASE) {
        // the quadrupole-monopole terms (TaylorF2's 4PNQM2SO + 4PNQM2S at 2PN and 6PNQM2S at 3PN)
        w.quadrupole[0] = (-R(720.0) / R(9.6) * m1M * m1M + R(240.0) / R(9.6) * m1M * m1M) * dq_1 * chi_1 * chi_1
                        + (-R(720.0) / R(9.6) * m2M * m2M + R(240.0) / R(9.6) * m2M * m2M) * dq_2 * chi_2 * chi_2;
        w.quadrupole[1] = (R(4703.5) / R(8.4) + R(2935.0) / R(6.0) * m1M - R(120.0) * m1M * m1M) * m1M * m1M * dq_1 * chi_1 * chi_1
                        + (R(4703.5) / R(8.4) + R(2935.0) / R(6.0) * m2M - R(120.0) * m2M * m2M) * m2M * m2M * dq_2 * chi_2 * chi_2;
        R* p = w.phi;
        p[PHI2] = R(5.0) * (R(74.3) / R(8.4) + R(11.0) * eta) / R(9.0);
        p[PHI3] = -R(16.0) * R(PI_DOUBLE) + (m1M * (R(25.0) + R(38.0) / R(3.0) * m1M) * chi_1 + m2M * (R(25.0) + R(38.0) / R(3.0) * m2M) * chi_2);
        p[PHI4] = R(5.0) * (R(3058.673) / R(7.056) + R(5429.0) / R(7.0) * eta + R(617.0) * eta2) / R(72.0)
                + (R(247.0) / R(4.8) * eta) * chi_1 * chi_2 + (-R(721.0) / R(4.8) * eta) * chi_1 * chi_2
                + ((-R(720.0) / R(9.6) * m1M * m1M) + (R(1.0) / R(9.6) * m1M * m1M)) * chi_1 * chi_1
                + ((-R(720.0) / R(9.6) * m2M * m2M) + (R(1.0) / R(9.6) * m2M * m2M)) * chi_2 * chi_2
                + ((R(240.0) / R(9.6) * m1M * m1M) + (-R(7.0) / R(9.6) * m1M * m1M)) * chi_1 * chi_1
                + ((R(240.0) / R(9.6) * m2M * m2M) + (-R(7.0) / R(9.6) * m2M * m2M)) * chi_2 * chi_2;
        R s5 = (-m1M * (R(1391.5) / R(8.4) - m1M * (R(1.0) - m1M) * R(10.0) / R(3.0)
                            + m1M * (R(1276.0) / R(8.1) + m1M * (R(1.0) - m1M) * R(170.0) / R(9.0)))) * chi_1
                 + (-m2M * (R(1391.5) / R(8.4) - m2M * (R(1.0) - m2M) * R(10.0) / R(3.0)
                            + m2M * (R(1276.0) / R(8.1) + m2M * (R(1.0) - m2M) * R(170.0) / R(9.0)))) * chi_2;
        p[PHI5] = R(5.0) / R(9.0) * (R(772.9) / R(8.4) - R(13.0) * eta) * R(PI_DOUBLE) + s5;
        p[PHI5_LOG] = (R(5.0) / R(3.0)) * (R(772.9) / R(8.4) - R(13.0) * eta) * R(PI_DOUBLE) + R(3.0) * s5;
        p[PHI6] = (R(11583.231236531) / R(4.694215680) - R(640.0) / R(3.0) * R(PI_DOUBLE) * R(PI_DOUBLE) - R(684.8) / R(2.1) * R(0.5772156649015329))
                + eta * (-R(15737.765635) / R(3.048192) + R(225.5) / R(1.2) * R(PI_DOUBLE) * R(PI_DOUBLE)) + eta2 * R(76.055) / R(1.728)
                - eta3 * R(127.825) / R(1.296) + (-R(684.8) / R(2.1)) * math::log(R(4.0))
                + (R(PI_DOUBLE) * m1M * (R(1490.0) / R(3.0) + m1M * R(260.0))) * chi_1 + (R(PI_DOUBLE) * m2M * (R(1490.0) / R(3.0) + m2M * R(260.0))) * chi_2;
        p[PHI6_LOG] = -R(684.8) / R(2.1);
        p[PHI7] = R(PI_DOUBLE) * (R(770.96675) / R(2.54016) + R(378.515) / R(1.512) * eta - R(740.45) / R(7.56) * eta2)
                + (m1M * (-R(17097.8035) / R(4.8384) + eta * R(28764.25) / R(6.72) + eta2 * R(47.35) / R(1.44)
                          + m1M * (-R(7189.233785) / R(1.524096) + eta * R(458.555) / R(3.024) - eta2 * R(534.5) / R(7.2)))) * chi_1
                + (m2M * (-R(17097.8035) / R(4.8384) + eta * R(28764.25) / R(6.72) + eta2 * R(47.35) / R(1.44)
                          + m2M * (-R(7189.233785) / R(1.524096) + eta * R(458.555) / R(3.024) - eta2 * R(534.5) / R(7.2)))) * chi_2;
    }

    // the inspiral amplitude
    R sp1 = R(1.0) + seta, c12 = chi_1 * chi_1, c22 = chi_2 * chi_2;
    if (AMPLITUDE) {
        R* A = w.A;
        A[2] = ((-R(969.0) + R(1804.0) * eta) * math::pow(R(PI_DOUBLE), R(2.0) / R(3.0))) / R(672.0);
        A[3] = ((chi_1 * (R(81.0) * sp1 - R(44.0) * eta) + chi_2 * (R(81.0) - R(81.0) * seta - R(44.0) * eta)) * R(PI_DOUBLE)) / R(48.0);
        A[4] = ((-R(27312085.0) - R(10287648.0) * c22 - R(10287648.0) * c12 * sp1 + R(10287648.0) * c22 * seta
                 + R(24.0) * (-R(1975055.0) + R(857304.0) * c12 - R(994896.0) * chi_1 * chi_2 + R(857304.0) * c22) * eta
                 + R(35371056.0) * eta2) * math::pow(R(PI_DOUBLE), R(4.0) / R(3.0))) / R(8.128512e6);
        A[5] = (math::pow(R(PI_DOUBLE), R(5.0) / R(3.0))
                * (chi_2 * (-R(285197.0) * (-R(1.0) + seta) + R(4.0) * (-R(91902.0) + R(1579.0) * seta) * eta - R(35632.0) * eta2)
                   + chi_1 * (R(285197.0) * sp1 - R(4.0) * (R(91902.0) + R(1579.0) * seta) * eta - R(35632.0) * eta2)
                   + R(42840.0) * (-R(1.0) + R(4.0) * eta) * R(PI_DOUBLE))) / R(32256.0);
        A[6] = -((R(PI_DOUBLE) * R(PI_DOUBLE))
                 * (-R(336.0) * (-R(3248849057.0) + R(2943675504.0) * c12 - R(3339284256.0) * chi_1 * chi_2 + R(2943675504.0) * c22)
                        * eta2
                    - R(324322727232.0) * eta3
                    - R(7.0) * (-R(177520268561.0) + R(107414046432.0) * c22 + R(107414046432.0) * c12 * sp1
                              - R(107414046432.0) * c22 * seta
                              + R(11087290368.0) * (chi_1 + chi_2 + chi_1 * seta - chi_2 * seta) * R(PI_DOUBLE))
                    + R(12.0) * eta * (-R(545384828789.0) - R(176491177632.0) * chi_1 * chi_2 + R(202603761360.0) * c22
                                     + R(77616.0) * c12 * (R(2610335.0) + R(995766.0) * seta) - R(77287373856.0) * c22 * seta
                                     + R(5841690624.0) * (chi_1 + chi_2) * R(PI_DOUBLE) + R(21384760320.0) * (R(PI_DOUBLE) * R(PI_DOUBLE)))))
               / R(6.0085960704e10);
    }

    // the remnant: final spin, radiated energy and the quasi-normal modes
    R S = (chi_1 * m1_s * m1_s + chi_2 * m2_s * m2_s) / (M_s * M_s), S2 = S * S, S3 = S2 * S;
    R a_f = eta * (R(3.4641016151377544) - R(4.399247300629289) * eta + R(9.397292189321194) * eta2
                       - R(13.180949901606242) * eta3
                       + S * ((R(1.0) / eta - R(0.0850917821418767) - R(5.837029316602263) * eta)
                              + (R(0.1014665242971878) - R(2.0967746996832157) * eta) * S
                              + (-R(1.3546806617824356) + R(4.108962025369336) * eta) * S2
                              + (-R(0.8676969352555539) + R(2.064046835273906) * eta) * S3));
    R mm1 = R(0.5) * (R(1.0) + seta), mm2 = R(0.5) * (R(1.0) - seta);
    R s = (mm1 * mm1 * chi_1 + mm2 * mm2 * chi_2) / (mm1 * mm1 + mm2 * mm2);
    R e_rad = ((R(0.055974469826360077) * eta + R(0.5809510763115132) * eta2 - R(0.9606726679372312) * eta3
                    + R(3.352411249771192) * eta4)
                   * (R(1.0) + (-R(0.0030302335878845507) - R(2.0066110851351073) * eta + R(7.7050567802399215) * eta2) * s))
                  / (R(1.0) + (-R(0.6714403054720589) - R(1.4756929437702908) * eta + R(7.304676214885011) * eta2) * s);
    w.f_ringdown = qnm_interp(qnm.f_ringdown, qnm.n, a_f) / (R(1.0) - e_rad) / M_s;
    w.f_damping = qnm_interp(qnm.f_damping, qnm.n, a_f) / (R(1.0) - e_rad) / M_s;

    // the transition frequencies
    R M_total = (m_1 + m_2) * R(4.925490947641267e-6);
    w.f1 = R(0.018) / M_total;
    w.f2 = R(0.5) * w.f_ringdown;
    w.f3 = R(0.014) / M_total;
    R g2 = w.c[5], g3 = w.c[6];
    w.f4 = g2 >= R(1.0) ? math::fabs(w.f_ringdown + (-w.f_damping * g3) / g2)
                      : math::fabs(w.f_ringdown + (w.f_damping * (-R(1.0) + math::sqrt(R(1.0) - g2 * g2)) * g3) / g2);

    // the phase: C1 matching at f1 and f2
    if (PHASE) {
        R Mf1 = w.f1 * M_s, Mf2 = w.f2 * M_s;
        R d_ins, d_int;
        R phi_ins = inspiral_phase(w, Mf1, &d_ins);
        R phi_int = intermediate_phase(w, Mf1, &d_int);
        w.beta_1 = d_ins - d_int;
        w.beta_0 = phi_ins - w.beta_1 * Mf1 - phi_int;
        R d_rd;
        phi_int = intermediate_phase(w, Mf2, &d_int) + w.beta_1 * Mf2;
        R phi_rd = ringdown_phase(w, Mf2, &d_rd);
        w.alpha_1 = (d_int + w.beta_1) - d_rd;
        w.alpha_0 = phi_int + w.beta_0 - w.alpha_1 * Mf2 - phi_rd;

        // the time (the derivative of the raw ringdown phase at f4) and phase at the reference frequency
        ringdown_phase(w, w.f4 * M_s, &w.t_0);
        w.Mf_ref = f_ref * M_s;
        w.psi_ref = raw_phase(w, f_ref);
    }

    // the amplitude: the intermediate polynomial between f3 and f4
    if (AMPLITUDE) {
        R d1, d3;
        R v1 = inspiral_amplitude(w, w.f3 * M_s, &d1);
        R v3 = ringdown_amplitude(w, w.f4 * M_s, &d3);
        intermediate_amplitude_coefficients(w.f3 * M_s, w.f4 * M_s, v1, w.c[3], v3, d1, d3, w.delta);
    }
    w.amp_0 = math::sqrt(R(2.0) / R(3.0) * eta) * math::pow(R(PI_DOUBLE), -R(1.0) / R(6.0)) * (R(2.0) * math::sqrt(R(5.0) / (R(64.0) * R(PI_DOUBLE)))) * M_s * M_s / (R(3.085677581491367e22) / R(299792458.0));
    w.f_cut = math::floor(R(0.2) / M_s / df) * df;
    return w;
}

// The amplitude at 1 Mpc and the phase of the (2, 2) mode at the frequency f [Hz]: h = amplitude exp(i phase).
template <class R>
GWSL_HD void phenomd_amplitude_phase(const PhenomDT<R>& w, R f, R* amplitude, R* phase) {
    R Mf = f * w.M_s;
    bool inside = f < w.f_cut;                     // ripple cuts the ringdown amplitude and the phase there
    R a;
    if (f < w.f3) a = inspiral_amplitude(w, Mf, static_cast<R*>(nullptr));
    else if (f < w.f4) a = w.delta[0] + Mf * (w.delta[1] + Mf * (w.delta[2] + Mf * (w.delta[3] + Mf * w.delta[4])));
    else a = inside ? ringdown_amplitude(w, Mf, static_cast<R*>(nullptr)) : R(0.0);
    *amplitude = w.amp_0 * math::pow(Mf, -R(7.0) / R(6.0)) * a;
    R psi = raw_phase(w, f) - (w.t_0 * (Mf - w.Mf_ref) + w.psi_ref);
    *phase = inside ? -psi : -R(2.0) * R(PI_DOUBLE);
}

}  // namespace gwsl

namespace gwsl {

// ------------------------------------------------------------------------------------------------ the fast form
// The waveform at many frequencies, in a loop that vectorises: every power of M f is a power of M, once for the
// waveform, times the same power of f, once for the frequency (EdgePowers), and every region of the model is computed
// and the right one selected, with atan and exp as polynomials.

enum { POW_F, POW_LOG_F, POW_F13, POW_FM13, POW_F34, POW_FM76, POW_INV_F, POW_INV_WIDTH, N_POWERS };   // the last: of the bin above

GWSL_HD void edge_powers(float f, float* p) {
    p[POW_F] = f;
    p[POW_LOG_F] = logf(f);
    p[POW_F13] = cbrtf(f);
    p[POW_FM13] = 1.0f / p[POW_F13];
    p[POW_F34] = powf(f, 0.75f);
    p[POW_FM76] = powf(f, -7.0f / 6.0f);
    p[POW_INV_F] = 1.0f / f;
}

// The powers of the total mass that the fast form needs
struct MassPowers {
    float pi_m13, inv_pi_m13, log_pi_m, m13, log_m, m34, mm76, inv_m;
    float inv_eta, pref, Mf_rd, inv_Mf_damp, s, inv_s;     // reciprocals, so that the edges divide by nothing
};

GWSL_HD MassPowers mass_powers(const PhenomD& w) {
    MassPowers m;
    m.pi_m13 = cbrtf(PI * w.M_s);
    m.inv_pi_m13 = 1.0f / m.pi_m13;
    m.log_pi_m = logf(PI * w.M_s);
    m.m13 = cbrtf(w.M_s);
    m.log_m = logf(w.M_s);
    m.m34 = powf(w.M_s, 0.75f);
    m.mm76 = powf(w.M_s, -7.0f / 6.0f);
    m.inv_m = 1.0f / w.M_s;
    m.inv_eta = 1.0f / w.eta;
    m.pref = 3.0f / (128.0f * w.eta);
    m.Mf_rd = w.f_ringdown * w.M_s;
    m.inv_Mf_damp = 1.0f / (w.f_damping * w.M_s);
    m.s = w.f_damping * w.M_s * w.c[6];
    m.inv_s = 1.0f / m.s;
    return m;
}

GWSL_HD float poly_exp(float x) {                     // Cephes expf, for |x| < 87
    x = fminf(fmaxf(x, -87.0f), 88.0f);
    const float big = 12582912.0f;
    float n = (x * 1.44269504088896341f + big) - big;
    float r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    float z = r * r;
    float y = (((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r + 4.1665795894e-2f) * r
                + 1.6666665459e-1f) * r + 5.0000001201e-1f) * z + r + 1.0f;
    int e = ((int)n + 127) << 23;
    float p;
    memcpy(&p, &e, 4);
    return y * p;
}

GWSL_HD float poly_atan(float x) {                    // Cephes atanf, branch-free
    float ax = fabsf(x);
    bool big = ax > 2.414213562373095f, mid = ax > 0.4142135623730950f;
    float xb = -1.0f / fmaxf(ax, 1e-30f), xm = (ax - 1.0f) / (ax + 1.0f);
    float xr = big ? xb : (mid ? xm : ax);
    float y0 = big ? 1.5707963267948966f : (mid ? 0.7853981633974483f : 0.0f);
    float z = xr * xr;
    float y = (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z - 3.33329491539e-1f) * z * xr
            + xr + y0;
    return x < 0.0f ? -y : y;
}

// phenomd_amplitude_phase at the frequency of the powers p, in the fast form: the phase from the phase part of the
// set-up (w), the amplitude from the amplitude part (wa), which may be the same. Without merger_ringdown, the
// merger-ringdown region is not computed, which leaves the result unchanged if f is below both w.f2 and wa.f4.
GWSL_HD void phenomd_fast(const PhenomD& w, const PhenomD& wa, const MassPowers& m, const float* p, float* amplitude,
                          float* phase, bool merger_ringdown = true) {
    const float third = 1.0f / 3.0f;
    const float f = p[POW_F], Mf = w.M_s * f;
    const float* c = w.c;
    const float* q = w.phi;
    // the inspiral phase: v = (pi M f)^(1/3)
    const float v = m.pi_m13 * p[POW_F13], iv = m.inv_pi_m13 * p[POW_FM13], log_v = (m.log_pi_m + p[POW_LOG_F]) * third;
    const float v2 = v * v, iv2 = iv * iv, iv5 = iv2 * iv2 * iv;
    const float m13 = m.m13 * p[POW_F13], m23 = m13 * m13;
    const float tf2 = iv5 + q[PHI2] * iv2 * iv + q[PHI3] * iv2 + q[PHI4] * iv + q[PHI5_LOG] * log_v + q[PHI5]
                    + q[PHI6_LOG] * log_v * v + q[PHI6] * v + q[PHI7] * v2;
    const float ph_ins = tf2 * m.pref - PI / 4.0f
                       + (c[7] * Mf + 0.75f * c[8] * Mf * m13 + 0.6f * c[9] * Mf * m23 + 0.5f * c[10] * Mf * Mf) * m.inv_eta
                       + m.pref * (w.quadrupole[0] * iv + w.quadrupole[1] * v);
    // the intermediate phase
    const float iMf = m.inv_m * p[POW_INV_F], i3 = iMf * iMf * iMf;
    const float ph_int = (c[11] * Mf + c[12] * (m.log_m + p[POW_LOG_F]) - c[13] * i3 * third) * m.inv_eta
                       + w.beta_1 * Mf + w.beta_0;
    // the merger-ringdown phase
    float ph_rd = 0.0f;
    if (merger_ringdown) {
        const float y = (Mf - c[18] * m.Mf_rd) * m.inv_Mf_damp;
        ph_rd = (c[14] * Mf - c[15] * iMf + 4.0f * third * c[16] * (m.m34 * p[POW_F34]) + c[17] * poly_atan(y))
              * m.inv_eta + w.alpha_0 + w.alpha_1 * Mf;
    }
    const float raw = f < w.f1 ? ph_ins : (f < w.f2 ? ph_int : ph_rd);
    const bool inside = f < w.f_cut;
    *phase = inside ? -(raw - (w.t_0 * (Mf - w.Mf_ref) + w.psi_ref)) : -2.0f * PI;
    // the amplitude
    const float m43 = Mf * m13, m53 = Mf * m23, mm2 = Mf * Mf;
    const float* A = wa.A;
    const float* ca = wa.c;
    const float a_ins = 1.0f + A[2] * m23 + A[3] * Mf + A[4] * m43 + A[5] * m53 + A[6] * mm2 + ca[0] * mm2 * m13
                      + ca[1] * mm2 * m23 + ca[2] * mm2 * Mf;
    const float a_int = wa.delta[0] + Mf * (wa.delta[1] + Mf * (wa.delta[2] + Mf * (wa.delta[3] + Mf * wa.delta[4])));
    float a_rd = 0.0f;
    if (merger_ringdown) {
        const float u = Mf - m.Mf_rd;
        a_rd = inside ? poly_exp(-u * ca[5] * m.inv_s) * (m.s * ca[4]) / (u * u + m.s * m.s) : 0.0f;
    }
    const float a = f < wa.f3 ? a_ins : (f < wa.f4 ? a_int : a_rd);
    *amplitude = wa.amp_0 * m.mm76 * p[POW_FM76] * a;
}

GWSL_HD void phenomd_fast(const PhenomD& w, const MassPowers& m, const float* p, float* amplitude, float* phase) {
    phenomd_fast(w, w, m, p, amplitude, phase);
}


}  // namespace gwsl
