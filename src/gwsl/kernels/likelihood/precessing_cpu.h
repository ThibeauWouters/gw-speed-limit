// The precessing likelihood (precessing.h) in the form for one CPU thread: the same edges, then the bins, sums and
// phases arranged for the vector units of the CPU, as the reference design's CPU port has them:
//
//   - the bins with the bins as the inner loops: the ratios u at the bins (their mean u0 and slope u1) and the tables
//     A0, A1, B0, B1, B2 as separate real and imaginary rows over the bins (structure of arrays), and the sixteen
//     pairs of modes of the Gram matrix in a list made once, so that each loop over the bins vectorises;
//   - the moments of each interval of the calibration spline in one pass over its bins (the four phi times the
//     fifteen harmonics, and the ten products of two phi times the seven of G), then the sums as small matrix
//     products of these moments with K1 and KK;
//   - the calibration term of eight phases at once (Float8, simd.h), one phase a lane, with the log-determinant as
//     the logarithm of the product of the pivots.
//
// Each bin and harmonic has the same sums in the same order as precessing_bin; the moments, the sums over the
// intervals and the calibration term are the same sums in another order, so the results differ by single-precision
// rounding only.
#pragma once

#include <algorithm>
#include <cstring>
#include <vector>

#include "density/density.h"
#include "likelihood/precessing.h"
#include "core/simd.h"

namespace gwsl {

constexpr int N_PAIRS_GRAM = 16;    // the pairs (k, l) of modes with group(l) >= group(k)

// The tables of a fiducial rearranged for the CPU, made once for a call
struct PrecessingCpuTables {
    int n_pairs_gram;
    int pair_k[N_PAIRS_GRAM], pair_l[N_PAIRS_GRAM], pair_dk[N_PAIRS_GRAM];
    std::vector<float> a0r, a0i, a1r, a1i;          // (n_detectors, 5, n_bins)
    std::vector<float> b0r, b0i, b1r, b1i, b2r, b2i;  // (n_detectors, N_PAIRS_GRAM, n_bins)
    std::vector<float> inv_widths;                  // (n_bins,)

    explicit PrecessingCpuTables(const PrecessingTables& t) {
        const int D = t.n_detectors, B = t.n_bins;
        n_pairs_gram = 0;
        for (int k = 0; k < 5; k++)
            for (int l = 0; l < 5; l++)
                if (mode_group(l) >= mode_group(k)) {
                    pair_k[n_pairs_gram] = k;
                    pair_l[n_pairs_gram] = l;
                    pair_dk[n_pairs_gram] = mode_group(l) - mode_group(k);
                    n_pairs_gram++;
                }
        auto split = [&](const float* src, size_t n, std::vector<float>& re, std::vector<float>& im) {
            re.resize(n);
            im.resize(n);
            for (size_t i = 0; i < n; i++) {
                re[i] = src[2 * i];
                im[i] = src[2 * i + 1];
            }
        };
        split(t.a0, (size_t)D * 5 * B, a0r, a0i);
        split(t.a1, (size_t)D * 5 * B, a1r, a1i);
        for (auto* v : {&b0r, &b0i, &b1r, &b1i, &b2r, &b2i}) v->assign((size_t)D * N_PAIRS_GRAM * B, 0.0f);
        for (int d = 0; d < D; d++)
            for (int p = 0; p < n_pairs_gram; p++)
                for (int b = 0; b < B; b++) {
                    const size_t o = 2 * ((((size_t)d * 5 + pair_k[p]) * 5 + pair_l[p]) * B + b);
                    const size_t i = ((size_t)d * N_PAIRS_GRAM + p) * B + b;
                    b0r[i] = t.b0[o];
                    b0i[i] = t.b0[o + 1];
                    b1r[i] = t.b1[o];
                    b1i[i] = t.b1[o + 1];
                    b2r[i] = t.b2[o];
                    b2i[i] = t.b2[o + 1];
                }
        inv_widths.resize(B);
        for (int b = 0; b < B; b++) inv_widths[b] = 1.0f / t.widths[b];
    }
};

// The memory of one thread besides PrecessingWorkspace
struct PrecessingCpuScratch {
    std::vector<float> uq;          // (5, 4, n_bins) and a row: Re u0, Im u0, Re u1, Im u1 of each mode
    std::vector<float> harmonics;   // (N_HARMONICS, n_bins): the harmonics of the bins of one detector
    std::vector<int> selected;      // (n_phase,): the phases with a calibration term
    explicit PrecessingCpuScratch(const PrecessingTables& t)
        : uq((size_t)(4 * 5 + 1) * t.n_bins), harmonics((size_t)N_HARMONICS * t.n_bins), selected(t.n_phase) {}
};

// ---------------------------------------------------------------------------------------------- step 2: the bins
// The harmonics of all bins of detector d (as precessing_bin), to s.harmonics laid out as (N_HARMONICS, n_bins)
inline void precessing_bins_cpu(const PrecessingTables& t, const PrecessingCpuTables& c, const float* u_all, int d,
                                PrecessingCpuScratch& s) {
    const int E = t.n_edges, B = t.n_bins;
    float* __restrict uq = s.uq.data();
    const float* __restrict iw = c.inv_widths.data();
    for (int k = 0; k < 5; k++) {
        const float* u = u_all + 2 * (size_t)(d * 5 + k) * E;
        float *__restrict u0r = uq + (size_t)(4 * k) * B, *__restrict u0i = u0r + B, *__restrict u1r = u0i + B,
                          *__restrict u1i = u1r + B;
#pragma GCC ivdep
        for (int b = 0; b < B; b++) {
            const float lr = u[2 * b], li = u[2 * b + 1], hr = u[2 * b + 2], hi = u[2 * b + 3];
            u0r[b] = 0.5f * (hr + lr);
            u0i[b] = 0.5f * (hi + li);
            u1r[b] = (hr - lr) * iw[b];
            u1i[b] = (hi - li) * iw[b];
        }
    }
    float* __restrict h = s.harmonics.data();
    std::fill(h, h + (size_t)N_HARMONICS * B, 0.0f);
    // z_k = u0 A0 + u1 A1 (gwsl.relbin: no conjugate)
    for (int k = 0; k < 5; k++) {
        const size_t o = ((size_t)d * 5 + k) * B;
        const float *__restrict u0r = uq + (size_t)(4 * k) * B, *__restrict u0i = u0r + B, *__restrict u1r = u0i + B,
                                *__restrict u1i = u1r + B;
        const float *__restrict ar = c.a0r.data() + o, *__restrict ai = c.a0i.data() + o,
                                *__restrict cr = c.a1r.data() + o, *__restrict ci = c.a1i.data() + o;
        float *__restrict hx = h + (size_t)(2 * mode_group(k)) * B, *__restrict hy = hx + B;
#pragma GCC ivdep
        for (int b = 0; b < B; b++) {
            hx[b] += u0r[b] * ar[b] - u0i[b] * ai[b] + u1r[b] * cr[b] - u1i[b] * ci[b];
            hy[b] += u0r[b] * ai[b] + u0i[b] * ar[b] + u1r[b] * ci[b] + u1i[b] * cr[b];
        }
    }
    // g_kl = conj(u0_k) u0_l B0 + conj(u0_k) u1_l B1 + conj(u1_k) u0_l B1 + conj(u1_k) u1_l B2 over the pairs
    for (int p = 0; p < c.n_pairs_gram; p++) {
        const int k = c.pair_k[p], l = c.pair_l[p], dk = c.pair_dk[p];
        const size_t o = ((size_t)d * N_PAIRS_GRAM + p) * B;
        const float *__restrict akr = uq + (size_t)(4 * k) * B, *__restrict aki = akr + B, *__restrict ckr = aki + B,
                                *__restrict cki = ckr + B;
        const float *__restrict alr = uq + (size_t)(4 * l) * B, *__restrict ali = alr + B, *__restrict clr = ali + B,
                                *__restrict cli = clr + B;
        const float *__restrict B0r = c.b0r.data() + o, *__restrict B0i = c.b0i.data() + o,
                                *__restrict B1r = c.b1r.data() + o, *__restrict B1i = c.b1i.data() + o,
                                *__restrict B2r = c.b2r.data() + o, *__restrict B2i = c.b2i.data() + o;
        // dk = 0 has the real harmonic G_0 alone: its imaginary part goes to the spare row, which is not read
        float* __restrict hx = h + (size_t)(dk == 0 ? 8 : 7 + 2 * dk) * B;
        float* __restrict hy = dk == 0 ? uq + (size_t)4 * 5 * B : h + (size_t)(8 + 2 * dk) * B;
        const float twice = dk == 0 ? 1.0f : 2.0f;
#pragma GCC ivdep
        for (int b = 0; b < B; b++) {
            const float p00x = akr[b] * alr[b] + aki[b] * ali[b], p00y = akr[b] * ali[b] - aki[b] * alr[b];
            const float p01x = akr[b] * clr[b] + aki[b] * cli[b], p01y = akr[b] * cli[b] - aki[b] * clr[b];
            const float p10x = ckr[b] * alr[b] + cki[b] * ali[b], p10y = ckr[b] * ali[b] - cki[b] * alr[b];
            const float p11x = ckr[b] * clr[b] + cki[b] * cli[b], p11y = ckr[b] * cli[b] - cki[b] * clr[b];
            const float sx = (p00x * B0r[b] - p00y * B0i[b]) + (p01x * B1r[b] - p01y * B1i[b])
                           + (p10x * B1r[b] - p10y * B1i[b]) + (p11x * B2r[b] - p11y * B2i[b]);
            const float sy = (p00x * B0i[b] + p00y * B0r[b]) + (p01x * B1i[b] + p01y * B1r[b])
                           + (p10x * B1i[b] + p10y * B1r[b]) + (p11x * B2i[b] + p11y * B2r[b]);
            hx[b] += twice * sx;
            hy[b] += twice * sy;
        }
    }
}

// ---------------------------------------------------------------------------------------------- step 3: the sums
// The sums of detector d (precessing_sums_size) from the harmonics of its bins: with calibration, the moments of each
// interval of the spline, M1 (the four phi times the fifteen harmonics, padded to 16) and M2 (the ten products of two
// phi times the seven harmonics of G, padded to 8), with the harmonics as the inner loops, then their products with
// K1 and KK
inline void precessing_sums_cpu(const PrecessingTables& t, const PrecessingCpuScratch& s, int d, float* out) {
    const int B = t.n_bins, n = t.n_nodes, n_int = n - 1, np = n_pairs(t);
    const float* h = s.harmonics.data();
    if (n == 0) {
        for (int c = 0; c < N_HARMONICS; c++) {
            float sum = 0.0f;
            for (int b = 0; b < B; b++) sum += h[(size_t)c * B + b];
            out[c] = sum;
        }
        return;
    }
    const float* phi = t.phi + (size_t)d * B * N_PHI;
    const float* range = t.range + (size_t)d * n;
    constexpr int pm[N_PHI_PAIRS] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3}, pm2[N_PHI_PAIRS] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
    alignas(32) float M1[MAX_NODES - 1][N_PHI][16], M2[MAX_NODES - 1][N_PHI_PAIRS][8];
    for (int iv = 0; iv < n_int; iv++) {
        float a1[N_PHI][16] = {}, a2[N_PHI_PAIRS][8] = {};
        for (int b = (int)range[iv]; b < (int)range[iv + 1]; b++) {
            float hb[16];
            for (int c = 0; c < N_HARMONICS; c++) hb[c] = h[(size_t)c * B + b];
            hb[15] = 0.0f;
            const float* ph = phi + (size_t)b * N_PHI;
            for (int m = 0; m < N_PHI; m++)
                for (int c = 0; c < 16; c++) a1[m][c] += ph[m] * hb[c];
            for (int p = 0; p < N_PHI_PAIRS; p++) {
                const float w2 = ph[pm[p]] * ph[pm2[p]];
                for (int c = 0; c < 7; c++) a2[p][c] += w2 * hb[8 + c];
                a2[p][7] = 0.0f;
            }
        }
        std::memcpy(M1[iv], a1, sizeof(a1));
        std::memcpy(M2[iv], a2, sizeof(a2));
    }
    // phi_0 + phi_1 = 1: the plain sums
    for (int i = 0; i < N_HARMONICS; i++) {
        float sum = 0.0f;
        for (int iv = 0; iv < n_int; iv++) sum += M1[iv][0][i] + M1[iv][1][i];
        out[i] = sum;
    }
    // the projections on the nodes (K1): 8 of the z_a and 7 of the G_k a node
    alignas(32) float TY[MAX_NODES][16] = {};
    for (int iv = 0; iv < n_int; iv++)
        for (int m = 0; m < N_PHI; m++)
            for (int j = 0; j < n; j++) {
                const float k1 = t.k1[(iv * N_PHI + m) * n + j];
                for (int c = 0; c < 16; c++) TY[j][c] += k1 * M1[iv][m][c];
            }
    float* Y = out + N_HARMONICS;
    float* T = Y + 8 * n;
    float* Q = T + 7 * n;
    for (int j = 0; j < n; j++) {
        for (int c = 0; c < 8; c++) Y[j * 8 + c] = TY[j][c];
        for (int c = 0; c < 7; c++) T[j * 7 + c] = TY[j][8 + c];
    }
    // the projections on the pairs of nodes (KK): 7 of the G_k a pair
    alignas(32) float QQ[MAX_NODES * (MAX_NODES + 1) / 2][8] = {};
    for (int iv = 0; iv < n_int; iv++)
        for (int p = 0; p < N_PHI_PAIRS; p++) {
            const float* kk = t.kk + (size_t)(iv * N_PHI_PAIRS + p) * np;
            for (int q = 0; q < np; q++)
                for (int c = 0; c < 8; c++) QQ[q][c] += kk[q] * M2[iv][p][c];
        }
    for (int q = 0; q < np; q++)
        for (int c = 0; c < 7; c++) Q[q * 7 + c] = QQ[q][c];
}

// --------------------------------------------------------------------------------------------- step 4: the phases
// calibration_term at eight phases, a lane each: cm[m], sm[m] = cos and sin of m phi (m = 1..4) in each lane. The
// same operations as calibration_term, with the sum of the logarithms of the pivots taken as the logarithm of their
// product.
inline Float8 calibration_term8(const PrecessingTables& t, const float* sums, int d, const Float8* cm,
                                const Float8* sm) {
    const int n = t.n_nodes;
    const float* Y = sums + N_HARMONICS;
    const float* T = Y + 8 * n;
    const float* Q = T + 7 * n;
    Float8 z_re[MAX_NODES], z_im[MAX_NODES], hh[MAX_NODES], H[MAX_NODES * (MAX_NODES + 1) / 2];
    for (int j = 0; j < n; j++) {
        Float8 re = splat(0.0f), im = splat(0.0f);
        for (int a = 0; a < 4; a++) {
            const float yr = Y[j * 8 + 2 * a], yi = Y[j * 8 + 2 * a + 1];
            re = re + yr * cm[a + 1] - yi * sm[a + 1];
            im = im + yr * sm[a + 1] + yi * cm[a + 1];
        }
        z_re[j] = re;
        z_im[j] = im;
        Float8 v = splat(T[j * 7]);
        for (int k = 1; k < 4; k++) v = v + T[j * 7 + 2 * k - 1] * cm[k] - T[j * 7 + 2 * k] * sm[k];
        hh[j] = v;
    }
    for (int j = 0, q = 0; j < n; j++)
        for (int k = j; k < n; k++, q++) {
            Float8 v = splat(Q[q * 7]);
            for (int m = 1; m < 4; m++) v = v + Q[q * 7 + 2 * m - 1] * cm[m] - Q[q * 7 + 2 * m] * sm[m];
            H[k * (k + 1) / 2 + j] = v;
        }
    Float8 term = splat(0.0f);
    Mask8 good = splat_mask(true);
    for (int block = 0; block < 2; block++) {
        const float* s2 = t.variances + (size_t)d * 2 * n + block * n;
        Float8 L[MAX_NODES * (MAX_NODES + 1) / 2], x[MAX_NODES], shift[MAX_NODES];
        for (int i = 0; i < n * (n + 1) / 2; i++) L[i] = H[i];
        float log_s2 = 0.0f;
        for (int j = 0; j < n; j++) {
            L[j * (j + 1) / 2 + j] = L[j * (j + 1) / 2 + j] + 1.0f / s2[j];
            x[j] = block == 0 ? z_re[j] - hh[j] : -z_im[j];
            log_s2 += logf(s2[j]);
        }
        Float8 product = splat(1.0f);
        for (int j = 0; j < n; j++) {
            Float8 sd = L[j * (j + 1) / 2 + j];
            for (int k = 0; k < j; k++) sd = sd - L[j * (j + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
            good = good & (sd > 0.0f);
            sd = sqrtf8(select(sd > 1e-30f, sd, splat(1e-30f)));
            L[j * (j + 1) / 2 + j] = sd;
            product = product * sd;
            const Float8 is = 1.0f / sd;
            for (int r = j + 1; r < n; r++) {
                Float8 v = L[r * (r + 1) / 2 + j];
                for (int k = 0; k < j; k++) v = v - L[r * (r + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
                L[r * (r + 1) / 2 + j] = v * is;
            }
        }
        Float8 quad = splat(0.0f);
        for (int r = 0; r < n; r++) {       // x = L^-1 g
            Float8 v = x[r];
            for (int k = 0; k < r; k++) v = v - L[r * (r + 1) / 2 + k] * x[k];
            x[r] = v / L[r * (r + 1) / 2 + r];
            quad = quad + x[r] * x[r];
        }
        term = term + 0.5f * quad - logf8(product) - 0.5f * log_s2;
        for (int r = n - 1; r >= 0; r--) {  // the shift L^-T x, against the bound of the expansion
            Float8 v = x[r];
            for (int k = r + 1; k < n; k++) v = v - L[k * (k + 1) / 2 + r] * shift[k];
            shift[r] = v / L[r * (r + 1) / 2 + r];
        }
        for (int r = 0; r < n; r++) good = good & (fabsf8(shift[r]) * (1.0f / sqrtf(s2[r])) < t.calibration_shift_max);
    }
    return select(good & isfinite8(term), term, splat(0.0f));
}

// ln L on the grid of phases and its log mean (as precessing_phases): the grid in turn, then the calibration terms of
// the phases within `prune` of the largest value in groups of eight (the last group filled up with its last phase)
inline float precessing_phases_cpu(const PrecessingTables& t, const float* sums, float* log_l, int* selected) {
    const int size = precessing_sums_size(t);
    float total[N_HARMONICS];
    for (int c = 0; c < N_HARMONICS; c++) {
        total[c] = 0.0f;
        for (int d = 0; d < t.n_detectors; d++) total[c] += sums[(size_t)d * size + c];
    }
    float top = -INFINITY;
    for (int i = 0; i < t.n_phase; i++) {
        log_l[i] = phase_value(total, t.phasors + 8 * i);
        top = fmaxf(top, log_l[i]);
    }
    if (t.n_nodes > 0) {
        const float keep = top - t.prune;
        int n_selected = 0;
        for (int i = 0; i < t.n_phase; i++)
            if (log_l[i] > keep) selected[n_selected++] = i;
        for (int i0 = 0; i0 < n_selected; i0 += 8) {
            Float8 cm[5], sm[5];
            for (int m = 1; m <= 4; m++)
                for (int lane = 0; lane < 8; lane++) {
                    const float* e = t.phasors + 8 * selected[std::min(i0 + lane, n_selected - 1)];
                    cm[m].v[lane] = e[2 * (m - 1)];
                    sm[m].v[lane] = e[2 * (m - 1) + 1];
                }
            Float8 add = splat(0.0f);
            for (int d = 0; d < t.n_detectors; d++) add = add + calibration_term8(t, sums + (size_t)d * size, d, cm, sm);
            for (int lane = 0; lane < 8 && i0 + lane < n_selected; lane++) log_l[selected[i0 + lane]] += add.v[lane];
        }
        top = -INFINITY;
        for (int i = 0; i < t.n_phase; i++) top = fmaxf(top, log_l[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < t.n_phase; i++) sum += expf(log_l[i] - top);
    const float out = top + logf(sum) - logf((float)t.n_phase);
    return out == out && out < INFINITY ? out : -INFINITY;
}

// ------------------------------------------------------------------------------------------------ the density
// The log likelihood of a point; -inf where it has no waveform
inline float precessing_log_likelihood_cpu(const PrecessingTables& t, const PrecessingCpuTables& c,
                                           const PrecessingPoint& p, const PrecessingWorkspace& ws,
                                           PrecessingCpuScratch& s) {
    if (!precessing_edges(t, p, ws)) return -INFINITY;
    const int size = precessing_sums_size(t);
    for (int d = 0; d < t.n_detectors; d++) {
        precessing_bins_cpu(t, c, ws.u, d, s);
        precessing_sums_cpu(t, s, d, ws.sums + (size_t)d * size);
    }
    return precessing_phases_cpu(t, ws.sums, ws.log_l, s.selected.data());
}

// The density of a point of the precessing chart (as precessing_log_density)
inline float precessing_log_density_cpu(const Chart& ch, const PrecessingTables& t, const PrecessingCpuTables& c,
                                        const float* u, const PrecessingWorkspace& ws, PrecessingCpuScratch& s) {
    PrecessingPoint p;
    double log_prior;
    if (!precessing_point(ch, t, u, &p, &log_prior)) return -INFINITY;
    const float log_l = precessing_log_likelihood_cpu(t, c, p, ws, s);
    const double out = (double)log_l + log_prior;
    return out == out && log_l > -INFINITY ? (float)out : -INFINITY;
}

}  // namespace gwsl
