// The marginalisation of the binned likelihood over the phase and the calibration (gwsl.calibration.marginal), from
// the sums over the bins, in its forms: for any number of nodes (marginalise), for a fixed number in double precision
// (marginalise_nodes: the CPU, and the exact likelihood of the refits), split by block for the threads of a warp
// (block_solve), and in the local basis of the B-splines (band_solve: the staged form of the GPU).
#pragma once

#include "likelihood/tables.h"

namespace gwsl {

// ln I_0(x) and I_1(x) / I_0(x), x >= 0
GWSL_HD float log_i0(float x) {
    if (x > 12.0f) {
        float r = 1.0f / x;
        float s = 1.0f + r * (0.125f + r * (9.0f / 128.0f + r * (225.0f / 3072.0f + r * (11025.0f / 98304.0f))));
        return x - 0.5f * logf(2.0f * PI * x) + logf(s);
    }
    float y = 0.25f * x * x, term = 1.0f, s = 1.0f;
    for (int k = 1; k < 40 && term > 1e-8f * s; k++) {
        term *= y / (float)(k * k);
        s += term;
    }
    return logf(s);
}

GWSL_HD float i1_over_i0(float x) {
    if (x > 12.0f) {
        float r = 1.0f / x;
        return 1.0f - r * (0.5f + r * (0.125f + r * (0.125f + r * (25.0f / 128.0f))));
    }
    float y = 0.25f * x * x, t0 = 1.0f, s0 = 1.0f, t1 = 0.5f * x, s1 = 0.5f * x;
    for (int k = 1; k < 40 && t0 > 1e-8f * s0; k++) {
        t0 *= y / (float)(k * k);
        s0 += t0;
        t1 *= y / (float)(k * (k + 1));
        s1 += t1;
    }
    return s1 / s0;
}

// ln I_0(x) and I_1(x) / I_0(x) in double precision (the CPU's marginal)
GWSL_HD double log_i0_double(double x) {
    if (x > 12.0) {
        const double r = 1.0 / x;
        return x - 0.5 * log(2.0 * PI_DOUBLE * x) + log(1.0 + r * (0.125 + r * (9.0 / 128 + r * (225.0 / 3072 + r * (11025.0 / 98304)))));
    }
    double y = 0.25 * x * x, term = 1.0, s = 1.0;
    for (int k = 1; k < 60; k++) {
        term *= y / (double)(k * k);
        s += term;
        if (term < 1e-17 * s) break;
    }
    return log(s);
}

GWSL_HD double i1_over_i0_double(double x) {
    if (x > 12.0) {
        const double r = 1.0 / x;
        return 1.0 - 0.5 * r - 0.125 * r * r - 0.125 * r * r * r - (25.0 / 128.0) * r * r * r * r;
    }
    double y = 0.25 * x * x, t0 = 1.0, s0 = 1.0, t1 = 0.5 * x, s1 = 0.5 * x;
    for (int k = 1; k < 60; k++) {
        t0 *= y / (double)(k * k);
        s0 += t0;
        t1 *= y / (double)(k * (k + 1));
        s1 += t1;
        if (t0 < 1e-17 * s0) break;
    }
    return s1 / s0;
}

// The Cholesky factor L (lower, row-major n x n) of a symmetric matrix A; returns false if A is not positive definite
GWSL_HD bool cholesky(float* a, int n) {
    for (int j = 0; j < n; j++) {
        float s = a[j * n + j];
        for (int k = 0; k < j; k++) s -= a[j * n + k] * a[j * n + k];
        if (!(s > 0.0f)) return false;
        float l = sqrtf(s);
        a[j * n + j] = l;
        for (int i = j + 1; i < n; i++) {
            float v = a[i * n + j];
            for (int k = 0; k < j; k++) v -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = v / l;
        }
    }
    return true;
}

// Solve L L^T x = b in place
GWSL_HD void cholesky_solve(const float* l, int n, float* b) {
    for (int i = 0; i < n; i++) {
        float v = b[i];
        for (int k = 0; k < i; k++) v -= l[i * n + k] * b[k];
        b[i] = v / l[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        float v = b[i];
        for (int k = i + 1; k < n; k++) v -= l[k * n + i] * b[k];
        b[i] = v / l[i * n + i];
    }
}

// The log likelihood, marginalised over the phase and, with calibration, over the calibration (the second-order
// expansion of gwsl.calibration.marginal, with its fallback to the likelihood at the mean of the prior)
GWSL_HD float marginalise(const Tables& t, const float* moments) {
    float z_re = moments[0], z_im = moments[1], h = moments[2];
    float az = sqrtf(z_re * z_re + z_im * z_im);
    float log_l0 = log_i0(az) - 0.5f * h;
    if (t.n_nodes == 0) return log_l0;

    int n = t.n_nodes, per = 3 * n + n * (n + 1) / 2, n_blocks = 2 * t.n_detectors;
    float u_re = z_re / az, u_im = z_im / az;
    float r = i1_over_i0(az), r_prime = 1.0f - r / az - r * r;
    float C[2] = {r / az, r_prime};
    // for each block (amplitude, phase of each detector) and node: g, and the two columns v, w of U
    float g[2 * MAX_DETECTORS * MAX_NODES], v[2 * MAX_DETECTORS * MAX_NODES], w[2 * MAX_DETECTORS * MAX_NODES];
    float dg[2 * MAX_DETECTORS * MAX_NODES], dv[2 * MAX_DETECTORS * MAX_NODES], dw[2 * MAX_DETECTORS * MAX_NODES];
    float log_det = 0.0f, block[MAX_NODES * MAX_NODES];
    for (int d = 0; d < t.n_detectors; d++) {
        const float* m = moments + 3 + d * per;
        const float* gram = m + 3 * n;
        for (int k = 0; k < n; k++) {
            // dz_A = conj(u) (S^T z)_k; dz_phi = -i dz_A
            float a_re = u_re * m[k] + u_im * m[n + k], a_im = u_re * m[n + k] - u_im * m[k];
            int ia = 2 * d * n + k, ip = ia + n;
            w[ia] = a_re;
            v[ia] = a_im;
            w[ip] = a_im;
            v[ip] = -a_re;
            g[ia] = r * w[ia] - m[2 * n + k];
            g[ip] = r * w[ip];
        }
        for (int part = 0; part < 2; part++) {
            const float* s2 = t.variances + (2 * d + part) * n;
            for (int k = 0, idx = 0; k < n; k++)
                for (int l = k; l < n; l++, idx++) block[k * n + l] = block[l * n + k] = gram[idx];
            for (int k = 0; k < n; k++) {
                block[k * n + k] += 1.0f / s2[k];
                log_det += logf(s2[k]);
            }
            if (!cholesky(block, n)) return log_l0;
            for (int k = 0; k < n; k++) log_det += 2.0f * logf(block[k * n + k]);
            int o = (2 * d + part) * n;
            for (int k = 0; k < n; k++) {
                dg[o + k] = g[o + k];
                dv[o + k] = v[o + k];
                dw[o + k] = w[o + k];
            }
            cholesky_solve(block, n, dg + o);
            cholesky_solve(block, n, dv + o);
            cholesky_solve(block, n, dw + o);
        }
    }
    // the rank-two correction: K = I - C (U^T M^-1 U), shift = M^-1 g + M^-1 U K^-1 C U^T M^-1 g
    int size = n_blocks * n;
    float utdu[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}}, utdg[2] = {0.0f, 0.0f};
    for (int i = 0; i < size; i++) {
        utdu[0][0] += v[i] * dv[i];
        utdu[0][1] += v[i] * dw[i];
        utdu[1][0] += w[i] * dv[i];
        utdu[1][1] += w[i] * dw[i];
        utdg[0] += v[i] * dg[i];
        utdg[1] += w[i] * dg[i];
    }
    float K[2][2] = {{1.0f - C[0] * utdu[0][0], -C[0] * utdu[0][1]}, {-C[1] * utdu[1][0], 1.0f - C[1] * utdu[1][1]}};
    float det_k = K[0][0] * K[1][1] - K[0][1] * K[1][0];
    float rhs[2] = {C[0] * utdg[0], C[1] * utdg[1]};
    float y[2] = {(K[1][1] * rhs[0] - K[0][1] * rhs[1]) / det_k, (K[0][0] * rhs[1] - K[1][0] * rhs[0]) / det_k};
    log_det += logf(fmaxf(det_k, 1e-30f));
    float g_shift = 0.0f, worst = 0.0f;
    for (int i = 0; i < size; i++) {
        float shift = dg[i] + dv[i] * y[0] + dw[i] * y[1];
        g_shift += g[i] * shift;
        int d = i / (2 * n), part = (i / n) % 2, k = i % n;
        float sigma = sqrtf(t.variances[(2 * d + part) * n + k]);
        worst = fmaxf(worst, fabsf(shift) / sigma);
    }
    float out = log_l0 + 0.5f * g_shift - 0.5f * log_det;
    bool ok = det_k > 0.0f && worst < t.calibration_shift_max && isfinite(out);
    return ok ? out : log_l0;
}

// marginalise for a fixed number of nodes N, in the form for one thread: the Cholesky factor of each block in packed
// storage with the reciprocals of its diagonal, and the three right-hand sides (g, v, w) solved in one pass. The same
// arithmetic as marginalise. Table is Tables, or ExactTables for the exact likelihood of the refits (exact.h), whose
// moments and prior variances are in double precision.
template <int N, class Table, class Moment>
GWSL_HD double marginalise_nodes(const Table& t, const Moment* moments) {
    // the form of the CPU: each block (detector, amplitude or phase) factorised and solved in turn in double
    // precision, the factor in packed storage with the reciprocals of its diagonal and the three right-hand sides
    // solved together
    constexpr int P = N * (N + 1) / 2, PER = 3 * N + P;
    const double z_re = moments[0], z_im = moments[1], h = moments[2];
    const double az = sqrt(z_re * z_re + z_im * z_im);
    const double log_l0 = log_i0_double(az) - 0.5 * h;
    const double u_re = z_re / az, u_im = z_im / az;
    const double r = i1_over_i0_double(az), r_prime = 1.0 - r / az - r * r;
    double uvv = 0.0, uvw = 0.0, uww = 0.0, uvg = 0.0, uwg = 0.0, gg = 0.0, log_det = 0.0;
    double xg[2 * MAX_DETECTORS][N], xv[2 * MAX_DETECTORS][N], xw[2 * MAX_DETECTORS][N];
    for (int d = 0; d < t.n_detectors; d++) {
        const Moment* m = moments + 3 + d * PER;
        const Moment* gram = m + 3 * N;
        for (int part = 0; part < 2; part++) {
            const int blk = 2 * d + part;
            double g[N], v[N], w[N], L[P], inv[N];
            for (int k = 0; k < N; k++) {
                const double a_re = u_re * m[k] + u_im * m[N + k], a_im = u_re * m[N + k] - u_im * m[k];
                w[k] = part == 0 ? a_re : a_im;
                v[k] = part == 0 ? a_im : -a_re;
                g[k] = part == 0 ? r * a_re - m[2 * N + k] : r * a_im;
            }
            for (int i = 0, src = 0; i < N; i++)
                for (int j = i; j < N; j++, src++) L[j * (j + 1) / 2 + i] = gram[src];
            for (int k = 0; k < N; k++) L[k * (k + 1) / 2 + k] += (double)t.inverse_variances[blk * N + k];
            double det = 1.0;
            for (int j = 0; j < N; j++) {
                double a = L[j * (j + 1) / 2 + j];
                for (int k = 0; k < j; k++) a -= L[j * (j + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
                if (!(a > 0.0)) return log_l0;
                const double l = sqrt(a);
                L[j * (j + 1) / 2 + j] = l;
                inv[j] = 1.0 / l;
                det *= l;
                for (int i = j + 1; i < N; i++) {
                    double b = L[i * (i + 1) / 2 + j];
                    for (int k = 0; k < j; k++) b -= L[i * (i + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
                    L[i * (i + 1) / 2 + j] = b * inv[j];
                }
            }
            log_det += 2.0 * log(det);
            for (int i = 0; i < N; i++) {
                double a1 = g[i], a2 = v[i], a3 = w[i];
                for (int k = 0; k < i; k++) {
                    const double lk = L[i * (i + 1) / 2 + k];
                    a1 -= lk * xg[blk][k];
                    a2 -= lk * xv[blk][k];
                    a3 -= lk * xw[blk][k];
                }
                xg[blk][i] = a1 * inv[i];
                xv[blk][i] = a2 * inv[i];
                xw[blk][i] = a3 * inv[i];
            }
            for (int i = N - 1; i >= 0; i--) {
                double a1 = xg[blk][i], a2 = xv[blk][i], a3 = xw[blk][i];
                for (int k = i + 1; k < N; k++) {
                    const double lk = L[k * (k + 1) / 2 + i];
                    a1 -= lk * xg[blk][k];
                    a2 -= lk * xv[blk][k];
                    a3 -= lk * xw[blk][k];
                }
                xg[blk][i] = a1 * inv[i];
                xv[blk][i] = a2 * inv[i];
                xw[blk][i] = a3 * inv[i];
            }
            for (int k = 0; k < N; k++) {
                gg += g[k] * xg[blk][k];
                uvv += v[k] * xv[blk][k];
                uvw += v[k] * xw[blk][k];
                uww += w[k] * xw[blk][k];
                uvg += v[k] * xg[blk][k];
                uwg += w[k] * xg[blk][k];
            }
        }
    }
    const double c0 = r / az, c1 = r_prime;
    const double k00 = 1.0 - c0 * uvv, k01 = -c0 * uvw, k10 = -c1 * uvw, k11 = 1.0 - c1 * uww;
    const double det_k = k00 * k11 - k01 * k10;
    const double r0 = c0 * uvg, r1 = c1 * uwg;
    const double y0 = (k11 * r0 - k01 * r1) / det_k, y1 = (-k10 * r0 + k00 * r1) / det_k;
    double worst = 0.0;
    for (int blk = 0; blk < 2 * t.n_detectors; blk++)
        for (int k = 0; k < N; k++)
            worst = fmax(worst, fabs(xg[blk][k] + xv[blk][k] * y0 + xw[blk][k] * y1) * t.inverse_sigmas[blk * N + k]);
    const double out = log_l0 + 0.5 * (gg + uvg * y0 + uwg * y1)
                     - 0.5 * ((double)t.log_variance_sum + log_det + log(fmax(det_k, 1e-30)));
    const bool ok = det_k > 0.0 && worst < t.calibration_shift_max && isfinite(out);
    return ok ? out : log_l0;
}

// marginalise with the specialised form where there is one
GWSL_HD float marginalise_fast(const Tables& t, const float* moments) {
    if (t.n_nodes == 10) return marginalise_nodes<10>(t, moments);
    return marginalise(t, moments);
}

// The calibration marginal split by block, for the GPU, where each block is on its own thread of a warp: the block's
// factorisation and solves (block_solve), the sums of the blocks combined across the threads, then each block's part of
// the validity bound (block_worst). The same arithmetic as marginalise_nodes.
struct BlockSums {
    float uvv, uvw, uwv, uww, uvg, uwg, gg, log_diag;
    bool positive;
};

template <int N>
GWSL_HD BlockSums block_solve(const Tables& t, const float* moments, int blk, float r, float u_re, float u_im,
                              float* xg, float* xv, float* xw) {
    constexpr int P = N * (N + 1) / 2, PER = 3 * N + P;
    const int d = blk >> 1, part = blk & 1;
    const float* m = moments + 3 + d * PER;
    const float* gram = m + 3 * N;
    float g[N], v[N], w[N], L[P], inv[N];
    for (int k = 0; k < N; k++) {
        float a_re = u_re * m[k] + u_im * m[N + k], a_im = u_re * m[N + k] - u_im * m[k];
        w[k] = part == 0 ? a_re : a_im;
        v[k] = part == 0 ? a_im : -a_re;
        g[k] = part == 0 ? r * a_re - m[2 * N + k] : r * a_im;
    }
    for (int i = 0, src = 0; i < N; i++)
        for (int j = i; j < N; j++, src++) L[j * (j + 1) / 2 + i] = gram[src];
    const float* inv_s2 = t.inverse_variances + blk * N;
    for (int k = 0; k < N; k++) L[k * (k + 1) / 2 + k] += inv_s2[k];
    BlockSums s = {0, 0, 0, 0, 0, 0, 0, 0, true};
    float prod = 1.0f;
    for (int j = 0; j < N; j++) {
        float a = L[j * (j + 1) / 2 + j];
        for (int k = 0; k < j; k++) a -= L[j * (j + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
        if (!(a > 0.0f)) {
            s.positive = false;
            a = 1.0f;
        }
        float l = sqrtf(a);
        inv[j] = 1.0f / l;
        prod *= l;
        for (int i = j + 1; i < N; i++) {
            float b = L[i * (i + 1) / 2 + j];
            for (int k = 0; k < j; k++) b -= L[i * (i + 1) / 2 + k] * L[j * (j + 1) / 2 + k];
            L[i * (i + 1) / 2 + j] = b * inv[j];
        }
    }
    s.log_diag = logf(prod);
    for (int i = 0; i < N; i++) {
        float a1 = g[i], a2 = v[i], a3 = w[i];
        for (int k = 0; k < i; k++) {
            float lk = L[i * (i + 1) / 2 + k];
            a1 -= lk * xg[k];
            a2 -= lk * xv[k];
            a3 -= lk * xw[k];
        }
        xg[i] = a1 * inv[i];
        xv[i] = a2 * inv[i];
        xw[i] = a3 * inv[i];
    }
    for (int i = N - 1; i >= 0; i--) {
        float a1 = xg[i], a2 = xv[i], a3 = xw[i];
        for (int k = i + 1; k < N; k++) {
            float lk = L[k * (k + 1) / 2 + i];
            a1 -= lk * xg[k];
            a2 -= lk * xv[k];
            a3 -= lk * xw[k];
        }
        xg[i] = a1 * inv[i];
        xv[i] = a2 * inv[i];
        xw[i] = a3 * inv[i];
    }
    for (int k = 0; k < N; k++) {
        s.uvv += v[k] * xv[k];
        s.uvw += v[k] * xw[k];
        s.uwv += w[k] * xv[k];
        s.uww += w[k] * xw[k];
        s.uvg += v[k] * xg[k];
        s.uwg += w[k] * xg[k];
        s.gg += g[k] * xg[k];
    }
    return s;
}

template <int N>
GWSL_HD float block_worst(const Tables& t, int blk, const float* xg, const float* xv, const float* xw, float y0,
                          float y1) {
    float worst = 0.0f;
    for (int k = 0; k < N; k++)
        worst = fmaxf(worst, fabsf(xg[k] + xv[k] * y0 + xw[k] * y1) * t.inverse_sigmas[blk * N + k]);
    return worst;
}

// ------------------------------------------------------------------------------ the calibration in a local basis
// The spline basis S of the calibration (gwsl.calibration.spline_basis: bilby's not-a-knot cubic spline through the
// values at n nodes equally spaced in log f) is S = B A^-1, where B are the n cubic B-splines on the knots at the nodes
// without the second and the second-to-last (four times at each end), and A is B at the nodes. In the coefficients
// c = A^-1 x of the B-splines, four functions do not vanish in a bin, so the sums over the bins of a detector are a band
// of width 3, and so is each block of the marginal (marginalise_nodes) in these coordinates:
//     D = B^T H B + A^T Sigma^-1 A = A^T M A,
// with A a band of width 2 and the right-hand sides mapped by A^T. Then g^T M^-1 g = g_B^T D^-1 g_B, ln det M =
// ln det D - 2 ln |det A|, and the shift of the node values, whose size the validity bound checks, is x = A D^-1 g_B.
constexpr int BAND = 4;             // the B-splines that do not vanish at a frequency
constexpr int LOCAL_SUMS = 8;       // the sums of a B-spline j: B^T z (Re, Im), B^T h, (unused), (B^T H B)_(j, j .. j + 3)

// The factorisation and the solves of one block (detector, amplitude or phase) of the marginal in the local basis, as
// block_solve in the node basis: sums are the detector's LOCAL_SUMS sums of each B-spline, precision the block's band of
// A^T Sigma^-1 A (N x BAND); xg, xv, xw receive D^-1 (g, v, w). The sums may be those of the bins before the detector's
// factor f (f_re, f_im) and |f|^2 (f2), which then multiply them here.
template <int N>
GWSL_HD BlockSums band_solve(const float* sums, const float* precision, int part, float r, float u_re, float u_im,
                             float* xg, float* xv, float* xw, float f_re = 1.0f, float f_im = 0.0f, float f2 = 1.0f) {
    float g[N], v[N], w[N], L[N][BAND], inv[N];    // L[j][k]: the element (j + k, j) of the factor
    GWSL_UNROLL
    for (int k = 0; k < N; k++) {
        const float* m = sums + LOCAL_SUMS * k;
        const float z_re = f_re * m[0] - f_im * m[1], z_im = f_re * m[1] + f_im * m[0];
        float a_re = u_re * z_re + u_im * z_im, a_im = u_re * z_im - u_im * z_re;
        w[k] = part == 0 ? a_re : a_im;
        v[k] = part == 0 ? a_im : -a_re;
        g[k] = part == 0 ? r * a_re - f2 * m[2] : r * a_im;
        GWSL_UNROLL
        for (int i = 0; i < BAND; i++) L[k][i] = f2 * m[4 + i] + precision[BAND * k + i];
    }
    BlockSums s = {0, 0, 0, 0, 0, 0, 0, 0, true};
    float prod = 1.0f;
    GWSL_UNROLL
    for (int j = 0; j < N; j++) {
        float a = L[j][0];
        GWSL_UNROLL
        for (int k = (j > 3 ? j - 3 : 0); k < j; k++) a -= L[k][j - k] * L[k][j - k];
        if (!(a > 0.0f)) {
            s.positive = false;
            a = 1.0f;
        }
        float l = sqrtf(a);
        L[j][0] = l;
        inv[j] = 1.0f / l;
        prod *= l;
        GWSL_UNROLL
        for (int i = j + 1; i < N && i < j + BAND; i++) {
            float b = L[j][i - j];
            GWSL_UNROLL
            for (int k = (i > 3 ? i - 3 : 0); k < j; k++) b -= L[k][i - k] * L[k][j - k];
            L[j][i - j] = b * inv[j];
        }
    }
    s.log_diag = logf(prod);
    GWSL_UNROLL
    for (int i = 0; i < N; i++) {
        float a1 = g[i], a2 = v[i], a3 = w[i];
        GWSL_UNROLL
        for (int k = (i > 3 ? i - 3 : 0); k < i; k++) {
            float lk = L[k][i - k];
            a1 -= lk * xg[k];
            a2 -= lk * xv[k];
            a3 -= lk * xw[k];
        }
        xg[i] = a1 * inv[i];
        xv[i] = a2 * inv[i];
        xw[i] = a3 * inv[i];
    }
    GWSL_UNROLL
    for (int i = N - 1; i >= 0; i--) {
        float a1 = xg[i], a2 = xv[i], a3 = xw[i];
        GWSL_UNROLL
        for (int k = i + 1; k < N && k < i + BAND; k++) {
            float lk = L[i][k - i];
            a1 -= lk * xg[k];
            a2 -= lk * xv[k];
            a3 -= lk * xw[k];
        }
        xg[i] = a1 * inv[i];
        xv[i] = a2 * inv[i];
        xw[i] = a3 * inv[i];
    }
    GWSL_UNROLL
    for (int k = 0; k < N; k++) {
        s.uvv += v[k] * xv[k];
        s.uvw += v[k] * xw[k];
        s.uwv += w[k] * xv[k];
        s.uww += w[k] * xw[k];
        s.uvg += v[k] * xg[k];
        s.uwg += w[k] * xg[k];
        s.gg += g[k] * xg[k];
    }
    return s;
}

// A block's part of the validity bound: the largest shift of its node values, x = A D^-1 (g + U y), in prior sigmas
template <int N>
GWSL_HD float band_worst(const float* node_map, const float* xg, const float* xv, const float* xw, float y0, float y1) {
    float c[N], worst = 0.0f;
    GWSL_UNROLL
    for (int j = 0; j < N; j++) c[j] = xg[j] + xv[j] * y0 + xw[j] * y1;
    GWSL_UNROLL
    for (int k = 0; k < N; k++) {
        float x = 0.0f;
        GWSL_UNROLL
        for (int i = 0; i < 5; i++) {
            int j = k - 2 + i;
            if (j >= 0 && j < N) x += node_map[5 * k + i] * c[j];
        }
        worst = fmaxf(worst, fabsf(x));
    }
    return worst;
}

// The log likelihood from z = sum <d | h>, sum <h | h> and the sums of the blocks (BlockSums, in the order of the
// detectors, amplitude then phase), as marginalise_nodes; worst(y0, y1) gives the largest node shift of all blocks
struct MarginalTerms {
    float log_l0, y0, y1, out;
    bool ok;                        // the expansion holds, apart from the validity bound
};

GWSL_HD MarginalTerms marginal_terms(float z_re, float z_im, float h, const BlockSums* blocks, int n_blocks,
                                     float log_variance_sum) {
    MarginalTerms m;
    const float az = sqrtf(z_re * z_re + z_im * z_im);
    m.log_l0 = log_i0(az) - 0.5f * h;
    const float r = i1_over_i0(az), r_prime = 1.0f - r / az - r * r;
    float uvv = 0.0f, uvw = 0.0f, uwv = 0.0f, uww = 0.0f, uvg = 0.0f, uwg = 0.0f, gg = 0.0f, log_diag = 0.0f;
    bool positive = true;
    for (int i = 0; i < n_blocks; i++) {
        uvv += blocks[i].uvv;
        uvw += blocks[i].uvw;
        uwv += blocks[i].uwv;
        uww += blocks[i].uww;
        uvg += blocks[i].uvg;
        uwg += blocks[i].uwg;
        gg += blocks[i].gg;
        log_diag += blocks[i].log_diag;
        positive = positive && blocks[i].positive;
    }
    const float C0 = r / az, C1 = r_prime;
    const float K00 = 1.0f - C0 * uvv, K01 = -C0 * uvw, K10 = -C1 * uwv, K11 = 1.0f - C1 * uww;
    const float det_k = K00 * K11 - K01 * K10;
    const float r0 = C0 * uvg, r1 = C1 * uwg;
    m.y0 = (K11 * r0 - K01 * r1) / det_k;
    m.y1 = (K00 * r1 - K10 * r0) / det_k;
    const float log_det = log_variance_sum + 2.0f * log_diag + logf(fmaxf(det_k, 1e-30f));
    m.out = m.log_l0 + 0.5f * (gg + uvg * m.y0 + uwg * m.y1) - 0.5f * log_det;
    m.ok = positive && det_k > 0.0f && isfinite(m.out);
    return m;
}

}  // namespace gwsl
