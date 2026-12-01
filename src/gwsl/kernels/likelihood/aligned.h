// The binned likelihood of the seventh rung, for one set of parameters, in single precision.
//
// The computation for a set of parameters is split into four steps, each a loop over independent items, such that
// the CPU (cpu.cc) runs the loops in turn and the GPU (gpu/aligned.cu) spreads each over the 32 threads of a warp:
//
//   1. the edges of the bins: the waveform's amplitude ratio to the fiducial and phase difference to it, and their
//      contribution to the linear-free time shift;
//   2. the bins of each detector: the contributions to <d | h> and <h | h>;
//   3. the sums over the bins that the marginalisation needs ("moments");
//   4. the marginalisation over the phase and the calibration, from the moments.
//
// Steps 1 to 3 write to a workspace of each set of parameters, whose layout is given by Workspace. Everything follows
// gwsl.relbin.float32_binned_likelihood, gwsl.coordinates.linear_free_shift and gwsl.calibration.marginal.
#pragma once

#include "likelihood/marginal.h"
#include "likelihood/tables.h"

namespace gwsl {

// --------------------------------------------------------------------------------------------------- step 1: edges

// The amplitude ratio and phase difference to the fiducial at edge e; returns the edge's term of the linear-free
// shift (times 2 pi).
GWSL_HD float edge(const Tables& t, const Waveform& w, int e, float* out) {
    const float* x = t.edges + 4 * e;
    float amplitude, phase;
    if (w.tidal) nrtidal_amplitude_phase(w.model, x[0], &amplitude, &phase);
    else phenomd_amplitude_phase(w.model.bbh, x[0], &amplitude, &phase);
    out[0] = amplitude * t.inv_scale * x[1];
    out[1] = phase - x[2];
    return x[3] * out[1];
}

// ---------------------------------------------------------------------------------------------- step 2: the bins

// The contributions of bin b of detector d to <d | h> and <h | h> (item i = d n_bins + b)
GWSL_HD void bin(const Tables& t, const Extrinsic& x, const float* edges, int i, float* out) {
    int d = i / t.n_bins, b = i - d * t.n_bins;
    const float* y = t.bins + 7 * i;
    float t_0 = t.detectors[13 * d + 12];
    float dt = (x.t_c + x.response[d].delay) - t_0;
    float r[2][2];                                               // the ratio at the two edges: real, imaginary
    for (int k = 0; k < 2; k++) {
        const float* e = edges + 2 * (b + k);
        float angle = e[1] - (2.0f * PI) * t.edges[4 * (b + k)] * dt;
        r[k][0] = e[0] * cosf(angle);
        r[k][1] = e[0] * sinf(angle);
    }
    float inv_width = 1.0f / t.widths[b];
    float r0[2] = {0.5f * (r[1][0] + r[0][0]), 0.5f * (r[1][1] + r[0][1])};
    float r1[2] = {(r[1][0] - r[0][0]) * inv_width, (r[1][1] - r[0][1]) * inv_width};
    // factor = (F_+ (1 + cos^2 iota) / 2 - i F_x cos iota) / d_L
    float f_re = x.response[d].f_plus * x.plus * x.inv_distance, f_im = -x.response[d].f_cross * x.cos_iota * x.inv_distance;
    float s_re = r0[0] * y[0] - r0[1] * y[1] + r1[0] * y[2] - r1[1] * y[3];
    float s_im = r0[0] * y[1] + r0[1] * y[0] + r1[0] * y[3] + r1[1] * y[2];
    out[0] = f_re * s_re - f_im * s_im;
    out[1] = f_re * s_im + f_im * s_re;
    out[2] = (f_re * f_re + f_im * f_im)
           * (y[4] * (r0[0] * r0[0] + r0[1] * r0[1]) + 2.0f * y[5] * (r0[0] * r1[0] + r0[1] * r1[1])
              + y[6] * (r1[0] * r1[0] + r1[1] * r1[1]));
}

// ---------------------------------------------------------------------------------------------- step 3: moments
//
// 0, 1, 2: Re and Im of z = sum <d | h> and sum <h | h> over the bins of all detectors. With calibration, then for
// each detector: Re S^T z_d, Im S^T z_d, S^T h_d, and the upper triangle of S^T diag(h_d) S, where S is the spline
// basis at the bins.

GWSL_HD float moment(const Tables& t, const float* bins, int m) {
    const int nb = t.n_active - 1;
    if (m < 3) {
        float s = 0.0f;
        for (int d = 0; d < t.n_detectors; d++)
            for (int b = 0; b < nb; b++) s += bins[3 * (d * t.n_bins + b) + (m == 2 ? 2 : m)];
        return s;
    }
    int n = t.n_nodes, per = 3 * n + n * (n + 1) / 2;
    m -= 3;
    int d = m / per;
    m -= d * per;
    const float* basis = t.basis + d * t.n_bins * n;
    const float* z = bins + 3 * d * t.n_bins;
    float s = 0.0f;
    if (m < 3 * n) {                           // a projection: component (m / n) of the bins onto node (m % n)
        int c = m / n, k = m - c * n;
        for (int b = 0; b < nb; b++) s += basis[b * n + k] * z[3 * b + c];
        return s;
    }
    m -= 3 * n;                                // the entry (k, l), l >= k, of the upper triangle, row by row
    int k = 0;
    while (m >= n - k) {
        m -= n - k;
        k++;
    }
    int l = k + m;
    for (int b = 0; b < nb; b++) s += basis[b * n + k] * z[3 * b + 2] * basis[b * n + l];
    return s;
}

// ------------------------------------------------------------------------------------------- step 4: marginalise

// the log likelihood from the moments: marginalise (marginal.h)

}  // namespace gwsl
