// The binned likelihood of aligned.h in the form for one thread of the CPU (cpu.cc, and log_density_fast in
// density.h): the edges, the bins and the moments each in loops that vectorise.
#pragma once

#include "likelihood/tables.h"

namespace gwsl {

// The edges first .. last - 1 of IMRPhenomNSBH, all of them in the regions of nsbh_at (see edges_fast)
template <int REGIONS>
inline float edges_nsbh(const Tables& t, const NSBH& waveform, int first, int last, float* out) {
    const NSBH w = waveform;                        // a copy, which the results do not alias
    float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
    for (int e = first; e < last; e++) {
        float amplitude, phase;
        nsbh_at(w.phase, w.amplitude, t.powers + N_POWERS * e, &amplitude, &phase, REGIONS);
        out[2 * e] = amplitude * t.inv_scale * t.edges[4 * e + 1];
        out[2 * e + 1] = phase - t.edges[4 * e + 2];
        sum += t.edges[4 * e + 3] * out[2 * e + 1];
    }
    return sum;
}

// The same for IMRPhenomXAS_NRTidalv3, in the regions of xas_phase_at and xas_amplitude_at
template <int REGIONS>
inline float edges_xas(const Tables& t, const XasNRTidal& waveform, int first, int last, float* out) {
    const XasNRTidal w = waveform;
    float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
    for (int e = first; e < last; e++) {
        const float* p = t.powers + N_POWERS * e;
        out[2 * e] = xas_amplitude_at(w.amplitude, p, REGIONS) * t.inv_scale * t.edges[4 * e + 1];
        out[2 * e + 1] = xas_phase_at(w.phase, p, REGIONS) - t.edges[4 * e + 2];
        sum += t.edges[4 * e + 3] * out[2 * e + 1];
    }
    return sum;
}

// Step 1 in the form for one thread: the active edges in a loop that vectorises; the edges above the fiducial's
// cutoff have no weight in the bins or in the linear-free shift. Returns the sum of the edges' terms of the shift.
inline float edges_fast(const Tables& t, const Waveform& w, float* out) {
    if (w.kind == IMRPHENOMNSBH) {                  // the frequencies increase: the regions are ranges of edges
        int n = 0, k;
        while (n < t.n_active && t.edges[4 * n] < w.nsbh.phase.f1) n++;
        for (k = n; k < t.n_active && t.edges[4 * k] < w.nsbh.phase.f2;) k++;
        return edges_nsbh<NSBH_INSPIRAL>(t, w.nsbh, 0, n, out) + edges_nsbh<NSBH_INTERMEDIATE>(t, w.nsbh, n, k, out)
             + edges_nsbh<NSBH_ALL>(t, w.nsbh, k, t.n_active, out);
    }
    if (w.kind == IMRPHENOMXAS_NRTIDALV3) {
        const float simple = xas_simple(w.xas.phase, w.xas.amplitude), ringdown = fminf(w.xas.phase.f2, w.xas.amplitude.f2);
        int n = 0, k;
        while (n < t.n_active && t.edges[4 * n] < simple) n++;
        for (k = n; k < t.n_active && t.edges[4 * k] < ringdown;) k++;
        return edges_xas<XAS_INSPIRAL>(t, w.xas, 0, n, out) + edges_xas<XAS_INTERMEDIATE>(t, w.xas, n, k, out)
             + edges_xas<XAS_ALL>(t, w.xas, k, t.n_active, out);
    }
    const MassPowers m = mass_powers(w.model.bbh);
    float sum = 0.0f;
    if (w.kind == IMRPHENOMD_NRTIDALV2) {
#pragma omp simd reduction(+ : sum)
        for (int e = 0; e < t.n_active; e++) {
            float amplitude, phase;
            nrtidal_fast(w.model, m, t.powers + N_POWERS * e, &amplitude, &phase);
            out[2 * e] = amplitude * t.inv_scale * t.edges[4 * e + 1];
            out[2 * e + 1] = phase - t.edges[4 * e + 2];
            sum += t.edges[4 * e + 3] * out[2 * e + 1];
        }
    } else {
#pragma omp simd reduction(+ : sum)
        for (int e = 0; e < t.n_active; e++) {
            float amplitude, phase;
            phenomd_fast(w.model.bbh, m, t.powers + N_POWERS * e, &amplitude, &phase);
            out[2 * e] = amplitude * t.inv_scale * t.edges[4 * e + 1];
            out[2 * e + 1] = phase - t.edges[4 * e + 2];
            sum += t.edges[4 * e + 3] * out[2 * e + 1];
        }
    }
    return sum;
}

// The contributions of a bin to <d | h> (Re, Im) and to <h | h>, from its summary data y (7 values), its 1 / width, the
// ratio to the fiducial at its edges (lower, upper) with their phasors, and the detector's factor f and |f|^2
GWSL_HD void bin_terms(const float* y, float inv_width, float lower_re, float lower_im, float upper_re, float upper_im,
                       float f_re, float f_im, float f2, float* out) {
    const float r0r = 0.5f * (upper_re + lower_re), r0i = 0.5f * (upper_im + lower_im);
    const float r1r = (upper_re - lower_re) * inv_width, r1i = (upper_im - lower_im) * inv_width;
    const float s_re = r0r * y[0] - r0i * y[1] + r1r * y[2] - r1i * y[3];
    const float s_im = r0r * y[1] + r0i * y[0] + r1r * y[3] + r1i * y[2];
    out[0] = f_re * s_re - f_im * s_im;
    out[1] = f_re * s_im + f_im * s_re;
    out[2] = f2 * (y[4] * (r0r * r0r + r0i * r0i) + 2.0f * y[5] * (r0r * r1r + r0i * r1i) + y[6] * (r1r * r1r + r1i * r1i));
}

// The bins of every detector (step 2) in the form for one thread: the phasor of each edge once for each detector, in
// a loop that vectorises, then the bins. scratch holds 2 n_edges floats.
inline void bins_by_detector(const Tables& t, const Extrinsic& x, const float* edges, float* scratch, float* out) {
    const int ne = t.n_active, nb = t.n_active - 1, stride = t.n_bins;
    float* re = scratch;
    float* im = scratch + ne;
    for (int d = 0; d < t.n_detectors; d++) {
        const float dt = (x.t_c + x.response[d].delay) - t.detectors[13 * d + 12];
#pragma omp simd
        for (int e = 0; e < ne; e++) {
            float s, c;
            sin_cos(edges[2 * e + 1] - (2.0f * PI) * t.edges[4 * e] * dt, &s, &c);
            re[e] = edges[2 * e] * c;
            im[e] = edges[2 * e] * s;
        }
        const float f_re = x.response[d].f_plus * x.plus * x.inv_distance;
        const float f_im = -x.response[d].f_cross * x.cos_iota * x.inv_distance;
        const float f2 = f_re * f_re + f_im * f_im;
        const float* y = t.bins + 7 * d * stride;
        float* o = out + 3 * d * stride;
#pragma omp simd
        for (int b = 0; b < nb; b++)
            bin_terms(y + 7 * b, t.powers[N_POWERS * b + POW_INV_WIDTH], re[b], im[b], re[b + 1], im[b + 1], f_re, f_im,
                      f2, o + 3 * b);
    }
}

// The moments in one pass over the bins (the form for one thread, the CPU): with the products of the spline basis
// stored bin by bin (calibration_products), the inner loops over the nodes and the pairs of nodes vectorise.
constexpr int PAIRS_PADDED = 56;
constexpr int NODES_PADDED = 16;

// For each detector and bin: S_k S_l for l >= k, row by row (the order of the moments), and S_k, padded
inline void calibration_products(const Tables& t, float* pairs, float* nodes) {
    const int n = t.n_nodes;
    for (int d = 0; d < t.n_detectors; d++)
        for (int b = 0; b < t.n_bins; b++) {
            const float* s = t.basis + (d * t.n_bins + b) * n;
            float* p = pairs + (size_t)(d * t.n_bins + b) * PAIRS_PADDED;
            float* q = nodes + (size_t)(d * t.n_bins + b) * NODES_PADDED;
            for (int i = 0; i < PAIRS_PADDED; i++) p[i] = 0.0f;
            for (int i = 0; i < NODES_PADDED; i++) q[i] = 0.0f;
            for (int k = 0, idx = 0; k < n; k++) {
                q[k] = s[k];
                for (int l = k; l < n; l++, idx++) p[idx] = s[k] * s[l];
            }
        }
}

inline void moments_by_bin(const Tables& t, const float* pairs, const float* nodes, const float* bins, float* moments) {
    const int n = t.n_nodes, per = 3 * n + n * (n + 1) / 2;
    float z_re = 0.0f, z_im = 0.0f, h = 0.0f;
    for (int d = 0; d < t.n_detectors; d++) {
        alignas(32) float gram[PAIRS_PADDED] = {0}, a[NODES_PADDED] = {0}, b_[NODES_PADDED] = {0}, c[NODES_PADDED] = {0};
        const float* z = bins + 3 * d * t.n_bins;
        for (int b = 0; b < t.n_active - 1; b++) {
            const float x = z[3 * b], y = z[3 * b + 1], w = z[3 * b + 2];
            const float* p = pairs + (size_t)(d * t.n_bins + b) * PAIRS_PADDED;
            const float* s = nodes + (size_t)(d * t.n_bins + b) * NODES_PADDED;
#pragma omp simd
            for (int i = 0; i < PAIRS_PADDED; i++) gram[i] += p[i] * w;
#pragma omp simd
            for (int k = 0; k < NODES_PADDED; k++) {
                a[k] += s[k] * x;
                b_[k] += s[k] * y;
                c[k] += s[k] * w;
            }
            z_re += x;
            z_im += y;
            h += w;
        }
        if (n == 0) continue;
        float* m = moments + 3 + d * per;
        for (int k = 0; k < n; k++) {
            m[k] = a[k];
            m[n + k] = b_[k];
            m[2 * n + k] = c[k];
        }
        for (int i = 0; i < n * (n + 1) / 2; i++) m[3 * n + i] = gram[i];
    }
    moments[0] = z_re;
    moments[1] = z_im;
    moments[2] = h;
}

}  // namespace gwsl
