// The density ln(L pi V) of a point of the unit cube, computed in turn on one thread (the CPU): the chart, the
// likelihood with its linear-free shift (likelihood.h), and the prior with the bounds of the shifted time.
#pragma once

#include "chart.h"

namespace gwsl {

GWSL_HD float log_density(const Chart& c, const Tables& t, const float* u, const Workspace& ws) {
    for (int i = 0; i < c.n_dimensions; i++)
        if (!(u[i] > 0.0f && u[i] < 1.0f)) return -INFINITY;
    ChartPoint x = chart_point(c, t, u);
    if (!x.inside) return -INFINITY;
    Waveform w = setup_waveform(t, x.p);
    float sum = 0.0f;
    for (int e = 0; e < t.n_edges; e++) sum += edge(t, w, e, ws.edges + 2 * e);
    float shift = linear_free_shift(t, sum);
    if (!time_inside(c, x, shift)) return -INFINITY;
    Extrinsic e = extrinsic(t, x.p, shift);
    for (int i = 0; i < t.n_detectors * t.n_bins; i++) bin(t, e, ws.edges, i, ws.bins + 3 * i);
    for (int m = 0; m < n_moments(t); m++) ws.moments[m] = moment(t, ws.bins, m);
    float out = marginalise(t, ws.moments) + x.log_prior + c.log_volume;
    return out == out ? out : -INFINITY;
}

// The same density in the form for one thread (the CPU): the waveform set up in double precision, the bins with the
// phasors once for each edge, and the moments in one pass over the bins. ws needs the calibration products (calibration_products) and scratch of
// 2 n_edges floats besides the workspace.
struct ThreadScratch {
    const float* pairs;
    const float* nodes;
    float* phasors;
};

GWSL_HD float log_density_fast(const Chart& c, const Tables& t, const float* u, const Workspace& ws,
                               const ThreadScratch& s) {
    for (int i = 0; i < c.n_dimensions; i++)
        if (!(u[i] > 0.0f && u[i] < 1.0f)) return -INFINITY;
    ChartPoint x = chart_point(c, t, u);
    if (!x.inside) return -INFINITY;
    double intrinsic[N_PARAMETERS];
    chart_intrinsic(c, u, intrinsic);
    Waveform w = setup_waveform_double(t, intrinsic);
    float shift = linear_free_shift(t, edges_fast(t, w, ws.edges));
    if (!time_inside(c, x, shift)) return -INFINITY;
    Extrinsic e = extrinsic(t, x.p, shift);
    bins_by_detector(t, e, ws.edges, s.phasors, ws.bins);
    moments_by_bin(t, s.pairs, s.nodes, ws.bins, ws.moments);
    float out = marginalise_fast(t, ws.moments) + x.log_prior + c.log_volume;
    return out == out ? out : -INFINITY;
}

}  // namespace gwsl
