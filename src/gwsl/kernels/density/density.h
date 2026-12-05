// The density ln(L pi V) of a point of the unit cube, computed in turn on one thread: the chart, the likelihood with
// its linear-free shift, and the prior with the bounds of the shifted time. The aligned-spin density in the form for
// the CPU (aligned_cpu.h), and the point and density of IMRPhenomXPHM (precessing.h), whose point the GPU's front
// kernel takes too (precessing_gpu.cuh).
#pragma once

#include "density/chart.h"
#include "likelihood/aligned.h"
#include "likelihood/aligned_cpu.h"

namespace gwsl {

// The density in the form for one thread (the CPU): the waveform set up in double precision, the bins with the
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

// The point without its linear-free shift (in p->t_c and tau: the times before it), and what the shift needs (M_c, q and
// the aligned spin components, for precessing_shift); false outside the chart
GWSL_HD bool precessing_point_unshifted(const Chart& c, const PrecessingTables& t, const float* u, PrecessingPoint* p,
                                       double* log_prior, double* tau, float* shift_of) {
    for (int i = 0; i < c.n_dimensions; i++)
        if (!(u[i] > 0.0f && u[i] < 1.0f)) return false;
    const PrecessingChartPoint x = precessing_chart_point(c, t, u);
    if (!x.inside) return false;
    shift_of[0] = (float)x.M_c;
    shift_of[1] = (float)x.q;
    shift_of[2] = (float)(x.a[0] * cos(x.tilt[0]));
    shift_of[3] = (float)(x.a[1] * cos(x.tilt[1]));
    const double m_1 = x.M_c * pow(1.0 + x.q, 0.2) / pow(x.q, 0.6);
    p->m_1 = m_1;
    p->m_2 = x.q * m_1;
    lal_frame_spins(x, t.f_ref, p->m_1, p->m_2, &p->iota, p->chi_1, p->chi_2);
    p->d_L = x.d_L;
    p->ra = x.ra;
    p->dec = x.dec;
    p->psi = x.psi;
    p->t_c = x.t_c;
    *tau = x.tau;
    *log_prior = x.log_prior + (double)c.log_volume;
    return true;
}

// The linear-free shift of a point (precessing_point_unshifted) and its t_c with it; false where the times leave the prior
GWSL_HD bool precessing_point_shift(const Chart& c, const PrecessingTables& t, const float* shift_of, double tau,
                                    PrecessingPoint* p) {
    const float shift = precessing_shift(t.linear_free, t.n_edges, shift_of[0], shift_of[1], shift_of[2], shift_of[3]);
    const double t_det = tau + (double)shift, t_c = p->t_c + (double)shift;
    if (!((t_det > c.t[0]) & (t_det < c.t[1]) & (t_c > c.t_c[0]) & (t_c < c.t_c[1]))) return false;
    p->t_c = t_c;
    return true;
}

// The point of the precessing likelihood (precessing.h) at a point u of the precessing chart (chart.h), with the log
// prior and log volume: the chart and the prior in double precision, then the linear-free shift. False outside the
// prior.
GWSL_HD bool precessing_point(const Chart& c, const PrecessingTables& t, const float* u, PrecessingPoint* p,
                              double* log_prior) {
    for (int i = 0; i < c.n_dimensions; i++)
        if (!(u[i] > 0.0f && u[i] < 1.0f)) return false;
    const PrecessingChartPoint x = precessing_chart_point(c, t, u);
    if (!x.inside) return false;
    const float shift = precessing_shift(t.linear_free, t.n_edges, (float)x.M_c, (float)x.q,
                                         (float)(x.a[0] * cos(x.tilt[0])), (float)(x.a[1] * cos(x.tilt[1])));
    if (!precessing_time_inside(c, x, (double)shift)) return false;
    const double m_1 = x.M_c * pow(1.0 + x.q, 0.2) / pow(x.q, 0.6);
    p->m_1 = m_1;
    p->m_2 = x.q * m_1;
    lal_frame_spins(x, t.f_ref, p->m_1, p->m_2, &p->iota, p->chi_1, p->chi_2);
    p->d_L = x.d_L;
    p->ra = x.ra;
    p->dec = x.dec;
    p->psi = x.psi;
    p->t_c = x.t_c + (double)shift;
    *log_prior = x.log_prior + (double)c.log_volume;
    return true;
}

// The physical parameters of the precessing likelihood called from JAX (gwsl.kernels.CompiledPrecessingLikelihood), in
// the order of gwsl.rungs.PRECESSING_PARAMETERS, with t_c before the linear-free shift
constexpr int N_PRECESSING_PARAMETERS = 14;

// The point of the precessing likelihood at the physical parameters x, as precessing_point makes it from a point of the
// chart: the masses and the spins in LAL's frame in double precision, and t_c with the linear-free shift, which is
// returned
GWSL_HD float precessing_physical_point(const PrecessingTables& t, const double* x, PrecessingPoint* p) {
    PrecessingChartPoint c;
    c.M_c = x[0];
    c.q = x[1];
    c.a[0] = x[2];
    c.a[1] = x[3];
    c.tilt[0] = x[4];
    c.tilt[1] = x[5];
    c.phi_12 = x[6];
    c.phi_jl = x[7];
    c.theta_jn = x[8];
    const float shift = precessing_shift(t.linear_free, t.n_edges, (float)c.M_c, (float)c.q,
                                         (float)(c.a[0] * cos(c.tilt[0])), (float)(c.a[1] * cos(c.tilt[1])));
    const double m_1 = c.M_c * pow(1.0 + c.q, 0.2) / pow(c.q, 0.6);
    p->m_1 = m_1;
    p->m_2 = c.q * m_1;
    lal_frame_spins(c, t.f_ref, p->m_1, p->m_2, &p->iota, p->chi_1, p->chi_2);
    p->d_L = x[9];
    p->ra = x[10];
    p->dec = x[11];
    p->psi = x[12];
    p->t_c = x[13] + (double)shift;
    return shift;
}

// The density of a point of the precessing chart, in turn (the CPU)
GWSL_HD float precessing_log_density(const Chart& c, const PrecessingTables& t, const float* u,
                                     const PrecessingWorkspace& ws) {
    PrecessingPoint p;
    double log_prior;
    if (!precessing_point(c, t, u, &p, &log_prior)) return -INFINITY;
    const float log_l = precessing_log_likelihood(t, p, ws);
    const double out = (double)log_l + log_prior;
    return out == out && log_l > -INFINITY ? (float)out : -INFINITY;
}

}  // namespace gwsl
