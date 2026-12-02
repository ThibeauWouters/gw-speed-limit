// IMRPhenomXPHM-SpinTaylor (PrecVersion 320 with PhenomXPFinalSpinMod 2, the arguments of the LVK analyses of O4), as
// gwsl.xphm_st computes it with ripple: the co-precessing modes of IMRPhenomXHM (modes.h) twisted up with the
// precession angles of the SpinTaylor equations (spintaylor.h), and, where those angles cannot be found, with the MSA
// angles of PrecVersion 223 (msa.h), as LAL falls back to them.
//
// xphm_st_setup integrates the equations of a source and prepares everything that depends only on the source; the
// nodes of the solution go to memory that the caller gives (NodeSlots). xphm_st_pieces then gives the five modes and
// their twist factors at one frequency, as xphm_pieces does (xphm.h), so that a CPU loop over the frequencies and the
// threads of a GPU call it alike. A slot that is too small for the solution makes xphm_st_setup return FULL, and the
// caller gives it larger slots, up to MAX_CAPACITY nodes a side (a solve has some 20 to 100 nodes a side).
//
// The final spin is that of the in-plane spins at f_ref, limited to 1 for the SpinTaylor angles as in ripple; where the
// MSA angles are taken it is not limited, as in gwsl.xphm with final_spin_mod=2 (see xphm.h). Everything is in double
// precision. The solve takes some 20 steps a side at its tolerance of 1e-6 (about 40 at 1e-8), so it costs little in
// either precision, and single precision, with a rounding of 6e-8, would leave little room below that tolerance; the
// modes need double precision for their phase (xphm.h).
#pragma once

#include "waveforms/xphm/spintaylor.h"
#include "waveforms/xphm/xphm.h"

namespace gwsl {
namespace xphm {

// What the angles need of the data: the lowest frequency and the frequency step of the data, which set LAL's start of
// the angles and its grid of gamma, the largest frequency [Hz], and the tolerance of a step of the solve; and where the
// end of the inspiral angles is taken: from the last time sample before the root of LAL's energy test (the default,
// as the reference code), or with lal_end (the high-precision option) from LAL's last sample, past the root, found with
// LAL's own integration of the end of the inspiral (spintaylor_end)
struct SpinTaylorSettings {
    double f_min, delta_f, f_top, tol;
    bool lal_end;
};

struct XPHMST {
    XPHM w;                 // the modes, the observer and the cut; the MSA angles where msa is true
    bool msa;               // LAL's fallback to the MSA angles
    SpinTaylorRow row;
    SpinTaylorHead head;
    Nodes nodes;
};

// The set-up of a source in five parts, which a GPU runs as separate kernels (the solve a thread a side, the modes
// beside it): xphm_st_row, solve_side for each side, spintaylor_end (with lal_end), xphm_st_modes and xphm_st_finish.
// xphm_st_setup runs them in turn.

// The row of the solve; true where the solve is to be made (false: LAL's fallback to the MSA angles)
GWSL_HD bool xphm_st_row(double m1, double m2, const double* chi1, const double* chi2, double inclination,
                         double phi_ref, double f_ref, const SpinTaylorSettings& s, XPHMST* w) {
    spintaylor_row(m1, m2, chi1, chi2, phi_ref, inclination, f_ref, s.f_min, s.delta_f, s.f_top, s.lal_end, &w->row);
    return !w->row.msa;
}

// The modes and the observer of the SpinTaylor angles, which do not depend on the solve
GWSL_HD void xphm_st_modes(double m1, double m2, const double* chi1, const double* chi2, double distance,
                           double inclination, double phi_ref, double f_ref, XPHMST* w) {
    const double total = m1 + m2;
    w->w.m_sec = lal_m_sec(m1, m2);
    w->w.amp0 = total * MRSUN * total * MTSUN / (distance * MPC);
    w->w.mf_cut = twist_cut(m1 * m2 / (total * total), chi1[2], chi2[2], w->w.m_sec);
    const JFrame frame = j_frame(m1, m2, chi1, chi2, phi_ref, inclination, f_ref, false);
    harmonics(frame.theta_jn, w->w.observer.y);
    w->w.observer.cos_2zeta = cos(2.0 * frame.zeta);
    w->w.observer.sin_2zeta = sin(2.0 * frame.zeta);
    modes_setup(m1, m2, chi1[2], chi2[2], f_ref, FinalSpin{w->row.final_spin, w->row.final_spin}, &w->w.modes);
}

// After the solve of both sides (r; ignored where the row has no solve): the status in the head, and w->msa where LAL
// falls back to the MSA angles (whose set-up, xphm_setup with final spin mod 2, replaces the modes). Returns VALID, FULL
// (the slots are too small) or FAILED (a step of the solve became too small; no waveform); with VALID and not w->msa the
// table is to be made (spintaylor_table).
GWSL_HD int xphm_st_status(double m1, double m2, const double* chi1, const double* chi2, double distance,
                           double inclination, double phi_ref, double f_ref, const SideResult* r, XPHMST* w) {
    SpinTaylorHead& h = w->head;
    h = SpinTaylorHead{};
    h.status = NO_SOLVE;
    if (!w->row.msa) {
        h.status = r[0].status > r[1].status ? r[0].status : r[1].status;
        if (h.status == FULL || h.status == FAILED) return h.status;
        h.count[0] = r[0].count;
        h.count[1] = r[1].count;
        h.u_end = r[1].u_end;
        h.t_end = r[1].t_end;
        h.last = r[1].last;
        h.u_ref = r[1].u_ref;
    }
    w->msa = h.status == NO_SOLVE;
    return VALID;
}

// xphm_st_status, then the set-up of the MSA angles or the end of the inspiral angles, the MRD continuation and the table
// of gamma
GWSL_HD int xphm_st_finish(double m1, double m2, const double* chi1, const double* chi2, double distance,
                           double inclination, double phi_ref, double f_ref, const SideResult* r,
                           const NodeSlots& slots, XPHMST* w) {
    const int status = xphm_st_status(m1, m2, chi1, chi2, distance, inclination, phi_ref, f_ref, r, w);
    if (status == VALID && w->msa) xphm_setup(m1, m2, chi1, chi2, distance, inclination, phi_ref, f_ref, &w->w, 2);
    if (status != VALID || w->msa) return status;
    SpinTaylorHead& h = w->head;
    spintaylor_table(w->row, slots, &h);
    w->nodes = nodes_of(slots, h.count[0], h.count[1], h.u_ref);
    return VALID;
}

// The source (the arguments of xphm_setup) with the settings of the data, in turn. Returns VALID, FULL (the slots are
// too small) or FAILED (a step of the solve became too small; the source has no waveform). gate, with s.lal_end: LAL's
// integration of the end of the inspiral only where it is needed (spintaylor_end_needed); false runs it for every source
// (the tests).
GWSL_HD int xphm_st_setup(double m1, double m2, const double* chi1, const double* chi2, double distance,
                          double inclination, double phi_ref, double f_ref, const SpinTaylorSettings& s,
                          const NodeSlots& slots, XPHMST* w, bool gate = true) {
    SideResult r[2];
    if (xphm_st_row(m1, m2, chi1, chi2, inclination, phi_ref, f_ref, s, w)) {
        for (int side = 0; side < 2; ++side) r[side] = solve_side(w->row, side, s.tol, slots);
        if (s.lal_end && r[0].status == VALID && r[1].status == VALID)
            r[1].last = spintaylor_last(w->row, slots, r[0], r[1], gate);
    }
    const int status = xphm_st_finish(m1, m2, chi1, chi2, distance, inclination, phi_ref, f_ref, r, slots, w);
    if (status == VALID && !w->msa) xphm_st_modes(m1, m2, chi1, chi2, distance, inclination, phi_ref, f_ref, w);
    return status;
}

// The pieces at the frequency f [Hz]: h, t_plus, t_cross, each N_MODES values (see xphm.h)
template <class T = double>
GWSL_HD void xphm_st_pieces(const XPHMST& w, double f, Complex* h, Complex* t_plus, Complex* t_cross) {
    if (w.msa) {
        xphm_pieces<T>(w.w, f, h, t_plus, t_cross);
        return;
    }
    xphm_coprecessing(w.w, f, h);
    const double Mf = f * w.w.m_sec;
    Angles a;
    for (int j = 0; j < 4; ++j) {   // the angles of a mode with m' are those of the orbital frequency 2 Mf / m'
        double alpha;
        spintaylor_angles(w.row, w.head, w.nodes, Mf * (2.0 / (j + 1)), &alpha, &a.cos_beta[j], &a.epsilon[j]);
        a.exp_alpha[j] = phasor(alpha);
    }
    twist_factors<T>(w.w.observer, a, t_plus, t_cross);
}

// The state of a source along the edges of the likelihood (xphm_edge): the cursors of the nodes of each m'
struct EdgeState {
    MassPowers mass;
    Complex alpha_offset;
    AngleCursor cursor[4];
};

// sequential: the cursors follow increasing frequencies from the first node; otherwise each finds its node by the search
GWSL_HD EdgeState xphm_st_edges(const XPHMST& w, bool sequential = true) {
    EdgeState s;
    s.mass = mass_powers(w.w.m_sec);
    s.alpha_offset = phasor(w.msa ? 0.0 : w.row.alpha_off);
    const NodeCursor c = sequential ? node_cursor(w.nodes) : node_cursor_unset();
    for (int j = 0; j < 4; ++j) s.cursor[j] = {c, c};
    return s;
}

// The pieces at the next edge, with powers p of f (see xphm_edge)
template <class T = double>
GWSL_HD bool xphm_st_edge(const XPHMST& w, EdgeState* s, const double* p, Complex* h, Complex* t_plus,
                          Complex* t_cross) {
    if (w.msa) return xphm_edge<T>(w.w, s->mass, p, h, t_plus, t_cross);
    double inv_third;
    const Powers x = edge_powers_of_mf(s->mass, p, &inv_third);
    if (!(x.mf <= w.w.mf_cut)) return false;
    xphm_coprecessing_at(w.w, x, h);
    // (2 pi / m')^(-1/3): u at the angle frequency 2 Mf / m' from (Mf)^(-1/3)
    constexpr double scale[4] = {0.5419260701392891, 0.6827840632552957, 0.781592641796772, 0.8602540138280996};
    Angles a;
    for (int j = 0; j < 4; ++j) {
        const double mp = j + 1;
        spintaylor_rotation(w.row, w.head, w.nodes, x.mf * (2.0 / mp), scale[j] * inv_third, x.inv * (0.5 * mp),
                            s->alpha_offset, &s->cursor[j], &a.exp_alpha[j], &a.cos_beta[j], &a.epsilon[j]);
    }
    twist_factors<T>(w.w.observer, a, t_plus, t_cross);
    return true;
}

// -------------------------------------------------------------------------------------- the MSA angles as nodes
// The edges of the binned likelihood take every angle from nodes of the SpinTaylor form, so that a row with LAL's
// fallback to the MSA angles has no other code path on the GPU (precessing_msa_nodes in precessing_gpu.cuh), and the
// CPU takes the same nodes (precessing_edges in precessing.h): cos(alpha), sin(alpha), cos(beta) and alpha - epsilon as
// quartics in u, MSA_NODES nodes on side 1 of the row's slots. MSA_LOW of them have equal lengths in u from the lowest
// angle frequency (m' = 4 at the start of the solve, x_lo) to Mf = 0.3, the largest angle frequency of m' = 2 below the
// cut of the twist; the others go on to Mf = 0.66, the largest of m' = 1. Above 0.3 the MSA formulas are not smooth and
// the modes have no amplitude; the node at 0.3 keeps that part out of the fit below it. 56 nodes give the angles to
// 4e-8 rad above 300 solar masses and to 4e-6 rad at 40 solar masses. The pieces of xphm_st_pieces (the summary data
// and the exact likelihood of the refits) take the MSA angles themselves.
constexpr int MSA_NODES = 64, MSA_LOW = 56, MSA_POINTS = 4 * MSA_NODES + 1;

struct MsaSpan {
    double u0, u1, u2;      // u at the lowest angle frequency, at Mf = 0.3 and at Mf = 0.66
};

GWSL_HD MsaSpan msa_span(const SpinTaylorRow& row) {
    MsaSpan s;
    s.u1 = inv_cbrt(PI * 0.3);
    s.u2 = inv_cbrt(PI * 0.66);
    s.u0 = fmax(cbrt(row.x_lo), 1.02 * s.u1);
    return s;
}

// u of point e (e < MSA_POINTS): 4 steps for each node
GWSL_HD double msa_u(const MsaSpan& s, int e) {
    const double k = 0.25 * e;
    return e <= 4 * MSA_LOW ? s.u0 + (s.u1 - s.u0) * (k * (1.0 / MSA_LOW))
                            : s.u1 + (s.u2 - s.u1) * ((k - MSA_LOW) * (1.0 / (MSA_NODES - MSA_LOW)));
}

// The 4 values of a node at point e: cos(alpha), sin(alpha), cos(beta), alpha - epsilon. A value that is not finite
// becomes 0 (the MSA formulas above Mf = 0.3), so that every node is finite.
GWSL_HD void msa_point(const Msa& m, const MsaSpan& s, int e, double* v) {
    const double w = 1.0 / msa_u(s, e);
    double alpha, epsilon, cos_beta;
    msa_angles_v(m, w, log(w), &alpha, &epsilon, &cos_beta);
    const bool ok = alpha - alpha == 0.0 && epsilon - epsilon == 0.0 && cos_beta - cos_beta == 0.0;
    v[0] = ok ? cos(alpha) : 1.0;
    v[1] = ok ? sin(alpha) : 0.0;
    v[2] = ok ? cos_beta : 0.0;
    v[3] = ok ? alpha - epsilon : 0.0;
}

// Node k, to the slot of side 1
GWSL_HD void msa_node(const MsaSpan& s, const double (*point)[4], int k, const NodeSlots& slots) {
    const double u = msa_u(s, 4 * k);
    slots.u[1][k] = u;
    fit_node(point + 4 * k, msa_u(s, 4 * k + 4) - u, slots.c[1] + (long)k * NODE);
}

// The head and the row of the solve for angles that come from the nodes at every frequency: every u on side 1, no
// MRD part, alpha the direction of the node's (l_x, l_y), epsilon = -(G - alpha): no offsets and no shift of gamma
GWSL_HD void msa_nodes_head(const NodeSlots& slots, XPHMST* w) {
    SpinTaylorHead& h = w->head;
    h = SpinTaylorHead{};
    h.status = VALID;
    h.count[0] = 0;
    h.count[1] = MSA_NODES;
    h.u_ref = 1e300;
    h.f_trans = 1e300;
    h.f_switch = 1e300;
    w->row.shift = 0.0;
    w->row.alpha_off = 0.0;
    w->row.eps0 = 0.0;
    w->nodes = nodes_of(slots, 0, MSA_NODES, h.u_ref);
}

// All of it in one thread (the CPU, and a row solved again in the pool of the GPU)
GWSL_HD void msa_nodes(const NodeSlots& slots, XPHMST* w) {
    const MsaSpan s = msa_span(w->row);
    double point[MSA_POINTS][4];
    for (int e = 0; e < MSA_POINTS; ++e) msa_point(w->w.msa, s, e, point[e]);
    for (int k = 0; k < MSA_NODES; ++k) msa_node(s, point, k, slots);
    msa_nodes_head(slots, w);
}

}  // namespace xphm
}  // namespace gwsl
