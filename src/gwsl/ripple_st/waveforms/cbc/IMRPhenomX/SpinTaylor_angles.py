"""Numerical (SpinTaylor) Euler angles for IMRPhenomXP(HM), PhenomXPrecVersion 320.

JAX port of the SpinTaylor branch of ``LALSimIMRPhenomX_precession.c``:

* ``IMRPhenomX_InspiralAngles_SpinTaylor``: coarse backward/forward PN integration from
  fRef, ``appendTS`` stitching, fine re-integration of the tail.
* ``IMRPhenomX_InterpolateAlphaBeta_SpinTaylor``: J-frame alpha/cos(beta) nodes, natural
  cubic splines (gsl ``cspline``), end of inspiral, FinalSpinMod=4 final-spin update and
  the ``alphaMRD_coeff`` / ``betaMRD_coeff`` analytic continuation (versions 32x).
* ``IMRPhenomX_InterpolateGamma_SpinTaylor`` / ``gamma_from_alpha_cosbeta``: the minimal
  rotation condition.  LAL integrates it with Boole's rule on a uniform grid of step d and
  splines the result; node i holds the integral up to x_{i+1}.  We evaluate the same
  quantity analytically: gamma_spline(x) = F(x + d) - F(x_min + d) with F the exact integral
  of -cos(beta) dalpha/df (piecewise degree-5 polynomial on the alpha/cosbeta spline
  segments, log-space Gauss-Legendre for the MRD continuation), switching integrands at
  the same grid node as LAL.

All array shapes are static: the PN integration uses fixed-size buffers given by
``SpinTaylorBuffers``; samples beyond LAL's output length are masked.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from gwsl.ripple_st.constants import MSUN, MTSUN, PI, C, G
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX import SpinTaylor_PN as stpn
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX.IMRPhenomXHM import (
    evaluate_QNMfit_fdamp21,
)
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX.LALSimIMRPhenomX_precession import (
    IMRPhenomX_rotate_y,
    IMRPhenomX_rotate_z,
    XLALSimIMRPhenomXatan2tol,
    XLALSimIMRPhenomXLPNAnsatz,
)

REAL4_EPS = 1.1920928955078125e-07
MAX_TOL_ATAN = 1.0e-15


class SpinTaylorBuffers(NamedTuple):
    """Static buffer sizes for the SpinTaylor PN integration.

    n_back / n_fwd: maximum number of coarse grid samples of the backward (fRef -> fmin)
    and forward (fRef -> fCut) integrations; n_fine: fine samples of the tail
    (LAL restarts ~9 coarse = ~90 fine steps before the end).  att_*: maximum number of
    adaptive RKF45 step attempts of each integration.
    """

    n_back: int = 4096
    n_fwd: int = 2048
    n_fine: int = 256
    att_back: int = 3000
    att_fwd: int = 3000
    att_fine: int = 1500
    # > 0: spline nodes = this many dense-output points per accepted RKF45 step of the coarse integrations instead
    # of LAL's uniform coarse time grid (n_back / n_fwd then unused): ~1e3 instead of up to ~1e6 nodes
    nodes_per_step: int = 0
    # stop the RKF45 loops once every member of a vmap batch has stopped (same result, see rkf45_adaptive_steps);
    # only used with nodes_per_step > 0
    early_exit: bool = False
    # lean integration for sampling (``spintaylor_pn_nodes_lean``), same nodes; only used with nodes_per_step > 0
    lean: bool = False
    # RKF45 tolerance of the backward integration (lean path only): its end only sets the first node, so it need not follow
    # LAL's step sequence, unlike the forward and fine ones, whose stopping test sets the last node
    tol_back: float = 1.0e-12
    # > 0 (lean path): static number of spline nodes, far below the bound nodes_per_step (att_back + att_fwd) + n_fine for
    # most systems; a system needing more returns NaN (ok = False). Size it from the prior (dev_scripts/pn_usage_pe.py)
    n_nodes: int = 0


# --------------------------------------------------------------------------------------
# natural cubic spline on a masked, fixed-size buffer (gsl_interp_cspline)
# --------------------------------------------------------------------------------------
class CubicSpline(NamedTuple):
    x: Array  # (N,) knots; entries >= n are finite padding beyond the last knot
    y: Array  # (N,)
    c: Array  # (N,) gsl "c" coefficients = y''/2
    n: Array  # number of valid knots


def _pad_knots(x, y, n):
    """Pad x (N,) and y (N,) or (N, k) beyond the first n knots (finite, increasing x)."""
    N = x.shape[0]
    idx = jnp.arange(N)
    valid = idx < n
    x_last = x[n - 1]
    y_last = y[n - 1]
    x = jnp.where(valid, x, x_last + (idx - n + 1).astype(x.dtype))
    y = jnp.where(valid.reshape((N,) + (1,) * (y.ndim - 1)), y, y_last)
    return x, y


def _shift(a: Array, s: int, fill: float) -> Array:
    """a[i + s] with ``fill`` outside the array (s may be negative)."""
    pad = jnp.full((min(abs(s), a.shape[0]),) + a.shape[1:], fill, dtype=a.dtype)
    if abs(s) >= a.shape[0]:
        return pad
    return jnp.concatenate([a[s:], pad]) if s > 0 else jnp.concatenate([pad, a[:s]])


def spline_tridiagonal_solve(dl: Array, d: Array, du: Array, rhs: Array, levels: int = 6) -> Array:
    """Solve a cubic-spline tridiagonal system (N,) with right-hand sides (N, k) by parallel cyclic reduction.

    Each level eliminates the two neighbours at distance s = 2^level from every row at once, which only needs
    array shifts: no sequential sweep, unlike Thomas / LAPACK gtsv / cuSPARSE gtsv2, so the cost on a GPU does not
    grow with the latency of N loop iterations. Spline rows (h_{i-1}, 2 (h_{i-1} + h_i), h_i) have
    (|dl| + |du|) / d = rho = 1/2 at most, whatever the knots, and a level maps rho -> rho^2 / (2 - rho^2):
    0.14, 0.010, 5e-5, 1e-9, 1e-18, 6e-37. Hence six levels, not log2(N), reach a diagonal matrix to far below round-off.
    """
    b = rhs
    for level in range(levels):
        s = 2**level
        a_m = dl / _shift(d, -s, 1.0)
        a_p = du / _shift(d, s, 1.0)
        b = b - a_m[:, None] * _shift(b, -s, 0.0) - a_p[:, None] * _shift(b, s, 0.0)
        d, dl, du = (
            d - a_m * _shift(du, -s, 0.0) - a_p * _shift(dl, s, 0.0),
            -a_m * _shift(dl, -s, 0.0),
            -a_p * _shift(du, s, 0.0),
        )
    return b / d[:, None]


def natural_cubic_splines(x: Array, ys: Array, n: Array) -> tuple[CubicSpline, ...]:
    """gsl cspline (natural boundary conditions) on the first n knots of x for each column of ys (N, k).

    All columns share the knots, hence the tridiagonal matrix: one solve with k right-hand sides (same result
    per column as k separate solves).
    """
    N = x.shape[0]
    x, ys = _pad_knots(x, ys, n)
    idx = jnp.arange(N)
    h = jnp.diff(x)  # (N-1,)
    dy = jnp.diff(ys, axis=0)  # (N-1, k)
    # interior rows i = 1..n-2:  h_{i-1} c_{i-1} + 2(h_{i-1}+h_i) c_i + h_i c_{i+1} = 3(dy_i/h_i - dy_{i-1}/h_{i-1})
    hm = jnp.concatenate([jnp.zeros(1), h])  # h_{i-1}
    hp = jnp.concatenate([h, jnp.zeros(1)])  # h_i
    zk = jnp.zeros((1, ys.shape[1]))
    dym = jnp.concatenate([zk, dy])
    dyp = jnp.concatenate([dy, zk])
    interior = (idx >= 1) & (idx <= n - 2)
    hm_s = jnp.where(interior, hm, 1.0)
    hp_s = jnp.where(interior, hp, 1.0)
    d = jnp.where(interior, 2.0 * (hm + hp), 1.0)
    dl = jnp.where(interior, hm, 0.0)
    du = jnp.where(interior, hp, 0.0)
    rhs = jnp.where(interior[:, None], 3.0 * (dyp / hp_s[:, None] - dym / hm_s[:, None]), 0.0)
    dl = dl.at[0].set(0.0)
    du = du.at[-1].set(0.0)
    c = spline_tridiagonal_solve(dl, d, du, rhs)
    return tuple(CubicSpline(x=x, y=ys[:, k], c=c[:, k], n=n) for k in range(ys.shape[1]))


def natural_cubic_spline(x: Array, y: Array, n: Array) -> CubicSpline:
    """gsl cspline (natural boundary conditions) on the first n knots of x, y."""
    return natural_cubic_splines(x, y[:, None], n)[0]


def searchsorted_right_uniform(knots: Array, q: Array, q0, dq) -> Array:
    """``jnp.searchsorted(knots, q, side="right")`` for sorted ``knots`` and non-decreasing queries q_i ~ q0 + i dq
    (up to round-off), without a per-query binary search.

    For each knot, r = #{i : q_i < knot} follows from ceil((knot - q0) / dq), corrected against the actual q values
    (the estimate is off by at most one); then #{knots <= q_i} = #{knots : r <= i}, a histogram of r and a
    cumulative sum. Same integers as the search, O(len(knots) + len(q)).
    """
    M = q.shape[0]
    g = jnp.clip(jnp.ceil((knots - q0) / dq), 0, M).astype(jnp.int32)
    for _ in range(2):
        g = jnp.where((g > 0) & (q[jnp.clip(g - 1, 0, M - 1)] >= knots), g - 1, g)
    for _ in range(2):
        g = jnp.where((g < M) & (q[jnp.clip(g, 0, M - 1)] < knots), g + 1, g)
    return jnp.cumsum(jnp.zeros(M + 1, dtype=jnp.int32).at[g].add(1))[:M]


def _spline_segment(s: CubicSpline, xq: Array, i: Array | None = None):
    if i is None:
        i = jnp.searchsorted(s.x, xq, side="right") - 1
    i = jnp.clip(i, 0, s.n - 2)
    xi = s.x[i]
    h = s.x[i + 1] - xi
    yi = s.y[i]
    ci = s.c[i]
    ci1 = s.c[i + 1]
    b = (s.y[i + 1] - yi) / h - h * (ci1 + 2.0 * ci) / 3.0
    dd = (ci1 - ci) / (3.0 * h)
    return i, xq - xi, yi, b, ci, dd


def spline_eval(s: CubicSpline, xq: Array) -> Array:
    _, t, a, b, c, d = _spline_segment(s, xq)
    return a + t * (b + t * (c + t * d))


def spline_deriv(s: CubicSpline, xq: Array) -> Array:
    _, t, _, b, c, d = _spline_segment(s, xq)
    return b + t * (2.0 * c + 3.0 * d * t)


def _segment_coeffs(s: CubicSpline):
    """Per-segment polynomial coefficients a + b t + c t^2 + d t^3 (t = x - x_i)."""
    h = jnp.diff(s.x)
    a = s.y[:-1]
    c = s.c[:-1]
    c1 = s.c[1:]
    b = jnp.diff(s.y) / h - h * (c1 + 2.0 * c) / 3.0
    d = (c1 - c) / (3.0 * h)
    return a, b, c, d, h


def _poly_prod_integral(A, B, Cc, D, b, c, d, tau):
    """int_0^tau (A + B t + C t^2 + D t^3)(b + 2c t + 3d t^2) dt."""
    p0 = A * b
    p1 = 2.0 * A * c + B * b
    p2 = 3.0 * A * d + 2.0 * B * c + Cc * b
    p3 = 3.0 * B * d + 2.0 * Cc * c + D * b
    p4 = 3.0 * Cc * d + 2.0 * D * c
    p5 = 3.0 * D * d
    return tau * (
        p0
        + tau
        * (
            p1 / 2.0
            + tau * (p2 / 3.0 + tau * (p3 / 4.0 + tau * (p4 / 5.0 + tau * (p5 / 6.0))))
        )
    )


def cosbeta_dalpha_cumulative(s_alpha: CubicSpline, s_cosb: CubicSpline):
    """Cumulative exact integral of cosb_spline * alpha_spline' at the knots (same knots)."""
    _a, b, c, d, h = _segment_coeffs(s_alpha)
    A, B, Cc, D, _ = _segment_coeffs(s_cosb)
    seg = _poly_prod_integral(A, B, Cc, D, b, c, d, h)
    valid = jnp.arange(seg.shape[0]) < s_alpha.n - 1
    seg = jnp.where(valid, seg, 0.0)
    return jnp.concatenate([jnp.zeros(1), jnp.cumsum(seg)])


def cosbeta_dalpha_integral_to(s_alpha, s_cosb, cum, xq):
    """int_{x_0}^{xq} cosb_spline * alpha_spline' df (exact)."""
    i, t, _, b, c, d = _spline_segment(s_alpha, xq)
    _, _, A, B, Cc, D = _spline_segment(s_cosb, xq)
    return cum[i] + _poly_prod_integral(A, B, Cc, D, b, c, d, t)


# --------------------------------------------------------------------------------------
# MRD continuation (alphaMRD_coeff, betaMRD_coeff, alphaMRD, betaMRD, dalphaMRD)
# --------------------------------------------------------------------------------------
class AngleMRDParams(NamedTuple):
    aRD: Array
    bRD: Array
    cRD: Array
    beta_a: Array
    beta_b: Array
    beta_c: Array
    beta_d: Array
    dfdamp: Array
    flat_RD: Array
    cosbeta_sign: Array


def alpha_mrd(Mf, p: AngleMRDParams):
    Mf2 = Mf * Mf
    Mf4 = Mf2 * Mf2
    return -(p.aRD + p.bRD / Mf4 + p.cRD / Mf2)


def dalpha_mrd(Mf, p: AngleMRDParams):
    Mf2 = Mf * Mf
    Mf3 = Mf2 * Mf
    Mf5 = Mf2 * Mf3
    return 4.0 * p.bRD / Mf5 + 2.0 * p.cRD / Mf3


def beta_mrd(Mf, p: AngleMRDParams):
    kappa = 2.0 * PI * p.dfdamp
    Mf2 = Mf * Mf
    Mf3 = Mf2 * Mf
    beta = (
        jnp.exp(-Mf * kappa) / Mf * (p.beta_a / Mf + p.beta_b / Mf2 + p.beta_c / Mf3)
        + p.beta_d
    )
    return jnp.where(p.flat_RD, jnp.arccos(p.cosbeta_sign), beta)


def _alpha_mrd_coeffs(s_alpha, fmaxPN):
    f1 = 0.97 * fmaxPN
    f2 = 0.99 * fmaxPN
    f1sq = f1 * f1
    f2sq = f2 * f2
    f1cube = f1sq * f1
    alpha1 = -spline_eval(s_alpha, f1)
    dalpha1 = -spline_deriv(s_alpha, f1)
    alpha2 = -spline_eval(s_alpha, f2)
    den = 2.0 * (f1sq - f2sq) ** 2
    aC = (
        f1cube * (f1 - f2) * (f1 + f2) * dalpha1
        + 2.0 * (f1**4 - 2.0 * f1sq * f2sq) * alpha1
        + 2.0 * f2**4 * alpha2
    ) / den
    bC = (f1**4 * f2sq * (f1 * (f1 - f2) * (f1 + f2) * dalpha1 + 2.0 * f2sq * (-alpha1 + alpha2))) / den
    cC = (f1sq * (f1 * (-(f1**4) + f2**4) * dalpha1 + 4.0 * f2**4 * (alpha1 - alpha2))) / den
    return aC, bC, cC


def _beta_mrd_coeffs(s_cosb, fmaxPN, fmax_inspiral, afinal, Mfinal, fdamp, off_override=None):
    dfdamp = evaluate_QNMfit_fdamp21(afinal) / Mfinal - fdamp
    kappa = 2.0 * PI * dfdamp
    f1 = 0.97 * fmaxPN
    f2 = 0.98 * fmaxPN
    f1sq = f1 * f1
    f2sq = f2 * f2
    ef1 = jnp.exp(kappa * f1)
    ef2 = jnp.exp(kappa * f2)
    cosbeta1 = spline_eval(s_cosb, f1)
    dcosbeta2 = spline_deriv(s_cosb, f2)
    cosbeta2 = spline_eval(s_cosb, f2)
    cosbetamax = spline_eval(s_cosb, fmax_inspiral)
    flat = (jnp.abs(cosbeta1) > 1) | (jnp.abs(cosbeta2) > 1) | (jnp.abs(cosbetamax) > 1)
    cb1 = jnp.clip(cosbeta1, -1.0, 1.0)
    cb2 = jnp.clip(cosbeta2, -1.0, 1.0)
    beta1 = jnp.arccos(cb1)
    beta2 = jnp.arccos(cb2)
    sqrtarg = 1.0 - cb2 * cb2
    dbeta2 = -dcosbeta2 / jnp.sqrt(jnp.where(sqrtarg <= 0.0, 1.0, sqrtarg))
    if off_override is None:
        off = jnp.where(cosbetamax < 0.0, PI, 0.0)
    else:
        off = off_override
    den = (f1 - f2) ** 2
    aC = (
        -(ef1 * f1**4 * (off - beta1))
        + ef2
        * f2**3
        * (f2 * (-f1 + f2) * dbeta2 + (-(f2 * (3 + f2 * kappa)) + f1 * (4 + f2 * kappa)) * (off - beta2))
    ) / den
    bC = (
        2 * ef1 * f1**4 * f2 * (off - beta1)
        + ef2
        * f2**3
        * ((f1 - f2) * f2 * (f1 + f2) * dbeta2 - (-(f2sq * (2 + f2 * kappa)) + f1sq * (4 + f2 * kappa)) * (off - beta2))
    ) / den
    cC = (
        -(ef1 * f1**4 * f2sq * (off - beta1))
        + ef2
        * f1
        * f2**4
        * (f2 * (-f1 + f2) * dbeta2 + (-(f2 * (2 + f2 * kappa)) + f1 * (3 + f2 * kappa)) * (off - beta2))
    ) / den
    zero = jnp.zeros_like(aC)
    return (
        jnp.where(flat, zero, aC),
        jnp.where(flat, zero, bC),
        jnp.where(flat, zero, cC),
        jnp.where(flat, zero, off),
        dfdamp,
        flat,
        jnp.copysign(1.0, cosbetamax),
    )


# --------------------------------------------------------------------------------------
# small PhenomX helpers
# --------------------------------------------------------------------------------------
def final_spin_2017(eta, chi1L, chi2L):
    """XLALSimIMRPhenomXFinalSpin2017 (m1 >= m2)."""
    delta = jnp.sqrt(jnp.maximum(1.0 - 4.0 * eta, 0.0))
    m1 = 0.5 * (1.0 + delta)
    m2 = 0.5 * (1.0 - delta)
    m1s = m1 * m1
    m2s = m2 * m2
    eta2 = eta * eta
    eta3 = eta2 * eta
    S = (m1s * chi1L + m2s * chi2L) / (m1s + m2s)
    S2 = S * S
    S3 = S2 * S
    dchi = chi1L - chi2L
    return (
        (3.4641016151377544 * eta + 20.0830030082033 * eta2 - 12.333573402277912 * eta3)
        / (1.0 + 7.2388440419467335 * eta)
        + (
            (m1s + m2s) * S
            + (
                (-0.8561951310209386 * eta - 0.09939065676370885 * eta2 + 1.668810429851045 * eta3) * S
                + (0.5881660363307388 * eta - 2.149269067519131 * eta2 + 3.4768263932898678 * eta3) * S2
                + (0.142443244743048 * eta - 0.9598353840147513 * eta2 + 1.9595643107593743 * eta3) * S3
            )
            / (1.0 + (-0.9142232693081653 + 2.3191363426522633 * eta - 9.710576749140989 * eta3) * S)
        )
        + (
            0.3223660562764661 * dchi * delta * (1.0 + 9.332575956437443 * eta) * eta2
            - 0.059808322561702126 * dchi * dchi * eta3
            + 2.3170397514509933 * dchi * delta * (1.0 - 3.2624649875884852 * eta) * eta3 * S
        )
    )


def precessing_final_spin_2017(eta, chi1L, chi2L, chi_inplane):
    """XLALSimIMRPhenomXPrecessingFinalSpin2017 (m1 >= m2)."""
    delta = jnp.sqrt(jnp.maximum(1.0 - 4.0 * eta, 0.0))
    q_factor = 0.5 * (1.0 + delta)
    af_parallel = final_spin_2017(eta, chi1L, chi2L)
    Sperp = chi_inplane * q_factor * q_factor
    return jnp.copysign(1.0, af_parallel) * jnp.sqrt(Sperp * Sperp + af_parallel * af_parallel)


def evaluate_QNMfit_fring22(a):
    a2 = a * a
    a3 = a2 * a
    a4 = a3 * a
    a5 = a4 * a
    a6 = a5 * a
    a7 = a6 * a
    return (
        0.05947169566573468
        - 0.14989771215394762 * a
        + 0.09535606290986028 * a2
        + 0.02260924869042963 * a3
        - 0.02501704155363241 * a4
        - 0.005852438240997211 * a5
        + 0.0027489038393367993 * a6
        + 0.0005821983163192694 * a7
    ) / (1 - 2.8570126619966296 * a + 2.373335413978394 * a2 - 0.6036964688511505 * a4 + 0.0873798215084077 * a6)


def evaluate_QNMfit_fdamp22(a):
    a2 = a * a
    a3 = a2 * a
    a4 = a3 * a
    a5 = a4 * a
    a6 = a5 * a
    return (
        0.014158792290965177
        - 0.036989395871554566 * a
        + 0.026822526296575368 * a2
        + 0.0008490933750566702 * a3
        - 0.004843996907020524 * a4
        - 0.00014745235759327472 * a5
        + 0.0001504546201236794 * a6
    ) / (1 - 2.5900842798681376 * a + 1.8952576220623967 * a2 - 0.31416610693042507 * a4 + 0.009002719412204133 * a6)


def chirp_time_bound(fstart, m1, m2, s1, s2, xp=jnp):
    """XLALSimInspiralChirpTimeBound (masses in solar masses). ``xp=np`` for trace-time (static) use."""
    M = m1 + m2
    eta = m1 * m2 / M / M
    chi = xp.abs(xp.where(xp.abs(s1) > xp.abs(s2), s1, s2))
    Msec = M * MSUN * G / C**3
    c0 = xp.abs(-5.0 * Msec / (256.0 * eta))
    c2 = 7.43 / 2.52 + 11.0 / 3.0 * eta
    c3 = (226.0 / 15.0) * chi
    c4 = 3.058673 / 0.508032 + 5.429 / 0.504 * eta + 6.17 / 0.72 * eta * eta
    v = xp.cbrt(PI * G * M * MSUN * fstart) / C
    return c0 * v**-8 * (1.0 + (c2 + (c3 + c4 * v) * v) * v * v)


def gamma_grid_deltaMF(fRef, m1, m2, chi1L, chi2L, Mtot):
    """get_deltaF_from_wfstruct: deltaMF used for LAL's gamma integration grid."""
    seglen = chirp_time_bound(fRef, m1, m2, chi1L, chi2L)
    deltaFv1 = 1.0 / jnp.maximum(4.0, jnp.power(2.0, jnp.ceil(jnp.log(seglen) / jnp.log(2.0))))
    deltaF = jnp.minimum(deltaFv1, 0.1)
    return deltaF * (MTSUN * Mtot)


# --------------------------------------------------------------------------------------
# J-frame (IMRPhenomXGetAndSetPrecessionVariables, convention 1)
# --------------------------------------------------------------------------------------
class JFrame(NamedTuple):
    thetaJ_Sf: Array
    phiJ_Sf: Array
    kappa: Array
    thetaJN: Array
    zeta_polarization: Array
    alpha0: Array
    epsilon0: Array
    LRef: Array
    J0: Array


def spintaylor_L_coeffs(eta, chi1L, chi2L):
    """3PN orbital angular momentum coefficients for PrecVersion 102/22x(0,1,4)/3xx."""
    delta = jnp.sqrt(jnp.maximum(1.0 - 4.0 * eta, 0.0))
    L0 = 1.0
    L1 = 0.0
    L2 = 3.0 / 2.0 + eta / 6.0
    L3 = (5 * (chi1L * (-2 - 2 * delta + eta) + chi2L * (-2 + 2 * delta + eta))) / 6.0
    L4 = (81 + (-57 + eta) * eta) / 24.0
    L5 = (
        -7
        * (
            chi1L * (72 + delta * (72 - 31 * eta) + eta * (-121 + 2 * eta))
            + chi2L * (72 + eta * (-121 + 2 * eta) + delta * (-72 + 31 * eta))
        )
    ) / 144.0
    L6 = (10935 + eta * (-62001 + eta * (1674 + 7 * eta) + 2214 * PI * PI)) / 1296.0
    return L0, L1, L2, L3, L4, L5, L6, 0.0, 0.0, 0.0


def j_frame(
    mass_1, mass_2, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z, v_ref, phiRef, inclination, L_coeffs
) -> JFrame:
    M = mass_1 + mass_2
    m1 = mass_1 / M
    m2 = mass_2 / M
    eta = m1 * m2
    LRef = XLALSimIMRPhenomXLPNAnsatz(v_ref, eta / v_ref, *L_coeffs)
    m1_2 = m1 * m1
    m2_2 = m2 * m2
    J0x = m1_2 * chi1x + m2_2 * chi2x
    J0y = m1_2 * chi1y + m2_2 * chi2y
    J0z = m1_2 * chi1z + m2_2 * chi2z + LRef
    J0 = jnp.sqrt(J0x * J0x + J0y * J0y + J0z * J0z)
    thetaJ_Sf = jnp.where(J0 < 1e-10, 0.0, jnp.arccos(J0z / J0))
    aligned = (jnp.abs(J0x) < MAX_TOL_ATAN) & (jnp.abs(J0y) < MAX_TOL_ATAN)
    phiJ_Sf = jnp.where(aligned, 0.0, jnp.arctan2(J0y, J0x))

    N_Sf = jnp.array(
        [
            jnp.sin(inclination) * jnp.cos(PI / 2.0 - phiRef),
            jnp.sin(inclination) * jnp.sin(PI / 2.0 - phiRef),
            jnp.cos(inclination),
        ]
    )
    tmp = IMRPhenomX_rotate_z(-phiJ_Sf, N_Sf)
    tmp = IMRPhenomX_rotate_y(-thetaJ_Sf, tmp)
    kappa = XLALSimIMRPhenomXatan2tol(tmp[1], tmp[0], MAX_TOL_ATAN)
    alpha0 = PI - kappa

    J0dotN = J0x * N_Sf[0] + J0y * N_Sf[1] + J0z * N_Sf[2]
    thetaJN = jnp.arccos(J0dotN / J0)
    Nz_Jf = jnp.cos(thetaJN)
    Nx_Jf = jnp.sin(thetaJN)

    X_Sf = jnp.array(
        [
            -jnp.cos(inclination) * jnp.sin(phiRef),
            -jnp.cos(inclination) * jnp.cos(phiRef),
            jnp.sin(inclination),
        ]
    )
    tmp = IMRPhenomX_rotate_z(-phiJ_Sf, X_Sf)
    tmp = IMRPhenomX_rotate_y(-thetaJ_Sf, tmp)
    tmp = IMRPhenomX_rotate_z(-kappa, tmp)
    XdotP = tmp[0] * Nz_Jf + tmp[2] * (-Nx_Jf)
    XdotQ = tmp[1]
    zeta = jnp.arctan2(XdotQ, XdotP)
    epsilon0 = phiJ_Sf - PI
    return JFrame(thetaJ_Sf, phiJ_Sf, kappa, thetaJN, zeta, alpha0, epsilon0, jnp.asarray(LRef), J0)


# --------------------------------------------------------------------------------------
# PN arrays (IMRPhenomX_InspiralAngles_SpinTaylor)
# --------------------------------------------------------------------------------------
class PNNodes(NamedTuple):
    V: Array  # (N,)
    LN: Array  # (N, 3)
    S1_last: Array  # (3,) dimensionless chi at the last node
    S2_last: Array  # (3,)
    n: Array  # number of valid nodes
    ok: Array  # all buffers large enough / integration reached the end


def spintaylor_pn_nodes_sparse(
    mass_1, mass_2, chi1, chi2, fmin, fRef, fCut, buffers: SpinTaylorBuffers, coarse_fac: int = 10
) -> PNNodes:
    """Like ``spintaylor_pn_nodes`` but the coarse part of the node set is J = ``buffers.nodes_per_step`` dense-output
    points per accepted RKF45 step (the steps adapt to how fast the solution varies) instead of LAL's uniform coarse
    time grid. Kept from LAL: the coarse range (first node = LAL's first coarse sample, which sets Mf_min of the
    integration; end = LAL's fine-restart sample, found from LAL's grid counts) and the fine tail integration.
    """
    J = buffers.nodes_per_step
    c = stpn.spintaylor_t4_coeffs(mass_1, mass_2)
    LN0 = jnp.array([0.0, 0.0, 1.0])
    E10 = jnp.array([1.0, 0.0, 0.0])
    piGM = PI * (mass_1 * MSUN + mass_2 * MSUN) * (G / C) / (C * C)
    dt_coarse = 0.5 * float(coarse_fac) / fCut
    dt_fine = 0.5 / fCut
    if buffers.early_exit:
        sb, sf = stpn.rkf45_dense_pair(
            mass_1, mass_2, fRef, fmin - 0.5, fCut, dt_coarse, chi1, chi2, LN0, E10, buffers.att_back, buffers.att_fwd, c
        )
    else:
        sb = stpn.rkf45_dense_solution(mass_1, mass_2, fRef, fmin - 0.5, dt_coarse, chi1, chi2, LN0, E10, buffers.att_back, c)
        sf = stpn.rkf45_dense_solution(mass_1, mass_2, fRef, fCut, dt_coarse, chi1, chi2, LN0, E10, buffers.att_fwd, c)
    nb = stpn.coarse_sample_count(sb)
    nf = stpn.coarse_sample_count(sf)

    # LAL's stitching (see spintaylor_pn_nodes): fine restart at stitched[copy_len]
    L = nb + nf - 1
    copy_len = L - 1 - jnp.minimum(9, L - 1)
    in_fwd = copy_len >= nb - 2
    t_tr = jnp.where(in_fwd, (copy_len - (nb - 2)) * sf.dt, (nb - 1 - copy_len) * sb.dt)
    t_first = (nb - 1) * sb.dt  # LAL's first node (backward end)

    def state(sol, t):
        y = stpn.dense_at_time(sol, t)
        y = jnp.where(t == 0.0, sol.y_old[0], y)
        return jnp.cbrt(y[1]), y[2:5], y[5:8] / sol.norm1, y[8:11] / sol.norm2, y[11:14]

    tr_f = state(sf, t_tr)
    tr_b = state(sb, t_tr)
    V_tr, L_tr, S1_tr, S2_tr, E1_tr = (jnp.where(t_tr >= 0.0, a, b) for a, b in zip(tr_f, tr_b))
    V0, L0, _, _, _ = state(sb, t_first)
    Vn, Ln, S1n, S2n, _, mn, stn = stpn.spintaylor_pn_evolve_orbit(
        mass_1, mass_2, V_tr**3 / piGM, fCut, dt_fine, S1_tr, S2_tr, L_tr, E1_tr, buffers.att_fine, buffers.n_fine, c,
        early_exit=buffers.early_exit,
    )
    nn = jnp.sum(mn)

    jj = jnp.arange(J)

    def sub_nodes(sol, k_min):
        """Per accepted step: LAL's own coarse samples t_k = k dt inside the step if there are at most J of them
        (LAL's grid is sparse there and its interpolation error must be reproduced), otherwise J evenly spaced
        dense-output points (LAL's grid is much denser than needed there and its spline has converged)."""
        n_att = sol.t_old.shape[0]
        adt = jnp.abs(sol.dt)
        a_old = jnp.abs(sol.t_old)[:, None]
        a_new = jnp.abs(sol.t_new)[:, None]
        k0 = jnp.ceil(a_old / adt)
        m = jnp.ceil(a_new / adt) - k0  # LAL samples with |t_old| <= |t_k| < |t_new| (assigned to this step)
        lal = m <= J
        h = (sol.t_new - sol.t_old)[:, None]
        t_lal = jnp.sign(sol.dt) * (k0 + jj[None, :]) * adt
        t = jnp.where(lal, t_lal, sol.t_old[:, None] + (jj[None, :] / J) * h)
        theta = (t - sol.t_old[:, None]) / h
        s_idx = jnp.broadcast_to(jnp.arange(n_att)[:, None], (n_att, J))
        y = stpn.dense_eval(sol, s_idx, theta, slice(1, 5))  # (n_att, J, 4): omega, LNhat
        ok = (s_idx < sol.n_acc) & jnp.where(lal, jj[None, :] < m, True) & (jnp.abs(t) >= k_min * adt - 1e-9 * adt)
        return t.reshape(-1), y.reshape(-1, 4), ok.reshape(-1)

    tb, yb, okb = sub_nodes(sb, 2)  # LAL's stitching drops backward samples k = 0, 1
    tf, yf, okf = sub_nodes(sf, 0)
    # coarse range [t_first, t_tr): backward points strictly before fRef (t < 0), forward from t = 0; a margin of
    # 1e-6 dt keeps sub-points off the explicit first node (no duplicate knots)
    eps = 1e-6 * jnp.abs(sb.dt)
    okb = okb & (tb < 0.0) & (tb > t_first + eps) & (tb < t_tr)
    okf = okf & (tf >= 0.0) & (tf < t_tr)
    # time order: backward points run backwards in time -> reverse them
    tb, yb, okb = tb[::-1], yb[::-1], okb[::-1]
    n_b = jnp.sum(okb)
    n_f = jnp.sum(okf)
    N = 1 + tb.shape[0] + tf.shape[0] + buffers.n_fine
    # [gwsl] with copy_len = 0 (forward integration of one coarse sample: f_ref near merger) LAL's stitching copies no
    # coarse sample and the nodes are the fine integration alone, which starts at the backward end: the explicit first node
    # would repeat its first sample (a zero-width spline interval: NaN). Kept only for copy_len > 0 (as spintaylor_pn_nodes).
    has_first = (copy_len > 0).astype(jnp.int32)
    pos_b = jnp.where(okb, has_first + jnp.cumsum(okb) - 1, N)                    # [gwsl] has_first (was 1)
    pos_f = jnp.where(okf, has_first + n_b + jnp.cumsum(okf) - 1, N)
    pos_n = jnp.where(mn, has_first + n_b + n_f + jnp.arange(buffers.n_fine), N)

    def assemble(first, ab, af, an):
        out = jnp.zeros((N,) + ab.shape[1:], dtype=ab.dtype).at[jnp.where(has_first > 0, 0, N)].set(first, mode="drop")   # [gwsl]
        out = out.at[pos_b].set(ab, mode="drop")
        out = out.at[pos_f].set(af, mode="drop")
        return out.at[pos_n].set(an, mode="drop")

    V = assemble(V0, jnp.cbrt(yb[:, 0]), jnp.cbrt(yf[:, 0]), Vn)
    LN = assemble(L0, yb[:, 1:4], yf[:, 1:4], Ln)
    n = has_first + n_b + n_f + nn                                                 # [gwsl] has_first (was 1)
    i_last = jnp.clip(nn - 1, 0, buffers.n_fine - 1)
    ok = (
        sb.stopped & sf.stopped & stn.stopped
        & (sb.n_acc < buffers.att_back) & (sf.n_acc < buffers.att_fwd)
        & (nn < buffers.n_fine) & (n >= 4)
    )
    return PNNodes(V, LN, S1n[i_last], S2n[i_last], n, ok)


def spintaylor_pn_nodes_lean(
    mass_1, mass_2, chi1, chi2, fmin, fRef, fCut, buffers: SpinTaylorBuffers, coarse_fac: int = 10
) -> PNNodes:
    """``spintaylor_pn_nodes_sparse`` for sampling: the same nodes, with fewer kernel launches per RKF45 attempt and less
    memory (see ``stpn.LeanSteps``), no compaction of the accepted steps and no nested searches.

    The fine tail remains a second integration from the restart sample: the integration ends by LAL's stopping test, often
    far below fCut, at a time that depends on the steps taken, and the last node (hence the MRD attachment) follows that end.
    Reading the tail from the forward integration's dense output instead moves the last node by one fine sample on ~10% of
    the systems (mismatch vs LAL ~2e-4; NOTES.md, 2026-11-05).
    """
    J = buffers.nodes_per_step
    c = stpn.spintaylor_t4_coeffs(mass_1, mass_2)
    LN0 = jnp.array([0.0, 0.0, 1.0])
    E10 = jnp.array([1.0, 0.0, 0.0])
    piGM = PI * (mass_1 * MSUN + mass_2 * MSUN) * (G / C) / (C * C)
    dt_coarse = 0.5 * float(coarse_fac) / fCut
    dt_fine = 0.5 / fCut
    sb, sf = stpn.rkf45_lean_pair(
        mass_1, mass_2, fRef, fmin - 0.5, fCut, dt_coarse, chi1, chi2, LN0, E10, buffers.att_back, buffers.att_fwd, c,
        buffers.early_exit, buffers.tol_back,
    )
    nb = stpn.lean_coarse_count(sb)
    nf = stpn.lean_coarse_count(sf)

    # LAL's stitching (see spintaylor_pn_nodes): fine restart at stitched[copy_len]
    L = nb + nf - 1
    copy_len = L - 1 - jnp.minimum(9, L - 1)
    in_fwd = copy_len >= nb - 2
    t_tr = jnp.where(in_fwd, (copy_len - (nb - 2)) * sf.dt, (nb - 1 - copy_len) * sb.dt)
    t_first = (nb - 1) * sb.dt  # LAL's first node (backward end)

    def at(tq, comps):
        return jnp.where((tq >= 0.0)[..., None], stpn.lean_dense_at_time(sf, tq, comps), stpn.lean_dense_at_time(sb, tq, comps))

    y0 = stpn.lean_dense_at_time(sb, t_first, slice(0, 4))

    # fine tail: LAL's restart sample -> end of the integration, sampled on LAL's fine grid (LAL accumulates t += dt)
    y_tr = at(t_tr, slice(None))
    n_fine = buffers.n_fine
    fine = stpn.rkf45_lean_solution(
        mass_1, mass_2, jnp.cbrt(y_tr[0]) ** 3 / piGM, fCut, dt_fine, y_tr[4:7] / sf.norm1, y_tr[7:10] / sf.norm2, y_tr[1:4], y_tr[10:13],
        buffers.att_fine, c, buffers.early_exit,
    )
    k_fine = jnp.arange(n_fine)
    t_fine = jnp.cumsum(jnp.where(k_fine == 0, 0.0, fine.dt))
    y_fine = stpn.lean_dense_at_time(fine, t_fine, slice(0, 4))
    valid = (jnp.abs(t_fine) < jnp.abs(fine.t[-1])) | (k_fine == 0)
    beyond = jnp.where(fine.forward, y_fine[:, 0] > fine.omega_end, y_fine[:, 0] < fine.omega_end) & valid
    mn = valid & jnp.where(jnp.any(beyond), k_fine <= jnp.argmax(beyond), True)
    nn = jnp.sum(mn)
    y_last = stpn.lean_dense_at_time(fine, t_fine[jnp.clip(nn - 1, 0, n_fine - 1)], slice(None))

    jj = jnp.arange(J)

    def sub_nodes(sol, k_min):
        """As in ``spintaylor_pn_nodes_sparse``; one row per attempt, rejected attempts masked."""
        adt = jnp.abs(sol.dt)
        t_old = sol.t[:-1][:, None]
        t_new = sol.t[1:][:, None]
        k0 = jnp.ceil(jnp.abs(t_old) / adt)
        m = jnp.ceil(jnp.abs(t_new) / adt) - k0
        lal = m <= J
        h = t_new - t_old
        h_safe = jnp.where(h == 0.0, 1.0, h)
        t = jnp.where(lal, jnp.sign(sol.dt) * (k0 + jj[None, :]) * adt, t_old + (jj[None, :] / J) * h)
        theta = ((t - t_old) / h_safe)[..., None]
        i0 = 1.0 + theta * theta * (3.0 - 4.0 * theta)
        i1 = -theta * (theta - 1.0)
        i6 = -4.0 * theta * theta * (theta - 1.0)
        iend = theta * theta * (4.0 * theta - 3.0)
        y = (
            i0 * sol.y[:-1, None, :4]
            + iend * sol.y[1:, None, :4]
            + (h_safe[..., None] * i1) * sol.k1[:-1, None, :4]
            + (h_safe[..., None] * i6) * sol.k6[:, None, :4]
        )
        ok = sol.accepted[:, None] & jnp.where(lal, jj[None, :] < m, True) & (jnp.abs(t) >= k_min * adt - 1e-9 * adt)
        return t.reshape(-1), y.reshape(-1, 4), ok.reshape(-1)

    tb, yb, okb = sub_nodes(sb, 2)  # LAL's stitching drops backward samples k = 0, 1
    tf, yf, okf = sub_nodes(sf, 0)
    eps = 1e-6 * jnp.abs(sb.dt)
    okb = okb & (tb < 0.0) & (tb > t_first + eps) & (tb < t_tr)
    okf = okf & (tf >= 0.0) & (tf < t_tr)
    tb, yb, okb = tb[::-1], yb[::-1], okb[::-1]
    n_b = jnp.sum(okb)
    n_f = jnp.sum(okf)
    N = buffers.n_nodes if buffers.n_nodes > 0 else 1 + tb.shape[0] + tf.shape[0] + n_fine
    # [gwsl] with copy_len = 0 (forward integration of one coarse sample: f_ref near merger) LAL's stitching copies no
    # coarse sample and the nodes are the fine integration alone, which starts at the backward end: the explicit first node
    # would repeat its first sample (a zero-width spline interval: NaN). Kept only for copy_len > 0 (as spintaylor_pn_nodes).
    has_first = (copy_len > 0).astype(jnp.int32)
    pos_b = jnp.where(okb, has_first + jnp.cumsum(okb) - 1, N)                    # [gwsl] has_first (was 1)
    pos_f = jnp.where(okf, has_first + n_b + jnp.cumsum(okf) - 1, N)
    pos_n = jnp.where(mn, has_first + n_b + n_f + k_fine, N)

    def assemble(first, ab, af, an):
        out = jnp.zeros((N,) + ab.shape[1:], dtype=ab.dtype).at[jnp.where(has_first > 0, 0, N)].set(first, mode="drop")   # [gwsl]
        out = out.at[pos_b].set(ab, mode="drop")
        out = out.at[pos_f].set(af, mode="drop")
        return out.at[pos_n].set(an, mode="drop")

    V = assemble(jnp.cbrt(y0[0]), jnp.cbrt(yb[:, 0]), jnp.cbrt(yf[:, 0]), jnp.cbrt(y_fine[:, 0]))
    LN = assemble(y0[1:4], yb[:, 1:4], yf[:, 1:4], y_fine[:, 1:4])
    n = has_first + n_b + n_f + nn                                                 # [gwsl] has_first (was 1)
    ok = sb.stopped & sf.stopped & fine.stopped & (nn < n_fine) & (n >= 4) & (n <= N)
    return PNNodes(V, LN, y_last[4:7] / fine.norm1, y_last[7:10] / fine.norm2, n, ok)


def spintaylor_pn_nodes(
    mass_1, mass_2, chi1, chi2, fmin, fRef, fCut, buffers: SpinTaylorBuffers, coarse_fac: int = 10
) -> PNNodes:
    """Node arrays of IMRPhenomX_InspiralAngles_SpinTaylor (fRef > fmin branch, coarse_fac > 1).

    Only V and LNhat are built for all nodes (the coarse grids hold up to millions of samples); the spins are
    returned at the last node, which is all the angle construction needs. With ``buffers.nodes_per_step > 0`` the
    coarse nodes come from the RKF45 dense output instead (``spintaylor_pn_nodes_sparse``).
    """
    if buffers.nodes_per_step > 0 and buffers.lean:
        return spintaylor_pn_nodes_lean(mass_1, mass_2, chi1, chi2, fmin, fRef, fCut, buffers, coarse_fac)
    if buffers.nodes_per_step > 0:
        return spintaylor_pn_nodes_sparse(mass_1, mass_2, chi1, chi2, fmin, fRef, fCut, buffers, coarse_fac)
    c = stpn.spintaylor_t4_coeffs(mass_1, mass_2)
    LN0 = jnp.array([0.0, 0.0, 1.0])
    E10 = jnp.array([1.0, 0.0, 0.0])
    piGM = PI * (mass_1 * MSUN + mass_2 * MSUN) * (G / C) / (C * C)
    dt_coarse = 0.5 * float(coarse_fac) / fCut
    dt_fine = 0.5 / fCut

    # backward fRef -> fmin - 0.5
    Vb, Lb, mb, stb, state_b = stpn.spintaylor_pn_evolve_orbit_lean(
        mass_1, mass_2, fRef, fmin - 0.5, dt_coarse, chi1, chi2, LN0, E10, buffers.att_back, buffers.n_back, c,
    )
    # forward fRef -> fCut
    Vf, Lf, mf, stf, state_f = stpn.spintaylor_pn_evolve_orbit_lean(
        mass_1, mass_2, fRef, fCut, dt_coarse, chi1, chi2, LN0, E10, buffers.att_fwd, buffers.n_fwd, c,
    )
    nb = jnp.sum(mb)
    nf = jnp.sum(mf)

    # appendTS: stitched[j] = back[nb-1-j] (j <= nb-3), stitched[nb-2+k] = fwd[k], one trailing zero
    L = nb + nf - 1
    nbuffer = jnp.minimum(9, L - 1)
    copy_len = L - 1 - nbuffer
    # transition sample = stitched[copy_len]: forward sample copy_len-(nb-2), or, when the forward
    # integration stops within a few steps of fRef (heavy systems), backward sample nb-1-copy_len
    in_fwd = copy_len >= nb - 2
    k_f = jnp.clip(copy_len - (nb - 2), 0, buffers.n_fwd - 1)
    k_b = jnp.clip(nb - 1 - copy_len, 0, buffers.n_back - 1)
    tr_f = state_f(k_f)
    tr_b = state_b(k_b)
    V_tr, L_tr, S1_tr, S2_tr, E1_tr = (jnp.where(in_fwd, a, b) for a, b in zip(tr_f, tr_b))
    f_tr = V_tr**3 / piGM
    Vn, Ln, S1n, S2n, _, mn, stn = stpn.spintaylor_pn_evolve_orbit(
        mass_1, mass_2, f_tr, fCut, dt_fine, S1_tr, S2_tr, L_tr, E1_tr, buffers.att_fine, buffers.n_fine, c,
    )
    nn = jnp.sum(mn)

    N = buffers.n_back + buffers.n_fwd + buffers.n_fine
    # scatter positions
    ib = jnp.arange(buffers.n_back)
    pos_b = jnp.where(mb & (ib >= 2) & (nb - 1 - ib < copy_len), nb - 1 - ib, N)
    ik = jnp.arange(buffers.n_fwd)
    pos_f = jnp.where(mf & (nb - 2 + ik < copy_len), nb - 2 + ik, N)
    ij = jnp.arange(buffers.n_fine)
    pos_n = jnp.where(mn, copy_len + ij, N)

    def assemble(ab, af, an):
        shape = (N,) + ab.shape[1:]
        out = jnp.zeros(shape, dtype=ab.dtype)
        out = out.at[pos_b].set(ab, mode="drop")
        out = out.at[pos_f].set(af, mode="drop")
        out = out.at[pos_n].set(an, mode="drop")
        return out

    V = assemble(Vb, Vf, Vn)
    LN = assemble(Lb, Lf, Ln)
    n = copy_len + nn
    # the last node is the last fine sample (the fine integration always yields its start sample, nn >= 1)
    i_last = jnp.clip(nn - 1, 0, buffers.n_fine - 1)
    ok = (
        stb.stopped
        & stf.stopped
        & stn.stopped
        & (nb < buffers.n_back)
        & (nf < buffers.n_fwd)
        & (nn < buffers.n_fine)
        & (copy_len + nn >= 4)  # LAL: too few points for spline interpolation -> error
    )
    return PNNodes(V, LN, S1n[i_last], S2n[i_last], n, ok)


# --------------------------------------------------------------------------------------
# Full angle setup (IMRPhenomX_InterpolateAlphaBeta_SpinTaylor + gamma)
# --------------------------------------------------------------------------------------
class SpinTaylorAngles(NamedTuple):
    s_alpha: CubicSpline
    s_cosb: CubicSpline
    cum: Array
    mrd: AngleMRDParams
    ftrans_MRD: Array
    fmax_inspiral: Array
    gamma_switch: Array  # LAL's Boole-grid node at which the gamma integrand switches to MRD
    gamma_shift: Array  # LAL's gamma grid step d
    gamma_cum_switch: Array  # int_{x0}^{switch} cosb alpha' (spline)
    afinal: Array
    fRING: Array
    Mfmin_integration: Array  # Mf of the first PN node
    fDAMP: Array
    alpha_ref: Array
    gamma_ref: Array
    ok: Array
    # LAL's gamma: natural cspline through cumulative Boole sums on a uniform grid (see lal_gamma_grid).
    # None -> the exact integral is used (differs from LAL where alpha varies on scales below the grid step,
    # and near the grid ends).
    gamma_grid: CubicSpline | None = None
    # [gwsl] LAL's own failure of the SpinTaylor angles (fewer than 4 PN nodes or gamma-grid nodes: LAL errors and
    # IMRPhenomXGetAndSetPrecessionVariables falls back to PrecVersion 223), as opposed to a static buffer of ours being too small
    lal_fail: Array | bool = False


_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def _gamma_F(st: SpinTaylorAngles, y):
    """F(y) = -int_{x0}^{y} cosbeta * dalpha/df with LAL's integrand switch."""
    yspl = jnp.minimum(y, st.gamma_switch)
    I_spl = cosbeta_dalpha_integral_to(st.s_alpha, st.s_cosb, st.cum, yspl)
    # MRD part: int_{switch}^{y} cos(beta_MRD) dalpha_MRD df in log f
    a = jnp.log(st.gamma_switch)
    b = jnp.log(jnp.maximum(y, st.gamma_switch))
    u = 0.5 * (b - a)[..., None] * _GL_X + 0.5 * (b + a)[..., None]
    f = jnp.exp(u)
    g = jnp.cos(beta_mrd(f, st.mrd)) * dalpha_mrd(f, st.mrd) * f
    I_mrd = 0.5 * (b - a) * jnp.sum(g * _GL_W, axis=-1)
    return -(I_spl + I_mrd)


def _gamma_exact(st: SpinTaylorAngles, Mf):
    """Exact shifted integral P(Mf) = F(Mf + d), the function LAL's gamma spline interpolates."""
    return _gamma_F(st, Mf + st.gamma_shift)


def gamma_spline_value(st: SpinTaylorAngles, Mf):
    """Value of LAL's gamma spline (up to a constant)."""
    if st.gamma_grid is None:
        return _gamma_exact(st, Mf)
    return spline_eval(st.gamma_grid, Mf)


def lal_gamma_grid(st: SpinTaylorAngles, x0, xmax, n_buffer: int):
    """IMRPhenomX_InterpolateGamma_SpinTaylor: gamma on x_i = x0 + i d (i < n), n = floor(xmax/d) + 1 -
    floor(x0/d); node i (>= 1) adds Boole's rule over [x_i, x_i + d] (spline integrand if x_i <= ftrans_MRD,
    else the MRD continuation); natural cubic spline. Returns (spline, n)."""
    d = st.gamma_shift
    n = (jnp.floor(xmax / d) + 1.0 - jnp.floor(x0 / d)).astype(jnp.int32)
    idx = jnp.arange(n_buffer)
    x = x0 + idx * d
    pts = x[:, None] + (0.25 * d) * jnp.arange(5.0)
    # each Boole sub-grid pts[:, j] is uniform: knot lookup by counting (s_alpha and s_cosb share the knots)
    i_seg = jnp.stack(
        [searchsorted_right_uniform(st.s_alpha.x, pts[:, j], pts[0, j], d) for j in range(5)], axis=1
    ) - 1
    _, ta, _, ba, ca, da = _spline_segment(st.s_alpha, pts, i_seg)
    _, tc, ac, bc, cc, dc = _spline_segment(st.s_cosb, pts, i_seg)
    spl = (ac + tc * (bc + tc * (cc + tc * dc))) * (ba + ta * (2.0 * ca + 3.0 * da * ta))
    mrd = jnp.cos(beta_mrd(pts, st.mrd)) * dalpha_mrd(pts, st.mrd)
    v = jnp.where((x <= st.ftrans_MRD)[:, None], spl, mrd)
    step = -2.0 * (0.25 * d) / 45.0 * (7.0 * v[:, 0] + 32.0 * v[:, 1] + 12.0 * v[:, 2] + 32.0 * v[:, 3] + 7.0 * v[:, 4])
    step = jnp.where((idx >= 1) & (idx < n), step, 0.0)
    return natural_cubic_spline(x, jnp.cumsum(step), n), n


def gamma_grid_table(k_uniform: int, growth: float, k_max: int) -> np.ndarray:
    """Static knot positions K_i, in units of LAL's gamma step d: every LAL node up to k_uniform, then cells that grow with
    the position, K_{i+1} - K_i = max(1, floor(growth K_i)), up to k_max (LAL's grid has ~f / d nodes, nearly all of them
    where the integrand is smooth on far larger scales)."""
    k = [0]
    while k[-1] < k_max:
        k.append(k[-1] + 1 if k[-1] < k_uniform else k[-1] + max(1, int(growth * k[-1])))
    return np.array(k, dtype=np.int64)


def lal_gamma_grid_graded(st: SpinTaylorAngles, x0, xmax, table: np.ndarray):
    """``lal_gamma_grid`` on the knots x_i = x0 + K_i d of ``gamma_grid_table``. LAL's node i holds the integral up to
    x_i + d, so cell i is [x_{i-1} + d, x_i + d]: on the uniform part exactly LAL's cells. Each part of a cell gets Boole's
    rule with its own integrand, split at LAL's switch node (a cell edge on the uniform part, where the split is
    LAL's own rule). Returns (spline, n)."""
    d = st.gamma_shift
    n_lal = (jnp.floor(xmax / d) + 1.0 - jnp.floor(x0 / d)).astype(jnp.int32)
    K = jnp.asarray(table)
    n = jnp.searchsorted(K, n_lal - 1, side="left") + 1
    x = x0 + K * d
    a = x[:-1] + d
    b = x[1:] + d
    S = st.gamma_switch
    w = jnp.arange(5.0) / 4.0
    a_s, b_s = a, jnp.minimum(b, S)
    b_s = jnp.maximum(a_s, b_s)
    a_m = jnp.minimum(jnp.maximum(a, S), b)
    pts_s = a_s[:, None] + (b_s - a_s)[:, None] * w
    pts_m = a_m[:, None] + (b - a_m)[:, None] * w
    i_seg = jnp.searchsorted(st.s_alpha.x, pts_s, side="right") - 1
    _, ta, _, ba, ca, da = _spline_segment(st.s_alpha, pts_s, i_seg)
    _, tc, ac, bc, cc, dc = _spline_segment(st.s_cosb, pts_s, i_seg)
    v_s = (ac + tc * (bc + tc * (cc + tc * dc))) * (ba + ta * (2.0 * ca + 3.0 * da * ta))
    v_m = jnp.cos(beta_mrd(pts_m, st.mrd)) * dalpha_mrd(pts_m, st.mrd)
    weights = jnp.array([7.0, 32.0, 12.0, 32.0, 7.0])

    def boole(v, width):
        return -2.0 * (0.25 * width) / 45.0 * jnp.sum(weights * v, axis=1)

    step = boole(v_s, b_s - a_s) + boole(v_m, b - a_m)
    step = jnp.where(jnp.arange(1, K.shape[0]) < n, step, 0.0)
    return natural_cubic_spline(x, jnp.concatenate([jnp.zeros(1), jnp.cumsum(step)]), n), n


def spintaylor_angles_eval(st: SpinTaylorAngles, Mf):
    """alpha (spline/MRD, no offsets), cos(beta), gamma - gamma_ref at Mf (=Mf' = 2 Mf/m)."""
    insp = Mf < st.ftrans_MRD
    Mf_s = jnp.minimum(Mf, st.ftrans_MRD)
    alpha = jnp.where(insp, spline_eval(st.s_alpha, Mf_s), alpha_mrd(Mf, st.mrd))
    cosb = jnp.where(insp, spline_eval(st.s_cosb, Mf_s), jnp.cos(beta_mrd(Mf, st.mrd)))
    gamma = gamma_spline_value(st, Mf) - st.gamma_ref
    return alpha, cosb, gamma


def spintaylor_angles_setup(
    mass_1,
    mass_2,
    chi1,
    chi2,
    fmin_PN,
    fRef,
    fCut,
    MfRef,
    jf: JFrame,
    deltaMF_wf,
    fRING_prec,
    fDAMP_prec,
    fMECO,
    Mfinal,
    gamma_xmin,
    gamma_d,
    buffers: SpinTaylorBuffers,
    use_tuned_angles: bool = False,  # PNR (330): fmax_inspiral = last PN node
    final_spin_mod: int = 4,
    afinal_in=None,
    beta_mrd_offset=None,
    gamma_xmax=None,
    gamma_grid_n: int | None = None,
    nodes: PNNodes | None = None,
    gamma_table: np.ndarray | None = None,
) -> SpinTaylorAngles:
    """Set up the PrecVersion-320 SpinTaylor angles.

    fmin_PN: lower frequency of the PN integration (LAL's ``flow``, Hz).
    fRING_prec/fDAMP_prec: remnant frequencies (Mf) after IMRPhenomX_SetPrecessingRemnantParams.
    gamma_xmin, gamma_d: start (Mf) and step of LAL's uniform gamma integration grid.
    gamma_xmax: end (Mf) of that grid (LAL's Mfmax_angles).
    gamma_grid_n: static buffer for LAL's gamma grid. With gamma_xmax given, gamma is LAL's Boole + natural
        spline construction (``ok`` requires the grid to fit); otherwise the exact integral of the splines.
    gamma_table: static knots of the graded gamma grid (``gamma_grid_table``), used instead of gamma_grid_n.
    nodes: precomputed ``spintaylor_pn_nodes(mass_1, mass_2, chi1, chi2, fmin_PN, fRef, fCut, buffers)``
        (XPNR needs them before this call; passing them avoids integrating the PN equations twice).
    """
    Mtot = mass_1 + mass_2
    if nodes is None:
        nodes = spintaylor_pn_nodes(mass_1, mass_2, chi1, chi2, fmin_PN, fRef, fCut, buffers)
    piGM = PI * (mass_1 * MSUN + mass_2 * MSUN) * (G / C) / (C * C)
    N = nodes.V.shape[0]
    valid = jnp.arange(N) < nodes.n

    def rot(v):
        v = IMRPhenomX_rotate_z(-jf.phiJ_Sf, v)
        v = IMRPhenomX_rotate_y(-jf.thetaJ_Sf, v)
        return IMRPhenomX_rotate_z(-jf.kappa, v)

    # padded nodes have LN = 0: replace them *before* arctan2 so that the masked
    # values do not produce NaN gradients (where(mask, f(x), c) still differentiates f)
    LN_safe = jnp.where(valid[:, None], nodes.LN, jnp.array([1.0, 0.0, 0.0]))
    LNJ = jax.vmap(rot)(LN_safe)
    alphaaux = jnp.arctan2(LNJ[:, 1], LNJ[:, 0])
    cosbeta = LNJ[:, 2]
    fgw_Hz = jnp.where(valid, nodes.V**3, 1.0) / piGM
    fgw = fgw_Hz * (MTSUN * Mtot)

    # XLALSimIMRPhenomXUnwrapArray
    d = jnp.diff(alphaaux)
    d = jnp.where(d > PI, d - 2 * PI, jnp.where(d < -PI, d + 2 * PI, d))
    alpha = alphaaux[0] + jnp.concatenate([jnp.zeros(1), jnp.cumsum(d)])

    i_max = nodes.n - 1
    Mfmax_PN = fgw[i_max]
    fmax_inspiral = Mfmax_PN if use_tuned_angles else Mfmax_PN - deltaMF_wf
    fmax_inspiral = jnp.where(fmax_inspiral > fRING_prec - fDAMP_prec, 1.020 * fMECO, fmax_inspiral)
    ftrans = 0.98 * fmax_inspiral

    s_alpha, s_cosb = natural_cubic_splines(fgw, jnp.stack([alpha, cosbeta], axis=1), nodes.n)
    cosbetamax = spline_eval(s_cosb, fmax_inspiral)

    eta = mass_1 * mass_2 / Mtot / Mtot
    if final_spin_mod == 4:
        m1 = mass_1 / Mtot
        m2 = mass_2 / Mtot
        Lnf = nodes.LN[i_max]
        Lnorm = jnp.sqrt(jnp.dot(Lnf, Lnf))
        S1f = nodes.S1_last
        S2f = nodes.S2_last
        dotS1L = jnp.dot(S1f, Lnf) / Lnorm
        dotS2L = jnp.dot(S2f, Lnf) / Lnorm
        S1_perp = (S1f - Lnf * dotS1L) * (m1 * m1)
        S2_perp = (S2f - Lnf * dotS2L) * (m2 * m2)
        Stot_perp = S1_perp + S2_perp
        chi_perp_norm = jnp.sqrt(jnp.dot(Stot_perp, Stot_perp)) * (m1 + m2) ** 2 / m1**2
        afinal = jnp.copysign(1.0, cosbetamax) * precessing_final_spin_2017(eta, dotS1L, dotS2L, chi_perp_norm)
        fRING = evaluate_QNMfit_fring22(afinal) / Mfinal
        fDAMP = evaluate_QNMfit_fdamp22(afinal) / Mfinal
    else:
        afinal = afinal_in
        fRING = fRING_prec
        fDAMP = fDAMP_prec

    aC, bC, cC = _alpha_mrd_coeffs(s_alpha, fmax_inspiral)
    ba, bb, bc, bd, dfdamp, flat, cbsign = _beta_mrd_coeffs(
        s_cosb, fmax_inspiral, fmax_inspiral, afinal, Mfinal, fDAMP, off_override=beta_mrd_offset
    )
    mrd = AngleMRDParams(aC, bC, cC, ba, bb, bc, bd, dfdamp, flat, cbsign)

    cum = cosbeta_dalpha_cumulative(s_alpha, s_cosb)
    k_star = jnp.floor((ftrans - gamma_xmin) / gamma_d)
    switch = gamma_xmin + (k_star + 1.0) * gamma_d
    cum_switch = cosbeta_dalpha_integral_to(s_alpha, s_cosb, cum, switch)

    st = SpinTaylorAngles(
        s_alpha=s_alpha,
        s_cosb=s_cosb,
        cum=cum,
        mrd=mrd,
        ftrans_MRD=ftrans,
        fmax_inspiral=fmax_inspiral,
        gamma_switch=switch,
        gamma_shift=gamma_d,
        gamma_cum_switch=cum_switch,
        afinal=jnp.asarray(afinal),
        fRING=fRING,
        Mfmin_integration=fgw[0],
        fDAMP=fDAMP,
        alpha_ref=jnp.array(0.0),
        gamma_ref=jnp.array(0.0),
        ok=nodes.ok & (fgw[0] * 0 == 0),
        lal_fail=nodes.n < 4,                                                # [gwsl] (LAL: too few points for the splines)
    )
    alpha_ref = jnp.where(
        MfRef <= ftrans, spline_eval(s_alpha, jnp.minimum(MfRef, ftrans)), alpha_mrd(MfRef, mrd)
    )
    if gamma_table is not None and gamma_xmax is not None:
        s_gamma, n_gamma = lal_gamma_grid_graded(st, gamma_xmin, gamma_xmax, gamma_table)
        st = st._replace(gamma_grid=s_gamma, ok=st.ok & (n_gamma <= gamma_table.shape[0]) & (n_gamma >= 4),
                         lal_fail=st.lal_fail | (n_gamma < 4))                # [gwsl]
    elif gamma_grid_n is not None and gamma_xmax is not None:
        s_gamma, n_gamma = lal_gamma_grid(st, gamma_xmin, gamma_xmax, gamma_grid_n)
        st = st._replace(gamma_grid=s_gamma, ok=st.ok & (n_gamma <= gamma_grid_n) & (n_gamma >= 4),
                         lal_fail=st.lal_fail | (n_gamma < 4))                # [gwsl]
    gamma_ref = gamma_spline_value(st, MfRef)
    return st._replace(alpha_ref=alpha_ref, gamma_ref=gamma_ref)
