"""IMRPhenomXPHM with numerical SpinTaylor Euler angles (PhenomXPrecVersion = 320).

Equivalent to LAL ``XLALSimIMRPhenomXPHM`` with ``PhenomXPrecVersion=320`` and default
settings otherwise (FinalSpinMod 4, convention 1, all five modes, SpinTaylorT4,
SpinTaylorCoarseFactor 10), with multibanding switched off (``PhenomXHMThresholdMband =
PhenomXPHMThresholdMband = 0``).

Differences from LAL that are *not* reproduced:
* LAL falls back to NNLO angles (version 102) when the in-plane spin magnitude is below
  1e-7, and to MSA (223) if the SpinTaylor integration fails; here the output is NaN when
  the static integration buffers are too small (see ``SpinTaylorBuffers``).
"""

from __future__ import annotations

from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Complex, Float

from gwsl.ripple_st.constants import MPC, MRSUN, MTSUN, PI
from gwsl.ripple_st.conversions import Mc_eta_to_ms
from gwsl.ripple_st.interfaces import DistanceScaledWaveform, FrequencyDomainWaveform
from gwsl.ripple_st.registry import register
from gwsl.ripple_st.typing import FloatLike
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX import SpinTaylor_angles as sta
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX.IMRPhenomXHM import (
    XLALSimIMRPhenomXHMGethlmModes,
    build_pWF22,
)
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import (
    BetaPowers,
    IMRPhenomXWignerdCoefficients_cosbeta,
    apply_polarization_rotation,
    compute_chiTot_perp,
    twist_21,
    twist_22,
    twist_32,
    twist_33,
    twist_44,
)
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX.initialize_MSA_system import lal_M_sec
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX.LALSimIMRPhenomX_precession import (
    mf_twist_cutoff,
)

_ELL_MM = [(2, 1), (2, 2), (3, 2), (3, 3), (4, 4)]
M_MAX = 4  # highest |m'| among the active modes (sets the PN start frequency)
M_MIN = 1  # lowest |m'| (sets the top of the gamma grid)


def spintaylor_attempts_for(f_start: float, f_ref: float, min_total_mass: float) -> tuple[int, int]:
    """Static RKF45 attempt buffers (backward f_ref -> f_start, forward f_ref -> merger) for total masses >=
    ``min_total_mass`` (equal mass = most cycles when the components share a lower bound).

    Empirical: accepted steps vs Newtonian GW cycles over 1000 harness samples + gate samples at PN starts 6.6-9.45 Hz
    (NOTES.md, speed lever 19): backward log(steps) = 0.626 log(N_cyc) + 3.779 (max ratio to the fit 1.56); forward
    (f_ref -> Mf 0.06) 0.537 log(N_cyc) + 4.186 (max ratio 2.65). x1.2 for rejected attempts.
    """
    M = min_total_mass * MTSUN

    def g(f):  # Newtonian GW cycles to coalescence, eta = 1/4
        return (PI * M * f) ** (-5.0 / 3.0) / (32.0 * PI * 0.25)

    n_back = max(g(f_start) - g(f_ref), 1.0)
    n_fwd = max(g(f_ref) - g(max(0.06 / M, f_ref)), 1.0)
    att_back = 1.2 * 1.56 * np.exp(3.779) * n_back**0.626
    att_fwd = max(1.2 * 2.65 * np.exp(4.186) * n_fwd**0.537, 512.0)
    return int(512 * np.ceil(att_back / 512)), int(512 * np.ceil(att_fwd / 512))


def spintaylor_buffers_for(
    f_min: float,
    f_ref: float,
    delta_f: float,
    min_total_mass: float,
    safety: float = 1.3,
    nodes_per_step: int = 0,
    early_exit: bool = False,
) -> sta.SpinTaylorBuffers:
    """Estimate static buffer sizes for the PN integration (Newtonian chirp times).

    Valid for total masses >= ``min_total_mass`` (any mass ratio): the number of coarse
    samples is duration / (5 / fCut) with fCut <~ 0.2 / M (equal mass is the longest).
    """
    M = min_total_mass * MTSUN
    Mc = M * 0.25**0.6
    fCut = 0.35 / M  # generous upper bound on (fRING + 8 fDAMP) / M

    def tau(f):
        return (5.0 / 256.0) * (PI * Mc * f) ** (-5.0 / 3.0) / f

    flow = (f_min - 3.0 * delta_f) * 2.0 / M_MAX - 0.5
    dt = 5.0 / fCut
    n_back = int(safety * (tau(flow) - tau(f_ref)) / dt) + 64
    n_fwd = int(safety * tau(f_ref) / dt) + 64

    # round up to a multiple of 4096 only (not to a power of two): every node-sized operation scales with the
    # buffer, and the estimate already includes the safety factor
    def up(n):
        return int(4096 * np.ceil(max(n, 16) / 4096))

    att_back, att_fwd = spintaylor_attempts_for(flow, f_ref, min_total_mass)
    if nodes_per_step > 0:  # nodes from the RKF45 dense output: no coarse time-grid buffers
        return sta.SpinTaylorBuffers(
            n_back=16, n_fwd=16, n_fine=256, att_back=att_back, att_fwd=att_fwd, att_fine=2000,
            nodes_per_step=nodes_per_step, early_exit=early_exit,
        )
    return sta.SpinTaylorBuffers(
        n_back=up(n_back), n_fwd=up(n_fwd), n_fine=256, att_back=att_back, att_fwd=att_fwd, att_fine=2000
    )


def gamma_grid_size_for(
    f_min: float,
    f_ref: float,
    delta_f: float,
    f_max: float,
    min_total_mass: float,
    min_eta: float = 0.25,
) -> int:
    """Static buffer for LAL's gamma grid (IMRPhenomX_InterpolateGamma_SpinTaylor), valid for total masses
    >= ``min_total_mass`` with symmetric mass ratio >= ``min_eta`` (any spins).

    Grid: from (f_min - 3 df) 2/M_MAX to (max(f_max, f_RD) + 3 df) 2/M_MIN Hz, step
    min(0.1, 1/2^ceil(log2 T)) Hz with T the chirp-time bound at f_ref (largest at the lightest, most unequal,
    most spinning system).
    """
    M = min_total_mass
    dq = float(np.sqrt(max(1.0 - 4.0 * min_eta, 0.0)))
    m1, m2 = 0.5 * M * (1.0 + dq), 0.5 * M * (1.0 - dq)
    # plain numpy: this runs at trace time (static shapes), possibly inside jit
    seglen = float(sta.chirp_time_bound(f_ref, m1, m2, 0.999, 0.999, xp=np))
    deltaF = min(1.0 / max(4.0, 2.0 ** np.ceil(np.log2(seglen))), 0.1)
    f_rd = 0.2 / (M * MTSUN)  # max over spins of (fRING + 4 fDAMP) is 0.165 / Mfinal, Mfinal >~ 0.88
    f_hi = (max(f_max, f_rd) + 3.0 * delta_f) * 2.0 / M_MIN
    f_lo = (f_min - 3.0 * delta_f) * 2.0 / M_MAX
    n = (f_hi - f_lo) / deltaF + 16
    return int(2 ** np.ceil(np.log2(n)))


def gamma_table_for(
    f_min: float,
    f_ref: float,
    delta_f: float,
    f_max: float,
    min_total_mass: float,
    min_eta: float,
    f_uniform: float,
    growth: float,
) -> np.ndarray:
    """Knots of the graded gamma grid (``sta.gamma_grid_table``): LAL's cells below f_uniform (Hz) for the smallest LAL step
    in the mass range, cells growing as ``growth`` x position above; covers LAL's grid up to the top of the range."""
    M = min_total_mass
    dq = float(np.sqrt(max(1.0 - 4.0 * min_eta, 0.0)))
    seglen = float(sta.chirp_time_bound(f_ref, 0.5 * M * (1.0 + dq), 0.5 * M * (1.0 - dq), 0.999, 0.999, xp=np))
    d_min = min(1.0 / max(4.0, 2.0 ** np.ceil(np.log2(seglen))), 0.1)
    f_rd = 0.2 / (M * MTSUN)
    f_hi = (max(f_max, f_rd) + 3.0 * delta_f) * 2.0 / M_MIN
    f_lo = (f_min - 3.0 * delta_f) * 2.0 / M_MAX
    return sta.gamma_grid_table(int(np.ceil((f_uniform - f_lo) / d_min)), growth, int(np.ceil((f_hi - f_lo) / d_min)) + 16)


def generate_xphm_spintaylor(
    mass_1: FloatLike,
    mass_2: FloatLike,
    chi1x: FloatLike,
    chi1y: FloatLike,
    chi1z: FloatLike,
    chi2x: FloatLike,
    chi2y: FloatLike,
    chi2z: FloatLike,
    distance: FloatLike,
    inclination: FloatLike,
    phiRef: FloatLike,
    frequency_array: Float[Array, " n_freq"],
    f_ref: float,
    f_min: FloatLike,
    delta_f: FloatLike,
    buffers: sta.SpinTaylorBuffers,
    return_angles: bool = False,
    drop_modes: tuple = (),
    f_max: FloatLike | None = None,
    gamma_grid_n: int | None = None,
    gamma_table: np.ndarray | None = None,
):
    """Plus/cross polarisations of IMRPhenomXPHM-SpinTaylor (PrecVersion 320). m1 >= m2.

    ``f_max`` + ``gamma_grid_n``: LAL's requested f_max (Hz), which sets the top of LAL's gamma grid, and a
    static buffer size for that grid (see ``gamma_grid_size_for``). With both, gamma is built exactly as in
    LAL (cumulative Boole + natural spline); otherwise the exact integral is used, which differs from LAL by
    up to ~1e-2 rad at the lowest frequencies when alpha varies faster than LAL's grid resolves.
    ``drop_modes`` (diagnostic) zeroes the given co-precessing (l, m') modes; the PN start frequency still
    assumes all five modes (M_MAX = 4).
    """
    M_sec = lal_M_sec(mass_1, mass_2)
    Mf = frequency_array * M_sec
    Mtot = mass_1 + mass_2
    eta = mass_1 * mass_2 / (Mtot * Mtot)
    amp0 = Mtot * MRSUN * Mtot * MTSUN / (distance * MPC)

    # --- remnant: aligned spin (IMRPhenomXSetWaveformVariables) -> fCut of the PN integration
    pw_al = build_pWF22(mass_1, mass_2, chi1z, chi2z, f_ref)
    fRING_al = pw_al["fRING22"]
    fDAMP_al = pw_al["fDAMP22"]
    fMECO = pw_al["fMECO"]
    Mfinal = pw_al["finmass"]
    fCut = (fRING_al + 8.0 * fDAMP_al) / (MTSUN * Mtot)

    # --- IMRPhenomX_SetPrecessingRemnantParams (FinalSpinMod 4, SpinTaylor tag 3)
    chiTot_perp = compute_chiTot_perp(mass_1, mass_2, chi1x, chi1y, chi2x, chi2y)
    af_prec = sta.precessing_final_spin_2017(eta, chi1z, chi2z, chiTot_perp)
    af_prec = jnp.where(jnp.abs(af_prec) > 1.0, jnp.copysign(1.0, af_prec), af_prec)
    fRING_p = sta.evaluate_QNMfit_fring22(af_prec) / Mfinal
    fDAMP_p = sta.evaluate_QNMfit_fdamp22(af_prec) / Mfinal

    # --- J frame (3PN spinning L for versions 3xx)
    v_ref = jnp.cbrt(PI * M_sec * f_ref)
    jf = sta.j_frame(
        mass_1, mass_2, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z, v_ref, phiRef, inclination,
        sta.spintaylor_L_coeffs(eta, chi1z, chi2z),
    )

    # --- SpinTaylor angles
    integration_buffer = 3.0 * delta_f
    flow = (f_min - integration_buffer) * 2.0 / M_MAX
    deltaMF = delta_f * (MTSUN * Mtot)
    MfRef = f_ref * (MTSUN * Mtot)
    gamma_xmin = flow * (MTSUN * Mtot)
    gamma_d = sta.gamma_grid_deltaMF(f_ref, mass_1, mass_2, chi1z, chi2z, Mtot)
    # IMRPhenomX_Initialize_Euler_Angles (MB off): Mfmax_angles = (max(MfMax, fRING + 4 fDAMP) + buffer) * 2 / M_MIN
    gamma_xmax = None
    if f_max is not None:
        gamma_xmax = (jnp.maximum(f_max * M_sec, fRING_p + 4.0 * fDAMP_p) + integration_buffer * M_sec) * 2.0 / M_MIN
    st = sta.spintaylor_angles_setup(
        mass_1, mass_2,
        jnp.array([chi1x, chi1y, chi1z]), jnp.array([chi2x, chi2y, chi2z]),
        flow, f_ref, fCut, MfRef, jf, deltaMF, fRING_p, fDAMP_p, fMECO, Mfinal,
        gamma_xmin, gamma_d, buffers,
        gamma_xmax=gamma_xmax,
        gamma_grid_n=gamma_grid_n,
        gamma_table=gamma_table,
    )

    # --- co-precessing modes (use the PN-updated final spin, as LAL does)
    pWF22 = build_pWF22(mass_1, mass_2, chi1z, chi2z, f_ref, afinal_override=st.afinal)
    hlm_dict = XLALSimIMRPhenomXHMGethlmModes(Mf, pWF22, phi0=0.0, ell_mm_pairs=_ELL_MM)
    hlms = jnp.stack(
        [(0 if (ell, mm) in drop_modes else (-1 if ell % 2 != 0 else 1)) * hlm_dict[(ell, mm)] for (ell, mm) in _ELL_MM]
    ) * amp0

    # --- twisting up
    def angles(emm):
        Mfp = Mf * (2.0 / emm)
        alpha, cosb, gamma = sta.spintaylor_angles_eval(st, Mfp)
        alpha = alpha - st.alpha_ref + jf.alpha0
        eps = -gamma + jf.epsilon0
        return alpha, cosb, eps

    al1, cb1, ep1 = angles(1)
    al2, cb2, ep2 = angles(2)
    al3, cb3, ep3 = angles(3)
    al4, cb4, ep4 = angles(4)
    cb_all = jnp.stack([cb1, cb2, cb3, cb4])
    cBh, sBh = IMRPhenomXWignerdCoefficients_cosbeta(cb_all)
    bp = [BetaPowers.from_half_angle_trig(cBh[i], sBh[i]) for i in range(4)]
    thetaJN = jf.thetaJN
    hp21, hc21 = twist_21(jnp.exp(1j * al1), thetaJN, bp[0])
    e2 = jnp.exp(1j * al2)
    hp22, hc22 = twist_22(e2, thetaJN, bp[1])
    hp32, hc32 = twist_32(e2, thetaJN, bp[1])
    hp33, hc33 = twist_33(jnp.exp(1j * al3), thetaJN, bp[2])
    hp44, hc44 = twist_44(jnp.exp(1j * al4), thetaJN, bp[3])
    hp_t = jnp.stack([hp21, hp22, hp32, hp33, hp44])
    hc_t = jnp.stack([hc21, hc22, hc32, hc33, hc44])
    eps_all = jnp.stack([ep1 * 1, ep2 * 2, ep2 * 2, ep3 * 3, ep4 * 4])
    eps_phase = (jnp.exp(-1j * eps_all.T) * hlms.T) / 2.0
    _hp = jnp.sum(eps_phase * hp_t.T, axis=1)
    _hc = jnp.sum(eps_phase * hc_t.T, axis=1)

    mask = Mf <= mf_twist_cutoff(eta, chi1z, chi2z, M_sec)
    _hp = jnp.where(mask, _hp, 0.0)
    _hc = jnp.where(mask, _hc, 0.0)
    hp, hc = apply_polarization_rotation(jf.zeta_polarization, _hp, _hc)

    bad = ~st.ok
    hp = jnp.where(bad, jnp.nan, hp)
    hc = jnp.where(bad, jnp.nan, hc)
    if return_angles:
        return hp, hc, st, jf
    return hp, hc


@register("IMRPhenomXPHM_SpinTaylor", is_tidal=False, is_precessing=True, highest_mode=4)
class IMRPhenomXPHM_SpinTaylor(FrequencyDomainWaveform, DistanceScaledWaveform):
    """IMRPhenomXPHM with SpinTaylor (numerically evolved) precession angles, PrecVersion 320.

    Args:
        f_ref: reference frequency (Hz).
        f_min: LAL's ``f_min`` (Hz): sets where the PN spin evolution starts.  Defaults to the
            first frequency of the evaluation grid.
        delta_f: LAL's ``deltaF`` (Hz).  Defaults to the spacing of the evaluation grid.
        min_total_mass: smallest total mass (Msun) the static PN buffers must support.
        buffers: explicit ``SpinTaylorBuffers`` (overrides ``min_total_mass``).
        f_max: LAL's ``f_max`` (Hz). When given (as a float), gamma is built on LAL's own grid (cumulative
            Boole + natural spline), which matches LAL to ~1e-12 instead of up to ~1e-2 rad at the lowest
            frequencies; costs ~10 ms per evaluation for 2^17 grid nodes.
        gamma_grid_n: static size of that grid; default from ``gamma_grid_size_for`` (min_eta).
        min_eta: smallest symmetric mass ratio the default gamma grid size must support.
        pn_nodes_per_step: spline nodes of the PN angles per accepted RKF45 step (LAL's own coarse samples where
            LAL's grid is sparse); 0 = LAL's uniform coarse time grid (up to ~1e6 nodes for light systems). Same
            mismatch vs LAL on the 1000-sample harness sweep, far less memory and time (NOTES.md, speed lever 17).
        pn_early_exit: under vmap, end the RKF45 loops when every batch member has stopped: same output, much less GPU
            latency. Not reverse differentiable under vmap; for gradient-free sampling.
        pn_lean: lean PN integration for sampling: same nodes, less GPU latency and memory (``spintaylor_pn_nodes_lean``).
        pn_overrides: fields of ``SpinTaylorBuffers`` to replace, e.g. attempts and nodes sized from a PE prior
            (``dev_scripts/pn_usage_pe.py``).
        gamma_f_uniform, gamma_growth: graded gamma grid: LAL's uniform cells below gamma_f_uniform (Hz), cell width
            gamma_growth x position above (requires f_max). None = LAL's uniform grid everywhere.
    """

    def __init__(
        self,
        f_ref: float = 20.0,
        f_min: float | None = None,
        delta_f: float | None = None,
        min_total_mass: float = 20.0,
        buffers: sta.SpinTaylorBuffers | None = None,
        f_max: float | None = None,
        gamma_grid_n: int | None = None,
        min_eta: float = 0.25,
        pn_nodes_per_step: int = 4,
        pn_early_exit: bool = False,
        pn_lean: bool = False,
        pn_overrides: dict | None = None,
        gamma_f_uniform: float | None = None,
        gamma_growth: float = 1.0 / 64.0,
    ) -> None:
        self.f_ref = f_ref
        self.f_min = f_min
        self.delta_f = delta_f
        self.min_total_mass = min_total_mass
        self._buffers = buffers
        self.f_max = f_max
        self.gamma_grid_n = gamma_grid_n
        self.min_eta = min_eta
        self.pn_nodes_per_step = pn_nodes_per_step
        self.pn_early_exit = pn_early_exit
        self.pn_lean = pn_lean
        self.pn_overrides = pn_overrides or {}
        self.gamma_f_uniform = gamma_f_uniform
        self.gamma_growth = gamma_growth

    def buffers(self, f_min: float, delta_f: float) -> sta.SpinTaylorBuffers:
        if self._buffers is not None:
            return self._buffers
        b = spintaylor_buffers_for(
            f_min, self.f_ref, delta_f, self.min_total_mass,
            nodes_per_step=self.pn_nodes_per_step, early_exit=self.pn_early_exit,
        )
        return b._replace(lean=self.pn_lean, **self.pn_overrides)

    def _gamma_grid_n(self, f_min: float, delta_f: float) -> int | None:
        if self.f_max is None:
            return None
        if self.gamma_grid_n is not None:
            return self.gamma_grid_n
        return gamma_grid_size_for(f_min, self.f_ref, delta_f, self.f_max, self.min_total_mass, self.min_eta)

    def _gamma_table(self, f_min: float, delta_f: float) -> np.ndarray | None:
        if self.f_max is None or self.gamma_f_uniform is None:
            return None
        return gamma_table_for(
            f_min, self.f_ref, delta_f, self.f_max, self.min_total_mass, self.min_eta, self.gamma_f_uniform, self.gamma_growth
        )

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return (
            "M_c", "eta", "s1_x", "s1_y", "s1_z", "s2_x", "s2_y", "s2_z", "d_L", "phase_c", "iota",
        )

    def __call__(
        self, frequency: Float[Array, " n_freq"], params: Mapping[str, FloatLike]
    ) -> dict[str, Complex[Array, " n_freq"]]:
        m1, m2 = Mc_eta_to_ms(jnp.array([params["M_c"], params["eta"]]))
        f_min = self.f_min if self.f_min is not None else frequency[0]
        delta_f = self.delta_f if self.delta_f is not None else frequency[1] - frequency[0]
        # static buffer sizes need concrete numbers: use the grid when it is concrete,
        # otherwise fall back to f_ref (pass f_min explicitly when jitting over the grid)
        concrete = not isinstance(frequency, Tracer)
        if self.f_min is not None:
            f_min_static = self.f_min
        elif concrete:
            f_min_static = float(frequency[0])
        else:
            f_min_static = self.f_ref
        if self.delta_f is not None:
            df_static = self.delta_f
        elif concrete:
            df_static = float(frequency[1] - frequency[0])
        else:
            df_static = 0.0
        hp, hc = generate_xphm_spintaylor(
            m1, m2,
            params["s1_x"], params["s1_y"], params["s1_z"],
            params["s2_x"], params["s2_y"], params["s2_z"],
            params["d_L"], params["iota"], params["phase_c"],
            frequency, self.f_ref, f_min, delta_f,
            self.buffers(min(f_min_static, self.f_ref), df_static),
            f_max=self.f_max,
            gamma_grid_n=self._gamma_grid_n(f_min_static, df_static),
            gamma_table=self._gamma_table(f_min_static, df_static),
        )
        return {"p": hp, "c": hc}

    def __repr__(self):
        return (
            f"IMRPhenomXPHM_SpinTaylor(f_ref={self.f_ref}, f_min={self.f_min}, "
            f"delta_f={self.delta_f}, min_total_mass={self.min_total_mass})"
        )
