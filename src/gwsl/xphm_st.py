"""IMRPhenomXPHM-SpinTaylor, as the LVK analyses of O4 use it.

The waveform is ripple-phenom's (vendored in ``gwsl.ripple_st``): the co-precessing (2, 1), (2, 2), (3, 2), (3, 3) and
(4, 4) modes of IMRPhenomXHM, twisted up with the precession angles of PrecVersion 320, which are found by integrating
the SpinTaylorT4 equations for the spins and the orbital angular momentum. Three things differ from ripple-phenom's
``generate_xphm_spintaylor``:

- The final spin. ripple-phenom follows LAL's default, PhenomXPFinalSpinMod 4, in which the final spin is estimated
  again from the spins at the end of the integration. The LVK set PhenomXPFinalSpinMod 2, in which the precessing
  final spin is that of the initial in-plane spins, which ``final_spin_mod=2`` (the default here) selects.
- The modes are returned one by one (``mode_pieces``) rather than summed, so that the likelihood can marginalise over
  the reference phase: the phase multiplies the modes with m' = 1, 2, 3, 4 by exp(i m' phi), and the likelihood is a
  quadratic function of these four factors.

- Where the SpinTaylor angles cannot be found, LAL does not fail: the angles need at least four samples of the PN
  integration (or of the grid of gamma), and with fewer LAL carries on with the angles of the multiple-scale analysis
  (MSA, PrecVersion 223) and the same arguments. This happens for heavy binaries, for which the integration from
  ``f_ref`` ends after a step or two (in our check against LAL, at total masses of 310 to 574 solar masses with
  ``f_ref`` = 20 Hz). ripple-phenom returns NaN there; ``mode_pieces`` follows LAL (``fallback=True``), so that the
  model is that of the LVK analyses over the whole prior. LAL's further fallback, to the NNLO angles (PrecVersion 102)
  where the MSA system cannot be set up, is not reproduced.

The PN integration uses static buffers, which ``settings`` sizes for a range of masses, and the gamma angle is integrated
on a grid that is LAL's below ``GAMMA_F_UNIFORM`` and coarser above it (the setting for sampling, ``fast=True``).
Where a buffer is too small for a point, the waveform is flagged as not ``ok``.
"""
import jax
import jax.numpy as jnp

from .ripple_st.constants import MPC, MRSUN, MTSUN, PI
from .ripple_st.waveforms.cbc.IMRPhenomX import LALSimIMRPhenomX_precession as msa
from .ripple_st.waveforms.cbc.IMRPhenomX import SpinTaylor_angles as sta
from .ripple_st.waveforms.cbc.IMRPhenomX.IMRPhenomXHM import XLALSimIMRPhenomXHMGethlmModes, build_pWF22
from .ripple_st.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import (
    BetaPowers,
    IMRPhenomXWignerdCoefficients_cosbeta,
    compute_chiTot_perp,
    twist_21,
    twist_22,
    twist_32,
    twist_33,
    twist_44,
)
from .ripple_st.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM_SpinTaylor import (
    M_MAX,
    M_MIN,
    gamma_grid_size_for,
    gamma_table_for,
    spintaylor_buffers_for,
)
from .ripple_st.waveforms.cbc.IMRPhenomX.initialize_MSA_system import lal_M_sec
from .ripple_st.waveforms.cbc.IMRPhenomX.LALSimIMRPhenomX_precession import mf_twist_cutoff

MODES = [(2, 1), (2, 2), (3, 2), (3, 3), (4, 4)]
M_PRIME = [1, 2, 2, 3, 4]          # the m' of each mode, i.e. the power of exp(i phi) that multiplies it
GAMMA_F_UNIFORM = 50.0             # LAL's gamma grid below this frequency [Hz] ...
GAMMA_GROWTH = 1.0 / 64.0          # ... and cells growing as this fraction of their position above it


def settings(f_min, f_ref, delta_f, f_max, min_total_mass, min_eta, fast=True):
    """The static settings of ``mode_pieces`` for total masses of at least ``min_total_mass`` and symmetric mass ratios
    of at least ``min_eta``: the buffers of the PN integration, and the grid of the gamma angle.

    With ``fast=False`` the gamma angle is integrated on LAL's grid (ripple-phenom's most accurate setting). With
    ``fast=True``, for sampling, the PN integration only keeps what the angles need, the integration of a batch of
    points stops once all of them have finished, and the gamma grid grows above ``GAMMA_F_UNIFORM``.
    """
    buffers = spintaylor_buffers_for(min(f_min, f_ref), f_ref, delta_f, min_total_mass, nodes_per_step=4,
                                     early_exit=fast)
    if not fast:
        return {"buffers": buffers, "f_max": float(f_max),
                "gamma_grid_n": gamma_grid_size_for(f_min, f_ref, delta_f, f_max, min_total_mass, min_eta)}
    return {"buffers": buffers._replace(lean=True), "f_max": float(f_max),
            "gamma_table": gamma_table_for(f_min, f_ref, delta_f, f_max, min_total_mass, min_eta, GAMMA_F_UNIFORM,
                                           GAMMA_GROWTH)}


def mode_pieces(mass_1, mass_2, chi_1, chi_2, distance, inclination, phi_ref, f, f_ref, f_min, delta_f, buffers,
                f_max=None, gamma_grid_n=None, gamma_table=None, final_spin_mod=2, fallback=True,
                return_fallback=False):
    """The modes of IMRPhenomXPHM-SpinTaylor, one by one.

    Args:
        mass_1, mass_2: the detector-frame masses, mass_1 >= mass_2 [solar masses].
        chi_1, chi_2: the dimensionless spin vectors at ``f_ref``, in the frame in which the orbital angular momentum
            is along z and the line of sight is in the x-z plane (LAL's frame, see ``gwsl.prior.lal_frame_spins``).
        distance: the luminosity distance [Mpc].
        inclination: the angle between the orbital angular momentum and the line of sight at ``f_ref`` [rad].
        phi_ref: the reference phase [rad].
        f: the frequencies [Hz].
        f_ref, f_min, delta_f: the reference frequency, the lowest frequency of the waveform and the frequency step
            [Hz], which set where the PN integration starts.
        buffers, f_max, gamma_grid_n, gamma_table: the static settings (see ``settings``).
        final_spin_mod: the final-spin option of LAL, 2 (the LVK's) or 4 (LAL's default).
        fallback: where the SpinTaylor angles cannot be found, use the MSA angles as LAL does (only with
            ``final_spin_mod=2``); otherwise, ripple-phenom's behaviour, the waveform is not ``ok`` there.
        return_fallback: also return whether the MSA angles were used.

    Returns:
        ``h`` (5, n): the co-precessing modes h_lm, times (-1)^l / 2; ``t_plus`` and ``t_cross`` (5, n): the factors
        that twist them up into h_+ and h_x, such that h_+ = sum(h * t_plus) and h_x = sum(h * t_cross); and ``ok``,
        False where a static buffer was too small.
    """
    args = (mass_1, mass_2, chi_1, chi_2, distance, inclination, phi_ref, f, f_ref)
    h, t_plus, t_cross, ok, lal_fail = _spintaylor(*args, f_min, delta_f, buffers, f_max, gamma_grid_n, gamma_table,
                                                   final_spin_mod)
    if fallback:
        if final_spin_mod != 2:
            raise ValueError("the fallback to the MSA angles is written for PhenomXPFinalSpinMod 2 only")
        h, t_plus, t_cross = (jnp.where(lal_fail, b, a) for a, b in zip((h, t_plus, t_cross), _msa(*args), strict=True))
        ok = ok | lal_fail
    else:
        lal_fail = jnp.zeros_like(lal_fail, dtype=bool)
    return (h, t_plus, t_cross, ok, lal_fail) if return_fallback else (h, t_plus, t_cross, ok)


def _spintaylor(mass_1, mass_2, chi_1, chi_2, distance, inclination, phi_ref, f, f_ref, f_min, delta_f, buffers,
                f_max, gamma_grid_n, gamma_table, final_spin_mod):
    """ripple-phenom's waveform, mode by mode, and whether LAL would have fallen back to the MSA angles."""
    chi1x, chi1y, chi1z = chi_1[0], chi_1[1], chi_1[2]
    chi2x, chi2y, chi2z = chi_2[0], chi_2[1], chi_2[2]
    M_sec = lal_M_sec(mass_1, mass_2)
    Mf = f * M_sec
    Mtot = mass_1 + mass_2
    eta = mass_1 * mass_2 / (Mtot * Mtot)
    amp0 = Mtot * MRSUN * Mtot * MTSUN / (distance * MPC)

    # the aligned-spin remnant, which sets where the PN integration ends
    pw_al = build_pWF22(mass_1, mass_2, chi1z, chi2z, f_ref)
    fCut = (pw_al["fRING22"] + 8.0 * pw_al["fDAMP22"]) / (MTSUN * Mtot)
    fMECO, Mfinal = pw_al["fMECO"], pw_al["finmass"]

    # the precessing remnant from the initial in-plane spins
    chiTot_perp = compute_chiTot_perp(mass_1, mass_2, chi1x, chi1y, chi2x, chi2y)
    af_prec = sta.precessing_final_spin_2017(eta, chi1z, chi2z, chiTot_perp)
    af_prec = jnp.where(jnp.abs(af_prec) > 1.0, jnp.copysign(1.0, af_prec), af_prec)
    fRING_p = sta.evaluate_QNMfit_fring22(af_prec) / Mfinal
    fDAMP_p = sta.evaluate_QNMfit_fdamp22(af_prec) / Mfinal

    v_ref = jnp.cbrt(PI * M_sec * f_ref)
    jf = sta.j_frame(mass_1, mass_2, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z, v_ref, phi_ref, inclination,
                     sta.spintaylor_L_coeffs(eta, chi1z, chi2z))

    # the SpinTaylor angles
    integration_buffer = 3.0 * delta_f
    flow = (f_min - integration_buffer) * 2.0 / M_MAX
    gamma_xmax = None
    if f_max is not None:
        gamma_xmax = (jnp.maximum(f_max * M_sec, fRING_p + 4.0 * fDAMP_p) + integration_buffer * M_sec) * 2.0 / M_MIN
    st = sta.spintaylor_angles_setup(
        mass_1, mass_2, jnp.array([chi1x, chi1y, chi1z]), jnp.array([chi2x, chi2y, chi2z]), flow, f_ref, fCut,
        f_ref * (MTSUN * Mtot), jf, delta_f * (MTSUN * Mtot), fRING_p, fDAMP_p, fMECO, Mfinal, flow * (MTSUN * Mtot),
        sta.gamma_grid_deltaMF(f_ref, mass_1, mass_2, chi1z, chi2z, Mtot), buffers, gamma_xmax=gamma_xmax,
        gamma_grid_n=gamma_grid_n, gamma_table=gamma_table, final_spin_mod=final_spin_mod, afinal_in=af_prec)

    # the co-precessing modes, with the final spin of the angles
    pWF22 = build_pWF22(mass_1, mass_2, chi1z, chi2z, f_ref, afinal_override=st.afinal)
    hlm = XLALSimIMRPhenomXHMGethlmModes(Mf, pWF22, phi0=0.0, ell_mm_pairs=MODES)
    h = jnp.stack([(-1 if ell % 2 else 1) * hlm[(ell, mm)] for ell, mm in MODES]) * amp0

    # the twist
    def angles(m):
        alpha, cosb, gamma = sta.spintaylor_angles_eval(st, Mf * (2.0 / m))
        return alpha - st.alpha_ref + jf.alpha0, cosb, -gamma + jf.epsilon0

    (al1, cb1, ep1), (al2, cb2, ep2), (al3, cb3, ep3), (al4, cb4, ep4) = (angles(m) for m in (1, 2, 3, 4))
    cBh, sBh = IMRPhenomXWignerdCoefficients_cosbeta(jnp.stack([cb1, cb2, cb3, cb4]))
    bp = [BetaPowers.from_half_angle_trig(cBh[i], sBh[i]) for i in range(4)]
    e2 = jnp.exp(1j * al2)
    twists = [twist_21(jnp.exp(1j * al1), jf.thetaJN, bp[0]), twist_22(e2, jf.thetaJN, bp[1]),
              twist_32(e2, jf.thetaJN, bp[1]), twist_33(jnp.exp(1j * al3), jf.thetaJN, bp[2]),
              twist_44(jnp.exp(1j * al4), jf.thetaJN, bp[3])]
    hp_t = jnp.stack([t[0] for t in twists])
    hc_t = jnp.stack([t[1] for t in twists])
    e = jnp.exp(-1j * jnp.stack([ep1, 2 * ep2, 2 * ep2, 3 * ep3, 4 * ep4]))
    # the rotation of the polarisations by zeta is linear, so it is applied mode by mode
    c2z, s2z = jnp.cos(2.0 * jf.zeta_polarization), jnp.sin(2.0 * jf.zeta_polarization)
    t_plus = (c2z * hp_t + s2z * hc_t) * e
    t_cross = (c2z * hc_t - s2z * hp_t) * e
    h = jnp.where((Mf <= mf_twist_cutoff(eta, chi1z, chi2z, M_sec))[None, :], h / 2.0, 0.0)
    return h, t_plus, t_cross, st.ok, st.lal_fail


def _msa(mass_1, mass_2, chi_1, chi_2, distance, inclination, phi_ref, f, f_ref):
    """IMRPhenomXPHM with the MSA angles (PrecVersion 223) and PhenomXPFinalSpinMod 2, mode by mode: what LAL's call
    with PrecVersion 320 gives where the SpinTaylor angles cannot be found.

    It is ripple-phenom's IMRPhenomXPHM (``generate_xphm`` and its twist), with the final spin of PhenomXPFinalSpinMod 2
    (from the in-plane spin ``chiTot_perp``, as LAL keeps the caller's option) rather than the MSA-averaged one of
    LAL's default for PrecVersion 223.
    """
    chi1x, chi1y, chi1z = chi_1[0], chi_1[1], chi_1[2]
    chi2x, chi2y, chi2z = chi_2[0], chi_2[1], chi_2[2]
    M_sec = lal_M_sec(mass_1, mass_2)
    Mf = f * M_sec
    Mtot = mass_1 + mass_2
    eta = mass_1 * mass_2 / Mtot ** 2
    amp0 = Mtot * MRSUN * Mtot * MTSUN / (distance * MPC)
    chiTot_perp = compute_chiTot_perp(mass_1, mass_2, chi1x, chi1y, chi2x, chi2y)
    pWF22 = build_pWF22(mass_1, mass_2, chi1z, chi2z, f_ref, chip=chiTot_perp)
    hlm = XLALSimIMRPhenomXHMGethlmModes(Mf, pWF22, phi0=0.0, ell_mm_pairs=MODES)
    h = jnp.stack([(-1 if ell % 2 else 1) * hlm[(ell, mm)] for ell, mm in MODES]) * amp0
    m1f, m2f = mass_1 / Mtot, mass_2 / Mtot
    oam = msa.flag_222_223_twoPN_non_spinning_orbitan_angular_momentum(eta, eta ** 2, chi1z, chi2z, m1f - m2f, PI ** 2)
    v_ref = jnp.cbrt(PI * Mtot * MTSUN * f_ref)
    L_ref = msa.XLALSimIMRPhenomXLPNAnsatz(v_ref, eta / v_ref, *oam[:10])
    theta_jn, _, _, phi_j_sf, kappa, zeta = msa.compute_thetaJN_kappa_and_zeta(
        m1f, m2f, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z, L_ref, phi_ref, inclination)
    setup = msa.compute_msa_precession_setup(mass_1, mass_2, chi1x, chi1y, chi1z, chi2x, chi2y, chi2z, f_ref, kappa,
                                             phi_j_sf)
    alpha, eps, cosb = jax.vmap(msa.compute_evolved_spin_given_setup, in_axes=(None, 0, None))(
        Mf, jnp.array([1, 2, 3, 4]), setup)
    cBh, sBh = IMRPhenomXWignerdCoefficients_cosbeta(cosb)
    bp = [BetaPowers.from_half_angle_trig(cBh[i], sBh[i]) for i in range(4)]
    e2 = jnp.exp(1j * alpha[1])
    twists = [twist_21(jnp.exp(1j * alpha[0]), theta_jn, bp[0]), twist_22(e2, theta_jn, bp[1]),
              twist_32(e2, theta_jn, bp[1]), twist_33(jnp.exp(1j * alpha[2]), theta_jn, bp[2]),
              twist_44(jnp.exp(1j * alpha[3]), theta_jn, bp[3])]
    hp_t = jnp.stack([t[0] for t in twists])
    hc_t = jnp.stack([t[1] for t in twists])
    e = jnp.exp(-1j * jnp.stack([eps[0], 2 * eps[1], 2 * eps[1], 3 * eps[2], 4 * eps[3]]))
    c2z, s2z = jnp.cos(2.0 * zeta), jnp.sin(2.0 * zeta)
    h = jnp.where((Mf <= mf_twist_cutoff(eta, chi1z, chi2z, M_sec))[None, :], h / 2.0, 0.0)
    return h, (c2z * hp_t + s2z * hc_t) * e, (c2z * hc_t - s2z * hp_t) * e


def polarisations(*args, **kwargs):
    """h_+ and h_x of IMRPhenomXPHM-SpinTaylor (the arguments of ``mode_pieces``), NaN where ``ok`` is False."""
    h, t_plus, t_cross, ok = mode_pieces(*args, **kwargs)[:4]
    return (jnp.where(ok, jnp.sum(h * t_plus, axis=0), jnp.nan), jnp.where(ok, jnp.sum(h * t_cross, axis=0), jnp.nan))
