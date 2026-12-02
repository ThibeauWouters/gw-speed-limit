"""IMRPhenomXPHM with the angles of the multiple-scale analysis (MSA), LAL's default version of the model.

The waveform is ripple-phenom's ``generate_xphm`` (vendored in ``gwsl.ripple_st``): the co-precessing (2, 1), (2, 2),
(3, 2), (3, 3) and (4, 4) modes of IMRPhenomXHM, twisted up with the precession angles of PrecVersion 223, which are
found in closed form from the MSA solution for the spins. As in LAL's default (PhenomXPFinalSpinMod 3), the final spin
is that of the spins averaged over the precession cycle. As for ``gwsl.xphm_st``, the modes are returned one by one so
that the likelihood can marginalise over the reference phase.

Where the MSA system cannot be set up, LAL falls back to the NNLO angles (PrecVersion 102); this is not reproduced.
"""
import jax
import jax.numpy as jnp

from .ripple_st.constants import MPC, MRSUN, MTSUN, PI
from .ripple_st.waveforms.cbc.IMRPhenomX import LALSimIMRPhenomX_precession as msa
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
from .ripple_st.waveforms.cbc.IMRPhenomX.initialize_MSA_system import IMRPhenomX_Initialize_MSA_System, lal_M_sec

MODES = [(2, 1), (2, 2), (3, 2), (3, 3), (4, 4)]
M_PRIME = [1, 2, 2, 3, 4]          # the m' of each mode, i.e. the power of exp(i phi) that multiplies it


def mode_pieces(mass_1, mass_2, chi_1, chi_2, distance, inclination, phi_ref, f, f_ref, final_spin_mod=3):
    """The modes of IMRPhenomXPHM, one by one.

    The arguments and the returns are those of ``gwsl.xphm_st.mode_pieces``; ``ok`` is True wherever the waveform is
    finite. ``final_spin_mod`` is LAL's PhenomXPFinalSpinMod: 3, the default of PrecVersion 223, or 2, the final spin
    from the in-plane spin at the reference frequency (that of the LVK's calls of IMRPhenomXPHM-SpinTaylor, which LAL
    keeps where it falls back to the MSA angles).
    """
    chi1x, chi1y, chi1z = chi_1[0], chi_1[1], chi_1[2]
    chi2x, chi2y, chi2z = chi_2[0], chi_2[1], chi_2[2]
    M_sec = lal_M_sec(mass_1, mass_2)
    Mf = f * M_sec
    Mtot = mass_1 + mass_2
    eta = mass_1 * mass_2 / Mtot ** 2
    amp0 = Mtot * MRSUN * Mtot * MTSUN / (distance * MPC)
    if final_spin_mod == 3:
        init = IMRPhenomX_Initialize_MSA_System(mass_1=mass_1, mass_2=mass_2, chi1x=chi1x, chi1y=chi1y, chi1z=chi1z,
                                                chi2x=chi2x, chi2y=chi2y, chi2z=chi2z, reference_frequency=f_ref)
        pWF22 = build_pWF22(mass_1, mass_2, chi1z, chi2z, f_ref, msa_SAv2=init[15], msa_S1L_pav=init[32],
                            msa_S2L_pav=init[33])
    elif final_spin_mod == 2:
        pWF22 = build_pWF22(mass_1, mass_2, chi1z, chi2z, f_ref,
                            chip=compute_chiTot_perp(mass_1, mass_2, chi1x, chi1y, chi2x, chi2y))
    else:
        raise ValueError("final_spin_mod must be 2 or 3")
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
    # the rotation of the polarisations by zeta is linear, so it is applied mode by mode
    c2z, s2z = jnp.cos(2.0 * zeta), jnp.sin(2.0 * zeta)
    t_plus = (c2z * hp_t + s2z * hc_t) * e
    t_cross = (c2z * hc_t - s2z * hp_t) * e
    h = jnp.where((Mf <= msa.mf_twist_cutoff(eta, chi1z, chi2z, M_sec))[None, :], h / 2.0, 0.0)
    ok = jnp.all(jnp.isfinite(h)) & jnp.all(jnp.isfinite(t_plus)) & jnp.all(jnp.isfinite(t_cross))
    return h, t_plus, t_cross, ok


def polarisations(*args, **kwargs):
    """h_+ and h_x of IMRPhenomXPHM (the arguments of ``mode_pieces``)."""
    h, t_plus, t_cross, _ = mode_pieces(*args, **kwargs)
    return jnp.sum(h * t_plus, axis=0), jnp.sum(h * t_cross, axis=0)
