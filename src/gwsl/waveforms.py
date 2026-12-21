"""Waveform models in the frequency domain.

The models are those of ripple: IMRPhenomD, the aligned-spin model of the dominant (2, 2) mode of a binary black
hole, IMRPhenomD_NRTidalv2, which adds the tidal effects of neutron stars to it, and IMRPhenomNSBH, for a black hole
and a neutron star (from a later release of ripple, see ``ripple_nsbh/README.md``). A waveform is returned as the two
polarisations at a given set of frequencies, for a signal that arrives at t = 0 with zero phase at the reference
frequency, such that the time and phase are set later by the detector response and by the likelihood.

Every model is also available in ``WAVEFORMS`` as a function of the frequencies, a dictionary of parameters and the
reference frequency, together with ``INTRINSIC``, the parameters that set the shape of its waveform (as opposed to
the distance, orientation, sky position and time, which only scale, rotate and shift it).

For the likelihood in single precision, ``AMPLITUDE_PHASE`` gives the (2, 2) mode of each model as an amplitude and a
phase, h = A exp(i Psi), at a distance of 1 Mpc and face on, from which the polarisations follow as
h_+ = h (1 + cos^2 iota) / 2 and h_x = -i h cos iota.
"""
import jax.numpy as jnp
from ripplegw.conversions import Mc_eta_to_ms
from ripplegw.waveforms.cbc.IMRPhenom_NRTidal import IMRPhenomD_NRTidalv2 as nrtidal
from ripplegw.waveforms.cbc.IMRPhenom_NRTidal.IMRPhenomD_NRTidalv2 import gen_IMRPhenomD_NRTidalv2_hphc
from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD as phenomd_
from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD import gen_IMRPhenomD_hphc
from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_utils import get_coeffs

from .ripple_nsbh import IMRPhenomNSBH as nsbh_


def symmetric_mass_ratio(q):
    """The symmetric mass ratio eta = m_1 m_2 / (m_1 + m_2)^2, for a mass ratio q = m_2 / m_1."""
    return q / (1 + q) ** 2


def phenomd(f, M_c, q, chi_1, chi_2, d_L, iota, f_ref):
    """The polarisations of IMRPhenomD at the frequencies f.

    Args:
        f: the frequencies [Hz].
        M_c: the detector-frame chirp mass [solar masses].
        q: the mass ratio m_2 / m_1 <= 1.
        chi_1, chi_2: the spins of the two black holes along the orbital angular momentum.
        d_L: the luminosity distance [Mpc].
        iota: the inclination of the orbital angular momentum to the line of sight [rad].
        f_ref: the reference frequency [Hz].

    Returns:
        h_+ and h_x at the frequencies f [strain / Hz].
    """
    theta = jnp.array([M_c, symmetric_mass_ratio(q), chi_1, chi_2, d_L, 0.0, 0.0, iota])
    return gen_IMRPhenomD_hphc(f, theta, f_ref)


def phenomd_nrtidalv2(f, M_c, q, chi_1, chi_2, lambda_1, lambda_2, d_L, iota, f_ref):
    """The polarisations of IMRPhenomD_NRTidalv2 at the frequencies f.

    The arguments are those of ``phenomd``, together with the dimensionless tidal deformabilities ``lambda_1`` and
    ``lambda_2`` of the heavier and the lighter star. The amplitude is tapered above the merger frequency, as in LAL.
    """
    theta = jnp.array([M_c, symmetric_mass_ratio(q), chi_1, chi_2, lambda_1, lambda_2, d_L, 0.0, 0.0, iota])
    return gen_IMRPhenomD_NRTidalv2_hphc(f, theta, f_ref, use_lambda_tildes=False)


def phenom_nsbh(f, M_c, q, chi_1, chi_2, lambda_2, d_L, iota, f_ref):
    """The polarisations of IMRPhenomNSBH at the frequencies f.

    The arguments are those of ``phenomd``, for a black hole (body 1) and a neutron star (body 2, the lighter one), with
    the dimensionless tidal deformability ``lambda_2`` of the star. The time is zero as in LAL with ``f_max = 0``: at the
    end of the model, M f = 0.2, rather than at the peak of the amplitude. (With another ``f_max``, as bilby sets it,
    LAL's waveform is the same up to a shift of the time.)
    """
    theta = jnp.array([M_c, symmetric_mass_ratio(q), chi_1, chi_2, lambda_2, d_L, 0.0, 0.0, iota])
    return nsbh_.gen_IMRPhenomNSBH_hphc(f, theta, f_ref)


WAVEFORMS = {
    "IMRPhenomD": lambda f, p, f_ref: phenomd(f, p["M_c"], p["q"], p["chi_1"], p["chi_2"], p["d_L"], p["iota"], f_ref),
    "IMRPhenomD_NRTidalv2": lambda f, p, f_ref: phenomd_nrtidalv2(f, p["M_c"], p["q"], p["chi_1"], p["chi_2"],
                                                                  p["lambda_1"], p["lambda_2"], p["d_L"], p["iota"],
                                                                  f_ref),
    "IMRPhenomNSBH": lambda f, p, f_ref: phenom_nsbh(f, p["M_c"], p["q"], p["chi_1"], p["chi_2"], p["lambda_2"],
                                                     p["d_L"], p["iota"], f_ref),
}


def phenomd_amplitude_phase(f, M_c, q, chi_1, chi_2, f_ref):
    """The amplitude and phase of the (2, 2) mode of IMRPhenomD at 1 Mpc, in the precision of the parameters."""
    m_1, m_2 = Mc_eta_to_ms(jnp.stack([M_c, symmetric_mass_ratio(q)]))
    theta = jnp.stack([m_1, m_2, chi_1, chi_2])
    coeffs = get_coeffs(theta)
    extrinsic = jnp.array([1.0, 0.0, 0.0], theta.dtype)
    return (phenomd_._amplitude_of(f, theta, extrinsic, coeffs),
            phenomd_._phase_of(f, theta, extrinsic, coeffs, f_ref))


def phenomd_nrtidalv2_amplitude_phase(f, M_c, q, chi_1, chi_2, lambda_1, lambda_2, f_ref):
    """The amplitude and phase of the (2, 2) mode of IMRPhenomD_NRTidalv2 at 1 Mpc, in the precision of the
    parameters."""
    m_1, m_2 = Mc_eta_to_ms(jnp.stack([M_c, symmetric_mass_ratio(q)]))
    theta = jnp.stack([m_1, m_2, chi_1, chi_2, lambda_1, lambda_2])
    extrinsic = jnp.array([1.0, 0.0, 0.0], theta.dtype)
    amplitude, phase = nrtidal._bbh_amp_psi(f, theta, extrinsic, f_ref)
    return nrtidal._amplitude_of(f, theta, extrinsic, amplitude), nrtidal._phase_of(f, theta, phase)


def phenom_nsbh_amplitude_phase(f, M_c, q, chi_1, chi_2, lambda_2, f_ref):
    """The amplitude and phase of the (2, 2) mode of IMRPhenomNSBH at 1 Mpc, in the precision of the parameters."""
    amplitude, phase = nsbh_._amp_phase(f, M_c, symmetric_mass_ratio(q), chi_1, chi_2, lambda_2, 1.0, 0.0, 0.0, f_ref,
                                        None)
    dtype = jnp.result_type(M_c)
    return amplitude.astype(dtype), phase.astype(dtype)


AMPLITUDE_PHASE = {
    "IMRPhenomD": lambda f, p, f_ref: phenomd_amplitude_phase(f, p["M_c"], p["q"], p["chi_1"], p["chi_2"], f_ref),
    "IMRPhenomD_NRTidalv2": lambda f, p, f_ref: phenomd_nrtidalv2_amplitude_phase(
        f, p["M_c"], p["q"], p["chi_1"], p["chi_2"], p["lambda_1"], p["lambda_2"], f_ref),
    "IMRPhenomNSBH": lambda f, p, f_ref: phenom_nsbh_amplitude_phase(f, p["M_c"], p["q"], p["chi_1"], p["chi_2"],
                                                                     p["lambda_2"], f_ref),
}
INTRINSIC = {"IMRPhenomD": ["M_c", "q", "chi_1", "chi_2"],
             "IMRPhenomD_NRTidalv2": ["M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2"],
             "IMRPhenomNSBH": ["M_c", "q", "chi_1", "chi_2", "lambda_2"]}
