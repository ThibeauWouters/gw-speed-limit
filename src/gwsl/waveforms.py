"""Waveform models in the frequency domain.

For now this contains IMRPhenomD, the aligned-spin model of the dominant (2, 2) mode of a binary black hole, as
implemented in ripple. The waveform is returned as the two polarisations at a given set of frequencies, for a signal
that arrives at t = 0 with zero phase at the reference frequency, such that the time and phase are set later by the
detector response and by the likelihood.
"""
import jax.numpy as jnp
from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD import gen_IMRPhenomD_hphc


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
