"""The Gaussian noise likelihood, marginalised over the phase of the signal.

For data d in a set of detectors with noise PSDs S_n, and a signal h, the log likelihood (relative to the noise-only
hypothesis) is

    ln L = Re <d | h> - <h | h> / 2,    with    <a | b> = 4 df sum_f a*(f) b(f) / S_n(f),

summed over the detectors. For a waveform of the dominant (2, 2) mode, the phase of the signal only multiplies h by
a constant complex phase, so that the likelihood can be integrated over a uniform prior on the phase in closed form,
which gives

    ln L = ln I_0(|<d | h>|) - <h | h> / 2,

where I_0 is the modified Bessel function of the first kind, and h is evaluated at zero phase.
"""
import jax.numpy as jnp
from jax.scipy.special import i0e

from .detectors import OMEGA_EARTH, detector, project, response, sidereal_time
from .waveforms import WAVEFORMS


def log_i0(x):
    """ln I_0(x) for x >= 0, computed without overflow for large x."""
    return jnp.log(i0e(x)) + x


def phase_marginalised_likelihood(fd, detectors, trigger_time, f_ref, waveform="IMRPhenomD"):
    """Build the log likelihood of a waveform model (by default IMRPhenomD), marginalised over the phase, for the data
    of one event.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the detectors to use, e.g. ``["H1", "L1"]``.
        trigger_time: the GPS time to which the time parameter ``t_c`` is relative.
        f_ref: the reference frequency of the waveform [Hz].
        waveform: the name of the model in ``gwsl.waveforms.WAVEFORMS``.

    Returns:
        A function of a dictionary of parameters (the intrinsic parameters of the model, ``d_L``, ``iota``, ``ra``,
        ``dec``, ``psi`` and ``t_c``, the arrival time at the centre of the Earth minus the trigger time), which returns
        the log likelihood relative to the noise-only hypothesis.
    """
    f = jnp.asarray(fd.f)
    dets = [detector(name) for name in detectors]
    weight = {name: 4 * fd.df / jnp.asarray(fd.psd[name]) for name in detectors}
    data = {name: jnp.conj(jnp.asarray(fd.data[name])) * weight[name] for name in detectors}
    gmst = sidereal_time(trigger_time)
    t_trigger = trigger_time - fd.t_start
    model = WAVEFORMS[waveform]

    def log_likelihood(p):
        h_plus, h_cross = model(f, p, f_ref)
        d_h, h_h = 0.0, 0.0
        for det in dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            h = project(f, h_plus, h_cross, f_plus, f_cross, t_trigger + p["t_c"] + delay)
            d_h = d_h + jnp.sum(data[det.name] * h)
            h_h = h_h + jnp.sum(weight[det.name] * jnp.abs(h) ** 2)
        return log_i0(jnp.abs(d_h)) - 0.5 * h_h

    return log_likelihood
