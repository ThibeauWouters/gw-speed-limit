"""A matched-filter search, which finds a first estimate of the signal from the data alone.

Relative binning needs a fiducial waveform close to the signal, and in a catalogue analysis nothing is known about
the signal beforehand other than the trigger time. We therefore filter the data with a small bank of IMRPhenomD
templates of the dominant mode, over arrival times within a short window around the trigger time in each detector,
and keep the template with the largest network signal-to-noise ratio, together with its arrival time in each
detector. The bank is coarse, since the fiducial only has to be good enough for a first round of sampling, after which
it is refitted (see ``gwsl.relbin``).

For a template h of unit distance and the data d, the signal-to-noise ratio maximised over the phase, as a function of
the arrival time t, is

    rho^2(t) = |<d | h e^{-2 pi i f t}>|^2 / <h | h>,

and all arrival times are computed at once with an inverse FFT.
"""
import warnings
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .waveforms import phenomd

BANK_STEP = 0.01                   # spacing of the bank in ln M_c
BANK_Q = (1.0, 0.5, 0.25)          # mass ratios of the bank
BANK_CHI = (-0.2, 0.15, 0.5)       # spins of the bank (the same for both black holes)
WINDOW = 0.15                      # largest offset of the arrival time from the trigger time in each detector [s]


@dataclass
class Trigger:
    """The loudest template of the search.

    Attributes:
        M_c, q, chi: its chirp mass [solar masses], mass ratio and (equal, aligned) spins.
        snr: the network signal-to-noise ratio, i.e. the square root of the sum over detectors of rho^2.
        snr_detectors: the signal-to-noise ratio in each detector.
        t_detectors: the arrival time in each detector, relative to the start of the segment [s].
        n_templates: the number of templates in the bank.
    """

    M_c: float
    q: float
    chi: float
    snr: float
    snr_detectors: dict
    t_detectors: dict
    n_templates: int


def template_bank(M_c_range, q_min=0.0, step=BANK_STEP, q=BANK_Q, chi=BANK_CHI):
    """A bank evenly spaced in ln M_c within ``M_c_range``, on a grid of mass ratios above ``q_min`` and equal spins.

    Returns:
        The chirp mass, mass ratio and spin of each template, as three arrays.
    """
    M_c = np.clip(np.exp(np.arange(np.log(M_c_range[0]), np.log(M_c_range[1]), step)), *M_c_range)
    grid = np.meshgrid(M_c, [x for x in q if x >= q_min], chi, indexing="ij")
    return tuple(g.ravel() for g in grid)


def matched_filter(fd, detectors, t_trigger, f_ref, window=WINDOW, f_max=None, batch=None, single=False):
    """Build the matched filter of the data of an event.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the detectors.
        t_trigger: the trigger time relative to the start of the segment [s].
        f_ref: the reference frequency of the waveform [Hz].
        window: the largest offset of the arrival time from the trigger time [s].
        f_max: the highest frequency used by the filter [Hz], by default that of the band.
        batch: the number of templates filtered at once, by default all of them; a long segment needs fewer at once
            to fit in memory.
        single: if True, the filter is computed in single precision (the templates, the products with the data and
            the inverse FFT), with the data weighted in double precision first; it is traced with JAX's 64-bit types
            switched off, as the likelihood of ``gwsl.relbin.float32_binned_likelihood`` is.

    Returns:
        A function of arrays of chirp masses, mass ratios and spins (one template each), which returns for each
        template and detector the largest rho^2 within the window and the arrival time at which it is reached, relative
        to the start of the segment [s]. The data enter the compiled filter as arguments, so that filters of data of
        the same shape (e.g. many simulated signals) share one compilation.
    """
    keep = slice(None) if f_max is None else fd.f <= f_max
    f = fd.f[keep]
    n_fft = 1 << int(np.ceil(np.log2(len(f))))
    t = np.arange(n_fft) / (n_fft * fd.df)                           # arrival times, periodic over the segment
    offset = (t - t_trigger + 0.5 / fd.df) % (1 / fd.df) - 0.5 / fd.df
    weight = np.stack([4 * fd.df / fd.psd[det][keep] for det in detectors])
    data = np.stack([fd.data[det][keep] for det in detectors]) * weight
    if not single:
        args = (jnp.asarray(f), jnp.asarray(weight), jnp.asarray(data), jnp.asarray(np.abs(offset) <= window),
                jnp.asarray(t), f_ref)
        return lambda M_c, q, chi: _filter(*args, M_c, q, chi, n_fft=n_fft,
                                           batch=batch or _batch(len(M_c), len(detectors), n_fft))

    # rho^2 is unchanged by dividing the weights by c and the weighted data by sqrt(c), and by any scale of the
    # template, which keeps them within the range of single precision
    c = weight.max()
    weight, data = weight / c, data / np.sqrt(c)

    def single_filter(M_c, q, chi):
        with jax.enable_x64(False), warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Explicitly requested dtype float64")
            # the index of the arrival time rather than the time itself, which is looked up in double precision
            args = (jnp.asarray(f, jnp.float32), jnp.asarray(weight, jnp.float32), jnp.asarray(data, jnp.complex64),
                    jnp.asarray(np.abs(offset) <= window), jnp.arange(n_fft, dtype=jnp.int32), np.float32(f_ref))
            template = (jnp.asarray(x, jnp.float32) for x in (M_c, q, chi))
            rho2, index = _filter(*args, *template, n_fft=n_fft, batch=batch or _batch(len(M_c), len(detectors), n_fft),
                                  normalise=True)
        return rho2.astype(jnp.float64), jnp.asarray(t)[index]

    return single_filter


FILTER_MEMORY = 2 ** 31    # the bytes that the templates filtered at once may take on the device, about 2 GiB


def _batch(n_templates, n_detectors, n_fft):
    """The number of templates to filter at once: all of them if they fit in ``FILTER_MEMORY``, at 32 bytes for each
    detector and time of each template (the products with the data and their transforms), and otherwise as many as
    fit. The templates are filtered independently, so the batches do not change the result; a long segment with a high
    highest frequency (e.g. 16 s up to 3584 Hz with three detectors) would otherwise need more than 10 GiB."""
    per_template = 32 * n_detectors * n_fft
    return None if n_templates * per_template <= FILTER_MEMORY else max(1, FILTER_MEMORY // per_template)


@partial(jax.jit, static_argnames=("n_fft", "batch", "normalise"))
def _filter(f, weight, data, inside, t, f_ref, M_c, q, chi, n_fft, batch, normalise=False):
    def one(M_c, q, chi):
        h, _ = phenomd(f, M_c, q, chi, chi, 1.0, 0.0, f_ref)         # face-on: h_+ is the (2, 2) mode alone
        if normalise:                                                 # to its largest amplitude
            h = h / jnp.max(jnp.abs(h))
        norm = jnp.sum(weight * jnp.abs(h) ** 2, axis=1)
        x = jnp.zeros((len(data), n_fft), data.dtype).at[:, : len(f)].set(jnp.conj(h) * data)
        r = jnp.where(inside, jnp.abs(n_fft * jnp.fft.ifft(x, axis=1)) ** 2 / norm[:, None], -1.0)
        return jnp.max(r, axis=1), t[jnp.argmax(r, axis=1)]

    if batch is None:
        return jax.vmap(one)(M_c, q, chi)
    return jax.lax.map(lambda x: one(*x), (M_c, q, chi), batch_size=batch)


def search(fd, detectors, t_trigger, f_ref, bounds, window=WINDOW):
    """Find the loudest template of the bank in the data of an event.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the detectors.
        t_trigger: the trigger time relative to the start of the segment [s].
        f_ref: the reference frequency of the waveform [Hz].
        bounds: the ranges of the prior (a ``gwsl.prior.Bounds``), which set the range of the bank.
        window: the largest offset of the arrival time from the trigger time [s].

    Returns:
        A ``Trigger``.
    """
    bank = template_bank(bounds.M_c, bounds.q_min)
    rho2, arrival = (np.asarray(x) for x in matched_filter(fd, detectors, t_trigger, f_ref, window)(*bank))
    j = int(np.argmax(rho2.sum(axis=1)))
    return Trigger(float(bank[0][j]), float(bank[1][j]), float(bank[2][j]), float(np.sqrt(rho2[j].sum())),
                   {det: float(np.sqrt(rho2[j, i])) for i, det in enumerate(detectors)},
                   {det: float(arrival[j, i]) for i, det in enumerate(detectors)}, len(bank[0]))
