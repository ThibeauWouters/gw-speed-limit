"""The posterior of a run as the cards and the comparisons between runs read it, and a small file that holds just that.

A run's ``samples.npz`` holds every sample of the sampler in every parameter (about 20 MB for IMRPhenomXPHM). Where
the run has been reweighted to the exact likelihood (``exact.npz``, see ``gwsl.reweight``), its posterior is the
samples at ``exact.npz``'s index with its weights, a few thousand rows. ``card.npz`` holds those rows of the physical
parameters, with the weights as ``exact.npz`` has them (a few hundred kB), so that the cards of a dataset can be
remade, and runs on other hardware compared, without downloading ``samples.npz``:

    card.npz    the physical parameters (``PARAMETERS`` that the run has) at the rows of its posterior, ``weights``
                and ``exact`` (whether the rows and weights are those of ``exact.npz``)

``read`` gives the same arrays from either file, so that everything computed from them, random draws included, is the
same whichever is there. A run that has not been reweighted keeps every sample in its posterior, so it gets no
``card.npz`` and is read from ``samples.npz``.
"""
from pathlib import Path

import numpy as np

CARD_DATA = "card.npz"
# every physical parameter that a card or a comparison reads (those of the aligned and of the precessing waveforms)
PARAMETERS = ("M_c", "q", "chi_1", "chi_2", "iota", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn",
              "d_L", "ra", "dec", "psi", "t_c")


def read(run, keys):
    """The samples of ``keys`` at the rows of a run's posterior, their weights and whether these are those of the
    exact likelihood: from ``card.npz`` if the run has one, else from ``samples.npz`` (at ``exact.npz``'s index where
    there is one). The weights are as stored (``exact.npz``'s, or the sampler's, unnormalised)."""
    run = Path(run)
    if (run / CARD_DATA).exists():
        with np.load(run / CARD_DATA) as z:
            return ({k: np.asarray(z[k], float) for k in keys}, np.asarray(z["weights"], float), bool(z["exact"]))
    with np.load(run / "samples.npz") as z:
        x = {k: np.asarray(z[k], float) for k in keys}
        w = np.asarray(z["weights"], float)
    if (run / "exact.npz").exists():
        with np.load(run / "exact.npz") as e:
            return {k: v[e["index"]] for k, v in x.items()}, np.asarray(e["weights"], float), True
    return x, w, False


def write(run):
    """Write ``card.npz`` for a run reweighted to the exact likelihood, from its ``samples.npz`` and ``exact.npz``;
    returns its path, or None for a run that has not been reweighted (or has no samples)."""
    run = Path(run)
    if not (run / "exact.npz").exists() or not (run / "samples.npz").exists():
        return None
    with np.load(run / "samples.npz") as z:
        keys = [k for k in PARAMETERS if k in z.files]
    x, w, exact = read(run, keys)
    path = run / CARD_DATA
    np.savez_compressed(path, weights=w, exact=np.asarray(exact), **x)
    return path


def has_posterior(run):
    """Whether a run's posterior can be read here (``card.npz`` or ``samples.npz``)."""
    return (Path(run) / CARD_DATA).exists() or (Path(run) / "samples.npz").exists()
