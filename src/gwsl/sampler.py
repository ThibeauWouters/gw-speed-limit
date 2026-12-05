"""Nested sampling of the posterior and the evidence.

We use the nested slice sampler of BlackJAX (Yallup, Kroupa & Handley 2026). A set of live points is drawn from the
prior, and at every iteration the points with the lowest likelihood are deleted and replaced by new points drawn from
the prior above that likelihood, using hit-and-run slice sampling started from the surviving live points. The deleted
points, weighted by the prior volume they represent, give both the posterior and the evidence.
"""
import time
from dataclasses import dataclass, field
from functools import partial

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from blackjax.ns.utils import finalise, log_weights
from jax.scipy.special import logsumexp


@dataclass
class Result:
    """The output of a nested sampling run.

    Attributes:
        samples: the dead points, in the sampled coordinates and in the physical parameters (one array per parameter).
        weights: the posterior weight of each dead point.
        log_evidence: the log evidence relative to the noise-only hypothesis, i.e. the log Bayes factor.
        log_evidence_error: its standard deviation over the uncertainty in the prior volumes.
        n_iterations: the number of nested sampling iterations.
        time_sampling: the time spent sampling [s], excluding compilation.
        time_compile: the time spent compiling the sampler [s].
        settings: the sampler settings.
        log_likelihood: the log likelihood of each dead point.
        log_prior: the log prior density of each dead point, in the sampled coordinates.
    """

    samples: dict
    weights: np.ndarray
    log_evidence: float
    log_evidence_error: float
    n_iterations: int
    time_sampling: float
    time_compile: float
    settings: dict = field(default_factory=dict)
    log_likelihood: np.ndarray = None
    log_prior: np.ndarray = None

    @property
    def ess(self):
        """The effective sample size of the weighted posterior."""
        return 1 / np.sum(self.weights ** 2)


class IterationLimit(RuntimeError):
    """A run that reached its largest number of iterations before its stopping rule, with what it took.

    Attributes:
        n_iterations: the iterations run.
        time_sampling: the time they took [s], excluding compilation, as in ``Result``.
        time_compile: the time spent compiling the sampler [s].
        times: the time from the start of the sampling to the end of each iteration [s], for a sampler that returns to
            Python at every iteration (``nested_sampling``), or None.
    """

    def __init__(self, n_iterations, time_sampling, time_compile, times=None):
        super().__init__(f"the sampler reached its largest number of iterations, {n_iterations}")
        self.n_iterations, self.time_sampling, self.time_compile, self.times = n_iterations, time_sampling, time_compile, times


def _wrap(x, direction, t, periodic):
    """One step along a slice direction, wrapping the periodic coordinates (e.g. the polarisation angle)."""
    y = {k: x[k] + t * direction[k] for k in x}
    for k, period in periodic.items():
        y[k] = jnp.mod(y[k], period)
    return y, True


def nested_sampling(log_likelihood, prior, n_live=2000, n_delete=200, n_inner_per_dim=10, seed=1, stop=-3.0, log=print,
                    max_iter=None):
    """Run nested sampling for one event.

    Args:
        log_likelihood: the log likelihood as a function of the physical parameters (see ``gwsl.likelihood``).
        prior: the prior and sampling coordinates (a ``gwsl.prior.Prior`` or ``gwsl.prior.TidalPrior``).
        n_live: the number of live points.
        n_delete: the number of live points deleted and replaced at every iteration.
        n_inner_per_dim: the number of slice steps per new point, per sampled dimension.
        seed: the random seed, which fixes the initial live points and every later step.
        stop: the run stops once the evidence still in the live points is below exp(stop) times the evidence
            accumulated in the dead points.
        log: a function to report progress, or None.
        max_iter: if given, the run stops after this many iterations, raising ``IterationLimit`` if its stopping rule
            has not been met by then (to time the first iterations of a run, see ``gwsl.estimate``).

    Returns:
        A ``Result``.
    """
    algorithm = blackjax.nss(logprior_fn=prior.log_prior, loglikelihood_fn=lambda c: log_likelihood(prior.to_physical(c)),
                             stepper_fn=partial(_wrap, periodic=prior.periodic), num_delete=n_delete,
                             num_inner_steps=n_inner_per_dim * len(prior.sampled))
    live = prior.sample(np.random.default_rng(seed), n_live)
    state = algorithm.init({k: jnp.asarray(v) for k, v in live.items()})
    step = jax.jit(algorithm.step)
    key = jax.random.key(seed)

    t0 = time.perf_counter()
    jax.block_until_ready(step(key, state))                     # compile, and discard the result
    time_compile = time.perf_counter() - t0

    dead, n_iterations, times, t0 = [], 0, [], time.perf_counter()
    while float(state.integrator.logZ_live - state.integrator.logZ) > stop:     # waits for the last iteration
        if n_iterations > 0:
            times.append(time.perf_counter() - t0)
        if n_iterations == max_iter:
            raise IterationLimit(n_iterations, times[-1], time_compile, times)
        key, subkey = jax.random.split(key)
        state, info = step(subkey, state)
        dead.append(info)
        n_iterations += 1
        if log is not None and n_iterations % 50 == 0:
            log(f"iteration {n_iterations}: ln Z {float(state.integrator.logZ):.2f}, {time.perf_counter() - t0:.0f} s")
    jax.block_until_ready(state)
    time_sampling = time.perf_counter() - t0

    final = finalise(state, dead)
    log_w = log_weights(jax.random.key(seed + 1), final, shape=200)
    log_z = np.asarray(logsumexp(log_w, axis=0))
    mean_log_w = np.asarray(log_w.mean(axis=1))
    weights = np.exp(mean_log_w - logsumexp(mean_log_w))
    samples = {k: np.asarray(v) for k, v in final.particles.position.items()}
    physical = jax.jit(jax.vmap(prior.to_physical))(final.particles.position)
    samples.update({k: np.asarray(v) for k, v in physical.items() if k not in samples})
    settings = {"n_live": n_live, "n_delete": n_delete, "n_inner_per_dim": n_inner_per_dim, "seed": seed, "stop": stop}
    particles = final.particles
    return Result(samples, np.asarray(weights), float(log_z.mean()), float(log_z.std()), n_iterations, time_sampling,
                  time_compile, settings, np.asarray(particles.loglikelihood), np.asarray(particles.logdensity))
