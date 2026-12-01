"""Nested sampling with differential-evolution moves, compiled as a single loop.

The nested slice sampler of the first rungs (``gwsl.sampler``) replaces each deleted point by a chain of slice steps,
each of which needs several likelihood calls in sequence, and returns to Python at every iteration. Here, following
NestDE (Pieroni & Schmidt), the sampler works on the unit cube, onto which a box in the sampling coordinates is mapped,
with the prior density and the volume of the box folded into the "likelihood", ln(L pi V), so that the prior on the
cube is uniform. Every iteration deletes the ``n_batch`` points of lowest density, and replaces each by a copy of a
surviving point that takes ``n_steps`` differential-evolution moves: a step along the difference between two other
surviving points, scaled by a random factor, along a random subset of the coordinates, which is kept only if it stays
in the cube and above the density of the last deleted point. All the walkers move at once, so every step is one batched
likelihood call, and the whole run is one ``jax.lax.while_loop``.

The live points start uniform in the part of the cube where the prior is not zero (by rejection), and the run starts at
ln X_0, the logarithm of the fraction of the cube that this part takes up, whose uncertainty enters the error of the
evidence.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from jax.scipy.special import logsumexp

from .sampler import Result


def _sampler(log_density, ndim, n_live, n_batch, n_steps, dtype, cr=0.9, jitter=1e-4, log2_gamma=(-3.0, 1.0),
             p_jump=0.1, dlogz=0.1, max_iter=1000, batch_size=None):
    """The compiled run of the sampler, from an initial live set; see ``de_nested_sampling``."""
    N, K, d = n_live, n_batch, ndim
    H = (N - K) // 2                     # the survivors are split in halves: walkers start in one, donors are the other
    gamma0 = float(2.38 / np.sqrt(2 * max(1.0, cr * d)))
    if batch_size is None:
        vlog_density = jax.vmap(log_density)
    else:                                       # in chunks of batch_size points, to bound the memory of a call
        vlog_density = lambda u: lax.map(log_density, u, batch_size=batch_size)
    n_alive = (N - jnp.arange(K)).astype(dtype)

    def de_moves(key, lstar, start, l_start, donor):
        def move(carry, k):
            x, lx = carry
            ka, kb, kc, kf, kg, kj, ke = random.split(k, 7)
            a = random.randint(ka, (K,), 0, H)
            b = (a + 1 + random.randint(kb, (K,), 0, H - 1)) % H
            mask = (random.uniform(kc, (K, d), dtype) < cr) | (jnp.arange(d) == random.randint(kf, (K, 1), 0, d))
            g = gamma0 * jnp.exp2(random.uniform(kg, (K, 1), dtype, *log2_gamma))
            g = jnp.where(random.uniform(kj, (K, 1), dtype) < p_jump, 1.0, g)
            prop = x + mask * (g * (donor[a] - donor[b]) + jitter * random.normal(ke, (K, d), dtype))
            lp = vlog_density(jnp.clip(prop, 0.0, 1.0))
            ok = jnp.all((prop > 0) & (prop < 1), axis=1) & (lp > lstar)
            return (jnp.where(ok[:, None], prop, x), jnp.where(ok, lp, lx)), None

        (x, lx), _ = lax.scan(move, (start, l_start), random.split(key, n_steps))
        return x, lx

    def body(s):
        key, logx, logz, it, u, logl, dead_u, dead_l = s
        key, k_par, k_start, k_move = random.split(key, 4)
        order = jnp.argsort(logl)
        u, logl = u[order], logl[order]
        lstar = logl[K - 1]
        dlogx = -1.0 / n_alive
        logz = jnp.logaddexp(logz, logsumexp(logl[:K] + logx + jnp.cumsum(dlogx) - dlogx + jnp.log(-jnp.expm1(dlogx))))
        dead_u = lax.dynamic_update_slice(dead_u, u[:K], (it * K, jnp.zeros_like(it)))
        dead_l = lax.dynamic_update_slice(dead_l, logl[:K], (it * K,))
        pool, lpool = u[K:K + 2 * H].reshape(H, 2, d), logl[K:K + 2 * H].reshape(H, 2)
        par = random.randint(k_par, (), 0, 2)
        start = random.randint(k_start, (K,), 0, H)
        x, lx = de_moves(k_move, lstar, pool[start, par], lpool[start, par], pool[:, 1 - par])
        return (key, logx + dlogx.sum(), logz, it + 1, jnp.concatenate([x, u[K:]]), jnp.concatenate([lx, logl[K:]]),
                dead_u, dead_l)

    def cond(s):
        _, logx, logz, it, _, logl, _, _ = s
        live = logsumexp(logl) - jnp.log(N) + logx
        return (it < max_iter) & (jnp.logaddexp(logz, live) - logz > dlogz)

    @jax.jit
    def run(key, u, logl, logx0):
        s = (key, jnp.asarray(logx0, dtype), jnp.array(-jnp.inf, dtype), jnp.zeros((), jnp.int32), u, logl,
             jnp.zeros((max_iter * K, d), dtype), jnp.zeros(max_iter * K, dtype))
        return lax.while_loop(cond, body, s)

    return run, jax.jit(vlog_density)


def de_nested_sampling(log_likelihood, prior, box, n_live=2048, n_delete=512, n_steps=112, seed=1, dlogz=0.1,
                       max_iter=1000, dtype=jnp.float64, double_density=False, batch_size=None, log=print):
    """Run nested sampling with differential-evolution moves for one event.

    Args:
        log_likelihood: the log likelihood as a function of the physical parameters. If it has a method ``with_shift``
            (see ``gwsl.kernels.CompiledLikelihood``), which takes the parameters with the time before the
            linear-free shift and returns the log likelihood and the shift, the shift is taken from it rather than
            computed by the coordinates.
        prior: the prior and sampling coordinates (e.g. a ``gwsl.coordinates.SamplingCoordinates``).
        box: the range of each sampled coordinate, a dictionary of (lower, upper); the unit cube maps onto it. Where
            the box reaches beyond the prior, the prior density is zero, which the start of the run accounts for.
        n_live: the number of live points.
        n_delete: the number of points deleted and replaced at every iteration.
        n_steps: the number of differential-evolution moves of each new point.
        seed: the random seed.
        dlogz: the run stops once the evidence still in the live points would change ln Z by less than this.
        max_iter: the largest number of iterations.
        dtype: the precision of the sampler. In single precision, the run is traced with JAX's 64-bit types switched
            off, as otherwise its integers (indices and random draws) would be 64-bit, and any double-precision constant
            in the functions it calls would promote the loop back to double precision.
        double_density: if True, the density is computed in double precision within a single-precision run (its body
            is traced with 64-bit types switched back on), for a likelihood whose waveform needs double precision.
        batch_size: if given, the density of a batch of points is computed in chunks of this many points, which
            bounds the memory of a call without changing the result.
        log: a function to report progress, or None.

    Returns:
        A ``gwsl.sampler.Result``. The run is compiled ahead of time, and the compilation is not part of the time of
        the sampling, which includes drawing the initial live points.
    """

    def make(log_density, chart):
        return _sampler(log_density, chart.ndim, n_live, n_delete, n_steps, dtype, dlogz=dlogz, max_iter=max_iter,
                        batch_size=batch_size)

    return nested_run(make, log_likelihood, prior, box, n_live, n_delete, seed, dlogz, max_iter, dtype, double_density,
                      log, {"sampler": "differential evolution", "n_steps": n_steps})


class Chart:
    """The map between the unit cube of a sampler and the box of the sampling coordinates."""

    def __init__(self, keys, box):
        self.keys = list(keys)
        self.ndim = len(self.keys)
        self.lo = np.array([box[k][0] for k in self.keys], float)
        self.width = np.array([box[k][1] - box[k][0] for k in self.keys], float)
        self.log_volume = float(np.sum(np.log(self.width)))

    def to_coordinates(self, u):
        x = jnp.asarray(self.lo, u.dtype) + jnp.asarray(self.width, u.dtype) * u
        return dict(zip(self.keys, x, strict=True))

    def to_cube(self, c):
        x = jnp.stack([c[k] for k in self.keys])
        return (x - jnp.asarray(self.lo, x.dtype)) / jnp.asarray(self.width, x.dtype)


def nested_run(make_sampler, log_likelihood, prior, box, n_live, n_delete, seed, dlogz, max_iter, dtype,
               double_density, log, settings):
    """The part of a run that does not depend on the moves of the sampler: the density on the unit cube, the
    compilation, the initial live points, and the result from the dead and live points. ``make_sampler(log_density,
    chart)`` returns the compiled loop of the sampler, a function of (key, live points, their densities, ln X_0) whose
    state ends with the iteration, the live points and their densities, and the dead points and their densities, and
    the batched density; the other arguments are those of ``de_nested_sampling``, and ``settings`` is recorded in
    the result."""
    chart = Chart(prior.sampled, box)
    d, log_volume = chart.ndim, chart.log_volume

    def body(u):
        c = chart.to_coordinates(u)
        if hasattr(log_likelihood, "with_shift"):           # a likelihood that also gives the linear-free shift
            ll, shift = log_likelihood.with_shift(prior.to_physical(c, shift=0.0))
            lp = prior.log_prior(c, shift)
        else:
            lp, ll = prior.log_prior(c), log_likelihood(prior.to_physical(c))
        return jnp.where(jnp.isfinite(lp) & jnp.isfinite(ll), ll + lp + log_volume, -jnp.inf)

    def log_density(u):
        if double_density and dtype == jnp.float32:
            with jax.enable_x64(True):
                return body(u.astype(jnp.float64)).astype(jnp.float32)
        return body(u).astype(u.dtype)

    single = dtype == jnp.float32
    with jax.enable_x64(not single):
        run, density = make_sampler(log_density, chart)
        key_init, key_run = random.split(random.key(seed))
        t0 = time.perf_counter()
        u = jnp.zeros((4 * n_live, d), dtype)
        density = density.lower(u).compile()
        run = run.lower(key_run, u[:n_live], jnp.zeros(n_live, dtype), jnp.zeros((), dtype)).compile()
        time_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    with jax.enable_x64(not single):
        us, ls, n_drawn, key = [], [], 0, key_init
        while sum(len(x) for x in us) < n_live:
            key, k = random.split(key)
            u = random.uniform(k, (4 * n_live, d), dtype)
            logl = np.asarray(density(u))
            ok = np.isfinite(logl)
            n_drawn += len(ok)
            us.append(np.asarray(u)[ok])
            ls.append(logl[ok])
        n_ok = sum(len(x) for x in us)
        fraction = n_ok / n_drawn
        log_x0, log_x0_error = float(np.log(fraction)), float(np.sqrt((1 - fraction) / n_ok))
        state = jax.block_until_ready(run(key_run, jnp.asarray(np.concatenate(us)[:n_live], dtype),
                                          jnp.asarray(np.concatenate(ls)[:n_live], dtype),
                                          jnp.asarray(log_x0, dtype)))
    time_sampling = time.perf_counter() - t0

    it, u, logl, dead_u, dead_l = state[-5:]
    it = int(it)
    if it >= max_iter:
        raise RuntimeError(f"the sampler reached its largest number of iterations, {max_iter}")
    order = np.argsort(np.asarray(logl, float))
    U = np.concatenate([np.asarray(dead_u[:it * n_delete], float), np.asarray(u, float)[order]])
    L = np.concatenate([np.asarray(dead_l[:it * n_delete], float), np.asarray(logl, float)[order]])
    n = np.concatenate([np.tile(n_live - np.arange(n_delete), it), n_live - np.arange(n_live)]).astype(float)
    shrink = -1.0 / n
    log_w = L + np.cumsum(shrink) - shrink + np.log(-np.expm1(shrink)) + log_x0
    log_z = float(np.logaddexp.reduce(log_w))
    rng = np.random.default_rng(seed + 1)
    t = np.log(rng.random((200, len(n)))) / n                       # the shrinkage of each deletion, t ~ Beta(n, 1)
    sims = np.logaddexp.reduce(L + np.cumsum(t, 1) - t + np.log(-np.expm1(t)), axis=1) + log_x0
    weights = np.exp(log_w - log_z)
    if log is not None:
        log(f"{it} iterations, ln Z {log_z:.2f}, {time_sampling:.1f} s")

    coordinates = jax.vmap(chart.to_coordinates)(jnp.asarray(U, jnp.float64))
    physical = jax.jit(jax.vmap(prior.to_physical))(coordinates)
    log_prior = np.asarray(jax.jit(jax.vmap(prior.log_prior))(coordinates))
    samples = {k: np.asarray(v) for k, v in coordinates.items()}
    samples.update({k: np.asarray(v) for k, v in physical.items() if k not in samples})
    settings = {**settings, "n_live": n_live, "n_delete": n_delete, "seed": seed, "dlogz": dlogz, "log_x0": log_x0,
                "precision": "single" if single else "double"}
    return Result(samples, weights / weights.sum(), log_z, float(np.hypot(sims.std(), log_x0_error)), it,
                  time_sampling, time_compile, settings, L - log_prior - log_volume, log_prior)
