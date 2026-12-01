"""Nested sampling with latent slice, ellipsoid and mirror moves, compiled as a single loop.

The sampler of ``gwsl.de`` replaces each deleted point by a copy of a survivor that takes a long chain of
differential-evolution moves, one likelihood call each. Here the new points move with fewer and larger moves, each
of which proposes several candidates at once, so that a likelihood call evaluates many points of each walker:

- an independence move draws candidates uniformly from ellipsoids fitted to the survivors (one for each of a few
  modes, found by k-means), and moves the walker by Metropolis for that proposal within the likelihood constraint;
- a latent slice move (generalised latent slice sampling) places a ball of random size, in the metric of the
  survivors, such that the walker is at a uniform place in it, and shrinks it towards the walker: the candidates are
  the points of the shrinkage, in turn, as if each before it had been rejected, and the walker takes the first one
  above the constraint;
- a mirror move proposes the image of the walker across a plane of the detector network
  (``gwsl.coordinates.mirror_planes``), between the modes of the sky that the other moves do not cross.

An iteration deletes the ``n_batch`` points of lowest density, and moves a copy of a random survivor for each through
a schedule of moves: by default a mirror move, then four blocks of one independence move and four latent slice moves,
or, with ``adapt``, between one and four blocks, as many as the new points need to move about as far as the distance
between neighbouring live points. The survivors are split at random into two halves in each iteration, and a walker that starts in one half
uses the ellipsoids fitted to the other, so that its proposals do not depend on its own position. As in ``gwsl.de``,
the sampler works on the unit cube with the density ln(L pi V), and the whole run is one ``jax.lax.while_loop``.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import gammainc, logsumexp, ndtri

from .de import nested_run

HEAD, BLOCK, N_BLOCKS = "M", "IGGGG", 4   # the moves of a new point: M mirror, I independence, G latent slice
N_CANDIDATES = 8
N_MODES = 4
K_MEANS_ROUNDS = 8


def cube_to_ball(u):
    """Map points uniform in the unit cube (..., d) to points uniform in the unit ball: normal quantiles, with the
    radius mapped through the chi distribution."""
    d = u.shape[-1]
    eps = jnp.finfo(u.dtype).eps
    z = ndtri(jnp.clip(u, eps, 1 - eps))
    rho = jnp.sqrt(jnp.sum(z * z, axis=-1, keepdims=True))
    return z * gammainc(d / 2, 0.5 * rho * rho) ** (1 / d) / jnp.maximum(rho, eps)


def _fit(x, w, jitter):
    """The mean and Cholesky factor of the covariance of the points x (n, d) with weights w (n,) of 0 or 1, and
    whether there are enough points for it (more than d + 1) and it is positive definite."""
    n, d = jnp.sum(w), x.shape[1]
    mean = w @ x / jnp.maximum(n, 1)
    y = (x - mean) * w[:, None]
    cov = y.T @ y / jnp.maximum(n - 1, 1)
    cov = cov + jitter * jnp.max(jnp.diag(cov)) * jnp.eye(d, dtype=x.dtype)
    chol = jnp.linalg.cholesky(cov)
    ok = (n > d + 1) & jnp.all(jnp.isfinite(chol))
    return mean, jnp.where(ok, chol, jnp.eye(d, dtype=x.dtype)), ok


def _modes(key, x, w, n_modes, mask, jitter):
    """The ellipsoids of the modes of the points x (n, d) with weights w: k-means in the coordinates of ``mask`` from
    n_modes of the points at random, then the mean and Cholesky factor of each mode with more than 2 d points, and the
    share of each mode, that of its volume."""
    d = x.shape[1]
    y = x * mask
    centres = y[random.choice(key, x.shape[0], (n_modes,), p=w / jnp.sum(w))]

    def round_(centres, _):
        label = jnp.argmin(jnp.sum((y[:, None, :] - centres[None]) ** 2, axis=-1), axis=1)
        member = (label[:, None] == jnp.arange(n_modes)) * w[:, None]
        count = jnp.sum(member, axis=0)
        new = member.T @ y / jnp.maximum(count, 1)[:, None]
        return jnp.where(count[:, None] > 0, new, centres), None

    centres, _ = lax.scan(round_, centres, None, length=K_MEANS_ROUNDS)
    label = jnp.argmin(jnp.sum((y[:, None, :] - centres[None]) ** 2, axis=-1), axis=1)
    member = (label[:, None] == jnp.arange(n_modes)).T * w[None, :]                   # (modes, n)
    mean, chol, ok = jax.vmap(lambda m: _fit(x, m, jitter))(member)
    ok = ok & (jnp.sum(member, axis=1) > 2 * d)
    log_volume = jnp.where(ok, jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)), axis=1), -jnp.inf)
    share = jnp.exp(log_volume - logsumexp(log_volume))
    return mean, chol, ok, jnp.cumsum(share)


def _inside(points, mean, chol, ok, radius):
    """The number of the ellipsoids (mean, chol, ok: (modes, ...)) of radius ``radius`` that hold each of points
    (..., d)."""
    def one(m, c, o):
        y = solve_triangular(c, (points - m).reshape(-1, points.shape[-1]).T, lower=True)
        return o & (jnp.sum(y * y, axis=0) <= radius ** 2)

    return jnp.sum(jax.vmap(one)(mean, chol, ok), axis=0).reshape(points.shape[:-1])


def _sampler(log_density, chart, n_live, n_batch, dtype, head, block, n_blocks, adapt, n_candidates, width, rscale,
             n_modes, mode_mask, mirror, dlogz, max_iter, batch_size):
    """The compiled run of the sampler, from an initial live set; see ``latent_nested_sampling``."""
    N, K, S, d = n_live, n_batch, n_candidates, chart.ndim
    M = N - K
    radius = rscale * np.sqrt(d + 2.0)
    jitter = 1e-6 if dtype == jnp.float32 else 1e-12
    mask = jnp.asarray(mode_mask, dtype)
    if batch_size is None:
        vlog_density = jax.vmap(log_density)
    else:
        vlog_density = lambda u: lax.map(log_density, u, batch_size=batch_size)
    n_alive = (N - jnp.arange(K)).astype(dtype)

    def density(c, valid):
        """The density of candidates (K, S, d), -inf where they are not valid or outside the cube."""
        valid = valid & jnp.all((c > 0) & (c < 1), axis=-1)
        lp = vlog_density(jnp.clip(c, 0.0, 1.0).reshape(-1, d)).reshape(c.shape[:-1])
        return jnp.where(valid, lp, -jnp.inf)

    def independence(key, x, lx, lstar, other, fits):
        _, _, _, mode_mean, mode_chol, mode_ok, mode_cdf = fits
        kz, kr, km, ka = random.split(key, 4)
        z = random.normal(kz, (K, S, d), dtype)
        r = radius * random.uniform(kr, (K, S, 1), dtype) ** (1 / d) / jnp.sqrt(jnp.sum(z * z, -1, keepdims=True))
        mode = jnp.sum(random.uniform(km, (K, S, 1), dtype) >= mode_cdf[other][:, None, :], axis=-1)
        mode = jnp.minimum(mode, n_modes - 1)
        c = mode_mean[other[:, None], mode] + r * jnp.einsum("ksab,ksb->ksa", mode_chol[other[:, None], mode], z)
        lc = density(c, mode_ok[other[:, None], mode])
        inside = jax.vmap(lambda h, p: _inside(p, mode_mean[h], mode_chol[h], mode_ok[h], radius))
        n_c = inside(other, c)
        current = inside(other, x[:, None, :])[:, 0]
        u = random.uniform(ka, (K, S), dtype)
        for j in range(S):           # Metropolis in turn, for a proposal whose density is that of n ellipsoids
            take = (current > 0) & (lc[:, j] > lstar) & ((n_c[:, j] <= current) | (u[:, j] * n_c[:, j] < current))
            x, lx = jnp.where(take[:, None], c[:, j], x), jnp.where(take, lc[:, j], lx)
            current = jnp.where(take, n_c[:, j], current)
        return x, lx

    def latent_slice(key, x, lx, lstar, other, fits):
        _, chol, ok = fits[:3]
        kz, ka, kc = random.split(key, 3)
        z = random.normal(kz, (K, d + 2), dtype)
        size = width * jnp.sqrt(jnp.sum(z * z, -1, keepdims=True))            # sqrt(chi^2_{d+2}) times the width
        anchor = random.uniform(ka, (K, d), dtype)
        offset = size * cube_to_ball(anchor)
        draws = random.uniform(kc, (S, K, d), dtype)
        lo, hi, cubes = jnp.zeros((K, d), dtype), jnp.ones((K, d), dtype), []
        for j in range(S):           # the shrinkage towards the walker, as if every candidate before were rejected
            cube = lo + draws[j] * (hi - lo)
            cubes.append(cube)
            lo, hi = jnp.where(cube < anchor, cube, lo), jnp.where(cube < anchor, hi, cube)
        v = size[:, None, :] * cube_to_ball(jnp.stack(cubes, axis=1)) - offset[:, None, :]
        c = x[:, None, :] + jnp.einsum("kab,ksb->ksa", chol[other], v)
        lc = density(c, jnp.broadcast_to(ok[other][:, None], (K, S)))
        above = lc > lstar
        first = jnp.argmax(above, axis=1)
        take = jnp.any(above, axis=1)
        pick = jnp.take_along_axis(c, first[:, None, None], axis=1)[:, 0]
        return jnp.where(take[:, None], pick, x), jnp.where(take, jnp.take_along_axis(lc, first[:, None], 1)[:, 0], lx)

    def mirror_move(key, x, lx, lstar, other, fits):
        moves, reflect = mirror
        kj, ku, ka = random.split(key, 3)
        j = random.randint(kj, (K,), 0, len(moves))
        c, log_jacobian = jax.vmap(reflect)(x, jnp.asarray(moves, dtype)[j], random.uniform(ku, (K,), dtype))
        valid = jnp.log(random.uniform(ka, (K,), dtype)) < log_jacobian
        lc = density(c[:, None, :], valid[:, None])[:, 0]
        take = lc > lstar
        return jnp.where(take[:, None], c, x), jnp.where(take, lc, lx)

    moves = {"I": independence, "G": latent_slice, "M": mirror_move}
    if mirror is None or len(mirror[0]) == 0:
        head, block = head.replace("M", ""), block.replace("M", "")

    def run_moves(kinds, key, x, lx, lstar, other, fits):
        for kind, k in zip(kinds, random.split(key, max(len(kinds), 1)), strict=False):
            x, lx = moves[kind](k, x, lx, lstar, other, fits)
        return x, lx

    def relative_jump(start, x, u, fits):
        """The median over the walkers of their jump in the metric of the survivors, over the geometric mean of the
        distance of each live point to its nearest neighbour in that metric."""
        _, chol, ok = fits[:3]
        L = jnp.where(ok[0], chol[0], chol[1])
        white = lambda y: solve_triangular(L, y.T, lower=True).T
        jump = jnp.sqrt(jnp.sum(white(x - start) ** 2, axis=1))
        w = white(u)
        r2 = jnp.sum(w * w, 1)[:, None] + jnp.sum(w * w, 1)[None, :] - 2 * w @ w.T
        r2 = jnp.where(jnp.eye(N, dtype=bool) | (r2 <= 0), jnp.inf, r2)
        log_nn = jnp.mean(0.5 * jnp.log(jnp.min(r2, axis=1)))
        return jnp.median(jump) / jnp.exp(log_nn)

    def body(s):
        with jax.default_matmul_precision("highest"):        # not TF32: the fits and proposals in full precision
            return _body(s)

    def _body(s):
        key, logx, logz, budget, smooth, blocks, it, u, logl, dead_u, dead_l = s
        key, k_half, k_start, k_modes, k_head, k_blocks = random.split(key, 6)
        order = jnp.argsort(logl)
        u, logl = u[order], logl[order]
        lstar = logl[K - 1]
        dlogx = -1.0 / n_alive
        logz = jnp.logaddexp(logz, logsumexp(logl[:K] + logx + jnp.cumsum(dlogx) - dlogx + jnp.log(-jnp.expm1(dlogx))))
        dead_u = lax.dynamic_update_slice(dead_u, u[:K], (it * K, jnp.zeros_like(it)))
        dead_l = lax.dynamic_update_slice(dead_l, logl[:K], (it * K,))
        survivors, l_survivors = u[K:], logl[K:]
        half = random.bernoulli(k_half, 0.5, (M,)).astype(jnp.int32)
        weights = jnp.stack([half == 0, half == 1]).astype(dtype)
        mean, chol, ok = jax.vmap(lambda w: _fit(survivors, w, jitter))(weights)
        mode_fits = jax.vmap(lambda k, w: _modes(k, survivors, w, n_modes, mask, jitter))(random.split(k_modes), weights)
        fits = (mean, chol, ok, *mode_fits)
        start = random.randint(k_start, (K,), 0, M)
        x, lx, other = survivors[start], l_survivors[start], 1 - half[start]
        x, lx = run_moves(head, k_head, x, lx, lstar, other, fits)
        n = jnp.clip(jnp.ceil(budget - 1e-6), adapt["min_blocks"], n_blocks).astype(jnp.int32) if adapt else n_blocks
        for b, k in enumerate(random.split(k_blocks, n_blocks)):
            if adapt and b > 0:
                x, lx = lax.cond(b < n, lambda y, k=k: run_moves(block, k, *y, lstar, other, fits), lambda y: y, (x, lx))
            else:
                x, lx = run_moves(block, k, x, lx, lstar, other, fits)
        blocks = blocks.at[jnp.minimum(it, max_iter - 1)].set(n)
        if adapt:
            ratio = jnp.log(jnp.maximum(relative_jump(survivors[start], x, u, fits), 1e-6) / adapt["target"])
            smooth = jnp.where(jnp.isnan(smooth), ratio, (1 - adapt["smooth"]) * smooth + adapt["smooth"] * ratio)
            budget = jnp.where(smooth > 0, budget / adapt["factor"], budget * adapt["factor"])
            budget = jnp.clip(budget, adapt["min_blocks"], n_blocks)
        return (key, logx + dlogx.sum(), logz, budget, smooth, blocks, it + 1, jnp.concatenate([x, survivors]),
                jnp.concatenate([lx, l_survivors]), dead_u, dead_l)

    def cond(s):
        _, logx, logz, _, _, _, it, _, logl, _, _ = s
        live = logsumexp(logl) - jnp.log(N) + logx
        return (it < max_iter) & (jnp.logaddexp(logz, live) - logz > dlogz)

    @jax.jit
    def run(key, u, logl, logx0):
        budget = jnp.asarray(adapt["initial_blocks"] if adapt else n_blocks, dtype)
        s = (key, jnp.asarray(logx0, dtype), jnp.array(-jnp.inf, dtype), budget, jnp.array(jnp.nan, dtype),
             jnp.zeros(max_iter, jnp.int32), jnp.zeros((), jnp.int32), u, logl, jnp.zeros((max_iter * K, d), dtype),
             jnp.zeros(max_iter * K, dtype))
        return lax.while_loop(cond, body, s)

    return run, jax.jit(vlog_density)


def latent_nested_sampling(log_likelihood, prior, box, n_live=2048, n_delete=1024, head=HEAD, block=BLOCK,
                           n_blocks=N_BLOCKS, adapt=None, n_candidates=N_CANDIDATES, width=2.0, rscale=1.0,
                           n_modes=N_MODES, mode_keys=None, mirrors=True, seed=1, dlogz=0.1, max_iter=1000,
                           dtype=jnp.float64, double_density=False, batch_size=None, log=print):
    """Run nested sampling with latent slice, ellipsoid and mirror moves for one event.

    Args:
        log_likelihood, prior, box: as for ``gwsl.de.de_nested_sampling``.
        n_live: the number of live points.
        n_delete: the number of points deleted and replaced at every iteration.
        head, block, n_blocks: the moves of each new point in an iteration, in order ("M" mirror, "I" independence,
            "G" latent slice): those of ``head``, then ``n_blocks`` times those of ``block``.
        adapt: if given, the number of blocks of each iteration adapts to how far the new points move, as a
            dictionary of ``initial_blocks``, ``min_blocks``, ``target``, ``smooth`` and ``factor``: after each
            iteration, the median jump of the new points (in the metric of the survivors) over the geometric mean of
            the distance of each live point to its nearest neighbour is compared with ``target``; with the logarithm
            of that ratio smoothed over iterations with weight ``smooth``, the budget of blocks is divided by
            ``factor`` where the points move further than the target and multiplied by it otherwise, between
            ``min_blocks`` and ``n_blocks``, and the next iteration runs the budget rounded up.
        n_candidates: the candidates of an independence or latent slice move.
        width: the size of the region of a latent slice move, in units of sqrt(d + 2) standard deviations of the
            survivors.
        rscale: the radius of the ellipsoids, in units of sqrt(d + 2) standard deviations of their points.
        n_modes: the modes of the survivors (each with its ellipsoid) for the independence move.
        mode_keys: the coordinates in which the modes are found by k-means, by default all of them.
        mirrors: whether to use the mirror moves of the detector network (where the sky is sampled).
        seed, dlogz, max_iter, dtype, double_density, batch_size, log: as for ``gwsl.de.de_nested_sampling``.

    Returns:
        A ``gwsl.sampler.Result``.
    """
    from .coordinates import mirror_planes

    keys = list(prior.sampled)
    mode_mask = [1.0 if mode_keys is None or k in mode_keys else 0.0 for k in keys]
    mirror = None
    if mirrors and "zenith" in keys:
        moves = mirror_planes(list(prior.weights), list(prior.weights.values()))

    def make(log_density, chart):
        nonlocal mirror
        if mirrors and "zenith" in keys:
            def reflect(u, move, w):
                c, log_jacobian = prior.mirror(chart.to_coordinates(u), move, w)
                return chart.to_cube(c), log_jacobian

            mirror = (moves, reflect)
        return _sampler(log_density, chart, n_live, n_delete, dtype, head, block, n_blocks, adapt, n_candidates, width,
                        rscale, n_modes, mode_mask, mirror, dlogz, max_iter, batch_size)

    settings = {"sampler": "latent slice", "head": head, "block": block, "n_blocks": n_blocks, "adapt": adapt,
                "n_candidates": n_candidates, "width": width, "rscale": rscale, "n_modes": n_modes,
                "mode_keys": mode_keys, "mirrors": mirrors}
    return nested_run(make, log_likelihood, prior, box, n_live, n_delete, seed, dlogz, max_iter, dtype, double_density,
                      log, settings)
