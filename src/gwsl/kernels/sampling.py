"""The density of the samplers and their stages as compiled kernels (``density/``, ``samplers/``), for a
``CompiledLikelihood`` or a ``CompiledPrecessingLikelihood``."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .library import register

CHART_SIZE = 69
MAX_DIMENSIONS = 14


def chart_array(coordinates, box):
    """The chart of the compiled density (``chart.h``): the box of the cube and the prior, as a flat array, for the
    sampling coordinates of a waveform (a ``gwsl.coordinates.SamplingCoordinates``)."""
    from ..prior import BNSPrior, FixedSkyNSBHPrior, NSBHPrior, PrecessingPrior, TidalPrior

    prior = coordinates.prior
    tidal, precessing = isinstance(prior, TidalPrior), isinstance(prior, PrecessingPrior)
    nsbh, bns = isinstance(prior, (NSBHPrior, FixedSkyNSBHPrior)), isinstance(prior, BNSPrior)
    keys = list(coordinates.sampled)
    lo = np.zeros(MAX_DIMENSIONS)
    width = np.ones(MAX_DIMENSIONS)
    lo[: len(keys)] = [box[k][0] for k in keys]
    width[: len(keys)] = [box[k][1] - box[k][0] for k in keys]
    b = prior.bounds
    if tidal:
        log_constant = -prior.log_norm
        t, t_c, basis, vertex = prior.box["t_c"], b.t_c, np.eye(3), np.zeros(3)
        ra, dec, lambda_max = prior.ra, prior.dec, prior.lambda_max
    else:
        log_constant = (-prior.log_norm_M_c - prior.log_norm_q - prior.log_norm_d_L - np.log(2 * np.pi)
                        - np.log(np.pi) - prior.log_norm_t)
        if precessing:          # the magnitudes, phi_12 and phi_jl; the sines of the angles go with the point
            log_constant += -2 * np.log(b.a_max) - 2 * np.log(2 * np.pi)
        else:                   # the sines of the inclination and of the zenith, with their factors of 1 / 2
            log_constant += -2 * np.log(2)
        t, t_c, basis, vertex = prior.box["t_det"], b.t_c, prior.basis, prior.first.vertex
        ra = dec = lambda_max = 0.0
        if nsbh or bns:
            log_constant += -prior.log_norm_lambda
            lambda_max = b.lambda_max
    masses = [*b.m_1, *b.m_2] if nsbh else [0.0, 0.0, 0.0, 0.0]           # their bounds, not read otherwise
    weights = np.zeros(3)
    weights[: len(coordinates.weights)] = list(coordinates.weights.values())
    out = np.concatenate([[float(tidal), float(nsbh), float(bns), float(precessing), len(keys)], lo, width,
                          [np.sum(np.log(width[: len(keys)])), log_constant, b.a_max, coordinates.a_max_2, *b.M_c, b.q_min, *b.d_L, *t, *t_c,
                           lambda_max, *masses], np.asarray(basis).ravel(), [coordinates.gmst, ra, dec], vertex, weights])
    assert len(out) == CHART_SIZE
    return out.astype(np.float32)


def _static(attributes):
    """The attributes of a call as a static argument of a compiled function (sorted pairs, which can be hashed)."""
    return tuple(sorted(attributes.items()))


# The calls of the kernels are compiled once for each target, set of attributes and shapes of the arguments: the chart,
# the tables of the fiducial (and 1 / its scale) and the mirror planes are arguments, so that a new stage or a new
# event of the same shapes reuses the compiled call.
@partial(jax.jit, static_argnames=("target", "attributes"))
def _density_call(u, chart, arrays, target, attributes):
    out = jax.ShapeDtypeStruct((u.shape[0],), jnp.float32)
    return jax.ffi.ffi_call(target, out, vmap_method="sequential")(jnp.asarray(u, jnp.float32), chart, *arrays,
                                                                  **dict(attributes))


@partial(jax.jit, static_argnames=("target", "attributes", "n_dead"))
def _stage_call(key, u, logl, log_x0, chart, extra, arrays, target, attributes, n_dead):
    n_live, d = u.shape
    words = jax.random.key_data(key).astype(jnp.uint32).ravel()[:2]
    shapes = (jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((n_live, d), jnp.float32),
              jax.ShapeDtypeStruct((n_live,), jnp.float32), jax.ShapeDtypeStruct((n_dead, d), jnp.float32),
              jax.ShapeDtypeStruct((n_dead,), jnp.float32))
    it, live_u, live_l, dead_u, dead_l = jax.ffi.ffi_call(target, shapes)(
        u, logl, jnp.reshape(log_x0, (1,)).astype(jnp.float32), words, chart, *extra, *arrays, **dict(attributes))
    return it[0], live_u, live_l, dead_u, dead_l


def density(likelihood, coordinates, box):
    """The density ln(L pi V) on the unit cube of a box of the sampling coordinates, as the samplers use it (see
    ``gwsl.de.nested_run``), computed by the compiled kernel: a function of points (n, d). ``likelihood`` is a
    ``CompiledLikelihood`` or a ``CompiledPrecessingLikelihood``."""
    register()
    chart = jnp.asarray(chart_array(coordinates, box))
    arrays = tuple(likelihood.stage_arrays)
    static = {"target": f"{likelihood.prefix}_density", "attributes": _static(likelihood.stage_attributes)}
    return lambda u: _density_call(u, chart, arrays, **static)


def _make(likelihood, coordinates, box, extra, attributes, n_dead, kind):
    """The stage and the density of a compiled sampler for ``gwsl.de.nested_run``: each the compiled function, its
    arguments after those of the sampler, and its static arguments."""
    register()
    chart = jnp.asarray(chart_array(coordinates, box))
    arrays = tuple(likelihood.stage_arrays)
    run = (_stage_call, (chart, extra, arrays),
           {"target": f"{likelihood.prefix}_{kind}_stage", "n_dead": n_dead,
            "attributes": _static({**likelihood.stage_attributes, **attributes})})
    batched = (_density_call, (chart, arrays),
               {"target": f"{likelihood.prefix}_density", "attributes": _static(likelihood.stage_attributes)})
    return lambda _, __: (run, batched)


def de_nested_sampling(likelihood, coordinates, box, n_live=2048, n_delete=512, n_steps=112, seed=1, dlogz=0.1,
                       max_iter=1000, log=None, **_):
    """The sampler of ``gwsl.de.de_nested_sampling`` (in single precision) with its whole loop compiled for the
    device (``de.h``): one call of the kernel runs the stage, from the initial live points to the stopping rule, and
    returns the dead points. ``likelihood`` is a ``CompiledLikelihood`` or a ``CompiledPrecessingLikelihood``; the
    other arguments are those of ``gwsl.de.de_nested_sampling``."""
    from ..de import nested_run

    attributes = {"n_delete": np.int32(n_delete), "n_steps": np.int32(n_steps), "max_iter": np.int32(max_iter),
                  "dlogz": np.float32(dlogz)}
    make = _make(likelihood, coordinates, box, (), attributes, max_iter * n_delete, "de")
    settings = {"sampler": "differential evolution, compiled", "n_steps": n_steps}
    return nested_run(make, likelihood, coordinates, box, n_live, n_delete, seed, dlogz, max_iter, jnp.float32, False,
                      log, settings)


def latent_nested_sampling(likelihood, coordinates, box, n_live=2048, n_delete=1024, head="M", block="IGGGG",
                           n_blocks=4, adapt=None, n_candidates=8, width=2.0, rscale=1.0, n_modes=4, mode_keys=None,
                           mirrors=True, seed=1, dlogz=0.1, max_iter=1000, log=None, **_):
    """The sampler of ``gwsl.latent.latent_nested_sampling`` (in single precision) with its whole loop compiled
    (``latent.h``): one call of the kernel runs the stage. The arguments are those of
    ``gwsl.latent.latent_nested_sampling``; ``likelihood`` is a ``CompiledLikelihood`` or a
    ``CompiledPrecessingLikelihood``."""
    from ..coordinates import mirror_planes
    from ..de import nested_run

    keys = list(coordinates.sampled)
    mask = sum(1 << i for i, k in enumerate(keys) if mode_keys is None or k in mode_keys)
    planes = np.zeros((0, 4))
    if mirrors and "zenith" in keys:
        planes = mirror_planes(list(coordinates.weights), list(coordinates.weights.values()))
    planes = np.ascontiguousarray(planes, np.float32).reshape(-1, 4)
    a = adapt or {}
    attributes = {"n_delete": np.int32(n_delete), "n_candidates": np.int32(n_candidates), "n_modes": np.int32(n_modes),
                  "n_blocks": np.int32(n_blocks), "max_iter": np.int32(max_iter), "mode_mask": np.int32(mask),
                  "adapt": np.int32(adapt is not None), "width": np.float32(width), "rscale": np.float32(rscale),
                  "dlogz": np.float32(dlogz), "initial_blocks": np.float32(a.get("initial_blocks", n_blocks)),
                  "min_blocks": np.float32(a.get("min_blocks", 1)), "target": np.float32(a.get("target", 1.0)),
                  "smooth": np.float32(a.get("smooth", 0.2)), "factor": np.float32(a.get("factor", 1.25)),
                  "head": head, "block": block}
    make = _make(likelihood, coordinates, box, (jnp.asarray(planes),), attributes, max_iter * n_delete, "latent")
    settings = {"sampler": "latent slice, compiled", "head": head, "block": block, "n_blocks": n_blocks,
                "adapt": adapt, "n_candidates": n_candidates, "width": width, "rscale": rscale, "n_modes": n_modes,
                "mode_keys": mode_keys, "mirrors": bool(len(planes))}
    return nested_run(make, likelihood, coordinates, box, n_live, n_delete, seed, dlogz, max_iter, jnp.float32, False,
                      log, settings)
