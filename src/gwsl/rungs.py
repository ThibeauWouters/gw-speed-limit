"""The rungs of the ladder for IMRPhenomD.

Each rung is a function of the event, its exact likelihood and prior (from ``gwsl.run.setup``) and the settings of
the sampler, which returns the ``gwsl.sampler.Result`` and a record of anything the rung adds (e.g. the search and the
refits of the fiducial, and their times). A rung fixes the algorithm; later rungs will choose the implementation of
that algorithm according to the device.

    rung1   the likelihood on every frequency, and the nested slice sampler
    rung2   the fiducial found from the data, and relative binning around it: a search gives the first fiducial, and
            the fiducial is refitted between stages of sampling

The first rung is run for IMRPhenomD and IMRPhenomXPHM. For a binary neutron star, the likelihood on every frequency of
a 128 s segment is too slow to sample, and the ladder of IMRPhenomD_NRTidalv2 starts at the second rung. Nor is it run
for IMRPhenomXPHM-SpinTaylor, whose likelihood is dominated by the integration of the spins.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from .data import frequency_domain
from .detectors import detector, response, sidereal_time
from .relbin import binned_likelihood
from .sampler import nested_sampling
from .search import matched_filter, template_bank
from .waveforms import INTRINSIC

# The settings of the sampler in the first rung that differ from those of ``gwsl.sampler.nested_sampling``
RUNG1 = {"IMRPhenomXPHM": {"n_live": 1000, "n_delete": 100}}
N_REFIT = 64           # the points of largest binned likelihood whose exact likelihood picks the next fiducial
# The settings of the second rung for each waveform:
#   n_stages   rounds of sampling; the fiducial is refitted after each but the last
#   sampler    settings of the sampler that differ from those of ``gwsl.sampler.nested_sampling``
#   bank       the template bank of the search (see ``gwsl.search.template_bank``), and the filter (``f_max``: the
#              highest frequency; ``batch``: the number of templates filtered at once)
#   fiducial   the parameters of the first fiducial that the search does not give
#   relbin     the bins of relative binning (see ``gwsl.relbin.bin_edges``)
#   refit      the number of points whose exact likelihood is computed at once (all of them if None)
SETTINGS = {
    "IMRPhenomD": {"n_stages": 3, "sampler": {}, "bank": {}, "filter": {}, "fiducial": {}, "relbin": {},
                   "refit": None},
    "IMRPhenomD_NRTidalv2": {"n_stages": 2, "sampler": {"n_live": 1000, "n_delete": 100},
                             "bank": {"step": 1e-4, "q": (0.9,), "chi": (0.0,)}, "filter": {"f_max": 1024.0, "batch": 32},
                             "fiducial": {"lambda_1": 300.0, "lambda_2": 300.0}, "relbin": {"epsilon": 0.3, "df_max": 4.0},
                             "refit": 8},
}
EXTRINSIC = ["d_L", "iota", "ra", "dec", "psi", "t_c"]
DESCRIPTIONS = {
    "rung1": "the likelihood on every frequency, marginalised over the phase, in double precision, and the nested "
             "slice sampler",
    "rung2": "the fiducial found from the data (a matched-filter search, then refits between stages of sampling) "
             "and the likelihood with relative binning around it",
}


def rung1(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, **settings):
    """The first rung: nested sampling with the exact likelihood."""
    result = nested_sampling(log_likelihood, prior, seed=seed, log=log, **{**RUNG1.get(waveform, {}), **settings})
    return result, {"time_total": result.time_sampling}


def rung2(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT, **settings):
    """The second rung: the search, then stages of nested sampling with relative binning, with the fiducial refitted
    after each stage but the last. The posterior and evidence are those of the last stage. The number of stages, the
    bank of the search, the bins and the settings of the sampler depend on the waveform (see ``SETTINGS``).

    The search, the fiducial of each stage (building its summary data, and refitting the fiducial for the next stage)
    and the stages are timed separately, excluding compilation, and their sum is the total time of the analysis. Each
    stage uses the seed ``seed + 1000 * stage``.
    """
    w = SETTINGS[waveform]
    n_stages, settings = w["n_stages"], {**w["sampler"], **settings}
    s = event.settings
    fd = frequency_domain(event)
    t_trigger = s["trigger_time"] - fd.t_start
    gmst = sidereal_time(s["trigger_time"])
    dets = {name: detector(name) for name in event.detectors}
    bank = template_bank(prior.bounds.M_c, prior.bounds.q_min, **w["bank"])
    search = matched_filter(fd, event.detectors, t_trigger, s["f_ref"], **w["filter"])
    if w["refit"] is None:
        exact = jax.jit(jax.vmap(log_likelihood))
    else:
        exact = jax.jit(lambda p: jax.lax.map(log_likelihood, p, batch_size=w["refit"]))
    binned = lambda fiducial, t_detectors: binned_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"], fiducial,
                                                             t_detectors, waveform=waveform, **w["relbin"])
    keys = INTRINSIC[waveform] + EXTRINSIC

    t0 = time.perf_counter()
    jax.block_until_ready(search(*bank))                                     # compile
    guess = {"M_c": float(bank[0][0]), "q": float(bank[1][0]), "chi_1": 0.0, "chi_2": 0.0, **w["fiducial"]}
    binned(guess, dict.fromkeys(event.detectors, t_trigger))
    response(dets[event.detectors[0]], 1.0, 0.0, 0.0, gmst)
    points = {k: jnp.asarray(v) for k, v in prior.sample(np.random.default_rng(0), n_refit).items()}
    jax.block_until_ready(exact({k: v for k, v in jax.vmap(prior.to_physical)(points).items() if k in keys}))
    time_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    rho2, arrival = (np.asarray(x) for x in search(*bank))
    j = int(np.argmax(rho2.sum(axis=1)))
    fiducial = {"M_c": float(bank[0][j]), "q": float(bank[1][j]), "chi_1": float(bank[2][j]),
                "chi_2": float(bank[2][j]), **w["fiducial"]}
    t_detectors = {det: float(arrival[j, i]) for i, det in enumerate(event.detectors)}
    time_search = time.perf_counter() - t0
    trigger = {**fiducial, "snr": float(np.sqrt(rho2[j].sum())), "n_templates": len(bank[0]),
               "t_detectors": {det: t - t_trigger for det, t in t_detectors.items()}}
    if log is not None:
        log(f"search: {len(bank[0])} templates in {time_search:.2f} s, M_c {fiducial['M_c']:.4f}, q {fiducial['q']}, "
            f"chi {fiducial['chi_1']}, network SNR {trigger['snr']:.1f}")

    stages, times_fiducial = [], []
    for stage in range(n_stages):
        t0 = time.perf_counter()
        likelihood = binned(fiducial, t_detectors)
        times_fiducial.append(time.perf_counter() - t0)
        result = nested_sampling(likelihood, prior, seed=seed + 1000 * stage, log=log, **settings)
        time_compile += result.time_compile
        record = {"n_iterations": result.n_iterations, "log_evidence": result.log_evidence,
                  "time_sampling": result.time_sampling, "fiducial": dict(fiducial),
                  "t_detectors": {det: t - t_trigger for det, t in t_detectors.items()}}
        if stage < n_stages - 1:
            t0 = time.perf_counter()
            top = np.argsort(result.log_likelihood)[-n_refit:]
            candidates = {k: jnp.asarray(result.samples[k][top]) for k in keys}
            values = np.asarray(exact(candidates))
            best = int(np.argmax(values))
            p = {k: float(v[best]) for k, v in candidates.items()}
            fiducial = {k: p[k] for k in INTRINSIC[waveform]}
            t_detectors = {det: t_trigger + p["t_c"] + float(response(d, p["ra"], p["dec"], p["psi"], gmst)[2])
                           for det, d in dets.items()}
            times_fiducial[-1] += time.perf_counter() - t0
            record["refit_log_likelihood"] = float(values[best])
        stages.append(record)
        if log is not None:
            log(f"stage {stage}: {result.n_iterations} iterations in {result.time_sampling:.1f} s, "
                f"ln Z {result.log_evidence:.2f}")

    result.settings = {**result.settings, "seed": seed, "n_stages": n_stages, "n_refit": n_refit}
    result.time_compile = time_compile
    time_stages = sum(st["time_sampling"] for st in stages)
    result.time_sampling = time_stages
    extra = {"time_total": time_search + sum(times_fiducial) + time_stages, "time_search": time_search,
             "time_fiducial": times_fiducial, "trigger": trigger, "stages": stages, "n_bins": likelihood.n_bins}
    return result, extra


RUNGS = {"rung1": rung1, "rung2": rung2}
TOP = "rung2"
