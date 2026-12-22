"""The rungs of the ladder for IMRPhenomD.

Each rung is a function of the event, its exact likelihood and prior (from ``gwsl.run.setup``) and the settings of
the sampler, which returns the ``gwsl.sampler.Result`` and a record of anything the rung adds (e.g. the search and the
refits of the fiducial, and their times). A rung fixes the algorithm; later rungs will choose the implementation of
that algorithm according to the device.

    rung1   the likelihood on every frequency, and the nested slice sampler
    rung2   the fiducial found from the data, and relative binning around it: a search gives the first fiducial, and
            the fiducial is refitted between stages of sampling; for IMRPhenomXPHM, the first fiducial is the best
            point of the second rung of IMRPhenomD
    rung3   the second rung with the binned likelihood in single precision (for IMRPhenomXPHM, everything after the
            waveform)
    rung4   the third rung, sampled in coordinates in which the posterior is close to uncorrelated (ln q, the effective
            spin, the distance scaled by the response, and the linear-free time)
    rung5   the fourth rung with the nested sampler of ``gwsl.de``: differential-evolution moves, compiled as one loop
    rung6   the fifth rung with the loop of the sampler in single precision
    rung7   the sixth rung marginalised over the calibration uncertainty
    rung8   the seventh rung with its binned likelihood as a compiled kernel for the CPU or the GPU (``gwsl.kernels``)
    rung9   the eighth rung with the search in single precision, the stages before the last (which only find the
            fiducial) with fewer live points and moves, and the exact likelihood of the refits at fewer points
    rung10  the ninth rung with the nested sampler of ``gwsl.latent``: latent slice, ellipsoid and mirror moves
    rung11  the tenth rung with the number of blocks of moves of each iteration adapted to how far the new points move

The first rung is run for IMRPhenomD and IMRPhenomXPHM. For a binary neutron star, the likelihood on every frequency of
a 128 s segment is too slow to sample, and the ladder of IMRPhenomD_NRTidalv2 starts at the second rung. Nor is it run
for IMRPhenomXPHM-SpinTaylor, whose likelihood is dominated by the integration of the spins.
"""
import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from .calibration import event_calibration
from .coordinates import SamplingCoordinates, linear_free_shift, network_weights
from .data import frequency_domain, waveform_f_min
from .de import de_nested_sampling
from .detectors import detector, response, sidereal_time
from .latent import latent_nested_sampling
from .likelihood import calibrated_likelihood, precessing_likelihood
from .prior import component_masses
from .relbin import binned_likelihood, float32_binned_likelihood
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
    "IMRPhenomNSBH": {"n_stages": 2, "sampler": {"n_live": 1000, "n_delete": 100},
                      "bank": {"step": 2e-4, "q": (0.5, 0.2), "chi": (-0.2, 0.0, 0.2)},
                      "filter": {"f_max": 1024.0, "batch": 32}, "fiducial": {"lambda_2": 300.0},
                      "relbin": {"epsilon": 0.3, "df_max": 4.0}, "refit": 8},
}
SETTINGS["IMRPhenomXAS_NRTidalv3"] = SETTINGS["IMRPhenomD_NRTidalv2"]
# The second rung of IMRPhenomXPHM: the fiducial of the first stage comes from the second rung of IMRPhenomD, with the
# fiducial refitted after its last stage too (its sampler pinned at 1000 live points and 100 deleted per iteration),
# and the bins are those of a phase tolerance of 0.2 rad scaled by 2 for the higher modes.
PRECESSING = {"IMRPhenomXPHM": {"n_stages": 2, "sampler": {"n_live": 1000, "n_delete": 100},
                                "aligned": {"waveform": "IMRPhenomD", "sampler": {"n_live": 1000, "n_delete": 100}},
                                "relbin": {"epsilon": 0.1, "c_floor": 0.02}}}
PRECESSING["IMRPhenomXPHM-SpinTaylor"] = PRECESSING["IMRPhenomXPHM"]
# The settings of the differential-evolution sampler from the fifth rung on: the live points, the points replaced per
# iteration, the moves of each new point, and the largest d_hat of the box the unit cube maps onto. The stages of
# IMRPhenomD that find the first fiducial of IMRPhenomXPHM use those of IMRPhenomD.
DE = {"IMRPhenomD": {"n_live": 2048, "n_delete": 512, "n_steps": 112, "d_hat_max": 2000.0},
      "IMRPhenomD_NRTidalv2": {"n_live": 2048, "n_delete": 1024, "n_steps": 112, "d_hat_max": 4000.0},
      "IMRPhenomNSBH": {"n_live": 2048, "n_delete": 1024, "n_steps": 112, "d_hat_max": 4000.0},
      "IMRPhenomXPHM": {"n_live": 4096, "n_delete": 1024, "n_steps": 224, "d_hat_max": 2000.0}}
DE["IMRPhenomXPHM-SpinTaylor"] = DE["IMRPhenomXPHM"]
DE["IMRPhenomXAS_NRTidalv3"] = DE["IMRPhenomD_NRTidalv2"]
# From the ninth rung on, the stages before the last, which only find the fiducial of the next, run with fewer live
# points and moves (pilot stages), and the next fiducial is the best of the N_REFIT_TOP points of largest binned
# likelihood
PILOT = {"n_live": 1024, "n_delete": 512, "n_steps": 28}
# From the tenth rung on, the stages of the precessing waveforms run with the settings of the catalogue (the default
# preset of ``gwsl.catalogue.PRESETS``): 4096 live points and 1024 replaced per iteration, bins of a phase tolerance of
# 0.05, no pilot stage, and a fixed schedule of two blocks of an independence move and eleven latent slice moves (no
# mirror move), with eight candidates a move and four modes found in phi_jl and cos theta_jn
CATALOGUE = {"n_live": 4096, "n_delete": 1024, "epsilon": 0.05, "head": "", "block": "I" + "G" * 11, "n_blocks": 2,
             "adapt": None, "n_candidates": 8, "n_modes": 4, "mode_keys": ["phi_jl", "cos_theta_jn"], "pilot": False}
# From the tenth rung on, the sampler of ``gwsl.latent``: its live points and points replaced per iteration, the
# coordinates in which the modes of its ellipsoids are found, and the largest d_hat of the box (for the precessing
# waveforms, with the settings of the sampler in ``CATALOGUE``); its pilot stages have half the live points
LATENT = {"IMRPhenomD": {"sampler": "latent", "n_live": 2048, "n_delete": 1024, "mode_keys": ["iota"],
                         "d_hat_max": 2000.0},
          "IMRPhenomD_NRTidalv2": {"sampler": "latent", "n_live": 2048, "n_delete": 1024, "mode_keys": ["iota"],
                                   "d_hat_max": 4000.0},
          "IMRPhenomNSBH": {"sampler": "latent", "n_live": 2048, "n_delete": 1024, "mode_keys": ["iota"],
                            "d_hat_max": 4000.0},
          "IMRPhenomXPHM": {"sampler": "latent", "d_hat_max": 2000.0,
                            **{k: v for k, v in CATALOGUE.items() if k not in ("epsilon", "pilot")}}}
LATENT["IMRPhenomXPHM-SpinTaylor"] = LATENT["IMRPhenomXPHM"]
LATENT["IMRPhenomXAS_NRTidalv3"] = LATENT["IMRPhenomD_NRTidalv2"]
LATENT_PILOT = {"n_live": 1024, "n_delete": 512}
# The eleventh rung adapts the number of blocks of moves of each iteration (see ``gwsl.latent.latent_nested_sampling``)
ADAPT = {"initial_blocks": 4, "min_blocks": 1, "target": 1.0, "smooth": 0.2, "factor": 1.25}
N_REFIT_TOP = 8
# IMRPhenomXPHM with the calibration marginal at each phase computes the density of a batch of points in chunks of
# this many points, to fit in the memory of the GPU
CALIBRATION_BATCH = 128
EXTRINSIC = ["d_L", "iota", "ra", "dec", "psi", "t_c"]
PRECESSING_PARAMETERS = ["M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn", "d_L", "ra", "dec",
                         "psi", "t_c"]
DESCRIPTIONS = {
    "rung1": "the likelihood on every frequency, marginalised over the phase, in double precision, and the nested "
             "slice sampler",
    "rung2": "the fiducial found from the data (a matched-filter search, then refits between stages of sampling) "
             "and the likelihood with relative binning around it",
    "rung3": "the second rung with the binned likelihood in single precision",
    "rung4": "the third rung, sampled in coordinates in which the posterior is close to uncorrelated, with the "
             "linear-free arrival time",
    "rung5": "the fourth rung with a nested sampler with differential-evolution moves, compiled as a single loop",
    "rung6": "the fifth rung with the loop of the sampler in single precision",
    "rung7": "the sixth rung with the likelihood marginalised over the calibration uncertainty of the detectors",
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

    For IMRPhenomXPHM, the fiducial comes from the second rung of IMRPhenomD instead of a search (see
    ``precessing_rung2``).
    """
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, **settings)
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings)
    return result, extra


def _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings, refit_last=False,
             relbin=binned_likelihood, coordinates=False, de=False, single_loop=False, calibration=False,
             single_search=False, pilot=None, latent=False, compiled_refit=False, mc_prior="lvk"):
    """The second rung of an aligned-spin waveform (with ``mc_prior="search"``, the coincident search of
    ``gwsl.search.matched_filter`` over the bank of ``SEARCH_MC`` and the chirp-mass prior of ``search_mc_range``); with
    ``refit_last``, the fiducial is also refitted after the last stage, and the best point of that refit (all of its
    physical parameters) is returned too. ``relbin`` builds the binned likelihood (``gwsl.relbin.binned_likelihood`` or
    its single-precision form). With ``coordinates``, each stage samples in the coordinates of ``gwsl.coordinates``,
    with the linear-free time of its fiducial, and with ``de``, with the sampler of ``gwsl.de`` and the settings of
    ``DE``, whose loop is in single precision with ``single_loop``. With ``calibration``, both the binned likelihood and
    the exact likelihood of the refits are marginalised over the calibration uncertainty of the detectors
    (``gwsl.calibration``). With ``single_search``, the search is in single precision, and ``pilot`` (settings of the
    sampler) replaces the settings of every stage but the last, whose samples only pick the next fiducial. With
    ``latent`` (and ``de``), the stages use the sampler of ``gwsl.latent`` with the settings of ``LATENT``. With
    ``compiled_refit`` (and ``calibration``), the exact likelihood of the refits is the compiled kernel on the CPU
    (``gwsl.kernels.exact_likelihood``) where it is built."""
    if mc_prior == "search" and waveform != "IMRPhenomD":
        raise NotImplementedError(f"the chirp-mass prior from the search is not built for {waveform}")
    w = SETTINGS[waveform]
    defaults = LATENT[waveform] if latent else (DE[waveform] if de else w["sampler"])
    n_stages, settings = w["n_stages"], {**defaults, **settings}
    s = event.settings
    fd = frequency_domain(event)
    t_trigger = s["trigger_time"] - fd.t_start
    gmst = sidereal_time(s["trigger_time"])
    dets = {name: detector(name) for name in event.detectors}
    weights = network_weights(fd, event.detectors)
    bank = template_bank(SEARCH_MC if mc_prior == "search" else prior.bounds.M_c, prior.bounds.q_min, **w["bank"])
    search = matched_filter(fd, event.detectors, t_trigger, s["f_ref"], single=single_search,
                            coincident=mc_prior == "search", **w["filter"])
    extra_relbin = {}
    if calibration:
        prior_calibration = event_calibration(event)
        log_likelihood = calibrated_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"], prior_calibration,
                                               waveform)
        extra_relbin = {"calibration": prior_calibration}
    compiled = None
    if compiled_refit and calibration:
        from .kernels import exact_likelihood

        compiled = exact_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"], prior_calibration, waveform)
    if compiled is not None:
        exact = lambda p: compiled({k: np.asarray(v) for k, v in p.items()})
    elif w["refit"] is None:
        exact = jax.jit(jax.vmap(log_likelihood))
    else:
        exact = jax.jit(lambda p: jax.lax.map(log_likelihood, p, batch_size=w["refit"]))
    binned = lambda fiducial, t_detectors: relbin(fd, event.detectors, s["trigger_time"], s["f_ref"],
                                                  without_tides(fiducial), t_detectors, waveform=waveform,
                                                  **w["relbin"], **extra_relbin)
    keys = INTRINSIC[waveform] + EXTRINSIC

    padded = _padded_bank(bank)
    t0 = time.perf_counter()
    jax.block_until_ready(search(*padded))                                   # compile
    guess = {"M_c": float(bank[0][0]), "q": float(bank[1][0]), "chi_1": 0.0, "chi_2": 0.0, **w["fiducial"]}
    binned(guess, dict.fromkeys(event.detectors, t_trigger))
    response(dets[event.detectors[0]], 1.0, 0.0, 0.0, gmst)
    points = {k: jnp.asarray(v) for k, v in prior.sample(np.random.default_rng(0), n_refit).items()}
    jax.block_until_ready(exact({k: v for k, v in jax.vmap(prior.to_physical)(points).items() if k in keys}))
    time_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    rho2, arrival = (np.asarray(x) for x in search(*padded))
    j = int(np.argmax(rho2.sum(axis=1)))
    fiducial = {"M_c": float(bank[0][j]), "q": float(bank[1][j]), "chi_1": float(bank[2][j]),
                "chi_2": float(bank[2][j]), **w["fiducial"]}
    t_detectors = {det: float(arrival[j, i]) for i, det in enumerate(event.detectors)}
    time_search = time.perf_counter() - t0
    trigger = {**fiducial, "snr": float(np.sqrt(rho2[j].sum())), "n_templates": len(bank[0]),
               "t_detectors": {det: t - t_trigger for det, t in t_detectors.items()}}
    if mc_prior == "search":                # the chirp-mass prior from the search, in place of the LVK range
        snr2 = rho2.sum(axis=1)[:len(bank[0])]
        trigger["candidates_M_c"], trigger["prior_M_c"] = search_mc_range(bank[0], snr2)
        trigger["coincident"] = True
        trigger["n_candidates"] = int(np.sum(np.sqrt(snr2) >= np.sqrt(snr2.max()) - CANDIDATE_SNR))
        prior = type(prior)(replace(prior.bounds, M_c=trigger["prior_M_c"]), prior.detectors, prior.gmst)
    if log is not None:
        log(f"search: {len(bank[0])} templates in {time_search:.2f} s, M_c {fiducial['M_c']:.4f}, q {fiducial['q']}, "
            f"chi {fiducial['chi_1']}, network SNR {trigger['snr']:.1f}")

    stages, times_fiducial = [], []
    for stage in range(n_stages):
        t0 = time.perf_counter()
        likelihood = binned(fiducial, t_detectors)
        stage_prior = prior
        if coordinates:
            shift = linear_free_shift(**likelihood.linear_free, waveform=waveform, f_ref=s["f_ref"])
            stage_prior = SamplingCoordinates(prior, weights, gmst, shift)
        times_fiducial.append(time.perf_counter() - t0)
        stage_settings = {**settings, **pilot} if pilot is not None and stage < n_stages - 1 else settings
        result = _sample(likelihood, stage_prior, seed + 1000 * stage, log, stage_settings, de, single_loop)
        time_compile += result.time_compile
        record = {"n_iterations": result.n_iterations, "log_evidence": result.log_evidence,
                  "time_sampling": result.time_sampling, "fiducial": dict(fiducial),
                  "t_detectors": {det: t - t_trigger for det, t in t_detectors.items()}}
        if stage < n_stages - 1 or refit_last:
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
    return result, extra, (p if refit_last else None)


def without_tides(fiducial):
    """The fiducial of relative binning for a point of the analysis: the point with no tides (lambda_1 = lambda_2 = 0)
    for a waveform with matter, and the point itself otherwise.

    The tides end the waveform of IMRPhenomD_NRTidalv2 earlier the larger they are. With the tides of the point, the
    fiducial can end below the frequencies at which the waveforms of other points of the posterior, with smaller tides,
    still have signal; there the ratio of the two waveforms at the edges of the bins is enormous, and the binned
    likelihood far below the exact one. Without tides the fiducial reaches the highest frequency for its masses."""
    return {**fiducial, **{k: 0.0 for k in ("lambda_1", "lambda_2") if k in fiducial}}


BANK_BLOCK = 256       # the smallest number of templates the bank is filtered in (see ``_padded_bank``)


def _padded_bank(bank):
    """The bank padded to a power of two times ``BANK_BLOCK`` templates with copies of its last one, so that the
    filter is compiled for a few sizes of bank only (for the events of a catalogue, whose priors differ). Each template
    is filtered on its own, and the copies come after the template they copy, so the loudest template is unchanged."""
    n = len(bank[0])
    pad = BANK_BLOCK * 2 ** max(0, int(np.ceil(np.log2(n / BANK_BLOCK)))) - n
    return tuple(np.concatenate([b, np.full(pad, b[-1])]) for b in bank)


SEARCH_MC = (4.0, 200.0)   # the chirp masses of the bank of the search with a prior from the search [M_sun]
CANDIDATE_SNR = 2.0        # the templates within this of the loudest network SNR are the candidates of the search


def search_mc_range(M_c, rho2):
    """The chirp-mass prior from the search: uniform in M_c over [M_lo e^-d_lo, M_hi e^d_hi], with M_lo and M_hi the
    smallest and largest chirp masses of the candidates (the templates whose network SNR, that of the coincident
    search, is within ``CANDIDATE_SNR`` of the loudest), d_lo = min(0.1 + 0.015 M_lo, 1) and
    d_hi = min(0.2 + 0.03 M_hi, 1.5). It serves events whose LVK range is wider than needed or not known, and is wider
    than the LVK range for most events.

    Returns:
        (M_lo, M_hi) and the range of the prior.
    """
    snr = np.sqrt(rho2)
    candidates = M_c[snr >= snr.max() - CANDIDATE_SNR]
    lo, hi = float(candidates.min()), float(candidates.max())
    d_lo, d_hi = min(0.1 + 0.015 * lo, 1.0), min(0.2 + 0.03 * hi, 1.5)
    return (lo, hi), (float(lo * np.exp(-d_lo)), float(hi * np.exp(d_hi)))


def _sample(likelihood, prior, seed, log, settings, de, single_loop=False, double_density=False):
    """One stage of sampling: the nested slice sampler, or the differential-evolution sampler on the box of the
    sampling coordinates, with its loop in double or single precision (``single_loop``); ``double_density`` keeps the
    density in double precision within a single-precision loop."""
    if not de:
        return nested_sampling(likelihood, prior, seed=seed, log=log, **settings)
    settings = dict(settings)
    box = prior.box(settings.pop("d_hat_max"))
    kind = settings.pop("sampler", None)
    if kind == "compiled":
        from .kernels import de_nested_sampling as compiled
        return compiled(likelihood, prior, box, seed=seed, **settings)
    if kind == "compiled latent":
        from .kernels import latent_nested_sampling as compiled
        return compiled(likelihood, prior, box, seed=seed, **settings)
    sampler = latent_nested_sampling if kind == "latent" else de_nested_sampling
    return sampler(likelihood, prior, box, seed=seed, log=None, dtype=jnp.float32 if single_loop else jnp.float64,
                   double_density=double_density, **settings)


def from_aligned(p):
    """A point of an aligned-spin waveform as the parameters of a precessing one: the spins along the orbital angular
    momentum (tilts of 0 or pi, kept 1e-3 away from the poles, and magnitudes of at least 1e-3), and theta_jn equal to
    the inclination."""
    out = {k: p[k] for k in ("M_c", "q", "d_L", "ra", "dec", "psi", "t_c")}
    for i in (1, 2):
        chi = p[f"chi_{i}"]
        out[f"a_{i}"] = max(abs(chi), 1e-3)
        out[f"tilt_{i}"] = 1e-3 if chi >= 0 else np.pi - 1e-3
    return {**out, "phi_12": 0.0, "phi_jl": 0.0, "theta_jn": p["iota"]}


def precessing_rung2(event, log_likelihood, prior, waveform="IMRPhenomXPHM", seed=1, log=print, n_refit=N_REFIT,
                     single=False, coordinates=False, de=False, single_loop=False, calibration=False, kernel=False,
                     single_search=False, latent=False, compiled=False, mc_prior="lvk", epsilon=None, pilot=None,
                     spintaylor_end="root", **settings):
    """The second rung of a precessing waveform. The second rung of IMRPhenomD (the search and its stages, see
    ``rung2``) runs first, with its fiducial refitted after its last stage too, and its best point, with the spins
    along the orbital angular momentum (``from_aligned``), is the first fiducial. Then come stages of nested sampling
    with relative binning (``gwsl.relbin.precessing_binned_likelihood``), with the fiducial refitted after each stage
    but the last: the exact likelihood is computed at the ``n_refit`` points of largest binned likelihood, and the best
    becomes the next fiducial. The posterior and evidence are those of the last stage.

    The aligned-spin analysis, the fiducial of each stage and the stages are timed separately, excluding compilation,
    and their sum is the total time of the analysis. The stages of each waveform use the seeds ``seed + 1000 * stage``.
    With ``single``, both binned likelihoods are computed in single precision, as in the third rung, with
    ``coordinates``, both waveforms are sampled in the coordinates of ``gwsl.coordinates``, as in the fourth rung, with
    ``de``, both use the sampler of ``gwsl.de``, as in the fifth rung, and with ``single_loop``, its loop is in single
    precision, as in the sixth rung, with the waveform of IMRPhenomXPHM still in double precision. With ``kernel`` (and
    ``calibration``), as in the eighth rung, both binned likelihoods are the compiled kernels of ``gwsl.kernels`` called
    from the loop of the sampler (for IMRPhenomXPHM with the angles of the multiple-scale analysis only), and the
    density of a batch is no longer computed in chunks. With ``single_search`` (and ``kernel``), as in the ninth rung,
    the aligned-spin analysis is the ninth rung of IMRPhenomD (as in the twelfth rung, refitting its fiducial from
    ``N_REFIT`` points), and the stages of the precessing waveform before the last run with the settings of ``PILOT``.
    With ``latent`` (and the others), as in the tenth rung, the stages of the precessing waveform use the sampler of
    ``gwsl.latent`` with the settings of ``LATENT``. With ``compiled`` (and the others), as in the twelfth rung: the
    aligned-spin analysis is that of the twelfth rung of IMRPhenomD, refitting its fiducial from ``N_REFIT`` points
    (``n_refit`` is for the precessing stages), and the stages of the precessing waveform sample the compiled density
    (``gwsl.kernels.precessing_binned_likelihood``) with the compiled sampler of ``gwsl.latent`` and the settings of
    ``LATENT``. With ``latent`` or ``compiled``, the stages take the settings of the catalogue (``CATALOGUE``):
    ``epsilon`` and ``pilot`` default to its phase tolerance of 0.05 and no pilot stage. ``epsilon``, if given, is the
    phase tolerance of the bins of the precessing stages in place of that of ``PRECESSING``; with ``pilot`` (by default,
    before the tenth rung), the stages before the last run with the settings of ``PILOT`` (``LATENT_PILOT`` with the
    sampler of ``gwsl.latent``), and the settings of the sampler in ``settings`` apply to the last stage (the pilot
    stages keep theirs). ``spintaylor_end`` is where the compiled SpinTaylor angles take the end of their inspiral
    angles (``gwsl.kernels.SPINTAYLOR_END``): "root" as the reference code, or "lal" for LAL's own end (the
    high-precision option, slower for heavy sources).
    """
    from .relbin import precessing_binned_likelihood
    from .run import setup
    from .xphm_st import settings as spintaylor_settings

    w = PRECESSING[waveform]
    if spintaylor_end != "root" and not (compiled and waveform == "IMRPhenomXPHM-SpinTaylor"):
        raise NotImplementedError("spintaylor_end is an option of the compiled SpinTaylor angles only")
    if kernel and not compiled and waveform != "IMRPhenomXPHM":
        raise NotImplementedError(f"the kernel called from JAX is not built for {waveform}")
    if compiled or latent:                  # the settings of the catalogue, see CATALOGUE
        epsilon = CATALOGUE["epsilon"] if epsilon is None else epsilon
        pilot = CATALOGUE["pilot"] if pilot is None else pilot
    pilot = True if pilot is None else pilot
    if epsilon is not None:
        w = {**w, "relbin": {**w["relbin"], "epsilon": epsilon}}
    s = event.settings
    _, aligned, aligned_likelihood, aligned_prior = setup(event, waveform=w["aligned"]["waveform"])
    if compiled or kernel:
        from . import kernels
    if compiled or single_search:
        aligned_result, aligned_extra, best = _aligned(event, aligned_likelihood, aligned_prior, aligned, seed, log,
                                                       N_REFIT, {"sampler": "compiled"} if compiled else {},
                                                       refit_last=True, relbin=kernels.binned_likelihood,
                                                       coordinates=True, de=True, single_loop=True, calibration=True,
                                                       single_search=True, pilot=PILOT, compiled_refit=compiled,
                                                       mc_prior=mc_prior)
        if mc_prior == "search":
            prior = type(prior)(replace(prior.bounds, M_c=aligned_extra["trigger"]["prior_M_c"]), prior.detectors,
                                prior.gmst)
    else:
        relbin = kernels.binned_likelihood if kernel else (float32_binned_likelihood if single else binned_likelihood)
        aligned_result, aligned_extra, best = _aligned(event, aligned_likelihood, aligned_prior, aligned, seed, log,
                                                       n_refit, w["aligned"]["sampler"], refit_last=True,
                                                       relbin=relbin, coordinates=coordinates, de=de,
                                                       single_loop=single_loop, calibration=calibration)
    time_compile = aligned_result.time_compile
    fd = frequency_domain(event)
    f_min = waveform_f_min(event, fd)          # where the waveform starts (the PN integration of the SpinTaylor angles)
    extra_relbin = {}
    static = None
    if waveform != "IMRPhenomXPHM":           # the static settings of the SpinTaylor angles, as in gwsl.run
        total_mass = sum(component_masses(prior.bounds.M_c[0], 1.0))
        eta = prior.bounds.q_min / (1 + prior.bounds.q_min) ** 2
        static = spintaylor_settings(f_min, s["f_ref"], fd.df, float(fd.f[-1]), 0.99 * total_mass, 0.99 * eta)
    compiled_exact = None
    if calibration:
        prior_calibration = event_calibration(event)
        extra_relbin = {"calibration": prior_calibration}
        if compiled:        # the exact likelihood of the refits on the CPU in double precision (exact.h)
            compiled_exact = kernels.exact_precessing_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"],
                                                                 prior_calibration, waveform, f_min=f_min,
                                                                 spintaylor_end=spintaylor_end)
    if compiled_exact is not None:
        exact = lambda p: compiled_exact({k: np.asarray(v) for k, v in p.items()})
    elif calibration:
        log_likelihood = precessing_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"], waveform, static,
                                               calibration=prior_calibration, f_min=f_min)
        exact = jax.jit(lambda p: jax.lax.map(log_likelihood, p, batch_size=CALIBRATION_BATCH))
    else:
        exact = jax.jit(jax.vmap(log_likelihood))
    if compiled:
        angles = "IMRPhenomXPHM" if waveform == "IMRPhenomXPHM" else "IMRPhenomXPHM_SpinTaylor"
        binned = lambda fiducial: kernels.precessing_binned_likelihood(fd, event.detectors, s["trigger_time"],
                                                                       s["f_ref"], fiducial, waveform=angles,
                                                                       f_min=f_min, spintaylor_end=spintaylor_end,
                                                                       **w["relbin"], **extra_relbin)
    elif kernel:
        binned = lambda fiducial: kernels.precessing_binned_likelihood(fd, event.detectors, s["trigger_time"],
                                                                       s["f_ref"], fiducial, f_min=f_min,
                                                                       **w["relbin"], **extra_relbin)
    else:
        binned = lambda fiducial: precessing_binned_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"],
                                                               fiducial, single=single, **w["relbin"], **extra_relbin)
    fiducial = from_aligned(best)

    t0 = time.perf_counter()
    binned(fiducial)                                                          # compile
    points = {k: jnp.asarray(v) for k, v in prior.sample(np.random.default_rng(0), n_refit).items()}
    jax.block_until_ready(exact({k: v for k, v in jax.vmap(prior.to_physical)(points).items()
                                 if k in PRECESSING_PARAMETERS}))
    time_compile += time.perf_counter() - t0
    if log is not None:
        log(f"first fiducial from {aligned}: M_c {fiducial['M_c']:.4f}, q {fiducial['q']:.3f}, a_1 {fiducial['a_1']:.3f}, "
            f"a_2 {fiducial['a_2']:.3f}; {aligned_extra['time_total']:.1f} s")

    if compiled:
        settings = {**LATENT[waveform], "sampler": "compiled latent", **settings}
    elif latent:
        settings = {**LATENT[waveform], **settings}
    else:
        settings = {**(DE[waveform] if de else w["sampler"]), **settings}
    weights, gmst = network_weights(fd, event.detectors), sidereal_time(s["trigger_time"])
    stages, times_fiducial = [], []
    for stage in range(w["n_stages"]):
        t0 = time.perf_counter()
        likelihood = binned(fiducial)
        stage_prior = prior
        if coordinates:
            shift = linear_free_shift(**likelihood.linear_free, waveform="IMRPhenomD", f_ref=s["f_ref"])
            stage_prior = SamplingCoordinates(prior, weights, gmst, shift)
        times_fiducial.append(time.perf_counter() - t0)
        stage_settings = settings
        if pilot and stage < w["n_stages"] - 1:                       # pilot=False: every stage has the settings
            if compiled or latent:
                stage_settings = {**settings, **LATENT_PILOT}
            elif single_search:
                stage_settings = {**settings, **PILOT}
        if calibration and not kernel:
            stage_settings = {**stage_settings, "batch_size": CALIBRATION_BATCH}
        result = _sample(likelihood, stage_prior, seed + 1000 * stage, log, stage_settings, de, single_loop,
                         double_density=True)
        time_compile += result.time_compile
        record = {"n_iterations": result.n_iterations, "log_evidence": result.log_evidence,
                  "time_sampling": result.time_sampling, "fiducial": dict(fiducial)}
        if stage < w["n_stages"] - 1:
            t0 = time.perf_counter()
            top = np.argsort(result.log_likelihood)[-n_refit:]
            candidates = {k: jnp.asarray(result.samples[k][top]) for k in PRECESSING_PARAMETERS}
            values = np.asarray(exact(candidates))
            j = int(np.argmax(values))
            fiducial = {k: float(v[j]) for k, v in candidates.items()}
            times_fiducial[-1] += time.perf_counter() - t0
            record["refit_log_likelihood"] = float(values[j])
        stages.append(record)
        if log is not None:
            log(f"stage {stage}: {result.n_iterations} iterations in {result.time_sampling:.1f} s, "
                f"ln Z {result.log_evidence:.2f}")

    result.settings = {**result.settings, "seed": seed, "n_stages": w["n_stages"], "n_refit": n_refit,
                       "relbin": dict(w["relbin"])}
    if compiled and waveform == "IMRPhenomXPHM-SpinTaylor":
        result.settings["spintaylor_end"] = spintaylor_end
    result.time_compile = time_compile
    time_stages = sum(st["time_sampling"] for st in stages)
    result.time_sampling = time_stages
    aligned_extra = {**aligned_extra, "log_evidence": aligned_result.log_evidence, "best": best,
                     "settings": aligned_result.settings}
    extra = {"time_total": aligned_extra["time_total"] + sum(times_fiducial) + time_stages,
             "time_aligned": aligned_extra["time_total"], "time_fiducial": times_fiducial,
             "trigger": aligned_extra["trigger"], "aligned": aligned_extra, "stages": stages,
             "n_bins": likelihood.n_bins}
    return result, extra


def rung3(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT, **settings):
    """The third rung: the second rung with the binned likelihood in single precision
    (``gwsl.relbin.float32_binned_likelihood``). The search, the summary data and the refits of the fiducial stay in
    double precision. For IMRPhenomXPHM, the waveform itself also stays in double precision, and everything after it
    is in single precision (``gwsl.relbin.precessing_binned_likelihood`` with ``single=True``), as is the third rung of
    IMRPhenomD from which its first fiducial comes."""
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True, **settings)
    if waveform not in SETTINGS:
        raise NotImplementedError(f"the third rung is not built for {waveform} yet")
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings,
                                relbin=float32_binned_likelihood)
    return result, extra


def rung4(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT, **settings):
    """The fourth rung: the third rung, sampled in the coordinates of ``gwsl.coordinates`` (ln q, the effective spin
    and the position along the line of constant effective spin, the distance scaled by the response of the network,
    and the linear-free time, whose shift is fitted to the fiducial of each stage). The prior is unchanged. For
    IMRPhenomXPHM, the tilts and theta_JN are sampled as their cosines, and the linear-free time is that of IMRPhenomD
    at the aligned components of the spins (see ``gwsl.coordinates.SamplingCoordinates``)."""
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True,
                                coordinates=True, **settings)
    if waveform not in SETTINGS:
        raise NotImplementedError(f"the fourth rung is not built for {waveform} yet")
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings,
                                relbin=float32_binned_likelihood, coordinates=True)
    return result, extra


def rung5(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT, **settings):
    """The fifth rung: the fourth rung with the nested sampler of ``gwsl.de``, with differential-evolution moves and
    compiled as a single loop, on a box in the sampling coordinates, with the settings of ``DE``."""
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True,
                                coordinates=True, de=True, **settings)
    if waveform not in SETTINGS:
        raise NotImplementedError(f"the fifth rung is not built for {waveform}")
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings,
                                relbin=float32_binned_likelihood, coordinates=True, de=True)
    return result, extra


def rung6(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT, **settings):
    """The sixth rung: the fifth rung with the loop of the sampler in single precision (the live points, the moves,
    the sorting and the bookkeeping of nested sampling). For IMRPhenomXPHM, whose waveform needs double precision, the
    density is still computed as in the fifth rung."""
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True,
                                coordinates=True, de=True, single_loop=True, **settings)
    if waveform not in SETTINGS:
        raise NotImplementedError(f"the sixth rung is not built for {waveform}")
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings,
                                relbin=float32_binned_likelihood, coordinates=True, de=True, single_loop=True)
    return result, extra


def rung7(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT, **settings):
    """The seventh rung: the sixth rung with the likelihood marginalised over the calibration uncertainty of the
    detectors, analytically in every call (``gwsl.calibration``), both in the binned likelihood and in the exact
    likelihood of the refits. The likelihood is no longer that of the earlier rungs, so its evidence is compared with
    that of this rung from here on. For IMRPhenomXPHM, whose phase is marginalised numerically, the calibration is
    marginalised at each phase (``gwsl.calibration.phase_terms``)."""
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True,
                                coordinates=True, de=True, single_loop=True, calibration=True, **settings)
    if waveform not in SETTINGS:
        raise NotImplementedError(f"the seventh rung is not built for {waveform} yet")
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings,
                                relbin=float32_binned_likelihood, coordinates=True, de=True, single_loop=True,
                                calibration=True)
    return result, extra


def rung8(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT, **settings):
    """The eighth rung: the seventh rung with its binned likelihood, and the linear-free shift that comes with it, as
    a compiled kernel (``gwsl.kernels``) on the device on which JAX runs, called from the loop of the sampler. The
    kernel computes what the JAX likelihood of the seventh rung computes, in single precision. For IMRPhenomXPHM (with
    the angles of the multiple-scale analysis), both the precessing likelihood and that of IMRPhenomD, from which the
    first fiducial comes, are kernels (``gwsl.kernels.precessing_binned_likelihood``, with the waveform in double
    precision as in the seventh rung)."""
    from . import kernels

    if waveform not in kernels.WAVEFORMS and waveform != "IMRPhenomXPHM":
        raise NotImplementedError(f"the eighth rung is not built for {waveform} yet")
    platform = "CUDA" if jax.default_backend() == "gpu" else "cpu"
    if not kernels.available(platform):
        raise RuntimeError(f"the kernel for {platform} is not built (see scripts/build_kernels.sh)")
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True,
                                coordinates=True, de=True, single_loop=True, calibration=True, kernel=True,
                                **settings)
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings,
                                relbin=kernels.binned_likelihood, coordinates=True, de=True, single_loop=True,
                                calibration=True)
    return result, extra


def rung9(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT_TOP, **settings):
    """The ninth rung: the eighth rung with the work around the sampler cut down. The search is in single precision
    (``gwsl.search.matched_filter`` with ``single``); the stages before the last, whose samples only pick the next
    fiducial, run with the settings of ``PILOT``; and the next fiducial is the best of the ``N_REFIT_TOP`` points of
    largest binned likelihood, rather than of ``N_REFIT``, by the exact likelihood. For IMRPhenomXPHM, the search is
    that of the ninth rung of IMRPhenomD, from which the first fiducial comes, and the stages of the precessing waveform
    before the last run with the settings of ``PILOT`` (see ``precessing_rung2``)."""
    from . import kernels

    if waveform not in kernels.WAVEFORMS and waveform != "IMRPhenomXPHM":
        raise NotImplementedError(f"the ninth rung is not built for {waveform} yet")
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True,
                                coordinates=True, de=True, single_loop=True, calibration=True, kernel=True,
                                single_search=True, **settings)
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings,
                                relbin=kernels.binned_likelihood, coordinates=True, de=True, single_loop=True,
                                calibration=True, single_search=True, pilot=PILOT)
    return result, extra


def rung10(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT_TOP, **settings):
    """The tenth rung: the ninth rung with the nested sampler of ``gwsl.latent`` (latent slice moves, independence
    moves from the ellipsoids of the modes of the survivors, and mirror moves across the planes of the detector
    network), with the settings of ``LATENT``, and those of ``LATENT_PILOT`` in the stages before the last. For
    IMRPhenomXPHM, these are the stages of the precessing waveform, which run with the settings of the catalogue
    (``CATALOGUE``: no pilot stage, and the bins of a phase tolerance of 0.05), as in the twelfth rung; the
    aligned-spin analysis that gives the first fiducial stays that of the ninth rung, as in the twelfth."""
    from . import kernels

    if waveform not in kernels.WAVEFORMS and waveform != "IMRPhenomXPHM":
        raise NotImplementedError(f"the tenth rung is not built for {waveform} yet")
    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True,
                                coordinates=True, de=True, single_loop=True, calibration=True, kernel=True,
                                single_search=True, latent=True, **settings)
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit, settings,
                                relbin=kernels.binned_likelihood, coordinates=True, de=True, single_loop=True,
                                calibration=True, single_search=True, pilot=LATENT_PILOT, latent=True)
    return result, extra


def rung11(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT_TOP, **settings):
    """The eleventh rung: the tenth rung with the number of blocks of moves of each iteration, between one and four
    (for IMRPhenomXPHM, one and two), adapted to how far the new points of the last iterations moved (the settings of
    ``ADAPT``)."""
    return rung10(event, log_likelihood, prior, waveform, seed, log, n_refit, **{"adapt": ADAPT, **settings})


def rung12(event, log_likelihood, prior, waveform="IMRPhenomD", seed=1, log=print, n_refit=N_REFIT_TOP, mc_prior="lvk",
           epsilon=None, **settings):
    """The twelfth rung: the ninth rung with the whole loop of each stage compiled for the device (``gwsl.kernels``):
    the density (the chart, the prior and the likelihood) and the sampler, one call of the kernel a stage. For
    IMRPhenomXPHM (with the angles of the multiple-scale analysis or of the SpinTaylor equations), the aligned-spin
    analysis is this rung of IMRPhenomD, and the stages of the precessing waveform run the compiled sampler of
    ``gwsl.latent`` with the settings of the catalogue (``CATALOGUE``: the fixed blocks of the tenth rung) (see
    ``precessing_rung2``, which also takes ``epsilon``, the phase tolerance of its bins)."""
    from . import kernels

    if waveform in PRECESSING:
        return precessing_rung2(event, log_likelihood, prior, waveform, seed, log, n_refit, single=True,
                                coordinates=True, de=True, single_loop=True, calibration=True, compiled=True,
                                mc_prior=mc_prior, epsilon=epsilon, **settings)
    if epsilon is not None:
        raise NotImplementedError("epsilon is only an option of the precessing waveforms")
    if waveform not in kernels.WAVEFORMS:
        raise NotImplementedError(f"the twelfth rung is not built for {waveform} yet")
    result, extra, _ = _aligned(event, log_likelihood, prior, waveform, seed, log, n_refit,
                                {"sampler": "compiled", **settings}, relbin=kernels.binned_likelihood, coordinates=True,
                                de=True, single_loop=True, calibration=True, single_search=True, pilot=PILOT,
                                compiled_refit=True, mc_prior=mc_prior)
    return result, extra


RUNGS = {"rung1": rung1, "rung2": rung2, "rung3": rung3, "rung4": rung4, "rung5": rung5, "rung6": rung6,
         "rung7": rung7, "rung8": rung8, "rung9": rung9, "rung10": rung10, "rung11": rung11,
         "rung12": rung12}
TOP = "rung12"
