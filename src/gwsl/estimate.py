"""The time of a run on this device, estimated from a short run and a run already made elsewhere (experimental).

The time of a run (``time_total``, without compilation) is that of the parts around the sampler (the search, the
fiducial of each stage and its refit, and for a precessing waveform the aligned-spin analysis before it), which take
seconds, plus that of the stages of sampling. How much a stage samples, its number of iterations, is set by the
algorithm and the posterior and not by the device, while the time of an iteration is set by the device. So the run is
made here with every stage cut short: the parts around the sampler run in full, each stage runs a few iterations,
and its time is that of those iterations scaled to the number of iterations of the same stage in a run of the same
configuration already made (the reference), on any device.

The stages are cut short and timed as follows (see ``time_stage``):

- the nested slice sampler (rungs 1 to 4, ``gwsl.sampler``) returns to Python at every iteration, so one run of
  ``n_iterations`` iterations gives the time of each; the time per iteration is the slope after the first
  ``warm_up`` iterations;
- the samplers compiled as one loop (``gwsl.de``, ``gwsl.latent`` and their kernels, from rung 5 on) only give the
  time of a whole run, so they run for ``warm_up`` iterations, for ``n_iterations`` and for ``warm_up`` again; the
  time per iteration is the difference over the difference, with the second run of ``warm_up``, and the first call
  of a stage, which costs more (``time_first_call``), adds its extra time once.

In both, the estimate of a stage of N iterations is the time of the first ``n_iterations`` plus N - ``n_iterations``
times the time per iteration. This takes an iteration to cost the same throughout a stage. That holds where the work of
an iteration is fixed and the likelihood costs the same everywhere: the differential-evolution sampler, and the latent
sampler without adaptation, with IMRPhenomD, IMRPhenomD_NRTidalv2 and IMRPhenomXPHM. The slice sampler's likelihood
calls per iteration are not recorded; its time per iteration is close to constant over a run (within a few per cent
after its first iterations), so it is scaled by iterations too. The adaptive latent sampler (rung 11, and the
precessing stages of rung 12) runs fewer blocks of moves per iteration as a stage goes on, which the reference does
not record, so its first iterations overestimate the rest. The likelihood of IMRPhenomXPHM-SpinTaylor costs more for
lighter sources (a longer integration of the spins), which the first iterations, drawn from the prior, do not
represent either.

Each stage starts from the fiducial of the same stage of the reference (``stages[i].fiducial`` and ``t_detectors``,
``aligned.stages`` and ``aligned.best``), with its seed, so that it samples the same posterior without the stages
before it run in full: the refit after a stage is computed at the next fiducial of the reference (with the sky
position and time that give its arrival times), and so costs what a refit costs.
"""
import json
import time
from pathlib import Path
from unittest import mock

import jax
import numpy as np

from . import rungs
from .data import REVISION
from .detectors import detector, response, sidereal_time
from .run import analyse
from .sampler import IterationLimit, Result

N_ITERATIONS = 20      # the iterations of each stage that are run
WARM_UP = 5            # the first of them, left out of the time per iteration


def estimate(reference, n_iterations=N_ITERATIONS, warm_up=WARM_UP, revision=REVISION, log=print):
    """Estimate the time of a run on this device.

    Args:
        reference: a ``result.json`` of the run whose numbers of iterations are scaled to (its path, or its contents as
            a dictionary); the event, waveform, rung and seed are its own.
        n_iterations: the iterations of each stage that are run.
        warm_up: the first of them, left out of the time per iteration (see ``time_stage``).
        revision: the revision of the dataset.
        log: a function to report progress, or None.

    Returns:
        A dictionary: ``time_total``, the estimate, and its parts (``time_search``, ``time_fiducial`` and, for a
        precessing waveform, ``time_aligned``, as in a ``result.json``), the record of each stage (``stages``, see
        ``time_stage``), the hardware, the reference's ``time_total`` and hardware, whether the search found the
        reference's first fiducial, and ``time_wall``, the time the estimate took.
    """
    t_wall = time.perf_counter()
    ref = _read(reference)
    plan = stage_plan(ref)
    say = log or (lambda _: None)
    gmst = sidereal_time(ref["analysis"]["trigger_time"])
    stages = []

    def stage(likelihood, prior, seed, _log, settings, de, single_loop=False, double_density=False):
        if len(stages) == len(plan):
            raise RuntimeError("the rung runs more stages than the reference")
        item = plan[len(stages)]
        run = lambda max_iter: _original_sample(likelihood, prior, seed, None, {**settings, "max_iter": max_iter}, de,
                                                single_loop, double_density)
        record = {**item, **time_stage(run, n_iterations, warm_up, one_loop=de)}
        record["estimate"] = stage_time(record, item["n_iterations"])
        stages.append(record)
        say(f"{item['group']} stage {item['stage']}: {record['n_timed']} iterations in {record['time_timed']:.2f} s, "
            f"{record['time_per_iteration']:.3g} s per iteration -> {item['n_iterations']} iterations in "
            f"{record['estimate']:.1f} s")
        point = _next_point(item, ref["analysis"]["detectors"], gmst, prior)
        return _stand_in(point, item, record)

    def rung1_sampler(log_likelihood, prior, seed=1, log=None, **settings):
        run = lambda max_iter: _original_nested(log_likelihood, prior, seed=seed, log=None, max_iter=max_iter,
                                                **settings)
        item = plan[0]
        record = {**item, **time_stage(run, n_iterations, warm_up, one_loop=False)}
        record["estimate"] = stage_time(record, item["n_iterations"])
        stages.append(record)
        return _stand_in(None, item, record)

    settings = {}
    if "spintaylor_end" in ref["settings"]:
        settings["spintaylor_end"] = ref["settings"]["spintaylor_end"]
    if "mc_prior" in ref["analysis"]:
        settings["mc_prior"] = ref["analysis"]["mc_prior"]
    patch = (mock.patch.object(rungs, "nested_sampling", rung1_sampler) if ref["rung"] == "rung1"
             else mock.patch.object(rungs, "_sample", stage))
    with patch:
        _, info = analyse(ref["event"], ref["settings"]["seed"], ref["rung"], revision, log=None,
                          waveform=ref["waveform"], **settings)
    if len(stages) != len(plan):
        raise RuntimeError(f"the rung ran {len(stages)} stages, the reference {len(plan)}")
    out = {"event": ref["event"], "waveform": ref["waveform"], "rung": ref["rung"], "seed": ref["settings"]["seed"],
           "hardware": info["hardware"], "n_iterations": n_iterations, "warm_up": warm_up,
           "time_total": info["time_total"]}
    out.update({k: info[k] for k in ("time_search", "time_fiducial", "time_aligned") if k in info})
    out["stages"] = stages
    if "trigger" in ref:
        out["same_search"] = all(info["trigger"][k] == ref["trigger"][k] for k in ("M_c", "q", "chi_1", "chi_2"))
    out["reference"] = {"hardware": ref["hardware"]["label"], "time_total": ref["time_total"],
                        "code": ref["code"]["commit"]}
    out["time_wall"] = time.perf_counter() - t_wall
    say(f"estimate: {out['time_total']:.1f} s on {out['hardware']['label']} (reference {ref['time_total']:.1f} s on "
        f"{ref['hardware']['label']}), from a short run of {out['time_wall']:.0f} s")
    return out


def rescale(estimated, reference):
    """The estimate of ``estimate`` with the numbers of iterations of another run of the same configuration (its
    ``result.json``, a path or a dictionary): the time per iteration of each stage is kept, and the parts around the
    sampler are those timed."""
    plan = stage_plan(_read(reference))
    if [(p["group"], p["stage"]) for p in plan] != [(s["group"], s["stage"]) for s in estimated["stages"]]:
        raise ValueError("the runs do not have the same stages")
    change = sum(stage_time(s, p["n_iterations"]) - s["estimate"] for s, p in zip(estimated["stages"], plan, strict=True))
    return estimated["time_total"] + change


def stage_plan(ref):
    """The stages of a run in the order the rung runs them (those of the aligned-spin analysis of a precessing waveform
    first), from its ``result.json``: for each, its group (``aligned`` or ``stages``) and index, its number of
    iterations and time, its fiducial and arrival times, and those of the next stage (or, after the last aligned-spin
    stage, the best point of its refit), which the refit after it is to give."""
    if ref["rung"] == "rung1":
        return [{"group": "run", "stage": 0, "n_iterations": ref["n_iterations"], "time_reference": ref["time_sampling"],
                 "log_evidence": ref["log_evidence"], "next": None}]
    groups = [("aligned", ref["aligned"]["stages"], ref["aligned"].get("best"))] if "aligned" in ref else []
    groups.append(("stages", ref["stages"], None))
    plan = []
    for name, stages, last in groups:
        for i, s in enumerate(stages):
            nxt = stages[i + 1] if i + 1 < len(stages) else None
            plan.append({"group": name, "stage": i, "n_iterations": s["n_iterations"],
                         "time_reference": s["time_sampling"], "log_evidence": s["log_evidence"],
                         "next": ({"fiducial": nxt["fiducial"], "t_detectors": nxt.get("t_detectors")} if nxt else
                                  ({"point": last} if last else None))})
    return plan


def time_stage(run, n_iterations=N_ITERATIONS, warm_up=WARM_UP, one_loop=True):
    """Time the first iterations of a stage.

    Args:
        run: a function of the largest number of iterations that runs the stage, returning its ``Result`` or raising
            ``gwsl.sampler.IterationLimit``.
        n_iterations, warm_up: see ``estimate``.
        one_loop: whether the sampler is compiled as one loop (and is run twice) or returns the time of each iteration.

    Returns:
        A dictionary with ``n_timed`` iterations taking ``time_timed`` [s], ``time_per_iteration`` after them, whether
        the stage ran to its end within ``n_iterations`` (``complete``), and the time spent sampling and compiling for
        the estimate (``time_spent``, ``time_compile``).
    """
    spent, compile_, first, overhead = 0.0, 0.0, None, 0.0
    if one_loop:
        try:
            r = run(warm_up)
            n, t = r.n_iterations, r.time_sampling
            return {"n_timed": n, "time_timed": t, "time_per_iteration": t / n, "time_first_call": 0.0,
                    "complete": True, "time_spent": t, "time_compile": r.time_compile}
        except IterationLimit as e:
            first = e.time_sampling
            spent, compile_ = e.time_sampling, e.time_compile
    try:
        r = run(n_iterations)
        n, t, times, complete = r.n_iterations, r.time_sampling, None, True
        compile_ += r.time_compile
    except IterationLimit as e:
        n, t, times, complete = e.n_iterations, e.time_sampling, e.times, False
        compile_ += e.time_compile
    spent += t
    if times is not None and n > warm_up:
        rate = (times[n - 1] - times[warm_up - 1]) / (n - warm_up)
    elif first is not None and n > warm_up:
        again = _limited(run, warm_up)                 # without the cost of the first call of a compiled stage
        spent += again
        overhead = max(first - again, 0.0)
        rate = (t - again) / (n - warm_up)
    else:
        rate = t / n
    return {"n_timed": n, "time_timed": t, "time_per_iteration": rate, "time_first_call": overhead,
            "complete": complete, "time_spent": spent, "time_compile": compile_}


def _limited(run, n):
    """The time of the first ``n`` iterations of a stage."""
    try:
        return run(n).time_sampling
    except IterationLimit as e:
        return e.time_sampling


def stage_time(record, n):
    """The time of a stage of ``n`` iterations from the record of ``time_stage``."""
    return (record["time_timed"] + record["time_per_iteration"] * (n - record["n_timed"])
            + record.get("time_first_call", 0.0))


def _stand_in(point, item, record):
    """The result of a stage cut short, for the rung: the reference's number of iterations and evidence, the estimated
    time, and as its samples ``N_REFIT`` copies of the point the refit after the stage is to give."""
    n = rungs.N_REFIT
    samples = {k: np.full(n, float(v)) for k, v in (point or {}).items()}
    return Result(samples, np.full(n, 1 / n), item["log_evidence"], 0.0, item["n_iterations"], record["estimate"],
                  record["time_compile"], {}, np.zeros(n), np.zeros(n))


def _next_point(item, detectors, gmst, prior):
    """The point the refit after a stage is to give: the next fiducial of the reference, as all the parameters of a
    point. Where the reference records only the intrinsic parameters and the arrival times (an aligned-spin stage before
    the last), the sky position and time are those that give the arrival times."""
    nxt = item["next"]
    if nxt is None:
        return None
    if "point" in nxt:
        return nxt["point"]
    if nxt["t_detectors"] is None:                      # a precessing stage: the fiducial is a whole point
        return nxt["fiducial"]
    ra, dec, t_c = _sky(nxt["t_detectors"], detectors, gmst, getattr(prior, "prior", prior))
    d_l = getattr(getattr(prior, "prior", prior), "bounds", None)
    d_l = float(np.mean(d_l.d_L)) if d_l is not None else 100.0
    return {**nxt["fiducial"], "d_L": d_l, "iota": 1.0, "ra": ra, "dec": dec, "psi": 0.5, "t_c": t_c}


def _sky(t_detectors, detectors, gmst, prior):
    """A sky position and time that give arrival times (from the trigger time, at each detector): the prior's own sky
    position if it has one, else the best on a grid of 360 x 180 directions."""
    if hasattr(prior, "ra"):
        ra, dec = np.array([prior.ra]), np.array([prior.dec])
    else:
        ra, dec = (x.ravel() for x in np.meshgrid(np.linspace(0, 2 * np.pi, 360, endpoint=False),
                                                  np.arcsin(np.linspace(-1, 1, 181)[1:-1])))
    delay = np.stack([np.asarray(_delays(detector(name), ra, dec, gmst)) for name in detectors])
    target = np.array([t_detectors[name] for name in detectors])[:, None]
    t_c = np.mean(target - delay, axis=0)
    j = int(np.argmin(np.sum((target - delay - t_c) ** 2, axis=0)))
    return float(ra[j]), float(dec[j]), float(t_c[j])


def _delays(det, ra, dec, gmst):
    """The arrival times at a detector minus those at the centre of the Earth, for sky positions."""
    return jax.vmap(lambda r, d: response(det, r, d, 0.0, gmst)[2])(ra, dec)


def _read(reference):
    return reference if isinstance(reference, dict) else json.loads(Path(reference).read_text())


_original_sample = rungs._sample
_original_nested = rungs.nested_sampling
