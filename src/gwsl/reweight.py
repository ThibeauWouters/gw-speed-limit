"""Reweighting a run of a precessing waveform to its exact likelihood.

The sampler of the twelfth rung sees the likelihood with relative binning in single precision. After the run, equal-
weight draws of its posterior are given their exact log likelihood (the same model, with the calibration marginal, at
every frequency of the data, in double precision on the CPU: ``gwsl.kernels.exact_precessing_likelihood``, the
likelihood of the refits of the fiducial) and the importance weights

    w = exp(ln L_exact - ln L_binned),

with ln L_binned the log likelihood saved with the samples (``log_likelihood`` of ``samples.npz``). That is the
density the sampler saw (the compiled kernel's, from which the posterior weights are computed) less the log prior of
the sampling coordinates, computed on the host, and the volume of the box (``gwsl.de.nested_run``), so the weights
take the posterior of the run to the exact likelihood times that prior whatever the kernel's own prior term. The draws weighted by w are the
posterior of the exact likelihood, and

    ln Z_exact = ln Z + ln mean(w),

with an error from the scatter of w, sd(w) / (mean(w) sqrt(n)), added in quadrature to that of ln Z. The Kish ESS
fraction of the weights, (sum w)^2 / (n sum w^2), says how far the two likelihoods differ over the posterior.

The draws are those of ``numpy.random.default_rng(seed).choice`` with the posterior weights; the exact likelihood is
computed once for each distinct sample. A catalogue folder is reweighted event by event (``reweight_catalogue``,
``gwsl reweight``), resumably: each run gets ``exact.npz`` and the folder ``exact.json``.
"""
import json
import time
from pathlib import Path

import numpy as np

N_DRAWS = 5000
CHUNK = 250                 # the draws whose exact likelihood is computed in one call of the kernel


def _spintaylor_end(info, spintaylor_end=None):
    """The end of the SpinTaylor angles of a run (its result.json), or spintaylor_end if given."""
    return spintaylor_end or info.get("settings", {}).get("spintaylor_end", "root")


def exact_likelihood(run, revision=None, spintaylor_end=None):
    """The exact likelihood of a run (its folder), as the refits of its fiducial computed it: the event read as the
    run read it (without the detectors it left out), its calibration prior and its waveform, with the end of the
    SpinTaylor angles of the run (``spintaylor_end`` of its settings, "root" if it has none) unless ``spintaylor_end``
    is given (``gwsl.kernels.SPINTAYLOR_END``). A function of a dict of arrays of the physical parameters
    (``gwsl.rungs.PRECESSING_PARAMETERS``) that returns a NumPy array."""
    from . import kernels
    from .calibration import event_calibration
    from .data import REVISION, frequency_domain, recorded_window_power, waveform_f_min
    from .run import finite_detectors, get_event

    info = json.loads((Path(run) / "result.json").read_text())
    event, _ = get_event(info["event"], revision or info["data"].get("revision", REVISION))
    event, _ = finite_detectors(event)
    s = event.settings
    fd = frequency_domain(event, rule=recorded_window_power(info))
    exact = kernels.exact_precessing_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"],
                                                event_calibration(event), info["waveform"], f_min=waveform_f_min(event, fd),
                                                spintaylor_end=_spintaylor_end(info, spintaylor_end))
    if exact is None:
        raise RuntimeError("no exact likelihood for this run (kernel not built, or the calibration nodes differ)")
    return exact


def reweight(run, n_draws=N_DRAWS, seed=0, exact=None, log=None, spintaylor_end=None):
    """Reweight a run to its exact likelihood (see the module).

    Args:
        run: the folder of the run (with ``samples.npz`` and ``result.json``).
        n_draws: the number of equal-weight draws of the posterior.
        seed: the seed of the draws.
        exact: the exact likelihood (``exact_likelihood``), built here if None.
        log: a function to report progress, or None.
        spintaylor_end: the end of the SpinTaylor angles of the exact likelihood built here (``exact_likelihood``),
            by default that of the run.

    Returns:
        A dict of the summary (``ess_fraction``, ``log_evidence`` and its error, ``log_evidence_exact`` and its
        error, ``ln_mean_weight`` and its error, the mean and largest |Delta| = |ln L_exact - ln L_binned|, the numbers
        of draws, of distinct samples and of those whose exact likelihood is not finite, the time, and for
        IMRPhenomXPHM-SpinTaylor ``spintaylor_end``), and a dict of
        arrays for ``exact.npz``: ``index`` (the distinct samples drawn, into ``samples.npz``), ``count`` (how many
        times each was drawn), ``log_likelihood_binned``, ``log_likelihood_exact`` and ``weights``, the normalised
        posterior weights of those samples under the exact likelihood (count times w).
    """
    from .rungs import PRECESSING_PARAMETERS

    t0 = time.perf_counter()
    run = Path(run)
    info = json.loads((run / "result.json").read_text())
    z = np.load(run / "samples.npz")
    p = np.asarray(z["weights"], float)
    draws = np.random.default_rng(seed).choice(len(p), n_draws, p=p / p.sum())
    index, count = np.unique(draws, return_counts=True)
    exact = exact or exact_likelihood(run, spintaylor_end=spintaylor_end)
    binned = np.asarray(z["log_likelihood"], float)[index]
    values = []
    for start in range(0, len(index), CHUNK):
        part = index[start:start + CHUNK]
        values.append(exact({k: np.asarray(z[k], float)[part] for k in PRECESSING_PARAMETERS}))
        if log is not None:
            log(f"{start + len(part)} of {len(index)} samples")
    ln_exact = np.concatenate(values)
    delta = ln_exact - binned
    ok = np.isfinite(delta)
    w, ln_mean, ln_mean_err, ess = _weights(count, delta)
    ln_z, ln_z_err = float(info["log_evidence"]), float(info["log_evidence_error"])
    summary = {"n_draws": n_draws, "n_distinct": len(index), "n_not_finite": int((~ok).sum()), "seed": seed,
               "ess_fraction": ess, "mean_delta": float(np.sum(count * delta, where=ok) / np.sum(count[ok])),
               "max_abs_delta": float(np.abs(delta[ok]).max()), "ln_mean_weight": ln_mean,
               "ln_mean_weight_error": ln_mean_err, "log_evidence": ln_z, "log_evidence_error": ln_z_err,
               "log_evidence_exact": ln_z + ln_mean, "log_evidence_exact_error": float(np.hypot(ln_z_err, ln_mean_err)),
               "time": time.perf_counter() - t0}
    if info.get("waveform") == "IMRPhenomXPHM-SpinTaylor":
        summary["spintaylor_end"] = _spintaylor_end(info, spintaylor_end)
    weights = count * w
    arrays = {"index": index, "count": count, "log_likelihood_binned": binned, "log_likelihood_exact": ln_exact,
              "weights": weights / weights.sum()}
    return summary, arrays


def _weights(count, delta):
    """The importance weights of distinct samples drawn ``count`` times each, from Delta = ln L_exact - ln L_binned
    (scaled so that the largest is 1, and 0 where ln L_exact is not finite), with ln mean(w), its error and the Kish
    ESS fraction."""
    n_draws = int(np.sum(count))
    ok = np.isfinite(delta)
    d = np.where(ok, delta, -np.inf)
    shift = d[ok].max()
    w = np.exp(d - shift)
    mean = np.sum(count * w) / n_draws
    sd = np.sqrt(np.sum(count * (w - mean) ** 2) / (n_draws - 1))
    ess = float(np.sum(count * w) ** 2 / (n_draws * np.sum(count * w ** 2)))
    return w, float(shift + np.log(mean)), float(sd / mean / np.sqrt(n_draws)), ess


def exact_evidence(run):
    """The evidence of a run under the exact likelihood, read back from its ``exact.npz`` (see ``reweight``): a dict
    of ``log_evidence_exact``, its error and ``ess_fraction``, or None if the run has not been reweighted."""
    run = Path(run)
    if not (run / "exact.npz").exists():
        return None
    info = json.loads((run / "result.json").read_text())
    with np.load(run / "exact.npz") as z:
        _, ln_mean, ln_mean_err, ess = _weights(z["count"], z["log_likelihood_exact"] - z["log_likelihood_binned"])
    return {"log_evidence_exact": float(info["log_evidence"]) + ln_mean,
            "log_evidence_exact_error": float(np.hypot(info["log_evidence_error"], ln_mean_err)), "ess_fraction": ess}


def reweight_catalogue(folder, events=None, n_draws=N_DRAWS, seed=0, log=print, spintaylor_end=None):
    """Reweight every run of a catalogue folder (``gwsl.catalogue``) that is done, or those of ``events``, skipping
    those already in ``<folder>/exact.json``, with the end of the SpinTaylor angles of each run or ``spintaylor_end``
    (see ``reweight``). Each run gets ``exact.npz`` (see ``reweight``), and ``exact.json``
    the summary of each event (or its error), written after each event.

    Returns:
        The contents of ``exact.json``.
    """
    folder = Path(folder)
    record = json.loads((folder / "catalogue.json").read_text())["events"]
    path = folder / "exact.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    names = [e for e, v in record.items() if v["status"] == "done" and (events is None or e in events
                                                                         or e.split("_")[0] in events)]
    for name in sorted(names):
        if name in out and "error" not in out[name]:
            continue
        run = Path(record[name]["path"])
        try:
            summary, arrays = reweight(run, n_draws, seed, spintaylor_end=spintaylor_end)
            np.savez(run / "exact.npz", **arrays)
        except Exception as error:                                  # noqa: BLE001 - one event must not stop the rest
            summary = {"error": repr(error)}
        out[name] = summary
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1) + "\n")
        tmp.replace(path)
        if log is not None:
            if "error" in summary:
                log(f"{name}: failed, {summary['error']}")
            else:
                log(f"{name}: ESS fraction {summary['ess_fraction']:.3f}, ln Z {summary['log_evidence']:.2f} -> "
                    f"{summary['log_evidence_exact']:.2f} +/- {summary['log_evidence_exact_error']:.2f}, "
                    f"max |Delta| {summary['max_abs_delta']:.2f}, {summary['n_distinct']} samples in "
                    f"{summary['time']:.0f} s")
    return out

