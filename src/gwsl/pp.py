"""The P-P test: are the posteriors calibrated?

For each injection of a set (see ``gwsl.injections``), the credible level of the true value of a parameter is the
posterior probability that the parameter is below it. If the posteriors are calibrated, these levels are uniformly
distributed over the set, for every parameter, so that the fraction of injections whose true value falls within the
central x% credible interval is x%. We test this with a Kolmogorov-Smirnov test of the levels of each parameter
against the uniform distribution, and combine the p-values of the ten parameters with Fisher's method. The test is
passed if the combined p-value is at least ``P_MIN``.

A set is analysed by ``run_set``, which keeps the runs next to those of the event, with ``inj<i>`` in place of
``seed<seed>``, and is scored by ``score``:

    <out>/<event>/<waveform>/injections.json                    the set: the kept draws, and the record of all draws
    <out>/<event>/<waveform>/<rung>/<hardware>/inj000/...       the run of the first injection
    <out>/<event>/<waveform>/<rung>/<hardware>/pp.{json,pdf}    the score and the P-P plot
"""
import json
from pathlib import Path

import numpy as np

from .injections import SEED, SNR_MIN, draw_set, rebuild
from .run import WAVEFORM, Stream, analyse, folder, get_event, save

PARAMETERS = ["M_c", "q", "chi_1", "chi_2", "d_L", "iota", "ra", "dec", "psi", "t_c"]
P_MIN = 0.01           # the smallest combined p-value with which the test is passed


def make_set(event, n, out, snr_min=SNR_MIN, seed=SEED, log=print):
    """Draw a set of ``n`` injections for an event and write it to ``<out>/<event>/<waveform>/injections.json``.

    Returns:
        The path of the file.
    """
    event, _ = get_event(event)
    kept, draws = draw_set(event, n, snr_min, seed, log)
    path = Path(out) / event.name / WAVEFORM / "injections.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"event": event.name, "waveform": WAVEFORM, "seed": seed, "snr_min": snr_min, "n_draws": len(draws),
              "acceptance": len(kept) / len(draws), "injections": kept, "draws": draws}
    path.write_text(json.dumps(record, indent=1) + "\n")
    return path


def run_set(event, out, rung, only=None, log=print, **settings):
    """Analyse the injections of a set (all of them, or those numbered in ``only``) and save each run.

    Each injection is analysed with seed 1, as the event would be, and its record (the draw, its parameters and its
    signal-to-noise ratios) is saved with the run. The injections run one after the other in this process, which
    compiles its functions for the first and reuses them for the others; the times of the process and of each
    injection (see ``gwsl.run.Stream``) are written to ``stream.json`` next to the runs, and returned.
    """
    stream = Stream()
    event, _ = get_event(event)
    path = Path(out) / event.name / WAVEFORM / "injections.json"
    injections = json.loads(path.read_text())["injections"]
    for i, record in enumerate(injections):
        if only is not None and i not in only:
            continue
        clock = stream.event()
        result, info = analyse(rebuild(event, record), seed=1, rung=rung, log=None, **settings)
        info["injection"] = {"number": i, "set": str(path), **record}
        target = folder(out, event.name, 1, WAVEFORM, rung, info["hardware"]["label"]).with_name(f"inj{i:03d}")
        save(result, info, out, target, clock=clock)
        if log is not None:
            log(f"injection {i}: ln Z {result.log_evidence:.2f}, search SNR {record['snr_search']:.1f}, "
                f"{info['time_total']:.2f} s analysis, {info['time_wall']:.2f} s wall, "
                f"{info['n_jax_compiles']} compilations")
    if stream.events:            # the times of the process, next to the runs
        (target.parent / "stream.json").write_text(json.dumps(stream.summary(), indent=1) + "\n")
    return stream.summary()


def credible_level(x, w, truth):
    """The posterior probability that a parameter is below its true value, from weighted samples."""
    return float(np.sum(w[x < truth]) / np.sum(w))


def levels(root):
    """The credible levels of the true parameters of every injection under ``root`` (one folder of hardware)."""
    out = []
    for run in sorted(Path(root).glob("inj*/result.json")):
        truth = json.loads(run.read_text())["injection"]["parameters"]
        with np.load(run.parent / "samples.npz") as z:
            out.append([credible_level(z[k], z["weights"], truth[k]) for k in PARAMETERS])
    return np.array(out)


def score(root, plot=True):
    """Score the injections under ``root``: the KS p-value of each parameter, Fisher's combined p-value, and the
    fraction of true values within the central 50% and 90% credible intervals. Writes ``pp.json`` (and the P-P plot
    ``pp.pdf``) to ``root``, and returns the score."""
    from scipy.stats import combine_pvalues, kstest

    x = levels(root)
    p = {k: float(kstest(x[:, j], "uniform").pvalue) for j, k in enumerate(PARAMETERS)}
    coverage = {f"{c}": {k: float(np.mean(np.abs(x[:, j] - 0.5) < c / 200)) for j, k in enumerate(PARAMETERS)}
                for c in (50, 90)}
    combined = float(combine_pvalues(list(p.values()), method="fisher").pvalue)
    result = {"n": len(x), "p": p, "p_combined": combined, "passed": combined >= P_MIN, "coverage": coverage}
    Path(root, "pp.json").write_text(json.dumps(result, indent=2) + "\n")
    if plot:
        pp_plot(x, result, Path(root, "pp.pdf"))
    return result


def pp_plot(x, result, path):
    """The P-P plot: for each parameter, the fraction of injections whose credible level is below c, against c, with
    the 90% band of a uniform distribution of the same number of injections."""
    import matplotlib.pyplot as plt
    from scipy.stats import binom

    from .cards import LABELS
    from .plotting import C, use_style

    use_style()
    n = len(x)
    c = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    lo, hi = binom.ppf(0.05, n, c) / n, binom.ppf(0.95, n, c) / n
    ax.fill_between(c, lo, hi, color=C["reference"], alpha=0.25, lw=0)
    colours = plt.get_cmap("plasma")(np.linspace(0, 0.85, len(PARAMETERS)))
    for j, k in enumerate(PARAMETERS):
        ax.plot(c, np.mean(x[:, j][None, :] <= c[:, None], axis=1), color=colours[j], lw=1,
                label=f"{LABELS[k].split(' [')[0]} ({result['p'][k]:.2f})")
    ax.plot([0, 1], [0, 1], color=C["truth"], lw=0.6, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="credible level", ylabel="fraction of injections")
    ax.set_title(f"{n} injection{'' if n == 1 else 's'}, combined $p$ = {result['p_combined']:.3f}", fontsize="medium")
    ax.legend(fontsize="x-small", loc="upper left", frameon=False)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(Path(path).with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
