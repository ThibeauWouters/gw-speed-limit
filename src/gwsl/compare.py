"""A run of a catalogue against the LVK's posterior of its event.

Both posteriors are compared on the prior of our run: the LVK samples are weighted by pi_ours / pi_LVK
(``gwsl.lvk.log_weights``, zero outside our support), and 5000 draws of each are compared one headline parameter at a
time (``PARAMS``) by the Jensen-Shannon divergence of their kernel density estimates (``js_divergence``, in bits).

For a run reweighted to the exact likelihood (``gwsl.reweight``, ``exact.npz``) the headline JSD is that of the draws
under the exact likelihood (``jsd_after``); ``jsd_before`` is that of the posterior of the run as the sampler saw it.
The floor is the JSD between two disjoint halves of the reweighted LVK samples. All draws are those of
``numpy.random.default_rng(0).choice`` (the halves: a permutation by ``default_rng(1)``, draws by ``default_rng(2)`` and
``(3)``), so the comparison of a run is deterministic.

The evidence is compared too: ``dlnz`` = ln Z_exact on the LVK prior - ln BF_LVK, where our evidence is taken to the
LVK prior by ln E_ours-post,exact[pi_LVK / pi_ours], both priors normalised on their own supports. The LVK prior is
uniform in detector-frame component masses on its (M_c, q) box, cut by its constraints on mass_1 and mass_2 and
renormalised (as bilby does), with spins uniform in magnitude up to a_max and isotropic, and its distance prior; the
rest (sky, orientation, polarisation, time) is the same in both and cancels. None where the dataset holds no LVK prior
or the LVK released no evidence.
"""
import json
import re
from pathlib import Path

import numpy as np

PARAMS = ["M_c", "q", "chi_eff", "chi_p", "d_L", "theta_jn", "ra", "dec"]
SAMPLE_KEYS = ("M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "d_L", "theta_jn", "ra", "dec")
LVK_COLUMNS = {"M_c": "chirp_mass", "q": "mass_ratio", "a_1": "a_1", "a_2": "a_2", "tilt_1": "tilt_1",
               "tilt_2": "tilt_2", "chi_eff": "chi_eff", "chi_p": "chi_p", "d_L": "luminosity_distance",
               "theta_jn": "theta_jn", "ra": "ra", "dec": "dec", "log_likelihood": "log_likelihood"}
WRAP = {"ra": 2 * np.pi}
EDGES = {"q": (None, 1.0), "chi_eff": (-1.0, 1.0), "chi_p": (0.0, 1.0), "theta_jn": (0.0, np.pi),
         "dec": (-np.pi / 2, np.pi / 2)}
N_DRAWS = 5000              # draws of each posterior
N_GRID = 1000               # points of the grid of the densities
JSD_LEVEL = 0.05            # bits: a headline JSD above this flags the run (50 millibits)
ESS_LEVEL = 1000            # the reweighted LVK samples flag the event below this Kish ESS


# ------------------------------------------------------------------------------------------------ the metric
def _density_on(x, grid, name):
    """The Gaussian KDE (Scott's bandwidth) of x on grid, mirrored at the physical bounds that the draws come within
    10 bandwidths of, and with copies shifted by +-2 pi for ra."""
    from scipy.stats import gaussian_kde

    kde = gaussian_kde(x)
    bw = np.sqrt(kde.covariance[0, 0])
    d = kde(grid)
    if name in WRAP:
        d = d + kde(grid - WRAP[name]) + kde(grid + WRAP[name])
    else:
        lo, hi = EDGES.get(name, (None, None))
        if lo is not None and x.min() - lo < 10 * bw:
            d = d + kde(2 * lo - grid)
        if hi is not None and hi - x.max() < 10 * bw:
            d = d + kde(2 * hi - grid)
    return d


def js_divergence(x, y, name):
    """The Jensen-Shannon divergence [bits] between the densities of two sets of draws of the parameter ``name``, on
    1000 points spanning both: (KL(p|m) + KL(q|m)) / 2 with m = (p + q) / 2."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if name in WRAP:
        x, y = np.mod(x, WRAP[name]), np.mod(y, WRAP[name])
    both = np.concatenate([x, y])
    grid = np.linspace(both.min(), both.max(), N_GRID)
    p, r = _density_on(x, grid, name), _density_on(y, grid, name)
    p, r = p / p.sum(), r / r.sum()
    m = (p + r) / 2

    def kl(a):
        ok = (a > 0) & (m > 0)
        return float(np.sum(a[ok] * np.log2(a[ok] / m[ok])))

    return max(0.5 * kl(p) + 0.5 * kl(r), 0.0)


def largest(jsd):
    """The largest of a dict of JSDs and its parameter."""
    worst = max(jsd, key=jsd.get)
    return jsd[worst], worst


def effective_spins(q, a_1, a_2, tilt_1, tilt_2):
    """chi_eff and the single-spin chi_p, as in the LVK releases."""
    chi_eff = (a_1 * np.cos(tilt_1) + q * a_2 * np.cos(tilt_2)) / (1 + q)
    chi_p = np.maximum(a_1 * np.sin(tilt_1), (4 * q + 3) / (4 + 3 * q) * q * a_2 * np.sin(tilt_2))
    return chi_eff, chi_p


# ------------------------------------------------------------------------------------------------ the draws
def samples(run):
    """The samples of a run (``samples.npz``) with chi_eff and chi_p, and their normalised posterior weights."""
    z = np.load(Path(run) / "samples.npz")
    s = {k: np.asarray(z[k], float) for k in SAMPLE_KEYS}
    s["chi_eff"], s["chi_p"] = effective_spins(s["q"], s["a_1"], s["a_2"], s["tilt_1"], s["tilt_2"])
    w = np.asarray(z["weights"], float)
    return s, w / w.sum()


def exact_draws(run, s=None):
    """5000 draws of the posterior of a run under the exact likelihood (``exact.npz``), or of its own posterior if it
    has not been reweighted: a dict of the headline parameters."""
    run = Path(run)
    if s is None:                       # the rows of the posterior alone, from card.npz where the run has one
        from .posterior import read

        x, w, exact = read(run, SAMPLE_KEYS)
        x["chi_eff"], x["chi_p"] = effective_spins(x["q"], x["a_1"], x["a_2"], x["tilt_1"], x["tilt_2"])
        pick = np.random.default_rng(0).choice(len(w), N_DRAWS, p=w if exact else w / w.sum())
        return {k: x[k][pick] for k in PARAMS}
    if (run / "exact.npz").exists():
        e = np.load(run / "exact.npz")
        pick = e["index"][np.random.default_rng(0).choice(len(e["index"]), N_DRAWS, p=e["weights"])]
    else:
        _, w = samples(run)
        pick = np.random.default_rng(0).choice(len(w), N_DRAWS, p=w)
    return {k: s[k][pick] for k in PARAMS}


def lvk(info):
    """The LVK posterior samples of the event of a run (its ``result.json``) from the dataset, with our names, its
    prior's bounds and form (``gwsl.prior.lvk_bounds``, ``lvk_prior``) and the LVK metadata."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from .data import DATASET, event_folder
    from .prior import lvk_bounds, lvk_prior

    revision = info["data"].get("commit") or info["data"].get("revision")
    meta = json.loads((event_folder(info["event"], revision) / "lvk_metadata.json").read_text())
    path = hf_hub_download(DATASET, f"events/{info['event']}/lvk_posterior.parquet", repo_type="dataset",
                           revision=revision)
    table = pq.read_table(path, columns=list(LVK_COLUMNS.values()))
    s = {k: np.asarray(table[c].to_numpy(), float) for k, c in LVK_COLUMNS.items()}
    bounds = lvk_bounds(meta["priors"], meta["settings"]["trigger_time"])
    return s, bounds, lvk_prior(meta["priors"], bounds), meta


# ------------------------------------------------------------------------------------------------ the evidence
def _constraint_bounds(text):
    lo = re.search(r"minimum=([-\d.eE+]+)", text)
    hi = re.search(r"maximum=([-\d.eE+]+)", text)
    return float(lo.group(1)), float(hi.group(1))


def _constraints_ok(M_c, q, constraints):
    m_1 = M_c * (1 + q) ** 0.2 * q ** -0.6
    masses = {"mass_1": m_1, "mass_2": q * m_1}
    ok = np.ones(np.shape(M_c), bool)
    for name, m in masses.items():
        if name in constraints:
            lo, hi = _constraint_bounds(constraints[name])
            ok &= (m >= lo) & (m <= hi)
    return ok


def constraint_fraction(mc_range, q_min, constraints, n=1500):
    """The fraction of the mass prior on its (M_c, q) box inside the constraints on mass_1 and mass_2."""
    if not constraints:
        return 1.0
    mc = np.linspace(*mc_range, n)
    q = np.linspace(q_min, 1.0, n)
    M, Q = np.meshgrid(mc, q, indexing="ij")
    rho = M * (1 + Q) ** 0.4 * Q ** -1.2
    inside = _constraints_ok(M, Q, constraints)
    return float(np.trapezoid(np.trapezoid(rho * inside, q, axis=1), mc) / np.trapezoid(np.trapezoid(rho, q, axis=1), mc))


def _log_prior_ours(s, prior):
    from .lvk import log_distance_density, log_mass_density

    (m_0, m_1), (d_0, d_1) = prior["M_c"], prior["d_L"]
    inside = ((s["M_c"] >= m_0) & (s["M_c"] <= m_1) & (s["q"] >= prior["q_min"]) & (s["d_L"] >= d_0) & (s["d_L"] <= d_1)
              & (s["a_1"] <= prior["a_max"]) & (s["a_2"] <= prior["a_max"]))
    ln = (log_mass_density(s["M_c"], s["q"], prior["M_c"], prior["q_min"]) - 2 * np.log(prior["a_max"])
          + log_distance_density(s["d_L"], "PowerLaw", None, prior["d_L"]))
    return np.where(inside, ln, -np.inf)


def _log_prior_lvk(s, bounds, form, f_in):
    from .lvk import log_distance_density, log_mass_density

    (m_0, m_1), (d_0, d_1) = bounds.M_c, bounds.d_L
    inside = ((s["M_c"] >= m_0) & (s["M_c"] <= m_1) & (s["q"] >= bounds.q_min) & (s["d_L"] >= d_0) & (s["d_L"] <= d_1)
              & (s["a_1"] <= bounds.a_max) & (s["a_2"] <= bounds.a_max)
              & _constraints_ok(s["M_c"], s["q"], form.get("mass_constraints") or {}))
    ln = (log_mass_density(s["M_c"], s["q"], bounds.M_c, bounds.q_min) - np.log(f_in) - 2 * np.log(bounds.a_max)
          + log_distance_density(s["d_L"], form.get("d_L_prior") or "PowerLaw", form.get("d_L_cosmology"), bounds.d_L))
    return np.where(inside, ln, -np.inf)


# ------------------------------------------------------------------------------------------------ a run
def compare_run(run, entry=None, exact=None):
    """A run (its folder) against the LVK posterior of its event.

    Args:
        run: the folder of the run.
        entry: its record in ``catalogue.json`` (for the SNR, the timings and the flags of the catalogue), if any.
        exact: its summary in ``exact.json`` (``gwsl.reweight``), if it has been reweighted.

    Returns:
        A dict: the LVK analysis and the precession of its waveform, the Kish ESS of the reweighted LVK samples
        (``lvk_ess``), the floor (``floor_max``), our and the LVK's chirp-mass ranges, the flags (``jsd`` for a
        headline JSD above 0.05 bits before the exact reweighting, ``lvk_low_ess``, ``mc_rail`` for over 1% of our
        posterior in the outer 1% of our M_c range, and those of the catalogue), ``jsd_before`` and, for a reweighted
        run, ``jsd_after`` (dicts by parameter, with their largest and its parameter), ``ess_fraction``,
        ``log_evidence_exact`` and ``dlnz``.
    """
    from scipy.special import logsumexp

    from .lvk import log_weights

    run = Path(run)
    entry = entry or {}
    info = json.loads((run / "result.json").read_text())
    prior = {k: info["analysis"]["prior"][k] for k in ("M_c", "q_min", "a_max", "d_L")}
    s, w = samples(run)
    x = {k: s[k][np.random.default_rng(0).choice(len(w), N_DRAWS, p=w)] for k in PARAMS}

    lv, bounds, form, meta = lvk(info)
    log_w = log_weights(lv, prior, bounds, form)
    n = len(log_w)
    if not np.isfinite(log_w).any():
        raise ValueError("no LVK sample inside our prior")
    wl = np.exp(log_w - log_w.max())
    wl /= wl.sum()
    y = {k: lv[k][np.random.default_rng(0).choice(n, N_DRAWS, p=wl)] for k in PARAMS}
    perm = np.random.default_rng(1).permutation(n)
    halves = []
    for seed, h in ((2, perm[: n // 2]), (3, perm[n // 2:])):
        wh = wl[h]
        halves.append(h[np.random.default_rng(seed).choice(len(h), N_DRAWS, p=wh / wh.sum())] if wh.sum() > 0 else None)
    jsd = {k: js_divergence(x[k], y[k], k) for k in PARAMS}
    floor = {k: js_divergence(lv[k][halves[0]], lv[k][halves[1]], k) 
             if halves[0] is not None and halves[1] is not None else np.nan for k in PARAMS}

    m_0, m_1 = prior["M_c"]
    edge = 0.01 * (m_1 - m_0)
    rail = max(float(w[s["M_c"] < m_0 + edge].sum()), float(w[s["M_c"] > m_1 - edge].sum()))
    ess = float(1 / np.sum(wl ** 2))
    jsd_max, worst = largest(jsd)
    flags = [f for f, on in (("jsd", jsd_max > JSD_LEVEL), ("lvk_low_ess", ess < ESS_LEVEL), ("mc_rail", rail > 0.01))
             if on]
    flags = list(dict.fromkeys(flags + list(entry.get("flags") or [])))
    out = {"event": info["event"], "release": meta["release"], "lvk_analysis": meta["analysis"],
           "lvk_precession": "SpinTaylor (320)" if "SpinTaylor" in meta["analysis"] else "MSA (223, default)",
           "lvk_ln_bf": meta.get("ln_bayes_factor"), "snr": entry.get("snr"), "lvk_ess": ess,
           "floor_max": float(np.nanmax(list(floor.values()))), "mc_prior": [m_0, m_1], "lvk_mc": list(bounds.M_c),
           "flags": " ".join(flags), "jsd_before": jsd, "jsd_before_max": jsd_max, "jsd_before_worst": worst,
           "time_total": entry.get("time_total"), "path": entry.get("path", str(run))}
    if exact is None or "error" in exact:
        out["exact_error"] = None if exact is None else exact["error"]
        return out

    e = np.load(run / "exact.npz")
    index, we = e["index"], e["weights"]
    xa = exact_draws(run, s)
    out["jsd_after"] = {k: js_divergence(xa[k], y[k], k) for k in PARAMS}
    out["jsd_after_max"], out["jsd_after_worst"] = largest(out["jsd_after"])
    out.update({k: exact[k] for k in ("ess_fraction", "log_evidence_exact", "log_evidence_exact_error")})
    out["dlnz"] = None
    ln_bf = meta.get("ln_bayes_factor")
    if form["source"] == "LVK" and ln_bf is not None:
        f_in = constraint_fraction(bounds.M_c, bounds.q_min, form.get("mass_constraints") or {})
        sx = {k: s[k][index] for k in ("M_c", "q", "a_1", "a_2", "d_L")}
        ratio = _log_prior_lvk(sx, bounds, form, f_in) - _log_prior_ours(sx, prior)
        out["dlnz"] = exact["log_evidence_exact"] + float(logsumexp(ratio, b=we)) - ln_bf
    return out


def _one(item):
    event, run, entry, exact = item
    try:
        return event, compare_run(run, entry, exact)
    except Exception as error:                                     # noqa: BLE001 - one event must not stop the rest
        return event, {"event": event, "error": repr(error)}


def compare_catalogue(folder, root=".", events=None, jobs=1, log=print):
    """Compare every run of a catalogue folder that is done (or those of ``events``) with the LVK, in ``jobs``
    processes, and write ``<folder>/comparison.json`` (``{event: compare_run(...)}``, or ``{"error": ...}``).
    The paths in ``catalogue.json`` are relative to ``root``, the folder the catalogue was run from."""
    folder, root = Path(folder), Path(root)
    record = json.loads((folder / "catalogue.json").read_text())["events"]
    exact = json.loads((folder / "exact.json").read_text()) if (folder / "exact.json").exists() else {}
    todo = [(e, root / v["path"], v, exact.get(e)) for e, v in sorted(record.items())
            if v["status"] == "done" and (events is None or e in events)]
    if jobs > 1:
        from multiprocessing import get_context

        with get_context("spawn").Pool(jobs) as pool:
            rows = dict(pool.map(_one, todo, chunksize=1))
    else:
        rows = dict(map(_one, todo))
    for e, r in rows.items():
        if log is not None:
            log(f"{e}: " + (r["error"] if "error" in r else
                            f"JSD {r['jsd_before_max']:.4f} -> {r.get('jsd_after_max', float('nan')):.4f}"))
    (folder / "comparison.json").write_text(json.dumps(rows, indent=1, default=float) + "\n")
    return rows
