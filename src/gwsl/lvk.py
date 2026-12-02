"""The LVK posterior of an event, reweighted to the prior of one of our runs, to compare the two.

The dataset holds the posterior samples of one LVK analysis of each event (``lvk_posterior.parquet``). Their prior has
the form of ours (masses uniform in the detector-frame components, spins uniform in magnitude with isotropic directions,
an isotropic sky and orientation, a uniform time) but its own ranges, and for O4 a distance prior uniform in the source
frame rather than proportional to d_L^2 (see ``gwsl.prior.lvk_bounds``). Weighting each sample by pi_ours / pi_LVK, with
both priors normalised on their own supports and zero outside ours, gives the LVK posterior on our prior, and

    ln BF_ours = ln BF_LVK + ln mean(pi_ours / pi_LVK)

the LVK evidence (against noise) on our prior, which can be compared with ours. The time priors (a detector's or the
geocentre's arrival time, +-0.1 s) are flat across the posterior and not reweighted.
"""
import json

import numpy as np

C_KM_S = 299792.458
COSMOLOGIES = {"Planck15_LAL": (67.90, 0.3065)}          # bilby's Planck15_LAL: FlatLambdaCDM(H0=67.90, Om0=0.3065)
COLUMNS = {"M_c": "chirp_mass", "q": "mass_ratio", "a_1": "a_1", "a_2": "a_2", "tilt_1": "tilt_1", "tilt_2": "tilt_2",
           "phi_12": "phi_12", "phi_jl": "phi_jl", "theta_jn": "theta_jn", "d_L": "luminosity_distance", "ra": "ra",
           "dec": "dec", "psi": "psi", "geocent_time": "geocent_time"}
_TABLES = {}


def flat_lcdm(H0, Om0, z_max=30.0, n=400001):
    """The redshift, luminosity distance [Mpc], dV_c/dz [Mpc^3] and dd_L/dz on a fine grid, for a flat Lambda-CDM
    cosmology without radiation."""
    from scipy.integrate import cumulative_trapezoid

    z = np.concatenate([[0.0], np.geomspace(1e-8, z_max, n)])
    e = np.sqrt(Om0 * (1 + z) ** 3 + 1 - Om0)
    hubble = C_KM_S / H0
    d_c = hubble * cumulative_trapezoid(1 / e, z, initial=0.0)
    return z, (1 + z) * d_c, 4 * np.pi * hubble * d_c ** 2 / e, d_c + (1 + z) * hubble / e


def source_frame_log_density(d_L, cosmology, bounds):
    """The log density of a distance prior uniform in comoving volume and source-frame time,
    p(d_L) ∝ dV_c/dz / (1 + z) / (dd_L/dz), normalised on ``bounds``."""
    if cosmology not in _TABLES:
        z, d_l, dvdz, ddl = flat_lcdm(*COSMOLOGIES[cosmology])
        with np.errstate(divide="ignore"):
            _TABLES[cosmology] = (d_l[1:], np.log(dvdz / (1 + z) / ddl)[1:])
    d_l, log_p = _TABLES[cosmology]
    grid = np.linspace(*bounds, 20001)
    return np.interp(d_L, d_l, log_p) - np.log(np.trapezoid(np.exp(np.interp(grid, d_l, log_p)), grid))


def log_mass_density(M_c, q, mc_range, q_min):
    """The log density of masses uniform in the detector-frame components, normalised on ``mc_range`` x [q_min, 1]."""
    from scipy.integrate import quad

    norm = 0.5 * (mc_range[1] ** 2 - mc_range[0] ** 2) * quad(lambda u: (1 + u) ** 0.4 * u ** -1.2, q_min, 1)[0]
    return np.log(M_c) + 0.4 * np.log1p(q) - 1.2 * np.log(q) - np.log(norm)


def log_distance_density(d_L, kind, cosmology, bounds):
    """The log density of the distance prior, ``PowerLaw`` (d_L^2) or ``UniformSourceFrame``, normalised on ``bounds``."""
    if kind == "PowerLaw":
        return np.log(3 * d_L ** 2 / (bounds[1] ** 3 - bounds[0] ** 3))
    if kind == "UniformSourceFrame":
        return source_frame_log_density(d_L, cosmology, bounds)
    raise ValueError(f"no density for a distance prior {kind}")


def log_weights(samples, prior, lvk_bounds, lvk_form):
    """ln(pi_ours / pi_LVK) at the LVK samples (with our names), minus infinity outside our support. ``prior`` is the
    prior of our run as ``result.json`` records it."""
    (m_0, m_1), (d_0, d_1) = prior["M_c"], prior["d_L"]
    s = samples
    inside = ((s["M_c"] >= m_0) & (s["M_c"] <= m_1) & (s["q"] >= prior["q_min"]) & (s["d_L"] >= d_0) & (s["d_L"] <= d_1)
              & (s["a_1"] <= prior["a_max"]) & (s["a_2"] <= prior["a_max"]))
    ours = (log_mass_density(s["M_c"], s["q"], prior["M_c"], prior["q_min"]) - 2 * np.log(prior["a_max"])
            + log_distance_density(s["d_L"], "PowerLaw", None, prior["d_L"]))
    kind = lvk_form.get("d_L_prior") or "PowerLaw"
    lvk = (log_mass_density(s["M_c"], s["q"], lvk_bounds.M_c, lvk_bounds.q_min) - 2 * np.log(lvk_bounds.a_max)
           + log_distance_density(s["d_L"], kind, lvk_form.get("d_L_cosmology"), lvk_bounds.d_L))
    return np.where(inside, ours - lvk, -np.inf)


def reweighted(info):
    """The LVK posterior of the event of a run (its ``result.json``) on the prior of the run.

    Returns:
        A dict with the samples (our names, ``t_c`` relative to the trigger time [s]), their normalised ``weights``,
        the Kish effective sample size of the weights (``ess``), the LVK analysis (``analysis``), and the LVK
        evidence against noise on our prior (``log_bayes_factor``) and its error, or None where the LVK released no
        evidence or the dataset holds no LVK prior.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from scipy.special import logsumexp

    from .data import DATASET, event_folder
    from .prior import lvk_bounds, lvk_prior

    revision = info["data"].get("commit") or info["data"].get("revision")
    folder = event_folder(info["event"], revision)
    meta = json.loads((folder / "lvk_metadata.json").read_text())
    path = hf_hub_download(DATASET, f"events/{info['event']}/lvk_posterior.parquet", repo_type="dataset",
                           revision=revision)
    table = pq.read_table(path, columns=list(COLUMNS.values()))
    samples = {k: np.asarray(table[c].to_numpy(), float) for k, c in COLUMNS.items()}
    samples["t_c"] = samples.pop("geocent_time") - info["analysis"]["trigger_time"]
    bounds = lvk_bounds(meta["priors"], meta["settings"]["trigger_time"])
    form = lvk_prior(meta["priors"], bounds)
    log_w = log_weights(samples, info["analysis"]["prior"], bounds, form)
    if not np.isfinite(log_w).any():
        raise ValueError(f"no LVK sample of {info['event']} is inside the prior of the run")
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    ln_bf = meta.get("ln_bayes_factor") if form["source"] == "LVK" else None     # no LVK prior: no evidence on ours
    return {"samples": samples, "weights": w, "ess": float(1 / np.sum(w ** 2)), "analysis": meta["analysis"],
            "log_bayes_factor": None if ln_bf is None else float(ln_bf + logsumexp(log_w) - np.log(len(log_w))),
            "log_bayes_factor_error": meta.get("ln_evidence_error")}
