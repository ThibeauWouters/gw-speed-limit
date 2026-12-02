"""The exact reweighting of a run (gwsl.reweight), with a stand-in for the exact likelihood."""
import json

import numpy as np

from gwsl.reweight import reweight
from gwsl.rungs import PRECESSING_PARAMETERS


def _run(tmp_path, n=2000):
    rng = np.random.default_rng(1)
    samples = {k: rng.normal(size=n) for k in PRECESSING_PARAMETERS}
    weights = rng.random(n)
    np.savez(tmp_path / "samples.npz", weights=weights / weights.sum(), log_likelihood=rng.normal(10, 2, n), **samples)
    (tmp_path / "result.json").write_text(json.dumps({"log_evidence": 5.0, "log_evidence_error": 0.1}))
    return tmp_path


def test_constant_offset(tmp_path):
    """An exact likelihood that differs by a constant leaves the posterior as it is and moves ln Z by that constant."""
    run = _run(tmp_path)
    z = np.load(run / "samples.npz")
    exact = lambda p: np.interp(p["M_c"], z["M_c"][np.argsort(z["M_c"])], z["log_likelihood"][np.argsort(z["M_c"])]) + 0.7
    summary, arrays = reweight(run, n_draws=500, exact=exact)
    assert np.isclose(summary["ess_fraction"], 1.0)
    assert np.isclose(summary["log_evidence_exact"], 5.7)
    assert np.isclose(summary["ln_mean_weight_error"], 0.0)
    assert arrays["count"].sum() == 500
    assert np.allclose(arrays["weights"], arrays["count"] / 500)


def test_weights(tmp_path):
    """The weights are exp(ln L_exact - ln L_binned) times the multiplicity of each sample, and ln Z_exact is ln Z plus
    the log of their mean over the draws; a sample whose exact likelihood is not finite gets no weight."""
    run = _run(tmp_path)
    z = np.load(run / "samples.npz")
    order = np.argsort(z["M_c"])
    delta = np.random.default_rng(2).normal(0, 0.3, len(order))
    delta[0] = -np.inf
    lookup = lambda p: np.searchsorted(z["M_c"][order], p["M_c"])
    exact = lambda p: z["log_likelihood"][order][lookup(p)] + delta[lookup(p)]
    summary, arrays = reweight(run, n_draws=800, exact=exact)
    d = arrays["log_likelihood_exact"] - arrays["log_likelihood_binned"]
    w = arrays["count"] * np.where(np.isfinite(d), np.exp(d), 0.0)
    assert np.allclose(arrays["weights"], w / w.sum())
    assert np.isclose(summary["log_evidence_exact"], 5.0 + np.log(w.sum() / 800))
    assert np.isclose(summary["ess_fraction"], w.sum() ** 2 / (800 * np.sum(arrays["count"] * np.exp(2 * np.where(
        np.isfinite(d), d, -np.inf)))))
