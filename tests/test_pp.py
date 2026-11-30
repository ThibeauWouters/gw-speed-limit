import json

import numpy as np

from gwsl.pp import PARAMETERS, credible_level, score


def fake_set(root, n, width, rng):
    """Injections whose posteriors are Gaussians of the given width about a noisy estimate of unit error."""
    for i in range(n):
        truth = {k: rng.normal() for k in PARAMETERS}
        path = root / f"inj{i:03d}"
        path.mkdir(parents=True)
        (path / "result.json").write_text(json.dumps({"injection": {"parameters": truth}}))
        samples = {k: truth[k] + rng.normal() + width * rng.standard_normal(2000) for k in PARAMETERS}
        np.savez(path / "samples.npz", weights=np.ones(2000), **samples)


def test_the_credible_level_is_the_weighted_fraction_below_the_truth():
    assert credible_level(np.array([0.0, 1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0, 4.0]), 1.5) == 0.25


def test_calibrated_posteriors_pass_and_too_narrow_ones_fail(tmp_path):
    rng = np.random.default_rng(3)
    fake_set(tmp_path / "calibrated", 100, 1.0, rng)
    fake_set(tmp_path / "narrow", 100, 0.5, rng)
    good, bad = score(tmp_path / "calibrated", plot=False), score(tmp_path / "narrow", plot=False)
    assert good["n"] == 100 and good["passed"] and not bad["passed"]
    assert all(0.8 < c < 1.0 for c in good["coverage"]["90"].values())
