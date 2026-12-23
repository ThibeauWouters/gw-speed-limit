import json

import numpy as np

from gwsl.pp import PARAMETERS, SCORED, credible_level, score


def fake_set(root, n, width, rng, waveform=None):
    """Injections whose posteriors are Gaussians of the given width about a noisy estimate of unit error."""
    parameters = SCORED[waveform] if waveform else PARAMETERS
    for i in range(n):
        truth = {k: rng.normal() for k in parameters}
        path = root / f"inj{i:03d}"
        path.mkdir(parents=True)
        info = {"injection": {"parameters": truth}, **({"waveform": waveform} if waveform else {})}
        (path / "result.json").write_text(json.dumps(info))
        samples = {k: truth[k] + rng.normal() + width * rng.standard_normal(2000) for k in parameters}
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


def test_the_parameters_scored_are_those_of_the_waveform_of_the_runs(tmp_path):
    rng = np.random.default_rng(4)
    for waveform in ("IMRPhenomD_NRTidalv2", "IMRPhenomXPHM-SpinTaylor"):
        fake_set(tmp_path / waveform, 20, 1.0, rng, waveform)
        assert list(score(tmp_path / waveform, plot=False)["p"]) == SCORED[waveform]
    # a binary neutron star at the sky position of its host galaxy, which its runs record
    for run in (tmp_path / "IMRPhenomD_NRTidalv2").glob("inj*/result.json"):
        run.write_text(json.dumps({**json.loads(run.read_text()), "analysis": {"prior": {"ra": 3.4, "dec": -0.4}}}))
    scored = list(score(tmp_path / "IMRPhenomD_NRTidalv2", plot=False)["p"])
    assert scored == [k for k in SCORED["IMRPhenomD_NRTidalv2"] if k not in ("ra", "dec")]
