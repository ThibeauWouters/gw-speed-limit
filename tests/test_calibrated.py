import jax.numpy as jnp
import numpy as np
from test_relbin import TRIGGER, P, arrival_times, synthetic_data

from gwsl.data import FrequencyData
from gwsl.detectors import detector, project, response, sidereal_time
from gwsl.likelihood import calibrated_likelihood, phase_marginalised_likelihood
from gwsl.relbin import float32_binned_likelihood
from gwsl.waveforms import WAVEFORMS

NODES = np.geomspace(20.0, 896.0, 10)


def prior(sigma, mu=0.0):
    return {det: {"f": NODES, "mu_A": np.full(10, mu), "sigma_A": np.full(10, sigma), "mu_phi": np.full(10, -mu),
                  "sigma_phi": np.full(10, sigma)} for det in ("H1", "L1")}


def with_signal():
    fd = synthetic_data()
    h_plus, h_cross = WAVEFORMS["IMRPhenomD"](jnp.asarray(fd.f), P, 20.0)
    data = {}
    for det in ("H1", "L1"):
        f_plus, f_cross, delay = response(detector(det), P["ra"], P["dec"], P["psi"], sidereal_time(TRIGGER))
        data[det] = fd.data[det] + np.asarray(project(jnp.asarray(fd.f), h_plus, h_cross, f_plus, f_cross,
                                                      TRIGGER - fd.t_start + P["t_c"] + delay))
    return FrequencyData(fd.f, fd.df, data, fd.psd, fd.t_start)


def test_a_narrow_calibration_prior_about_zero_leaves_the_likelihood_unchanged():
    fd = with_signal()
    p = {k: jnp.asarray(v) for k, v in P.items()}
    plain = float(phase_marginalised_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0)(p))
    narrow = float(calibrated_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, prior(1e-6))(p))
    assert abs(narrow - plain) < 1e-6
    wide = float(calibrated_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, prior(0.05))(p))
    assert wide != narrow


def test_the_binned_calibrated_likelihood_agrees_with_the_exact_one_near_a_signal():
    fd = with_signal()
    cal = prior(0.05, mu=0.01)
    exact = calibrated_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, cal)
    binned = float32_binned_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, P, arrival_times(P, fd), calibration=cal)
    p = {k: jnp.asarray(v) for k, v in P.items()}
    near = {**p, "M_c": p["M_c"] + 0.1, "chi_1": p["chi_1"] + 0.05, "t_c": p["t_c"] + 5e-4, "d_L": p["d_L"] * 0.8}
    for q in (p, near):
        assert abs(float(binned(q)) - float(exact(q))) < 0.05
