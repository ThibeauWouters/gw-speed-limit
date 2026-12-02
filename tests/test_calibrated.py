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


def test_the_precessing_likelihoods_are_marginalised_over_the_calibration():
    from gwsl.detectors import OMEGA_EARTH
    from gwsl.likelihood import precessing_likelihood
    from gwsl.relbin import _pieces, precessing_binned_likelihood

    fiducial = {"M_c": 30.0, "q": 0.8, "a_1": 0.4, "a_2": 0.2, "tilt_1": 1.0, "tilt_2": 2.0, "phi_12": 1.0, "phi_jl": 2.0,
                "theta_jn": 2.5, "d_L": 400.0, "ra": 1.9, "dec": -1.2, "psi": 1.0, "t_c": 0.02}
    p = {k: jnp.asarray(v) for k, v in fiducial.items()}
    fd = synthetic_data()
    f = jnp.asarray(fd.f)
    h, t_plus, t_cross = _pieces(p, f, 20.0)
    data = {}
    for det in ("H1", "L1"):
        f_plus, f_cross, delay = response(detector(det), p["ra"], p["dec"], p["psi"],
                                          sidereal_time(TRIGGER) + OMEGA_EARTH * p["t_c"])
        shift = jnp.exp(-2j * jnp.pi * f * (TRIGGER - fd.t_start + p["t_c"] + delay))
        data[det] = fd.data[det] + np.asarray(jnp.sum(h * (f_plus * t_plus + f_cross * t_cross), axis=0) / p["d_L"] * shift)
    fd = FrequencyData(fd.f, fd.df, data, fd.psd, fd.t_start)
    plain = float(precessing_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, n_phase=64)(p))
    narrow = float(precessing_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, n_phase=64, calibration=prior(1e-6))(p))
    assert abs(narrow - plain) < 1e-5
    cal = prior(0.05, mu=0.01)
    exact = float(precessing_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, n_phase=64, calibration=cal)(p))
    binned = precessing_binned_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, fiducial, epsilon=0.1, n_phase=64,
                                          single=True, calibration=cal)
    assert abs(exact - plain) > 0.1                                # the calibration matters here
    assert abs(float(binned(p)) - exact) < 0.02
