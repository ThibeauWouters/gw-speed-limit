import jax.numpy as jnp
import numpy as np

from gwsl.data import FrequencyData
from gwsl.detectors import detector, project, response, sidereal_time
from gwsl.likelihood import phase_marginalised_likelihood, precessing_likelihood
from gwsl.relbin import bin_edges, binned_likelihood, float32_binned_likelihood, precessing_binned_likelihood
from gwsl.waveforms import WAVEFORMS

TRIGGER = 1126259462.391


def synthetic_data():
    rng = np.random.default_rng(0)
    df, f = 0.25, np.arange(80, 3585) * 0.25
    psd = 1e-46 * (1 + (50 / f) ** 4 + (f / 300) ** 2)
    noise = {det: np.sqrt(psd / (4 * df)) * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) for det in ("H1", "L1")}
    return FrequencyData(f, df, noise, {"H1": psd, "L1": psd}, TRIGGER - 2.0)


def arrival_times(p, fd):
    gmst = sidereal_time(TRIGGER)
    return {d: TRIGGER - fd.t_start + p["t_c"] + float(response(detector(d), p["ra"], p["dec"], p["psi"], gmst)[2])
            for d in ("H1", "L1")}


P = {"M_c": 30.0, "q": 0.8, "chi_1": 0.1, "chi_2": -0.2, "d_L": 400.0, "iota": 2.5, "ra": 1.9, "dec": -1.2, "psi": 1.0,
     "t_c": 0.02}


def test_the_bins_cover_the_band_and_get_wider_with_frequency():
    f = np.arange(80, 3585) * 0.25
    edges = bin_edges(f)
    assert edges[0] == 0 and edges[-1] == len(f) - 1 and np.all(np.diff(edges) > 0)
    assert np.diff(f[edges])[-1] > np.diff(f[edges])[0]


def test_the_binned_likelihood_is_exact_at_the_fiducial_and_close_to_it_nearby():
    fd = synthetic_data()
    exact = phase_marginalised_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0)
    binned = binned_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, P, arrival_times(P, fd))
    p = {k: jnp.asarray(v) for k, v in P.items()}
    assert abs(float(binned(p)) - float(exact(p))) < 1e-4
    near = {**p, "M_c": p["M_c"] + 0.1, "chi_1": p["chi_1"] + 0.05, "t_c": p["t_c"] + 5e-4, "d_L": p["d_L"] * 0.8}
    assert abs(float(binned(near)) - float(exact(near))) < 0.05


def test_bins_are_split_to_at_most_df_max():
    f = np.arange(23 * 128, 2048 * 128 + 1) / 128
    edges = bin_edges(f, 0.3, 4.0)
    assert edges[0] == 0 and edges[-1] == len(f) - 1
    assert np.max(np.diff(f[edges])) <= 4.0 + 1e-9 and len(edges) - 1 == 564


def test_the_precessing_binned_likelihood_is_exact_at_the_fiducial_and_close_to_it_nearby_in_either_precision():
    fd = synthetic_data()
    fiducial = {"M_c": 30.0, "q": 0.8, "a_1": 0.4, "a_2": 0.2, "tilt_1": 1.0, "tilt_2": 2.0, "phi_12": 1.0, "phi_jl": 2.0,
                "theta_jn": 2.5, "d_L": 400.0, "ra": 1.9, "dec": -1.2, "psi": 1.0, "t_c": 0.02}
    exact = precessing_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0)
    binned = precessing_binned_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, fiducial, epsilon=0.1)
    p = {k: jnp.asarray(v) for k, v in fiducial.items()}
    # not exact even at the fiducial: the floor of the fiducial's twist leaves a ratio that is not constant in a bin
    assert abs(float(binned(p)) - float(exact(p))) < 1e-3
    near = {**p, "M_c": p["M_c"] + 0.1, "a_1": p["a_1"] + 0.1, "tilt_1": p["tilt_1"] + 0.2, "t_c": p["t_c"] + 5e-4,
            "d_L": p["d_L"] * 0.8}
    assert abs(float(binned(near)) - float(exact(near))) < 0.05
    single = precessing_binned_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, fiducial, epsilon=0.1, single=True)
    for q in (p, near):
        assert single(q).dtype == jnp.float64
        assert abs(float(single(q)) - float(binned(q))) < 1e-3


def test_the_single_precision_binned_likelihood_agrees_with_the_double_precision_one_near_a_signal():
    fd = synthetic_data()
    gmst = sidereal_time(TRIGGER)
    h_plus, h_cross = WAVEFORMS["IMRPhenomD"](jnp.asarray(fd.f), P, 20.0)
    data = {}
    for det in ("H1", "L1"):
        f_plus, f_cross, delay = response(detector(det), P["ra"], P["dec"], P["psi"], gmst)
        data[det] = fd.data[det] + np.asarray(project(jnp.asarray(fd.f), h_plus, h_cross, f_plus, f_cross,
                                                      TRIGGER - fd.t_start + P["t_c"] + delay))
    fd = FrequencyData(fd.f, fd.df, data, fd.psd, fd.t_start)
    t = arrival_times(P, fd)
    double = binned_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, P, t)
    single = float32_binned_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, P, t)
    p = {k: jnp.asarray(v) for k, v in P.items()}
    near = {**p, "M_c": p["M_c"] + 0.1, "chi_1": p["chi_1"] + 0.05, "t_c": p["t_c"] + 5e-4, "d_L": p["d_L"] * 0.8}
    for q in (p, near):
        assert single(q).dtype == jnp.float64
        assert abs(float(single(q)) - float(double(q))) < 0.05


def test_a_fiducial_without_tides_reaches_the_highest_frequency_of_a_binary_neutron_star():
    from gwsl.rungs import without_tides

    f = jnp.linspace(300.0, 2000.0, 3401)
    point = {"M_c": 1.188, "q": 0.3, "chi_1": 0.02, "chi_2": 0.0, "lambda_1": 2000.0, "lambda_2": 2000.0, "d_L": 40.0,
             "iota": 0.5}
    end = lambda p: float(f[np.flatnonzero(np.abs(np.asarray(WAVEFORMS["IMRPhenomD_NRTidalv2"](f, p, 20.0)[0])) > 0)[-1]])
    small = {**point, "lambda_1": 300.0, "lambda_2": 100.0}
    assert end(point) < end(small) < end(without_tides(point))
    assert without_tides(P) == P
