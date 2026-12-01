import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_calibrated import prior, with_signal
from test_relbin import TRIGGER, P, arrival_times

from gwsl import kernels
from gwsl.data import FrequencyData
from gwsl.detectors import detector, project, response, sidereal_time
from gwsl.relbin import binned_likelihood, float32_binned_likelihood
from gwsl.waveforms import WAVEFORMS

pytestmark = pytest.mark.skipif(not kernels.available("cpu"), reason="the CPU kernel is not built")


# a binary neutron star like GW170817, from 40 Hz
BNS = {"M_c": 1.1975, "q": 0.9, "chi_1": 0.01, "chi_2": -0.02, "lambda_1": 400.0, "lambda_2": 700.0, "d_L": 150.0,
       "iota": 2.6, "ra": 3.45, "dec": -0.41, "psi": 1.0, "t_c": 0.01}


def bns_data():
    """Simulated data with the signal of BNS in two detectors."""
    rng = np.random.default_rng(1)
    df, f = 1 / 32, np.arange(40 * 32, 1024 * 32) / 32
    psd = 1e-47 * (1 + (50 / f) ** 4 + (f / 300) ** 2)
    h_plus, h_cross = WAVEFORMS["IMRPhenomD_NRTidalv2"](jnp.asarray(f), BNS, 40.0)
    data, t_start = {}, TRIGGER - 28.0
    for det in ("H1", "L1"):
        noise = np.sqrt(psd / (4 * df)) * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f)))
        f_plus, f_cross, delay = response(detector(det), BNS["ra"], BNS["dec"], BNS["psi"], sidereal_time(TRIGGER))
        data[det] = noise + np.asarray(project(jnp.asarray(f), h_plus, h_cross, f_plus, f_cross,
                                               TRIGGER - t_start + BNS["t_c"] + delay))
    return FrequencyData(f, df, data, {"H1": psd, "L1": psd}, t_start)


def points(n, about=P, seed=0):
    """Points spread about a set of parameters, as a dictionary of arrays."""
    rng = np.random.default_rng(seed)
    scale = {"M_c": 0.3, "q": 0.1, "chi_1": 0.1, "chi_2": 0.1, "lambda_1": 100.0, "lambda_2": 100.0, "d_L": 50.0,
             "iota": 0.2, "ra": 0.05, "dec": 0.05, "psi": 0.2, "t_c": 2e-4}
    if about is BNS:
        scale.update({"M_c": 2e-4, "q": 0.03, "chi_1": 0.01, "chi_2": 0.01, "d_L": 5.0})
        scale = {k: 0.3 * v for k, v in scale.items()}
    out = {k: about[k] + scale[k] * rng.normal(size=n) for k in about}
    out["q"] = np.clip(out["q"], 0.1, 1.0)
    out["chi_1"], out["chi_2"] = np.clip(out["chi_1"], -0.95, 0.95), np.clip(out["chi_2"], -0.95, 0.95)
    return {k: jnp.asarray(v) for k, v in out.items()}


def compare(a, b):
    """The standard deviation and largest absolute value of a - b, within 20 of the largest a."""
    near = a > a.max() - 20
    assert near.sum() > 100
    d = (a - b)[near]
    return d.std(), np.abs(d).max()


@pytest.mark.parametrize("waveform", list(kernels.WAVEFORMS))
def test_the_kernel_is_as_close_to_the_double_precision_likelihood_as_the_single_precision_one(waveform):
    if waveform == "IMRPhenomD":
        fd, about, f_ref, relbin = with_signal(), P, 20.0, {}
    else:
        fd, about, f_ref, relbin = bns_data(), BNS, 40.0, {"epsilon": 0.3, "df_max": 4.0}
    fiducial = {k: about[k] for k in ("M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2") if k in about}
    args = (fd, ["H1", "L1"], TRIGGER, f_ref, fiducial, arrival_times(about, fd))
    p = points(1000, about)
    double = np.asarray(jax.jit(jax.vmap(binned_likelihood(*args, waveform=waveform, **relbin)))(p))
    single = np.asarray(jax.jit(jax.vmap(float32_binned_likelihood(*args, waveform=waveform, **relbin)))(p))
    kernel = np.asarray(jax.jit(jax.vmap(kernels.binned_likelihood(*args, waveform=waveform, **relbin)))(p))
    sd_single, _ = compare(double, single)
    sd_kernel, max_kernel = compare(double, kernel)
    assert sd_kernel < 1.5 * sd_single and max_kernel < 0.1


def test_the_kernel_marginalises_over_the_calibration_as_the_single_precision_likelihood_does():
    fd = with_signal()
    args = (fd, ["H1", "L1"], TRIGGER, 20.0, P, arrival_times(P, fd))
    cal = prior(0.05, mu=0.01)
    p = points(1000)
    single = np.asarray(jax.jit(jax.vmap(float32_binned_likelihood(*args, calibration=cal)))(p))
    kernel = np.asarray(jax.jit(jax.vmap(kernels.binned_likelihood(*args, calibration=cal)))(p))
    sd, largest = compare(single, kernel)
    assert sd < 0.02 and largest < 0.1


def test_the_kernel_gives_the_linear_free_shift_of_the_coordinates():
    from gwsl.coordinates import linear_free_shift

    fd = with_signal()
    likelihood = kernels.binned_likelihood(fd, ["H1", "L1"], TRIGGER, 20.0, P, arrival_times(P, fd))
    shift = linear_free_shift(**likelihood.linear_free, waveform="IMRPhenomD", f_ref=20.0)
    p = points(200)
    expected = np.asarray(jax.vmap(lambda x: shift({k: x[k] for k in ("M_c", "q", "chi_1", "chi_2")}))(p))
    log_l, got = (np.asarray(x) for x in jax.jit(jax.vmap(likelihood.with_shift))(p))
    assert np.max(np.abs(got - expected)) < 1e-5          # float32 phases: up to 5.5 us apart on the GPU
    shifted = {**p, "t_c": p["t_c"] + jnp.asarray(got)}
    assert np.max(np.abs(log_l - np.asarray(jax.jit(jax.vmap(likelihood))(shifted)))) < 1e-3
