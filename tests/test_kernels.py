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


# a black hole and a neutron star like GW200115
NSBH = {**BNS, "M_c": 2.58, "q": 0.25, "chi_1": -0.1, "d_L": 300.0}
del NSBH["lambda_1"]


def bns_data(source=BNS, waveform="IMRPhenomD_NRTidalv2"):
    """Simulated data with the signal of a source with a neutron star (BNS or NSBH) in two detectors."""
    rng = np.random.default_rng(1)
    df, f = 1 / 32, np.arange(40 * 32, 1024 * 32) / 32
    psd = 1e-47 * (1 + (50 / f) ** 4 + (f / 300) ** 2)
    h_plus, h_cross = WAVEFORMS[waveform](jnp.asarray(f), source, 40.0)
    data, t_start = {}, TRIGGER - 28.0
    for det in ("H1", "L1"):
        noise = np.sqrt(psd / (4 * df)) * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f)))
        f_plus, f_cross, delay = response(detector(det), source["ra"], source["dec"], source["psi"],
                                          sidereal_time(TRIGGER))
        data[det] = noise + np.asarray(project(jnp.asarray(f), h_plus, h_cross, f_plus, f_cross,
                                               TRIGGER - t_start + source["t_c"] + delay))
    return FrequencyData(f, df, data, {"H1": psd, "L1": psd}, t_start)


def points(n, about=P, seed=0):
    """Points spread about a set of parameters, as a dictionary of arrays."""
    rng = np.random.default_rng(seed)
    scale = {"M_c": 0.3, "q": 0.1, "chi_1": 0.1, "chi_2": 0.1, "lambda_1": 100.0, "lambda_2": 100.0, "d_L": 50.0,
             "iota": 0.2, "ra": 0.05, "dec": 0.05, "psi": 0.2, "t_c": 2e-4}
    if about in (BNS, NSBH):
        scale.update({"M_c": 2e-4 if about is BNS else 1e-3, "q": 0.03, "chi_1": 0.01, "chi_2": 0.01, "d_L": 5.0})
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
        about = NSBH if waveform == "IMRPhenomNSBH" else BNS
        fd, f_ref, relbin = bns_data(about, waveform), 40.0, {"epsilon": 0.3, "df_max": 4.0}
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


@pytest.mark.parametrize("shift", [False, True])
def test_the_compiled_precessing_density_is_that_of_the_sampler_loop(shift):
    """The density of IMRPhenomXPHM with the calibration marginal at each phase (rung 7), compiled against JAX (the
    density of gwsl.de.nested_run, in double precision with the single-precision likelihood) near a signal and over the
    prior. Without the linear-free shift the two agree to 1e-3. Both compute the shift in single precision, whose
    rounding (some 1e-6 s) moves ln L by up to a few tenths at points near this loud signal but off its peak in time,
    so that with the shift only the bulk of the points agree as closely (the shift itself is that of the aligned
    kernel, checked above)."""
    from gwsl.coordinates import SamplingCoordinates, linear_free_shift, network_weights
    from gwsl.de import Chart
    from gwsl.prior import Bounds, PrecessingPrior
    from gwsl.relbin import precessing_binned_likelihood

    fd = with_signal()
    fiducial = {"M_c": 30.0, "q": 0.8, "a_1": 0.4, "a_2": 0.2, "tilt_1": 1.4, "tilt_2": 2.0, "phi_12": 1.0,
                "phi_jl": 2.0, "theta_jn": 2.5, "d_L": 400.0, "ra": 1.9, "dec": -1.2, "psi": 1.0, "t_c": 0.02}
    cal = prior(0.05, mu=0.01)
    args = (fd, ["H1", "L1"], TRIGGER, 20.0, fiducial)
    single = precessing_binned_likelihood(*args, epsilon=0.1, single=True, calibration=cal)
    compiled = kernels.precessing_binned_likelihood(*args, epsilon=0.1, calibration=cal)
    gmst = sidereal_time(TRIGGER)
    pr = PrecessingPrior(Bounds((25.0, 35.0), 0.2, 0.99, (100.0, 2000.0), (-0.1, 0.1)), ["H1", "L1"], gmst)
    s = linear_free_shift(**single.linear_free, waveform="IMRPhenomD", f_ref=20.0) if shift else None
    coordinates = SamplingCoordinates(pr, network_weights(fd, ["H1", "L1"]), gmst, s)
    if not shift:
        compiled.stage_attributes["shift_max"] = np.float32(0.0)
    box = coordinates.box(2000.0)
    chart = Chart(coordinates.sampled, box)

    def body(u):
        c = chart.to_coordinates(u)
        lp, ll = coordinates.log_prior(c), single(coordinates.to_physical(c))
        return jnp.where(jnp.isfinite(lp) & jnp.isfinite(ll), ll + lp + chart.log_volume, -jnp.inf)

    rng = np.random.default_rng(0)
    n = 100
    near = {**{k: np.full(n, v) for k, v in fiducial.items()}, "M_c": 30.0 + 0.05 * rng.normal(size=n),
            "a_1": rng.uniform(0.3, 0.5, n), "theta_jn": 2.5 + 0.05 * rng.normal(size=n),
            "t_c": 0.02 + 2e-4 * rng.normal(size=n)}
    # the sky and the time in the coordinates of the prior
    x = np.stack([np.cos(near["dec"]) * np.cos(near["ra"] - gmst), np.cos(near["dec"]) * np.sin(near["ra"] - gmst),
                  np.sin(near["dec"])])
    k = pr.basis.T @ x
    near["zenith"], near["azimuth"] = np.arccos(k[2]), np.mod(np.arctan2(k[1], k[0]), 2 * np.pi)
    near["t_det"] = near["t_c"] + np.array([float(response(detector("H1"), r, d, 0.0, gmst)[2])
                                            for r, d in zip(near["ra"], near["dec"], strict=True)])
    with jax.enable_x64(True):
        c = jax.vmap(coordinates.from_prior)({k: jnp.asarray(near[k]) for k in pr.sampled})
    draws = coordinates.sample(rng, 300)
    u = np.concatenate([np.stack([(np.asarray(c[k]) - box[k][0]) / (box[k][1] - box[k][0]) for k in coordinates.sampled], 1),
                        np.stack([(draws[k] - box[k][0]) / (box[k][1] - box[k][0]) for k in coordinates.sampled], 1)])
    u = u[np.all((u > 0) & (u < 1), axis=1)].astype(np.float32)
    with jax.enable_x64(True):
        theirs = np.asarray(jax.jit(jax.vmap(body))(jnp.asarray(u, jnp.float64)))
    ours = np.asarray(kernels.density(compiled, coordinates, box)(jnp.asarray(u)))
    assert np.array_equal(np.isfinite(ours), np.isfinite(theirs))
    d = np.abs(ours - theirs)[np.isfinite(theirs)]
    if shift:
        assert np.median(d) < 1e-2
    else:
        assert np.max(d) < 1e-3


def precessing_points(fiducial, n, seed=0):
    """Physical points of IMRPhenomXPHM spread about a fiducial, as a dictionary of arrays."""
    rng = np.random.default_rng(seed)
    scale = {"M_c": 0.1, "q": 0.05, "a_1": 0.1, "a_2": 0.1, "tilt_1": 0.2, "tilt_2": 0.2, "phi_12": 0.5, "phi_jl": 0.5,
             "theta_jn": 0.1, "d_L": 30.0, "ra": 0.02, "dec": 0.02, "psi": 0.1, "t_c": 2e-4}
    out = {k: fiducial[k] + scale[k] * rng.normal(size=n) for k in fiducial}
    out["q"] = np.clip(out["q"], 0.2, 1.0)
    out["a_1"], out["a_2"] = np.clip(out["a_1"], 0.01, 0.95), np.clip(out["a_2"], 0.01, 0.95)
    return {k: jnp.asarray(v) for k, v in out.items()}


PRECESSING_FIDUCIAL = {"M_c": 30.0, "q": 0.8, "a_1": 0.4, "a_2": 0.2, "tilt_1": 1.4, "tilt_2": 2.0, "phi_12": 1.0,
                       "phi_jl": 2.0, "theta_jn": 2.5, "d_L": 400.0, "ra": 1.9, "dec": -1.2, "psi": 1.0, "t_c": 0.02}


def test_the_precessing_kernel_called_from_jax_is_the_single_precision_likelihood():
    """The likelihood of IMRPhenomXPHM with the calibration marginal at each phase (rung 7) as the kernel called from
    JAX (rung 8), at physical points about a signal: the same as the JAX likelihood to single-precision rounding, and
    its linear-free shift that of the coordinates."""
    from gwsl.coordinates import linear_free_shift
    from gwsl.relbin import precessing_binned_likelihood

    fd = with_signal()
    cal = prior(0.05, mu=0.01)
    args = (fd, ["H1", "L1"], TRIGGER, 20.0, PRECESSING_FIDUCIAL)
    single = precessing_binned_likelihood(*args, epsilon=0.1, single=True, calibration=cal)
    compiled = kernels.precessing_binned_likelihood(*args, epsilon=0.1, calibration=cal)
    p = precessing_points(PRECESSING_FIDUCIAL, 200)
    theirs = np.asarray(jax.jit(jax.vmap(single))(p))
    ours = np.asarray(jax.jit(jax.vmap(compiled))(p))
    assert np.array_equal(np.isfinite(ours), np.isfinite(theirs))
    assert np.max(np.abs(ours - theirs)) < 1e-3
    shift = linear_free_shift(**compiled.linear_free, waveform="IMRPhenomD", f_ref=20.0)
    expected = np.asarray(jax.vmap(lambda x: shift({"M_c": x["M_c"], "q": x["q"], "chi_1": x["a_1"] * jnp.cos(x["tilt_1"]),
                                                    "chi_2": x["a_2"] * jnp.cos(x["tilt_2"])}))(p))
    log_l, got = (np.asarray(x) for x in jax.jit(jax.vmap(compiled.with_shift))(p))
    assert np.max(np.abs(got - expected)) < 1e-5
    shifted = {**p, "t_c": p["t_c"] + jnp.asarray(got)}
    assert np.max(np.abs(log_l - np.asarray(jax.jit(jax.vmap(compiled))(shifted)))) < 1e-3


def gpu():
    try:
        return jax.devices("gpu")[0]
    except RuntimeError:
        return None


@pytest.mark.skipif(not kernels.available("CUDA") or gpu() is None, reason="no GPU, or the GPU kernel is not built")
def test_the_precessing_kernel_called_from_jax_on_the_gpu_is_that_of_the_cpu():
    """The likelihood of physical points on the GPU (the steps of the density after its front, in mixed precision)
    against that of the CPU, with the calibration marginal: the bulk to 1e-4 and every point to 0.05, as the densities
    of the two (test_precessing_kernels.py). ln L is compared at the same arrival time: the linear-free shifts of the
    two, both in single precision (with fast maths on the GPU), are a few microseconds apart at most, which moves ln L
    near this loud signal by up to a few tenths (test_the_compiled_precessing_density_is_that_of_the_sampler_loop)."""
    fd = with_signal()
    args = (fd, ["H1", "L1"], TRIGGER, 20.0, PRECESSING_FIDUCIAL)
    compiled = kernels.precessing_binned_likelihood(*args, epsilon=0.1, calibration=prior(0.05, mu=0.01))
    p = {k: np.asarray(v) for k, v in precessing_points(PRECESSING_FIDUCIAL, 300).items()}
    plain, shifted = jax.jit(jax.vmap(compiled)), jax.jit(jax.vmap(compiled.with_shift))
    log_l, shift = {}, {}
    for name, device in (("cpu", jax.devices("cpu")[0]), ("gpu", gpu())):
        with jax.default_device(device):
            log_l[name] = np.asarray(plain(jax.device_put(p, device)))
            shift[name] = np.asarray(shifted(jax.device_put(p, device))[1])
    assert np.array_equal(np.isfinite(log_l["cpu"]), np.isfinite(log_l["gpu"]))
    finite = np.isfinite(log_l["cpu"])
    d = np.abs(log_l["gpu"] - log_l["cpu"])[finite]
    assert np.median(d) < 1e-3 and np.max(d) < 5e-2
    d = np.abs(shift["gpu"] - shift["cpu"])
    assert np.median(d) < 1e-6 and np.max(d) < 5e-5


def test_the_spintaylor_pieces_are_finite_where_two_roots_of_the_msa_cubic_coincide():
    # The first fiducial of a run on GW190403_051519 (from the aligned-spin stages: tilts of 1e-3 and pi - 1e-3), a
    # heavy source that takes the MSA angles. Two roots of the cubic of the spin magnitude coincide at some
    # frequencies, where the Jacobi sn is at its limit m = 1; the twist was NaN there, and so the likelihood.
    from gwsl.kernels.precessing import spintaylor_pieces

    fiducial = {"M_c": 57.69474973704341, "q": 0.13491871162084687, "d_L": 3487.272461220904,
                "ra": 4.030964330714124, "dec": 0.7858802013514179, "psi": 1.7800933246263833,
                "t_c": 0.05908722911878907, "a_1": 0.9025757469123861, "tilt_1": 0.001, "a_2": 0.48862429797649387,
                "tilt_2": 3.1405926535897932, "phi_12": 0.0, "phi_jl": 0.0, "theta_jn": 2.2433049641190275}
    f = np.arange(20.0, 448.0 + 1e-9, 0.25)
    pieces = spintaylor_pieces(20.0, 0.25, 448.0)
    h, t_plus, t_cross = pieces(fiducial, f, 5.0)
    assert all(np.isfinite(x).all() for x in (h, t_plus, t_cross))
    # and the polarisations are close to those of a source with its tilts moved by 1e-4, where the roots are apart
    h_2, t_plus_2, _ = pieces({**fiducial, "tilt_1": 0.0011}, f, 5.0)
    h_plus, h_plus_2 = np.sum(h * t_plus, axis=0), np.sum(h_2 * t_plus_2, axis=0)
    assert np.max(np.abs(h_plus - h_plus_2)) < 0.1 * np.max(np.abs(h_plus_2))
