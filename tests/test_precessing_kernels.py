"""The compiled density of IMRPhenomXPHM with the SpinTaylor angles against JAX on the CPU, and the density of the GPU
against that of the CPU for both kinds of angles, at a handful of points near a simulated signal and over the prior.

The compiled density with the MSA angles is checked against JAX in test_kernels.py, with the calibration marginal;
the SpinTaylor density takes the same steps after the waveform, so its check here leaves out the calibration (whose
JAX reference in double precision is slow to compile) and the linear-free shift (whose single-precision rounding moves
ln L at points off the peak in time, see test_kernels.py)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_calibrated import prior, with_signal
from test_relbin import TRIGGER

from gwsl import kernels, relbin, xphm_st
from gwsl.coordinates import SamplingCoordinates, linear_free_shift, network_weights
from gwsl.de import Chart
from gwsl.detectors import detector, response, sidereal_time
from gwsl.prior import Bounds, PrecessingPrior, component_masses, lal_frame_spins

pytestmark = pytest.mark.skipif(not kernels.available("cpu"), reason="the CPU kernel is not built")

FIDUCIAL = {"M_c": 30.0, "q": 0.8, "a_1": 0.4, "a_2": 0.2, "tilt_1": 1.4, "tilt_2": 2.0, "phi_12": 1.0, "phi_jl": 2.0,
            "theta_jn": 2.5, "d_L": 400.0, "ra": 1.9, "dec": -1.2, "psi": 1.0, "t_c": 0.02}
F_REF = 20.0


def case(fd, waveform, calibration, shift, n_near=6, n_prior=30, seed=0, spintaylor_end="root"):
    """The compiled likelihood of a waveform ("IMRPhenomXPHM" or "IMRPhenomXPHM_SpinTaylor"), the sampling
    coordinates and their box, and points of the unit cube near the fiducial and over the prior."""
    args = (fd, ["H1", "L1"], TRIGGER, F_REF, FIDUCIAL)
    compiled = kernels.precessing_binned_likelihood(*args, waveform=waveform, epsilon=0.1, calibration=calibration,
                                                    spintaylor_end=spintaylor_end)
    gmst = sidereal_time(TRIGGER)
    pr = PrecessingPrior(Bounds((25.0, 35.0), 0.2, 0.99, (100.0, 2000.0), (-0.1, 0.1)), ["H1", "L1"], gmst)
    s = linear_free_shift(**compiled.linear_free, waveform="IMRPhenomD", f_ref=F_REF) if shift else None
    coordinates = SamplingCoordinates(pr, network_weights(fd, ["H1", "L1"]), gmst, s)
    if not shift:
        compiled.stage_attributes["shift_max"] = np.float32(0.0)
    box = coordinates.box(2000.0)
    rng = np.random.default_rng(seed)
    near = {**{k: np.full(n_near, v) for k, v in FIDUCIAL.items()}, "M_c": 30.0 + 0.05 * rng.normal(size=n_near),
            "a_1": rng.uniform(0.3, 0.5, n_near), "theta_jn": 2.5 + 0.05 * rng.normal(size=n_near),
            "t_c": 0.02 + 2e-4 * rng.normal(size=n_near)}
    x = np.stack([np.cos(near["dec"]) * np.cos(near["ra"] - gmst), np.cos(near["dec"]) * np.sin(near["ra"] - gmst),
                  np.sin(near["dec"])])
    k = pr.basis.T @ x
    near["zenith"], near["azimuth"] = np.arccos(k[2]), np.mod(np.arctan2(k[1], k[0]), 2 * np.pi)
    near["t_det"] = near["t_c"] + np.array([float(response(detector("H1"), r, d, 0.0, gmst)[2])
                                            for r, d in zip(near["ra"], near["dec"], strict=True)])
    with jax.enable_x64(True):
        c = jax.vmap(coordinates.from_prior)({k: jnp.asarray(near[k]) for k in pr.sampled})
    draws = coordinates.sample(rng, n_prior)
    unit = [np.stack([(np.asarray(c[k]) - box[k][0]) / (box[k][1] - box[k][0]) for k in coordinates.sampled], 1),
            np.stack([(draws[k] - box[k][0]) / (box[k][1] - box[k][0]) for k in coordinates.sampled], 1)]
    u = np.concatenate(unit)
    return compiled, coordinates, box, u[np.all((u > 0) & (u < 1), axis=1)].astype(np.float32)


def test_the_compiled_spintaylor_density_is_that_of_jax(monkeypatch):
    """The SpinTaylor angles of the kernel (spintaylor.h, for the summary data and for the points) against those of
    gwsl.xphm_st in double precision, with LAL's grid of gamma; the rest of the JAX likelihood in single precision, as
    the kernel's. The two integrate the precession equations in different ways and agree to the tolerance of the
    integration (test_xphm_kernel.py): almost every point to 1e-3, and to some 0.1 the few sources where the end of the
    inspiral angles falls in a different place (LAL's rule on the steps of its integrator, which gwsl.xphm_st follows
    and the kernel by default does not)."""
    fd = with_signal()
    compiled, coordinates, box, u = case(fd, "IMRPhenomXPHM_SpinTaylor", None, shift=False)
    static = xphm_st.settings(float(fd.f[0]), F_REF, fd.df, float(fd.f[-1]), 0.99 * 2 * component_masses(25.0, 1.0)[0],
                              0.99 * 0.2 / 1.2 ** 2, fast=False)

    def pieces(p, f, f_ref):
        iota, chi_1, chi_2 = lal_frame_spins(p, f_ref)
        m_1, m_2 = component_masses(p["M_c"], p["q"])
        return xphm_st.mode_pieces(m_1, m_2, chi_1, chi_2, 1.0, iota, 0.0, f, f_ref, float(fd.f[0]), fd.df,
                                   **static)[:3]

    monkeypatch.setattr(relbin, "_pieces", pieces)       # the waveform of the points
    with jax.enable_x64(True):
        single = relbin.precessing_binned_likelihood(fd, ["H1", "L1"], TRIGGER, F_REF, FIDUCIAL, epsilon=0.1,
                                                     single=True, pieces=jax.jit(pieces, static_argnames="f_ref"))
        chart = Chart(coordinates.sampled, box)

        def body(x):
            c = chart.to_coordinates(x)
            lp, ll = coordinates.log_prior(c), single(coordinates.to_physical(c))
            return jnp.where(jnp.isfinite(lp) & jnp.isfinite(ll), ll + lp + chart.log_volume, -jnp.inf)

        theirs = np.asarray(jax.jit(jax.vmap(body))(jnp.asarray(u, jnp.float64)))
    ours = np.asarray(kernels.density(compiled, coordinates, box)(jnp.asarray(u)))
    assert np.array_equal(np.isfinite(ours), np.isfinite(theirs))
    finite = np.isfinite(theirs)
    assert finite.sum() >= 10
    d = np.abs(ours - theirs)[finite]
    assert np.mean(d < 1e-3) >= 0.9 and np.max(d) < 0.2


def gpu():
    try:
        return jax.devices("gpu")[0]
    except RuntimeError:
        return None


@pytest.mark.skipif(not kernels.available("CUDA") or gpu() is None, reason="no GPU, or the GPU kernel is not built")
@pytest.mark.parametrize("waveform, end", [("IMRPhenomXPHM", "root"), ("IMRPhenomXPHM_SpinTaylor", "root"),
                                           ("IMRPhenomXPHM_SpinTaylor", "lal")])
def test_the_gpu_precessing_density_is_that_of_the_cpu(waveform, end):
    """The staged form of the GPU (mixed precision for the modes and the twist, the SpinTaylor equations with their
    right-hand side in single precision) against the CPU's form (double precision to the ratios of the modes), with
    the calibration marginal and the linear-free shift, and for the SpinTaylor angles both ends of their inspiral
    angles: the bulk to 1e-4, and a few points to some 0.02 (the two forms round differently in single precision)."""
    fd = with_signal()
    compiled, coordinates, box, u = case(fd, waveform, prior(0.05, mu=0.01), shift=True, n_near=10, n_prior=60,
                                         spintaylor_end=end)
    density = jax.jit(kernels.density(compiled, coordinates, box))
    on = {}
    for name, device in (("cpu", jax.devices("cpu")[0]), ("gpu", gpu())):
        with jax.default_device(device):
            on[name] = np.asarray(density(jax.device_put(u, device)))
    assert np.array_equal(np.isfinite(on["cpu"]), np.isfinite(on["gpu"]))
    finite = np.isfinite(on["cpu"])
    assert finite.sum() >= 20
    d = np.abs(on["gpu"] - on["cpu"])[finite]
    assert np.median(d) < 1e-3 and np.max(d) < 5e-2


def test_many_spintaylor_pieces_are_those_of_one_at_a_time():
    p = {"M_c": 28.0, "q": 0.8, "a_1": 0.5, "a_2": 0.3, "tilt_1": 1.0, "tilt_2": 2.0, "phi_12": 0.4, "phi_jl": 1.2,
         "theta_jn": 0.7}
    f = np.linspace(20.0, 512.0, 2000)
    one = kernels.spintaylor_pieces(20.0, 0.25, 512.0)(p, f, 20.0)
    iota, chi_1, chi_2 = (np.asarray(x, float) for x in lal_frame_spins(p, 20.0))
    m_1, m_2 = (float(x) for x in component_masses(p["M_c"], p["q"]))
    params = np.array([[m_1, m_2, *chi_1, *chi_2, 1.0, float(iota)]] * 3)
    many, ok = kernels.spintaylor_pieces_many(20.0, 0.25, 512.0)(params, f, 20.0)
    assert ok.all()
    for k in range(3):
        for a in range(3):
            np.testing.assert_array_equal(many[k, a], one[a])
