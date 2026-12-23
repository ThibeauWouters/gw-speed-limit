import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_calibrated import prior as calibration_prior
from test_calibrated import with_signal
from test_kernels import BNS, NSBH, bns_data
from test_prior import TRIGGER, bns_prior, fixed_sky_nsbh_prior, nsbh_prior, prior
from test_relbin import P, arrival_times

from gwsl import kernels
from gwsl.coordinates import SamplingCoordinates, linear_free_shift, network_weights
from gwsl.de import Chart, de_nested_sampling
from gwsl.detectors import sidereal_time
from gwsl.prior import PUBLISHED, TidalPrior

pytestmark = pytest.mark.skipif(not kernels.available("cpu"), reason="the CPU kernel is not built")


def setup(tidal, waveform="IMRPhenomD_NRTidalv2", sky=False, fixed_sky=False):
    """The compiled likelihood, the sampling coordinates and their box for a simulated signal; with ``sky``, a binary
    neutron star has a sampled sky position, and with ``fixed_sky`` a neutron-star-black-hole binary a fixed one."""
    gmst = sidereal_time(TRIGGER)
    if tidal:
        about = NSBH if waveform == "IMRPhenomNSBH" else BNS
        fd, f_ref, relbin = bns_data(about, waveform), 40.0, {"epsilon": 0.3, "df_max": 4.0}
        p = PUBLISHED["GW170817"]
        base = TidalPrior(p["bounds"], p["lambda_max"], about["ra"], about["dec"])
        if about is NSBH:         # the prior of GW200115 about this source, with a sampled sky
            changes = {"M_c": (2.56, 2.60), "d_L": (1.0, 500.0)}
            base = fixed_sky_nsbh_prior(about["ra"], about["dec"], **changes) if fixed_sky else nsbh_prior(**changes)
        elif sky:
            base = bns_prior()
        fiducial = {k: about[k] for k in ("M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2") if k in about}
    else:
        fd, about, f_ref, relbin, waveform = with_signal(), P, 20.0, {}, "IMRPhenomD"
        base = prior()
        fiducial = {k: about[k] for k in ("M_c", "q", "chi_1", "chi_2")}
    likelihood = kernels.binned_likelihood(fd, ["H1", "L1"], TRIGGER, f_ref, fiducial, arrival_times(about, fd),
                                           waveform=waveform, calibration=calibration_prior(0.05, mu=0.01), **relbin)
    shift = linear_free_shift(**likelihood.linear_free, waveform=waveform, f_ref=f_ref)
    coordinates = SamplingCoordinates(base, network_weights(fd, ["H1", "L1"]), gmst, shift)
    return likelihood, coordinates, coordinates.box(4000.0 if tidal else 2000.0), about


def jax_density(likelihood, coordinates, box):
    chart = Chart(coordinates.sampled, box)

    def body(u):
        c = chart.to_coordinates(u)
        ll, shift = likelihood.with_shift(coordinates.to_physical(c, shift=0.0))
        lp = coordinates.log_prior(c, shift)
        return jnp.where(jnp.isfinite(lp) & jnp.isfinite(ll), ll + lp + chart.log_volume, -jnp.inf).astype(jnp.float32)

    return jax.jit(jax.vmap(body)), chart


BNS_WAVEFORMS = [w for w in kernels.WAVEFORMS if "NRTidal" in w]


@pytest.mark.parametrize("waveform, sky, fixed_sky", [*((w, False, False) for w in kernels.WAVEFORMS), *((w, True, False) for w in BNS_WAVEFORMS),
                                                      ("IMRPhenomNSBH", False, True)])
def test_the_compiled_density_is_that_of_the_sampling_coordinates(waveform, sky, fixed_sky):
    tidal = waveform != "IMRPhenomD"
    likelihood, coordinates, box, _ = setup(tidal, waveform, sky, fixed_sky)
    assert len(coordinates.sampled) == {"IMRPhenomNSBH": 9 if fixed_sky else 11}.get(waveform, 12 if sky else 10)
    reference, _ = jax_density(likelihood, coordinates, box)
    compiled = kernels.density(likelihood, coordinates, box)
    rng = np.random.default_rng(0)
    d = len(coordinates.sampled)
    with jax.enable_x64(False):
        # points spread over the box, and points about the best of them
        spread = rng.random((20000, d)).astype(np.float32)
        best = spread[np.argsort(np.nan_to_num(np.asarray(reference(spread)), nan=-np.inf))[-20:]]
        near = np.clip(np.repeat(best, 25, axis=0) + 3e-3 * rng.normal(size=(500, d)), 1e-6, 1 - 1e-6)
        u = np.concatenate([near, spread[:500]]).astype(np.float32)
        a, b = np.asarray(reference(u)), np.asarray(compiled(u))
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    # the same support, and the same density up to the rounding of single precision, which grows with |ln L|
    finite = np.isfinite(a)
    assert finite.sum() > 100
    tolerance = (0.2 if tidal else 0.05) + 1e-4 * np.abs(a[finite])
    assert np.all(np.abs(a - b)[finite] < tolerance)


@pytest.mark.parametrize("waveform, fixed_sky", [("IMRPhenomD", False), ("IMRPhenomNSBH", False), ("IMRPhenomNSBH", True),
                                                 ("IMRPhenomXAS_NRTidalv3", False)])
@pytest.mark.parametrize("sampler", ["de", "latent"])
def test_a_compiled_stage_gives_the_evidence_of_the_jax_sampler(sampler, waveform, fixed_sky):
    likelihood, coordinates, box, _ = setup(waveform != "IMRPhenomD", waveform, sky=True, fixed_sky=fixed_sky)
    settings = {"n_live": 512, "n_delete": 256, "seed": 3, "log": None}
    reference = de_nested_sampling(likelihood, coordinates, box, n_steps=40, dtype=jnp.float32, **settings)
    if sampler == "de":
        run = kernels.de_nested_sampling(likelihood, coordinates, box, n_steps=40, **settings)
    else:
        run = kernels.latent_nested_sampling(likelihood, coordinates, box, n_blocks=2, mode_keys=["iota"], **settings)
    error = np.hypot(run.log_evidence_error, reference.log_evidence_error)
    assert abs(run.log_evidence - reference.log_evidence) < 4 * error


@pytest.mark.parametrize("waveform", list(kernels.WAVEFORMS))
def test_the_exact_likelihood_of_the_refits_is_that_of_jax_in_double_precision(waveform):
    from gwsl.likelihood import calibrated_likelihood

    tidal = waveform != "IMRPhenomD"
    about = {"IMRPhenomD": P, "IMRPhenomNSBH": NSBH}.get(waveform, BNS)
    fd, f_ref = (bns_data(about, waveform), 40.0) if tidal else (with_signal(), 20.0)
    calibration = calibration_prior(0.05, mu=0.01)
    compiled = kernels.exact_likelihood(fd, ["H1", "L1"], TRIGGER, f_ref, calibration, waveform)
    reference = calibrated_likelihood(fd, ["H1", "L1"], TRIGGER, f_ref, calibration, waveform)
    # points about the signal, where the calibration marginal is used, and points far from it, where its expansion is
    # not valid and the likelihood at the mean of the prior is taken
    rng = np.random.default_rng(0)
    scale = {"M_c": 1e-4 if tidal else 1e-2, "q": 1e-2, "chi_1": 1e-2, "chi_2": 1e-2, "lambda_1": 50.0,
             "lambda_2": 50.0, "d_L": 5.0, "iota": 0.05, "ra": 0.01, "dec": 0.01, "psi": 0.05, "t_c": 1e-4}
    keys = kernels.EXACT_KEYS[waveform]
    points = {k: about[k] + scale[k] * rng.normal(size=12) for k in keys}
    points["q"] = np.minimum(points["q"], 1.0)
    points["M_c"][-3:] *= 1.2
    with jax.enable_x64(True):
        a = np.asarray(jax.vmap(reference)({k: jnp.asarray(v) for k, v in points.items()}))
    b = compiled(points)
    assert np.all(np.isfinite(a))
    np.testing.assert_allclose(b, a, atol=1e-4, rtol=0)
