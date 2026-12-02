import jax
import jax.numpy as jnp
import numpy as np
from test_prior import TRIGGER, prior

from gwsl.coordinates import SamplingCoordinates, linear_free_shift, network_response
from gwsl.detectors import sidereal_time
from gwsl.prior import PUBLISHED, PrecessingPrior, TidalPrior
from gwsl.waveforms import AMPLITUDE_PHASE

WEIGHTS = {"H1": 0.6, "L1": 0.4}
GMST = sidereal_time(TRIGGER)


def shift(waveform, fiducial):
    f = np.geomspace(20.0, 1024.0, 60)
    _, phase = AMPLITUDE_PHASE[waveform](jnp.asarray(f), {k: jnp.asarray(v) for k, v in fiducial.items()}, 20.0)
    centres = 0.5 * (f[1:] + f[:-1])
    return linear_free_shift(centres, centres ** (-7 / 3), f, np.asarray(phase), waveform, 20.0)


def cases():
    aligned = prior()
    s = shift("IMRPhenomD", {"M_c": 30.0, "q": 0.8, "chi_1": 0.1, "chi_2": -0.1})
    p = PUBLISHED["GW170817"]
    tidal = TidalPrior(p["bounds"], p["lambda_max"], p["ra"], p["dec"])
    s_tidal = shift("IMRPhenomD_NRTidalv2", {"M_c": 1.1975, "q": 0.9, "chi_1": 0.0, "chi_2": 0.0, "lambda_1": 300.0,
                                             "lambda_2": 300.0})
    precessing = PrecessingPrior(aligned.bounds, ["H1", "L1"], GMST)
    return [SamplingCoordinates(aligned, WEIGHTS, GMST, s), SamplingCoordinates(tidal, WEIGHTS, GMST, s_tidal),
            SamplingCoordinates(precessing, WEIGHTS, GMST, s)]


def test_the_sampling_coordinates_map_back_to_those_of_the_prior():
    for coords in cases():
        b = coords.prior.sample(np.random.default_rng(0), 200)
        c = jax.vmap(coords.from_prior)({k: jnp.asarray(v) for k, v in b.items()})
        back = jax.vmap(lambda x, coords=coords: coords.to_prior(x)[0])(c)
        for k in b:
            assert np.allclose(back[k], b[k], rtol=1e-9, atol=1e-9), k


def test_the_jacobian_is_that_of_the_map():
    for coords in cases():
        c = coords.sample(np.random.default_rng(1), 20)
        keys = coords.sampled
        for i in range(20):
            x = jnp.array([c[k][i] for k in keys])

            def to_prior(x, coords=coords, keys=keys):
                b = coords.to_prior(dict(zip(keys, x, strict=True)))[0]
                return jnp.array([b[k] for k in coords.prior.sampled])

            exact = np.linalg.slogdet(np.asarray(jax.jacfwd(to_prior)(x)))[1]
            assert abs(float(coords.to_prior(dict(zip(keys, x, strict=True)))[1]) - exact) < 1e-6


def test_points_drawn_from_the_prior_have_a_finite_density():
    for coords in cases():
        c = coords.sample(np.random.default_rng(2), 500)
        assert set(c) == set(coords.sampled)
        log_p = jax.vmap(coords.log_prior)({k: jnp.asarray(v) for k, v in c.items()})
        assert np.all(np.isfinite(log_p))


def test_the_network_response_sets_the_signal_to_noise_ratio_at_a_fixed_distance():
    face_on = network_response(WEIGHTS, GMST, 1.0, 0.3, 0.2, 0.0)
    edge_on = network_response(WEIGHTS, GMST, 1.0, 0.3, 0.2, np.pi / 2)
    assert float(edge_on) < float(face_on)
