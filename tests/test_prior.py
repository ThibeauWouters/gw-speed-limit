import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from gwsl.detectors import sidereal_time
from gwsl.prior import PUBLISHED, SAMPLED, Prior, TidalPrior, lvk_bounds

TRIGGER = 1126259462.391
# the LVK priors of GW150914 (lvk_metadata.json), as written by bilby
PRIORS = {
    "chirp_mass": "UniformInComponentsChirpMass(minimum=21.418182160215295, maximum=41.97447913941358, name='chirp_mass', "
                  "latex_label='$\\\\mathcal{M}$', unit='$M_{\\\\odot}$', boundary=None)",
    "mass_ratio": "UniformInComponentsMassRatio(minimum=0.05, maximum=1.0, name='mass_ratio', latex_label='$q$', unit=None, "
                  "boundary=None)",
    "a_1": "Uniform(minimum=0, maximum=0.99, name='a_1', latex_label='$a_1$', unit=None, boundary=None)",
    "a_2": "Uniform(minimum=0, maximum=0.99, name='a_2', latex_label='$a_2$', unit=None, boundary=None)",
    "luminosity_distance": "PowerLaw(alpha=2, minimum=10, maximum=10000, name='luminosity_distance', latex_label='$d_L$', "
                           "unit='Mpc', boundary=None)",
    "geocent_time": "Uniform(minimum=1126259462.2910001, maximum=1126259462.491, name='geocent_time', "
                    "latex_label='$t_c$', unit='$s$', boundary=None)",
}


def prior():
    return Prior(lvk_bounds(PRIORS, TRIGGER), ["H1", "L1"], sidereal_time(TRIGGER))


def test_bounds_are_read_from_the_lvk_priors():
    b = lvk_bounds(PRIORS, TRIGGER)
    assert b.M_c == (21.418182160215295, 41.97447913941358)
    assert (b.q_min, b.a_max, b.d_L) == (0.05, 0.99, (10.0, 10000.0))
    assert np.allclose(b.t_c, (-0.1, 0.1), atol=1e-6)


def test_aligned_spin_prior_is_normalised():
    p = prior()
    total = 2 * quad(lambda x: float(jnp.exp(p.log_aligned_spin(x))), 0, 0.99, limit=200)[0]
    assert abs(total - 1) < 1e-6


def test_prior_is_normalised():
    p = prior()
    rng = np.random.default_rng(1)
    n = 400_000
    u = {k: rng.uniform(*p.box[k], n) for k in SAMPLED}
    log_p = np.asarray(jax.jit(jax.vmap(p.log_prior))({k: jnp.asarray(v) for k, v in u.items()}))
    volume = np.prod([p.box[k][1] - p.box[k][0] for k in SAMPLED])
    w = np.where(np.isfinite(log_p), np.exp(log_p), 0.0) * volume
    assert abs(w.mean() - 1) < 5 * w.std() / np.sqrt(n)


def test_prior_draws_are_inside_the_prior_and_isotropic():
    p = prior()
    draws = p.sample(np.random.default_rng(0), 20_000)
    physical = jax.jit(jax.vmap(p.to_physical))({k: jnp.asarray(v) for k, v in draws.items()})
    t_c, dec = np.asarray(physical["t_c"]), np.asarray(physical["dec"])
    assert np.all((t_c > -0.1) & (t_c < 0.1))
    assert abs(np.mean(np.sin(dec))) < 0.02 and abs(np.mean(np.sin(dec) ** 2) - 1 / 3) < 0.01


def test_the_tidal_prior_is_normalised_and_its_draws_are_inside_it():
    p = TidalPrior(**PUBLISHED["GW170817"])
    rng = np.random.default_rng(2)
    n = 400_000
    u = {k: rng.uniform(*p.box[k], n) for k in p.sampled}
    log_p = np.asarray(jax.jit(jax.vmap(p.log_prior))({k: jnp.asarray(v) for k, v in u.items()}))
    volume = np.prod([p.box[k][1] - p.box[k][0] for k in p.sampled])
    w = np.where(np.isfinite(log_p), np.exp(log_p), 0.0) * volume
    assert abs(w.mean() - 1) < 5 * w.std() / np.sqrt(n)
    draws = p.sample(np.random.default_rng(0), 10_000)
    assert np.all(np.isfinite(np.asarray(jax.jit(jax.vmap(p.log_prior))({k: jnp.asarray(v) for k, v in draws.items()}))))
    physical = p.to_physical({k: jnp.asarray(v[0]) for k, v in draws.items()})
    assert (float(physical["ra"]), float(physical["dec"])) == (3.44616, -0.408084)


def test_o4_priors_keep_d_l_squared_over_the_lvk_range():
    """An O4 prior, with the module in the names, a distance uniform in the source frame and the time at a detector:
    the ranges are read, and the forms that the analysis does not take are recorded."""
    from gwsl.prior import lvk_prior

    o4 = {k: "bilby.gw.prior." + v for k, v in PRIORS.items() if k != "geocent_time"}
    o4["luminosity_distance"] = ("bilby.gw.prior.UniformSourceFrame(minimum=100.0, maximum=4000.0, "
                                 "cosmology='Planck15_LAL', name='luminosity_distance', latex_label='$d_L$')")
    o4["H1_time"] = PRIORS["geocent_time"].replace("geocent_time", "H1_time")
    b = lvk_bounds(o4, TRIGGER)
    assert b.d_L == (100.0, 4000.0) and b.M_c == lvk_bounds(PRIORS, TRIGGER).M_c
    assert np.allclose(b.t_c, (-0.1, 0.1), atol=1e-6)
    record = lvk_prior(o4, b)
    assert (record["d_L_prior"], record["d_L_cosmology"], record["time_prior"]) == ("UniformSourceFrame", "Planck15_LAL",
                                                                                   "H1_time")


def test_without_lvk_priors_the_defaults_are_used_and_recorded():
    from gwsl.prior import DEFAULT_BOUNDS, lvk_prior

    b = lvk_bounds({}, TRIGGER)
    assert (b.M_c, b.q_min, b.d_L) == (DEFAULT_BOUNDS["M_c"], 0.05, (10.0, 10000.0))
    record = lvk_prior({}, b)
    assert record["source"] == "defaults" and record["mass_constraints_cut"]       # m_2 < 1 at M_c = 4 and q = 0.05
    Prior(b, ["H1", "L1"], sidereal_time(TRIGGER))                                 # recorded, not raised


def test_one_detector_has_a_sky_frame():
    p = Prior(lvk_bounds(PRIORS, TRIGGER), ["L1"], sidereal_time(TRIGGER))
    assert np.allclose(p.basis.T @ p.basis, np.eye(3))
    c = {k: jnp.asarray(v[0]) for k, v in p.sample(np.random.default_rng(0), 1).items()}
    assert np.isfinite(float(p.log_prior(c)))
