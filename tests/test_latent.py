import jax.numpy as jnp
import numpy as np
from test_de import UnitSquare

from gwsl.latent import cube_to_ball, latent_nested_sampling


class UnitCube:
    """A uniform prior on the unit cube of a few dimensions."""

    def __init__(self, d):
        self.sampled = tuple(f"x{i}" for i in range(d))

    def to_physical(self, c):
        return c

    def log_prior(self, c):
        x = jnp.stack([c[k] for k in self.sampled])
        return jnp.where(jnp.all((x > 0) & (x < 1)), 0.0, -jnp.inf)


def test_points_uniform_in_the_cube_are_uniform_in_the_ball():
    rng = np.random.default_rng(0)
    ball = np.asarray(cube_to_ball(jnp.asarray(rng.random((200000, 6)))))
    r = np.linalg.norm(ball, axis=1)
    assert r.max() <= 1 + 1e-9
    assert abs(np.mean(r ** 6 < 0.5) - 0.5) < 0.01                 # the fraction of the volume within radius r is r^d


def test_the_evidence_of_a_gaussian_is_recovered_with_part_of_the_box_outside_the_prior():
    sigma = 0.05

    def log_likelihood(p):
        r2 = (p["x"] - 0.4) ** 2 + (p["y"] - 0.6) ** 2
        return -0.5 * r2 / sigma ** 2 - jnp.log(2 * jnp.pi * sigma ** 2)

    for dtype in (jnp.float64, jnp.float32):
        result = latent_nested_sampling(log_likelihood, UnitSquare(), {"x": (0.0, 2.0), "y": (0.0, 1.0)}, n_live=512,
                                        n_delete=256, seed=3, dtype=dtype, log=None)
        assert abs(result.log_evidence) < 4 * result.log_evidence_error + 0.05
        assert abs(np.sum(result.weights * result.samples["x"]) - 0.4) < 0.01


def test_the_evidence_of_two_correlated_modes_is_recovered():
    d, sigma = 6, 0.03
    cov = sigma ** 2 * (0.2 * np.eye(d) + 0.8 * np.ones((d, d)))     # strongly correlated
    inv, log_det = np.linalg.inv(cov), np.linalg.slogdet(cov)[1]
    centres = np.array([[0.3] * d, [0.7] * d])

    def log_likelihood(p):
        x = jnp.stack([p[f"x{i}"] for i in range(d)])
        terms = [-0.5 * (x - m) @ inv @ (x - m) for m in centres]
        # two modes of equal weight, which integrate to one over the cube
        return jnp.logaddexp(*terms) - np.log(2) - 0.5 * (d * np.log(2 * np.pi) + log_det)

    box = {f"x{i}": (0.0, 1.0) for i in range(d)}
    result = latent_nested_sampling(log_likelihood, UnitCube(d), box, n_live=1024, n_delete=512, seed=1, log=None)
    assert abs(result.log_evidence) < 4 * result.log_evidence_error + 0.05
    share = np.sum(result.weights * (result.samples["x0"] > 0.5))
    assert abs(share - 0.5) < 0.1


def test_with_adaptive_blocks_the_evidence_is_recovered_with_fewer_blocks():
    d, sigma = 6, 0.03
    cov = sigma ** 2 * (0.2 * np.eye(d) + 0.8 * np.ones((d, d)))
    inv, log_det = np.linalg.inv(cov), np.linalg.slogdet(cov)[1]
    centre = np.full(d, 0.5)

    def log_likelihood(p):
        x = jnp.stack([p[f"x{i}"] for i in range(d)])
        return -0.5 * (x - centre) @ inv @ (x - centre) - 0.5 * (d * np.log(2 * np.pi) + log_det)

    box = {f"x{i}": (0.0, 1.0) for i in range(d)}
    adapt = {"initial_blocks": 4, "min_blocks": 1, "target": 1.0, "smooth": 0.2, "factor": 1.25}
    result = latent_nested_sampling(log_likelihood, UnitCube(d), box, n_live=1024, n_delete=512, adapt=adapt, seed=2,
                                    log=None)
    assert abs(result.log_evidence) < 4 * result.log_evidence_error + 0.05
