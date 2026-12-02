import jax.numpy as jnp
import numpy as np

from gwsl.de import de_nested_sampling


class UnitSquare:
    """A uniform prior on the unit square, in the coordinates it is sampled in."""

    sampled = ("x", "y")

    def to_physical(self, c):
        return c

    def log_prior(self, c):
        inside = (c["x"] > 0) & (c["x"] < 1) & (c["y"] > 0) & (c["y"] < 1)
        return jnp.where(inside, 0.0, -jnp.inf)


def test_the_evidence_of_a_gaussian_is_recovered_with_part_of_the_box_outside_the_prior():
    for dtype in (jnp.float64, jnp.float32):
        _check_gaussian(dtype)


def _check_gaussian(dtype):
    sigma = 0.05

    def log_likelihood(p):
        r2 = (p["x"] - 0.4) ** 2 + (p["y"] - 0.6) ** 2
        return -0.5 * r2 / sigma ** 2 - jnp.log(2 * jnp.pi * sigma ** 2)        # integrates to one over the square

    # half of the box lies outside the prior, where its density is zero
    result = de_nested_sampling(log_likelihood, UnitSquare(), {"x": (0.0, 2.0), "y": (0.0, 1.0)}, n_live=512,
                                n_delete=128, n_steps=40, seed=3, dtype=dtype, log=None)
    assert abs(result.log_evidence) < 4 * result.log_evidence_error + 0.05
    assert abs(result.settings["log_x0"] - np.log(0.5)) < 0.05
    mean_x = np.sum(result.weights * result.samples["x"])
    assert abs(mean_x - 0.4) < 0.01
    assert np.allclose(result.log_likelihood, log_likelihood(result.samples), atol=1e-8 if dtype == jnp.float64 else 1e-3)
