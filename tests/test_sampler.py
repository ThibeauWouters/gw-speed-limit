import jax.numpy as jnp
import numpy as np

from gwsl.prior import PERIODIC, SAMPLED
from gwsl.sampler import nested_sampling

BOX = {k: (0.0, 1.0) for k in SAMPLED} | {"azimuth": (0.0, 2 * np.pi), "psi": (0.0, np.pi)}


class UniformPrior:
    """A uniform prior on a box, with the sampled coordinates equal to the physical parameters."""

    sampled, periodic = SAMPLED, PERIODIC

    def log_prior(self, c):
        inside = jnp.all(jnp.array([(c[k] > lo) & (c[k] < hi) for k, (lo, hi) in BOX.items()]))
        return jnp.where(inside, -np.log(2 * np.pi * np.pi), -jnp.inf)

    def to_physical(self, c):
        return dict(c)

    def sample(self, rng, n):
        return {k: rng.uniform(lo, hi, n) for k, (lo, hi) in BOX.items()}


def test_evidence_and_posterior_of_a_gaussian():
    # a normalised Gaussian likelihood in one coordinate, with a normalised prior: ln Z = 0
    mu, sigma = 0.4, 0.03

    def log_likelihood(p):
        return -0.5 * ((p["M_c"] - mu) / sigma) ** 2 - np.log(np.sqrt(2 * np.pi) * sigma)

    result = nested_sampling(log_likelihood, UniformPrior(), n_live=200, n_delete=20, n_inner_per_dim=2, seed=1,
                             log=None)
    assert abs(result.log_evidence) < 4 * max(result.log_evidence_error, 0.05)
    mean = np.sum(result.weights * result.samples["M_c"])
    sd = np.sqrt(np.sum(result.weights * (result.samples["M_c"] - mean) ** 2))
    assert abs(mean - mu) < 0.01 and abs(sd - sigma) < 0.005
