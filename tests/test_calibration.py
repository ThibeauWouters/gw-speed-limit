import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import i0e, logsumexp

from gwsl.calibration import calibration_prior, factor, marginal, spline_basis

NODES = np.geomspace(20.0, 512.0, 10)


def priors(det, sigma_a=0.05, sigma_phi=0.05):
    out = {}
    for k, f in enumerate(NODES):
        out[f"recalib_{det}_frequency_{k}"] = f"DeltaFunction(peak={float(f)!r}, name='recalib_{det}_frequency_{k}')"
        out[f"recalib_{det}_amplitude_{k}"] = f"Gaussian(mu=0.01, sigma={sigma_a}, name='recalib_{det}_amplitude_{k}')"
        out[f"recalib_{det}_phase_{k}"] = f"Gaussian(mu=-0.02, sigma={sigma_phi}, name='recalib_{det}_phase_{k}')"
    return out


def test_the_prior_is_read_from_the_lvk_priors():
    p = calibration_prior({**priors("H1"), **priors("L1"), "chirp_mass": "Uniform(minimum=1, maximum=2)"}, ["H1", "L1"])
    assert set(p) == {"H1", "L1"}
    assert np.allclose(p["H1"]["f"], NODES) and np.allclose(p["L1"]["mu_A"], 0.01)
    assert np.allclose(p["H1"]["sigma_phi"], 0.05)


def test_the_spline_passes_through_the_nodes():
    assert np.allclose(spline_basis(NODES, NODES), np.eye(len(NODES)), atol=1e-12)


def test_the_marginal_agrees_with_monte_carlo_over_the_prior():
    rng = np.random.default_rng(0)
    f = np.geomspace(20.0, 500.0, 300)
    s = spline_basis(f, NODES)
    sigma = 0.05
    h = {det: 0.6 * f ** (-7 / 6) * np.exp(1j * (f / 13.0 + k)) for k, det in enumerate(("H1", "L1"))}
    w = 4.0 * np.ones_like(f) / np.sum(np.abs(h["H1"]) ** 2) * 100            # an SNR of about 20 per detector
    k_true = {det: factor(s, rng.normal(0, sigma, 10), rng.normal(0, sigma, 10)) for det in h}
    d = {det: h[det] * k_true[det] + (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) / np.sqrt(2 * w)
         for det in h}
    z_parts = [jnp.asarray(np.conj(d[det]) * h[det] * w) for det in h]
    hh_parts = [jnp.asarray(np.abs(h[det]) ** 2 * w) for det in h]
    analytic = float(marginal(z_parts, hh_parts, [jnp.asarray(s)] * 2, jnp.full(40, sigma ** 2)))

    def log_l(eps):
        z, hh = 0.0, 0.0
        for j, det in enumerate(h):
            k = factor(s, eps[:, 20 * j:20 * j + 10].T, eps[:, 20 * j + 10:20 * j + 20].T).T
            z = z + np.sum(np.conj(d[det]) * h[det] * k * w, axis=1)
            hh = hh + np.sum(np.abs(h[det] * k) ** 2 * w, axis=1)
        return np.log(i0e(np.abs(z))) + np.abs(z) - 0.5 * hh

    draws = np.concatenate([log_l(rng.normal(0, sigma, (20000, 40))) for _ in range(10)])
    monte_carlo = logsumexp(draws) - np.log(draws.size)
    at_mean = float(log_l(np.zeros((1, 40)))[0])
    assert abs(monte_carlo - at_mean) > 0.05                                    # the marginal matters here
    assert abs(analytic - monte_carlo) < 0.02
    single = marginal([z.astype(jnp.complex64) for z in z_parts], [x.astype(jnp.float32) for x in hh_parts],
                      [jnp.asarray(s, jnp.float32)] * 2, jnp.full(40, sigma ** 2, jnp.float32))
    assert single.dtype == jnp.float32 and abs(float(single) - analytic) < 1e-2
    assert np.isfinite(float(jax.jit(marginal)(z_parts, hh_parts, [jnp.asarray(s)] * 2, jnp.full(40, sigma ** 2))))


def test_the_marginal_at_each_phase_agrees_with_monte_carlo_over_the_prior():
    from gwsl.calibration import phase_terms

    rng = np.random.default_rng(1)
    f = np.geomspace(20.0, 500.0, 300)
    s = spline_basis(f, NODES)
    sigma = 0.05
    m = np.array([1, 2])                                           # two groups of modes, with m' = 1 and 2
    r = np.stack([0.3 * f ** (-7 / 6) * np.exp(1j * f / 11.0), 0.8 * f ** (-7 / 6) * np.exp(1j * f / 13.0)])
    w = np.ones_like(f) / np.sum(np.abs(r[1]) ** 2) * 400
    phases = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    e = np.exp(1j * m[:, None] * phases[None, :])
    h_true = (e[:, 3] @ r) * factor(s, rng.normal(0, sigma, 10), rng.normal(0, sigma, 10))
    d = h_true + (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) / np.sqrt(2 * w)
    y = (r * np.conj(d) * w) @ s
    gram = np.conj(r).T[:, :, None] * r.T[:, None, :] * w[:, None, None]
    terms = np.asarray(phase_terms(jnp.asarray(y), jnp.asarray(gram), jnp.asarray(s), jnp.full(20, sigma ** 2),
                                   jnp.asarray(e)))
    assert terms[0] == 0.0                                          # a phase far from the signal's: no correction
    for n in (3,):
        h = e[:, n] @ r
        log_l0 = np.real(np.sum(np.conj(d) * h * w)) - 0.5 * np.sum(np.abs(h) ** 2 * w)
        eps = rng.normal(0, sigma, (100000, 20))
        k = factor(s, eps[:, :10].T, eps[:, 10:].T).T
        draws = np.real(np.sum(np.conj(d) * h * k * w, axis=1)) - 0.5 * np.sum(np.abs(h * k) ** 2 * w, axis=1)
        monte_carlo = logsumexp(draws) - np.log(draws.size)
        assert abs(monte_carlo - log_l0) > 0.05                    # the marginal matters here
        assert abs(log_l0 + terms[n] - monte_carlo) < 0.03


def _two_mode_signal(rng, snr, x_A, x_phi, sigma, phase=3):
    """Data with a signal of two groups of modes (m' = 1, 2) at the phase of index ``phase`` of 8, calibrated with the
    values x_A, x_phi at the nodes, and the arguments of ``phase_terms`` for a prior of standard deviation ``sigma``."""
    f = np.geomspace(20.0, 500.0, 600)
    s = spline_basis(f, NODES)
    r = np.stack([0.3 * f ** (-7 / 6) * np.exp(1j * f / 11.0), 0.8 * f ** (-7 / 6) * np.exp(1j * f / 13.0)])
    w = np.ones_like(f) / np.sum(np.abs(r[1]) ** 2) * snr ** 2
    e = np.exp(1j * np.array([1, 2])[:, None] * np.linspace(0, 2 * np.pi, 8, endpoint=False)[None, :])
    d = (e[:, phase] @ r) * factor(s, x_A, x_phi) + (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) / np.sqrt(2 * w)
    y = (r * np.conj(d) * w) @ s
    gram = np.conj(r).T[:, :, None] * r.T[:, None, :] * w[:, None, None]
    return [jnp.asarray(a) for a in (y, gram, s, np.full(20, sigma ** 2), e)]


def test_the_conditional_posterior_of_the_nodes():
    from gwsl.calibration import conditional_nodes, draw_nodes

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(2)
    x_A, x_phi = 0.03 * np.sin(np.arange(10) / 2), 0.03 * np.cos(np.arange(10) / 3)
    # a narrow prior: the posterior is the prior
    mean, cov = conditional_nodes(*_two_mode_signal(rng, 30, x_A, x_phi, 1e-4))
    assert np.max(np.abs(mean[3])) < 1e-6 and np.allclose(cov[3], 1e-8 * np.eye(10)[None], rtol=0, atol=1e-10)
    # a loud signal and a wide prior: the posterior recovers the injected calibration at the true phase
    args = _two_mode_signal(rng, 3000, x_A, x_phi, 0.5)
    mean, cov = conditional_nodes(*args)
    sd = np.sqrt(np.concatenate([np.diagonal(cov[3, 0]), np.diagonal(cov[3, 1])]))
    error = np.asarray(mean[3]) - np.concatenate([x_A, x_phi])
    # within the noise, up to the terms of second order in the shift that the expansion about the prior mean leaves out
    assert np.max(sd[[*range(8), *range(10, 18)]]) < 0.01 and np.all(np.abs(error) < 4 * sd + 0.03 ** 2)
    # the phase is drawn with the weights given (here all on the true phase), and the values from its Gaussian
    log_l = np.where(np.arange(8) == 3, 0.0, -np.inf)
    prior = {"H1": {"mu_A": np.zeros(10), "mu_phi": np.zeros(10), "sigma_A": np.full(10, 0.5),
                    "sigma_phi": np.full(10, 0.5)}}
    nodes, j = draw_nodes(log_l, {"H1": (mean, cov)}, prior, np.random.default_rng(0))
    assert j == 3 and np.max(np.abs(nodes["H1"][0] - x_A)[:8]) < 0.01
