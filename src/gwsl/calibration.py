"""The calibration uncertainty of the detectors, and its analytic marginalisation.

The LVK analyses model the uncertainty in the calibration of each detector, following bilby, by multiplying the
waveform in that detector by

    K(f) = (1 + dA(f)) (2 + i dphi(f)) / (2 - i dphi(f)),

where dA and dphi are cubic splines in log f through a set of nodes (10 per detector), whose values have independent
Gaussian priors, given with the analysis (``calibration_prior``). The splines are linear in the values at the nodes,
dA(f) = sum_k S_k(f) x_k (``spline_basis``).

Rather than sampling the 20 values of each detector, we marginalise over them analytically in every likelihood call:

1. the mean of the prior is applied exactly, by dividing the data by K at the mean and multiplying the PSD by |K|^2
   there, i.e. by analysing the data calibrated with the mean of the prior;
2. the fluctuations about the mean, eps, enter <d | h> and <h | h> to first and second order, and the log likelihood,
   marginalised over the phase, is expanded to second order in eps and integrated against their Gaussian prior in
   closed form (``marginal``):

       ln L_marg = ln L(0) + g^T (F + Sigma^-1)^-1 g / 2 - ln det(1 + Sigma F) / 2,

   with g and F the gradient and minus the Hessian of ln L at eps = 0, and Sigma the prior covariance.
"""
import re
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import i0e, i1e

SHIFT_MAX = 3.0        # the largest shift of the calibration preferred by the data for which the expansion is used


def calibration_prior(priors, detectors):
    """The prior on the calibration of each detector, from the LVK priors of an event (``lvk_metadata.json``).

    Returns:
        For each detector, the node frequencies [Hz] and the means and standard deviations of the amplitude and
        phase at the nodes, as arrays: ``{"f", "mu_A", "sigma_A", "mu_phi", "sigma_phi"}``.
    """
    out = {}
    for det in detectors:
        values = {"frequency": {}, "amplitude": {}, "phase": {}}
        for name, text in priors.items():
            match = re.fullmatch(rf"recalib_{det}_(frequency|amplitude|phase)_(\d+)", name)
            if match is None:
                continue
            kind, k = match.group(1), int(match.group(2))
            form = re.match(r"\s*(\w+)\(", text).group(1)
            args = dict(re.findall(r"(\w+)=([-+0-9.eE]+)(?=[,)])", text))
            if kind == "frequency":
                if form != "DeltaFunction":
                    raise NotImplementedError(f"the node frequency {name} is {form}, not fixed")
                values[kind][k] = float(args["peak"])
            else:
                if form != "Gaussian":
                    raise NotImplementedError(f"the prior on {name} is {form}, and only Gaussian is implemented")
                values[kind][k] = (float(args["mu"]), float(args["sigma"]))
        n = len(values["frequency"])
        if n == 0 or any(len(values[k]) != n for k in ("amplitude", "phase")):
            raise ValueError(f"the calibration prior of {det} is incomplete")
        a = np.array([values["amplitude"][k] for k in range(n)])
        p = np.array([values["phase"][k] for k in range(n)])
        out[det] = {"f": np.array([values["frequency"][k] for k in range(n)]), "mu_A": a[:, 0], "sigma_A": a[:, 1],
                    "mu_phi": p[:, 0], "sigma_phi": p[:, 1]}
    return out


# Events whose LVK priors on the calibration are not in the dataset: the prior is built from the released envelope as
# the analysis built it (the number of nodes, and whether the envelope is a correction of the data or of the template,
# as in LALInference for GWTC-1 and for the LALInference analyses of GWTC-2.1).
ENVELOPE = {name: {"n": 10, "correction": "template"}
            for name in ("GW170817", "GW170608", "GW190707_093326", "GW190720_000836", "GW190725_174728",
                         "GW190728_064510", "GW190924_021846")}


def envelope_prior(envelope, f_lo, f_hi, n=10, correction="data"):
    """The prior on the calibration of one detector from its uncertainty envelope, as bilby builds it
    (``CalibrationPriorDict.from_envelope_file``): n nodes equally spaced in log f from f_lo to f_hi, with Gaussian
    priors whose means and standard deviations are the median and the half-width of the envelope, interpolated to the
    nodes.

    Args:
        envelope: rows of the frequency and the median, lower and upper amplitude and phase.
        f_lo, f_hi: the range of the nodes [Hz].
        n: the number of nodes.
        correction: "data" if the envelope is that of a correction of the data (the amplitude is inverted and the phase
            negated), "template" if it is that of the template.
    """
    from scipy.interpolate import InterpolatedUnivariateSpline

    e = np.asarray(envelope, float).T
    if correction == "data":
        mu_a, mu_phi = 1 / e[1] - 1, -e[2]
        sigma_a, sigma_phi = np.abs(1 / e[3] - 1 / e[5]) / 2, np.abs(e[6] - e[4]) / 2
    elif correction == "template":
        mu_a, mu_phi = e[1] - 1, e[2]
        sigma_a, sigma_phi = np.abs(e[5] - e[3]) / 2, np.abs(e[6] - e[4]) / 2
    else:
        raise ValueError(f"unknown correction {correction}")
    nodes = np.exp(np.linspace(np.log(f_lo), np.log(f_hi), n))

    def at_nodes(y):
        return InterpolatedUnivariateSpline(np.log(e[0]), y)(np.log(nodes))

    floor = 1e-3          # some envelopes begin with a row of zero width, which would fix the value at that node
    return {"f": nodes, "mu_A": at_nodes(mu_a), "sigma_A": np.maximum(np.abs(at_nodes(sigma_a)), floor),
            "mu_phi": at_nodes(mu_phi), "sigma_phi": np.maximum(np.abs(at_nodes(sigma_phi)), floor)}


def event_calibration(event):
    """The prior on the calibration of each detector of an event: the LVK priors where the dataset holds them, and
    otherwise the prior built from the released envelopes as in ``ENVELOPE``, with nodes over the analysis band of
    each detector."""
    if any(k.startswith("recalib_") for k in event.priors):
        return calibration_prior(event.priors, event.detectors)
    name = event.info.get("gwosc_name", event.name)
    if name not in ENVELOPE or not set(event.detectors) <= set(event.calibration):
        raise NotImplementedError(f"no calibration prior for {event.name}")
    s = event.settings
    return {det: envelope_prior(event.calibration[det], s["f_min"][det], s["f_max"][det], **ENVELOPE[name])
            for det in event.detectors}


def _node_matrix(n):
    """The matrix that gives the second derivatives of the spline at the nodes from its values (LIGO-T2300140)."""
    t1 = np.zeros((n, n))
    t1[0, :3] = [-1, 2, -1]
    t1[-1, -3:] = [-1, 2, -1]
    t2 = np.zeros((n, n))
    for i in range(1, n - 1):
        t1[i, i - 1:i + 2] = [1 / 6, 2 / 3, 1 / 6]
        t2[i, i - 1:i + 2] = [1, -2, 1]
    return np.linalg.solve(t1, t2)


def within_nodes(f, f_nodes):
    """The frequencies, with those outside the nodes of a spline (by more than rounding) moved to the nearest end. A
    detector whose band starts above the lowest frequency of the analysis has no weight there (see
    ``gwsl.data.frequency_domain``), and its spline is held constant there rather than extrapolated as a cubic."""
    f = np.asarray(f, float)
    lo, hi = f_nodes[0] * (1 - 1e-9), f_nodes[-1] * (1 + 1e-9)
    return np.where(f < lo, f_nodes[0], np.where(f > hi, f_nodes[-1], f))


def spline_basis(f, f_nodes):
    """The basis S (len(f), n) of the spline through nodes equally spaced in log f, as in bilby: the spline through
    the values x at the nodes is S @ x."""
    n = len(f_nodes)
    log_nodes = np.linspace(np.log10(f_nodes[0]), np.log10(f_nodes[-1]), n)
    if not np.allclose(log_nodes, np.log10(f_nodes), rtol=0, atol=1e-6):
        raise ValueError("the nodes are not equally spaced in log f")
    x = (np.log10(within_nodes(f, f_nodes)) - log_nodes[0]) / (log_nodes[1] - log_nodes[0])
    i = np.clip(np.floor(x).astype(int), 0, n - 2)
    b = x - i
    a = 1 - b
    c, d = (a ** 3 - a) / 6, (b ** 3 - b) / 6
    m = _node_matrix(n)
    s = np.zeros((len(f), n))
    rows = np.arange(len(f))
    s[rows, i] += a
    s[rows, i + 1] += b
    s += c[:, None] * m[i] + d[:, None] * m[i + 1]
    return s


def factor(basis, x_A, x_phi):
    """K(f) for the values x_A and x_phi at the nodes."""
    d_A, d_phi = basis @ x_A, basis @ x_phi
    return (1 + d_A) * (2 + 1j * d_phi) / (2 - 1j * d_phi)


def calibrated(fd, prior):
    """The data calibrated with the mean of the prior: in each detector, the data divided by K at the mean, and the
    PSD divided by |K|^2 there, so that a waveform h in these data is the waveform h K in the original data."""
    data, psd = dict(fd.data), dict(fd.psd)
    for det, p in prior.items():
        k = factor(spline_basis(fd.f, p["f"]), p["mu_A"], p["mu_phi"])
        data[det], psd[det] = fd.data[det] / k, fd.psd[det] / np.abs(k) ** 2
    return replace(fd, data=data, psd=psd)


def variances(prior, detectors):
    """The prior variances of the values at the nodes, for each detector those of the amplitude and then of the
    phase, concatenated in the order of ``detectors`` (as ``marginal`` takes them)."""
    return np.concatenate([np.concatenate([prior[d]["sigma_A"] ** 2, prior[d]["sigma_phi"] ** 2]) for d in detectors])


def _cho_solve(chol, b):
    """Solve A x = b for a batch of A = L L^T, with L lower triangular (chol, (batch, n, n)) and b of shape (batch, n)
    or (batch, n, k)."""
    from jax.scipy.linalg import solve_triangular

    vector = b.ndim == 2
    y = solve_triangular(chol, b[..., None] if vector else b, lower=True)
    x = solve_triangular(jnp.swapaxes(chol, -1, -2), y, lower=False)
    return x[..., 0] if vector else x


def marginal(z_parts, hh_parts, bases, sigma2):
    """The log likelihood, marginalised over the phase and over the fluctuations of the calibration about the mean of
    its prior, in closed form.

    Args:
        z_parts: for each detector, the contributions to <d | h> (complex) at a set of frequencies or bins, whose sum
            is that detector's <d | h>, with the data calibrated with the mean of the prior.
        hh_parts: the same for <h | h> (real).
        bases: for each detector, the basis of the spline at the same frequencies or bins (see ``spline_basis``).
        sigma2: the prior variances, for each detector those of the amplitude and then of the phase at the nodes,
            concatenated.

    The matrix F + Sigma^-1, of size 2 n_det n, is block diagonal (one block for the amplitude and one for the phase of
    each detector) up to a correction of rank two from the curvature of the marginalisation over the phase, so the
    solve and the determinant reduce, with the Woodbury identity and the matrix determinant lemma, to 2 n_det Cholesky
    factorisations of n x n blocks and a 2 x 2 system. Where the expansion is not valid, i.e. where F + Sigma^-1 is not
    positive definite or the calibration preferred by the data is more than ``SHIFT_MAX`` standard deviations from the
    mean of the prior on any node (both happen only for waveforms that fit the data poorly), the log likelihood at the
    mean of the prior is returned instead. The computation is in the precision of its inputs.
    """
    n = bases[0].shape[-1]
    z0 = sum(jnp.sum(z) for z in z_parts)
    h0 = sum(jnp.sum(h) for h in hh_parts)
    az = jnp.abs(z0)
    u = z0 / az
    r = i1e(az) / i0e(az)
    r_prime = 1 - r / az - r * r
    gs, ws, vs, blocks = [], [], [], []
    for d, (z, h, s) in enumerate(zip(z_parts, hh_parts, bases, strict=True)):
        dz_A = jnp.conj(u) * (s.T @ z)
        dz_phi = -1j * dz_A
        w = jnp.concatenate([dz_A.real, dz_phi.real])
        v = jnp.concatenate([dz_A.imag, dz_phi.imag])
        g_k = s.T @ h
        g_kl = (s * h[:, None]).T @ s
        gs.append(r * w - jnp.concatenate([g_k, jnp.zeros_like(g_k)]))
        ws.append(w)
        vs.append(v)
        s2 = sigma2[2 * n * d:2 * n * (d + 1)]
        blocks += [g_kl + jnp.diag(1 / s2[:n]), g_kl + jnp.diag(1 / s2[n:])]
    blocks = jnp.stack(blocks)
    chol = jnp.linalg.cholesky(blocks)

    def solve(x):
        xb = x.reshape((blocks.shape[0], n) + x.shape[1:])
        return _cho_solve(chol, xb).reshape(x.shape)

    g = jnp.concatenate(gs)
    U = jnp.stack([jnp.concatenate(vs), jnp.concatenate(ws)], 1)
    C = jnp.stack([r / az, r_prime])
    d_g, d_u = solve(g), solve(U)
    K = jnp.eye(2, dtype=g.dtype) - C[:, None] * (U.T @ d_u)
    shift = d_g + d_u @ jnp.linalg.solve(K, C * (U.T @ d_g))
    det_k = jnp.linalg.det(K)
    log_det = (jnp.sum(jnp.log(sigma2)) + 2 * jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)))
               + jnp.log(jnp.maximum(det_k, 1e-30)))
    log_l0 = jnp.log(i0e(az)) + az - 0.5 * h0
    out = log_l0 + 0.5 * (g @ shift) - 0.5 * log_det
    ok = (det_k > 0) & (jnp.max(jnp.abs(shift) / jnp.sqrt(sigma2)) < SHIFT_MAX) & jnp.isfinite(out)
    return jnp.where(ok, out, log_l0)


def phase_terms(y, gram, basis, sigma2, e):
    """The calibration marginal of one detector for a likelihood marginalised over the phase numerically (IMRPhenomXPHM).

    The signal in the detector is h(phi) = sum_a exp(i m_a phi) R_a, over the groups of modes a. At a fixed phase, the
    log likelihood Re <d | h> - <h | h> / 2 is linear plus quadratic in the fluctuations of the calibration about the
    mean of its prior, without the logarithm of a Bessel function, so each phase has its own Gaussian integral over
    them, exact to second order, and the phase is marginalised afterwards. The amplitude and the phase of the
    calibration then decouple, with

        g_A = Re z - hh,   g_phi = -Im z,   M_A = H + diag(1 / sigma_A^2),   M_phi = H + diag(1 / sigma_phi^2),

    where z_k = <d | h S_k> and hh_k = <h | h S_k> at that phase, and H_kl = <h S_k | h S_l>.

    Args:
        y: (groups, nodes), sum over the points (frequencies or bins) of the contributions to <d | R_a> times the basis.
        gram: (points, groups, groups), the contributions of each point to <R_a | R_b>.
        basis: (points, nodes), the spline basis at the points.
        sigma2: (2 nodes,), the prior variances of the amplitude and then of the phase at the nodes.
        e: (groups, phases), exp(i m_a phi) at each phase.

    Returns:
        (phases,), the term to add to the log likelihood at each phase before the marginalisation over the phase. Where
        the expansion is not valid at a phase (the calibration preferred by the data is more than ``SHIFT_MAX`` standard
        deviations from the mean on any node), that phase gets no correction.
    """
    from jax import lax
    from jax.scipy.linalg import solve_triangular

    highest = lax.Precision.HIGHEST
    n = basis.shape[1]
    z = jnp.matmul(e.T, y, precision=highest)                                               # (phases, nodes)
    t = jnp.einsum("pj,pab->jab", basis, gram, precision=highest)                            # (nodes, groups, groups)
    q = jnp.einsum("pj,pk,pab->abjk", basis, basis, gram, precision=highest)                  # (groups, groups, n, n)
    w = jnp.conj(e)[:, None, :] * e[None, :, :]                                              # (groups, groups, phases)
    hh = jnp.real(jnp.einsum("abn,jab->nj", w, t, precision=highest))                         # (phases, nodes)
    h = jnp.real(jnp.einsum("abn,abjk->njk", w, q, precision=highest))                        # (phases, nodes, nodes)
    out, ok = 0.0, True
    for g, s2 in ((jnp.real(z) - hh, sigma2[:n]), (-jnp.imag(z), sigma2[n:])):
        chol = jnp.linalg.cholesky(h + jnp.diag(1 / s2)[None])
        x = solve_triangular(chol, g[:, :, None], lower=True)
        shift = solve_triangular(jnp.swapaxes(chol, 1, 2), x, lower=False)[..., 0]
        x = x[..., 0]
        out = out + (0.5 * jnp.sum(x * x, axis=1) - jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)), axis=1)
                     - 0.5 * jnp.sum(jnp.log(s2)))
        ok = ok & (jnp.max(jnp.abs(shift) / jnp.sqrt(s2)[None], axis=1) < SHIFT_MAX)
    return jnp.where(ok & jnp.isfinite(out), out, 0.0)


def conditional_nodes(y, gram, basis, sigma2, e):
    """The posterior of the fluctuations of the calibration of one detector about the mean of its prior, conditional on
    the source parameters, at each phase: the Gaussian whose integral ``phase_terms`` takes, with the same arguments.

    At a phase, the log likelihood is quadratic in the fluctuations eps (to second order, as the marginal assumes), and
    eps has the posterior N(M^-1 g, M^-1), with the amplitude and the phase independent (``phase_terms``). Over the
    phase it is the mixture of these with the posterior weights of the phases (``draw_nodes``).

    Returns:
        The mean (phases, 2 nodes) and the covariance (phases, 2, nodes, nodes) of the fluctuations of the amplitude
        and then of the phase at the nodes; where the expansion is not valid (``phase_terms``) the mean is not finite.
    """
    from jax import lax

    highest = lax.Precision.HIGHEST
    n = basis.shape[1]
    z = jnp.matmul(e.T, y, precision=highest)
    t = jnp.einsum("pj,pab->jab", basis, gram, precision=highest)
    q = jnp.einsum("pj,pk,pab->abjk", basis, basis, gram, precision=highest)
    w = jnp.conj(e)[:, None, :] * e[None, :, :]
    hh = jnp.real(jnp.einsum("abn,jab->nj", w, t, precision=highest))
    h = jnp.real(jnp.einsum("abn,abjk->njk", w, q, precision=highest))
    means, covs = [], []
    for g, s2 in ((jnp.real(z) - hh, sigma2[:n]), (-jnp.imag(z), sigma2[n:])):
        chol = jnp.linalg.cholesky(h + jnp.diag(1 / s2)[None])
        eye = jnp.broadcast_to(jnp.eye(n, dtype=chol.dtype), chol.shape)
        cov = _cho_solve(chol, eye)
        mean = jnp.einsum("pjk,pk->pj", cov, g)
        ok = jnp.max(jnp.abs(mean) / jnp.sqrt(s2)[None], axis=1) < SHIFT_MAX
        means.append(jnp.where(ok[:, None], mean, jnp.nan))
        covs.append(cov)
    return jnp.concatenate(means, axis=1), jnp.stack(covs, axis=1)


def draw_nodes(log_l, conditional, prior, rng):
    """One draw of the values at the nodes of every detector from their posterior conditional on the source
    parameters: a phase drawn with weights exp(log_l), then the values from the Gaussian at that phase.

    Args:
        log_l: (phases,) the log likelihood at each phase, with the calibration marginal.
        conditional: for each detector, the mean and covariance of ``conditional_nodes``.
        prior: the prior on the calibration (``calibration_prior``), whose means are added.
        rng: a ``numpy.random.Generator``.

    Returns:
        For each detector, ``(x_A, x_phi)``, the values of the amplitude and the phase at the nodes, and the phase.
    """
    log_l = np.asarray(log_l, float)
    p = np.exp(log_l - log_l.max())
    j = rng.choice(len(p), p=p / p.sum())
    out = {}
    for det, (mean, cov) in conditional.items():
        mean, cov = np.asarray(mean[j], float), np.asarray(cov[j], float)
        n = cov.shape[-1]
        if not np.all(np.isfinite(mean)):           # the expansion is not valid here: the prior (no correction)
            mean, cov = np.zeros(2 * n), np.stack([np.diag(prior[det]["sigma_A"] ** 2),
                                                   np.diag(prior[det]["sigma_phi"] ** 2)])
        eps = [rng.multivariate_normal(mean[k * n:(k + 1) * n], cov[k]) for k in range(2)]
        out[det] = (prior[det]["mu_A"] + eps[0], prior[det]["mu_phi"] + eps[1])
    return out, j
