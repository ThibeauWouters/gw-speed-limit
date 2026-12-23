"""Sampling coordinates in which the posterior is close to uncorrelated.

The prior of an event (``gwsl.prior``) is defined in coordinates close to the physical parameters, in which the
posterior has long, narrow ridges: the chirp mass is measured far better than the mass ratio, the effective spin far
better than the two spins, and the distance is degenerate with the inclination and the sky position. A sampler that
moves along straight lines or along the differences between live points then takes many small steps. Following
Roulet et al. (2022), we sample instead in

- the logarithm of the mass ratio, ln q, whose posterior is one-sided against q = 1;
- the effective spin chi_eff = (chi_1 + q chi_2) / (1 + q), and the position ``cumchidiff``, between 0 and 1, along the
  segment of the line of constant chi_eff that lies inside the prior;
- d_hat = d_L / (M_c^(5/6) R), with R the response of the network to the source (see ``network_response``), which is
  proportional to the inverse of the signal-to-noise ratio and so nearly uncorrelated with the orientation and sky;
- the linear-free arrival time tau (see ``linear_free_shift``), such that changing the masses and spins at fixed tau
  does not shift the waveform in time.

The other coordinates are those of the prior. The prior itself is unchanged: ``SamplingCoordinates`` maps the new
coordinates to those of the prior, and adds the logarithm of the Jacobian of the map to the log prior density.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from .detectors import detector, response
from .prior import PrecessingPrior, Prior, TidalPrior
from .share import shareable
from .waveforms import AMPLITUDE_PHASE

SHIFT_MAX = 0.05       # the largest linear-free time shift [s]


def network_weights(fd, detectors):
    """The share of each detector in the sensitivity of the network to the inspiral, sum_f f^(-7/3) / S_n(f),
    normalised to a sum of one."""
    w = {det: float(np.sum(fd.f ** (-7 / 3) / fd.psd[det])) for det in detectors}
    return {det: v / sum(w.values()) for det, v in w.items()}


def network_response(weights, gmst, ra, dec, psi, iota):
    """R = sqrt(sum_det w_det |F_+ (1 + cos^2 iota) / 2 - i F_x cos iota|^2), such that the signal-to-noise ratio is
    proportional to M_c^(5/6) R / d_L.

    Args:
        weights: the share of each detector (see ``network_weights``).
        gmst: the Greenwich mean sidereal time at the trigger [rad].
        ra, dec, psi, iota: the sky position, polarisation angle and inclination [rad].
    """
    cos_iota = jnp.cos(iota)
    r2 = 0.0
    for name, w in weights.items():
        f_plus, f_cross, _ = response(detector(name), ra, dec, psi, gmst)
        r2 = r2 + w * ((f_plus * 0.5 * (1 + cos_iota ** 2)) ** 2 + (f_cross * cos_iota) ** 2)
    return jnp.sqrt(r2)


def linear_free_shift(f_centres, weights, f_edges, phase, waveform, f_ref):
    """The linear-free time shift for a fiducial: the function that gives, for the intrinsic parameters of a waveform,
    the slope b / (2 pi) of the weighted least-squares fit Psi(f) - Psi'(f) = a + b f over the bins, where Psi is the
    phase of the (2, 2) mode and Psi' that of the fiducial.

    The part of the phase difference to the fiducial that is linear in frequency is a shift in time (and phase), so at
    fixed tau = t - b / (2 pi), a change of the masses and spins only changes the phase by its non-linear part. The
    shift depends only on the intrinsic parameters, so the map from t to tau has a Jacobian of one. It is clipped to
    +/- ``SHIFT_MAX`` and, as in the single-precision likelihood, computed in single precision.

    Args:
        f_centres: the centres of the bins [Hz].
        weights: the weight of each bin (the signal-to-noise ratio squared of the fiducial in it).
        f_edges: the edges of the bins [Hz].
        phase: the phase of the fiducial at the edges of the bins.
        waveform: the name of the model in ``gwsl.waveforms.AMPLITUDE_PHASE``.
        f_ref: the reference frequency [Hz].
    """
    w = (np.asarray(weights) / np.sum(weights)).astype(np.float32)
    x = np.asarray(f_centres, np.float32)
    x_c = x - np.sum(w * x)
    norm = np.float32(np.sum(w * x_c ** 2))
    # the slope is sum_b w_b x_b d_b / norm / (2 pi), with the products and the factor in single precision, as XLA
    # folds them when they are constants (1 / norm times 1 / (2 pi)), which keeps the shift bit for bit that of a
    # function compiled for each fiducial
    factor = (np.float32(1) / norm) * (np.float32(1) / np.float32(2 * np.pi))
    return LinearFreeShift(w * x_c, factor, np.asarray(f_edges, np.float32), np.asarray(phase, np.float32), waveform,
                           f_ref)


class LinearFreeShift:
    """The linear-free time shift of a fiducial (see ``linear_free_shift``), as a function of the intrinsic
    parameters. It is a pytree whose leaves are the tables of the fiducial, so that a compiled function that takes it
    as an argument serves every fiducial with the same number of bins, waveform and f_ref.

    Args:
        weights: the weight of each bin in the slope, w_b (f_b - mean f), in single precision.
        factor: 1 / (2 pi sum_b w_b (f_b - mean f)^2), in single precision.
        f_edges, phase: the edges of the bins [Hz] and the phase of the fiducial there, in single precision.
        waveform, f_ref: as for ``linear_free_shift``.
    """

    def __init__(self, weights, factor, f_edges, phase, waveform, f_ref):
        self.weights, self.factor, self.f_edges, self.phase = weights, factor, f_edges, phase
        self.waveform, self.f_ref = waveform, f_ref

    def __call__(self, p):
        model = AMPLITUDE_PHASE[self.waveform]
        dtype = jnp.result_type(*p.values())
        with jax.enable_x64(False), warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Explicitly requested dtype float64")
            _, psi = model(self.f_edges, {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}, self.f_ref)
            d = psi - self.phase
            d = 0.5 * (d[1:] + d[:-1])
            out = jnp.clip(jnp.sum(self.weights * d) * self.factor, -SHIFT_MAX, SHIFT_MAX)
        return out.astype(dtype)


jax.tree_util.register_pytree_node(
    LinearFreeShift, lambda s: ((s.weights, s.factor, s.f_edges, s.phase), (s.waveform, s.f_ref)),
    lambda aux, leaves: LinearFreeShift(*leaves, *aux))


def _antenna(tensor, n, psi):
    """F_+ and F_x of a detector tensor for Earth-fixed directions n (k, 3) and polarisation angles psi (k,), as
    ``gwsl.detectors.response``, and the polarisation axis m."""
    a, b = _sky_frame(n)
    m = -a * np.sin(psi)[:, None] - b * np.cos(psi)[:, None]
    k = -a * np.cos(psi)[:, None] + b * np.sin(psi)[:, None]
    m_d, k_d = m @ tensor, k @ tensor
    return np.sum(m_d * m, 1) - np.sum(k_d * k, 1), np.sum(m_d * k, 1) + np.sum(k_d * m, 1), m


def _sky_frame(n):
    """The unit vectors of increasing polar angle and azimuth at directions n (..., 3)."""
    xp = jnp if isinstance(n, jax.Array) else np
    st = xp.maximum(xp.hypot(n[..., 0], n[..., 1]), 1e-30)
    cp, sp = n[..., 0] / st, n[..., 1] / st
    return xp.stack([cp * n[..., 2], sp * n[..., 2], -st], -1), xp.stack([-sp, cp, xp.zeros_like(st)], -1)


def mirror_planes(detectors, weights, n_draws=4000, seed=0):
    """The planes through the centre of the Earth across which the image of a source looks to the network much like
    the source: the moves between the modes of the sky (and of the polarisation) that a few detectors cannot tell
    apart.

    The image of a source across a plane has the image of its direction and of its polarisation axis, and the opposite
    sign of h_x. Its share of the response of the network is the mean over the sky and the polarisation of
    sum_det w_det (F_+ F_+' - F_x F_x') over the mean of sum_det w_det (F_+^2 + F_x^2), largest for a shift of the
    polarisation angle of the image. For two or more detectors, the planes are those that hold the baseline of the
    first two, which keeps the delay between them: the two with the largest share; with three, also the plane of the
    three sites, which keeps both delays. Planes with a share below 0.3 are left out. For each plane there are two
    moves: with the shift of the polarisation angle, and with the angle drawn anew (as the best shift depends on the
    place in the sky).

    Args:
        detectors: the names of the detectors.
        weights: the share of each detector in the network (see ``network_weights``).

    Returns:
        (moves, 4): the unit normal of the plane in Earth-fixed coordinates, and the shift of the polarisation angle,
        or -1 to draw it anew; empty for one detector.
    """
    tensors = [detector(name).tensor for name in detectors]
    sites = np.stack([detector(name).vertex for name in detectors])
    w = np.asarray(weights, float)
    if len(detectors) < 2:
        return np.zeros((0, 4))
    rng = np.random.default_rng(seed)
    n = rng.normal(size=(n_draws, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    psi = rng.uniform(0, np.pi, n_draws)
    response = [_antenna(t, n, psi) for t in tensors]
    norm = sum(wd * np.mean(f[0] ** 2 + f[1] ** 2) for wd, f in zip(w, response, strict=True))

    def share(normal):
        """The share of the image across a plane, and its best shift of the polarisation angle."""
        n_image = n - 2 * (n @ normal)[:, None] * normal
        m = response[0][2]
        m_image = m - 2 * (m @ normal)[:, None] * normal
        a, b = _sky_frame(n_image)
        psi_image = np.arctan2(-np.sum(m_image * a, 1), -np.sum(m_image * b, 1))
        A = B = 0.0
        for wd, t, f in zip(w, tensors, response, strict=True):
            g, g45 = _antenna(t, n_image, psi_image), _antenna(t, n_image, psi_image + np.pi / 4)
            A += wd * np.mean(f[0] * g[0] - f[1] * g[1])
            B += wd * np.mean(f[0] * g45[0] - f[1] * g45[1])
        return np.hypot(A, B) / norm, (0.5 * np.arctan2(B, A)) % np.pi

    baseline = sites[1] - sites[0]
    baseline /= np.linalg.norm(baseline)
    e_1 = np.cross(baseline, [0.0, 0.0, 1.0] if abs(baseline[2]) < 0.9 else [1.0, 0.0, 0.0])
    e_1 /= np.linalg.norm(e_1)
    e_2 = np.cross(baseline, e_1)
    angles = np.linspace(0, np.pi, 180, endpoint=False)
    shares = np.array([share(np.cos(a) * e_1 + np.sin(a) * e_2)[0] for a in angles])
    peaks = [k for k in np.argsort(-shares) if shares[k] >= shares[k - 1] and shares[k] >= shares[(k + 1) % len(shares)]]
    normals = [np.cos(angles[k]) * e_1 + np.sin(angles[k]) * e_2 for k in peaks[:2]]
    if len(detectors) == 3:
        normal = np.cross(baseline, sites[2] - sites[0])
        normals.append(normal / np.linalg.norm(normal))
    rows = [(normal, *share(normal)) for normal in normals]
    rows = [r for r in rows if r[1] >= 0.3]
    return np.array([[*normal, shift] for normal, _, shift in rows] + [[*normal, -1.0] for normal, _, _ in rows])


class SamplingCoordinates:
    """The prior of an event in the sampling coordinates of this module.

    For a precessing waveform (``gwsl.prior.PrecessingPrior``), the spins keep their magnitudes and azimuths, the
    tilts and theta_JN are sampled as their cosines (their isotropic priors are uniform in the cosine), theta_JN takes
    the place of the inclination in the response of the network, and the linear-free time is that of the (2, 2) mode
    of IMRPhenomD at the components of the spins along the orbital angular momentum, which carries the part of the
    phase that is linear in frequency at a fraction of the cost of the precessing waveform.

    Args:
        prior: the prior (a ``gwsl.prior.Prior``, ``NSBHPrior``, ``BNSPrior``, ``TidalPrior``, ``FixedSkyNSBHPrior`` or
            ``PrecessingPrior``).
        weights: the share of each detector in the network (see ``network_weights``).
        gmst: the Greenwich mean sidereal time at the trigger [rad].
        shift: the linear-free time shift, a function of the intrinsic parameters (see ``linear_free_shift``), or None
            for none, in which case tau is the time coordinate of the prior.
    """

    def __init__(self, prior, weights, gmst, shift=None):
        if not isinstance(prior, (Prior, TidalPrior)):
            raise NotImplementedError(f"no sampling coordinates for {type(prior).__name__}")
        self.prior, self.weights, self.gmst, self.shift = prior, weights, gmst, shift
        self._layout()

    def _layout(self):
        """What follows from the kind of prior: the coordinates and how they map to those of the prior."""
        prior = self.prior
        self.tidal = isinstance(prior, TidalPrior)
        self.precessing = isinstance(prior, PrecessingPrior)
        self.time = "t_c" if self.tidal else "t_det"
        self.a_max = prior.bounds.a_max
        self.a_max_2 = getattr(prior.bounds, "a_max_2", self.a_max)
        if self.precessing:
            new = {"q": "lnq", "tilt_1": "cos_tilt_1", "tilt_2": "cos_tilt_2", "theta_jn": "cos_theta_jn",
                   "d_L": "d_hat", self.time: "tau"}
        else:
            new = {"q": "lnq", "chi_1": "chi_eff", "chi_2": "cumchidiff", "d_L": "d_hat", self.time: "tau"}
        self.new = new
        self.sampled = [new.get(k, k) for k in prior.sampled]
        self.periodic = prior.periodic
        self.intrinsic = [k for k in ("M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2") if k in prior.sampled]

    def _sky(self, c):
        if self.tidal:
            return jnp.asarray(self.prior.ra), jnp.asarray(self.prior.dec)
        return self.prior.sky(c["zenith"], c["azimuth"])

    def _spin_line(self, chi_eff, q):
        """The range of chi_2 on the line chi_1 + q chi_2 = (1 + q) chi_eff inside the square |chi_1|, |chi_2| <= a_max
        (for a neutron-star-black-hole binary the rectangle |chi_1| <= a_max, |chi_2| <= a_max_2, which some lines miss: the
        range is then empty, its lower end above its upper one)."""
        a, a_2 = self.a_max, self.a_max_2
        return jnp.maximum(-a_2, ((1 + q) * chi_eff - a) / q), jnp.minimum(a_2, ((1 + q) * chi_eff + a) / q)

    def _shift(self, b):
        if self.shift is None:
            return 0.0
        if self.precessing:
            return self.shift({"M_c": b["M_c"], "q": b["q"], "chi_1": b["a_1"] * jnp.cos(b["tilt_1"]),
                               "chi_2": b["a_2"] * jnp.cos(b["tilt_2"])})
        return self.shift(self.shift_parameters(b))

    def shift_parameters(self, b):
        """The parameters of the waveform that the linear-free shift of an aligned-spin binary depends on."""
        return {k: b[k] for k in self.intrinsic}

    def _scale(self, b):
        """M_c^(5/6) R, which maps d_hat to d_L."""
        ra, dec = self._sky(b)
        iota = b["theta_jn"] if self.precessing else b["iota"]
        return b["M_c"] ** (5 / 6) * network_response(self.weights, self.gmst, ra, dec, b["psi"], iota)

    def to_prior(self, c, shift=None):
        """Map the sampling coordinates to those of the prior; also returns the log of the Jacobian of the map. The
        linear-free shift is that of the fiducial unless ``shift`` gives its value (see ``gwsl.kernels``, which
        computes it together with the likelihood)."""
        b = {k: v for k, v in c.items() if k not in self.new.values()}
        q = jnp.exp(c["lnq"])
        b["q"] = q
        log_jacobian = c["lnq"]
        if self.precessing:
            for k in ("tilt_1", "tilt_2", "theta_jn"):
                b[k] = jnp.arccos(c[f"cos_{k}"])
                log_jacobian = log_jacobian - 0.5 * jnp.log1p(-c[f"cos_{k}"] ** 2)
        else:
            lo, hi = self._spin_line(c["chi_eff"], q)
            b["chi_2"] = lo + c["cumchidiff"] * (hi - lo)
            b["chi_1"] = (1 + q) * c["chi_eff"] - q * b["chi_2"]
            log_jacobian = log_jacobian + jnp.log((1 + q) * (hi - lo))
        scale = self._scale(b)
        b["d_L"] = c["d_hat"] * scale
        b[self.time] = c["tau"] + (self._shift(b) if shift is None else shift)
        return b, log_jacobian + jnp.log(scale)

    def from_prior(self, b):
        """Map the coordinates of the prior to the sampling coordinates (the inverse of ``to_prior``)."""
        c = {k: v for k, v in b.items() if k not in self.new}
        c["lnq"] = jnp.log(b["q"])
        if self.precessing:
            for k in ("tilt_1", "tilt_2", "theta_jn"):
                c[f"cos_{k}"] = jnp.cos(b[k])
        else:
            q = b["q"]
            c["chi_eff"] = (b["chi_1"] + q * b["chi_2"]) / (1 + q)
            lo, hi = self._spin_line(c["chi_eff"], q)
            c["cumchidiff"] = (b["chi_2"] - lo) / (hi - lo)
        c["d_hat"] = b["d_L"] / self._scale(b)
        c["tau"] = b[self.time] - self._shift(b)
        return c

    def to_physical(self, c, shift=None):
        """Map the sampling coordinates to the physical parameters used by the likelihood (``shift`` as in
        ``to_prior``)."""
        return self.prior.to_physical(self.to_prior(c, shift)[0])

    def log_prior(self, c, shift=None):
        """The log prior density in the sampling coordinates (minus infinity outside the prior; ``shift`` as in
        ``to_prior``)."""
        b, log_jacobian = self.to_prior(c, shift)
        inside = (c["lnq"] < 0) & (c["d_hat"] > 0)
        if self.precessing:
            for k in ("cos_tilt_1", "cos_tilt_2", "cos_theta_jn"):
                inside &= jnp.abs(c[k]) < 1
        else:
            lo, hi = self._spin_line(c["chi_eff"], b["q"])
            inside &= (c["cumchidiff"] > 0) & (c["cumchidiff"] < 1) & (hi > lo)
        return jnp.where(inside, self.prior.log_prior(b) + log_jacobian, -jnp.inf)

    def mirror(self, c, move, u):
        """The image of a point across the plane of a mirror move (a row of ``mirror_planes``): the image of the sky
        direction and of the polarisation, and the opposite sign of h_x (the inclination, or for a precessing waveform
        theta_JN, reflected about pi / 2, and phi_JL turned by pi). ``u``, uniform in (0, 1), draws the polarisation
        angle of a move that draws it anew. Returns the image and the log of the Jacobian of the map in the sampling
        coordinates, which only the polar angle of the sky contributes to."""
        if self.tidal:
            raise ValueError("the sky is fixed: no mirror moves")
        basis = jnp.asarray(self.prior.basis, c["zenith"].dtype)
        normal, shift = move[:3], move[3]
        sz, cz = jnp.sin(c["zenith"]), jnp.cos(c["zenith"])
        n = basis @ jnp.stack([sz * jnp.cos(c["azimuth"]), sz * jnp.sin(c["azimuth"]), cz])
        a, b = _sky_frame(n)
        m = -a * jnp.sin(c["psi"]) - b * jnp.cos(c["psi"])
        n, m = n - 2 * (n @ normal) * normal, m - 2 * (m @ normal) * normal
        k = basis.T @ n
        out = dict(c)
        out["zenith"] = jnp.arccos(jnp.clip(k[2], -1.0, 1.0))
        out["azimuth"] = jnp.mod(jnp.arctan2(k[1], k[0]), 2 * np.pi)
        a, b = _sky_frame(n)
        psi = jnp.mod(jnp.arctan2(-jnp.sum(m * a), -jnp.sum(m * b)) + shift, np.pi)
        out["psi"] = jnp.where(shift < 0, np.pi * u, psi)
        if self.precessing:
            out["cos_theta_jn"] = -c["cos_theta_jn"]
            out["phi_jl"] = jnp.mod(c["phi_jl"] + np.pi, 2 * np.pi)
        else:
            out["iota"] = np.pi - c["iota"]
        log_jacobian = jnp.log(jnp.abs(sz)) - jnp.log(jnp.maximum(jnp.abs(jnp.sin(out["zenith"])), 1e-30))
        return out, log_jacobian

    def box(self, d_hat_max):
        """The range of each sampling coordinate, for a sampler on a unit cube (``gwsl.de``): that of the prior for
        the coordinates it shares with the prior, the full range of the others, d_hat up to ``d_hat_max``, and tau over
        the range of the time of the prior widened by the largest shift."""
        out = {}
        for k in self.sampled:
            if k == "lnq":
                out[k] = (float(np.log(self.prior.bounds.q_min)), 0.0)
            elif k == "chi_eff":
                a = max(self.a_max, self.a_max_2)
                out[k] = (-a, a)
            elif k == "cumchidiff":
                out[k] = (0.0, 1.0)
            elif k.startswith("cos_"):
                out[k] = (-1.0, 1.0)
            elif k == "d_hat":
                out[k] = (0.0, d_hat_max)
            elif k == "tau":
                lo, hi = self.prior.box[self.time]
                out[k] = (lo - SHIFT_MAX, hi + SHIFT_MAX)
            else:
                out[k] = tuple(float(x) for x in self.prior.box[k])
        return out

    def sample(self, rng, n):
        """Draw n points from the prior, in the sampling coordinates."""
        b = self.prior.sample(rng, n)
        c = _from_prior_many(self, {k: jnp.asarray(v) for k, v in b.items()})
        return {k: np.asarray(v) for k, v in c.items()}


# The sampling coordinates are a pytree of the prior, the weights of the detectors, the sidereal time and the shift, so
# that their maps compile once for all the stages and events of the same kind (see ``gwsl.prior``).
def _unflatten(_, leaves):
    out = object.__new__(SamplingCoordinates)
    out.prior, out.weights, out.gmst, out.shift = leaves
    out._layout()
    return out


jax.tree_util.register_pytree_node(SamplingCoordinates, lambda c: ((c.prior, c.weights, c.gmst, c.shift), None),
                                   _unflatten)


@jax.jit
def _from_prior_many(coordinates, b):
    return jax.vmap(coordinates.from_prior)(b)

shareable(LinearFreeShift, static=("f_ref",))
