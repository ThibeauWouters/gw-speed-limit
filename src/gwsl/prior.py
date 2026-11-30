"""The prior, and the coordinates in which the parameters are sampled.

The prior of each event is read from the LVK analysis of that event, such that every event in the catalogue is
analysed with the prior the LVK used. For IMRPhenomD, which only has spins aligned with the orbital angular momentum,
the LVK prior on the spin vectors (uniform magnitudes and isotropic directions) is replaced by the prior it implies on
their components along the orbital angular momentum.

The sky position is sampled in coordinates attached to the line between the first two detectors, and the time as the
arrival time at the first detector, which removes the strongest correlations between the sky position and the time.
The LVK analyses sample the sky in the same way.

For a binary neutron star with a known host galaxy the sky position is fixed (``TidalPrior``), and the tidal
deformabilities of the two stars are sampled in addition. Where the dataset does not hold the LVK prior of an event,
the prior is the one published with the LVK analysis (``PUBLISHED``).
"""
import re
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from .detectors import detector, response

SAMPLED = ["M_c", "q", "chi_1", "chi_2", "d_L", "iota", "zenith", "azimuth", "psi", "t_det"]
PERIODIC = {"azimuth": 2 * np.pi, "psi": np.pi}


def _arguments(text, name):
    """The keyword arguments of a prior written as text by bilby, e.g. ``Uniform(minimum=0, maximum=1, ...)``."""
    match = re.match(r"\s*(\w+)\((.*)\)\s*$", text)
    if match is None:
        raise ValueError(f"cannot read the prior on {name}: {text}")
    values = {}
    for key, value in re.findall(r"(\w+)=([-+0-9.eE]+)(?=[,)]|$)", match.group(2)):
        values[key] = float(value)
    return match.group(1), values


def component_masses(M_c, q):
    """The component masses (m_1, m_2) for a chirp mass M_c and a mass ratio q = m_2 / m_1."""
    m_1 = M_c * (1 + q) ** 0.2 / q ** 0.6
    return m_1, q * m_1


@dataclass(frozen=True)
class Bounds:
    """The ranges of the prior of an event.

    Attributes:
        M_c: the range of the detector-frame chirp mass [solar masses].
        q_min: the smallest mass ratio.
        a_max: the largest spin magnitude.
        d_L: the range of the luminosity distance [Mpc].
        t_c: the range of the arrival time at the centre of the Earth, relative to the trigger time [s].
    """

    M_c: tuple
    q_min: float
    a_max: float
    d_L: tuple
    t_c: tuple


def lvk_bounds(priors, trigger_time):
    """Read the ranges of the prior from the LVK priors of an event (``lvk_metadata.json``, ``priors``).

    Only the forms of the prior used by the LVK analyses that this code reproduces are accepted, and anything else
    raises an error rather than being silently replaced.
    """
    expected = {"chirp_mass": "UniformInComponentsChirpMass", "mass_ratio": "UniformInComponentsMassRatio",
                "a_1": "Uniform", "a_2": "Uniform", "luminosity_distance": "PowerLaw", "geocent_time": "Uniform"}
    args = {}
    for name, form in expected.items():
        kind, args[name] = _arguments(priors[name], name)
        if kind != form:
            raise NotImplementedError(f"the prior on {name} is {kind}, and only {form} is implemented")
    if args["luminosity_distance"]["alpha"] != 2 or args["a_1"] != args["a_2"] or args["mass_ratio"]["maximum"] != 1:
        raise NotImplementedError("only a distance prior proportional to d_L^2, the same prior on both spins and "
                                  "mass ratios up to 1 are implemented")
    time = args["geocent_time"]
    return Bounds(M_c=(args["chirp_mass"]["minimum"], args["chirp_mass"]["maximum"]),
                  q_min=args["mass_ratio"]["minimum"], a_max=args["a_1"]["maximum"],
                  d_L=(args["luminosity_distance"]["minimum"], args["luminosity_distance"]["maximum"]),
                  t_c=(time["minimum"] - trigger_time, time["maximum"] - trigger_time))


class Prior:
    """The prior of an event in the sampled coordinates, and the map from them to the physical parameters.

    The sampled coordinates are those in ``SAMPLED``: the masses, spins, distance and inclination as in the physical
    parameters, the sky position as a zenith and azimuth about the line from the second detector to the first, the
    polarisation angle, and ``t_det``, the arrival time at the first detector relative to the trigger time.

    Args:
        bounds: the ranges of the prior (from ``lvk_bounds``).
        detectors: the names of the detectors; the first two define the sky coordinates.
        gmst: the Greenwich mean sidereal time at the trigger [rad].
    """

    def __init__(self, bounds, detectors, gmst):
        self.bounds, self.gmst = bounds, gmst
        self.first = detector(detectors[0])
        baseline = self.first.vertex - detector(detectors[1]).vertex
        e_z = baseline / np.linalg.norm(baseline)
        e_x = np.cross([0.0, 0.0, 1.0], e_z)
        e_x /= np.linalg.norm(e_x)
        self.basis = jnp.asarray(np.stack([e_x, np.cross(e_z, e_x), e_z], axis=1))
        delay = np.linalg.norm(self.first.vertex) / 299792458.0
        self.box = {"M_c": bounds.M_c, "q": (bounds.q_min, 1.0), "chi_1": (-bounds.a_max, bounds.a_max),
                    "chi_2": (-bounds.a_max, bounds.a_max), "d_L": bounds.d_L, "iota": (0.0, np.pi),
                    "zenith": (0.0, np.pi), "azimuth": (0.0, 2 * np.pi), "psi": (0.0, np.pi),
                    "t_det": (bounds.t_c[0] - delay, bounds.t_c[1] + delay)}
        # normalisations of the mass, distance and time priors
        self.log_norm_q = np.log(quad(lambda q: (1 + q) ** 0.4 * q ** -1.2, bounds.q_min, 1.0)[0])
        lo, hi = bounds.M_c
        self.log_norm_M_c = np.log((hi ** 2 - lo ** 2) / 2)
        lo, hi = bounds.d_L
        self.log_norm_d_L = np.log((hi ** 3 - lo ** 3) / 3)
        self.log_norm_t = np.log(bounds.t_c[1] - bounds.t_c[0])
        # the LVK priors also require 1 <= m_2 <= m_1 <= 1000; we check that this never cuts into the prior here
        m_1, m_2 = component_masses(bounds.M_c[1], bounds.q_min)[0], component_masses(bounds.M_c[0], bounds.q_min)[1]
        if m_2 < 1 or m_1 > 1000:
            raise NotImplementedError("the constraint 1 <= m_2 <= m_1 <= 1000 cuts into the prior of this event")
        self._log_prior_many = jax.jit(jax.vmap(self.log_prior))
        self.sampled, self.periodic = SAMPLED, PERIODIC

    def to_physical(self, c):
        """Map the sampled coordinates to the physical parameters used by the likelihood."""
        z, a = c["zenith"], c["azimuth"]
        n = self.basis @ jnp.stack([jnp.sin(z) * jnp.cos(a), jnp.sin(z) * jnp.sin(a), jnp.cos(z)])
        p = {k: c[k] for k in ("M_c", "q", "chi_1", "chi_2", "d_L", "iota", "psi")}
        p["dec"] = jnp.arcsin(jnp.clip(n[2], -1.0, 1.0))
        p["ra"] = jnp.mod(jnp.arctan2(n[1], n[0]) + self.gmst, 2 * jnp.pi)
        p["t_c"] = c["t_det"] - response(self.first, p["ra"], p["dec"], 0.0, self.gmst)[2]
        return p

    def log_aligned_spin(self, chi):
        """The prior on an aligned spin implied by a uniform magnitude up to a_max and an isotropic direction."""
        a_max = self.bounds.a_max
        return jnp.log(-jnp.log(jnp.maximum(jnp.abs(chi), 1e-300) / a_max) / (2 * a_max))

    def log_prior(self, c):
        """The log prior density in the sampled coordinates (minus infinity outside the prior)."""
        p = self.to_physical(c)
        inside = jnp.all(jnp.array([(c[k] > lo) & (c[k] < hi) for k, (lo, hi) in self.box.items()]))
        inside &= (p["t_c"] > self.bounds.t_c[0]) & (p["t_c"] < self.bounds.t_c[1])
        log_p = (jnp.log(c["M_c"]) - self.log_norm_M_c
                 + 0.4 * jnp.log1p(c["q"]) - 1.2 * jnp.log(c["q"]) - self.log_norm_q
                 + self.log_aligned_spin(c["chi_1"]) + self.log_aligned_spin(c["chi_2"])
                 + 2 * jnp.log(c["d_L"]) - self.log_norm_d_L
                 + jnp.log(jnp.sin(c["iota"]) / 2) + jnp.log(jnp.sin(c["zenith"]) / 2) - jnp.log(2 * jnp.pi)
                 - jnp.log(jnp.pi) - self.log_norm_t)
        return jnp.where(inside, log_p, -jnp.inf)

    def sample(self, rng, n):
        """Draw n points from the prior, in the sampled coordinates."""
        out = {k: [] for k in SAMPLED}
        while len(out["M_c"]) < n:
            u = {k: rng.random(n) for k in SAMPLED}
            lo, hi = self.bounds.M_c
            c = {"M_c": np.sqrt(lo ** 2 + u["M_c"] * (hi ** 2 - lo ** 2))}
            q = np.linspace(self.bounds.q_min, 1.0, 100001)
            cdf = np.cumsum((1 + q) ** 0.4 * q ** -1.2)
            c["q"] = np.interp(u["q"], (cdf - cdf[0]) / (cdf[-1] - cdf[0]), q)
            for k in ("chi_1", "chi_2"):
                c[k] = self.bounds.a_max * rng.random(n) * (2 * u[k] - 1)
            lo, hi = self.bounds.d_L
            c["d_L"] = (lo ** 3 + u["d_L"] * (hi ** 3 - lo ** 3)) ** (1 / 3)
            c["iota"], c["zenith"] = np.arccos(1 - 2 * u["iota"]), np.arccos(1 - 2 * u["zenith"])
            c["azimuth"], c["psi"] = 2 * np.pi * u["azimuth"], np.pi * u["psi"]
            lo, hi = self.box["t_det"]
            c["t_det"] = lo + u["t_det"] * (hi - lo)
            ok = np.isfinite(np.asarray(self._log_prior_many({k: jnp.asarray(v) for k, v in c.items()})))
            for k in SAMPLED:
                out[k].extend(c[k][ok])
        return {k: np.array(v[:n]) for k, v in out.items()}


# The GWTC-1 low-spin prior of GW170817 (GWTC-1, Abbott et al. 2019, Phys. Rev. X 9, 031040), whose LVK configuration
# is not in the dataset: masses uniform in the components, spin magnitudes up to 0.05 with isotropic directions, tidal
# deformabilities uniform up to 5000, the distance proportional to d_L^2, and the sky fixed at NGC 4993.
PUBLISHED = {
    "GW170817": {"bounds": Bounds(M_c=(1.18, 1.22), q_min=0.125, a_max=0.05, d_L=(1.0, 75.0), t_c=(-0.1, 0.1)),
                 "lambda_max": 5000.0, "ra": 3.44616, "dec": -0.408084},
}


class TidalPrior:
    """The prior of a binary neutron star at a known sky position, sampled in the physical parameters.

    With the sky fixed, the arrival time at the centre of the Earth is as good a time coordinate as any, so the
    sampled coordinates are the physical parameters themselves, apart from the sky position, which ``to_physical``
    adds.

    Args:
        bounds: the ranges of the prior (a ``Bounds``).
        lambda_max: the largest tidal deformability.
        ra, dec: the sky position [rad].
    """

    def __init__(self, bounds, lambda_max, ra, dec):
        self.sampled = ["M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2", "d_L", "iota", "psi", "t_c"]
        self.periodic = {"psi": np.pi}
        self.bounds, self.lambda_max, self.ra, self.dec = bounds, lambda_max, ra, dec
        a = bounds.a_max
        self.box = {"M_c": bounds.M_c, "q": (bounds.q_min, 1.0), "chi_1": (-a, a), "chi_2": (-a, a),
                    "lambda_1": (0.0, lambda_max), "lambda_2": (0.0, lambda_max), "d_L": bounds.d_L,
                    "iota": (0.0, np.pi), "psi": (0.0, np.pi), "t_c": bounds.t_c}
        lo, hi = bounds.M_c
        self.log_norm = (np.log((hi ** 2 - lo ** 2) / 2) + np.log(quad(lambda q: (1 + q) ** 0.4 * q ** -1.2,
                                                                       bounds.q_min, 1.0)[0])
                         + 2 * np.log(lambda_max) + np.log((bounds.d_L[1] ** 3 - bounds.d_L[0] ** 3) / 3)
                         + np.log(2.0) + np.log(np.pi) + np.log(bounds.t_c[1] - bounds.t_c[0]))

    def to_physical(self, c):
        """The physical parameters: the sampled ones and the sky position."""
        return {**c, "ra": jnp.asarray(self.ra), "dec": jnp.asarray(self.dec)}

    def log_prior(self, c):
        """The log prior density (minus infinity outside the prior)."""
        inside = jnp.all(jnp.array([(c[k] > lo) & (c[k] < hi) for k, (lo, hi) in self.box.items()]))
        a = self.bounds.a_max
        spin = lambda x: jnp.log(-jnp.log(jnp.maximum(jnp.abs(x), 1e-300) / a) / (2 * a))
        log_p = (jnp.log(c["M_c"]) + 0.4 * jnp.log1p(c["q"]) - 1.2 * jnp.log(c["q"]) + spin(c["chi_1"])
                 + spin(c["chi_2"]) + 2 * jnp.log(c["d_L"]) + jnp.log(jnp.sin(c["iota"])) - self.log_norm)
        return jnp.where(inside, log_p, -jnp.inf)

    def sample(self, rng, n):
        """Draw n points from the prior, in the sampled coordinates."""
        lo, hi = self.bounds.M_c
        c = {"M_c": np.sqrt(lo ** 2 + rng.random(n) * (hi ** 2 - lo ** 2))}
        q = np.linspace(self.bounds.q_min, 1.0, 100001)
        cdf = np.cumsum((1 + q) ** 0.4 * q ** -1.2)
        c["q"] = np.interp(rng.random(n), (cdf - cdf[0]) / (cdf[-1] - cdf[0]), q)
        for k in ("chi_1", "chi_2"):
            c[k] = self.bounds.a_max * rng.random(n) * rng.uniform(-1, 1, n)
        for k in ("lambda_1", "lambda_2", "psi", "t_c"):
            c[k] = rng.uniform(*self.box[k], n)
        lo, hi = self.bounds.d_L
        c["d_L"] = (lo ** 3 + rng.random(n) * (hi ** 3 - lo ** 3)) ** (1 / 3)
        c["iota"] = np.arccos(rng.uniform(-1, 1, n))
        return c
