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

For a neutron-star-black-hole binary (``NSBHPrior``) the sky is sampled as for a binary black hole, with the tidal
deformability of the neutron star in addition; the two bodies have their own ranges of spins and masses. For a binary
neutron star without a known host galaxy (``BNSPrior``) it is sampled in the same way, with both tidal deformabilities.
"""
import re
from dataclasses import dataclass, fields
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad

from .detectors import detector, response

SAMPLED = ["M_c", "q", "chi_1", "chi_2", "d_L", "iota", "zenith", "azimuth", "psi", "t_det"]
PERIODIC = {"azimuth": 2 * np.pi, "psi": np.pi}


def _arguments(text, name):
    """The kind and keyword arguments of a prior written as text by bilby, e.g. ``Uniform(minimum=0, maximum=1, ...)``
    (or with its module, ``bilby.gw.prior.UniformInComponentsChirpMass(...)``, as the O4 analyses write it)."""
    match = re.match(r"\s*(?:[\w.]*\.)?(\w+)\((.*)\)\s*$", text)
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


@dataclass(frozen=True)
class NSBHBounds(Bounds):
    """The ranges of the prior of a neutron-star-black-hole binary, whose body 1 is the black hole.

    Attributes:
        a_max: the largest spin magnitude of the black hole.
        a_max_2: the largest spin magnitude of the neutron star.
        lambda_max: the largest tidal deformability of the neutron star.
        m_1, m_2: the ranges of the detector-frame component masses [solar masses], which cut the prior on the chirp
            mass and the mass ratio (the LVK's constraints on the components).
    """

    a_max_2: float
    lambda_max: float
    m_1: tuple
    m_2: tuple


@dataclass(frozen=True)
class BNSBounds(Bounds):
    """The ranges of the prior of a binary neutron star whose sky position is not known.

    Attributes:
        lambda_max: the largest tidal deformability of each star.
    """

    lambda_max: float


# The ranges of the prior where the dataset holds no LVK prior (the LALInference analyses of GWTC-2.1): the defaults of
# those analyses for q, the spins and the distance, the chirp masses of the bank of the search and a window of 0.1 s
# about the trigger
DEFAULT_BOUNDS = {"M_c": (4.0, 200.0), "q_min": 0.05, "a_max": 0.99, "d_L": (10.0, 10000.0), "t_c": (-0.1, 0.1)}


def _time_prior(priors):
    """The name of the prior on the arrival time: at the centre of the Earth (``geocent_time``), or at a detector
    (``H1_time``, ``L1_time``, ...), as the O4 analyses sample it."""
    names = [k for k in priors if k == "geocent_time" or re.fullmatch(r"[A-Z]\d_time", k)]
    if len(names) != 1:
        raise NotImplementedError(f"no single prior on the arrival time: {names}")
    return names[0]


def lvk_bounds(priors, trigger_time):
    """Read the ranges of the prior from the LVK priors of an event (``lvk_metadata.json``, ``priors``), or take
    ``DEFAULT_BOUNDS`` where the dataset holds none.

    The analysis keeps one form of prior for every event: masses uniform in the components, spins uniform in
    magnitude, the distance proportional to d_L^2 and the time uniform, over the ranges of the LVK prior. Where the
    LVK prior on the distance is uniform in the source frame (``UniformSourceFrame``, as in O4) we take its range and
    keep d_L^2, and where it is on the arrival time at a detector we take its window as that of the time at the
    centre of the Earth; ``lvk_prior`` records both, so that a comparison with the LVK posterior can reweight it.
    Other forms raise an error rather than being silently replaced.
    """
    if not priors:
        return Bounds(**DEFAULT_BOUNDS)
    expected = {"chirp_mass": ["UniformInComponentsChirpMass"], "mass_ratio": ["UniformInComponentsMassRatio"],
                "a_1": ["Uniform"], "a_2": ["Uniform"], "luminosity_distance": ["PowerLaw", "UniformSourceFrame"],
                _time_prior(priors): ["Uniform"]}
    args = {}
    for name, forms in expected.items():
        kind, args[name] = _arguments(priors[name], name)
        if kind not in forms:
            raise NotImplementedError(f"the prior on {name} is {kind}, and only {' or '.join(forms)} are implemented")
    if args["luminosity_distance"].get("alpha", 2) != 2 or args["a_1"] != args["a_2"] or args["mass_ratio"]["maximum"] != 1:
        raise NotImplementedError("only a distance prior proportional to d_L^2, the same prior on both spins and "
                                  "mass ratios up to 1 are implemented")
    time = args[_time_prior(priors)]
    return Bounds(M_c=(args["chirp_mass"]["minimum"], args["chirp_mass"]["maximum"]),
                  q_min=args["mass_ratio"]["minimum"], a_max=args["a_1"]["maximum"],
                  d_L=(args["luminosity_distance"]["minimum"], args["luminosity_distance"]["maximum"]),
                  t_c=(time["minimum"] - trigger_time, time["maximum"] - trigger_time))


# The range of IMRPhenomNSBH (Thompson et al. 2020, arXiv:2002.08383, and its implementation in LALSimulation), to which
# the ranges of the LVK priors are cut, and which stands for what they do not give
NSBH_RANGE = {"q_min": 0.01, "a_max": 0.5, "a_max_2": 0.5, "lambda_max": 5000.0, "m_1": (0.5, 1000.0), "m_2": (0.5, 3.0)}


def _spin_maximum(priors, i):
    """The largest spin magnitude of body i: of its prior on the magnitude (``a_i``) or on the aligned spin (``chi_i``,
    bilby's ``AlignedSpin`` of a uniform magnitude and an isotropic direction)."""
    if f"chi_{i}" not in priors:
        kind, args = _arguments(priors[f"a_{i}"], f"a_{i}")
        if kind != "Uniform":
            raise NotImplementedError(f"the prior on a_{i} is {kind}, and only Uniform is implemented")
        return args["maximum"]
    number = r"([-+0-9.eE]+)"
    match = re.match(rf"\s*(?:[\w.]*\.)?AlignedSpin\(a_prior=Uniform\(minimum=0(?:\.0*)?, maximum={number}[,)].*?"
                     rf"z_prior=Uniform\(minimum=-1(?:\.0*)?, maximum=1(?:\.0*)?[,)]", priors[f"chi_{i}"])
    if match is None:
        raise NotImplementedError(f"only aligned spins of a uniform magnitude and an isotropic direction: {priors[f'chi_{i}']}")
    return float(match.group(1))


def nsbh_bounds(priors, trigger_time):
    """The ranges of the prior of a neutron-star-black-hole binary from the LVK priors of an event, as ``lvk_bounds``
    reads those of a binary black hole. The spins of the two bodies have their own ranges, and the constraints on the
    component masses are applied. The LVK analyses with IMRPhenomNSBH give all of them; what the priors of another
    waveform do not give (the tidal deformability), or give beyond the range of the model, is that of ``NSBH_RANGE``.
    """
    if not priors:
        raise NotImplementedError("the prior of a neutron-star-black-hole binary needs the LVK priors of the event")
    a = [_spin_maximum(priors, i) for i in (1, 2)]
    # the ranges that both classes of event share, read with a prior on the spins that lvk_bounds takes
    b = lvk_bounds({**priors, "a_1": "Uniform(minimum=0, maximum=1)", "a_2": "Uniform(minimum=0, maximum=1)"}, trigger_time)
    r = NSBH_RANGE
    lambda_max = r["lambda_max"]
    if "lambda_2" in priors:
        kind, args = _arguments(priors["lambda_2"], "lambda_2")
        if kind != "Uniform" or args["minimum"] != 0:
            raise NotImplementedError(f"only a uniform prior on lambda_2 from 0 is implemented: {priors['lambda_2']}")
        lambda_max = min(args["maximum"], lambda_max)
    masses = {}
    for k in ("m_1", "m_2"):
        lo, hi = r[k]
        if f"mass_{k[-1]}" in priors:
            args = _arguments(priors[f"mass_{k[-1]}"], k)[1]
            lo, hi = max(args["minimum"], lo), min(args["maximum"], hi)
        masses[k] = (lo, hi)
    return NSBHBounds(M_c=b.M_c, q_min=max(b.q_min, r["q_min"]), a_max=min(a[0], r["a_max"]), d_L=b.d_L, t_c=b.t_c,
                      a_max_2=min(a[1], r["a_max_2"]), lambda_max=lambda_max, **masses)


def bns_bounds(priors, trigger_time):
    """The ranges of the prior of a binary neutron star from the bilby priors of an event, as ``lvk_bounds`` reads those
    of a binary black hole: the same range of spin magnitudes for both stars (as ``a_i``, or as the aligned spins
    ``chi_i``), and both tidal deformabilities uniform from 0 to the same maximum. Constraints on the component masses
    are not applied (see ``lvk_prior``)."""
    if not priors:
        raise NotImplementedError("the prior of a binary neutron star with a free sky position needs the priors of the event")
    for k in ("ra", "dec"):
        if k in priors and _arguments(priors[k], k)[0] not in {"ra": ("Uniform",), "dec": ("Cosine",)}[k]:
            raise NotImplementedError(f"only an isotropic sky position is implemented: {k} = {priors[k]}")
    a = [_spin_maximum(priors, i) for i in (1, 2)]
    if a[0] != a[1]:
        raise NotImplementedError("only the same prior on both spins is implemented for a binary neutron star")
    maxima = []
    for k in ("lambda_1", "lambda_2"):
        if k not in priors:
            raise NotImplementedError(f"the priors have none on {k}; only uniform priors on lambda_1 and lambda_2 are implemented")
        kind, args = _arguments(priors[k], k)
        if kind != "Uniform" or args["minimum"] != 0:
            raise NotImplementedError(f"only a uniform prior on {k} from 0 is implemented: {priors[k]}")
        maxima.append(args["maximum"])
    if maxima[0] != maxima[1]:
        raise NotImplementedError("only the same prior on lambda_1 and lambda_2 is implemented")
    b = lvk_bounds({**priors, "a_1": "Uniform(minimum=0, maximum=1)", "a_2": "Uniform(minimum=0, maximum=1)"}, trigger_time)
    return BNSBounds(M_c=b.M_c, q_min=b.q_min, a_max=a[0], d_L=b.d_L, t_c=b.t_c, lambda_max=maxima[0])


def lvk_prior(priors, bounds):
    """What the LVK prior of an event was, where the analysis departs from it (see ``lvk_bounds``): whether the
    ranges are the defaults, the form of the distance prior and its cosmology, the prior on the time, and the
    constraints on the component masses, which the analysis records but does not apply (but for a
    neutron-star-black-hole binary), with whether they cut into the prior."""
    m_1, m_2 = component_masses(bounds.M_c[1], bounds.q_min)[0], component_masses(bounds.M_c[0], bounds.q_min)[1]
    out = {"source": "LVK" if priors else "defaults", "mass_constraints_cut": bool(m_2 < 1 or m_1 > 1000)}
    if isinstance(bounds, NSBHBounds):         # the constraints are part of the prior of the analysis
        out["mass_constraints_cut"] = False
    if isinstance(bounds, BNSBounds):          # no constraints unless the priors give them
        largest = component_masses(bounds.M_c[1], bounds.q_min)[0], component_masses(bounds.M_c[1], 1.0)[1]
        smallest = component_masses(bounds.M_c[0], 1.0)[0], component_masses(bounds.M_c[0], bounds.q_min)[1]
        limits = [_arguments(priors[k], k)[1] if k in priors else {} for k in ("mass_1", "mass_2")]
        out["mass_constraints_cut"] = any(lo < a.get("minimum", 0.0) or hi > a.get("maximum", np.inf)
                                          for a, lo, hi in zip(limits, smallest, largest, strict=True))
    if priors:
        distance = priors["luminosity_distance"]
        cosmology = re.search(r"cosmology='?(\w+)", distance)
        out.update(d_L_prior=_arguments(distance, "luminosity_distance")[0],
                   d_L_cosmology=cosmology.group(1) if cosmology else None, time_prior=_time_prior(priors),
                   mass_constraints={k: priors[k] for k in ("mass_1", "mass_2") if k in priors})
    return out


@lru_cache
def _sky_frame(detectors):
    """The first detector, and the basis of the sky coordinates about the line from the second detector to the first
    (see ``Prior``), or for a single detector about its zenith."""
    first = detector(detectors[0])
    baseline = first.vertex - detector(detectors[1]).vertex if len(detectors) > 1 else first.vertex
    e_z = baseline / np.linalg.norm(baseline)
    e_x = np.cross([0.0, 0.0, 1.0], e_z)
    e_x /= np.linalg.norm(e_x)
    return first, np.stack([e_x, np.cross(e_z, e_x), e_z], axis=1)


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
        self.bounds, self.gmst, self.detectors = bounds, gmst, tuple(detectors)
        self.first, self.basis = _sky_frame(self.detectors)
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
        # the LVK priors also require 1 <= m_2 <= m_1 <= 1000, which is recorded (see ``lvk_prior``) but not applied
        self.sampled, self.periodic = SAMPLED, PERIODIC

    def sky(self, zenith, azimuth):
        """The right ascension and declination of the direction (zenith, azimuth) about the line between the first two
        detectors."""
        basis = jnp.asarray(self.basis, jnp.result_type(zenith, azimuth))
        n = basis @ jnp.stack([jnp.sin(zenith) * jnp.cos(azimuth), jnp.sin(zenith) * jnp.sin(azimuth), jnp.cos(zenith)])
        return jnp.mod(jnp.arctan2(n[1], n[0]) + self.gmst, 2 * jnp.pi), jnp.arcsin(jnp.clip(n[2], -1.0, 1.0))

    def to_physical(self, c):
        """Map the sampled coordinates to the physical parameters used by the likelihood."""
        p = {k: c[k] for k in ("M_c", "q", "chi_1", "chi_2", "d_L", "iota", "psi")}
        p["ra"], p["dec"] = self.sky(c["zenith"], c["azimuth"])
        p["t_c"] = c["t_det"] - response(self.first, p["ra"], p["dec"], 0.0, self.gmst)[2]
        return p

    def log_aligned_spin(self, chi, a_max=None):
        """The prior on an aligned spin implied by a uniform magnitude up to a_max (by default that of the bounds) and an
        isotropic direction."""
        a_max = self.bounds.a_max if a_max is None else a_max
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
            ok = np.isfinite(np.asarray(_log_prior_many(self, {k: jnp.asarray(v) for k, v in c.items()})))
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
            if k in self.box:
                c[k] = rng.uniform(*self.box[k], n)
        lo, hi = self.bounds.d_L
        c["d_L"] = (lo ** 3 + rng.random(n) * (hi ** 3 - lo ** 3)) ** (1 / 3)
        c["iota"] = np.arccos(rng.uniform(-1, 1, n))
        return c


def _log_mass_integral(bounds):
    """The log of the integral of the prior on M_c and q (uniform in the components) within the ranges of the component
    masses of a ``NSBHBounds``: over M_c at each q, then over q."""
    q = np.linspace(bounds.q_min, 1.0, 200001)
    m_1, m_2 = component_masses(1.0, q)
    lo = np.maximum(bounds.M_c[0], np.maximum(bounds.m_1[0] / m_1, bounds.m_2[0] / m_2))
    hi = np.minimum(bounds.M_c[1], np.minimum(bounds.m_1[1] / m_1, bounds.m_2[1] / m_2))
    total = np.trapezoid((1 + q) ** 0.4 * q ** -1.2 * np.where(hi > lo, (hi ** 2 - lo ** 2) / 2, 0.0), q)
    if not total > 0:
        raise ValueError(f"no masses inside the prior: {bounds}")
    return np.log(total)


class NSBHPrior(Prior):
    """The prior of a neutron-star-black-hole binary (body 1 the black hole, body 2 the neutron star): that of
    ``Prior``, with a largest spin for each body, a tidal deformability of the neutron star uniform up to ``lambda_max``
    (that of the black hole is zero), and the component masses within their ranges. The prior is normalised over the
    masses within these ranges.

    Args:
        bounds: the ranges of the prior (a ``NSBHBounds``, from ``nsbh_bounds``).
        detectors, gmst: as for ``Prior``.
    """

    def __init__(self, bounds, detectors, gmst):
        super().__init__(bounds, detectors, gmst)
        self.box.update(chi_2=(-bounds.a_max_2, bounds.a_max_2), lambda_2=(0.0, bounds.lambda_max))
        self.sampled = ["M_c", "q", "chi_1", "chi_2", "lambda_2", "d_L", "iota", "zenith", "azimuth", "psi", "t_det"]
        self.log_norm_lambda = np.log(bounds.lambda_max)
        self.log_norm_q = _log_mass_integral(bounds) - self.log_norm_M_c

    def to_physical(self, c):
        """Map the sampled coordinates to the physical parameters used by the likelihood."""
        return {**super().to_physical(c), "lambda_2": c["lambda_2"]}

    def log_prior(self, c):
        """The log prior density in the sampled coordinates (minus infinity outside the prior)."""
        b, p = self.bounds, self.to_physical(c)
        inside = jnp.all(jnp.array([(c[k] > lo) & (c[k] < hi) for k, (lo, hi) in self.box.items()]))
        inside &= (p["t_c"] > b.t_c[0]) & (p["t_c"] < b.t_c[1])
        for m, (lo, hi) in zip(component_masses(c["M_c"], c["q"]), (b.m_1, b.m_2), strict=True):
            inside &= (m > lo) & (m < hi)
        log_p = (jnp.log(c["M_c"]) - self.log_norm_M_c
                 + 0.4 * jnp.log1p(c["q"]) - 1.2 * jnp.log(c["q"]) - self.log_norm_q
                 + self.log_aligned_spin(c["chi_1"]) + self.log_aligned_spin(c["chi_2"], b.a_max_2) - self.log_norm_lambda
                 + 2 * jnp.log(c["d_L"]) - self.log_norm_d_L
                 + jnp.log(jnp.sin(c["iota"]) / 2) + jnp.log(jnp.sin(c["zenith"]) / 2) - jnp.log(2 * jnp.pi)
                 - jnp.log(jnp.pi) - self.log_norm_t)
        return jnp.where(inside, log_p, -jnp.inf)

    def sample(self, rng, n):
        """Draw n points from the prior, in the sampled coordinates."""
        b = self.bounds
        out = {k: [] for k in self.sampled}
        q = np.linspace(b.q_min, 1.0, 100001)
        cdf = np.cumsum((1 + q) ** 0.4 * q ** -1.2)
        while len(out["M_c"]) < n:
            u = {k: rng.random(n) for k in self.sampled}
            c = {k: lo + u[k] * (hi - lo) for k, (lo, hi) in self.box.items()}
            c["M_c"] = np.sqrt(b.M_c[0] ** 2 + u["M_c"] * (b.M_c[1] ** 2 - b.M_c[0] ** 2))
            c["q"] = np.interp(u["q"], (cdf - cdf[0]) / (cdf[-1] - cdf[0]), q)
            for k in ("chi_1", "chi_2"):
                c[k] = c[k] * rng.random(n)
            c["d_L"] = (b.d_L[0] ** 3 + u["d_L"] * (b.d_L[1] ** 3 - b.d_L[0] ** 3)) ** (1 / 3)
            c["iota"], c["zenith"] = np.arccos(1 - 2 * u["iota"]), np.arccos(1 - 2 * u["zenith"])
            ok = np.isfinite(np.asarray(_log_prior_many(self, {k: jnp.asarray(v) for k, v in c.items()})))
            for k in self.sampled:
                out[k].extend(c[k][ok])
        return {k: np.array(v[:n]) for k, v in out.items()}


class BNSPrior(Prior):
    """The prior of a binary neutron star with an unknown sky position: that of ``Prior``, with the tidal deformability
    of each star uniform up to ``lambda_max``. (With the sky position of a known host galaxy it is ``TidalPrior``.)

    Args:
        bounds: the ranges of the prior (a ``BNSBounds``, from ``bns_bounds``).
        detectors, gmst: as for ``Prior``.
    """

    def __init__(self, bounds, detectors, gmst):
        super().__init__(bounds, detectors, gmst)
        self.box.update(lambda_1=(0.0, bounds.lambda_max), lambda_2=(0.0, bounds.lambda_max))
        self.sampled = ["M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2", "d_L", "iota", "zenith", "azimuth", "psi",
                        "t_det"]
        self.log_norm_lambda = 2 * np.log(bounds.lambda_max)           # of both stars

    def to_physical(self, c):
        """Map the sampled coordinates to the physical parameters used by the likelihood."""
        return {**super().to_physical(c), "lambda_1": c["lambda_1"], "lambda_2": c["lambda_2"]}

    def log_prior(self, c):
        """The log prior density in the sampled coordinates (minus infinity outside the prior)."""
        return super().log_prior(c) - self.log_norm_lambda             # the box of Prior holds the deformabilities

    def sample(self, rng, n):
        """Draw n points from the prior, in the sampled coordinates."""
        base = Prior(self.bounds, self.detectors, self.gmst).sample(rng, n)
        return {**base, **{k: rng.uniform(*self.box[k], n) for k in ("lambda_1", "lambda_2")}}


def _rz(a, v):
    return jnp.array([jnp.cos(a) * v[0] - jnp.sin(a) * v[1], jnp.sin(a) * v[0] + jnp.cos(a) * v[1], v[2]])


def _ry(a, v):
    return jnp.array([jnp.cos(a) * v[0] + jnp.sin(a) * v[2], v[1], -jnp.sin(a) * v[0] + jnp.cos(a) * v[2]])


def _polar(v):
    return jnp.arccos(v[2] / jnp.linalg.norm(v)), jnp.arctan2(v[1], v[0])


def lal_frame_spins(p, f_ref):
    """The inclination and the spin vectors in LAL's frame, from the spin angles of the LVK analyses.

    The spins are given by their magnitudes ``a_1`` and ``a_2``, their tilts to the orbital angular momentum L,
    ``phi_12`` (the angle between their projections on the orbital plane) and ``phi_jl`` (the azimuth of L about the
    total angular momentum J), and the orientation by ``theta_jn``, the angle between J and the line of sight, all at
    the reference frequency. As LAL's ``SimInspiralTransformPrecessingNewInitialConditions`` (for a reference phase of
    zero, since the likelihood marginalises over it), this gives the inclination of L and the spin vectors in the frame
    in which L is along z and the line of sight is in the x-z plane, with |L| to second post-Newtonian order.
    """
    m_1, m_2 = component_masses(p["M_c"], p["q"])
    s_1 = jnp.array([jnp.sin(p["tilt_1"]), 0.0, jnp.cos(p["tilt_1"])])
    s_2 = jnp.array([jnp.sin(p["tilt_2"]) * jnp.cos(p["phi_12"]), jnp.sin(p["tilt_2"]) * jnp.sin(p["phi_12"]),
                     jnp.cos(p["tilt_2"])])
    v_0 = jnp.cbrt((m_1 + m_2) * 4.925490947641267e-06 * jnp.pi * f_ref)          # orbital velocity, G M_sun / c^3
    eta = m_1 * m_2 / (m_1 + m_2) ** 2
    L = (m_1 + m_2) ** 2 * eta / v_0 * (1 + v_0 ** 2 * (1.5 + eta / 6))
    th_j, ph_j = _polar(m_1 ** 2 * p["a_1"] * s_1 + m_2 ** 2 * p["a_2"] * s_2 + jnp.array([0.0, 0.0, L]))
    s_1, s_2 = _ry(-th_j, _rz(-ph_j, s_1)), _ry(-th_j, _rz(-ph_j, s_2))           # J along z
    l_hat = _rz(p["phi_jl"] - jnp.pi, _ry(-th_j, jnp.array([0.0, 0.0, 1.0])))
    s_1, s_2 = _rz(p["phi_jl"] - jnp.pi, s_1), _rz(p["phi_jl"] - jnp.pi, s_2)
    n_hat = jnp.array([0.0, jnp.sin(p["theta_jn"]), jnp.cos(p["theta_jn"])])
    iota = jnp.arccos(jnp.dot(n_hat, l_hat))
    th_l, ph_l = _polar(l_hat)                                                     # back to L along z
    s_1, s_2, n_hat = (_ry(-th_l, _rz(-ph_l, v)) for v in (s_1, s_2, n_hat))
    ph_n = jnp.arctan2(n_hat[1], n_hat[0])
    return iota, p["a_1"] * _rz(jnp.pi / 2 - ph_n, s_1), p["a_2"] * _rz(jnp.pi / 2 - ph_n, s_2)


class FixedSkyNSBHPrior(TidalPrior):
    """The prior of a neutron-star-black-hole binary (body 1 the black hole, body 2 the neutron star) at a known sky
    position, sampled in the physical parameters as ``TidalPrior``. The deformability of the black hole is zero, so
    ``lambda_1`` is not a parameter. The prior is normalised over the masses within the ranges of the components.

    Args:
        bounds: the ranges of the prior (a ``NSBHBounds``).
        ra, dec: the sky position [rad].
    """

    def __init__(self, bounds, ra, dec):
        super().__init__(bounds, bounds.lambda_max, ra, dec)
        self.sampled = [k for k in self.sampled if k != "lambda_1"]
        del self.box["lambda_1"]
        self.box["chi_2"] = (-bounds.a_max_2, bounds.a_max_2)
        self.log_norm = (_log_mass_integral(bounds) + np.log(bounds.lambda_max)
                         + np.log((bounds.d_L[1] ** 3 - bounds.d_L[0] ** 3) / 3) + np.log(2.0) + np.log(np.pi)
                         + np.log(bounds.t_c[1] - bounds.t_c[0]))

    def log_prior(self, c):
        """The log prior density (minus infinity outside the prior)."""
        b = self.bounds
        inside = jnp.all(jnp.array([(c[k] > lo) & (c[k] < hi) for k, (lo, hi) in self.box.items()]))
        for m, (lo, hi) in zip(component_masses(c["M_c"], c["q"]), (b.m_1, b.m_2), strict=True):
            inside &= (m > lo) & (m < hi)
        tiny = jnp.finfo(jnp.result_type(c["chi_1"])).tiny
        spin = lambda x, a: jnp.log(-jnp.log(jnp.maximum(jnp.abs(x), tiny) / a) / (2 * a))
        log_p = (jnp.log(c["M_c"]) + 0.4 * jnp.log1p(c["q"]) - 1.2 * jnp.log(c["q"]) + spin(c["chi_1"], b.a_max)
                 + spin(c["chi_2"], b.a_max_2) + 2 * jnp.log(c["d_L"]) + jnp.log(jnp.sin(c["iota"])) - self.log_norm)
        return jnp.where(inside, log_p, -jnp.inf)

    def sample(self, rng, n):
        """Draw n points from the prior, in the sampled coordinates."""
        b, parts, found = self.bounds, [], 0
        while found < n:
            c = super().sample(rng, n)
            m_1, m_2 = component_masses(c["M_c"], c["q"])
            keep = (m_1 > b.m_1[0]) & (m_1 < b.m_1[1]) & (m_2 > b.m_2[0]) & (m_2 < b.m_2[1])
            c["chi_2"] *= b.a_max_2 / b.a_max
            parts.append({k: c[k][keep] for k in self.sampled})
            found += int(keep.sum())
        return {k: np.concatenate([p[k] for p in parts])[:n] for k in self.sampled}


class PrecessingPrior(Prior):
    """The prior of an event for a precessing waveform: the spins are sampled as in the LVK analyses, by their
    magnitudes (uniform up to ``a_max``), their tilts (isotropic) and the azimuths ``phi_12`` and ``phi_jl`` (uniform),
    and the orientation by ``theta_jn`` (isotropic). The masses, distance, sky position and time are as in ``Prior``.
    """

    def __init__(self, bounds, detectors, gmst):
        super().__init__(bounds, detectors, gmst)
        for k in ("chi_1", "chi_2", "iota"):
            del self.box[k]
        self.box.update(a_1=(0.0, bounds.a_max), a_2=(0.0, bounds.a_max), tilt_1=(0.0, np.pi), tilt_2=(0.0, np.pi),
                        phi_12=(0.0, 2 * np.pi), phi_jl=(0.0, 2 * np.pi), theta_jn=(0.0, np.pi))
        self.sampled = ["M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn", "d_L", "zenith",
                        "azimuth", "psi", "t_det"]
        self.periodic = {**PERIODIC, "phi_12": 2 * np.pi, "phi_jl": 2 * np.pi}

    def to_physical(self, c):
        """Map the sampled coordinates to the physical parameters used by the likelihood."""
        p = {k: c[k] for k in ("M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn", "d_L",
                               "psi")}
        p["ra"], p["dec"] = self.sky(c["zenith"], c["azimuth"])
        p["t_c"] = c["t_det"] - response(self.first, p["ra"], p["dec"], 0.0, self.gmst)[2]
        return p

    def log_prior(self, c):
        """The log prior density in the sampled coordinates (minus infinity outside the prior)."""
        p = self.to_physical(c)
        inside = jnp.all(jnp.array([(c[k] > lo) & (c[k] < hi) for k, (lo, hi) in self.box.items()]))
        inside &= (p["t_c"] > self.bounds.t_c[0]) & (p["t_c"] < self.bounds.t_c[1])
        sine = lambda x: jnp.log(jnp.sin(x) / 2)
        log_p = (jnp.log(c["M_c"]) - self.log_norm_M_c
                 + 0.4 * jnp.log1p(c["q"]) - 1.2 * jnp.log(c["q"]) - self.log_norm_q
                 - 2 * jnp.log(self.bounds.a_max) + sine(c["tilt_1"]) + sine(c["tilt_2"]) - 2 * jnp.log(2 * jnp.pi)
                 + sine(c["theta_jn"]) + 2 * jnp.log(c["d_L"]) - self.log_norm_d_L
                 + sine(c["zenith"]) - jnp.log(2 * jnp.pi) - jnp.log(jnp.pi) - self.log_norm_t)
        return jnp.where(inside, log_p, -jnp.inf)

    def sample(self, rng, n):
        """Draw n points from the prior, in the sampled coordinates."""
        out = {k: [] for k in self.sampled}
        q_grid = np.linspace(self.bounds.q_min, 1.0, 100001)
        cdf = np.cumsum((1 + q_grid) ** 0.4 * q_grid ** -1.2)
        while len(out["M_c"]) < n:
            u = {k: rng.random(n) for k in self.sampled}
            lo, hi = self.bounds.M_c
            c = {"M_c": np.sqrt(lo ** 2 + u["M_c"] * (hi ** 2 - lo ** 2)),
                 "q": np.interp(u["q"], (cdf - cdf[0]) / (cdf[-1] - cdf[0]), q_grid)}
            for k in ("a_1", "a_2"):
                c[k] = self.bounds.a_max * u[k]
            for k in ("tilt_1", "tilt_2", "theta_jn", "zenith"):
                c[k] = np.arccos(1 - 2 * u[k])
            for k in ("phi_12", "phi_jl", "azimuth"):
                c[k] = 2 * np.pi * u[k]
            lo, hi = self.bounds.d_L
            c["d_L"] = (lo ** 3 + u["d_L"] * (hi ** 3 - lo ** 3)) ** (1 / 3)
            c["psi"] = np.pi * u["psi"]
            lo, hi = self.box["t_det"]
            c["t_det"] = lo + u["t_det"] * (hi - lo)
            ok = np.isfinite(np.asarray(_log_prior_many(self, {k: jnp.asarray(v) for k, v in c.items()})))
            for k in self.sampled:
                out[k].extend(c[k][ok])
        return {k: np.array(v[:n]) for k, v in out.items()}


# The priors are pytrees whose leaves are the numbers of an event (the ranges, the sidereal time, the normalisations),
# and whose structure is what fixes the code (the class, the detectors, the sampled coordinates). A compiled function
# that takes a prior as an argument is then compiled once for all the events of the same kind, rather than once for
# each prior, as it would be if the numbers were constants of the function.

def _pytree(cls, numbers, layout):
    """Register a class of prior as a pytree, with the attributes ``numbers`` as its leaves and ``layout`` as its
    static structure; the first detector and the basis of the sky follow from the detectors."""

    def flatten(p):
        aux = tuple(_frozen(getattr(p, k)) for k in layout)
        return [getattr(p, k) for k in numbers], aux

    def unflatten(aux, leaves):
        p = object.__new__(cls)
        for k, v in zip(layout, aux, strict=True):
            setattr(p, k, _thawed(v))
        for k, v in zip(numbers, leaves, strict=True):
            setattr(p, k, v)
        if "detectors" in layout:
            p.first, p.basis = _sky_frame(p.detectors)
        return p

    jax.tree_util.register_pytree_node(cls, flatten, unflatten)


def _frozen(x):
    if isinstance(x, dict):
        return ("dict", tuple(x.items()))
    return ("list", tuple(x)) if isinstance(x, list) else ("value", x)


def _thawed(x):
    kind, v = x
    return dict(v) if kind == "dict" else list(v) if kind == "list" else v


for _bounds in (Bounds, NSBHBounds, BNSBounds):
    jax.tree_util.register_pytree_node(_bounds, lambda b: ([getattr(b, f.name) for f in fields(b)], None),
                                       lambda _, leaves, cls=_bounds: cls(*leaves))
_NORMS = ["log_norm_q", "log_norm_M_c", "log_norm_d_L", "log_norm_t"]
_pytree(Prior, ["bounds", "gmst", "box", *_NORMS], ["detectors", "sampled", "periodic"])
_pytree(NSBHPrior, ["bounds", "gmst", "box", *_NORMS, "log_norm_lambda"], ["detectors", "sampled", "periodic"])
_pytree(BNSPrior, ["bounds", "gmst", "box", *_NORMS, "log_norm_lambda"], ["detectors", "sampled", "periodic"])
_pytree(PrecessingPrior, ["bounds", "gmst", "box", *_NORMS], ["detectors", "sampled", "periodic"])
_pytree(TidalPrior, ["bounds", "lambda_max", "ra", "dec", "box", "log_norm"], ["sampled", "periodic"])
_pytree(FixedSkyNSBHPrior, ["bounds", "lambda_max", "ra", "dec", "box", "log_norm"], ["sampled", "periodic"])


@jax.jit
def _log_prior_many(prior, c):
    """The log prior density of a batch of points, compiled once for all the priors of the same kind."""
    return jax.vmap(prior.log_prior)(c)
