"""The detector network: the geometry of each detector, and its response to a signal from a given sky position.

A gravitational wave with polarisations h_+ and h_x, arriving from right ascension ra and declination dec with
polarisation angle psi, produces the strain F_+ h_+ + F_x h_x in a detector, delayed by the time it takes the wave to
travel from the centre of the Earth to the detector. This module computes the antenna patterns F_+ and F_x and this
delay, from the position and arm directions of each detector.
"""
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

C = 299792458.0                                   # speed of light [m / s]
A_EARTH, B_EARTH = 6378137.0, 6356752.314         # WGS-84 semi-major and semi-minor axes of the Earth [m]
OMEGA_EARTH = 7.292115855e-5                      # sidereal rotation rate of the Earth [rad / s]
DEG = np.pi / 180

# Latitude and longitude of the vertex [deg], azimuth of the x and y arms measured anticlockwise from East [deg],
# altitude angle (tilt) of the x and y arms [rad], and height of the vertex above the WGS-84 ellipsoid [m], as in LAL.
SITES = {
    "H1": (46 + 27 / 60 + 18.528 / 3600, -(119 + 24 / 60 + 27.5657 / 3600), 125.9994, 215.9994, -6.195e-4, 1.25e-5,
           142.554),
    "L1": (30 + 33 / 60 + 46.4196 / 3600, -(90 + 46 / 60 + 27.2654 / 3600), 197.7165, 287.7165, -3.121e-4, -6.107e-4,
           -6.574),
    "V1": (43 + 37 / 60 + 53.0921 / 3600, 10 + 30 / 60 + 16.1878 / 3600, 70.5674, 160.5674, 0.0, 0.0, 51.884),
}

# GPS times at which a leap second was added to UTC, after which GPS - UTC increased by one second.
LEAP_SECONDS = np.array([46828800, 78364801, 109900802, 173059203, 252028804, 315187205, 346723206, 393984007,
                         425520008, 457056009, 504489610, 551750411, 599184012, 820108813, 914803214, 1025136015,
                         1119744016, 1167264017])


@dataclass(frozen=True)
class Detector:
    """The geometry of a detector.

    Attributes:
        name: the detector name, e.g. ``H1``.
        tensor: the 3 x 3 response tensor (x x^T - y y^T) / 2, where x and y are unit vectors along the arms, in
            Earth-fixed coordinates.
        vertex: the position of the vertex in Earth-fixed coordinates [m].
    """

    name: str
    tensor: np.ndarray
    vertex: np.ndarray


def _arm(lat, lon, tilt, azimuth):
    """Unit vector along an arm, in Earth-fixed coordinates."""
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return np.cos(tilt) * (np.cos(azimuth) * east + np.sin(azimuth) * north) + np.sin(tilt) * up


def detector(name):
    """Build the geometry of a detector from its site parameters in ``SITES``."""
    lat, lon, x_azimuth, y_azimuth, x_tilt, y_tilt, height = SITES[name]
    lat, lon = lat * DEG, lon * DEG
    x, y = _arm(lat, lon, x_tilt, x_azimuth * DEG), _arm(lat, lon, y_tilt, y_azimuth * DEG)
    r = A_EARTH ** 2 / np.sqrt(A_EARTH ** 2 * np.cos(lat) ** 2 + B_EARTH ** 2 * np.sin(lat) ** 2)
    vertex = np.array([(r + height) * np.cos(lat) * np.cos(lon), (r + height) * np.cos(lat) * np.sin(lon),
                       ((B_EARTH / A_EARTH) ** 2 * r + height) * np.sin(lat)])
    return Detector(name, 0.5 * (np.outer(x, x) - np.outer(y, y)), vertex)


def sidereal_time(gps):
    """Greenwich mean sidereal time [rad] at a GPS time, treating UT1 as UTC (the difference is below a second)."""
    utc = gps - np.searchsorted(LEAP_SECONDS, gps, side="right")
    days = 2444244.5 + utc / 86400.0 - 2451545.0              # days since J2000
    centuries = days / 36525.0
    degrees = 280.46061837 + 360.98564736629 * days + 0.000387933 * centuries ** 2 - centuries ** 3 / 38710000.0
    return np.mod(degrees * DEG, 2 * np.pi)


def response(det, ra, dec, psi, gmst):
    """The antenna patterns and the time delay of a detector, for a source at (ra, dec) with polarisation angle psi.

    Args:
        det: a ``Detector``.
        ra, dec, psi: right ascension, declination and polarisation angle [rad].
        gmst: Greenwich mean sidereal time at the arrival of the signal [rad].

    Returns:
        F_+, F_x and the arrival time at the detector minus the arrival time at the centre of the Earth [s].
    """
    # the geometry takes the precision of the source, such that a source in single precision gives a response in
    # single precision
    dtype = jnp.result_type(ra, dec, psi)
    tensor, vertex = jnp.asarray(det.tensor, dtype), jnp.asarray(det.vertex, dtype)
    phi, theta = ra - gmst, jnp.pi / 2 - dec
    u = jnp.array([jnp.cos(phi) * jnp.cos(theta), jnp.cos(theta) * jnp.sin(phi), -jnp.sin(theta)])
    v = jnp.array([-jnp.sin(phi), jnp.cos(phi), 0.0 * phi])
    m = -u * jnp.sin(psi) - v * jnp.cos(psi)
    n = -u * jnp.cos(psi) + v * jnp.sin(psi)
    f_plus = jnp.sum(tensor * (jnp.outer(m, m) - jnp.outer(n, n)))
    f_cross = jnp.sum(tensor * (jnp.outer(m, n) + jnp.outer(n, m)))
    direction = jnp.array([jnp.sin(theta) * jnp.cos(phi), jnp.sin(theta) * jnp.sin(phi), jnp.cos(theta)])
    return f_plus, f_cross, -jnp.dot(direction, vertex) / C


def project(f, h_plus, h_cross, f_plus, f_cross, t):
    """The strain in a detector, in the frequency domain.

    Args:
        f: the frequencies [Hz].
        h_plus, h_cross: the two polarisations of the signal at the frequencies f, for a signal at t = 0.
        f_plus, f_cross: the antenna patterns of the detector.
        t: the arrival time of the signal at the detector, relative to the start of the segment [s].
    """
    return (f_plus * h_plus + f_cross * h_cross) * jnp.exp(-2j * jnp.pi * f * t)
