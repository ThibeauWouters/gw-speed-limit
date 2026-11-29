# The detector response

A gravitational wave is described by two polarisations, $h_+$ and $h_\times$, defined with respect to the direction
from which the wave arrives. A detector does not measure these directly, but rather a single combination of them,
which depends on where the source sits on the sky relative to the arms of the detector, and arrives at a slightly
different time at each site. This page describes how we compute this response, which is implemented in
`gwsl.detectors`.

## The geometry of a detector

Each detector is described by two quantities, both in Earth-fixed coordinates (the origin at the centre of the Earth,
the $z$ axis through the North pole, and the $x$ axis through the Greenwich meridian). The first is the position of
the vertex, i.e. the corner where the two arms meet. The second is the response tensor,

$$
D = \frac{1}{2} \left( \hat{x} \hat{x}^T - \hat{y} \hat{y}^T \right),
$$

where $\hat{x}$ and $\hat{y}$ are unit vectors along the two arms. Both are built in `detector` from the latitude,
longitude and height of the vertex, and the orientation of the arms, using the same site parameters as LAL for H1, L1
and V1. In particular, the vertex is placed on the WGS-84 ellipsoid rather than on a sphere, and the arms are allowed
a small tilt with respect to the local horizontal, which is of order $10^{-4}$ rad for the LIGO detectors.

```python
from gwsl.detectors import detector

h1 = detector("H1")
h1.tensor    # 3 x 3 response tensor
h1.vertex    # position of the vertex [m]
```

## Antenna patterns and the time delay

For a source at right ascension $\alpha$ and declination $\delta$, with polarisation angle $\psi$, the strain in the
detector is

$$
h(t) = F_+ \, h_+(t - \Delta t) + F_\times \, h_\times(t - \Delta t),
$$

where $F_+$ and $F_\times$ are the antenna patterns, and $\Delta t$ is the arrival time at the detector minus the
arrival time at the centre of the Earth. To compute the antenna patterns, we construct two unit vectors $m$ and $n$
that span the plane of the sky and are rotated by $\psi$, such that $F_+ = D : (m m^T - n n^T)$ and
$F_\times = D : (m n^T + n m^T)$, where $:$ denotes the sum over both indices. The time delay is the projection of the
vertex onto the direction of the source, $\Delta t = -\hat{\Omega} \cdot r / c$, where $\hat{\Omega}$ points from the
centre of the Earth towards the source.

Both of these are computed together by `response`, which returns $(F_+, F_\times, \Delta t)$. Since the Earth
rotates, the sky position has to be converted from equatorial coordinates to Earth-fixed ones, which is done through
the Greenwich mean sidereal time at the arrival of the signal:

```python
from gwsl.detectors import response, sidereal_time

gmst = sidereal_time(1126259462.391)
f_plus, f_cross, dt = response(h1, ra, dec, psi, gmst)
```

The sidereal time is computed from the UTC time, and so it needs the number of leap seconds between GPS and UTC at
the time of the event. These are tabulated in `LEAP_SECONDS`, such that the same code holds for every event in the
catalogue (there were 17 leap seconds at the time of GW150914, and 18 for every event since 2017).

## Projecting a signal onto a detector

The likelihood works in the frequency domain, where a time shift becomes a phase. If $\tilde{h}_+(f)$ and
$\tilde{h}_\times(f)$ are the polarisations of a signal that arrives at $t = 0$, the strain in the detector for a
signal that arrives at time $t$ after the start of the segment is

$$
\tilde{h}(f) = \left( F_+ \tilde{h}_+(f) + F_\times \tilde{h}_\times(f) \right) e^{-2 \pi i f t},
$$

which is what `project` computes. The arrival time at the detector is the arrival time at the centre of the Earth
plus the delay $\Delta t$ from `response`.

## Checks

The antenna patterns, time delays and sidereal time agree with LAL (`ComputeDetAMResponse`,
`TimeDelayFromEarthCenter` and `GreenwichMeanSiderealTime`) for 300 random sky positions, polarisation angles and
times between 2015 and 2025, for each of H1, L1 and V1. The antenna patterns agree to $2 \times 10^{-8}$, which is
the precision of the response tensors stored in LAL (in single precision), the time delays agree to $10^{-14}$ s, and
the sidereal time to $2 \times 10^{-9}$ rad. The tests in `tests/test_detectors.py` compare with LAL at one sky
position, and check two properties that hold for any detector: $F_+^2 + F_\times^2$ does not depend on $\psi$, and the
difference in arrival time between two sites is never larger than the light travel time between them.
