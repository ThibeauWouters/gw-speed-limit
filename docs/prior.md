# The prior

The prior of each event is taken from the LVK analysis of that event, as it would be when we run over the whole
catalogue. In other words, the prior is never set by hand: the ranges of the masses, the spins, the distance and the
time are read from `lvk_metadata.json` in the dataset, and the forms of the prior are those used by the LVK. This page
describes the prior for IMRPhenomD, and the coordinates in which we sample, both of which are implemented in
`gwsl.prior`.

## The prior of the LVK analyses

For GW150914, the prior of the LVK analysis is as follows:

- the component masses are uniform, which corresponds to $p(\mathcal{M}) \propto \mathcal{M}$ and
  $p(q) \propto (1 + q)^{2/5} q^{-6/5}$, with $21.4 \leq \mathcal{M} \leq 42.0$ (in solar masses, in the detector
  frame) and $0.05 \leq q \leq 1$;
- the spin magnitudes are uniform up to 0.99, and the spin directions are isotropic;
- the luminosity distance is distributed as $p(d_L) \propto d_L^2$, between 10 Mpc and 10 Gpc;
- the sky position and the orientation of the binary are isotropic, and the polarisation angle and the phase are
  uniform;
- the arrival time at the centre of the Earth is uniform within 0.1 s of the trigger time.

The ranges are read by `lvk_bounds`, which only accepts the forms of the prior that we have implemented and raises an
error for anything else (e.g. a distance prior that is uniform in comoving volume), such that an event is never
analysed with a prior that differs silently from the one the LVK used.

Since IMRPhenomD only has spins along the orbital angular momentum, we use the prior that the LVK prior on the spin
vectors implies for their components $\chi_i$ along it. With a magnitude $a$ uniform in $[0, a_\mathrm{max}]$ and
an isotropic direction, $\chi = a \cos \theta$ has the density

$$
p(\chi) = \frac{1}{2 a_\mathrm{max}} \ln\left( \frac{a_\mathrm{max}}{|\chi|} \right), \qquad |\chi| \leq a_\mathrm{max},
$$

which is peaked at zero. The LVK analyses also require $1 \leq m_2 \leq m_1 \leq 1000$ solar masses. This cuts
into the prior only for very light or very heavy systems, and `Prior` checks that it does not for the event being
analysed.

## The sampling coordinates

We do not sample the sky position as $(\alpha, \delta)$ and the time at the centre of the Earth, since the data of a
network of detectors constrain these in a very correlated way. For two detectors, the data mostly constrain the
difference between the arrival times at the two sites, which fixes the angle between the source and the line joining
them, and leaves the source anywhere on a ring around this line. Following the LVK analyses, we therefore sample the
sky position as a zenith angle and an azimuth about the line from the second detector to the first, such that the
ring corresponds to a fixed zenith angle, and the time as the arrival time at the first detector, which the data
constrain directly. The ten sampled coordinates are then

```python
SAMPLED = ["M_c", "q", "chi_1", "chi_2", "d_L", "iota", "zenith", "azimuth", "psi", "t_det"]
```

and `Prior.to_physical` maps them to the parameters of the likelihood. Both changes leave the prior itself unchanged:
an isotropic sky is isotropic in any set of polar coordinates, and at a fixed sky position, a shift from the arrival
time at the centre of the Earth to that at a detector is a constant offset. The only subtlety is that the prior range
of the time is defined at the centre of the Earth, so a point is only inside the prior if the time at the centre of
the Earth is within 0.1 s of the trigger.

## Using the prior

```python
from gwsl.detectors import sidereal_time
from gwsl.prior import Prior, lvk_bounds

bounds = lvk_bounds(event.priors, s["trigger_time"])
prior = Prior(bounds, event.detectors, sidereal_time(s["trigger_time"]))
prior.log_prior(c)                          # the log prior density in the sampled coordinates
prior.to_physical(c)                        # the parameters of the likelihood
prior.sample(np.random.default_rng(0), n)   # n draws from the prior
```

## Binary neutron stars at a known position

For a binary neutron star whose host galaxy is known, as for GW170817 in NGC 4993, the sky position is fixed, and the
sampled coordinates are the physical parameters themselves (`gwsl.prior.TidalPrior`): the chirp mass, mass ratio and
spins as above, the two tidal deformabilities, uniform between 0 and $\Lambda_\mathrm{max}$, the distance, the
inclination, the polarisation angle and the arrival time at the centre of the Earth. With the sky fixed, the arrival
time at one detector is no better a coordinate than the arrival time at the centre of the Earth.

The dataset does not hold the configuration of the GWTC-1 analysis of GW170817, so its prior is not read from the
dataset but written in `gwsl.prior.PUBLISHED`, as published with that analysis
([GWTC-1](https://arxiv.org/abs/1811.12907)): masses uniform in the components, with $\mathcal{M}$ between 1.18 and
1.22 solar masses and $q \geq 0.125$; spin magnitudes up to 0.05 with isotropic directions (the low-spin prior), of
which only the components along the orbital angular momentum enter; deformabilities up to 5000; a distance
proportional to $d_L^2$ between 1 and 75 Mpc; and the sky at NGC 4993.

For a neutron star and a black hole at a known position, `gwsl.prior.FixedSkyNSBHPrior` does the same with the ranges of
an `NSBHBounds`. The black hole has no tidal deformability: $\Lambda_1 = 0$ is not sampled, and only $\Lambda_2$ is.

## Binary neutron stars with a free sky position

Without a known host galaxy the sky position is sampled as for a binary black hole, and both tidal deformabilities are
sampled in addition (`gwsl.prior.BNSPrior`, 12 dimensions). `gwsl.run.prior_of` uses it for a binary neutron star whose
event comes with priors: the ranges are read from them by `gwsl.prior.bns_bounds`, which needs the same range of spin
magnitudes for both stars and the same uniform prior from 0 on `lambda_1` and `lambda_2`. An event without priors has the
published prior at the position of its host galaxy, as above.

## Checks

We compare with the same prior built in bilby, with the `AlignedSpin` prior for the spins. For 200 000 draws from
each, the Kolmogorov-Smirnov distance between the two is below 0.004 for every parameter (the chirp mass, the mass
ratio, the spins, the distance, the inclination, the sky position, the polarisation angle and the time), consistent with
the number of draws. Pointwise, the log densities agree to $10^{-15}$ for the masses, and to $2 \times 10^{-3}$ overall,
where the difference comes from the spins: bilby interpolates the aligned-spin prior on a grid, which is least accurate
near $\chi = 0$ where the density is peaked, whilst we evaluate it exactly. The tests in `tests/test_prior.py` check
that the ranges are read correctly from the LVK priors, that the spin prior and the full prior integrate to one, and
that draws from the prior have isotropic sky positions and times inside the prior, and that the prior of a binary
neutron star integrates to one and keeps the sky fixed.
