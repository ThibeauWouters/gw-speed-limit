# Rung 4: sampling coordinates

The fourth rung changes the coordinates in which the sampler moves, and nothing else: the likelihood is that of the
third rung, and the prior is unchanged. The prior of an event is defined in coordinates close to the physical
parameters, in which the posterior has long and narrow ridges, e.g. along lines of constant chirp mass in the plane of
the two masses, of constant effective spin in the plane of the two spins, and of constant signal-to-noise ratio in the
distance and the inclination. A sampler that moves along straight lines, or along the differences between live points,
then has to take many small steps. Following Roulet et al. (2022), we sample instead in coordinates in which these
ridges are close to the axes (`gwsl.coordinates.SamplingCoordinates`), as follows:

- the logarithm of the mass ratio, $\ln q$, as the posterior on $q$ is one-sided against $q = 1$;
- the effective spin $\chi_\mathrm{eff} = (\chi_1 + q \chi_2) / (1 + q)$, which the data measure, and the position
  between 0 and 1 along the segment of the line of constant $\chi_\mathrm{eff}$ that lies inside the prior, which they
  barely do;
- $\hat{d} = d_L / (\mathcal{M}^{5/6} R)$, with $R$ the response of the network to the source, i.e. the antenna
  patterns of the detectors for the sky position, polarisation angle and inclination, each weighted by the sensitivity of
  its detector to the inspiral. Since the signal-to-noise ratio is close to proportional to $\mathcal{M}^{5/6} R / d_L$,
  $\hat{d}$ is close to its inverse, and nearly uncorrelated with the orientation and the sky position;
- the linear-free arrival time, below.

The other coordinates (the chirp mass, the inclination, the sky position about the line between the first two
detectors, the polarisation angle and, for a neutron star, the tidal deformabilities) are those of the prior. The
coordinates map back to those of the prior, and the log prior density in the new coordinates is that of the prior plus
the logarithm of the Jacobian of the map, which is known in closed form.

## The linear-free time

The arrival time of the signal is correlated with the masses and spins, since changing them changes the phase of the
waveform by a term that is close to linear in frequency, i.e. a shift in time. We remove this by sampling instead in
$\tau = t - b / 2 \pi$, with $b$ the slope of the weighted least-squares fit
$\Psi(f) - \Psi'(f) \approx a + b f$ over the bins of relative binning, where $\Psi$ is the phase of the waveform and
$\Psi'$ that of the fiducial, weighted by the signal-to-noise ratio squared of the fiducial in each bin
(`gwsl.coordinates.linear_free_shift`). At fixed $\tau$, a change of the masses and spins then only changes the phase
by its non-linear part. The shift depends only on the intrinsic parameters, so that the map from $t$ to $\tau$ has a
Jacobian of one. It is clipped to $\pm 50$ ms, computed in single precision as the likelihood is, and refitted with the
fiducial of each stage.

The new coordinates are not expected to make this rung faster by themselves: the slice sampler takes a fixed number of
steps for each new point, and the linear-free time costs an evaluation of the phase of the waveform at every call. They
are what the sampler of the fifth rung needs.

```bash
gwsl run GW150914 --rung 4 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 4 --seeds 1 2 3 --out results
```

## Results

We ran three seeds of each on an NVIDIA RTX 4500 Ada. As expected, the new coordinates do not make this rung faster
on their own: the evidence agrees with that of the third rung within the scatter between seeds, and the linear-free
time adds about a third to the time of GW150914:

| | $\ln Z$, rung 3 | $\ln Z$, rung 4 | Total, rung 3 [s] | Total, rung 4 [s] |
|---|---|---|---|---|
| GW150914, IMRPhenomD | 261.58, 261.59, 261.42 | 261.54, 261.50, 261.51 | 124–127 | 166 |
| GW170817, IMRPhenomD_NRTidalv2 | 503.25, 503.61, 503.54 | 503.16, 503.42, 503.30 | 63 | 77–79 |

The times are those of the whole analysis, excluding compilation.
