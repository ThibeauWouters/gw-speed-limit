# The likelihood

With the data in the frequency domain (see [The data](data.md)), the response of each detector (see
[The detector response](detectors.md)) and the waveform (see [The waveform](waveforms.md)), we can now write down the
likelihood. This page describes the likelihood of the first rung, which is evaluated on every frequency in the
analysis band, without any compression, and is implemented in `gwsl.likelihood`.

## The Gaussian noise likelihood

We assume that the noise in each detector is stationary and Gaussian, with the one-sided PSD $S_n(f)$, and independent
between detectors. With the noise-weighted inner product

$$
\langle a | b \rangle = 4 \Delta f \sum_f \frac{a^*(f) \, b(f)}{S_n(f)},
$$

where the sum runs over the frequencies in the band, the log likelihood of a signal $h$ in the data $d$, relative to
the hypothesis that the data contain only noise, is

$$
\ln \mathcal{L} = \sum_\mathrm{detectors} \left( \mathrm{Re} \langle d | h \rangle - \frac{1}{2} \langle h | h \rangle \right).
$$

Since we always work relative to the noise-only hypothesis, the term $\langle d | d \rangle$ never appears, and the
evidence that we compute later is directly the Bayes factor between a signal and noise.

## Marginalising over the phase

For a waveform that only contains the dominant $(2, 2)$ mode, changing the phase of the signal multiplies $h$ in every
detector by the same complex phase. As such, the term $\langle h | h \rangle$ does not depend on the phase, and the
likelihood can be integrated analytically over a uniform prior on it,

$$
\frac{1}{2 \pi} \int_0^{2 \pi} \exp\left( \mathrm{Re} \left[ e^{i \phi} \langle d | h \rangle \right] \right) d \phi
= I_0\left( |\langle d | h \rangle| \right),
$$

where $I_0$ is the modified Bessel function of the first kind. The log likelihood that we sample is then

$$
\ln \mathcal{L} = \ln I_0\left( \Big| \sum_\mathrm{detectors} \langle d | h_0 \rangle \Big| \right)
- \frac{1}{2} \sum_\mathrm{detectors} \langle h_0 | h_0 \rangle,
$$

where $h_0$ is the signal at zero phase. This removes one parameter from the sampling at no cost, and $\ln I_0$ is
computed as $\ln(e^{-x} I_0(x)) + x$ such that it does not overflow for the large values of $|\langle d | h \rangle|$
that a loud signal gives.

## Building the likelihood for an event

The likelihood is built once per event by `phase_marginalised_likelihood`, which takes the frequency-domain data, the
detectors, the trigger time and the reference frequency (the last three from the LVK analysis settings), and returns a
function of the parameters:

```python
from gwsl.data import frequency_domain, load_event
from gwsl.likelihood import phase_marginalised_likelihood

event = load_event("GW150914")
s = event.settings
log_likelihood = phase_marginalised_likelihood(frequency_domain(event), event.detectors, s["trigger_time"], s["f_ref"])
log_likelihood(dict(M_c=30.5, q=0.8, chi_1=0.0, chi_2=0.0, d_L=440.0, iota=2.7, ra=1.4, dec=-1.2, psi=2.0, t_c=0.02))
```

Everything that does not depend on the parameters (the data divided by the PSD, the weights $4 \Delta f / S_n$, the
detector geometry and the sidereal time at the trigger) is computed once at this stage. The parameters are the
chirp mass, mass ratio and spins of the waveform, the luminosity distance and inclination, the sky position and
polarisation angle, and the time $t_c$, which is the arrival time at the centre of the Earth *relative to the trigger
time*. For every detector, the signal is projected with the antenna patterns at the sidereal time of arrival, and
shifted to the arrival time at that detector.

The choice of a time relative to the trigger matters more than it might appear. A GPS time of order $10^9$ s can
only be held to about $10^{-7}$ s in double precision, and adding a small offset to it rounds the offset to this
precision. This is small, but for parameters away from the maximum likelihood, where $\langle d | h \rangle$ changes
quickly with the time, it shifts the log likelihood by up to $10^{-2}$. Working with the time relative to the trigger
avoids the rounding altogether, and the absolute time only appears once, through the start of the segment.

## Checks

We compare with the phase-marginalised `GravitationalWaveTransient` likelihood of bilby, given the same data, PSDs and
band, and IMRPhenomD from LALSimulation, at 40 points: 20 drawn from the LVK posterior of GW150914 (taking the aligned
spins as $a_i \cos \theta_i$), and 20 of these with the chirp mass, distance, sky position, polarisation angle and time
perturbed. The log likelihoods span $-1900$ to $266$. When bilby is given the time as an absolute GPS time, as it
expects, the two agree to $5 \times 10^{-7}$ at the 20 posterior points and to $10^{-2}$ at the perturbed points, where
the difference is entirely due to the rounding of the time described above. If we round the time in the same way,
they agree to $1.5 \times 10^{-6}$ at all 40 points, which is consistent with the differences between the two
waveform implementations (see [The waveform](waveforms.md)).

The 40 points and their log likelihoods are stored in `tests/data/gw150914_phenomd_lnl.json`, and
`tests/test_likelihood.py` checks that the likelihood reproduces them to $10^{-8}$. Every later rung, each of which
changes how the likelihood is computed, is checked against these same points. The other tests check that $\ln I_0$
matches SciPy and does not overflow, and that the closed form agrees with a numerical integral over the phase.

A single evaluation of the likelihood for GW150914 (two detectors and 3505 frequencies) takes about 0.6 ms on a CPU.
