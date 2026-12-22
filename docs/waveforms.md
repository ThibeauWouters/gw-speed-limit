# The waveform

The first waveform model in the code is IMRPhenomD (see, e.g., Refs. [Husa et al. 2016](https://arxiv.org/abs/1508.07250)
and [Khan et al. 2016](https://arxiv.org/abs/1508.07253)), which describes the dominant $(\ell, |m|) = (2, 2)$ mode of
the inspiral, merger and ringdown of a binary black hole with spins aligned with the orbital angular momentum. It is a
phenomenological model written directly in the frequency domain, which makes it cheap to evaluate, and as such it is
the natural starting point for the ladder. We use the implementation in
[ripple](https://github.com/tedwards2412/ripple) ([Edwards et al. 2024](https://arxiv.org/abs/2302.05329)), which is
written in JAX, such that the waveform can be compiled together with the rest of the likelihood and evaluated on
either a CPU or a GPU.

## Calling the waveform

The waveform is computed by `gwsl.waveforms.phenomd`, which returns the two polarisations at a given set of
frequencies:

```python
from gwsl.waveforms import phenomd

h_plus, h_cross = phenomd(fd.f, M_c=30.0, q=0.8, chi_1=0.3, chi_2=-0.2, d_L=400.0, iota=0.7, f_ref=20.0)
```

The parameters are the detector-frame chirp mass $\mathcal{M}$ (in solar masses), the mass ratio $q = m_2 / m_1 \leq 1$,
the two aligned spins $\chi_1$ and $\chi_2$, the luminosity distance $d_L$ (in Mpc) and the inclination $\iota$ of the
orbital angular momentum to the line of sight. The reference frequency $f_\mathrm{ref}$ is the frequency at which the
phase is defined, and is taken from the LVK analysis of each event (20 Hz for GW150914).

The waveform is returned for a signal with zero phase at the reference frequency and with the time of coalescence at
$t = 0$. These two quantities are not passed to the waveform at all, since they enter the likelihood in a simple way:
the time is applied as a phase $e^{-2 \pi i f t}$ when the signal is projected onto each detector (see
[The detector response](detectors.md)), and the phase is marginalised analytically in the likelihood. In the same way,
the amplitude is simply proportional to $1 / d_L$.

## Binary neutron stars

For binary neutron stars we use IMRPhenomD_NRTidalv2 ([Dietrich et al. 2019](https://arxiv.org/abs/1905.06011)), which
adds to IMRPhenomD the phase and amplitude corrections of the tidal deformation of the two stars, parametrised by their
dimensionless tidal deformabilities $\Lambda_1$ and $\Lambda_2$, and tapers the amplitude above the merger frequency.
It is also taken from ripple, and is called in the same way, with the two deformabilities added:

```python
from gwsl.waveforms import phenomd_nrtidalv2

h_plus, h_cross = phenomd_nrtidalv2(fd.f, M_c=1.1975, q=0.8, chi_1=0.02, chi_2=-0.01, lambda_1=400.0, lambda_2=700.0,
                                    d_L=40.0, iota=0.7, f_ref=23.0)
```

A more recent model is IMRPhenomXAS_NRTidalv3 ([Pratten et al. 2020](https://arxiv.org/abs/2001.11412) for IMRPhenomXAS,
[Abac et al. 2024](https://arxiv.org/abs/2311.07456) for NRTidalv3), with a newer model of the black-hole binary and a
tidal phase whose Love numbers depend on the frequency. It takes the same parameters (`phenomxas_nrtidalv3`), and is
chosen by name:

```bash
gwsl run GW170817 --waveform IMRPhenomXAS_NRTidalv3
```

It is ripple's model, apart from what makes the phase at one frequency depend on the other frequencies of the array, which
a likelihood on the edges of bins cannot have. The time is always aligned at the merger frequency (LALSimulation and ripple
take the last frequency if that is lower, which only shifts the time), and the tidal phase above the merger, where the
amplitude is tapered, is neither frozen after its minimum nor replaced by its post-Newtonian form.

## A black hole and a neutron star

For a black hole and a neutron star there is IMRPhenomNSBH ([Thompson et al. 2020](https://arxiv.org/abs/2002.08383)).
Its phase is that of IMRPhenomD, with the ringdown of the remnant of such a binary and the tidal phase of NRTidalv2 for
the neutron star alone, and its amplitude is that of IMRPhenomC, corrected for the disruption of the star by the black
hole. Body 1 is the black hole, and the only deformability is that of the star, $\Lambda_2$:

```python
from gwsl.waveforms import phenom_nsbh

h_plus, h_cross = phenom_nsbh(fd.f, M_c=2.58, q=0.25, chi_1=-0.1, chi_2=0.01, lambda_2=600.0, d_L=300.0, iota=0.7,
                              f_ref=20.0)
```

The implementation is that of ripple 0.5.1, copied into `gwsl.ripple_nsbh`, since the version of ripple that we use does
not have it yet. LALSimulation allows neutron stars up to 3 solar masses, mass ratios down to 1/100 and deformabilities up
to 5000. The time of the signal follows LALSimulation called with `f_max=0`; for any other `f_max`, LALSimulation shifts
the signal in time by an amount that depends on it.

The likelihood and relative binning take the model by name, through `gwsl.waveforms.WAVEFORMS`, which holds each model
as a function of the frequencies, a dictionary of parameters and the reference frequency, and
`gwsl.waveforms.INTRINSIC`, which lists the parameters that set the shape of its waveform. The model of an event is
chosen by its class in the dataset: IMRPhenomD_NRTidalv2 for a binary neutron star, and IMRPhenomD otherwise.

## Checks

We compare with the IMRPhenomD implementation in LALSimulation (`SimInspiralChooseFDWaveform`) for 1000 random
parameters, with $\mathcal{M}$ between 21.4 and 42.0 solar masses, $q$ between 0.125 and 1, spins between $-0.99$ and
$0.99$ and an isotropic inclination, on the frequencies of the GW150914 analysis (20 to 896 Hz in steps of 0.25 Hz).
The noise-weighted relative difference, $\| h_\mathrm{ripple} - h_\mathrm{LAL} \| / \| h_\mathrm{LAL} \|$ with the
H1 PSD as the weight, has a median of $2 \times 10^{-11}$ and a maximum of $4 \times 10^{-9}$ over both polarisations,
without any alignment in time or phase. In other words, the two implementations agree to close to machine precision,
including their conventions for the time and phase. The tests in `tests/test_waveforms.py` compare with LAL values at
five frequencies for one set of parameters.

A single evaluation on these 3505 frequencies takes about 0.6 ms on a CPU.

For IMRPhenomD_NRTidalv2, the tests compare with LALSimulation at five frequencies between 23 and 1500 Hz for one set of
parameters, where the two agree to $10^{-5}$ in both polarisations; the difference is a constant phase of
$10^{-5}$ rad, which has no effect on the likelihood, since the phase is marginalised.

For IMRPhenomXAS_NRTidalv3, the tests compare the model with ripple's, and the kernel with the model. Against LALSimulation,
at 1500 draws from the prior of GW170817, the mismatch (20 to 2048 Hz, design sensitivity, maximised over the time and the
phase) has a median of $10^{-15}$ and a maximum of $10^{-4}$, the latter from the tidal phase above the merger for pairs of
deformabilities that no equation of state gives. This is with the relation between the quadrupole and the deformability of a
star that LALSimulation 6.2 uses. ripple has an older fit of it, 0.2% different (and different below $\Lambda = 0.5$, where
LALSimulation takes a black hole), for this model and for IMRPhenomD_NRTidalv2 alike: with it, the median mismatch for spins
up to 0.4 is $2 \times 10^{-8}$.

For IMRPhenomNSBH, the tests compare with LALSimulation at five frequencies between 23 and 1500 Hz for two sets of
parameters. For 400 random sources, with mass ratios between 0.02 and 1, black-hole spins up to 0.99 and deformabilities
between 0 and 5000, the relative difference on the frequencies from 23 to 2048 Hz has a median of $10^{-12}$ and a
maximum of $2 \times 10^{-5}$, for a black hole of spin 0.99. LALSimulation called with `f_max=0` stops at
$M f = 0.2$, above which our model continues; the comparison is below it.
