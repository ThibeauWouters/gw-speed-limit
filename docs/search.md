# The search

From the second rung on, the likelihood is computed with relative binning, which needs a fiducial waveform that is
already close to the signal. In a catalogue analysis nothing is known about the signal beforehand apart from its
trigger time, so the fiducial has to be found from the data, and the cost of finding it is part of the cost of the
analysis. We do this in two steps: a matched-filter search, described here, gives a first fiducial, and the fiducial
is then refitted between rounds of sampling, as described with the second rung.

## The matched filter

For a template $h$ of the dominant mode at unit distance, and data $d$ in a detector, the signal-to-noise ratio
maximised over the phase, as a function of the arrival time $t$ of the signal, is

$$
\rho^2(t) = \frac{|\langle d \,|\, h \, e^{-2 \pi i f t} \rangle|^2}{\langle h \,|\, h \rangle},
\qquad \langle a \,|\, b \rangle = 4 \, \Delta f \sum_f \frac{a^*(f) \, b(f)}{S_n(f)},
$$

and the numerator at every arrival time is a single inverse FFT of $h^*(f) \, d(f) / S_n(f)$. The FFT is padded to
the next power of two above the number of frequencies in the band, which for GW150914 (4 s of data, 20 to 896 Hz)
gives arrival times about 1 ms apart. For each template and detector we keep the largest $\rho^2$ within 0.15 s of
the trigger time, and the template with the largest network signal-to-noise ratio,
$\rho_\mathrm{net}^2 = \sum_\mathrm{detectors} \rho^2$, gives the first fiducial: its chirp mass, mass ratio and spins,
and its arrival time in each detector. The sky position, distance, inclination and polarisation are not needed, since
relative binning only needs the fiducial up to a constant complex factor in each detector.

## The template bank

The bank is deliberately coarse, since the fiducial only has to be good enough for a first round of sampling. The
templates are spaced by 0.01 in $\ln \mathcal{M}$ over the prior range of the chirp mass of the event, with mass
ratios of 1, 0.5 and 0.25 (those above the smallest mass ratio of the prior) and equal aligned spins of $-0.2$, 0.15
and 0.5. For GW150914 this gives 612 templates, and the search is computed for all of them at once:

```python
from gwsl.data import frequency_domain
from gwsl.run import setup
from gwsl.search import search

event, log_likelihood, prior = setup("GW150914")
fd = frequency_domain(event)
s = event.settings
trigger = search(fd, event.detectors, s["trigger_time"] - fd.t_start, s["f_ref"], prior.bounds)
```

For GW150914, the loudest template has $\mathcal{M} = 28.62$ solar masses, $q = 1$ and $\chi = -0.2$, with a network
signal-to-noise ratio of 24.2 (19.7 in H1 and 14.0 in L1), and arrival times 37.1 ms and 30.3 ms after the trigger time
in H1 and L1. The search takes 0.12 s on a single CPU once compiled.

## Checks

A template of the bank injected without noise into two detectors, at arbitrary arrival times and phase, is recovered
exactly, with its arrival times to within one step of the time grid (`tests/test_search.py`).
