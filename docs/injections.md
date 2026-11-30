# Injections

The ladder is checked on real events, rung against rung, but a real event cannot tell us whether the posteriors are
calibrated, i.e. whether the true parameters fall within the 90% credible interval in 90% of cases. For this we
analyse simulated signals whose parameters are known, and compare the credible levels at which the true parameters
are found with a uniform distribution (a P-P test). This page describes how the simulated data are made; the test
itself is described with its results.

## A simulated event

An injection is a copy of a real event in which only the data change, so that it is analysed by exactly the code and
the settings that the event is analysed with. The trigger time, the segment, the window, the band, the prior and the
settings of the sampler are those of the event, and the strain and the PSD are replaced as follows:

- The PSD is the design sensitivity of Advanced LIGO (LIGO-T1800044-v5), which is shipped with the package, for
  both LIGO detectors.
- The noise is Gaussian, with independent real and imaginary parts of variance $S_n / (4 \Delta f)$ in each frequency
  bin, wherever the design curve is defined (from 5 Hz).
- The signal is the model of the exact likelihood, i.e. IMRPhenomD projected onto each detector, at parameters drawn
  from the prior of the event and with a phase drawn uniformly, since the likelihood marginalises over it. It is built
  on the frequencies of the segment from half a hertz below the band, where it is switched on with a half-cosine, up to
  the Nyquist frequency.

The sum of the two is transformed to a time series with the length, sampling rate and start of the analysis segment,
which then goes through the same windowing and Fourier transform as the strain of a real event
(`gwsl.data.frequency_domain`). The simulated event is built in memory and passed to the analysis as it is, without
writing any files.

The analysis uses the design curve as the PSD, as it uses the PSD of a real event, without correcting it for the
window. The windowed noise has less power in total than the design curve, by the mean square of the Tukey window
(0.875 for GW150914, whose window rises over 0.4 s at each end of the 4 s segment), but all of the missing power is in
the tapered ends of the segment, where the signal is not. The noise that enters the inner products with the signal,
which is all the likelihood depends on, has the full power of the design curve, as we checked with 400 realisations
of the noise for GW150914 (the variance of the inner product of the noise with a signal near the trigger time is 1.00
of its expected value, with an error of 0.05), so that dividing the window out of the PSD would make the posteriors
too narrow.

## Selecting the injections

Most draws from the prior are far too quiet to be detected, and a set of injections should resemble the events that a
search would find. We therefore run the search of the pipeline (see [The search](search.md)) on the simulated data of
each draw, and keep the draw if its network signal-to-noise ratio is at least 12. The draws are taken in order, each
with its own phase and noise, seeded from the seed of the set and the number of the draw, and the first $n$ that pass
make the set. Every draw is recorded with its parameters, its phase, and its optimal and search signal-to-noise ratios,
so that the selection can be checked and any injection can be rebuilt exactly from its record:

```python
from gwsl.injections import draw_set, rebuild
from gwsl.run import get_event

event, _ = get_event("GW150914")
kept, draws = draw_set(event, 100)
simulated = rebuild(event, kept[0])
```

For GW150914, 3 of the first 689 draws pass, and a draw takes about 0.4 s on eight CPU cores, almost all of it in the
search, so that a set of 100 injections takes a few hours on a CPU.
