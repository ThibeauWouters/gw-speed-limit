# The data

At present, the data used in this code come from the
[`speed-limits/lvk-catalogue`](https://huggingface.co/datasets/speed-limits/lvk-catalogue) dataset on Hugging Face.
For each event in the LVK catalogue with published parameter estimation, the dataset holds the strain around the
event for each detector, the PSDs and calibration envelopes of the LVK analysis, the LVK posterior samples, and the
settings of that analysis. Importantly, it only contains data and the choices made by the LVK, and none of the choices
made in this code. It is built from GWOSC and Zenodo by [`lvk-catalogue`](https://github.com/speed-limits/lvk-catalogue),
so that it can always be regenerated from the public sources.

The rest of the code only sees the data in the frequency domain (see below), so other sources of data can be added
later without changing the analysis itself.

## Loading an event

The files for one event are downloaded with `load_event`, which takes either the short name or the full name of the
event:

```python
from gwsl.data import load_event

event = load_event("GW150914")
event.detectors          # ['H1', 'L1']
event.settings           # the LVK analysis settings
x, t0, rate = event.strain["H1"]
f, psd = event.psd["H1"]
```

Only the strain, the PSDs and the two metadata files are downloaded (about 6 MB for GW150914), and they are cached
locally by `huggingface_hub`, such that a second call does not download anything. The dataset is private for now, so
a Hugging Face token with read access to it is needed (`hf auth login`). The revision of the dataset is fixed by
`gwsl.data.REVISION`, which means that a given version of this code always reads the same data.

Data that are not in the dataset can be read with `read_event`, from a local folder with the same layout as an event
in the dataset: `event.json` with the paths of the strain and PSD files, `lvk_metadata.json` with the analysis settings
and priors, and the strain and PSD files themselves.

## The analysis segment in the frequency domain

The likelihood works with the Fourier transform of a short segment of data around the event, together with the PSD at
the same frequencies. This is computed by `frequency_domain`:

```python
from gwsl.data import frequency_domain

fd = frequency_domain(event)
fd.f            # 3505 frequencies between 20 and 896 Hz, spaced by 0.25 Hz
fd.data["H1"]   # the windowed Fourier transform of the strain
fd.psd["H1"]    # the PSD at the same frequencies
```

The steps are as follows:

1. We cut out a segment of length $T$ (4 s for GW150914) that ends a fixed time after the trigger (2 s for
   GW150914). The segment starts at the last sample at or before this time.
2. We multiply the segment by a Tukey window that rises and falls over $0.4$ s at each end, as in the LVK
   analyses, such that the edges of the segment do not leak power across frequencies.
3. We take the discrete Fourier transform and multiply by the sampling interval, which gives an approximation to the
   continuous Fourier transform $\tilde{d}(f)$ in units of strain per Hz.
4. We keep the frequencies in the analysis band, and interpolate the LVK PSD onto them. A few of the LVK PSDs are
   set to infinity at frequencies outside the band, and these are left out of the interpolation.

By default every setting (the segment length, the time after the trigger, the band and the roll-off of the window) is
taken from the LVK analysis of the event, and each one can also be passed by hand, e.g. to analyse a longer segment.

There are two points worth noting here. Firstly, we use the strain at the sampling rate held in the dataset (16 kHz
for GW150914) without resampling, since the analysis band sits well below the Nyquist frequency. Secondly, we use the
PSD from the LVK analysis, rather than estimating one ourselves. The dataset only holds a few seconds of data on
either side of the segment, so this is also the only option for now.

## A quick check

With these conventions the Fourier transform of pure Gaussian noise satisfies
$\langle |\tilde{d}(f)|^2 \rangle = T S_n(f) / 2$, where $S_n(f)$ is the one-sided PSD, multiplied by the mean square
of the window (0.9 here). For GW150914 the mean of $|\tilde{d}(f)|^2 / (T S_n(f) / 2)$ over the band is 0.93 for H1
and 0.89 for L1, which is consistent with this, and tells us that the data and the PSD are normalised in the same way.
