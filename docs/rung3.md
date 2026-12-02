# Rung 3: the likelihood in single precision

The third rung computes the binned likelihood of the second rung in single precision. Most GPUs, and in particular the
consumer and workstation ones, run double-precision arithmetic at a small fraction of the single-precision rate
(1/64 on the RTX 4500 Ada), and the binned likelihood is where the sampler spends almost all of its time. Everything
else (the search, the summary data, the refits of the fiducial with the exact likelihood and the sampler) is unchanged
and stays in double precision.

## What has to change

Single precision resolves about seven significant digits, which is enough for the likelihood as long as no quantity in
it is large compared with the precision it needs. Three quantities are, and the likelihood
(`gwsl.relbin.float32_binned_likelihood`) is written such that they only enter through differences, as follows:

- The phase of the waveform at the edges of the bins reaches thousands of radians at low frequency, whereas the
  likelihood needs it to a small fraction of a radian. Since relative binning only uses the ratio of the waveform to
  the fiducial, the phase enters as its difference to the phase of the fiducial, which is small near the posterior.
  To this end the models are evaluated as an amplitude and a phase (`gwsl.waveforms.AMPLITUDE_PHASE`) rather than as
  the two polarisations.
- The arrival time is measured in seconds from the start of the segment, whereas $2 \pi f t$ needs it to about a
  microsecond at 1 kHz. It enters as its difference to the arrival time of the fiducial in each detector.
- The amplitude at 1 Mpc is of order $10^{-20}$, and is divided by the largest amplitude of the fiducial.

ripple keeps the constants of its models (the coefficients of the phase and the fits of the remnant, for example) as
arrays in double precision, and any arithmetic with them would be promoted back to double precision. The likelihood is
therefore traced with JAX's 64-bit types switched off, which makes them single precision, and returns its value in
the precision of its inputs, such that the sampler is unchanged.

## Check

On simulated data with a signal like GW150914 (network signal-to-noise ratio of about 25), at 2000 points spread around
the signal, the single-precision likelihood differs from the double-precision one by a standard deviation of 0.013
and at most 0.04 within 20 of the largest $\ln \mathcal{L}$. Further from the peak, where $\ln \mathcal{L}$ is hundreds
below it, the difference grows to a few tenths, which does not matter for the sampler. The test compares the two at
the signal and near it.

```bash
gwsl run GW150914 --rung 3 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 3 --seeds 1 2 3 --out results
```

## Results

We ran three seeds of each on an NVIDIA RTX 4500 Ada, with the settings of the second rung. The evidence is that of
the second rung within the scatter between seeds, and the time of the analysis falls by a factor of 4.7 for GW150914
and of 14 for GW170817, whose 128 s segment makes the likelihood a larger share of the cost:

| | $\ln Z$, rung 2 | $\ln Z$, rung 3 | Total, rung 2 [s] | Total, rung 3 [s] |
|---|---|---|---|---|
| GW150914, IMRPhenomD | 261.14, 261.41, 261.52 | 261.58, 261.59, 261.42 | 582–585 | 124–127 |
| GW170817, IMRPhenomD_NRTidalv2 | 503.21, 503.48, 503.32 | 503.25, 503.61, 503.54 | 882–884 | 63 |

The times are those of the whole analysis (the search, the work on the fiducial and the stages), excluding
compilation.
