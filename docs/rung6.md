# Rung 6: the loop of the sampler in single precision

The sixth rung runs the loop of the sampler of the fifth rung in single precision: the live points on the unit cube,
the differential-evolution moves, the sorting by density and the bookkeeping of nested sampling. The likelihood is
already in single precision from the third rung, so that, for IMRPhenomD and IMRPhenomD_NRTidalv2, every operation
within a run is now in single precision, apart from the summary data and the refits of the fiducial between stages.

As for the likelihood (see [Rung 3](rung3.md)), the loop is traced with JAX's 64-bit types switched off
(`gwsl.de.de_nested_sampling` with `dtype=float32`). Otherwise its integers, i.e. the indices of the points and the
random draws, would be 64-bit, and any double-precision constant in the functions it calls, such as the prior and the
map from the sampling coordinates, would promote the loop back to double precision. The points are converted back to
double precision for the refits and the posterior, and the evidence is summed in double precision from the densities
of the dead points.

The waveform of IMRPhenomXPHM needs double precision (see [IMRPhenomXPHM](xphm.md#the-third-rung)), so its density,
the one function that the loop calls, switches 64-bit types back on for its own body and returns its value in single
precision. Every likelihood call then computes exactly what it computed in the fifth rung, and only the loop around it
changes. As the waveform dominates the cost of a call, the gain for IMRPhenomXPHM is expected to be small.

```bash
gwsl run GW150914 --rung 6 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 6 --seeds 1 2 3 --out results
gwsl run GW150914 --rung 6 --waveform IMRPhenomXPHM --seeds 1 2 3 --out results
```

## Results

We ran three seeds of each on an NVIDIA RTX 4500 Ada. The evidence agrees with that of the fifth rung within the
scatter between seeds. A stage of GW150914 takes 0.4 s rather than 1.1 s, which brings the analysis to about 1 s; for
GW170817 the stages gain about 20%, while the rest of the analysis (the search and the refits on the 128 s segment)
is unchanged. As expected, IMRPhenomXPHM does not gain:

| | $\ln Z$, rung 5 | $\ln Z$, rung 6 | Total, rung 5 [s] | Total, rung 6 [s] |
|---|---|---|---|---|
| GW150914, IMRPhenomD | 261.66, 261.67, 261.39 | 261.51, 261.73, 261.74 | 3–4 | 1 |
| GW170817, IMRPhenomD_NRTidalv2 | 503.21, 503.38, 503.15 | 503.22, 503.33, 503.72 | 5 | 5 |
| GW150914, IMRPhenomXPHM | 261.45 | 261.57 | 1190 | 1185 |

The times are those of the whole analysis, excluding compilation. The remaining seeds of IMRPhenomXPHM are running.
