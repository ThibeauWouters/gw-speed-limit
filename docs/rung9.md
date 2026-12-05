# Rung 9: the work around the sampler

With the likelihood compiled for the device, the sampling of a stage takes about as long as everything around it for
a short signal, and the ninth rung cuts the latter down. It changes three things, none of which changes what the last
stage samples:

- The search is computed in single precision. The noise weights $4 \Delta f / S_n(f)$ of order $10^{46}$ would
  overflow, and are divided by their largest value, with the weighted data divided by its square root, which leaves
  $\rho^2$ unchanged; each template is divided by its largest amplitude, which does not change $\rho^2$ either. The
  filter returns the index of the arrival time, which is looked up in double precision.
- The stages before the last only pick the fiducial of the next, so they run with 1024 live points, 512 replaced in
  each iteration and 28 moves each (`gwsl.rungs.PILOT`), rather than the settings of the last stage.
- The next fiducial is the best of the 8 points of largest binned likelihood by the exact likelihood, rather than of
  64 (`gwsl.rungs.N_REFIT_TOP`).

## Check

On GW150914 and GW170817, the search in single precision picks the same template and the same arrival times as in
double precision, with the network signal-to-noise ratio within $4 \times 10^{-5}$ of it.

```bash
gwsl run GW150914 --rung 9 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 9 --seeds 1 2 3 --out results
```
