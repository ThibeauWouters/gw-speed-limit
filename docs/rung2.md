# Rung 2: the fiducial from the data

The second rung replaces the exact likelihood by the likelihood with relative binning (see
[Relative binning](relbin.md)), around a fiducial that is found from the data alone. This is the way the analysis has to
work in a catalogue, where nothing is known about a signal beforehand other than its trigger time, so from this rung on
the pipeline can be run on any event of the dataset as it stands. Everything else (the data, the prior and the sampler
and its settings) is the same as in the first rung.

## Finding the fiducial

The analysis runs in three steps, all of which are part of its cost:

1. The matched-filter search (see [The search](search.md)) gives the first fiducial: the loudest template of a coarse
   bank and its arrival time in each detector.
2. The sampler runs with relative binning around this fiducial. The search template is close enough to the signal for
   the binned likelihood to be accurate near the peak of the posterior, but not necessarily everywhere, so the result
   is only used to improve the fiducial: we evaluate the exact likelihood at the 64 points with the largest binned
   likelihood, and the best of them, with its arrival time in each detector, becomes the new fiducial, around which
   the summary data are rebuilt.
3. Step 2 is repeated once more, and a third and last stage of sampling gives the posterior and the evidence.

Each stage is a full run of the sampler of the first rung, with the seed `seed + 1000 * stage`. The search, the work
on the fiducial (building the summary data and refitting) and the stages are timed separately, excluding compilation,
and their sum is the total time recorded for the run. The second rung is the top of the ladder at present, so it is
what `gwsl run` does by default:

```bash
gwsl run GW150914 --seeds 1 2 3 --out results
```

## GW150914

We ran three seeds on an NVIDIA RTX 4500 Ada, with the settings of the first rung. The search finds the same template
in every run ($\mathcal{M} = 28.62$ solar masses, $q = 1$, $\chi = -0.2$, network signal-to-noise ratio 24.2) in
0.02 s, and the refits move the fiducial to $\mathcal{M}$ between 30.0 and 30.3 solar masses, with an exact
$\ln \mathcal{L}$ between 293.75 and 293.92, i.e. the same as the largest likelihood found by the first rung (293.81
to 293.86).

| Seed | $\ln Z$ | Iterations | Stages [s] | Total [s] | Compilation [s] | Effective sample size |
|------|---------|------------|------------|-----------|-----------------|-----------------------|
| 1    | $261.14 \pm 0.12$ | 333 | 193.0, 193.0, 196.0 | 582 | 29.6 | 13 127 |
| 2    | $261.41 \pm 0.12$ | 331 | 194.7, 195.5, 194.7 | 585 | 23.6 | 13 191 |
| 3    | $261.52 \pm 0.13$ | 330 | 194.9, 193.6, 194.1 | 583 | 23.3 | 13 273 |

Each stage takes about 195 s against 2787 s for the first rung, i.e. relative binning makes the sampler 14 times
faster, and the analysis as a whole is 4.8 times faster once the three stages are paid for. The search and the work on
the fiducial take less than 0.1 s in total.

The posteriors agree with those of the first rung: the Jensen-Shannon divergence of the three runs together against
the three runs of the first rung is at most 0.0016 bits (for the declination), which is below the largest divergence
between two runs of the same rung (0.004 bits). The evidences are lower than those of the first rung
($261.64 \pm 0.11$, the mean and standard deviation of its three runs), by 0.12 for seed 3, 0.23 for seed 2 and 0.50
for seed 1. This is not due to the binning: reweighting the posterior of each run to the exact likelihood keeps 99.4%
of its effective sample size and changes $\ln Z$ by only $+0.02$, for all three seeds. Instead, the last two stages
of seed 1, whose fiducials are almost identical, give 261.70 and 261.14, so the difference is the scatter of the
sampler itself, which is somewhat larger than the quoted errors suggest.
