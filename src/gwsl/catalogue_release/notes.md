## The runs

- **Default settings** (`seed1`, `seed2`):
  - 4096 live points, with 1024 deleted per iteration;
  - slice sampling in a learnt latent space, with 2 x (1 + 11) block steps per iteration and 8 candidates;
  - single precision on the GPU, and relative binning with epsilon 0.05.
  - Each run records its full settings in `result.json`. The sampler sees the binned likelihood.
- **Exact reweighting.** 5000 draws of each posterior are given the exact likelihood: no binning, double precision, with
  the calibration marginalised. The posteriors and ln Z on the cards are those of the exact likelihood. The ESS fraction
  of the reweighting is in the table of each card and in `runs.csv` (`ess_exact`).
- **Escalation** (`seed<N>-escalated`). The rule was fixed before seed 2 was run: an event is rerun at both seeds if its
  two default runs differ by more than 30 millibits in the max JSD, or by more than 0.5 in ln Z.
  - This picks 16 events. GW190720_000836 is left out: its disagreement comes from missing data.
  - The rerun uses 8192 live points, 2048 deleted, 12 candidates, 2 x (1 + 23) block steps, and modes tracked in
    (phi_jl, cos_theta_jn, zenith, azimuth).
- **The comparison with the LVK.**
  - The LVK samples are reweighted to our prior (zero outside our support), and the LVK ln BF is moved onto our prior in
    the same way (`gwsl.lvk`).
  - The headline metric is the largest Jensen-Shannon divergence over M_c, q, chi_eff, chi_p, d_L, theta_jn, ra
    and dec.
  - JSDs here are in millibits (mbit). An event is flagged if this is above 50 mbit or the ESS fraction of the exact
    reweighting is below 0.9.

- **Seeds 3-5** (`seed3`, `seed4`, `seed5`), added after the catalogue's decisions were made, to show the scatter
  between seeds. They use the default settings and were run from code 7c53784, with the same kernels and the same
  compiled code (the catalogue's JAX compilation cache, so that XLA picks the same GPU kernels). From a clean checkout
  that code reproduces `seed1` bit for bit. They do not change the escalation or the chosen results, which are defined
  on `seed1` and `seed2`. The median total time per event is 19.7 s, as for `seed1` and `seed2`.

## Five seeds

- ln Z under the exact likelihood: the standard deviation over the five seeds has median 0.09 (90%: 0.18). Three events
  have a range above 1: GW191216_213338 (2.36), GW231123_135430 (1.98) and GW241011_233834 (1.51).
- Over the 10 pairs of seeds of each event (2,730 pairs), the largest JSD has median 4.6 mbit (90%: 14.0 mbit). 55
  pairs are above 50 mbit, concentrated in a few events. The largest are GW191216_213338 (720 mbit), GW241011_233834,
  GW240615_113620 and GW231123_135430 (265-277 mbit).
- Six events have a seed among 3-5 that differs from the chosen result by more than 50 mbit or more than 1 in ln Z:
  GW190828_065509 (seed 4, 54 mbit), GW191216_213338 (seeds 3 and 4, up to 118 mbit), GW200208_222617 (seed 3, 91
  mbit), GW231123_135430 (seeds 3-5, up to 123 mbit; Delta ln Z -1.28 for seed 3), GW240615_113620 (seeds 3 and 4, up
  to 236 mbit in ra) and GW241011_233834 (seeds 4 and 5, up to 120 mbit in ra). Most of these were already escalated or
  flagged; GW190828_065509, GW200208_222617 and GW240615_113620 were not. Their cards show all five seeds.
- Against the LVK, 9, 7 and 7 of the runs of seeds 3, 4 and 5 are above 50 mbit (seeds 1 and 2: 8 and 10), and 1 of
  each has an exact-reweighting ESS below 0.9 (seeds 1 and 2: 0 and 2).

## The chosen result per event

The rule was set without looking at the LVK comparison. Each event's result is its `seed1` run, or its
`seed1-escalated` run if it was escalated. The exception is an escalated run with ESS < 0.9 where the default has
ESS >= 0.9: the default is then kept. This applies to GW191113_071753 and GW200208_222617, where the wider search
reaches regions the binned likelihood handles badly.

That gives 259 events on `seed1` and 14 on `seed1-escalated`: GW151226_033853, GW190517_055101, GW190725_174728,
GW191103_012549, GW191109_010717, GW191127_050227, GW191216_213338, GW200316_215756, GW230723_101834, GW231123_135430,
GW240527_230910, GW241011_233834, GW250118_055802 and GW250119_190238.

| release | events | flagged | median max JSD [mbit] | 90% max JSD [mbit] | dlnZ median | dlnZ 16-84% |
|---|---|---|---|---|---|---|
| GWTC-2.1 | 51 | 1 | 6.5 | 16.6 | -0.075 | [-0.268, +0.100] |
| GWTC-3 | 32 | 4 | 9.0 | 51.4 | -0.047 | [-0.263, +0.085] |
| GWTC-4.1 | 86 | 0 | 2.9 | 6.6 | -0.033 | [-0.176, +0.058] |
| GWTC-5.0 | 104 | 0 | 4.3 | 11.1 | -0.100 | [-0.290, +0.044] |
| all | 273 | 5 (1.8%) | 4.3 | 13.7 | -0.066 | [-0.267, +0.071] |

- dlnZ is our ln Z on the LVK prior minus the LVK ln BF. It covers the 267 events with an LVK ln BF; 5 have
  |dlnZ| > 1.
- Between the two default seeds, the max JSD has median 4.4 mbit (90%: 12.2 mbit) and |ln Z(1) - ln Z(2)| has median 0.10
  (90%: 0.24).
- The two escalated seeds agree better than the default ones in 15 of the 16 events.

## Flagged events

`runs.csv` gives every run's largest JSD against the LVK (`jsd_lvk_max_mbit`, `jsd_lvk_param`) and its `flags`:

- `jsd>50mbit`: the largest JSD is above 50 mbit.
- `ess<0.9`: the ESS fraction of the exact reweighting is below 0.9.
- `detector_left_out`: a detector of the LVK analysis has no usable data here.
- `mc_rail`: over 1% of the posterior lies in the outer 1% of the chirp-mass prior.
- `high_precision_differs`: the default and high-precision runs of a heavy event disagree (below).
- `chosen`: the run the rule above picks.

The card of every flagged setup says why in red. The chosen result is flagged for five events:

| event | release | LVK precession | SNR | chosen run | max JSD [mbit] (param) | seed1 / seed2 / seed1-escalated / seed2-escalated | likely cause |
|---|---|---|---|---|---|---|---|
| GW190720_000836 | GWTC-2.1 | MSA | 10.1 | seed1 | 485.6 (ra) | 485.6 / 453.9 / - / - | Data: the LVK used V1, whose strain in the dataset is NaN over the start of the segment, so we analyse H1 and L1 and the sky differs |
| GW191109_010717 | GWTC-3 | MSA | 17.1 | seed1-escalated | 83.6 (chi_eff) | 87.4 / 90.7 / 83.6 / 68.6 | SpinTaylor vs MSA, stable over 4 runs |
| GW191216_213338 | GWTC-3 | MSA | 18.1 | seed1-escalated | 80.3 (M_c) | 691.8 / 62.6 / 80.3 / 15.6 | SpinTaylor vs MSA, plus a q ~ 0.1, chi_eff ~ 0.6 mode (ln Z 136.84 vs 134.7) that runs find unreliably |
| GW200316_215756 | GWTC-3 | MSA | 10.5 | seed1-escalated | 60.5 (ra) | 62.8 / 171.7 / 60.5 / 44.3 | Low SNR, sky and M_c modes; marginal |
| GW191113_071753 | GWTC-3 | MSA | 8.3 | seed1 | 52.8 (chi_eff) | 52.8 / 51.1 / 183.2 / 56.5 | Marginal, lowest SNR; SpinTaylor vs MSA |

The LVK analysed the four GWTC-3 events with MSA precession rather than SpinTaylor, so some difference is expected.

GW200308_173609 and GW200322_091133 (both heavy, with SNR below 8.2) are also flagged `mc_rail`, with JSDs of 16.5 and
11.4 mbit.

## Run time (one RTX 4500 Ada, from local data to files saved)

| runs | events | total time, sum | process wall | JAX compilation |
|---|---|---|---|---|
| seed1 | 273 | 100.1 min | 2.10 h (two processes) | 14.9 min |
| seed2 | 273 | 100.2 min | 1.86 h (one process, warm cache) | 3.1 min |
| escalated, per seed | 16 | 73.7 min | 1.25 h | |

- The total time covers the search, both sampling stages and the posterior, and excludes start-up and compilation. On
  the default settings its median is 19.5 s per event (10-90%: 13.9-31.2 s); an escalated run takes 163-413 s.
- The chosen catalogue takes about 3.35 h of GPU process wall. The exact reweighting runs on the CPU alongside and is
  not included.

## The default end of the SpinTaylor inspiral, checked against high precision

The 42 events with LVK median detector-frame total mass above 150 Msun were rerun at seed 1 with the high-precision
SpinTaylor end of inspiral (`seed1-high-precision`, otherwise the default settings), and reweighted to the exact
likelihood of that model.

- Between `seed1` and `seed1-high-precision`, the largest JSD has median 3.4 mbit and |Delta ln Z| has median 0.11.
  This is the size of the scatter between two default seeds.
- One event differs by more than 30 mbit or 0.5 in ln Z: GW231123_135430, with 88.4 mbit in dec and Delta ln Z = +1.64.
  - Its two default seeds already differ by 156 mbit and 0.65, which is why it was escalated.
  - Its chosen run, `seed1-escalated`, agrees with the LVK at 6.4 mbit.
  - It is flagged `high_precision_differs`.
- The next largest differences are GW200208_222617 (27.5 mbit, Delta ln Z +0.45) and GW231028_153006 (24.7 mbit). All
  the others are below 12 mbit.
- Against the LVK, the high-precision runs have a median largest JSD of 3.3 mbit (the default `seed1`: 3.4), with none
  above 50 mbit.

The default rule is therefore kept for the catalogue, and the chosen result of these events is unchanged.

## Known limitations

- **The end of the SpinTaylor inspiral.**
  - The default SpinTaylor kernels (code e446946) end the inspiral precession angles at the root of the orbital
    energy. LAL ends them at its last RKF45 step.
  - For heavy sources this gives a 3-6% waveform error on a few per cent of draws. The sampler and the exact likelihood
    share the error, so the exact reweighting cannot see it.
  - The high-precision option (code 346b2aa) follows LAL's integration of the end of the inspiral and matches LAL to
    < 1e-4. It is about 10 times slower on heavy events, so it is kept for checks rather than made the default.
- GW190720_000836: the dataset's V1 strain is NaN over the first 2.3 s of the LVK segment, so the runs use H1 and L1
  only.
- **Code commits.** The `code_commit` of each run is the commit it was run with. In the repository's history the same
  code is in commits with other metadata: e446946 is 36b2758 and 346b2aa is 9a53b05 (identical trees).

The data are those of lvk-catalogue, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are derived
from data and products of the LIGO Scientific Collaboration, the Virgo Collaboration and the KAGRA Collaboration, from
the Gravitational Wave Open Science Center (https://gwosc.org). Please acknowledge GWOSC and the LVK as GWOSC asks
(https://gwosc.org/acknowledgement/). This dataset is not an LVK product.
