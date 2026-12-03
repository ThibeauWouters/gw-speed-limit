# Timings and estimates

## What is measured

Every time in a `result.json` is measured, on the hardware its folder is named after, and excludes compilation:

- `time_total`, the time of the analysis: for rung 1 the sampling, and from rung 2 on the search (`time_search`), the
  fiducial of each stage with its refit (`time_fiducial`) and the stages of sampling (`stages[i].time_sampling`), and
  for IMRPhenomXPHM the aligned-spin analysis before them (`time_aligned`);
- `time_setup`, reading the data and building the likelihood, which is not part of `time_total`;
- `time_compile` and, for the runs of `gwsl run`, `time_wall`, `time_jax_compile` and `n_jax_compiles`.

The tables of the ladder quote `time_total`. Where a run is too slow to make in full (IMRPhenomD_NRTidalv2 and
IMRPhenomXPHM-SpinTaylor at rung 1), its time is an estimate and is marked as one.

## Estimating the time of a run on another device (experimental)

!!! warning "Experimental"
    `gwsl estimate` is experimental. The times quoted in the ladder are measured, never estimated with it.


`gwsl estimate` estimates the time of a run on the device it runs on, from a short run there and the `result.json` of
the same run made on any device (the reference):

```
gwsl estimate GW150914_095045/IMRPhenomD/rung8/rtx-4500-ada/seed1/result.json --out estimate.json
```

The time of a stage of sampling is its number of iterations times the time of an iteration. The number of iterations
is set by the algorithm and the posterior, not by the device (the runs of the ladder on the CPU and the GPU agree to
about one per cent), while the time of an iteration is set by the device. So the run is made with its stages cut
short (`gwsl.estimate`):

- the parts around the sampler (the search, the summary data and refits, the aligned-spin analysis of IMRPhenomXPHM
  apart from its stages) are run in full;
- each stage starts from the fiducial of the same stage of the reference, with its seed, and runs 20 iterations
  (`--iterations`). The time per iteration is the slope after the first 5 (`--warm-up`): the nested slice sampler of
  rungs 1 to 4 gives the time of each iteration, and the samplers compiled as one loop (rung 5 on) are run twice, for
  5 and for 20 iterations, and the difference is taken;
- the time of a stage of N iterations is the time of its first 20 plus N − 20 times the time per iteration, with N
  from the reference. With `--counts`, the estimate is also given for the iterations of other runs of the same
  configuration.

Scaling by iterations assumes an iteration costs the same throughout a stage:

| sampler | rungs | the work of an iteration |
|---|---|---|
| nested slice sampler | 1–4 | varies with the slices; the likelihood calls are not recorded, but the time per iteration is constant to a few per cent over a run after its first iterations |
| differential evolution (JAX, then compiled) | 5–9, 12 (IMRPhenomD, IMRPhenomD_NRTidalv2) | fixed: the same moves for every new point |
| latent sampler | 10 | fixed |
| latent sampler with adaptive blocks | 11, and the precessing stages of 12 | fewer blocks as a stage goes on; the blocks of each iteration are not recorded, so the first iterations overestimate |

The likelihood of IMRPhenomXPHM-SpinTaylor costs more for lighter sources, whose spins are integrated over more
cycles, so the first iterations of a stage, drawn from most of the prior, need not cost what the later ones do.

## Validation

The estimates were checked against full runs of IMRPhenomD on the CPU (Intel Core i9-14900K, 8 threads), seed 1. Each
estimate ran on 8 threads of the same machine, with the iterations of the GPU run (RTX 4500 Ada, seed 1) and, in a
second column, with those of the CPU run itself. The bar, set before any estimate was made, was |R − 1| ≤ 0.15 for R
the estimated over the measured `time_total`, for each of rungs 8 to 12 of IMRPhenomD and IMRPhenomD_NRTidalv2. The
check was stopped after four rungs, so it is incomplete:

| rung | measured | estimate (GPU iterations) | R | R (CPU iterations) | R against the mean of seeds 1–3 | time of the estimate |
|---|---|---|---|---|---|---|
| 8 | 22.46 s | 26.35 s | 1.17 | 1.17 | 1.17 | 25 s |
| 9 | 9.24 s | 10.39 s | 1.12 | 1.12 | 1.15 | 20 s |
| 10 | 15.46 s | 16.72 s | 1.08 | 1.09 | 1.11 | 93 s |
| 12 | 3.05 s | 2.65 s | 0.87 | 0.87 | 0.94 | 5 s |

Rung 8 misses the bar and the others pass it. The iterations of the GPU and CPU runs give the same estimate, so the
error is in the time per iteration, not in the number of iterations. Rung 11 and IMRPhenomD_NRTidalv2 were not checked.

## Limitations

- On the CPU, the time per iteration of the compiled stages rises through a stage. In the last stage of rung 12 of
  IMRPhenomD it goes from about 16 ms in the first iterations to about 26 ms near the end, so scaling the first 20
  iterations underestimates that stage by about 25%. Timing a stage near its end as well, from a live set built from
  the reference's samples, would address this; it is not done.
- The first run of a process is slower: on the short rungs, the CPU run of seed 1, which came first in its process, is
  10–13% slower than seeds 2 and 3. The estimates are compared with seed 1, and also with the mean of the seeds.
- The adaptive latent sampler (rung 11, and the precessing stages of rung 12) is scaled by iterations, as the blocks
  of moves of each iteration are not recorded.
- The cost of the likelihood of IMRPhenomXPHM-SpinTaylor depends on the masses, which the first iterations of a stage
  do not represent. Neither it nor rungs 1 to 7 have been checked.
