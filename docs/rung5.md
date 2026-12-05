# Rung 5: a nested sampler with differential-evolution moves

The fifth rung replaces the nested slice sampler of the first four rungs by a nested sampler with
differential-evolution moves, compiled as a single loop (`gwsl.de`), following NestDE. The likelihood, the sampling
coordinates, the stages and the refits are those of the fourth rung.

The slice sampler replaces each deleted point by a chain of slice steps, each of which needs several likelihood calls
one after the other, and the run returns to Python at every iteration. The cost of a run is then set by the number of
calls made in sequence rather than by the number of calls, and much of the GPU is idle. The sampler of this rung is
instead built such that every likelihood call is made for a large batch of points at once, and the whole run, from the
initial live points to the last iteration, is a single `jax.lax.while_loop`, with no return to Python.

## The sampler

The sampler works on the unit cube, which is mapped onto a box in the sampling coordinates of the fourth rung
(`gwsl.coordinates.SamplingCoordinates.box`), with $\hat{d}$ up to 2000 (4000 for GW170817), i.e. a signal-to-noise
ratio of about 0.5. The prior density and the volume of the box are folded into the density that is sampled,
$\ln(\mathcal{L} \pi V)$, so that the prior on the cube is uniform and nested sampling integrates $\mathcal{L} \pi$
over the box. At every iteration, the points of lowest density are deleted and each is replaced by a copy of one of the
surviving points that takes a fixed number of differential-evolution moves. A move is a step along the difference of
two other surviving points, scaled by a random factor (and, in one move in ten, by one, which lets the walkers jump
between modes), along a random subset of the coordinates, and it is kept only if it stays in the cube and above the
density of the last deleted point. The surviving points are split into two halves, such that the walkers start from
one half and take their steps from the other.

The live points start uniformly in the part of the cube where the prior is not zero, by rejection, and the run starts
at $\ln X_0$, the logarithm of the fraction of the cube that this part takes up, whose uncertainty enters the error on
the evidence. Starting from the whole cube instead leaves a plateau of points at zero density, and when that plateau
is larger than the fraction of points replaced per iteration, the estimate of the prior volume shrinks more slowly than
the volume itself, which biases the evidence high. The test of the sampler recovers the evidence of a Gaussian
likelihood when half of the box lies outside the prior.

The settings (`gwsl.rungs.DE`) are the following:

| Waveform | Live points | Replaced per iteration | Moves per new point |
|---|---|---|---|
| IMRPhenomD | 2048 | 512 | 112 |
| IMRPhenomD_NRTidalv2 | 2048 | 1024 | 112 |
| IMRPhenomXPHM | 4096 | 1024 | 224 |

They are the cheapest settings, on a grid of settings against the time of a run, whose evidence and posterior scatter
between seeds as little as those of the reference runs. The stages of IMRPhenomD that find the first fiducial of
IMRPhenomXPHM use the settings of IMRPhenomD. The run is compiled ahead of time, and its compilation is not part of the
time of the analysis.

```bash
gwsl run GW150914 --rung 5 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 5 --seeds 1 2 3 --out results
gwsl run GW150914 --rung 5 --waveform IMRPhenomXPHM --seeds 1 2 3 --out results
```

## Results

We ran three seeds of each on an NVIDIA RTX 4500 Ada. The evidence agrees with that of the fourth rung within the
scatter between seeds, and the time of the analysis falls by a factor of about 40 for GW150914 and 15 for GW170817:

| | $\ln Z$, rung 4 | $\ln Z$, rung 5 | Total, rung 4 [s] | Total, rung 5 [s] |
|---|---|---|---|---|
| GW150914, IMRPhenomD | 261.54, 261.50, 261.51 | 261.66, 261.67, 261.39 | 166 | 3–4 |
| GW170817, IMRPhenomD_NRTidalv2 | 503.16, 503.42, 503.30 | 503.21, 503.38, 503.15 | 77–79 | 5 |
| GW150914, IMRPhenomXPHM | | 261.45 | | 1190 |

Each stage now takes about 110 iterations for GW150914 and 45 for GW170817. The times are those of the whole analysis,
excluding compilation. The remaining seeds of IMRPhenomXPHM are running.
