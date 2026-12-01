# Rung 12: the whole run compiled for the device

From the eighth rung on, the likelihood is compiled for the device, but the loop of the sampler is still JAX's: every
move of every walker is a call of the kernel, and on a GPU the time of a call is that of launching it. The twelfth
rung compiles the rest of a stage as well: the density of the samplers (the map from the unit cube to the physical
parameters, the prior and the likelihood) and the loop of the sampler, so that a stage is one call of the kernel. Both
samplers of the ladder are compiled, the differential-evolution sampler of the fifth rung and the latent sampler of
the eleventh, on the CPU and on the GPU, and each waveform runs with the one that is faster.

## The density

`chart.h` maps a point of the unit cube to the physical parameters and computes the prior and the Jacobian of the
map, as `gwsl.coordinates.SamplingCoordinates` does; `density.h` adds the likelihood of the eighth rung with its
linear-free shift. The density agrees with the JAX density of the sampler loop: the same support, and values to the
rounding of single precision.

On the CPU the density is written for one thread: the waveform of a point is set up in double precision and rounded to
single precision for the edges, and the loops over the edges and the bins are in a form that vectorises: the powers of the frequency of each edge are made once a stage, so that the waveform needs no logarithm,
root or power at an edge; only the edges below the fiducial's cutoff are evaluated; the phasor of an edge is made once
for each detector; the sums that the calibration marginal needs are made in one pass over the bins; and the two
systems of a detector (amplitude and phase) are factorised together.

## The samplers

The bookkeeping of an iteration (the sort, the dead points, the evidence for the stopping rule, the halves or pairs of
the survivors, and the fits for the latent sampler) is the same for both devices (`stage.h`, `latent.h`). The moves
take counter-based random numbers keyed by the seed, the iteration, the move and the walker, so that a run does not
depend on how its work is spread over threads, and the candidates of the latent sampler's moves are made by the same
functions on both devices (`moves.h`).

- On the CPU, the walkers of an iteration are spread over the threads. A latent slice move evaluates a walker's
  candidates in turn and stops at the first above the likelihood constraint, which takes the same point as evaluating
  them all.
- On the GPU, a walker of the differential-evolution sampler takes its whole chain of moves in one launch, and the
  candidates of a move of the latent sampler are evaluated for all walkers at once.

## The refits

The fiducial is refitted between stages with the exact likelihood of the candidates (`exact.h`), on the CPU in double
precision whichever device samples: the candidates are spread over the threads, one at a time, and each evaluates its
waveform at every frequency of the data and the sums that the calibration marginal needs with the spline basis at
each frequency. The waveforms of the refits are the same models as those of the samplers, on a template of their
precision. For GW170817 (259 201 frequencies), the eight candidates of a refit take about 0.3 s on eight threads.

## Check

The tests compare the compiled density with the JAX density for both aligned-spin waveforms with the calibration
marginal, the exact likelihood of the refits with the JAX likelihood in double precision, and the evidence of a
compiled stage of each sampler with that of the JAX sampler on a simulated signal.

```bash
gwsl run GW150914 --rung 12 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 12 --seeds 1 2 3 --out results
```
