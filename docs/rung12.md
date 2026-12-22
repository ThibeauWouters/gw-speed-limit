# Rung 12: the whole run compiled for the device

From the eighth rung on, the likelihood is compiled for the device, but the loop of the sampler is still JAX's: every
move of every walker is a call of the kernel, and on a GPU the time of a call is that of launching it. The twelfth
rung compiles the rest of a stage as well: the density of the samplers (the map from the unit cube to the physical
parameters, the prior and the likelihood) and the loop of the sampler, so that a stage is one call of the kernel. Both
samplers of the ladder are compiled, the differential-evolution sampler of the fifth rung and the latent sampler of
the eleventh, on the CPU and on the GPU. The aligned-spin waveforms run the differential-evolution sampler, and
IMRPhenomXPHM (with the MSA or the SpinTaylor angles) the latent sampler with the settings of the catalogue
(`gwsl.rungs.CATALOGUE`, the default preset of [the catalogue](catalogue.md)): 4096 live points and 1024 replaced per
iteration, bins of a phase tolerance of 0.05, no pilot stage, and two fixed blocks of an independence move and eleven
latent slice moves, with eight candidates a move and four modes found in $\phi_{JL}$ and $\cos \theta_{JN}$. These are
the settings of the tenth rung of IMRPhenomXPHM, so that for it the twelfth rung is the tenth compiled.

## The code

The kernels are C++ and CUDA in `src/gwsl/kernels`, in folders by part, with the Python that builds their tables and
calls them next to them:

| | |
|---|---|
| `core/` | what every part shares: the qualifiers that compile a function for both devices, counter-based random numbers, eight-lane vectors for the CPU |
| `waveforms/` | IMRPhenomD, IMRPhenomD_NRTidalv2, IMRPhenomXAS_NRTidalv3 and IMRPhenomNSBH in single precision; IMRPhenomXPHM in double precision (`xphm/`: the modes, the MSA and SpinTaylor angles, the twist), and its mixed-precision edges for the GPU (`xphm/edge32.h`) |
| `likelihood/` | the binned likelihood of each waveform and its calibration marginal: the step-by-step form (`aligned.h`, `precessing.h`), the forms of the CPU (`*_cpu.h`) and of the GPU (`*_gpu.cuh`), and the exact likelihood of the refits (`exact.h`) |
| `density/` | the map from the unit cube to the physical parameters, the prior, and the density |
| `samplers/` | the bookkeeping of a stage (`stage.h`, `latent.h`), the moves (`de.h`, `moves.h`) and the stages on the GPU (`de_gpu.cuh`, `latent_gpu.cuh`) |
| `cpu.cc`, `gpu/` | the XLA handlers of each device |
| `*.py` | the tables and the calls (`aligned`, `precessing`, `exact`, `sampling`), and `library`, which finds the built libraries |

What runs where:

| | CPU | GPU |
|---|---|---|
| the aligned-spin likelihood of the eighth rung | a thread a point | a warp a point |
| the IMRPhenomXPHM likelihood of the eighth rung | a thread a point | a launch a step (those of the density) |
| the aligned-spin density and the DE stage | a thread a point | the staged form; the stage as one CUDA graph |
| the aligned-spin latent stage | the walkers spread over the threads | one CUDA graph |
| the IMRPhenomXPHM density and latent stage | a thread a point | a launch a step; the stage as one CUDA graph |
| the exact likelihood of the refits, and the summary data of a SpinTaylor fiducial | double precision, whichever device samples | |

## The density

`chart.h` maps a point of the unit cube to the physical parameters and computes the prior and the Jacobian of the
map, as `gwsl.coordinates.SamplingCoordinates` does; `density.h` adds the likelihood of the eighth rung with its
linear-free shift. The density agrees with the JAX density of the sampler loop: the same support, and values to the
rounding of single precision.

On the CPU the density is written for one thread: the waveform of a point is set up in double precision and rounded to
single precision for the edges, and the loops over the edges and the bins are in a form that vectorises: the powers of
the frequency of each edge are made once a stage, so that the waveform needs no logarithm, root or power at an edge;
only the edges below the fiducial's cutoff are evaluated; the phasor of an edge is made once for each detector; the
sums that the calibration marginal needs are made in one pass over the bins; and the two systems of a detector
(amplitude and phase) are factorised together. For IMRPhenomXPHM (`precessing_cpu.h`) the bins are kept as structures
of arrays, the moments of each interval of the calibration spline are made in one pass, and the calibration term is
computed for eight phases at once, a phase to a lane of the vector unit.

On the GPU the aligned-spin density runs in stages (`aligned_gpu.cuh`): a block of threads holds the candidate points
of a group of walkers, and each step is spread over the threads in the way that suits it, with shared memory between
the steps. A thread is a point for the set-up of the waveform, the chart and the responses; a warp is a point for its
edges, its bins and its sums in the local basis of the calibration spline; and a thread is a block of the calibration
marginal for its solve. Where the tables of the staged form cannot be made (a calibration spline with other than ten
nodes), or a group does not fit in the shared memory, the density falls back to the warp form of the eighth rung, a
warp a point.

The density of IMRPhenomXPHM on the GPU is a chain of launches over a batch of rows (`precessing_gpu.cuh`), each
spread over the threads in its own way: the chart, the prior and the set-up of a row; the SpinTaylor equations; the
end of the inspiral angles and the table of gamma; the co-precessing modes and their twist at the edges; the sums of
the bins and of the intervals of the calibration spline; and the marginalisation over the phase, whose calibration
terms at every phase near the largest value are items of one launch for all rows. The waveform is in mixed precision
(`xphm/edge32.h`): the phases and the place in a node of the angles in double precision, the rotations, the
amplitudes and the twist in single precision, since a GPU has few double-precision units and most of these values are
of order one. The SpinTaylor equations are integrated with their right-hand side in single precision and their state
in double precision, a thread a side of a source, while the modes of the same rows are set up on a side stream.
Sources for which LAL falls back to the MSA angles take them from 64 nodes of the same form as those of the SpinTaylor
solution, fitted to the MSA angles, so that every row has the same code path; the CPU takes the same nodes.

## The samplers

The bookkeeping of an iteration (the sort, the dead points, the evidence for the stopping rule, the halves or pairs of
the survivors, and the fits for the latent sampler) is the same for both devices (`stage.h`, `latent.h`). The moves
take counter-based random numbers keyed by the seed, the iteration, the move and the walker, so that a run does not
depend on how its work is spread over threads, and the candidates of the latent sampler's moves are made by the same
functions on both devices (`moves.h`).

- On the CPU, the walkers of an iteration are spread over the threads. A latent slice move evaluates a walker's
  candidates in turn and stops at the first above the likelihood constraint, which takes the same point as evaluating
  them all.
- On the GPU, a whole stage is one CUDA graph, whose while node runs the iterations until the stopping rule with
  nothing to wait for on the host. In the differential-evolution sampler, the walkers of a group take their moves in
  the rounds of the staged density, with up to three candidates of a walker in a round (its next move, and the move
  after it whether or not the next is taken). In the latent sampler an iteration is a sequence of kernels: the fits to
  the halves of the survivors, the moves that do not depend on the walkers' points made ahead on side streams, and for
  each move the valid candidates of all walkers gathered into one batch for the density; adaptive blocks, where a
  run asks for them, are conditional nodes of the graph.

## The refits

The fiducial is refitted between stages with the exact likelihood of the candidates (`exact.h`), on the CPU in double
precision whichever device samples: the candidates are spread over the threads, one at a time, and each evaluates its
waveform at every frequency of the data and the sums that the calibration marginal needs with the spline basis at
each frequency. The waveforms of the refits are the same models as those of the samplers, on a template of their
precision; for IMRPhenomXPHM the calibration term is computed at the phases within a margin of the largest
likelihood. For GW170817 (259 201 frequencies), the eight candidates of a refit take about 0.3 s on eight threads. The
summary data of a SpinTaylor fiducial come from the same code (`gwsl.kernels.spintaylor_pieces`).

## Building

`pip install .` (or `uv sync`) builds the kernels with CMake through scikit-build-core and installs them next to the
Python modules: the library of the CPU always, and that of the GPU when a CUDA compiler is found (see the README for
the options). `scripts/build_kernels.sh <folder>` builds them with the same flags into a folder of its own, for
development, and `GWSL_KERNEL_DIR=<folder>` points `gwsl.kernels` at it.

## Check

The tests compare the compiled density with the JAX density for both aligned-spin waveforms with the calibration
marginal, the exact likelihood of the refits with the JAX likelihood in double precision, and the evidence of a
compiled stage of each sampler with that of the JAX sampler on a simulated signal. For IMRPhenomXPHM, they compare the
compiled density of the CPU with the JAX density, with the MSA angles (and the calibration marginal) and with the
SpinTaylor angles (which `gwsl.xphm_st` integrates differently: almost every point agrees to 1e-3), and the density of
the GPU with that of the CPU for both (the bulk of the points to 1e-4, a few to some 0.02, where the two forms round
differently in single precision). The waveforms of IMRPhenomXPHM themselves are compared with `gwsl.xphm` and
`gwsl.xphm_st` in double precision (`tests/test_xphm_kernel.py`).

```bash
gwsl run GW150914 --rung 12 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 12 --seeds 1 2 3 --out results
gwsl run GW150914 --rung 12 --waveform IMRPhenomXPHM-SpinTaylor --seeds 1 2 3 --out results
```
