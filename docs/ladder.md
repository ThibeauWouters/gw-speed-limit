# The ladder

This page lists the rungs that the ladders are built from, in order, with the optimisation that each of them adds.
The same rungs are used for every waveform model (IMRPhenomD and IMRPhenomXPHM on GW150914, IMRPhenomD_NRTidalv2 on
GW170817), and a ladder skips a rung that does not apply to it. The pages of the rungs that have been built are linked
from the navigation; the others are the plan.

| rung | optimisation |
|---|---|
| 1 | The likelihood on every frequency, computed exactly, with a nested slice sampler |
| 2 | The fiducial found from the data by a matched-filter search, and relative binning around it |
| 3 | The likelihood in single precision, with the phase and the arrival time taken relative to those of the fiducial |
| 4 | Sampling coordinates in which the posterior is close to uncorrelated, and the arrival time defined such that it is independent of the phase (linear-free time) |
| 5 | A nested sampler with differential-evolution moves, compiled as a single loop |
| 6 | The loop of the sampler in single precision |
| 7 | The calibration uncertainty marginalised analytically |
| 8 | The likelihood written as compiled kernels (CUDA on GPUs, C++ with OpenMP on CPUs), called from the sampler of rung 5 |
| 9 | The refits between the stages compiled, the search in single precision, the stages that only find the fiducial run with fewer live points, and the settings of the sampler retuned |
| 10 | A nested sampler fused with the kernels (one CUDA graph on GPUs, one compiled loop on CPUs): latent slice moves, independence moves from an ellipsoid per mode of the live points, and mirror moves of the sky position |
| 11 | The number of moves of each iteration adapted from how far the points have moved |

Every rung is run, and timed, on both a CPU and a GPU. Rungs 1 to 7 are written in JAX, which compiles the same code
for either. From rung 8 on, the likelihood and then the sampler are written by hand for each kind of device, CUDA for
NVIDIA GPUs and C++ with OpenMP (and the vector instructions of the processor) for CPUs, with the same algorithm and
the same settings on both, so that the two give the same posteriors and the cost of the optimised analysis can be
quoted for either (what is timed, and how the time of a run on another device is estimated from a short run, is
in [Timings and estimates](timing.md)). The evidence is
compared with that of rung 7 from rung 7 on, since the marginalisation over the calibration changes the likelihood.
Rungs 10 and 11 each change the sampler, so each is also checked with a P-P test on a set of injections
([Injections and the P-P test](injections.md)).

## The waveform models

The rungs of the waveform models differ in the following ways:

- IMRPhenomXPHM uses the precession angles of the multiple-scale analysis (MSA), LAL's default. Its second rung finds
  its fiducial through the second rung of IMRPhenomD. From rung 8 on, the same kernels give the angles of the
  multiple-scale analysis or those of SpinTaylor, as LAL's IMRPhenomXPHM-SpinTaylor does.
- IMRPhenomXPHM-SpinTaylor enters at the twelfth rung only, on these kernels. Its earlier rungs integrate the spins
  for every waveform, which makes them too slow to run in full, so their costs are estimated from the cost of a
  likelihood call and the number of calls.
- IMRPhenomD_NRTidalv2 starts at rung 2, as the likelihood over the 128 s of GW170817 is too slow to compute on every
  frequency, and its cost is estimated in the same way. Its sky position is fixed at that of the host galaxy, so its
  sampler has no mirror moves.

## Running the whole ladder

`gwsl ladder` runs the standard set of runs, in order, with seeds 1, 2 and 3:

| waveform | event | rungs run |
|---|---|---|
| IMRPhenomD | GW150914 | 1 to 12 |
| IMRPhenomD_NRTidalv2 | GW170817 | 2 to 12 (rung 1 is an estimate) |
| IMRPhenomXPHM | GW150914 | 1 to 12 |
| IMRPhenomXPHM-SpinTaylor | GW150914 | 12 (the earlier rungs are estimates) |

```bash
gwsl ladder --dry-run                                        # what would run, with the time of each on an RTX 4500 Ada
gwsl ladder --out results                                    # the whole ladder
gwsl ladder --waveform IMRPhenomD --rungs 8 9 10 11 12 --out results
```

Each run is the same as that of `gwsl run <event> --rung <n> --waveform <w> --seeds <s>`, saved in the same folder
(`<out>/<event>/<waveform>/<rung>/<hardware>/seed<s>`). A run already saved there for this hardware is skipped, so the
ladder can be stopped and started again, and a rung that is not built for a waveform yet is reported as skipped. At the
end it prints the time and ln Z of each run. The set is the table `STANDARD` in `gwsl.ladder`. The first rungs of
IMRPhenomXPHM take hours per seed; on our RTX 4500 Ada the whole set takes about two days.

## The power of the window

The LVK analyses of GWTC-1 to GWTC-3 multiplied the PSD by the power of the Tukey window of the segment,
$\overline{w^2}$ (0.875 for the 4 s of GW150914), as bilby did before version 2.3, and those of GWTC-4 and later do
not (`gwsl.data.window_power`). The ladder is run without the factor and the catalogue with it where the LVK analysis
of the event had it, so each command has its own default:

| command | default |
|---|---|
| `gwsl run`, `gwsl ladder`, `gwsl pp` | `none`: no factor |
| `gwsl catalogue run` | `lvk`: as the LVK analysis of each event |

`--window-power {lvk,all,none}` overrides the default, as does the environment variable `GWSL_WINDOW_POWER` if it is
set (the option wins over the variable). From Python the rule is `lvk` unless `gwsl.data.set_window_power` changes it.
The two differ by about 40 in ln Z for GW150914 (about 261 without the factor, 303 with it), so runs to be compared with
the published ladder should keep the default. Each run records the rule, whether the factor was applied and why, as
`analysis.window_power` in its `result.json`, and the cards and the reweighting read the PSD of a run again with the
factor it was run with.
