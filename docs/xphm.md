# IMRPhenomXPHM

The ladder for precessing binary black holes is built on IMRPhenomXPHM with LAL's default precession angles, those of
the multiple-scale analysis (MSA, PrecVersion 223), which are found in closed form. The SpinTaylor angles of the O4
analyses ([IMRPhenomXPHM-SpinTaylor](xphm_st.md)) need a numerical integration of the spins for every waveform, and a
likelihood call costs about the same with relative binning as on every frequency (0.21 s for a batch of 100 on the RTX
4500 Ada, against 0.20 s): the integration, not the number of frequencies, sets the cost. The early rungs of the
ladder would then take days per seed with SpinTaylor and would show nothing that the MSA angles do not, so the ladder
is climbed with the MSA angles, and SpinTaylor enters as its own rung once the sampler and the implementation make it
affordable. The costs of the early rungs with SpinTaylor are given as estimates.

## The code

`gwsl.xphm` is ripple-phenom's `generate_xphm` (vendored in `gwsl.ripple_st`) with the modes returned one by one, as
for `gwsl.xphm_st`, so that the likelihood (`gwsl.likelihood.precessing_likelihood`) marginalises over the reference
phase in the same way. The final spin is LAL's default for PrecVersion 223 (`PhenomXPFinalSpinMod 3`, from the spins
averaged over the precession cycle). The same function, with `PhenomXPFinalSpinMod 2`, gives the angles of the fallback
of IMRPhenomXPHM-SpinTaylor. Where the MSA system cannot be set up, LAL falls back to the NNLO angles (PrecVersion
102); as for SpinTaylor, this is not reproduced.

## The check against LAL

On the 200 points of the wider set of [the check of SpinTaylor](xphm_st.md#the-check-against-lal) (chirp masses from 5
to 150 solar masses), against LALSimulation's IMRPhenomXPHM with its defaults and multibanding off, the mismatch
(median for $h_+$, and the largest for $h_+$ and $h_\times$) is:

| | 200 points |
|---|---|
| ours, with LAL's spins, against LAL without multibanding | $9.6 \times 10^{-12}$, $5.6 \times 10^{-4}$ |
| ours, from the spin angles and the phase as the likelihood uses them | $9.6 \times 10^{-12}$, $5.6 \times 10^{-4}$ |
| LAL with multibanding against LAL without | $9.0 \times 10^{-8}$, $5.1 \times 10^{-5}$ |

199 of the 200 points are below $3 \times 10^{-8}$. The remaining one (a total mass of 298 solar masses) differs from LAL
by $5.6 \times 10^{-4}$ and is identical to ripple-phenom's `generate_xphm` (to $5 \times 10^{-16}$), so the difference
is in the upstream MSA angles; we leave it there. LAL did not fall back to the NNLO angles at any of the 200 points. The
test compares the waveform with LAL's at a GW150914-like and a strongly precessing point.

## The first rung

```bash
gwsl run GW150914 --rung 1 --waveform IMRPhenomXPHM --seeds 1 2 3
```

The likelihood is computed on every frequency, with the twist evaluated at each of them, and the sampler has 1000 live
points, of which 100 are replaced at every iteration, and 10 slice steps per sampled parameter. On the RTX 4500 Ada a
likelihood call takes 28 ms for a batch of 100 points, and 0.23 s for 1024 (0.23 ms per point).

## The second rung

The second rung of IMRPhenomXPHM finds its fiducial from the data, as for the aligned-spin waveforms, but through the
second rung of IMRPhenomD rather than a search of its own (`gwsl.rungs.precessing_rung2`):

1. The second rung of IMRPhenomD runs in full (the search and three stages, with 1000 live points and 100 deleted per
   iteration), with the fiducial refitted after its last stage too.
2. The best point of that refit, with the spins along the orbital angular momentum and $\theta_{JN}$ equal to the
   inclination (`gwsl.rungs.from_aligned`), is the first fiducial of IMRPhenomXPHM. The two models do not put the
   merger at the same $t_c$ (for GW150914, IMRPhenomXPHM's is 4.5 ms earlier), so this fiducial is only a rough one.
3. The sampler runs with relative binning around it, the exact likelihood (that of the first rung) is computed at the 64
   points with the largest binned likelihood, and the best becomes the fiducial of a second and last stage, which gives
   the posterior and the evidence.

Relative binning with precession and higher modes follows Narola et al. (2023), `gwsl.relbin.precessing_binned_likelihood`.
The ratio of a waveform to the fiducial is not smooth as a whole, since the twist of each mode passes through zeros at
different frequencies for different parameters, so for each mode and detector the co-precessing mode and its twist as
the detector sees it, $C_k = F_+ T_{+k} + F_\times T_{\times k}$, are each divided by the fiducial's, and the ratio

$$
u_k(f) = \frac{h_k}{h'_k} \, \frac{C_k}{C'_k} \, \frac{e^{-2\pi i f (T - T')}}{d_L}
$$

is linear in each bin, with the summary data of $H'_k = h'_k C'_k e^{-2\pi i f T'}$. The zeros of the fiducial's twist
are kept away by a floor, $|C'_k| \to |C'_k| + 0.02 \max |C'_k|$. The bins are those of `gwsl.relbin.bin_edges` with a
phase tolerance of 0.1 rad, i.e. 0.2 rad scaled by 2 for the higher modes: 300 bins for GW150914 instead of 3505
frequencies.

```bash
gwsl run GW150914 --rung 2 --waveform IMRPhenomXPHM --seeds 1 2 3
```

## The third rung

The third rung computes the binned likelihood in single precision, as for IMRPhenomD (see
[Rung 3](rung3.md)), but only after the waveform: the co-precessing modes, the angles and the twist stay in double
precision, since the set-up of the angles of the multiple-scale analysis fails in single precision. Everything after
them (the ratios $u_k$, the time shifts, the sums over the bins, the inner products of the modes and the
marginalisation over the phase) is in single precision (`gwsl.relbin.precessing_binned_likelihood` with
`single=True`), with the following changes:

- the time shift enters as the difference between the arrival time and that of the fiducial in each detector;
- $u_k$ and the summary data of each detector are scaled by $\kappa = \sqrt{\max |B_0|}$, such that the inner
  products are of order one;
- the matrix products use the full single precision, since JAX by default uses a reduced precision (TF32, with a
  10-bit mantissa) for them on recent NVIDIA GPUs, which alone would give errors of about 0.1 in $\ln \mathcal{L}$.

The first fiducial comes from the third rung of IMRPhenomD. On simulated data with a precessing signal (network
signal-to-noise ratio of about 25), at 256 points around it, the single-precision likelihood differs from the
double-precision one by a standard deviation of $8 \times 10^{-5}$ and at most $5 \times 10^{-4}$, and by at most
$1.5 \times 10^{-4}$ within 20 of the largest $\ln \mathcal{L}$. Since the waveform dominates the cost of a likelihood
call, the gain in speed is expected to be small.

```bash
gwsl run GW150914 --rung 3 --waveform IMRPhenomXPHM --seeds 1 2 3
```

## The fourth rung

The fourth rung samples in the coordinates of [Rung 4](rung4.md), adapted to the precessing prior
(`gwsl.coordinates.SamplingCoordinates`): $\ln q$; the spin magnitudes and azimuths $\phi_{12}$ and $\phi_{JL}$ as in
the prior; the tilts and $\theta_{JN}$ as their cosines, in which their isotropic priors are uniform; $\hat{d}$, with
$\theta_{JN}$ in the place of the inclination in the response of the network; and the linear-free time. The phase of
the precessing waveform would cost as much again as the likelihood, so the linear-free time is that of the (2, 2) mode
of IMRPhenomD at the components of the spins along the orbital angular momentum, $a_i \cos \theta_i$, fitted over the
bins of IMRPhenomXPHM with the signal-to-noise ratio squared of that mode for the fiducial as weights. Any function of
the intrinsic parameters gives a map with a Jacobian of one, and this one carries the part of the phase that is linear
in frequency. The first fiducial comes from the fourth rung of IMRPhenomD.

```bash
gwsl run GW150914 --rung 4 --waveform IMRPhenomXPHM --seeds 1 2 3
```

## The seventh rung

The seventh rung includes the calibration uncertainty, as for IMRPhenomD (see [Rung 7](rung7.md)), but IMRPhenomXPHM is
marginalised over the phase numerically, on a grid of phases, rather than analytically, so the calibration is
marginalised at each phase of the grid (`gwsl.calibration.phase_terms`). At a fixed phase, the log likelihood is linear
plus quadratic in the fluctuations of the calibration, without the logarithm of a Bessel function, so its integral
against their Gaussian prior is exact to second order, and the amplitude and the phase of the calibration decouple
into two systems of the size of the number of nodes. The contributions of each bin to the inner products of the
groups of modes are kept for this, and the marginalisation over the phase follows. A phase at which the expansion is
not valid, far from the phase of the signal, gets no correction. On a simulated signal, the marginal at the phase of
the signal agrees with a Monte Carlo integral over the prior to 0.03.

This marginal is solved for every phase of the grid, for every detector and every point, which makes it the most
expensive part of the likelihood. The density of a batch of points is therefore computed in chunks of 128 points
(`gwsl.de.de_nested_sampling` with `batch_size`), which bounds the memory of a call without changing the result.

```bash
gwsl run GW150914 --rung 7 --waveform IMRPhenomXPHM --seeds 1 2 3
```

## The eighth rung

The eighth rung replaces both binned likelihoods of the seventh rung with the compiled kernels of
[Rung 8](rung8.md), called from the loop of the JAX sampler: that of IMRPhenomD for the analysis that gives the first
fiducial, and that of IMRPhenomXPHM (`gwsl.kernels.precessing_binned_likelihood`) for the precessing stages. The
precessing kernel is the likelihood of the twelfth rung (`likelihood/precessing.h`) as an XLA custom call of its own,
which takes a batch of physical points in double precision and returns $\ln \mathcal{L}$ and the linear-free shift of
each, as the aligned-spin kernel does. The waveform is in double precision as in the seventh rung, and everything
after it in single precision. On the CPU each thread computes a point in turn; on the GPU the call runs the steps of
the compiled density (one launch a step over the batch), after a first step that reads the physical points in place
of points of the unit cube. Everything else is that of the seventh rung, apart from the chunks of 128 points in which
the JAX density was computed, which the kernel does not need.

On GW150914, at 4000 points (2000 drawn from the posterior of the seventh rung, 1000 of its dead points and 1000
from the prior), around the last fiducial of that run and with its calibration prior, the kernel differs from the JAX
likelihood of the seventh rung by a median of $3 \times 10^{-5}$ and at most $1.5 \times 10^{-4}$ in
$\ln \mathcal{L}$ on the CPU, and its linear-free shift from that of the coordinates by a median of
0.2 μs and at most 14 μs (both are computed in single precision, from IMRPhenomD written in C++ and in JAX).

```bash
gwsl run GW150914 --rung 8 --waveform IMRPhenomXPHM --seeds 1 2 3
```

Seed 1 on 8 threads of an Intel Core i9-14900K gives $\ln Z$ of 261.13 in 2588 s, two stages of 1295 and 1278 s,
against 261.17, 261.33 and 261.31 for three seeds of the seventh rung on an NVIDIA RTX 4500 Ada (about 7100 s each);
the Jensen-Shannon divergence of the posteriors of $\mathcal{M}_c$, $q$, $a_1$, $d_L$, $\theta_{JN}$ and
$\chi_\mathrm{eff}$ from those of the seventh rung (seed 1) is at most 2 mbit, as between its own seeds.

## The ninth rung

The ninth rung cuts down the work around the sampler as for IMRPhenomD (see [Rung 9](rung9.md)). The analysis that
gives the first fiducial is the ninth rung of IMRPhenomD (the search in single precision, and its stages before the
last with the settings of `gwsl.rungs.PILOT`), refitting its fiducial from 64 points as in the twelfth rung. The
precessing stage before the last only picks the fiducial of the last, and runs with the settings of `PILOT` too (1024
live points, 512 replaced in each iteration and 28 moves each, rather than 4096, 1024 and 224), and the fiducial of
the last stage is the best of the 8 points of largest binned likelihood.

```bash
gwsl run GW150914 --rung 9 --waveform IMRPhenomXPHM --seeds 1 2 3
```

Seed 1 on 8 threads of an Intel Core i9-14900K gives $\ln Z$ of 261.27 in 1307 s: the pilot stage takes 35 s rather
than 1295 s, and the search and the aligned-spin analysis 10 s rather than 14 s. The posteriors differ from those of
the seventh rung by at most 1 mbit.

## The tenth rung

From the tenth rung on, the stages of IMRPhenomXPHM run with the settings of [the catalogue](catalogue.md)
(`gwsl.rungs.CATALOGUE`, the default preset of `gwsl.catalogue.PRESETS`), so that the top of the ladder is the
analysis the catalogue was made with. The tenth rung samples them with the latent sampler of [Rung 10](rung10.md) in
JAX (`gwsl.latent`), with 4096 live points and 1024 replaced in each iteration, and a fixed schedule of moves for each
new point: two blocks of an independence move and eleven latent slice moves, with eight candidates a move and the
ellipsoids of four modes found in $\phi_{JL}$ and $\cos \theta_{JN}$, and no mirror move. Both stages run with these
settings (there is no pilot stage), and the bins have a phase tolerance of 0.05 rad (rather than 0.1). The analysis
of IMRPhenomD that gives the first fiducial stays that of the ninth rung, as in the twelfth rung, so that for
IMRPhenomXPHM the twelfth rung is the tenth compiled.

```bash
gwsl run GW150914 --rung 10 --waveform IMRPhenomXPHM --seeds 1 2 3
```

Three seeds on 8 threads of an Intel Core i9-14900K give $\ln Z$ of 260.92, 261.38 and 261.33 (seventh rung: 261.17,
261.33 and 261.31), in 3235–3274 s, with the posteriors within 4 mbit of those of the seventh rung. A stage takes
about as many iterations as with the sampler of the fifth rung (105–107), and about as many calls of the likelihood
per new point (192 candidates, against 224 differential-evolution moves), but the finer bins (558 rather than 300)
make each call slower, so that on the CPU this rung is slower than the ninth.

## The eleventh rung

The eleventh rung adapts the number of blocks of each iteration as for IMRPhenomD (see [Rung 11](rung11.md),
`gwsl.rungs.ADAPT`), between one and the two of the tenth rung.

```bash
gwsl run GW150914 --rung 11 --waveform IMRPhenomXPHM --seeds 1 2 3
```

Three seeds on 8 threads of an Intel Core i9-14900K give $\ln Z$ of 261.28, 261.15 and 261.41 in 1815–1834 s, with
the posteriors within 5 mbit of those of the seventh rung.
