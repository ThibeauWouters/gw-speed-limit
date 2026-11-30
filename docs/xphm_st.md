# IMRPhenomXPHM-SpinTaylor

The LVK analyses of O4 use IMRPhenomXPHM with the precession angles of its SpinTaylor version (PrecVersion 320), in
which the angles follow from a numerical integration of the post-Newtonian equations for the spins and the orbital
angular momentum, rather than from the multiple-scale analysis of the earlier versions. This is the second waveform of
the ladder for binary black holes, and the one we take to the catalogue.

## The code

The waveform is that of ripple-phenom (a fork of ripple with the SpinTaylor angles in JAX), which we vendor in
`gwsl.ripple_st`: the modules that the waveform imports, at commit 8645ea7 of the branch `spintaylor_xpnr`, with
mechanical changes and two corrections to the integration of the spins (see the README of the folder). In both,
ripple-phenom returned NaN where LAL has a waveform: a stage of a Runge-Kutta step with a non-positive orbital frequency
ended the integration, where LAL retries the step with a tenth of its length, and a forward integration with a single
coarse sample gave a spline interval of zero width. It is vendored rather than installed because ripple-phenom
needs Python 3.12 and installs under the same name as the ripple release that the other waveforms come from.

`gwsl.xphm_st` uses it as the LVK analyses do, which differs from ripple-phenom's defaults in three ways:

- The final spin. The LVK set `PhenomXPFinalSpinMod 2`, in which the precessing final spin is that of the initial
  in-plane spins, whereas ripple-phenom follows LAL's default (4), in which it is estimated again from the spins at the
  end of the integration, which changes the waveform of a strongly precessing source noticeably.
- The modes are returned one by one, so that the likelihood can marginalise over the reference phase (below).
- The fallback to the angles of the multiple-scale analysis. LAL's SpinTaylor angles need at least four samples of the
  integration of the spins and of the grid of gamma. For heavy binaries the integration from `f_ref` can end after a
  step or two, and then LAL does not fail but carries on with the MSA angles (PrecVersion 223) and the caller's other
  arguments, so that in this region the waveform of the LVK analyses is that of PrecVersion 223. ripple-phenom returns
  NaN there, which the likelihood would take as a likelihood of zero, cutting the region out of the prior. We follow
  LAL. Its further fallback, to the NNLO angles (PrecVersion 102) where the MSA system cannot be set up, is not
  reproduced.

The integration of the spins uses buffers of a fixed size, which `gwsl.xphm_st.settings` sizes for the smallest total
mass and symmetric mass ratio of the prior, so that the waveform compiles once for the whole prior. For sampling, the
gamma angle is integrated on LAL's grid below 50 Hz and on a grid whose cells grow as 1/64 of their frequency above it,
which needs far fewer cells than LAL's uniform grid and gives the same waveforms (below).

## The check against LAL

We compared the waveform with LALSimulation's IMRPhenomXPHM (lal 7.7.1, lalsimulation 6.2.1) with the arguments of the
LVK analyses (`PhenomXHMReleaseVersion 122022`, `PhenomXPFinalSpinMod 2`, `PhenomXPrecVersion 320`) on two sets of
points, half of each with spins drawn isotropically and half with a large in-plane spin of the heavier black hole, and
mass ratios from 0.1 to 1: 100 points with chirp masses from 15 to 80 solar masses (the binary black holes of the
ladder), and 200 with chirp masses from 5 to 150 solar masses (those of the catalogue). The waveforms are compared
between 20 and 1024 Hz with a step of 1/8 Hz, and `f_ref` = 20 Hz. The mismatch, weighted by the design noise of
Advanced LIGO and not maximised over time or phase, is as follows (the median for $h_+$, and the largest for $h_+$
and $h_\times$):

| | 100 points | 200 points |
|---|---|---|
| ours, with LAL's spins, against LAL without multibanding | $2.6 \times 10^{-11}$, $6.5 \times 10^{-9}$ | $6.5 \times 10^{-12}$, $1.3 \times 10^{-8}$ |
| the same, with LAL's grid of gamma everywhere | $2.6 \times 10^{-11}$, $6.5 \times 10^{-9}$ | $6.5 \times 10^{-12}$, $1.3 \times 10^{-8}$ |
| ours, from the spin angles and the phase as the likelihood uses them, against LAL without multibanding | $2.6 \times 10^{-11}$, $5.9 \times 10^{-5}$ | $8.1 \times 10^{-12}$, $9.7 \times 10^{-5}$ |
| LAL with multibanding (as the LVK ran it) against LAL without | $3.3 \times 10^{-8}$, $9.7 \times 10^{-6}$ | $5.5 \times 10^{-8}$, $4.0 \times 10^{-5}$ |
| LAL with the MSA angles (PrecVersion 223) against PrecVersion 320 | $1.5 \times 10^{-2}$, $0.80$ | $1.9 \times 10^{-2}$, $1.5$ |

The third line checks the conversion from the spin angles of the LVK analyses to LAL's frame
(`gwsl.prior.lal_frame_spins`) and the way the reference phase enters the modes. The second shows that the coarser grid
of gamma changes nothing at this level.

On the wider set, LAL fell back to the MSA angles at 3 of the 200 points (total masses of 310 to 574 solar masses), and
so do we, at exactly these 3 and no others; there our waveform matches LAL's to a mismatch of $1.3 \times 10^{-8}$ at
most. Without the two corrections to ripple-phenom, 10 of the 200 points were NaN: the 3 of the fallback and 7 others
(total masses of 282 to 356 solar masses) at which LAL has SpinTaylor angles, and which we now reproduce. None of the
100 points of the first set is affected. The tests compare the spins, the waveform at a point of the first set, and the
waveform at two heavy points, one with the fallback and one that needed the corrections, with values from LAL.

## The likelihood

With higher modes and precession the reference phase $\phi$ no longer multiplies the whole waveform: it multiplies the
modes with $m' = 1, 2, 3, 4$ in the co-precessing frame by $e^{i m' \phi}$. Writing the signal in a detector as

$$
h(\phi) = \sum_{m=1}^{4} R_m \, e^{i m \phi},
$$

with $R_m$ the sum of the modes with $m' = m$, the log likelihood at any phase follows from the four inner products
$\langle d | R_m \rangle$ and the sixteen $\langle R_m | R_{m'} \rangle$, and we marginalise over the phase by averaging
the likelihood over 1024 phases spaced evenly over $[0, 2\pi)$ (`gwsl.likelihood.precessing_likelihood`). The prior is
that of the LVK analysis of the event, with the spins sampled as there, by their magnitudes, tilts and the azimuths
$\phi_{12}$ and $\phi_{JL}$, and the orientation by $\theta_{JN}$ (`gwsl.prior.PrecessingPrior`).

```bash
gwsl run GW150914 --rung 1 --waveform IMRPhenomXPHM-SpinTaylor --seeds 1
```

## The cost of the first rung

On the RTX 4500 Ada the likelihood of GW150914 takes 0.32 s for a batch of 200 points (1.6 ms per point), and 0.30 s
for a batch of 100, against 5.7 ms for 200 points of IMRPhenomD: a call costs about the same whatever the batch, since
most of it is the sequential integration of the spins. The first rung of IMRPhenomD took 2787 s for 328 iterations of
100 slice steps, i.e. about 15 likelihood calls of the batch per slice step. With the same sampler, about 330
iterations of 140 slice steps (14 sampled parameters) would take about 57 hours, with 2000 live points as with 1000,
per seed. About an eighth of the cost of a call is the MSA angles of the fallback, which are evaluated for every point
of the batch and kept only where they are needed (without them, 0.28 s for 200 points).
