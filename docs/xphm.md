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
