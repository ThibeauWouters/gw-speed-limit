# Relative binning

The likelihood of the first rung is evaluated on every frequency in the band, i.e. 3505 frequencies for GW150914, and
almost all of its cost is the waveform at those frequencies. Relative binning
([Zackay, Dai & Venumadhav 2018](https://arxiv.org/abs/1806.08792)) reduces this to a few tens of frequencies, by
working with the ratio of the waveform to a fiducial waveform that is already close to the signal. This page
describes the binned likelihood, implemented in `gwsl.relbin`; how the fiducial is found is described in
[The search](search.md).

## The binned likelihood

For a waveform $h$ close to a fiducial waveform $h_0$, the ratio $r(f) = h(f) / h_0(f)$ varies slowly with frequency,
even though $h$ and $h_0$ themselves oscillate rapidly. We split the band into bins within which $r$ is close to
linear, $r(f) \simeq r_0 + r_1 (f - f_b)$ with $f_b$ the centre of the bin $b$, so that the inner products of the
likelihood (see [The likelihood](likelihood.md)) become

$$
\langle d | h \rangle \simeq \sum_b \left( r_0 A_0 + r_1 A_1 \right), \qquad
\langle h | h \rangle \simeq \sum_b \left( B_0 |r_0|^2 + 2 B_1 \, \mathrm{Re}(r_0^* r_1) + B_2 |r_1|^2 \right),
$$

where the *summary data*

$$
A_n = 4 \Delta f \sum_{f \in b} \frac{d^*(f) \, h_0(f) \, (f - f_b)^n}{S_n(f)}, \qquad
B_n = 4 \Delta f \sum_{f \in b} \frac{|h_0(f)|^2 \, (f - f_b)^n}{S_n(f)}
$$

are computed once from the data and the fiducial. The coefficients $r_0$ and $r_1$ only need the waveform at the edges
of the bins, so the waveform is evaluated at a few tens of frequencies rather than thousands, and the likelihood is
marginalised over the phase as before. Since a constant complex factor in $h_0$ cancels in $r \, h_0$, the fiducial only
needs to be known up to such a factor in each detector, i.e. through its chirp mass, mass ratio and spins and its
arrival time in each detector, without its sky position, distance, inclination or polarisation.

## The bins

Following Zackay, Dai & Venumadhav (2018), the phase difference between any two waveforms is bounded by a sum of
post-Newtonian power laws $f^\gamma$, with $\gamma \in \{-5/3, -2/3, 1, 5/3, 7/3\}$, each normalised to change by
$2\pi$ over the band, and a new bin starts whenever this bound has grown by $\epsilon = 0.5$ rad since the start of the
previous one. The bins are therefore narrow at low frequencies, where the phase changes quickly, and wide at high
frequencies. For GW150914 this gives 62 bins, so the waveform is needed at 63 frequencies instead of 3505:

```python
from gwsl.relbin import binned_likelihood

log_likelihood = binned_likelihood(fd, event.detectors, s["trigger_time"], s["f_ref"], fiducial, t_detectors)
```

where `fiducial` holds the chirp mass, mass ratio and spins of the fiducial, and `t_detectors` its arrival time in each
detector relative to the start of the segment.

For a binary neutron star the tidal phase grows quickly at high frequencies, faster than the power laws allow for, so
the bins are made narrower ($\epsilon = 0.3$ rad) and no bin is allowed to be wider than 4 Hz. For GW170817 (23 to
2048 Hz over 128 s) this gives 564 bins instead of 259 201 frequencies. The fiducial then also holds the two tidal
deformabilities, and the model is passed by name (`waveform="IMRPhenomD_NRTidalv2"`).

The bins are built around the fiducial without its tides ($\Lambda_1 = \Lambda_2 = 0$, `gwsl.rungs.without_tides`). The
tides end the waveform earlier the larger they are, so a fiducial with large tides can end below the frequencies at
which points of the posterior with smaller tides still have signal. At the last edges of its band the ratio of the two
waveforms is then enormous ($10^9$ and more), and the binned likelihood of those points is far below the exact one: in
simulated signals, by hundreds of nats or more at the true parameters, so that the sampler never went there, and the
P-P test of the chirp mass, mass ratio and spins failed (90% intervals held the truth about 80% of the time). Without
tides the fiducial reaches the highest frequency for its masses, the binned likelihood follows the exact one along the
whole posterior (to a few tenths of a nat), and the P-P test passes. Reweighting the samples to the exact likelihood
does not show a problem of this kind, as it only weighs again the points the sampler visited.

## Checks

At the fiducial itself the ratio is constant, and the binned likelihood equals the exact one to rounding, and close to
it the two agree to a few hundredths of a nat (`tests/test_relbin.py`). For GW150914, we compare the two at 1000 draws
from the posterior of the first rung (seed 1), with two fiducials: the loudest template of the search, which is the
fiducial the analysis starts from, and the sample of the first rung with the largest likelihood, which is close to the
best a refit of the fiducial can do.

| Fiducial | Binned minus exact $\ln \mathcal{L}$: mean | standard deviation | largest |
|---|---|---|---|
| loudest template of the search | $-0.104$ | 0.055 | 0.47 |
| largest likelihood of the first rung | $-0.022$ | 0.046 | 0.41 |

Both are well below the statistical uncertainty of the evidence, and the refitted fiducial removes most of the offset.
On a single CPU, the binned likelihood of 1000 points takes 15 ms against 150 ms for the exact one.
