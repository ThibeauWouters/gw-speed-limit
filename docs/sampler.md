# The sampler

With the likelihood (see [The likelihood](likelihood.md)) and the prior (see [The prior](prior.md)) in place, the
last piece of the first rung is the algorithm that explores them. Throughout the code we use nested sampling
([Skilling 2006](https://doi.org/10.1214/06-BA127)), which gives the posterior and the evidence in the same run. What
changes along the ladder is how the new points are drawn at every iteration, and with which settings. The first rung
uses the nested slice sampler of BlackJAX ([Yallup, Kroupa & Handley 2026](https://arxiv.org/abs/2601.23252); see,
e.g., [Prathaban et al. 2025](https://arxiv.org/abs/2509.04336) and [Yallup et al. 2025](https://arxiv.org/abs/2509.24949)
for its use in gravitational-wave inference) as a simple and well-tested starting point, and later rungs replace this
step with faster alternatives, each of which is checked against it. This page describes the version used in the first
rung, which is implemented in `gwsl.sampler`.

## Nested sampling

The algorithm is as follows:

1. Draw $n_\mathrm{live}$ points from the prior. These are the *live points*.
2. At every iteration, delete the $n_\mathrm{delete}$ live points with the lowest likelihood, and record them as
   *dead points*, together with the likelihood $\mathcal{L}^*$ of the last of them.
3. Replace each deleted point with a new point drawn from the prior, subject to $\mathcal{L} > \mathcal{L}^*$.
4. Stop once the evidence that could still be held by the live points is a small fraction of the evidence accumulated
   from the dead points.

At every iteration the prior volume enclosed by the live points shrinks by a known factor on average, which means that
each dead point can be assigned the volume of prior it represents. The evidence is then the sum of the likelihood of the
dead points weighted by these volumes, and the posterior is the set of dead points with weights proportional to their
likelihood times their volume. Since the volumes are only known statistically, we draw them 200 times, which gives the
uncertainty on the evidence.

The difficult step is the third one, i.e. drawing a new point from the prior above a likelihood threshold. In the
nested slice sampler this is done by hit-and-run slice sampling, starting from one of the surviving live points: we
choose a direction (from the covariance of the live points), find the interval along it in which
$\mathcal{L} > \mathcal{L}^*$ by stepping out and shrinking, and move to a random point in it. This is repeated
$n_\mathrm{inner}$ times, such that the new point has forgotten where it started. Importantly, all of the
$n_\mathrm{delete}$ replacements in an iteration are carried out in parallel, which is what makes the algorithm
efficient on a GPU.

## Running the sampler

```python
from gwsl.sampler import nested_sampling

result = nested_sampling(log_likelihood, prior, n_live=2000, n_delete=200, n_inner_per_dim=10, seed=1)
result.log_evidence, result.log_evidence_error    # ln Z (the log Bayes factor against noise) and its error
result.samples["M_c"], result.weights             # the dead points and their posterior weights
result.time_sampling, result.time_compile         # wall-clock times [s]
```

The settings of the first rung are 2000 live points, 200 deleted per iteration, and 10 slice steps per dimension for
each new point (100 for the ten sampled coordinates). The run stops once the evidence in the live points is below
$e^{-3}$ of the evidence in the dead points. Two coordinates are periodic (the azimuth of the sky position and the
polarisation angle), and a slice that leaves their range wraps around rather than stopping.

The time of a run is reported in two parts: the time to compile the sampler, which is measured by running and
discarding one iteration before the clock starts, and the time spent sampling. Loading the data and building the
likelihood happen before either of these.

## Checks

The test in `tests/test_sampler.py` runs the sampler on a problem with a known answer: a normalised Gaussian
likelihood in one coordinate, with a uniform prior in ten, for which $\ln Z = 0$. With 200 live points, it gives
$\ln Z = 0.03 \pm 0.11$, and the mean and standard deviation of the posterior to within a few per cent of the true
values.
