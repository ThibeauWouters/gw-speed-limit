# Rung 10: a sampler with fewer, larger moves

The sampler of the fifth rung moves each new point through 112 differential-evolution steps, each a single proposal
and a call of the likelihood for all walkers. The tenth rung replaces it with a nested sampler whose moves are larger
and propose several candidates at once (`gwsl.latent`), such that a call of the likelihood evaluates eight
candidates of each walker and a new point needs about twenty calls. Everything else is that of the ninth rung.

## The moves

A new point starts at a random survivor and moves through a fixed schedule: a mirror move, then four blocks of an
independence move and four latent slice moves. The survivors are split into two halves at random in each iteration,
and a walker that starts in one half uses what is fitted to the other, so that its proposals do not depend on its own
position.

- The independence move draws its candidates uniformly from ellipsoids fitted to the survivors, one for each of four
  modes found by k-means in the inclination (in which the posterior of a signal seen by two detectors often has a
  face-on and a face-off mode), with a radius of $\sqrt{d + 2}$ standard deviations. A candidate above the
  likelihood constraint is taken with the Metropolis probability of that proposal, $\min(1, n / n')$, where $n$ and
  $n'$ are the numbers of ellipsoids that hold the walker and the candidate, in turn over the candidates.
- The latent slice move (generalised latent slice sampling) places a ball of random size, $2 \sqrt{\chi^2_{d+2}}$
  standard deviations of the survivors, such that the walker is at a uniform place in it, and shrinks it towards the
  walker. The eight candidates are the first eight points of the shrinkage, each as if all before it had been rejected,
  and the walker takes the first above the constraint.
- The mirror move proposes the image of the walker across a plane of the detector network
  (`gwsl.coordinates.mirror_planes`): the image of its sky direction and polarisation, with the inclination reflected,
  which the network can hardly tell from the walker. It moves between the modes of the sky, which the other moves do
  not cross. With a fixed sky, as for GW170817, there is no mirror move.

The stages before the last run with 1024 live points and 512 replaced in each iteration, and the last with 2048 and
1024.

## Check

On a correlated Gaussian in six dimensions with two modes of equal weight, the sampler recovers the evidence and the
weight of each mode, in a third of the iterations of the sampler of the fifth rung, and over 16 seeds its $\ln Z$ is
unbiased (a mean of $+0.05 \pm 0.04$ in single precision, with a scatter of 0.14 that matches the quoted error). On
GW150914, three seeds on 8 threads of an Intel Core i9-14900K give $\ln Z$ of 261.19, 261.50 and 261.25, in 39–42 s. A
stage needs fewer iterations than with the sampler of the fifth rung (45 rather than 107) but evaluates more points in
each, and the analysis is not faster: the gain comes with the next rung.

```bash
gwsl run GW150914 --rung 10 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 10 --seeds 1 2 3 --out results
```
