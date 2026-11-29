# gw-speed-limit

This code carries out Bayesian parameter estimation for gravitational-wave signals on CPUs and GPUs. The aim is to
understand how fast a classical analysis (a likelihood, a prior and a nested sampler, with no neural networks) can be
made whilst giving the same posteriors and evidences as the standard analyses. To do this, we start from an
unoptimised analysis of GW150914, and then add the optimisations one at a time. We refer to each step as a *rung*,
and the sequence of rungs for a given waveform model and event as a *ladder*.

The ladders are organised as follows: each rung adds a single optimisation to the rung before it, and is only accepted
once its posterior and evidence agree with the previous rung (and with an independent reference analysis). In other
words, the speed-up at every step can be attributed to one change, and the final rung inherits the checks of all the
earlier ones. The production setting of the code is the top of the ladder, i.e. every optimisation switched on, and
each earlier rung can be recovered by switching the later optimisations off.

The documentation follows the same order as the ladder. We first describe how the data for an event are obtained
(see [The data](data.md)), and then go through the first rung, the uncompressed likelihood for IMRPhenomD on GW150914,
in detail. Each later page then describes one optimisation, why it helps, and what we checked before accepting it.
