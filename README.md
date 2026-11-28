# gw-speed-limit

Rapid parameter estimation for gravitational-wave signals, on both CPUs and GPUs. The code uses classical Bayesian
inference, i.e. an explicit likelihood and prior explored with nested sampling, and makes it fast through a series of
optimisations: relative binning of the likelihood, reduced precision, a choice of sampling coordinates, tuned sampler
settings, and dedicated CPU and CUDA kernels. The data for each event (strain, PSDs and the LVK analysis settings) come
from the [`speed-limits/lvk-catalogue`](https://huggingface.co/datasets/speed-limits/lvk-catalogue) dataset.
