# gw-speed-limit

Rapid parameter estimation for gravitational-wave signals, on both CPUs and GPUs. The code uses classical Bayesian
inference, i.e. an explicit likelihood and prior explored with nested sampling, and makes it fast through a series of
optimisations: relative binning of the likelihood, reduced precision, a choice of sampling coordinates, tuned sampler
settings, and dedicated CPU and CUDA kernels. The data for each event (strain, PSDs and the LVK analysis settings) come
from the [`speed-limits/lvk-catalogue`](https://huggingface.co/datasets/speed-limits/lvk-catalogue) dataset.

## Acknowledgements

This code would not exist without the very solid libraries that the gravitational-wave community has built over many
years, which provided both the inspiration for this work and the reference implementations we check against. In
particular, we build on [LALSuite](https://git.ligo.org/lscsoft/lalsuite), [bilby](https://github.com/bilby-dev/bilby),
[jim](https://github.com/kazewong/jim), [ripple](https://github.com/tedwards2412/ripple),
[gwpy](https://github.com/gwpy/gwpy) and [BlackJAX](https://github.com/blackjax-devs/blackjax), as well as the data
released by the LVK through [GWOSC](https://gwosc.org) and Zenodo. Where we have reimplemented parts of these
libraries, it is because this was the only way to achieve the performance we were aiming for, i.e. to have every step
of the analysis compiled and run together on the same device, rather than because of any shortcoming in the original
implementations. We hope that the community continues to build high-quality, open tools such as these, since they are
ultimately what makes work like this possible.
