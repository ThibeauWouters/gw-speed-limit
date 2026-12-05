# gw-speed-limit

Rapid parameter estimation for gravitational-wave signals, on both CPUs and GPUs. The code uses classical Bayesian
inference, i.e. an explicit likelihood and prior explored with nested sampling, and makes it fast through a series of
optimisations: relative binning of the likelihood, reduced precision, a choice of sampling coordinates, tuned sampler
settings, and dedicated CPU and CUDA kernels. The data for each event (strain, PSDs and the LVK analysis settings) come
from the [`speed-limits/lvk-catalogue`](https://huggingface.co/datasets/speed-limits/lvk-catalogue) dataset.

## Installation

```bash
pip install .            # or: uv sync
```

builds the compiled kernels of `gwsl.kernels` with CMake (through scikit-build-core) and installs them next to the
Python modules: the library of the CPU always, and that of the GPU when `nvcc` is found. The build needs `g++` with
OpenMP, and for the GPU the `nvcc` of the CUDA runtime that JAX uses (`CUDACXX=/path/to/nvcc` chooses it). The
options:

- `GWSL_CUDA=AUTO` (the default), `ON` (fail without `nvcc`) or `OFF`;
- `GWSL_NATIVE=ON` (the default) compiles the CPU library for the CPU of the machine that builds it
  (`-march=native`); `OFF` makes a library that runs on any CPU of its architecture, which may be slower;
- `CUDAARCHS="80;90"` (or `-C cmake.define.CMAKE_CUDA_ARCHITECTURES=...`): the GPU architectures, by default those
  of the GPUs of the machine that builds, else `89;80;90`.

`pip install -v .` shows what was built. An editable install (`pip install -e .`, `uv sync`) does not rebuild the
kernels when their source changes: install again, or build them into a folder with `scripts/build_kernels.sh <folder>`
and set `GWSL_KERNEL_DIR=<folder>`.

To run the ladder and the catalogue on other hardware and add the results to our datasets, see
[Running on other hardware](docs/collaborators.md).

## Acknowledgements

This code would not exist without the very solid libraries that the gravitational-wave community has built over many
years, which provided both the inspiration for this work and the reference implementations we check against. In
particular, we build on [LALSuite](https://git.ligo.org/lscsoft/lalsuite), [bilby](https://github.com/bilby-dev/bilby),
[jim](https://github.com/kazewong/jim), [ripple](https://github.com/tedwards2412/ripple),
[gwpy](https://github.com/gwpy/gwpy) and [BlackJAX](https://github.com/blackjax-devs/blackjax), as well as the data
released by the LVK through [GWOSC](https://gwosc.org) and Zenodo. Where we have reimplemented parts of these
libraries, it is because this was the only way to achieve the performance we were aiming for, i.e. to have every step
of the analysis compiled and run together on the same device, rather than because of any shortcoming in the original
implementations.

We believe strongly in the value of software that is reviewed, tested and maintained by a community. We think this
matters even more now that a significant amount of new code is written with the help of AI. This library is well
tested (we hope), but experimental, aimed at high performance and a demonstration that this type of analysis speed is
possible. Our general goal is that gwsl gets smaller over time: as we find ways to keep its performance, we would love
to move its core pieces back into the core community packages (the compiled waveforms into ripple, for example) and
keep here only what is specific to this work and the pipelines we developed.

### Citing

If you use gwsl, please also cite the work it builds on:

- **bilby**: G. Ashton et al., *BILBY: A user-friendly Bayesian inference library for gravitational-wave astronomy*,
  ApJS 241, 27 (2019), [arXiv:1811.02042](https://arxiv.org/abs/1811.02042).
- **ripple**: T. D. P. Edwards et al., *Differentiable and hardware-accelerated waveforms for gravitational wave data
  analysis*, Phys. Rev. D 110, 064028 (2024), [arXiv:2302.05329](https://arxiv.org/abs/2302.05329) (a second paper on
  ripple is in preparation, and will be added here).
- **jim**: K. W. K. Wong, M. Isi and T. D. P. Edwards, *Fast gravitational-wave parameter estimation without
  compromises*, ApJ 958, 129 (2023), [arXiv:2302.05333](https://arxiv.org/abs/2302.05333).
- **LALSuite**: LIGO Scientific, Virgo and KAGRA Collaborations, *LVK Algorithm Library - LALSuite*, free software
  (GPL) (2018), [doi:10.7935/GT1W-FZ16](https://doi.org/10.7935/GT1W-FZ16).
- **BlackJAX**: A. Cabezas et al., *BlackJAX: Composable Bayesian inference in JAX* (2024),
  [arXiv:2402.10797](https://arxiv.org/abs/2402.10797).
- **GWOSC**: M. Vallisneri et al., *The LIGO Open Science Center*, J. Phys. Conf. Ser. 610, 012021 (2015),
  [arXiv:1410.4839](https://arxiv.org/abs/1410.4839); and LIGO Scientific, Virgo and KAGRA Collaborations, *Open data
  from the third observing run of LIGO, Virgo, KAGRA and GEO*, ApJS 267, 29 (2023),
  [arXiv:2302.03676](https://arxiv.org/abs/2302.03676).

The analyses of each event should also cite the LVK catalogue papers that released its data and posterior samples.
