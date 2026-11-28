# gw-speed-limit

GPU parameter estimation for gravitational-wave signals, built up one optimisation at a time. We start from a plain,
correct analysis of GW150914 and add the optimisations one by one (relative binning, single precision, the sampling
coordinates, the nested sampler and its settings, and finally a CUDA kernel), checking at each step that the posterior
and the evidence are unchanged. The production setting is the final step, with every optimisation switched on.

The data for every event (strain, PSDs and the LVK analysis settings) come from the
[`speed-limits/lvk-catalogue`](https://huggingface.co/datasets/speed-limits/lvk-catalogue) dataset on Hugging Face,
which is built by [`lvk-catalogue`](https://github.com/speed-limits/lvk-catalogue).

## Installation

```bash
git clone https://github.com/speed-limits/gw-speed-limit && cd gw-speed-limit
uv sync
```
