# Running on other hardware

This page is for collaborators who run the ladder and the catalogue on their own GPUs (an A100, an H100, ...) and add
the results to our datasets on Hugging Face, so that every device is measured in the same way. It is written for one
round of runs from a fixed version of the code, the tag `collaborators-2026-12.1`, and will be replaced once the code
is released more generally.

The tag `collaborators-2026-12.1` replaces `collaborators-2026-12`, under which the catalogue ran at rung 7 rather than
rung 12 and stopped on the settings of the sampler. Runs of the ladder made from the first tag are fine and need not
be repeated; for the catalogue, update the clone (`git fetch --tags && git checkout collaborators-2026-12.1`) and
reinstall as below.

In short:

1. install the code from the tag, which compiles the kernels for your GPU;
2. make a Hugging Face token that can read the data and write the results;
3. run the ladder and publish it;
4. run the catalogue and publish it.

Please do not change any settings: the runs are only comparable with ours if they use the defaults of each command.

## 1. Installing

You need Linux, an NVIDIA GPU with a driver for CUDA 12, Python 3.11, `g++` with OpenMP, and a complete CUDA 12
toolkit, i.e. `nvcc` together with its headers (on a cluster usually `module load cuda/12.x`; the `nvcc` of a conda
environment only works while that environment is active). The repository is private for now, so you also need access
to it on GitHub.

Install from a clone of the tag, in editable mode, so that every run records the commit of the code it was made with:

```bash
git clone --branch collaborators-2026-12.1 https://github.com/speed-limits/gw-speed-limit.git
cd gw-speed-limit
python3.11 -m venv .venv && source .venv/bin/activate
export CUDACXX=$CUDA_HOME/bin/nvcc           # the nvcc of the CUDA 12 toolkit
pip install -v -e ".[cuda,cards]" -C cmake.define.GWSL_CUDA=ON
```

This builds the kernels of `gwsl.kernels` with CMake, for the CPU and for the GPUs of the machine, and installs JAX
with its CUDA 12 runtime. `GWSL_CUDA=ON` makes the install fail if `nvcc` cannot compile, rather than quietly building
the CPU kernel only. The architectures are those of the GPUs that `nvidia-smi` sees; if you build on a machine without
the GPU (e.g. a login node), set them with `export CUDAARCHS=80` for an A100 or `90` for an H100. The other options are
listed in the [README](https://github.com/speed-limits/gw-speed-limit#installation). The build takes a few minutes.
To check that both kernels were built, and that JAX sees the GPU (run this on the GPU node):

```bash
python -c "import jax; from gwsl import kernels; print(jax.devices(), kernels.available('cpu'), kernels.available('CUDA'))"
```

This should print a `CudaDevice` and `True True`.

## 2. The Hugging Face token

The data of each event come from the private dataset
[`speed-limits/lvk-catalogue`](https://huggingface.co/datasets/speed-limits/lvk-catalogue), and the results go to
[`speed-limits/gw-speed-limit-ladder`](https://huggingface.co/datasets/speed-limits/gw-speed-limit-ladder) and
[`speed-limits/catalogue`](https://huggingface.co/datasets/speed-limits/catalogue). Once you have been given access to
the three:

1. on Hugging Face, go to *Settings → Access Tokens → Create new token* and choose *Fine-grained*;
2. under *Repositories permissions*, add the three datasets above, with *Read access to contents* for all three and
   *Write access to contents* for the ladder and the catalogue;
3. on the machine that runs the code, log in with it:

```bash
hf auth login            # paste the token; it is saved in ~/.cache/huggingface
```

On a cluster, set `HF_HOME` to a folder on a file system with space (the data and the cache take a few GB) before
logging in, and keep it set for the runs. Never put the token in a script or a file you share.

A quick check of the data and of the whole installation, which takes about a minute on a GPU:

```bash
gwsl run GW150914 --rung 12 --out smoke
```

It prints ln Z (about 261) and saves the run under `smoke/GW150914_095045/IMRPhenomD/rung12/<hardware>/seed1`. The
`<hardware>` folder is the label of your GPU (e.g. `nvidia-a100-sxm4-80gb`), which is how your results are told apart
from ours.

## 3. The ladder

`gwsl ladder` runs every rung of every waveform model in order (see [the ladder](ladder.md#running-the-whole-ladder)).
One seed per rung is enough:

```bash
gwsl ladder --dry-run --seeds 1                  # the runs, with their time on our RTX 4500 Ada
gwsl ladder --out ladder --seeds 1
gwsl publish ladder --repo-id speed-limits/gw-speed-limit-ladder
```

The whole set takes about 16 hours on our RTX 4500 Ada with one seed, nearly all of it in rungs 1 to 7 of
IMRPhenomXPHM. A run already in `ladder/` is skipped, so the ladder can be stopped and started again (e.g. in jobs of
a few hours on a cluster), or split by waveform and rung:

```bash
gwsl ladder --out ladder --seeds 1 --waveform IMRPhenomD IMRPhenomD_NRTidalv2
gwsl ladder --out ladder --seeds 1 --waveform IMRPhenomXPHM --rungs 8 9 10 11 12
gwsl ladder --out ladder --seeds 1 --waveform IMRPhenomXPHM --rungs 1 2 3 4 5 6 7   # the slow part
```

`gwsl publish` can be run as often as you like: it only adds the runs that are new, remakes the cards of their setups
and commits them together, and if someone else publishes at the same time it fails rather than overwriting their runs,
so running it again is enough. It needs the extra `cards` installed above.

## 4. The catalogue

The catalogue is IMRPhenomXPHM-SpinTaylor at rung 12 on every binary black hole of the dataset (273 events), with the
settings of our catalogue. One seed is enough for the comparison across hardware:

```bash
gwsl catalogue run --preset default --waveform IMRPhenomXPHM-SpinTaylor --seed 1 --out cat/seed1
gwsl reweight cat/seed1
gwsl catalogue publish cat --repo-id speed-limits/catalogue --jobs 8
```

- `catalogue run` takes about 1.7 hours on our RTX 4500 Ada. It is resumable in the same way as the ladder.
- `reweight` computes the exact likelihood of each posterior and runs on the CPU (`--jobs` is not needed; it uses the
  threads of the machine). Only reweighted runs are published.
- `catalogue publish` adds your runs to `runs.csv` and compares each with our run of the same event and seed in
  `hardware.csv` (ln Z, the speed-up and the largest Jensen-Shannon divergence between the two posteriors). The cards
  of the catalogue show our reference runs only, so your runs do not change them. `--out <folder>` builds the new
  files without committing anything, to look at them first.

The rest of the workflow (the second seed, the escalation of the events whose seeds disagree, the comparison with the
LVK) is described in [the catalogue](catalogue.md) and is optional here.

## What not to change

- **No options beyond those above**: in particular `--window-power`, `--n-live`, `--n-delete` and `--epsilon`, and
  the environment variable `GWSL_WINDOW_POWER`. The ladder and the catalogue each have their own power of the window
  ([why](ladder.md#the-power-of-the-window)), and the defaults are the published ones.
- **No changes to the code.** Each run records the commit it was made with, with `-dirty` if the checkout has changes,
  and runs from changed code should not be published. If something does not work, tell us rather than fixing it
  locally.
- **One process per GPU.** The times are part of the results, so nothing else should run on the GPU at the same time.
  On a CPU, the label includes the number of threads available to the process (e.g. `-16t`).

## If something goes wrong

- *401 or 403 from Hugging Face*: the token does not have access to one of the datasets (step 2), or you are not
  logged in on this machine.
- *The install stops at "GWSL_CUDA is ON but no CUDA compiler was found"*: `CUDACXX` does not point to
  the `nvcc` of a complete CUDA 12 toolkit (step 1).
- *Out of memory on the GPU*: another process is using it.
- *`gwsl publish` fails with a conflict*: someone published at the same time; run it again.
