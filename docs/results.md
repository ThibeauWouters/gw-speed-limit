# The results

Every run of the ladder is kept in the Hugging Face dataset
[`speed-limits/gw-speed-limit-ladder`](https://huggingface.co/datasets/speed-limits/gw-speed-limit-ladder), together
with a card for each setup that compares its runs. The dataset is a folder of results as written by `gwsl run` (see
[Rung 1](rung1.md)), with the event at the top, as in the dataset of the data, so that new waveforms can be developed on
the same events and compared with the existing ones:

```
GW150914_095045/
  README.md                         one line per setup
  IMRPhenomD/
    rung1/
      README.md                     shows the card
      card.pdf                      every run of the setup on one page (card.png is the same page)
      rtx-4500-ada/
        seed1/{result.json, samples.npz}
        seed2/...
      a100-sxm4-80gb/
        seed1/...
    rung2/...
```

We refer to an event, a waveform and a rung together as a *setup*. The runs of a setup differ only in their seed,
their hardware and possibly the version of the code, and they may well be made by different people at different times.

## The cards

The point of a card is to show every run of a setup together, rather than one summary per run, so that the scatter
between seeds and the differences between hardware can be seen at a glance. Each card is a single page, which holds
the following:

- what was run: the data and their revision, the segment, the band, the prior and the sampler settings, and a warning
  if the runs do not in fact share them;
- one line per run, with its hardware, seed, evidence, number of iterations, effective sample size, total time (the
  whole analysis, excluding compilation) and compilation time, and the versions of JAX and of the code;
- the posterior of every run, with one colour per run and one line style per kind of hardware;
- the whitened data, and the whitened signal of draws from the posterior of all the runs together;
- the evidence and total time of each run, grouped by hardware;
- the median and 90% interval of each parameter, and the largest Jensen-Shannon divergence between the one-dimensional
  marginals of any two runs.

Each rung is only accepted if it agrees with the rung before it, so from the second rung on the card also shows that
comparison. The reference is the previous rung of the same waveform on the same event, with all of its runs put
together, and it is drawn in grey under the runs. The card then gives the Jensen-Shannon divergence of all the runs
together against the reference for each parameter, the mean and scatter of the evidence of the reference as a band, and
its median total time on each kind of hardware, together with the speed-up of the rung on that hardware.

Since the likelihood is marginalised over the phase, the phase of each draw in the reconstruction is drawn from its
conditional posterior given the other parameters, which is a von Mises distribution with a concentration of
$|\langle d | h \rangle|$. Above the setups, each event has a README with one line per setup, and the dataset has one
with one line per setup and a table of every run, `runs.csv`, which the Hugging Face viewer shows.

## Adding runs

A card depends only on the runs in the folder of its setup (and on the data of the event), so it is always remade
from scratch rather than updated. To add runs, we run them into a local folder and publish that folder:

```bash
gwsl run GW150914 --seeds 4 5 --out results
gwsl publish results --repo-id speed-limits/gw-speed-limit-ladder
```

`gwsl publish` downloads the runs of the same setups that are already in the dataset, and those of their references, remakes the cards of those
setups from all of the runs, and commits the new runs and the cards together, so the local folder only ever needs to
hold the new runs. The commit is made on top of the revision that was downloaded, so if someone else publishes in the
meantime it fails rather than overwriting their card, and running it again includes their runs. The cards of a local
folder can also be made without publishing anything, with `gwsl cards results`.

The cards are made by the code itself rather than by a separate script, since they need the waveform of each run to
reconstruct the signal and they read the files that `gwsl.run.save` writes, so that both stay in step with the
analysis. Each card records the version and commit of the code that made it. The cards need a few packages that the
analysis does not, which are installed with `uv sync --extra cards`.
