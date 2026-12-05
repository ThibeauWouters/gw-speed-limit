# The catalogue

`gwsl catalogue` analyses every event of a class in the dataset (by default the binary black holes) in one process,
compiling each function once for each group of events with the same shapes (`gwsl.catalogue`). The catalogue of
IMRPhenomXPHM-SpinTaylor at rung 12 is made in four steps, each a command (`gwsl.workflow`).

## 1. Two seeds at the default settings

```bash
gwsl catalogue run --preset default --waveform IMRPhenomXPHM-SpinTaylor --seed 1 --out cat/seed1
gwsl catalogue run --preset default --waveform IMRPhenomXPHM-SpinTaylor --seed 2 --out cat/seed2
gwsl reweight cat/seed1 && gwsl reweight cat/seed2                       # the exact likelihood, on the CPU
gwsl catalogue compare cat/seed1 --jobs 8 && gwsl catalogue compare cat/seed2 --jobs 8
```

The presets (`gwsl.catalogue.PRESETS`) are

| | default | escalated |
|---|---|---|
| live points, replaced per iteration | 4096, 1024 | 8192, 2048 |
| blocks of moves per iteration | 2 x (I + 11 G) | 2 x (I + 23 G) |
| candidates per move | 8 | 12 |
| modes (k-means, 4) in | phi_jl, cos_theta_jn | phi_jl, cos_theta_jn, zenith, azimuth |
| phase tolerance of the bins | 0.05 | 0.05 |
| pilot stages | none | none |
| chirp-mass prior | the LVK's range where the event has an LVK prior, the search's otherwise | the same |

`gwsl catalogue run` is also `gwsl catalogue` without an action, and its options override those of a preset. The
PSD is multiplied by the power of the window where the LVK analysis of the event had the factor (`--window-power
lvk`, the default of `gwsl catalogue run`; see [the ladder](ladder.md#the-power-of-the-window)).

`gwsl catalogue compare` compares each run with the LVK posterior of its event, both on the prior of our run
(`gwsl.compare`): the largest Jensen-Shannon divergence over M_c, q, chi_eff, chi_p, d_L, theta_jn, ra and dec, before
and after the reweighting to the exact likelihood, the ESS fraction of that reweighting, and ln Z under the exact
likelihood taken to the LVK prior, against the LVK's ln BF (`dlnz`).

## 2. Escalation

```bash
gwsl catalogue escalate cat                                              # -> cat/escalate.txt
gwsl catalogue run --preset escalated --waveform IMRPhenomXPHM-SpinTaylor --seed 1 --events $(cat cat/escalate.txt) \
    --out cat/escalated/seed1                                            # and seed 2; then reweight and compare both
```

The seeds of an event disagree when the largest JSD between their posteriors under the exact likelihood is above 30
millibits, or their ln Z under the exact likelihood differ by more than 0.5. Those events run again at the escalated
preset, both seeds.

## 3. The chosen run and the flags

```bash
gwsl catalogue summarise cat         # -> summary_rows.json, escalate.txt, escalation_rows.json, decisions.json, summary.md
```

The run of an event is seed 1 at the default settings, or seed 1 at the escalated settings if the event was escalated,
unless the escalated run's ESS fraction is below 0.9 while the default's is not. A run is flagged for a largest JSD
against the LVK (after the reweighting) above 50 millibits (`jsd>50mbit`), an ESS fraction below 0.9 (`ess<0.9`), a
detector of the LVK analysis without usable data here (`detector_left_out`), or over 1% of its posterior in the outer
1% of its chirp-mass prior (`mc_rail`). `decisions.json` holds, for each event, the flags of each run and the chosen
run.

`summarise` reads the folders `seed1`, `seed2` and `escalated/{seed1,seed2}` of the root by default, or those given by
`--seed1`, `--seed2` and `--escalated` (several folders of escalated runs, each with `seed1` and `seed2`). The paths of
the runs in `catalogue.json` are relative to the folder the catalogue was run from (`--root`).

## 4. Publishing

```bash
gwsl catalogue publish cat --repo-id speed-limits/catalogue --jobs 8
```

This adds every run of the catalogue that is done and reweighted to the dataset, in the layout of the ladder's
datasets (`gwsl.cards`):

```
<event>/<waveform>/<rung>/<hardware>/seed<N>[-<variant>]/{result.json,samples.npz,exact.npz,card.npz}
<event>/<waveform>/<rung>/{card.pdf,card.png,README.md}
<event>/README.md
README.md, runs.csv, hardware.csv
```

The hardware is the label in each run's `result.json`. The variant is the first folder under the root of the catalogue:
none for `seed<N>`, `escalated` for `escalated/seed<N>` (or several batches under `escalated/`), and so on for any
other rerun, e.g. `high-precision/seed1`. `--root` is the folder the catalogue was run from, as for `summarise`.

- **The cards** show the runs of every kind of hardware, each kind with its own line style, against the LVK
  posterior; a publish remakes the card of every setup it adds a run to. The calibration panel names the chosen run
  with its hardware. With `"cards": "reference"` in `catalogue_release/release.json` (or `--reference-only`)
  they show the runs on the reference hardware (`rtx-4500-ada`) only, and a card is remade only when the publish has
  a run of its setup on that hardware.
- **`runs.csv`** has one row per run, on any hardware, with its largest JSD against the LVK and its flags
  (`jsd>50mbit`, `ess<0.9`, `detector_left_out`, `mc_rail`; `high_precision_differs` where a seed and its
  high-precision rerun disagree by more than the escalation's thresholds; `chosen`, the run the rule above picks).
  The rows of runs already in the dataset are kept.
- **`hardware.csv`** compares each run on other hardware with the run of the same seed and settings on the reference
  hardware (or with the chosen run where there is none): ln Z under the exact likelihood and its difference, the total
  time and the speed-up, and the largest JSD between the two posteriors. The README sums it up per hardware.

Only what is needed is downloaded: every `result.json` and `exact.npz` of the dataset, its tables, and the posteriors
of the runs on the cards being remade or being compared across hardware. A run's posterior is its `card.npz`
(`gwsl.posterior`: the rows of `samples.npz` that the exact reweighting keeps, in the physical parameters, about 0.5 MB
rather than about 20 MB), which each run gets when it is published, or its `samples.npz` where it has none
(`scripts/backfill_card_data.py` adds `card.npz` to the runs published before it existed). A card is the same from
either. They go to the cache of `huggingface_hub`, so a
second publish only downloads what changed. Everything is committed together on top of the revision that was
downloaded, so if someone else publishes in the meantime the commit fails, and running it again includes their runs.

`gwsl catalogue remake --repo-id speed-limits/catalogue` makes every card and README again from the dataset as it
is, without adding runs: after a change of the cards, or of which runs they show. It downloads every `result.json`,
`exact.npz` and `card.npz`, works out the `chosen` and `<variant>_differs` flags as a publish does, and stops if
`runs.csv` would then differ in any way from the dataset's, so that only the cards and READMEs change; `hardware.csv`
is left as it is. `--events` with `--out` remakes the setups of a few events into a folder, to check them first.

`--out <folder>` builds the new files there and commits nothing, to look at them first. The text of the README (the
title, the paragraph about the runs and the notes) and the likely causes of flags shown on the cards are those of our
catalogue (`gwsl/catalogue_release/`); `--title`, `--about`, `--notes` and `--causes` replace them for another catalogue.
