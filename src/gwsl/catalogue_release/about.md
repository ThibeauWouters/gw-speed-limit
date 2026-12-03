Our IMRPhenomXPHM-SpinTaylor posteriors for the 273 binary black holes of
[speed-limits/lvk-catalogue](https://huggingface.co/datasets/speed-limits/lvk-catalogue), from the twelfth rung (the
compiled sampler on one NVIDIA RTX 4500 Ada). Every event has five seeds at the default settings, `seed1` to `seed5`; the catalogue's decisions use `seed1` and `seed2`, and `seed3` to `seed5` were added afterwards to show the scatter between seeds. The 16 events whose seeds
disagreed were rerun with wider settings, in `seed1-escalated` and `seed2-escalated`. The 42 heaviest events were
also rerun at seed 1 with the high-precision end of the SpinTaylor inspiral, in `seed1-high-precision`. Every run is reweighted to the
exact likelihood (`exact.npz`). Each card compares the runs of an event with the LVK posterior, reweighted to our prior.
