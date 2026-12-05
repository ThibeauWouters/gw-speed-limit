# Vendored: IMRPhenomXPHM-SpinTaylor from ripple-phenom

This folder is a copy of the modules of ripple-phenom (https://github.com/ThibeauWouters/ripple-phenom, a fork of
https://github.com/GW-JAX-Team/ripple, MIT licence, see `LICENSE`) that `IMRPhenomXPHM_SpinTaylor.py` imports, at
commit 8645ea7 of the branch `spintaylor_xpnr`, taken from `src/ripplegw/`. It is vendored rather than installed
because ripple-phenom needs Python 3.12 and installs as `ripplegw`, the name of the ripple release from which the
other waveforms of gwsl come.

The mechanical changes, applied to every file, are:

- `ripplegw` is renamed to `gwsl.ripple_st`;
- the Python 3.12 type aliases `type X = ...` are written as plain assignments `X = ...`;
- the `__init__.py` files of the packages are empty (upstream, `ripplegw/__init__.py` imports and registers every
  waveform).

There are also two corrections, which make the integration of the spins follow LAL's where ripple-phenom's returned
NaN. Both are in `waveforms/cbc/IMRPhenomX/` and marked `[gwsl]` in the code:

- `SpinTaylor_PN.py`: when a stage of a Runge-Kutta step has a non-positive orbital frequency, LAL's derivative
  function returns an error, the step fails and LAL's integrator retries it from the same state with a tenth of the
  step, at most six times in a row. ripple-phenom evaluated the stage (NaN from the logarithm of v) and so ended the
  integration after one step. The step now fails and is retried as in LAL.
- `SpinTaylor_angles.py`: when the forward integration has a single coarse sample (`f_ref` near the merger), LAL's
  stitching copies no coarse sample and the nodes of the angles are the fine integration alone. ripple-phenom also
  kept its explicit first node, which repeats the first fine sample and gives a spline interval of zero width (NaN).
  The first node is now kept only when a coarse sample is copied. The same file records where LAL's own construction
  of the angles fails (fewer than four nodes of the PN integration or of the grid of gamma, `lal_fail`), as distinct
  from a static buffer being too small, so that `gwsl.xphm_st` can fall back to the MSA angles there as LAL does.

The waveform is used through `gwsl.xphm_st`, which adds what the LVK analyses set differently from the defaults.
