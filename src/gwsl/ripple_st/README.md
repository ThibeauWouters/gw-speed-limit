# Vendored: IMRPhenomXPHM-SpinTaylor from ripple-phenom

This folder is a copy of the modules of ripple-phenom (https://github.com/ThibeauWouters/ripple-phenom, a fork of
https://github.com/GW-JAX-Team/ripple, MIT licence, see `LICENSE`) that `IMRPhenomXPHM_SpinTaylor.py` imports, at
commit 8645ea7 of the branch `spintaylor_xpnr`, taken from `src/ripplegw/`. It is vendored rather than installed
because ripple-phenom needs Python 3.12 and installs as `ripplegw`, the name of the ripple release from which the
other waveforms of gwsl come.

The only changes are mechanical, applied to every file:

- `ripplegw` is renamed to `gwsl.ripple_st`;
- the Python 3.12 type aliases `type X = ...` are written as plain assignments `X = ...`;
- the `__init__.py` files of the packages are empty (upstream, `ripplegw/__init__.py` imports and registers every
  waveform).

The waveform is used through `gwsl.xphm_st`, which adds what the LVK analyses set differently from the defaults.
