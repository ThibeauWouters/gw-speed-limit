# Vendored: IMRPhenomNSBH from ripple

`IMRPhenomNSBH.py` is a verbatim copy of `src/ripplegw/waveforms/cbc/IMRPhenom_NRTidal/IMRPhenomNSBH.py` of ripple
(https://github.com/GW-JAX-Team/ripple) at release 0.5.1 (commit 3a61e76). It is vendored rather than installed because
the releases of ripple that have it (0.5.0 and later) need Python 3.12, while gwsl runs on 3.11 with ripple 0.4.1, whose
modules it imports.

The file is adapted from LALSuite and is distributed by ripple under GPL-2.0-or-later (`LICENSE`; `LICENSE-MIT` for the
parts of ripple that are not derived from LALSuite). The compiled form, `kernels/waveforms/nsbh.h`, follows it.

It is used through `gwsl.waveforms.phenom_nsbh`. Remove this folder once gwsl moves to ripple 0.5.
