"""Rapid parameter estimation for gravitational-wave signals."""

import jax

# Every array is double precision unless a rung asks for single precision explicitly.
jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0"
