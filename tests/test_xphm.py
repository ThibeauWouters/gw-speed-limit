import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from gwsl.xphm import polarisations

LAL = json.loads((Path(__file__).parent / "data" / "xphm_lal.json").read_text())


@pytest.mark.parametrize("w", LAL["waveforms"], ids=[w["case"] for w in LAL["waveforms"]])
def test_the_waveform_is_that_of_lal_with_its_defaults(w):
    ours = polarisations(w["m1"], w["m2"], jnp.asarray(w["chi_1"]), jnp.asarray(w["chi_2"]), 1.0, w["iota"], w["phase"],
                         jnp.asarray(w["f"]), 20.0)
    for h, theirs in zip(ours, (w["h_plus"], w["h_cross"]), strict=True):
        theirs = np.array([complex(*z) for z in theirs])
        assert np.max(np.abs(np.asarray(h) - theirs)) < 1e-5 * np.max(np.abs(theirs))
