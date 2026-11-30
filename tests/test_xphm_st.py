import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from gwsl.prior import lal_frame_spins
from gwsl.xphm_st import polarisations, settings

LAL = json.loads((Path(__file__).parent / "data" / "xphm_st_lal.json").read_text())


def test_the_spins_in_lal_frame_are_those_of_lal():
    for p in LAL["spins"]:
        iota, chi_1, chi_2 = lal_frame_spins({k: jnp.asarray(v) for k, v in p.items() if k[0] != "c" and k != "iota"},
                                             20.0)
        assert abs(float(iota) - p["iota"]) < 1e-10
        assert np.allclose(chi_1, p["chi_1"], atol=1e-10) and np.allclose(chi_2, p["chi_2"], atol=1e-10)


def test_the_waveform_is_that_of_lal_with_the_lvk_arguments():
    w = LAL["waveform"]
    f = jnp.asarray(w["f"])
    static = settings(20.0, 20.0, 0.125, 1024.0, 0.99 * (w["m1"] + w["m2"]), 0.99 * w["m1"] * w["m2"] / (w["m1"] + w["m2"]) ** 2)
    h_plus, h_cross = polarisations(w["m1"], w["m2"], jnp.asarray(w["chi_1"]), jnp.asarray(w["chi_2"]), 1.0, w["iota"],
                                    w["phase"], f, 20.0, 20.0, 0.125, **static)
    for ours, theirs in ((h_plus, w["h_plus"]), (h_cross, w["h_cross"])):
        theirs = np.array([complex(*z) for z in theirs])
        assert np.max(np.abs(np.asarray(ours) - theirs)) < 1e-4 * np.max(np.abs(theirs))
