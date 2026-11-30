import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gwsl.prior import lal_frame_spins
from gwsl.xphm_st import mode_pieces, polarisations, settings

LAL = json.loads((Path(__file__).parent / "data" / "xphm_st_lal.json").read_text())


def test_the_spins_in_lal_frame_are_those_of_lal():
    for p in LAL["spins"]:
        iota, chi_1, chi_2 = lal_frame_spins({k: jnp.asarray(v) for k, v in p.items() if k[0] != "c" and k != "iota"},
                                             20.0)
        assert abs(float(iota) - p["iota"]) < 1e-10
        assert np.allclose(chi_1, p["chi_1"], atol=1e-10) and np.allclose(chi_2, p["chi_2"], atol=1e-10)


def ours(w, **kwargs):
    static = settings(20.0, 20.0, 0.125, 1024.0, 0.99 * (w["m1"] + w["m2"]), 0.99 * w["m1"] * w["m2"] / (w["m1"] + w["m2"]) ** 2)
    return (w["m1"], w["m2"], jnp.asarray(w["chi_1"]), jnp.asarray(w["chi_2"]), 1.0, w["iota"], w["phase"],
            jnp.asarray(w["f"]), 20.0, 20.0, 0.125), {**static, **kwargs}


def assert_is_lal(w, h_plus, h_cross):
    for h, theirs in ((h_plus, w["h_plus"]), (h_cross, w["h_cross"])):
        theirs = np.array([complex(*z) for z in theirs])
        assert np.max(np.abs(np.asarray(h) - theirs)) < 1e-4 * np.max(np.abs(theirs))


def test_the_waveform_is_that_of_lal_with_the_lvk_arguments():
    args, kwargs = ours(LAL["waveform"])
    assert_is_lal(LAL["waveform"], *polarisations(*args, **kwargs))


def test_heavy_binaries_are_those_of_lal_including_its_fallback_to_the_msa_angles():
    heavy = LAL["heavy"]
    static = settings(20.0, 20.0, 0.125, 1024.0, 0.99 * min(w["m1"] + w["m2"] for w in heavy),
                      0.99 * min(w["m1"] * w["m2"] / (w["m1"] + w["m2"]) ** 2 for w in heavy))
    pieces = jax.jit(lambda *a: mode_pieces(*a, **static, return_fallback=True))
    for w in heavy:
        h, t_plus, t_cross, ok, fallback = pieces(*ours(w)[0])
        assert bool(ok) and bool(fallback) == w["fallback"]
        assert_is_lal(w, jnp.sum(h * t_plus, axis=0), jnp.sum(h * t_cross, axis=0))
