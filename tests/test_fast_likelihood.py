"""The fast likelihood call of the GPU against the reference call, for every waveform, with and without calibration."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "gwsl"))
from test_calibrated import prior as calibration_prior
from test_kernels import BNS, NSBH, TRIGGER, P, arrival_times, bns_data, points, with_signal

from gwsl import kernels
from gwsl.kernels.aligned import FAST, PARAMETERS, TARGET

pytestmark = pytest.mark.skipif(jax.default_backend() != "gpu" or not kernels.available("CUDA"), reason="needs the CUDA kernel")


@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("waveform", list(kernels.WAVEFORMS))
def test_the_fast_call_is_the_reference_call(waveform, calibrated):
    about = {"IMRPhenomD": P, "IMRPhenomNSBH": NSBH}.get(waveform, BNS)
    fd, f_ref, relbin = (with_signal(), 20.0, {}) if about is P else (bns_data(about, waveform), 40.0, {"epsilon": 0.3, "df_max": 4.0})
    fiducial = {k: about[k] for k in ("M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2") if k in about}
    calibration = calibration_prior(0.05, mu=0.01) if calibrated else None
    like = kernels.binned_likelihood(fd, ["H1", "L1"], TRIGGER, f_ref, fiducial, arrival_times(about, fd), waveform=waveform,
                                     calibration=calibration, **relbin)
    assert like.fast is not None
    p = {"lambda_1": jnp.zeros(2000), "lambda_2": jnp.zeros(2000), **points(2000, about)}
    x = jnp.stack([p[k].astype(jnp.float32) for k in PARAMETERS], axis=1)
    out = jax.ShapeDtypeStruct((2000,), jnp.float32)

    def call(target, arrays, attributes):
        return [np.asarray(v) for v in jax.ffi.ffi_call(target, (out, out))(x, *arrays, **attributes, shift_max=np.float32(0.05))]

    (a, shift_a), (b, shift_b) = call(TARGET, like.arrays, like.attributes), call(FAST, *like.fast)
    assert np.all(np.isfinite(a))
    near = a > a.max() - 20
    assert near.sum() > 100
    assert np.abs(shift_a - shift_b).max() < 1e-5
    assert np.abs(a - b)[near].max() < 0.1 and (a - b)[near].std() < 0.02
