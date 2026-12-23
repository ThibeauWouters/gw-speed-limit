"""Programs that take the data as arguments: they give what the functions themselves give, and are compiled once for all
data of a shape (nmma-speed-limit, which uses them for more than gravitational waves, has further tests)."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_kernels import BNS, TRIGGER, arrival_times, bns_data
from test_kernels import points as gw_points

from gwsl import kernels, share
from gwsl.kernels.aligned import PARAMETERS, SHIFT_MAX, TARGET


class Line:
    def __init__(self, a, b=0.0):
        self.a, self.b = a, b


def test_the_numbers_are_arguments_and_unregistered_classes_are_constants():
    class Unknown(Line):
        pass

    class Known(Line):
        pass

    share.shareable(Known)
    for cls, programs in ((Known, 1), (Unknown, 2)):
        before = len(share.PROGRAMS)
        for a in (2.0, 3.0):
            assert float(share.compiled("line", lambda o: lambda x: o.a * x + o.b, (cls(a),), (jnp.ones(()),))(jnp.ones(()))) == a
        assert len(share.PROGRAMS) == before + programs


def test_an_attribute_declared_unused_cannot_be_used():
    class Declared(Line):
        pass

    share.shareable(Declared, unused=("b",))
    with pytest.raises(AttributeError):
        share.compiled("unused", lambda u: lambda x: u.b * x, (Declared(1.0),), (jnp.ones(()),))


@pytest.mark.skipif(not kernels.available("CUDA" if jax.default_backend() == "gpu" else "cpu"), reason="needs the kernel")
def test_the_gw_likelihood_is_the_call_of_the_kernel_and_is_shared():
    """The scale of the fiducial and the sidereal time are moved from the attributes of the call into its arrays."""
    data = bns_data(BNS, "IMRPhenomXAS_NRTidalv3")
    before = len(share.PROGRAMS)
    for i, trigger in enumerate((TRIGGER, TRIGGER + 20_000.0)):
        fd = replace(data, t_start=data.t_start + 20_000.0 * i)               # the same data, some hours later
        fiducial = {k: BNS[k] * (1 + 1e-5 * i if k == "M_c" else 1) for k in ("M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2")}
        like = kernels.binned_likelihood(fd, ["H1", "L1"], trigger, 40.0, fiducial, arrival_times(BNS, data), waveform="IMRPhenomXAS_NRTidalv3",
                                         epsilon=0.3, df_max=4.0)
        p = {k: jnp.asarray(v, jnp.float32) for k, v in gw_points(2000, BNS).items()}
        p["ra"] = p["ra"] + 7.2921159e-5 * 20_000.0 * i                    # the same place above the Earth
        x = jnp.stack([p[k] for k in PARAMETERS], axis=1)
        out = jax.ShapeDtypeStruct((2000,), jnp.float32)
        expected, shift = (np.asarray(v) for v in jax.ffi.ffi_call(TARGET, (out, out))(x, *like.arrays, **like.attributes, shift_max=np.float32(SHIFT_MAX)))
        got, got_shift = share.compiled("gw", lambda like: jax.vmap(like.with_shift), (like,), (p,))(p)
        near = expected > expected.max() - 20
        assert near.sum() > 20
        np.testing.assert_allclose(got_shift, shift, atol=1e-5)
        # single precision, as between the two forms of the kernel (test_fast_likelihood.py)
        assert np.abs(np.asarray(got) - expected)[near].max() < 0.1 and np.std((np.asarray(got) - expected)[near]) < 0.02
    assert len(share.PROGRAMS) == before + 1
