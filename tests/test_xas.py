"""IMRPhenomXAS_NRTidalv3: the JAX model against ripple's, and the compiled one (kernels/waveforms/xasnrtidal.h) against
the JAX model. The header is compiled for the CPU with the entry of ``xas_kernel.cc`` and called with ctypes."""
import ctypes
import os
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gwsl.waveforms import AMPLITUDE_PHASE, INTRINSIC, WAVEFORMS

HEADERS = Path(__file__).parents[1] / "src/gwsl/kernels"
NAME, F_REF = "IMRPhenomXAS_NRTidalv3", 20.0
FREQUENCIES = np.geomspace(20.0, 2048.0, 400)


def compactness_love(m, radius):
    """The tidal deformability of a star [Msun, km], from C = 0.36 - 0.0355 ln L + 0.000705 (ln L)^2."""
    c = 1.4766 * m / radius
    return np.exp((0.0355 - np.sqrt(0.0355**2 - 4 * 0.000705 * (0.36 - c))) / (2 * 0.000705))


def sources(n, seed=0):
    """Neutron stars of one radius (rows M_c, q, chi_1, chi_2, lambda_1, lambda_2), some with equal masses, without
    spins, or without tides."""
    rng = np.random.default_rng(seed)
    M_c, q, radius = rng.uniform(0.95, 1.7, n), rng.uniform(0.4, 1.0, n), rng.uniform(9.5, 14.5, n)
    q[: n // 20] = 1.0
    M = M_c * (1 + q) ** 1.2 / q**0.6
    m_1, m_2 = M / (1 + q), M * q / (1 + q)
    chi = rng.uniform(-0.4, 0.4, (2, n))
    chi[:, n // 20: n // 10] = 0.0
    lambda_1, lambda_2 = (np.nan_to_num(compactness_love(m, radius)) for m in (m_1, m_2))
    lambda_1[n // 10: n // 8] = 0.0
    lambda_2[n // 9: n // 8] = 0.0
    return np.column_stack([M_c, q, *chi, lambda_1, lambda_2])


def without_phase_and_time(d, f, weight):
    """d (n, n_f) without its weighted best-fit constant and linear term: the likelihood does not see them."""
    out = np.empty_like(d)
    for i in range(len(d)):
        x = np.stack([np.ones(len(f)), f - f.mean()], axis=1)
        out[i] = d[i] - x @ np.linalg.lstsq(x * weight[i, :, None], d[i] * weight[i], rcond=None)[0]
    return out


def jax_model(p, f):
    with jax.enable_x64(True):
        model = jax.jit(jax.vmap(lambda x: AMPLITUDE_PHASE[NAME](jnp.asarray(f), dict(zip(INTRINSIC[NAME], x, strict=True)),
                                                                 F_REF)))
        return tuple(np.asarray(x) for x in model(jnp.asarray(p, jnp.float64)))


def pointer(a):
    return a.ctypes.data_as(ctypes.c_void_p)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    out = tmp_path_factory.mktemp("xas") / "libxas_kernel.so"
    subprocess.run([os.environ.get("CXX", "g++"), "-O2", "-std=c++17", "-shared", "-fPIC", "-I", str(HEADERS),
                    str(Path(__file__).parent / "xas_kernel.cc"), "-o", str(out)], check=True)
    return ctypes.cdll.LoadLibrary(str(out))


def kernel(lib, p, f, form):
    p, f = np.ascontiguousarray(p, float), np.ascontiguousarray(f, float)
    out = np.empty((len(p), len(f), 2))
    lib.xas_batch(len(p), pointer(p), len(f), pointer(f), ctypes.c_double(F_REF), form, pointer(out))
    return out[..., 0], out[..., 1]


def test_the_jax_model_is_ripples():
    """On a uniform grid that ends above the merger, where ripple aligns as we do: up to the sign, the clamp and the PN
    form of the tides, which act where the amplitude is tapered."""
    from ripplegw.waveforms.cbc.IMRPhenom_NRTidal.IMRPhenomXAS_NRTidalv3 import gen_IMRPhenomXAS_NRTidalv3_hphc

    f = np.arange(20.0, 4096.0, 0.5)
    with jax.enable_x64(True):
        for x in sources(40)[::5]:
            p = {**dict(zip(INTRINSIC[NAME], x, strict=True)), "d_L": 40.0, "iota": 0.4}
            theta = jnp.array([x[0], x[1] / (1 + x[1])**2, *x[2:], 40.0, 0.0, 0.0, 0.4])
            ripple = gen_IMRPhenomXAS_NRTidalv3_hphc(jnp.asarray(f), theta, F_REF, use_lambda_tildes=False)
            for ours, theirs in zip(WAVEFORMS[NAME](jnp.asarray(f), p, F_REF), ripple, strict=True):
                ours, theirs = np.asarray(ours), -np.asarray(theirs)
                assert np.max(np.abs(ours - theirs) / np.interp(f, f, np.abs(theirs)).max()) < 1e-4
                early = f < 0.9 * f[np.argmax(np.abs(theirs) == 0)] / 1.2 if (theirs == 0).any() else f < 1000
                np.testing.assert_allclose(ours[early], theirs[early], rtol=1e-7)


def test_the_kernel_in_double_precision_is_the_jax_model(lib):
    p = sources(400)
    (a, phase), (a_jax, phase_jax) = kernel(lib, p, FREQUENCIES, 0), jax_model(p, FREQUENCIES)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(phase))
    assert np.max(np.abs(a - a_jax) / a_jax.max(axis=1, keepdims=True)) < 1e-9
    assert np.max(np.abs(phase - phase_jax)[a > 0]) < 1e-6


@pytest.mark.parametrize("form", [1, 2])
def test_the_fast_form_is_the_model_in_single_precision(lib, form):
    p = sources(400, seed=1)
    (a, phase), (a_fast, phase_fast) = kernel(lib, p, FREQUENCIES, 0), kernel(lib, p, FREQUENCIES, form)
    assert np.all(np.isfinite(a_fast)) and np.all(np.isfinite(phase_fast))
    inside = a > 1e-3 * a.max(axis=1, keepdims=True)
    assert np.max(np.abs(a_fast / np.where(a > 0, a, 1) - 1)[inside]) < 5e-3
    d = without_phase_and_time(phase_fast - phase, FREQUENCIES, inside * 1.0)
    assert np.max(np.abs(d)[inside]) < 0.02
