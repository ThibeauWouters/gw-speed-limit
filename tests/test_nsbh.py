"""IMRPhenomNSBH: the JAX model against LALSimulation, and the compiled one (src/gwsl/kernels/waveforms/nsbh.h) against
the JAX model. The header is compiled for the CPU with the entry of ``nsbh_kernel.cc`` and called with ctypes."""
import ctypes
import os
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gwsl.waveforms import AMPLITUDE_PHASE, INTRINSIC, WAVEFORMS, phenom_nsbh

HEADERS = Path(__file__).parent.parent / "src/gwsl/kernels"
F_REF = 20.0

# h_+ and h_x of IMRPhenomNSBH from LALSimulation 6.2.0 (SimInspiralChooseFDWaveform, df = 0.25 Hz, f_min = 23 Hz,
# f_max = 0, f_ref = 23 Hz) for d_L = 300 Mpc and iota = 0.7, by (M_c, q, chi_1, chi_2, Lambda_2).
LAL = {
    (2.2, 0.2, 0.3, -0.05, 600.0): {
        23.0: (-1.0056204855563355e-23 - 9.562946825186958e-27j, -9.229300919465616e-27 + 9.705349451001573e-24j),
        100.0: (-1.7172290342005137e-24 + 3.0622130987322067e-25j, 2.9553741837497127e-25 + 1.6573158665420065e-24j),
        400.0: (-2.9820937901213777e-25 + 7.726812742552615e-26j, 7.457228535617766e-26 + 2.8780501933369127e-25j),
        1000.0: (-1.6615977593813872e-27 + 9.29410805208467e-26j, 8.969841781907101e-26 + 1.6036255360168059e-27j),
        1500.0: (5.194075499226299e-26 - 2.7983865692979284e-26j, -2.70075241546025e-26 - 5.012857088625077e-26j)},
    (3.0, 0.2, -0.2, 0.02, 300.0): {
        23.0: (-1.289688722793898e-23 - 1.0376145316280923e-26j, -1.001412736666432e-26 + 1.2446921992451271e-23j),
        100.0: (-2.0296305879820132e-24 + 7.68933256687298e-25j, 7.421056022459927e-25 + 1.9588179035463496e-24j),
        400.0: (3.330676551235552e-25 + 9.752527783445451e-26j, 9.412267503339105e-26 - 3.2144710954366184e-25j),
        1000.0: (9.786192426090062e-26 - 4.8700987217789737e-26j, -4.7001836810824546e-26 - 9.444757605291264e-26j),
        1500.0: (4.1775588686215253e-26 - 2.861848277526736e-26j, -2.7619999799206474e-26 - 4.0318061589280674e-26j)},
}


@pytest.mark.parametrize("source", list(LAL))
def test_phenom_nsbh_agrees_with_lal(source):
    f = jnp.array(list(LAL[source]))
    h_plus, h_cross = phenom_nsbh(f, *source, 300.0, 0.7, 23.0)
    for i, (lal_plus, lal_cross) in enumerate(LAL[source].values()):
        assert abs(h_plus[i] - lal_plus) < 1e-8 * abs(lal_plus)
        assert abs(h_cross[i] - lal_cross) < 1e-8 * abs(lal_cross)


def test_the_models_by_name_are_the_functions():
    f = jnp.linspace(23.0, 1000.0, 20)
    p = dict(zip(INTRINSIC["IMRPhenomNSBH"], next(iter(LAL)), strict=True))
    by_name = WAVEFORMS["IMRPhenomNSBH"](f, {**p, "d_L": 1.0, "iota": 0.0}, 23.0)
    assert all(np.array_equal(a, b) for a, b in zip(by_name, phenom_nsbh(f, *p.values(), 1.0, 0.0, 23.0), strict=True))
    amplitude, phase = AMPLITUDE_PHASE["IMRPhenomNSBH"](f, {k: jnp.asarray(v) for k, v in p.items()}, 23.0)
    assert np.allclose(amplitude * np.exp(1j * phase), by_name[0], rtol=1e-12, atol=0)


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    """The test entry, compiled."""
    out = tmp_path_factory.mktemp("nsbh") / "libnsbh_kernel.so"
    subprocess.run([os.environ.get("CXX", "g++"), "-O2", "-std=c++17", "-shared", "-fPIC", "-I", str(HEADERS),
                    str(Path(__file__).parent / "nsbh_kernel.cc"), "-o", str(out)], check=True)
    return ctypes.cdll.LoadLibrary(str(out))


def pointer(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def sources(n, seed=0):
    """Sources over the range of the model (rows M_c, q, chi_1, chi_2, lambda_2), with some at its edges: no tides, a
    deformability below 1, no spin of the black hole, a spin near 1."""
    rng = np.random.default_rng(seed)
    m_2 = rng.uniform(1.0, 3.0, n)
    q = np.maximum(np.exp(rng.uniform(np.log(0.02), 0.0, n)), m_2 / 100.0)
    chi_1, chi_2, lambda_2 = rng.uniform(-0.95, 0.95, n), rng.uniform(-0.4, 0.4, n), 5000 * rng.random(n) ** 2
    lambda_2[: n // 10] = 0.0
    lambda_2[n // 10: n // 5] = rng.random(n // 5 - n // 10)
    chi_1[n // 20: n // 5: 2] = 0.0
    chi_1[n // 5: n // 4] = 0.99
    m_1 = m_2 / q
    return np.column_stack([(m_1 * m_2) ** 0.6 / (m_1 + m_2) ** 0.2, q, chi_1, chi_2, lambda_2])


def kernel(lib, p, f, form):
    # imported after gwsl, which sets the double precision of JAX in which the tables are made
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata import QNMData_fdamp, QNMData_fRD

    p, f = np.ascontiguousarray(p, float), np.ascontiguousarray(f, float)
    out = np.empty((len(p), len(f), 2))
    qnm = [np.ascontiguousarray(q, np.float32) for q in (QNMData_fRD, QNMData_fdamp)]
    lib.nsbh_batch(len(p), pointer(p), len(f), pointer(f), ctypes.c_double(F_REF), pointer(qnm[0]), pointer(qnm[1]),
                   len(qnm[0]), form, pointer(out))
    return out[..., 0], out[..., 1]


def jax_model(p, f):
    keys = INTRINSIC["IMRPhenomNSBH"]
    with jax.enable_x64(True):
        model = jax.jit(jax.vmap(lambda x: AMPLITUDE_PHASE["IMRPhenomNSBH"](
            jnp.asarray(f), dict(zip(keys, x, strict=True)), F_REF)))
        return tuple(np.asarray(x) for x in model(jnp.asarray(p, jnp.float64)))


FREQUENCIES = np.geomspace(20.0, 2048.0, 120)


def test_the_tidal_radius_is_the_largest_root(lib):
    rng = np.random.default_rng(0)
    a, k = rng.uniform(-1.0, 1.0, 2000), np.exp(rng.uniform(np.log(5e-4), np.log(2000.0), 2000))
    a[:200], a[200:210] = 1.0 - 10 ** rng.uniform(-4, -1, 200), 0.0
    expected = []
    for a_, k_ in zip(a, k, strict=True):
        roots = np.roots([1, 0, -3, 2 * a_, 0, 0, -3 * k_, 0, 6 * k_, 0, -3 * k_ * a_ ** 2])
        roots = roots[np.abs(roots.imag) <= 1e-6 * np.abs(roots)].real
        expected.append(np.max(roots[roots > 0]) ** 2)
    double, single = np.empty(len(a)), np.empty(len(a), np.float32)
    lib.tidal_radius_batch(len(a), pointer(a), pointer(k), pointer(double), pointer(single))
    np.testing.assert_allclose(double, expected, rtol=1e-10)
    np.testing.assert_allclose(single, expected, rtol=1e-3)


def test_the_kernel_in_double_precision_is_the_jax_model(lib):
    p = sources(400)
    (a, phase), (a_jax, phase_jax) = kernel(lib, p, FREQUENCIES, 0), jax_model(p, FREQUENCIES)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(phase))
    assert np.max(np.abs(a - a_jax) / a_jax.max(axis=1, keepdims=True)) < 1e-9
    assert np.max(np.abs(phase - phase_jax)) < 1e-4       # the kernel has the quasi-normal modes in single precision


@pytest.mark.parametrize("form", [1, 2])
def test_the_fast_form_is_the_model_in_single_precision(lib, form):
    p = sources(400, seed=1)
    (a, phase), (a_fast, phase_fast) = kernel(lib, p, FREQUENCIES, 0), kernel(lib, p, FREQUENCIES, form)
    assert np.all(np.isfinite(a_fast)) and np.all(np.isfinite(phase_fast))
    assert np.max(np.abs(a_fast / a - 1)[a > 1e-4 * a.max(axis=1, keepdims=True)]) < 1e-2
    # up to a phase and a time, to which the likelihood is insensitive: the rounding of single precision moves both
    x = np.stack([np.ones(len(FREQUENCIES)), FREQUENCIES - FREQUENCIES.mean()], axis=1)
    d = phase_fast - phase
    d = d - (x @ np.linalg.lstsq(x, d.T, rcond=None)[0]).T
    assert np.max(np.abs(d)) < 0.05
