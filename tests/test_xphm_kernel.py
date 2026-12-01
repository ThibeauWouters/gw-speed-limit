"""The compiled IMRPhenomXPHM (src/gwsl/kernels/xphm) against the JAX waveform of gwsl.xphm, in double precision.

The headers are compiled for the CPU with the entry of ``xphm_kernel.cc`` and called with ctypes. The pieces of
``gwsl.xphm.mode_pieces`` (the co-precessing modes h and their twist factors t_plus and t_cross) are compared at 200
random sources of a GW150914-like prior on 60 frequencies from 20 to 1024 Hz. The errors are relative to the largest
value of each source over the frequencies: for the polarisations h_+ = sum h t_plus and h_x = sum h t_cross, and for
each mode's contribution h t_plus and h t_cross.

Two differences of ripple's from the exact values set the agreement with ``mode_pieces`` as it is: ripple's
incomplete elliptic integral of the initial phase of the nutation is the trapezoidal rule on 1000 points (the kernel
has Carlson's R_F, like LAL's GSL), which moves the MSA angles by up to about 1e-7 rad; and ripple's slope of the
phase of the (3, 2) ringdown at its start is a central difference of step 1e-7 (the kernel has the exact derivative),
which moves the (3, 2) mode by a few parts in 1e9. With the exact elliptic integral in ripple the twist agrees to the
rounding of double precision, except at isolated frequencies of a few sources where ripple's form of the MSA
corrections loses precision (see msa.h): there ripple's angles jump by up to some 1e-7 rad between frequencies a part
in 1e9 apart, while the kernel's change smoothly.

Run with ``pytest -s`` to see the tables.
"""
import ctypes
import os
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gwsl import xphm  # noqa: E402
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX import initialize_MSA_system  # noqa: E402

HEADERS = Path(__file__).parents[1] / "src" / "gwsl" / "kernels"
N_SOURCES = 200
F_REF = 20.0
FREQUENCIES = np.geomspace(20.0, 1024.0, 60)
MODES = ["(2,1)", "(2,2)", "(3,2)", "(3,3)", "(4,4)"]


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    """The test entry, compiled."""
    out = tmp_path_factory.mktemp("xphm") / "libxphm_kernel.so"
    compiler = os.environ.get("CXX", "g++")
    subprocess.run([compiler, "-O2", "-std=c++17", "-shared", "-fPIC", "-I", str(HEADERS),
                    str(Path(__file__).parent / "xphm_kernel.cc"), "-o", str(out)], check=True)
    return ctypes.cdll.LoadLibrary(str(out))


def sources(n, seed=1):
    """Sources of a GW150914-like prior: masses 20 to 80, spins of any size up to 0.99 and any direction,
    inclinations isotropic. Rows: m1, m2, chi1 (3), chi2 (3), distance, inclination, phi_ref, f_ref."""
    rng = np.random.default_rng(seed)
    m = -np.sort(-rng.uniform(20.0, 80.0, size=(n, 2)), axis=1)

    def spin():
        a, cos_t, phi = rng.uniform(0.0, 0.99, n), rng.uniform(-1.0, 1.0, n), rng.uniform(0.0, 2 * np.pi, n)
        sin_t = np.sqrt(1.0 - cos_t ** 2)
        return np.stack([a * sin_t * np.cos(phi), a * sin_t * np.sin(phi), a * cos_t], axis=1)

    return np.column_stack([m, spin(), spin(), rng.uniform(100.0, 1000.0, n), np.arccos(rng.uniform(-1.0, 1.0, n)),
                            rng.uniform(0.0, 2 * np.pi, n), np.full(n, F_REF)])


def kernel_pieces(lib, p, final_spin_mod=3, twist_float=False):
    """h, t_plus, t_cross of the kernel, each (n, 5, n_f)."""
    p, f = np.ascontiguousarray(p, float), np.ascontiguousarray(FREQUENCIES)
    out = np.zeros((len(p), 3, 5, len(f), 2))
    lib.xphm_pieces_batch(ctypes.c_int(len(p)), p.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(len(f)),
                          f.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(final_spin_mod), ctypes.c_int(twist_float),
                          out.ctypes.data_as(ctypes.c_void_p))
    z = out[..., 0] + 1j * out[..., 1]
    return z[:, 0], z[:, 1], z[:, 2]


def exact_ellint_f(phi, k):
    """The incomplete elliptic integral of the first kind to the precision of double, by Carlson's R_F."""
    x, y, z = 1.0 - jnp.sin(phi) ** 2, 1.0 - (k * jnp.sin(phi)) ** 2, 1.0
    for _ in range(30):
        lam = jnp.sqrt(x) * (jnp.sqrt(y) + jnp.sqrt(z)) + jnp.sqrt(y) * jnp.sqrt(z)
        x, y, z = 0.25 * (x + lam), 0.25 * (y + lam), 0.25 * (z + lam)
    return jnp.sin(phi) / jnp.sqrt((x + y + z) / 3.0)


def jax_pieces(p, final_spin_mod=3, exact_ellint=False, monkeypatch=None):
    """h, t_plus, t_cross of gwsl.xphm.mode_pieces, each (n, 5, n_f), and ok."""
    if exact_ellint:
        monkeypatch.setattr(initialize_MSA_system, "ellint_F", exact_ellint_f)
    f = jnp.asarray(FREQUENCIES)
    fn = jax.jit(jax.vmap(lambda q: xphm.mode_pieces(q[0], q[1], q[2:5], q[5:8], q[8], q[9], q[10], f, F_REF,
                                                     final_spin_mod=final_spin_mod)))
    h, t_plus, t_cross, ok = fn(jnp.asarray(p))
    if exact_ellint:
        monkeypatch.undo()
    return np.asarray(h), np.asarray(t_plus), np.asarray(t_cross), np.asarray(ok)


def relative(a, b, reduce=np.max):
    """|a - b| relative to the largest |b| of each source over the frequencies; the largest over the frequencies,
    reduced over the sources (for per-mode arrays (n, 5, n_f), for each mode)."""
    scale = np.abs(b).max(axis=-1, keepdims=True)
    err = (np.abs(a - b) / np.where(scale > 0, scale, 1.0)).max(axis=-1)
    return reduce(err, axis=0)


def errors(ours, theirs):
    """The largest relative errors of the polarisations and of each mode's contributions over the sources, and the
    median over the sources of those of the polarisations."""
    (h, tp, tx), (h0, tp0, tx0) = ours, theirs
    plus, cross = ((h * tp).sum(1), (h0 * tp0).sum(1)), ((h * tx).sum(1), (h0 * tx0).sum(1))
    return {"h_+": relative(*plus), "h_x": relative(*cross), "median h_+": relative(*plus, reduce=np.median),
            "median h_x": relative(*cross, reduce=np.median), "h t_plus": relative(h * tp, h0 * tp0),
            "h t_cross": relative(h * tx, h0 * tx0), "h": relative(h, h0)}


def table(title, e):
    print(f"\n{title}\n  largest:  h_+ {e['h_+']:.1e}   h_x {e['h_x']:.1e}")
    print(f"  median:   h_+ {e['median h_+']:.1e}   h_x {e['median h_x']:.1e}")
    print("  largest " + " " * 4 + "".join(f"{m:>9}" for m in MODES))
    for key in ("h", "h t_plus", "h t_cross"):
        print(f"  {key:<12}" + "".join(f"{v:9.1e}" for v in e[key]))


@pytest.fixture(scope="module")
def points():
    return sources(N_SOURCES)


@pytest.mark.parametrize("final_spin_mod", [3, 2])
def test_the_pieces_are_those_of_the_jax_waveform(kernel, points, final_spin_mod):
    ours = kernel_pieces(kernel, points, final_spin_mod)
    *theirs, ok = jax_pieces(points, final_spin_mod)
    assert ok.all() and all(np.isfinite(x).all() for x in ours)
    e = errors(ours, theirs)
    table(f"against gwsl.xphm.mode_pieces, PhenomXPFinalSpinMod {final_spin_mod}, {N_SOURCES} sources", e)
    assert max(e["h_+"], e["h_x"]) < 1e-6                              # ripple's elliptic integral
    assert np.all(e["h"][[0, 1, 3, 4]] < 1e-10) and e["h"][2] < 1e-8    # ripple's slope of the (3, 2) ringdown


@pytest.mark.parametrize("final_spin_mod", [3, 2])
def test_with_the_exact_elliptic_integral_the_twist_agrees_to_double_precision(kernel, points, final_spin_mod,
                                                                                 monkeypatch):
    ours = kernel_pieces(kernel, points, final_spin_mod)
    *theirs, ok = jax_pieces(points, final_spin_mod, exact_ellint=True, monkeypatch=monkeypatch)
    e = errors(ours, theirs)
    table(f"against gwsl.xphm.mode_pieces with the exact elliptic integral, PhenomXPFinalSpinMod {final_spin_mod}", e)
    assert max(e["median h_+"], e["median h_x"]) < 1e-10
    assert max(e["h_+"], e["h_x"]) < 1e-7          # ripple's MSA corrections at isolated frequencies


def test_the_twist_in_single_precision_is_within_its_rounding(kernel, points):
    ours = kernel_pieces(kernel, points, twist_float=True)
    theirs = kernel_pieces(kernel, points)
    e = errors(ours, theirs)
    table("the twist in single precision against double precision", e)
    assert max(e["h_+"], e["h_x"]) < 1e-5
