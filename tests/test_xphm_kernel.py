"""The compiled IMRPhenomXPHM (src/gwsl/kernels/waveforms/xphm) against the JAX waveforms of gwsl.xphm and
gwsl.xphm_st, in double precision.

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

With the SpinTaylor angles (``gwsl.xphm_st.mode_pieces``, with LAL's grid of gamma) the two integrate the same
equations in different ways (spintaylor.h), and agree to the error of those integrations, a part in 1e6 typically.
LAL keeps its time samples up to the end of the step of its integrator in which the energy test fails, past the root
of the test; with its high-precision option (lal_end) the kernel finds that last sample with LAL's own integration of
the end of the inspiral, as ripple does, and the comparisons with ripple and LAL take that option. By default the
kernel keeps the last sample before the root, as the reference code does: the end of the inspiral angles of a few per
cent of the sources is then 5 to 20% lower in frequency, with errors of up to 2e-2 here and 5e-2 for the heavy sources
(test_the_default_end_of_the_inspiral_angles_is_the_root). One of LAL's rules, which ripple follows, is not the
kernel's, and makes the larger differences:

- LAL integrates gamma on a grid of frequencies through a spline of alpha between its samples, and the kernel
  integrates it with the equations. For a few sources the two then differ by a constant of some 5e-4 rad in the twist
  above the first frequencies past f_ref (mismatches of 1e-9).

Heavy sources take the MSA angles where LAL's SpinTaylor angles cannot be found. The kernel decides this as LAL
does (checked against LAL's own choice, tests/data/xphm_st_lal_routes.json) for all but a few sources at the
boundary, where LAL's rule depends on the steps of its integrator; gwsl.xphm_st's rule (fewer than four samples) keeps
the SpinTaylor angles for some 10% of these sources where LAL takes the MSA angles.

Run with ``pytest -s`` to see the tables.
"""
import ctypes
import json
import os
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from gwsl import xphm, xphm_st
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX import initialize_MSA_system

HEADERS = Path(__file__).parents[1] / "src" / "gwsl" / "kernels"
N_SOURCES = 200
F_REF = 20.0
FREQUENCIES = np.geomspace(20.0, 1024.0, 60)
MODES = ["(2,1)", "(2,2)", "(3,2)", "(3,3)", "(4,4)"]


@pytest.fixture(autouse=True)
def jax_on_the_cpu():
    """The JAX waveforms on the CPU, whatever JAX's default device: the kernel here is compiled for the CPU, and the
    comparison is of the two in double precision on the same processor (on a GPU, XLA's double-precision functions
    differ, and the MSA angles of gwsl.xphm move by much more than the tolerances below)."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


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
    *theirs, _ = jax_pieces(points, final_spin_mod, exact_ellint=True, monkeypatch=monkeypatch)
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


# ------------------------------------------------------------------------------------------- the SpinTaylor angles
F_MIN, DELTA_F, F_MAX, TOL = 20.0, 0.25, 1024.0, 1e-6


def kernel_st_pieces(lib, p, tol=TOL, frequencies=FREQUENCIES, data=(F_MIN, DELTA_F, F_MAX), lal_end=True):
    """h, t_plus, t_cross of the kernel with the SpinTaylor angles, each (n, 5, n_f), the route of each source (0:
    SpinTaylor, 1: MSA, -1: no waveform), and the frequencies of the first of the last samples and of the start of the
    MRD angles (n, 2) [Hz]. data: f_min, delta_f and f_top of the data; lal_end: LAL's end of the inspiral angles (the
    high-precision option), as ripple has it, or the last sample before the root of the energy test (the default of
    the kernel)."""
    p, f = np.ascontiguousarray(p, float), np.ascontiguousarray(frequencies, float)
    settings = np.array([*data, tol, float(lal_end)])
    out, route, ends = np.zeros((len(p), 3, 5, len(f), 2)), np.zeros(len(p), np.int32), np.zeros((len(p), 2))
    lib.xphm_st_pieces_batch(ctypes.c_int(len(p)), p.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(len(f)),
                             f.ctypes.data_as(ctypes.c_void_p), settings.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(0),
                             out.ctypes.data_as(ctypes.c_void_p), route.ctypes.data_as(ctypes.c_void_p),
                             ends.ctypes.data_as(ctypes.c_void_p))
    z = out[..., 0] + 1j * out[..., 1]
    return (z[:, 0], z[:, 1], z[:, 2]), route, ends


def jax_st_pieces(p):
    """h, t_plus, t_cross of gwsl.xphm_st.mode_pieces with LAL's grid of gamma, ok, and whether it took the MSA angles."""
    m_total, eta = p[:, 0] + p[:, 1], p[:, 0] * p[:, 1] / (p[:, 0] + p[:, 1]) ** 2
    s = xphm_st.settings(F_MIN, F_REF, DELTA_F, F_MAX, 0.999 * m_total.min(), 0.999 * eta.min(), fast=False)
    f = jnp.asarray(FREQUENCIES)
    fn = jax.jit(jax.vmap(lambda q: xphm_st.mode_pieces(q[0], q[1], q[2:5], q[5:8], q[8], q[9], q[10], f, F_REF, F_MIN,
                                                        DELTA_F, return_fallback=True, **s)))
    return tuple(np.asarray(x) for x in fn(jnp.asarray(p)))


def heavy_sources(n, seed=3):
    """Sources of 300 to 600 solar masses, most of which take the MSA angles at f_ref = 20 Hz."""
    p = sources(n, seed)
    p[:, :2] = -np.sort(-np.random.default_rng(seed).uniform(150.0, 300.0, size=(n, 2)), axis=1)
    return p


def per_source(ours, theirs):
    """The largest relative error of h_+ and h_x of each source."""
    (h, tp, tx), (h0, tp0, tx0) = ours, theirs
    out = []
    for a, b in (((h * tp).sum(1), (h0 * tp0).sum(1)), ((h * tx).sum(1), (h0 * tx0).sum(1))):
        out.append(np.abs(a - b).max(-1) / np.abs(b).max(-1))
    return np.maximum(*out)


def test_the_spintaylor_pieces_are_those_of_the_jax_waveform(kernel):
    p = sources(N_SOURCES, seed=2)
    ours, route, ends = kernel_st_pieces(kernel, p)
    h, t_plus, t_cross, ok, fallback = jax_st_pieces(p)
    assert ok.all() and (route == 0).all() and not fallback.any()
    e = errors(ours, (h, t_plus, t_cross))
    table(f"against gwsl.xphm_st.mode_pieces (LAL's grid of gamma), {N_SOURCES} sources, tolerance {TOL:g}", e)
    err = per_source(ours, (h, t_plus, t_cross))
    # below LAL's last samples, which set the end of the inspiral angles
    below = FREQUENCIES[None, :] < 0.95 * ends[:, :1]
    early = per_source(*(tuple(np.where(below[:, None, :], x, 0.0) for x in y) for y in (ours, (h, t_plus, t_cross))))
    print(f"  sources beyond 1e-4: {np.sum(err > 1e-4)}; quantiles 50, 90, 99%: {np.quantile(err, [0.5, 0.9, 0.99])}")
    print(f"  below 0.95 of the first of LAL's last samples: largest {early.max():.1e}")
    assert np.median(err) < 1e-5 and np.mean(err > 1e-4) <= 0.05 and early.max() < 1e-3 and err.max() < 1e-3
    assert np.all(e["h"][[0, 1, 3, 4]] < 1e-10) and e["h"][2] < 1e-8


def lal_end_errors(kernel, lal_end):
    """The largest error of the polarisations of the kernel against LAL's at the points of xphm_st_lal_ends.json,
    relative to their largest value, and whether LAL's last time sample lies past the root of its energy test."""
    lal = json.loads((Path(__file__).parent / "data" / "xphm_st_lal_ends.json").read_text())
    p = np.array([[w["m1"], w["m2"], *w["chi_1"], *w["chi_2"], 1.0, w["iota"], 0.0, lal["f_ref"]] for w in lal["points"]])
    data = (lal["f_min"], lal["delta_f"], lal["f_top"])
    (h, t_plus, t_cross), route, _ = kernel_st_pieces(kernel, p, frequencies=lal["f"], data=data, lal_end=lal_end)
    assert (route == 0).all()
    errs = []
    for i, w in enumerate(lal["points"]):
        err = 0.0
        for ours, theirs in ((np.sum(h[i] * t_plus[i], 0), w["h_plus"]), (np.sum(h[i] * t_cross[i], 0), w["h_cross"])):
            theirs = np.array([complex(*z) for z in theirs])
            err = max(err, np.max(np.abs(ours - theirs)) / np.max(np.abs(theirs)))
        errs.append(err)
    return np.array(errs), np.array([bool(w["end"]) for w in lal["points"]])


def test_the_end_of_the_inspiral_angles_is_that_of_lal(kernel):
    """Heavy sources (GW231123-like, f_ref = 10 Hz) where LAL's last time sample lies past the root of its energy test,
    within the last step of its integrator, and sources where it does not: with the high-precision option the
    polarisations are LAL's to 1e-4 of their largest value."""
    err, past = lal_end_errors(kernel, True)
    print()
    for e, x in zip(err, past, strict=True):
        print(f"  {'past the root' if x else 'before the root'}: error {e:.1e}")
    assert np.all(err < 1e-4)


def test_the_default_end_of_the_inspiral_angles_is_the_root(kernel):
    """By default the end of the inspiral angles is the last time sample before the root of LAL's energy test: the
    same points agree with LAL to 1e-4 where LAL's last sample is that one, and differ by some 7 to 10% where it lies
    past the root."""
    err, past = lal_end_errors(kernel, False)
    print(f"\n  before the root: largest error {err[~past].max():.1e}; past it: {err[past].min():.1e} to "
          f"{err[past].max():.1e}")
    assert past.any() and (~past).any()
    assert np.all(err[~past] < 1e-4) and np.all(err[past] > 1e-2)


def kernel_st_last(lib, p, gate, data=(F_MIN, DELTA_F, F_MAX)):
    """LAL's last time sample of each source with the SpinTaylor angles (NaN without them), and whether the gate of
    spintaylor_end asked for LAL's integration of the end of the inspiral."""
    p = np.ascontiguousarray(p, float)
    settings = np.array([*data, TOL, 1.0])
    last, gated = np.zeros(len(p)), np.zeros(len(p), np.int32)
    lib.xphm_st_last_batch(ctypes.c_int(len(p)), p.ctypes.data_as(ctypes.c_void_p),
                           settings.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(int(gate)),
                           last.ctypes.data_as(ctypes.c_void_p), gated.ctypes.data_as(ctypes.c_void_p))
    return last, gated.astype(bool)


def test_the_gate_of_the_end_of_the_inspiral_misses_no_source(kernel):
    """LAL's integration of the end of the inspiral runs only where its last sample can differ from the last before
    the root of the energy test (spintaylor_end_needed). With the gate, LAL's last sample is the same as with that
    integration for every source: 1000 sources of 10 to 500 solar masses at f_ref = 20 and 10 Hz, and the LAL points
    of the end of the inspiral."""
    rng = np.random.default_rng(7)
    p = sources(1000, seed=7)
    total, q = rng.uniform(10.0, 500.0, 1000), rng.uniform(0.1, 1.0, 1000)
    p[:, 0], p[:, 1] = total / (1 + q), total * q / (1 + q)
    p[500:, 11] = 10.0
    cases = [(p[:500], (F_MIN, DELTA_F, F_MAX)), (p[500:], (10.0, 0.125, 448.0))]
    lal = json.loads((Path(__file__).parent / "data" / "xphm_st_lal_ends.json").read_text())
    cases.append((np.array([[w["m1"], w["m2"], *w["chi_1"], *w["chi_2"], 1.0, w["iota"], 0.0, lal["f_ref"]]
                            for w in lal["points"]]), (lal["f_min"], lal["delta_f"], lal["f_top"])))
    n, n_gated = 0, 0
    for points, data in cases:
        full, _ = kernel_st_last(kernel, points, False, data)
        gated, asked = kernel_st_last(kernel, points, True, data)
        st = np.isfinite(full)
        assert np.array_equal(st, np.isfinite(gated))
        assert np.array_equal(full[st], gated[st])
        n, n_gated = n + st.sum(), n_gated + asked[st].sum()
    print(f"\n  {n} sources with the SpinTaylor angles, {n_gated} gated ({n_gated / n:.0%})")


def test_heavy_sources_take_the_msa_angles_where_lal_does(kernel):
    lal = json.loads((Path(__file__).parent / "data" / "xphm_st_lal_routes.json").read_text())
    p, lal_route = np.array(lal["sources"]), np.array(lal["route"])
    _, route, _ = kernel_st_pieces(kernel, p)
    print(f"\nheavy sources, LAL's route against the kernel's: LAL fails for {np.sum(lal_route < 0)} (kernel: MSA "
          f"{np.sum(route[lal_route < 0] == 1)}), SpinTaylor in both {np.sum((lal_route == 0) & (route == 0))}, MSA "
          f"in both {np.sum((lal_route == 1) & (route == 1))}, different {np.sum((lal_route >= 0) & (route != lal_route))}")
    assert (route >= 0).all() and (route[lal_route < 0] == 1).all()
    assert np.sum((lal_route >= 0) & (route != lal_route)) <= 0.02 * len(p)


def test_heavy_sources_are_those_of_the_jax_waveform_where_both_take_the_same_angles(kernel):
    p = heavy_sources(N_SOURCES)
    ours, route, _ = kernel_st_pieces(kernel, p)
    h, t_plus, t_cross, ok, fallback = jax_st_pieces(p)
    assert ok.all() and (route >= 0).all()
    same = route == fallback.astype(int)
    print(f"\nheavy sources: {np.sum(route == 1)} of {N_SOURCES} with the MSA angles here, {np.sum(fallback)} in JAX")
    for name, kind in (("SpinTaylor", 0), ("MSA", 1)):
        pick = same & (route == kind)
        assert pick.sum() > 20
        e = errors(tuple(x[pick] for x in ours), (h[pick], t_plus[pick], t_cross[pick]))
        table(f"heavy sources with the {name} angles in both, {pick.sum()} sources", e)
        err = per_source(tuple(x[pick] for x in ours), (h[pick], t_plus[pick], t_cross[pick]))
        print(f"  quantiles 50, 90, 99%: {np.quantile(err, [0.5, 0.9, 0.99])}")
        assert np.median(err) < (1e-4 if kind == 0 else 1e-8) and err.max() < (3e-3 if kind == 0 else 1e-6)
