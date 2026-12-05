"""The binned likelihood of IMRPhenomXPHM, with the angles of the multiple-scale analysis or of the SpinTaylor
equations, as a compiled kernel (``likelihood/precessing.h`` and ``waveforms/xphm/``)."""
import ctypes

import jax
import jax.numpy as jnp
import numpy as np

from ..calibration import SHIFT_MAX as CALIBRATION_SHIFT_MAX
from ..coordinates import SHIFT_MAX
from .aligned import _edge_weights
from .library import available, library, register

# The physical parameters of a point of the precessing likelihood called from JAX (density/density.h)
PRECESSING_PARAMETERS = ["M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn", "d_L", "ra",
                         "dec", "psi", "t_c"]
PRECESSING_TARGET = "gwsl_precessing_likelihood"


class CompiledPrecessingLikelihood:
    """The likelihood of ``gwsl.relbin.precessing_binned_likelihood`` (with ``single=True``) as a compiled kernel
    (``precessing.h``). The density and the stages of the compiled samplers (``density``, ``de_nested_sampling`` and
    ``latent_nested_sampling``) take it in place of a ``CompiledLikelihood``; with the angles of the multiple-scale
    analysis, it is also called from JAX, as the binned likelihood of the samplers of ``gwsl.de`` and ``gwsl.latent``
    (the eighth rung).

    Called with a dictionary of physical parameters (scalars, or arrays under ``jax.vmap``), it returns the log
    likelihood, like the functions of ``gwsl.relbin``; ``with_shift`` takes the parameters with the arrival time before
    the linear-free shift, and returns the log likelihood at the shifted time together with the shift, as
    ``CompiledLikelihood.with_shift``. The parameters go to the kernel in double precision, as the waveform takes them,
    so the call is traced with JAX's 64-bit types on (as the density of the seventh rung is, with ``double_density``).
    """

    prefix = "gwsl_precessing"

    def __init__(self, arrays, stage_attributes, n_bins, linear_free):
        register()
        self.arrays, self.stage_attributes, self.n_bins, self.linear_free = arrays, stage_attributes, n_bins, linear_free
        self.stage_arrays = [jnp.asarray(a) for a in arrays]          # on the device, passed to the compiled stages
        self._plain = self._point(0.0)
        self._shifted = self._point(SHIFT_MAX)

    def _call(self, points, shift_max):
        out = jax.ShapeDtypeStruct((points.shape[0],), jnp.float32)
        call = jax.ffi.ffi_call(PRECESSING_TARGET, (out, out), vmap_method="sequential")
        return call(points, *self.arrays, **{**self.stage_attributes, "shift_max": np.float32(shift_max)})

    def _point(self, shift_max):
        """The likelihood of one point as a function of its parameters (14,), such that ``jax.vmap`` makes it one
        call of the kernel for the whole batch."""

        @jax.custom_batching.custom_vmap
        def point(x):
            log_l, shift = self._call(x[None], shift_max)
            return log_l[0], shift[0]

        @point.def_vmap
        def _(axis_size, in_batched, x):
            if not in_batched[0]:
                x = jnp.broadcast_to(x, (axis_size,) + x.shape)
            return self._call(x, shift_max), (True, True)

        return point

    def _vector(self, p):
        if jax.dtypes.canonicalize_dtype(jnp.float64) != jnp.float64:
            raise RuntimeError("the compiled precessing likelihood takes its parameters in double precision: call it "
                               "with JAX's 64-bit types on")
        dtype = jnp.result_type(*p.values())
        return jnp.stack([jnp.asarray(p[k], jnp.float64) for k in PRECESSING_PARAMETERS]), dtype

    def __call__(self, p):
        x, dtype = self._vector(p)
        return self._plain(x)[0].astype(dtype)

    def with_shift(self, p):
        x, dtype = self._vector(p)
        log_l, shift = self._shifted(x)
        return log_l.astype(dtype), shift.astype(dtype)


def _spline_tables(f_edges, f_nodes, basis):
    """The calibration spline of a detector at the centres of the bins as the kernel takes it: the 4 functions phi of
    the place of each bin in its interval of the spline, the first bin of each interval (and the end of the last), and
    K1, KK such that the spline is S_bj = sum_m phi_bm K1[i][m][j] and S_bj S_bk = sum_(m <= m') phi_bm phi_bm'
    KK[i][mm'][jk] (pairs j <= k), checked against the basis of the JAX likelihood."""
    from ..calibration import _node_matrix, within_nodes

    n = len(f_nodes)
    centres = within_nodes(0.5 * (f_edges[1:] + f_edges[:-1]), f_nodes)
    log_nodes = np.linspace(np.log10(f_nodes[0]), np.log10(f_nodes[-1]), n)
    x = (np.log10(centres) - log_nodes[0]) / (log_nodes[1] - log_nodes[0])
    interval = np.clip(np.floor(x).astype(int), 0, n - 2)
    b = x - interval
    a = 1 - b
    phi = np.stack([a, b, (a ** 3 - a) / 6, (b ** 3 - b) / 6], 1)
    m = _node_matrix(n)
    k1 = np.zeros((n - 1, 4, n))
    for i in range(n - 1):
        k1[i, 0, i], k1[i, 1, i + 1], k1[i, 2], k1[i, 3] = 1.0, 1.0, m[i], m[i + 1]
    products = [(f, g) for f in range(4) for g in range(f, 4)]
    nodes = [(j, k) for j in range(n) for k in range(j, n)]
    kk = np.array([[[k1[i, f, j] * k1[i, g, k] + (f != g) * k1[i, g, j] * k1[i, f, k] for j, k in nodes]
                    for f, g in products] for i in range(n - 1)])
    if not np.allclose(np.einsum("bm,bmj->bj", phi, k1[interval]), basis, rtol=0, atol=1e-6):
        raise ValueError("the calibration basis is not the spline of gwsl.calibration at the centres of the bins")
    return phi, np.searchsorted(interval, np.arange(n)), k1, kk


ANGLES = {"IMRPhenomXPHM": 0, "IMRPhenomXPHM_SpinTaylor": 1}    # the waveform attribute of the precessing kernel
PRUNE = 40.0               # the calibration term is computed at the phases within this of the largest ln L (precessing.h)
SPINTAYLOR_TOLERANCE = 1e-6
# Where the SpinTaylor angles take the end of their inspiral angles (xphm_st.h): "root", the last time sample before the
# root of LAL's energy test, as the reference code (the default); "lal", LAL's last sample, from LAL's own integration
# of the end of the inspiral (the high-precision option, some ten times slower for the heaviest sources)
SPINTAYLOR_END = {"root": 0, "lal": 1}


def precessing_binned_likelihood(fd, detectors, trigger_time, f_ref, fiducial, waveform="IMRPhenomXPHM",
                                 calibration=None, f_min=None, spintaylor_end="root", **relbin):
    """The likelihood of ``gwsl.relbin.precessing_binned_likelihood`` with ``single=True`` (and the same arguments, in
    ``relbin``) as a compiled kernel, with the precession angles of the multiple-scale analysis (``IMRPhenomXPHM``) or of
    the SpinTaylor equations (``IMRPhenomXPHM_SpinTaylor``, with the lowest frequency ``f_min`` of the data, by default
    that of ``fd``, and the end of the inspiral angles of ``spintaylor_end``, see ``SPINTAYLOR_END``). The summary data
    are those of the JAX likelihood."""
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata import QNMData_fdamp, QNMData_fRD

    from ..relbin import precessing_binned_likelihood as jax_likelihood

    if waveform not in ANGLES:
        raise NotImplementedError(f"no compiled likelihood for {waveform}")
    if waveform == "IMRPhenomXPHM_SpinTaylor" and "pieces" not in relbin:     # the summary data of the same waveform
        f_lo = float(fd.f[0] if f_min is None else f_min)
        relbin["pieces"] = spintaylor_pieces(f_lo, float(fd.df), float(fd.f[-1]), end=spintaylor_end)
    jax_l = jax_likelihood(fd, detectors, trigger_time, f_ref, fiducial, single=True, calibration=calibration, **relbin)
    s = jax_l.summary
    f_e, dets = np.asarray(s["f_edges"], float), s["detectors"]
    n_det, n_edges = len(dets), len(f_e)
    h_0, nonzero = s["h_0"], s["nonzero"]
    geometry, weights, a, b = [], [], {k: [] for k in ("A0", "A1")}, {k: [] for k in ("B0", "B1", "B2")}
    for det in dets:
        x = s["data"][det.name]
        geometry.append(np.concatenate([det.tensor.ravel(), det.vertex, [x["t"]]]))
        w = np.where(nonzero, x["kappa"] / (np.where(nonzero, h_0, 1.0) * x["c"]), 0.0)          # (5, n_edges)
        weights.append(w)
        for k, v in a.items():
            v.append(np.asarray(x[k]))
        for k, v in b.items():
            v.append(np.asarray(x[k]))
    pairs = lambda z: np.stack([np.real(z), np.imag(z)], -1)
    doubles = np.concatenate([f_e, np.concatenate(geometry), pairs(np.stack(weights)).ravel()])
    n_nodes, n_bins = 0, n_edges - 1
    phi, ranges, k1, kk, variances = (np.zeros((n_det, n_bins, 4)),) + (np.zeros(0),) * 4
    if s["calibration"] is not None:
        tables = [_spline_tables(f_e, calibration[det.name]["f"], s["calibration"][det.name][0]) for det in dets]
        phi, ranges = np.stack([t[0] for t in tables]), np.stack([t[1] for t in tables])
        k1, kk = tables[0][2], tables[0][3]
        variances = np.stack([s["calibration"][det.name][1] for det in dets])
        n_nodes = k1.shape[-1]
    linear_free = jax_l.linear_free
    floats = np.concatenate([np.diff(f_e).astype(np.float32), *(pairs(np.stack(v)).ravel() for v in a.values()),
                             *(pairs(np.stack(v)).ravel() for v in b.values()), phi.ravel(), ranges.ravel(),
                             k1.ravel(), kk.ravel(), variances.ravel(),
                             np.asarray(linear_free["f_edges"], np.float32), np.asarray(linear_free["phase"], np.float32),
                             _edge_weights(linear_free)])
    arrays = [np.ascontiguousarray(doubles, np.float64).view(np.uint32), np.ascontiguousarray(floats, np.float32),
              np.ascontiguousarray(QNMData_fRD, np.float32), np.ascontiguousarray(QNMData_fdamp, np.float32)]
    f_32 = np.asarray(linear_free["f_edges"], np.float32)
    attributes = {"n_detectors": np.int32(n_det), "n_edges": np.int32(n_edges), "n_nodes": np.int32(n_nodes),
                  "n_phase": np.int32(s["n_phase"]), "waveform": np.int32(ANGLES[waveform]), "f_ref": float(f_ref),
                  "gmst": float(s["gmst"]), "f_min": float(fd.f[0] if f_min is None else f_min),
                  "delta_f": float(fd.df), "f_top": float(f_e[-1]), "tol": SPINTAYLOR_TOLERANCE,
                  "spintaylor_end": np.int32(SPINTAYLOR_END[spintaylor_end]),
                  "df": np.float32(f_32[1] - f_32[0]), "prune": np.float32(PRUNE),
                  "calibration_shift_max": np.float32(CALIBRATION_SHIFT_MAX), "shift_max": np.float32(SHIFT_MAX)}
    return CompiledPrecessingLikelihood(arrays, attributes, n_edges - 1, linear_free)


def spintaylor_pieces(f_min, delta_f, f_top, tolerance=SPINTAYLOR_TOLERANCE, end="root"):
    """The modes of IMRPhenomXPHM with the SpinTaylor angles (and LAL's MSA fallback) from the compiled waveform on the
    CPU (``xphm_st.h``), for the summary data of the fiducial: a function of the physical parameters, the frequencies and
    f_ref that returns h, t_plus and t_cross as ``gwsl.xphm.mode_pieces`` (the ``pieces`` of
    ``gwsl.relbin.precessing_binned_likelihood``). end: the end of the inspiral angles (``SPINTAYLOR_END``)."""
    from ..prior import component_masses, lal_frame_spins

    if not available("cpu"):
        raise RuntimeError("the kernel for the CPU is not built (see scripts/build_kernels.sh)")
    lib = ctypes.cdll.LoadLibrary(str(library("cpu")))
    entry = lib.gwsl_xphm_st_pieces
    entry.restype = ctypes.c_int
    settings = np.asarray([f_min, delta_f, f_top, tolerance, SPINTAYLOR_END[end]], float)
    pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)

    def pieces(p, f, f_ref):
        iota, chi_1, chi_2 = (np.asarray(x, float) for x in lal_frame_spins(p, f_ref))
        m_1, m_2 = (float(x) for x in component_masses(p["M_c"], p["q"]))
        params = np.ascontiguousarray(np.concatenate([[m_1, m_2], chi_1, chi_2, [1.0, float(iota)]]), float)
        f = np.ascontiguousarray(np.asarray(f, float))
        out = np.empty((3, 5, len(f), 2))
        ok = np.empty(1, np.int32)
        if entry(ctypes.c_int(1), pointer(params), ctypes.c_int(len(f)), pointer(f), ctypes.c_double(f_ref),
                 pointer(settings), pointer(out), pointer(ok)) != 0:
            raise RuntimeError("the SpinTaylor pieces kernel failed")
        if not ok[0]:      # the kernel then gives zeros, which relative binning cannot divide by
            raise RuntimeError(f"no SpinTaylor waveform for the fiducial {p}")
        z = out[..., 0] + 1j * out[..., 1]
        return z[0], z[1], z[2]

    return pieces

def spintaylor_pieces_many(f_min, delta_f, f_top, tolerance=SPINTAYLOR_TOLERANCE, end="root"):
    """As ``spintaylor_pieces``, for many sources at once: a function of params (n, 10), m_1, m_2 [solar masses],
    chi_1, chi_2 (LAL's frame), d_L [Mpc] and iota, of the frequencies and of f_ref, that returns h, t_plus and t_cross
    (n, 3, 5 modes, n_f) and whether each source has a waveform (n,)."""
    if not available("cpu"):
        raise RuntimeError("the kernel for the CPU is not built (see scripts/build_kernels.sh)")
    lib = ctypes.cdll.LoadLibrary(str(library("cpu")))
    entry = lib.gwsl_xphm_st_pieces
    entry.restype = ctypes.c_int
    settings = np.asarray([f_min, delta_f, f_top, tolerance, SPINTAYLOR_END[end]], float)
    pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)

    def pieces(params, f, f_ref):
        params = np.ascontiguousarray(params, float)
        f = np.ascontiguousarray(np.asarray(f, float))
        out = np.empty((len(params), 3, 5, len(f), 2))
        ok = np.empty(len(params), np.int32)
        if entry(ctypes.c_int(len(params)), pointer(params), ctypes.c_int(len(f)), pointer(f), ctypes.c_double(f_ref),
                 pointer(settings), pointer(out), pointer(ok)) != 0:
            raise RuntimeError("the SpinTaylor pieces kernel failed")
        return out[..., 0] + 1j * out[..., 1], ok.astype(bool)

    return pieces
