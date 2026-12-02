"""The binned likelihood as compiled kernels for the CPU and the GPU.

The likelihood of the seventh rung (``gwsl.relbin.float32_binned_likelihood`` with the calibration marginal of
``gwsl.calibration``, and the linear-free time shift of ``gwsl.coordinates``) is written in C++ (``phenomd.h``,
``likelihood.h``) and called from JAX as an XLA custom call, with one handler for the CPU (``cpu.cc``, the points
spread over threads with OpenMP) and one for the GPU (``cuda.cu``, a warp of 32 threads for each point). The same
source computes a point on either device; it follows the JAX likelihood term by term, in single precision.

A call takes the parameters of a set of points and returns the log likelihood of each, together with its linear-free
time shift, which needs the phase of the waveform at the edges of the bins and so is computed with the likelihood
rather than separately (see ``CompiledLikelihood.with_shift``).

The density of the samplers and their stages are compiled too (``chart.h``, ``density.h``, ``de.h``, ``latent.h``), for
the aligned-spin waveforms and, on the CPU, for IMRPhenomXPHM with the angles of the multiple-scale analysis or of the
SpinTaylor equations (``precessing.h`` and ``xphm/``, with ``precessing_binned_likelihood``).

The kernels are built into shared libraries next to this file (see ``gwsl.kernels.build``); ``available`` tells
whether the library of a platform is there.
"""
import ctypes
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..calibration import SHIFT_MAX as CALIBRATION_SHIFT_MAX
from ..coordinates import SHIFT_MAX
from ..relbin import EPSILON, single_precision_tables

WAVEFORMS = {"IMRPhenomD": 0, "IMRPhenomD_NRTidalv2": 1}    # the waveform attribute of the kernel
PARAMETERS = ["M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2", "d_L", "iota", "ra", "dec", "psi", "t_c"]
LIBRARIES = {"cpu": "libgwsl_cpu.so", "CUDA": "libgwsl_cuda.so"}
HANDLERS = {"cpu": {"gwsl_likelihood": "gwsl_likelihood_cpu", "gwsl_density": "gwsl_density_cpu",
                    "gwsl_de_stage": "gwsl_de_stage_cpu", "gwsl_latent_stage": "gwsl_latent_stage_cpu",
                    "gwsl_precessing_density": "gwsl_precessing_density_cpu",
                    "gwsl_precessing_de_stage": "gwsl_precessing_de_stage_cpu",
                    "gwsl_precessing_latent_stage": "gwsl_precessing_latent_stage_cpu"},
            "CUDA": {"gwsl_likelihood": "gwsl_likelihood_cuda", "gwsl_de_stage": "gwsl_de_stage_cuda",
                     "gwsl_density": "gwsl_density_cuda", "gwsl_latent_stage": "gwsl_latent_stage_cuda",
                     "gwsl_precessing_density": "gwsl_precessing_density_cuda",
                     "gwsl_precessing_latent_stage": "gwsl_precessing_latent_stage_cuda"}}
TARGET = "gwsl_likelihood"
_registered = set()


def library(platform):
    """The path of the shared library of a platform ("cpu" or "CUDA"): next to this file, or in the folder of the
    environment variable GWSL_KERNEL_DIR (for development builds)."""
    return Path(os.environ.get("GWSL_KERNEL_DIR", Path(__file__).parent)) / LIBRARIES[platform]


def available(platform):
    """Whether the kernel of a platform ("cpu" or "CUDA") has been built."""
    return library(platform).exists()


def register():
    """Register the kernels that have been built with XLA (once)."""
    for platform, handlers in HANDLERS.items():
        if platform in _registered or not available(platform):
            continue
        lib = ctypes.cdll.LoadLibrary(str(library(platform)))
        for target, handler in handlers.items():
            if hasattr(lib, handler):
                jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(lib, handler)), platform=platform)
        _registered.add(platform)


def _edge_weights(linear_free):
    """The weight of each edge in the linear-free shift times 2 pi: the shift is the slope of the weighted
    least-squares fit of the phase difference at the centres of the bins, sum_b w_b x_b (dphi_b + dphi_b+1) / 2, with
    w_b x_b = weight_b (f_b - mean f) / sum_b weight_b (f_b - mean f)^2, which is a sum over the edges."""
    w = np.asarray(linear_free["weights"], float)
    w = w / w.sum()
    x = np.asarray(linear_free["f_centres"], float)
    x_c = x - np.sum(w * x)
    per_bin = w * x_c / np.sum(w * x_c ** 2)
    out = np.zeros(len(per_bin) + 1)
    out[:-1] += 0.5 * per_bin
    out[1:] += 0.5 * per_bin
    return out


class CompiledLikelihood:
    """The binned likelihood of a fiducial as a compiled kernel (see ``binned_likelihood``).

    Called with a dictionary of physical parameters (scalars, or arrays under ``jax.vmap``), it returns the log
    likelihood, like the functions of ``gwsl.relbin``. ``with_shift`` takes the parameters with the arrival time
    before the linear-free shift, and returns the log likelihood at the shifted time together with the shift.
    """

    prefix = "gwsl"                 # the handlers of the density and the stages: gwsl_density, gwsl_de_stage, ...

    def __init__(self, arrays, attributes, n_bins, linear_free):
        register()
        self.arrays, self.attributes, self.n_bins, self.linear_free = arrays, attributes, n_bins, linear_free
        self.stage_attributes = {**attributes, "shift_max": np.float32(SHIFT_MAX)}
        self._plain = self._point(0.0)
        self._shifted = self._point(SHIFT_MAX)

    def _call(self, points, shift_max):
        out = jax.ShapeDtypeStruct((points.shape[0],), jnp.float32)
        call = jax.ffi.ffi_call(TARGET, (out, out), vmap_method="sequential")
        return call(points, *self.arrays, **self.attributes, shift_max=np.float32(shift_max))

    def _point(self, shift_max):
        """The likelihood of one point as a function of its parameters (12,), such that ``jax.vmap`` makes it one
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
        """The parameters of a point as the row of the kernel (the deformabilities are zero for black holes)."""
        dtype = jnp.result_type(*p.values())
        return jnp.stack([jnp.asarray(p.get(k, 0.0), jnp.float32) for k in PARAMETERS]), dtype

    def __call__(self, p):
        x, dtype = self._vector(p)
        return self._plain(x)[0].astype(dtype)

    def with_shift(self, p):
        x, dtype = self._vector(p)
        log_l, shift = self._shifted(x)
        return log_l.astype(dtype), shift.astype(dtype)


def binned_likelihood(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon=EPSILON, df_max=None,
                      waveform="IMRPhenomD", calibration=None):
    """The likelihood of ``gwsl.relbin.float32_binned_likelihood`` (with the same arguments) as a compiled kernel, on
    the platform on which JAX runs it, for the waveforms of ``WAVEFORMS``."""
    if waveform not in WAVEFORMS:
        raise NotImplementedError(f"no compiled likelihood for {waveform}")
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata import QNMData_fdamp, QNMData_fRD

    t = single_precision_tables(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon, df_max, waveform,
                                calibration)
    a_0 = t["a_0"]
    edges = np.stack([t["f_edges"], np.where(a_0 > 0, 1 / np.where(a_0 > 0, a_0, 1), 0), t["phi_0"],
                      _edge_weights(t["linear_free"])], axis=1)
    bins = np.stack([np.stack([y["A0"].real, y["A0"].imag, y["A1"].real, y["A1"].imag, y["B0"], y["B1"], y["B2"]],
                              axis=1) for y in (t["bins"][det] for det in detectors)])
    geometry = np.stack([np.concatenate([d.tensor.ravel(), d.vertex, [t["t_0"][d.name]]]) for d in t["detectors"]])
    n_bins, n_det = len(t["widths"]), len(detectors)
    if calibration is None:
        basis, variances = np.zeros((n_det, n_bins, 0)), np.zeros((n_det, 2, 0))
    else:
        basis = np.stack(t["bases"])
        variances = t["sigma2"].reshape(n_det, 2, -1)
    arrays = [np.ascontiguousarray(a, np.float32) for a in
              (edges, t["widths"], bins, geometry, basis, variances, QNMData_fRD, QNMData_fdamp)]
    f_e = t["f_edges"]
    attributes = {"f_ref": np.float32(f_ref), "df": np.float32(f_e[1] - f_e[0]), "gmst": np.float32(t["gmst"]),
                  "inv_scale": np.float32(1 / t["scale"]), "calibration_shift_max": np.float32(CALIBRATION_SHIFT_MAX),
                  "waveform": np.int32(WAVEFORMS[waveform])}
    return CompiledLikelihood(arrays, attributes, n_bins, t["linear_free"])


def exact_likelihood(fd, detectors, trigger_time, f_ref, calibration, waveform="IMRPhenomD"):
    """The likelihood of ``gwsl.likelihood.calibrated_likelihood`` (with the same arguments) on the CPU in double
    precision (``exact.h``), for the refits of the fiducial: a function of a dict of arrays of the parameters of the
    candidates that returns their log likelihoods (a NumPy array). None where the kernel has not been built or the
    calibration splines do not have the number of nodes of the kernel."""
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata import QNMData_fdamp, QNMData_fRD

    from ..calibration import calibrated, spline_basis, variances
    from ..detectors import detector, sidereal_time

    if waveform not in WAVEFORMS or not available("cpu"):
        return None
    if any(len(calibration[d]["f"]) != EXACT_NODES for d in detectors):
        return None
    fd = calibrated(fd, calibration)
    f = np.ascontiguousarray(fd.f, float)
    weight = np.stack([4 * fd.df / np.asarray(fd.psd[d], float) for d in detectors])
    data = np.stack([np.conj(np.asarray(fd.data[d])) * w for d, w in zip(detectors, weight, strict=True)])
    data = np.ascontiguousarray(np.stack([data.real, data.imag], axis=-1))
    basis = np.ascontiguousarray(np.stack([spline_basis(fd.f, calibration[d]["f"]) for d in detectors]), float)
    geometry = np.ascontiguousarray(np.stack([np.concatenate([detector(d).tensor.ravel(), detector(d).vertex])
                                              for d in detectors]), float)
    sigma2 = np.ascontiguousarray(variances(calibration, detectors), float)
    qnm = [np.ascontiguousarray(q, np.float32) for q in (QNMData_fRD, QNMData_fdamp)]
    keys = EXACT_KEYS[waveform]
    lib = ctypes.cdll.LoadLibrary(str(library("cpu")))
    entry = lib.gwsl_exact_log_likelihood
    entry.restype = ctypes.c_int
    pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    fixed = (ctypes.c_int(len(f)), ctypes.c_int(len(detectors)), ctypes.c_int(EXACT_NODES), pointer(f),
             pointer(data), pointer(weight), pointer(basis), pointer(geometry), pointer(sigma2),
             ctypes.c_double(fd.df), ctypes.c_double(f_ref), ctypes.c_double(trigger_time - fd.t_start),
             ctypes.c_double(sidereal_time(trigger_time)), ctypes.c_double(CALIBRATION_SHIFT_MAX),
             pointer(qnm[0]), pointer(qnm[1]), ctypes.c_int(len(qnm[0])),
             ctypes.c_int(waveform == "IMRPhenomD_NRTidalv2"))

    def log_likelihood(p):
        candidates = np.ascontiguousarray(np.stack([np.asarray(p[k], float) for k in keys], axis=-1))
        out = np.empty(len(candidates))
        status = entry(*fixed, ctypes.c_int(len(candidates)), ctypes.c_int(len(keys)), pointer(candidates),
                       pointer(out))
        if status != 0:
            raise RuntimeError("the exact likelihood kernel failed")
        return out

    return log_likelihood


EXACT_NODES = 10
EXACT_KEYS = {"IMRPhenomD": ["M_c", "q", "chi_1", "chi_2", "d_L", "iota", "ra", "dec", "psi", "t_c"],
              "IMRPhenomD_NRTidalv2": ["M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2", "d_L", "iota", "ra",
                                       "dec", "psi", "t_c"]}


EXACT_PRUNE = 50.0      # the calibration term of the exact likelihood at the phases within this of the largest ln L


def exact_precessing_likelihood(fd, detectors, trigger_time, f_ref, calibration, waveform="IMRPhenomXPHM",
                                prune=EXACT_PRUNE):
    """The likelihood of ``gwsl.likelihood.precessing_likelihood`` with the calibration marginal (the same arguments)
    on the CPU in double precision (``exact.h``), for the refits of the fiducial, as the reference design's CPU refit
    computes it: with the SpinTaylor angles for ``IMRPhenomXPHM-SpinTaylor`` (or ``IMRPhenomXPHM_SpinTaylor``), the
    calibration term at the phases within ``prune`` of the largest ln L. A function of a dict of arrays of the
    parameters of ``gwsl.likelihood.precessing_likelihood`` that returns their log likelihoods (a NumPy array); None
    where the kernel has not been built or the calibration splines do not have the number of nodes of the kernel."""
    from ..calibration import calibrated, spline_basis, variances
    from ..detectors import detector, sidereal_time
    from ..likelihood import N_PHASE
    from ..prior import component_masses, lal_frame_spins

    if not available("cpu") or any(len(calibration[d]["f"]) != EXACT_NODES for d in detectors):
        return None
    f_lo, f_top = float(fd.f[0]), float(fd.f[-1])
    fd = calibrated(fd, calibration)
    f = np.ascontiguousarray(fd.f, float)
    weight = np.stack([4 * fd.df / np.asarray(fd.psd[d], float) for d in detectors])
    data = np.stack([np.conj(np.asarray(fd.data[d])) * w for d, w in zip(detectors, weight, strict=True)])
    data = np.ascontiguousarray(np.stack([data.real, data.imag], axis=-1))
    basis = np.ascontiguousarray(np.stack([spline_basis(fd.f, calibration[d]["f"]) for d in detectors]), float)
    geometry = np.ascontiguousarray(np.stack([np.concatenate([detector(d).tensor.ravel(), detector(d).vertex])
                                              for d in detectors]), float)
    sigma2 = np.ascontiguousarray(variances(calibration, detectors), float)
    settings = np.asarray([f_lo, fd.df, f_top, SPINTAYLOR_TOLERANCE], float)
    lib = ctypes.cdll.LoadLibrary(str(library("cpu")))
    entry = lib.gwsl_exact_precessing_log_likelihood
    entry.restype = ctypes.c_int
    pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    fixed = (ctypes.c_int(len(f)), ctypes.c_int(len(detectors)), ctypes.c_int(EXACT_NODES), pointer(f), pointer(data),
             pointer(weight), pointer(basis), pointer(geometry), pointer(sigma2), ctypes.c_double(fd.df),
             ctypes.c_double(f_ref), ctypes.c_double(trigger_time - fd.t_start),
             ctypes.c_double(sidereal_time(trigger_time)), ctypes.c_double(CALIBRATION_SHIFT_MAX),
             ctypes.c_int(waveform != "IMRPhenomXPHM"), pointer(settings), ctypes.c_int(N_PHASE),
             ctypes.c_double(prune))

    @jax.jit
    def source(p):          # m_1, m_2, the spins in LAL's frame and iota of each candidate
        iota, chi_1, chi_2 = jax.vmap(lambda q: lal_frame_spins(q, f_ref))(p)
        m_1, m_2 = component_masses(p["M_c"], p["q"])
        return jnp.concatenate([m_1[:, None], m_2[:, None], chi_1, chi_2, iota[:, None]], axis=1)

    def log_likelihood(p):
        keys = ("M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn")
        frame = np.asarray(source({k: jnp.asarray(np.asarray(p[k], float)) for k in keys}), float)
        extrinsic = np.stack([np.asarray(p[k], float) for k in ("d_L", "ra", "dec", "psi", "t_c")], axis=1)
        candidates = np.ascontiguousarray(np.concatenate([frame, extrinsic], axis=1))
        out = np.empty(len(candidates))
        if entry(*fixed, ctypes.c_int(len(candidates)), pointer(candidates), pointer(out)) != 0:
            raise RuntimeError("the exact likelihood kernel failed")
        return out

    return log_likelihood



class CompiledPrecessingLikelihood:
    """The likelihood of ``gwsl.relbin.precessing_binned_likelihood`` (with ``single=True``) as a compiled kernel, for
    the density and the stages of the compiled samplers (``precessing.h``). It is not called from JAX on its own:
    ``density``, ``de_nested_sampling`` and ``latent_nested_sampling`` take it in place of a ``CompiledLikelihood``."""

    prefix = "gwsl_precessing"

    def __init__(self, arrays, stage_attributes, n_bins, linear_free):
        register()
        self.arrays, self.stage_attributes, self.n_bins, self.linear_free = arrays, stage_attributes, n_bins, linear_free


def _spline_tables(f_edges, f_nodes, basis):
    """The calibration spline of a detector at the centres of the bins as the kernel takes it: the 4 functions phi of
    the place of each bin in its interval of the spline, the first bin of each interval (and the end of the last), and
    K1, KK such that the spline is S_bj = sum_m phi_bm K1[i][m][j] and S_bj S_bk = sum_(m <= m') phi_bm phi_bm'
    KK[i][mm'][jk] (pairs j <= k), checked against the basis of the JAX likelihood."""
    from ..calibration import _node_matrix

    n = len(f_nodes)
    centres = 0.5 * (f_edges[1:] + f_edges[:-1])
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


def precessing_binned_likelihood(fd, detectors, trigger_time, f_ref, fiducial, waveform="IMRPhenomXPHM",
                                 calibration=None, f_min=None, **relbin):
    """The likelihood of ``gwsl.relbin.precessing_binned_likelihood`` with ``single=True`` (and the same arguments, in
    ``relbin``) as a compiled kernel, with the precession angles of the multiple-scale analysis (``IMRPhenomXPHM``) or of
    the SpinTaylor equations (``IMRPhenomXPHM_SpinTaylor``, with the lowest frequency ``f_min`` of the data, by default
    that of ``fd``). The summary data are those of the JAX likelihood."""
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata import QNMData_fdamp, QNMData_fRD

    from ..relbin import precessing_binned_likelihood as jax_likelihood

    if waveform not in ANGLES:
        raise NotImplementedError(f"no compiled likelihood for {waveform}")
    if waveform == "IMRPhenomXPHM_SpinTaylor" and "pieces" not in relbin:     # the summary data of the same waveform
        f_lo = float(fd.f[0] if f_min is None else f_min)
        relbin["pieces"] = spintaylor_pieces(f_lo, float(fd.df), float(fd.f[-1]))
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
                  "df": np.float32(f_32[1] - f_32[0]), "prune": np.float32(PRUNE),
                  "calibration_shift_max": np.float32(CALIBRATION_SHIFT_MAX), "shift_max": np.float32(SHIFT_MAX)}
    return CompiledPrecessingLikelihood(arrays, attributes, n_edges - 1, linear_free)


def spintaylor_pieces(f_min, delta_f, f_top, tolerance=SPINTAYLOR_TOLERANCE):
    """The modes of IMRPhenomXPHM with the SpinTaylor angles (and LAL's MSA fallback) from the compiled waveform on the
    CPU (``xphm_st.h``), for the summary data of the fiducial: a function of the physical parameters, the frequencies and
    f_ref that returns h, t_plus and t_cross as ``gwsl.xphm.mode_pieces`` (the ``pieces`` of
    ``gwsl.relbin.precessing_binned_likelihood``)."""
    from ..prior import component_masses, lal_frame_spins

    if not available("cpu"):
        raise RuntimeError("the kernel for the CPU is not built (see gwsl.kernels.build)")
    lib = ctypes.cdll.LoadLibrary(str(library("cpu")))
    entry = lib.gwsl_xphm_st_pieces
    entry.restype = ctypes.c_int
    settings = np.asarray([f_min, delta_f, f_top, tolerance], float)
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
        z = out[..., 0] + 1j * out[..., 1]
        return z[0], z[1], z[2]

    return pieces


CHART_SIZE = 62
MAX_DIMENSIONS = 14


def chart_array(coordinates, box):
    """The chart of the compiled density (``chart.h``): the box of the cube and the prior, as a flat array, for the
    sampling coordinates of a waveform (a ``gwsl.coordinates.SamplingCoordinates``)."""
    from ..prior import PrecessingPrior, TidalPrior

    prior = coordinates.prior
    tidal, precessing = isinstance(prior, TidalPrior), isinstance(prior, PrecessingPrior)
    keys = list(coordinates.sampled)
    lo = np.zeros(MAX_DIMENSIONS)
    width = np.ones(MAX_DIMENSIONS)
    lo[: len(keys)] = [box[k][0] for k in keys]
    width[: len(keys)] = [box[k][1] - box[k][0] for k in keys]
    b = prior.bounds
    if tidal:
        log_constant = -prior.log_norm
        t, t_c, basis, vertex = prior.box["t_c"], b.t_c, np.eye(3), np.zeros(3)
        ra, dec, lambda_max = prior.ra, prior.dec, prior.lambda_max
    else:
        log_constant = (-prior.log_norm_M_c - prior.log_norm_q - prior.log_norm_d_L - np.log(2 * np.pi)
                        - np.log(np.pi) - prior.log_norm_t)
        if precessing:          # the magnitudes, phi_12 and phi_jl; the sines of the angles go with the point
            log_constant += -2 * np.log(b.a_max) - 2 * np.log(2 * np.pi)
        else:                   # the sines of the inclination and of the zenith, with their factors of 1 / 2
            log_constant += -2 * np.log(2)
        t, t_c, basis, vertex = prior.box["t_det"], b.t_c, prior.basis, prior.first.vertex
        ra = dec = lambda_max = 0.0
    weights = np.zeros(3)
    weights[: len(coordinates.weights)] = list(coordinates.weights.values())
    out = np.concatenate([[float(tidal), float(precessing), len(keys)], lo, width,
                          [np.sum(np.log(width[: len(keys)])), log_constant, b.a_max, *b.M_c, b.q_min, *b.d_L, *t, *t_c,
                           lambda_max], np.asarray(basis).ravel(), [coordinates.gmst, ra, dec], vertex, weights])
    assert len(out) == CHART_SIZE
    return out.astype(np.float32)


def density(likelihood, coordinates, box):
    """The density ln(L pi V) on the unit cube of a box of the sampling coordinates, as the samplers use it (see
    ``gwsl.de.nested_run``), computed by the compiled kernel: a function of points (n, d). ``likelihood`` is a
    ``CompiledLikelihood`` or a ``CompiledPrecessingLikelihood``."""
    register()
    chart = chart_array(coordinates, box)

    def call(u):
        out = jax.ShapeDtypeStruct((u.shape[0],), jnp.float32)
        return jax.ffi.ffi_call(f"{likelihood.prefix}_density", out, vmap_method="sequential")(
            jnp.asarray(u, jnp.float32), chart, *likelihood.arrays, **likelihood.stage_attributes)

    return call


def de_nested_sampling(likelihood, coordinates, box, n_live=2048, n_delete=512, n_steps=112, seed=1, dlogz=0.1,
                       max_iter=1000, log=None, **_):
    """The sampler of ``gwsl.de.de_nested_sampling`` (in single precision) with its whole loop compiled for the
    device (``de.h``): one call of the kernel runs the stage, from the initial live points to the stopping rule, and
    returns the dead points. ``likelihood`` is a ``CompiledLikelihood`` or a ``CompiledPrecessingLikelihood``; the
    other arguments are those of ``gwsl.de.de_nested_sampling``."""
    from ..de import nested_run

    register()
    chart = chart_array(coordinates, box)
    batched_density = density(likelihood, coordinates, box)
    d = len(coordinates.sampled)

    def make(_, __):
        def run(key, u, logl, log_x0):
            words = jax.random.key_data(key).astype(jnp.uint32).ravel()[:2]
            shapes = (jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((n_live, d), jnp.float32),
                      jax.ShapeDtypeStruct((n_live,), jnp.float32),
                      jax.ShapeDtypeStruct((max_iter * n_delete, d), jnp.float32),
                      jax.ShapeDtypeStruct((max_iter * n_delete,), jnp.float32))
            it, live_u, live_l, dead_u, dead_l = jax.ffi.ffi_call(f"{likelihood.prefix}_de_stage", shapes)(
                u, logl, jnp.reshape(log_x0, (1,)).astype(jnp.float32), words, chart, *likelihood.arrays,
                **likelihood.stage_attributes, n_delete=np.int32(n_delete), n_steps=np.int32(n_steps),
                max_iter=np.int32(max_iter), dlogz=np.float32(dlogz))
            return it[0], live_u, live_l, dead_u, dead_l

        return jax.jit(run), jax.jit(batched_density)

    settings = {"sampler": "differential evolution, compiled", "n_steps": n_steps}
    return nested_run(make, likelihood, coordinates, box, n_live, n_delete, seed, dlogz, max_iter, jnp.float32, False,
                      log, settings)


def latent_nested_sampling(likelihood, coordinates, box, n_live=2048, n_delete=1024, head="M", block="IGGGG",
                           n_blocks=4, adapt=None, n_candidates=8, width=2.0, rscale=1.0, n_modes=4, mode_keys=None,
                           mirrors=True, seed=1, dlogz=0.1, max_iter=1000, log=None, **_):
    """The sampler of ``gwsl.latent.latent_nested_sampling`` (in single precision) with its whole loop compiled
    (``latent.h``): one call of the kernel runs the stage. The arguments are those of
    ``gwsl.latent.latent_nested_sampling``; ``likelihood`` is a ``CompiledLikelihood`` or a
    ``CompiledPrecessingLikelihood``."""
    from ..coordinates import mirror_planes
    from ..de import nested_run

    register()
    chart = chart_array(coordinates, box)
    batched_density = density(likelihood, coordinates, box)
    keys = list(coordinates.sampled)
    d = len(keys)
    mask = sum(1 << i for i, k in enumerate(keys) if mode_keys is None or k in mode_keys)
    planes = np.zeros((0, 4))
    if mirrors and "zenith" in keys:
        planes = mirror_planes(list(coordinates.weights), list(coordinates.weights.values()))
    planes = np.ascontiguousarray(planes, np.float32).reshape(-1, 4)
    a = adapt or {}

    def make(_, __):
        def run(key, u, logl, log_x0):
            words = jax.random.key_data(key).astype(jnp.uint32).ravel()[:2]
            shapes = (jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((n_live, d), jnp.float32),
                      jax.ShapeDtypeStruct((n_live,), jnp.float32),
                      jax.ShapeDtypeStruct((max_iter * n_delete, d), jnp.float32),
                      jax.ShapeDtypeStruct((max_iter * n_delete,), jnp.float32))
            it, live_u, live_l, dead_u, dead_l = jax.ffi.ffi_call(f"{likelihood.prefix}_latent_stage", shapes)(
                u, logl, jnp.reshape(log_x0, (1,)).astype(jnp.float32), words, chart, planes, *likelihood.arrays,
                **likelihood.stage_attributes, n_delete=np.int32(n_delete),
                n_candidates=np.int32(n_candidates), n_modes=np.int32(n_modes), n_blocks=np.int32(n_blocks),
                max_iter=np.int32(max_iter), mode_mask=np.int32(mask), adapt=np.int32(adapt is not None),
                width=np.float32(width), rscale=np.float32(rscale), dlogz=np.float32(dlogz),
                initial_blocks=np.float32(a.get("initial_blocks", n_blocks)), min_blocks=np.float32(a.get("min_blocks", 1)),
                target=np.float32(a.get("target", 1.0)), smooth=np.float32(a.get("smooth", 0.2)),
                factor=np.float32(a.get("factor", 1.25)), head=head, block=block)
            return it[0], live_u, live_l, dead_u, dead_l

        return jax.jit(run), jax.jit(batched_density)

    settings = {"sampler": "latent slice, compiled", "head": head, "block": block, "n_blocks": n_blocks,
                "adapt": adapt, "n_candidates": n_candidates, "width": width, "rscale": rscale, "n_modes": n_modes,
                "mode_keys": mode_keys, "mirrors": bool(len(planes))}
    return nested_run(make, likelihood, coordinates, box, n_live, n_delete, seed, dlogz, max_iter, jnp.float32, False,
                      log, settings)
