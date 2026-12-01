"""The binned likelihood as compiled kernels for the CPU and the GPU.

The likelihood of the seventh rung (``gwsl.relbin.float32_binned_likelihood`` with the calibration marginal of
``gwsl.calibration``, and the linear-free time shift of ``gwsl.coordinates``) is written in C++ (``phenomd.h``,
``likelihood.h``) and called from JAX as an XLA custom call, with one handler for the CPU (``cpu.cc``, the points
spread over threads with OpenMP) and one for the GPU (``cuda.cu``, a warp of 32 threads for each point). The same
source computes a point on either device; it follows the JAX likelihood term by term, in single precision.

A call takes the parameters of a set of points and returns the log likelihood of each, together with its linear-free
time shift, which needs the phase of the waveform at the edges of the bins and so is computed with the likelihood
rather than separately (see ``CompiledLikelihood.with_shift``).

The kernels are built into shared libraries next to this file (see ``gwsl.kernels.build``); ``available`` tells
whether the library of a platform is there.
"""
import ctypes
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
HANDLERS = {"cpu": "gwsl_likelihood_cpu", "CUDA": "gwsl_likelihood_cuda"}
TARGET = "gwsl_likelihood"
_registered = set()


def library(platform):
    """The path of the shared library of a platform ("cpu" or "CUDA")."""
    return Path(__file__).parent / LIBRARIES[platform]


def available(platform):
    """Whether the kernel of a platform ("cpu" or "CUDA") has been built."""
    return library(platform).exists()


def register():
    """Register the kernels that have been built with XLA (once)."""
    for platform, handler in HANDLERS.items():
        if platform in _registered or not available(platform):
            continue
        lib = ctypes.cdll.LoadLibrary(str(library(platform)))
        jax.ffi.register_ffi_target(TARGET, jax.ffi.pycapsule(getattr(lib, handler)), platform=platform)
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

    def __init__(self, arrays, attributes, n_bins, linear_free):
        register()
        self.arrays, self.attributes, self.n_bins, self.linear_free = arrays, attributes, n_bins, linear_free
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
