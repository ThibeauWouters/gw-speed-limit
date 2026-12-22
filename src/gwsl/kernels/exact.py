"""The exact likelihood of the refits of the fiducial on the CPU, in double precision (``likelihood/exact.h``)."""
import ctypes
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..calibration import SHIFT_MAX as CALIBRATION_SHIFT_MAX
from .aligned import WAVEFORMS
from .library import available, library
from .precessing import SPINTAYLOR_END, SPINTAYLOR_TOLERANCE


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
             ctypes.c_int(WAVEFORMS[waveform]))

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
                                       "dec", "psi", "t_c"],
              "IMRPhenomXAS_NRTidalv3": ["M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2", "d_L", "iota", "ra",
                                         "dec", "psi", "t_c"],
              "IMRPhenomNSBH": ["M_c", "q", "chi_1", "chi_2", "lambda_2", "d_L", "iota", "ra", "dec", "psi", "t_c"]}


@partial(jax.jit, static_argnames="f_ref")
def _source(p, f_ref):
    """m_1, m_2, the spins in LAL's frame and iota of each candidate, compiled once for each f_ref."""
    from ..prior import component_masses, lal_frame_spins

    iota, chi_1, chi_2 = jax.vmap(lambda q: lal_frame_spins(q, f_ref))(p)
    m_1, m_2 = component_masses(p["M_c"], p["q"])
    return jnp.concatenate([m_1[:, None], m_2[:, None], chi_1, chi_2, iota[:, None]], axis=1)


EXACT_PRUNE = 50.0      # the calibration term of the exact likelihood at the phases within this of the largest ln L


def exact_precessing_likelihood(fd, detectors, trigger_time, f_ref, calibration, waveform="IMRPhenomXPHM",
                                prune=EXACT_PRUNE, f_min=None, spintaylor_end="root"):
    """The likelihood of ``gwsl.likelihood.precessing_likelihood`` with the calibration marginal (the same arguments)
    on the CPU in double precision (``exact.h``), for the refits of the fiducial: the waveform at every frequency of
    the data, with the SpinTaylor angles for ``IMRPhenomXPHM-SpinTaylor`` (or ``IMRPhenomXPHM_SpinTaylor``) and the end
    of their inspiral angles of ``spintaylor_end`` (``gwsl.kernels.SPINTAYLOR_END``), the calibration term at the
    phases within ``prune`` of the largest ln L. A function of a dict of arrays of the
    parameters of ``gwsl.likelihood.precessing_likelihood`` that returns their log likelihoods (a NumPy array); None
    where the kernel has not been built or the calibration splines do not have the number of nodes of the kernel."""
    from ..calibration import calibrated, spline_basis, variances
    from ..detectors import detector, sidereal_time
    from ..likelihood import N_PHASE
    if not available("cpu") or any(len(calibration[d]["f"]) != EXACT_NODES for d in detectors):
        return None
    f_lo, f_top = float(fd.f[0] if f_min is None else f_min), float(fd.f[-1])     # f_min: where the waveform starts
    fd = calibrated(fd, calibration)
    f = np.ascontiguousarray(fd.f, float)
    weight = np.stack([4 * fd.df / np.asarray(fd.psd[d], float) for d in detectors])
    data = np.stack([np.conj(np.asarray(fd.data[d])) * w for d, w in zip(detectors, weight, strict=True)])
    data = np.ascontiguousarray(np.stack([data.real, data.imag], axis=-1))
    basis = np.ascontiguousarray(np.stack([spline_basis(fd.f, calibration[d]["f"]) for d in detectors]), float)
    geometry = np.ascontiguousarray(np.stack([np.concatenate([detector(d).tensor.ravel(), detector(d).vertex])
                                              for d in detectors]), float)
    sigma2 = np.ascontiguousarray(variances(calibration, detectors), float)
    settings = np.asarray([f_lo, fd.df, f_top, SPINTAYLOR_TOLERANCE, SPINTAYLOR_END[spintaylor_end]], float)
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

    def log_likelihood(p):
        keys = ("M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn")
        frame = np.asarray(_source({k: jnp.asarray(np.asarray(p[k], float)) for k in keys}, float(f_ref)), float)
        extrinsic = np.stack([np.asarray(p[k], float) for k in ("d_L", "ra", "dec", "psi", "t_c")], axis=1)
        candidates = np.ascontiguousarray(np.concatenate([frame, extrinsic], axis=1))
        out = np.empty(len(candidates))
        if entry(*fixed, ctypes.c_int(len(candidates)), pointer(candidates), pointer(out)) != 0:
            raise RuntimeError("the exact likelihood kernel failed")
        return out

    return log_likelihood
