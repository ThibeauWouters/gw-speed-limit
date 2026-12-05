"""The likelihood with relative binning (Zackay, Dai & Venumadhav 2018).

For any waveform h close to a fiducial waveform h_0, the ratio r(f) = h(f) / h_0(f) varies slowly with frequency,
even though h and h_0 themselves oscillate rapidly. Splitting the band into bins within which r is close to linear,

    r(f) = r_0 + r_1 (f - f_b),    with f_b the centre of the bin,

the inner products of the likelihood become sums over the bins of r_0 and r_1, which only need the waveform at the
edges of the bins, times *summary data* that are computed once from the data and the fiducial:

    <d | h> = sum_b [ r_0 A_0 + r_1 A_1 ],    <h | h> = sum_b [ B_0 |r_0|^2 + 2 B_1 Re(r_0^* r_1) + B_2 |r_1|^2 ],

with A_n = 4 df sum_{f in b} d^* h_0 (f - f_b)^n / S_n and B_n = 4 df sum_{f in b} |h_0|^2 (f - f_b)^n / S_n.

The fiducial only needs to be known up to a constant complex factor in each detector, i.e. its intrinsic parameters
(chirp mass, mass ratio and spins, and tidal deformabilities for a neutron star) and its arrival time in each
detector, which is what the search gives (see ``gwsl.search``).
"""
import warnings
from functools import partial
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np

from .detectors import OMEGA_EARTH, detector, project, response, sidereal_time
from .likelihood import log_i0
from .waveforms import AMPLITUDE_PHASE, WAVEFORMS

EPSILON = 0.5          # the largest change of the phase difference between any two waveforms within one bin [rad]


def bin_edges(f, epsilon=EPSILON, df_max=None):
    """The indices of the edges of the bins in the frequencies f.

    Following Zackay, Dai & Venumadhav (2018), the phase difference between two waveforms is bounded by a sum of
    post-Newtonian power laws f^gamma, each of which changes by at most 2 pi over the band, and a new bin starts
    whenever this bound has grown by ``epsilon`` since the start of the previous bin. If ``df_max`` is given, bins
    wider than ``df_max`` [Hz] are split evenly; this is needed for tidal waveforms, whose phase at high frequencies
    changes faster than the power laws allow.
    """
    gammas = np.array([-5 / 3, -2 / 3, 1.0, 5 / 3, 7 / 3])
    f_star = np.where(gammas < 0, f[0], f[-1])
    bound = np.sum(2 * np.pi * np.sign(gammas)[:, None] * (f[None, :] / f_star[:, None]) ** gammas[:, None], axis=0)
    bound = np.abs(bound - bound[0])
    n_bins = int(np.ceil(bound[-1] / epsilon))
    edges = np.unique(np.searchsorted(bound, np.linspace(0, bound[-1], n_bins + 1)).clip(0, len(f) - 1))
    edges = edges if edges[-1] == len(f) - 1 else np.append(edges, len(f) - 1)
    if df_max is None:
        return edges
    out = [edges[0]]
    for a, b in pairwise(edges):
        out += list(np.unique(np.round(np.linspace(a, b, int(np.ceil((f[b] - f[a]) / df_max)) + 1)).astype(int))[1:])
    return np.array(out)


@partial(jax.jit, static_argnames="waveform")
def _face_on(f, fiducial, f_ref, waveform):
    return WAVEFORMS[waveform](f, {**fiducial, "d_L": 1.0, "iota": 0.0}, f_ref)[0]


@partial(jax.jit, static_argnames=("f_ref", "waveform"))
def _amplitude_phase(f, fiducial, f_ref, waveform):
    return AMPLITUDE_PHASE[waveform](f, fiducial, f_ref)


def fiducial_waveform(f, fiducial, t_detector, f_ref, waveform="IMRPhenomD"):
    """The fiducial waveform in one detector, up to a constant complex factor: the (2, 2) mode of the model at unit
    distance, face on, arriving at ``t_detector`` after the start of the segment."""
    h_0 = _face_on(jnp.asarray(f), {k: float(v) for k, v in fiducial.items()}, f_ref, waveform)
    return np.asarray(h_0) * np.exp(-2j * np.pi * f * t_detector)


def summary_data(fd, detectors, fiducial, t_detectors, f_ref, edges, waveform="IMRPhenomD"):
    """The summary data of each detector for a fiducial, and the fiducial waveform at the edges of the bins.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the detectors.
        fiducial: the intrinsic parameters of the fiducial (see ``gwsl.waveforms.INTRINSIC``).
        t_detectors: the arrival time of the fiducial in each detector, relative to the start of the segment [s].
        f_ref: the reference frequency of the waveform [Hz].
        edges: the indices of the edges of the bins (from ``bin_edges``).
        waveform: the name of the model in ``gwsl.waveforms.WAVEFORMS``.
    """
    f = fd.f
    n_bins = len(edges) - 1
    which = np.clip(np.searchsorted(f[edges], f, side="right") - 1, 0, n_bins - 1)
    f_rel = f - 0.5 * (f[edges[:-1]] + f[edges[1:]])[which]

    def binsum(x):
        return np.bincount(which, x.real, n_bins) + 1j * np.bincount(which, x.imag, n_bins)

    out = {}
    for det in detectors:
        h_0 = fiducial_waveform(f, fiducial, t_detectors[det], f_ref, waveform)
        w = 4 * fd.df / fd.psd[det]
        a = np.conj(fd.data[det]) * w * h_0
        b = w * np.abs(h_0) ** 2
        out[det] = {"A0": binsum(a), "A1": binsum(a * f_rel), "B0": binsum(b).real, "B1": binsum(b * f_rel).real,
                    "B2": binsum(b * f_rel ** 2).real, "h_0": h_0[edges]}
    return out


def binned_likelihood(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon=EPSILON, df_max=None,
                      waveform="IMRPhenomD"):
    """Build the log likelihood of a waveform model, marginalised over the phase, with relative binning around a
    fiducial.

    The arguments and the returned function are those of ``gwsl.likelihood.phase_marginalised_likelihood``, together
    with the fiducial and its arrival times (see ``summary_data``) and the bins (see ``bin_edges``).
    """
    edges = bin_edges(fd.f, epsilon, df_max)
    f_e = jnp.asarray(fd.f[edges])
    f_lo, f_hi = f_e[:-1], f_e[1:]
    s = summary_data(fd, detectors, fiducial, t_detectors, f_ref, edges, waveform)
    model = WAVEFORMS[waveform]
    s = {det: {k: jnp.asarray(v) for k, v in s[det].items()} for det in detectors}
    dets = [detector(name) for name in detectors]
    gmst = sidereal_time(trigger_time)
    t_trigger = trigger_time - fd.t_start

    def log_likelihood(p):
        h_plus, h_cross = model(f_e, p, f_ref)
        d_h, h_h = 0.0, 0.0
        for det in dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            h = project(f_e, h_plus, h_cross, f_plus, f_cross, t_trigger + p["t_c"] + delay)
            h_0 = s[det.name]["h_0"]
            r = jnp.where(jnp.abs(h_0) > 0, h / jnp.where(jnp.abs(h_0) > 0, h_0, 1.0), 0.0)
            r_0, r_1 = 0.5 * (r[1:] + r[:-1]), (r[1:] - r[:-1]) / (f_hi - f_lo)
            x = s[det.name]
            d_h = d_h + jnp.sum(r_0 * x["A0"] + r_1 * x["A1"])
            h_h = h_h + jnp.sum(x["B0"] * jnp.abs(r_0) ** 2 + 2 * x["B1"] * jnp.real(jnp.conj(r_0) * r_1)
                                + x["B2"] * jnp.abs(r_1) ** 2)
        return log_i0(jnp.abs(d_h)) - 0.5 * h_h

    log_likelihood.n_bins = len(edges) - 1
    return log_likelihood


def single_precision_tables(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon=EPSILON, df_max=None,
                            waveform="IMRPhenomD", calibration=None):
    """What the single-precision likelihood needs for a fiducial, built in double precision and stored in single
    precision (see ``float32_binned_likelihood``, whose arguments these are): the edges of the bins and their widths,
    the amplitude (divided by its largest value, ``scale``) and phase of the fiducial at the edges, the arrival time of
    the fiducial in each detector relative to the trigger, the summary data of each detector, and, with calibration,
    the spline basis at the centres of the bins and the prior variances. ``linear_free`` holds what the linear-free time
    of the fourth rung needs (see ``gwsl.coordinates.linear_free_shift``): the bins, the signal-to-noise ratio squared
    of the fiducial in each, and its phase at the edges."""
    from .calibration import calibrated, spline_basis, variances

    if calibration is not None:
        fd = calibrated(fd, calibration)
    edges = bin_edges(fd.f, epsilon, df_max)
    f_double = fd.f[edges]
    s = summary_data(fd, detectors, fiducial, t_detectors, f_ref, edges, waveform)
    amplitude, phase = (np.asarray(x) for x in _amplitude_phase(
        jnp.asarray(f_double), {k: jnp.asarray(float(v)) for k, v in fiducial.items()}, f_ref, waveform))
    scale = amplitude.max()
    t_trigger = trigger_time - fd.t_start
    out = {"f_edges": f_double.astype(np.float32), "widths": np.diff(f_double).astype(np.float32), "scale": scale,
           "a_0": (amplitude / scale).astype(np.float32), "phi_0": phase.astype(np.float32),
           "detectors": [detector(name) for name in detectors], "gmst": sidereal_time(trigger_time),
           "t_0": {det: np.float32(t_detectors[det] - t_trigger) for det in detectors},
           "bins": {det: {k: s[det][k].astype(np.complex64 if k.startswith("A") else np.float32)
                          for k in ("A0", "A1", "B0", "B1", "B2")} for det in detectors},
           "linear_free": {"f_centres": 0.5 * (f_double[1:] + f_double[:-1]), "f_edges": f_double,
                           "weights": sum(s[det]["B0"] for det in detectors), "phase": phase}}
    if calibration is not None:
        centres = 0.5 * (fd.f[edges[1:]] + fd.f[edges[:-1]])
        out["bases"] = [spline_basis(centres, calibration[det]["f"]).astype(np.float32) for det in detectors]
        out["sigma2"] = variances(calibration, detectors).astype(np.float32)
    return out


def float32_binned_likelihood(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon=EPSILON, df_max=None,
                              waveform="IMRPhenomD", calibration=None):
    """The likelihood of ``binned_likelihood``, computed in single precision.

    The summary data are built in double precision, as in ``binned_likelihood``, and everything computed for a set of
    parameters (the waveform at the edges of the bins, its ratio to the fiducial, the detector response, the sums over
    the bins and the marginalisation over the phase) is in single precision. Three quantities would lose their
    precision in single precision, and are rewritten such that they do not:

    - the phase of the waveform, of up to thousands of radians, enters only as its difference to the phase of the
      fiducial, which is small within the posterior;
    - the arrival time, of seconds from the start of the segment, enters only as its difference to the arrival time of
      the fiducial in each detector;
    - the amplitude, of order 1e-20 at 1 Mpc, is divided by the largest amplitude of the fiducial.

    ripple keeps the constants of its models as arrays in double precision, which would promote any arithmetic with
    them back to double precision, so the likelihood is traced with JAX's 64-bit types switched off, which makes them
    single precision. The arguments are those of ``binned_likelihood``, and the returned function takes and returns
    the precision of its parameters.

    With ``calibration`` (the prior of ``gwsl.calibration.calibration_prior``), the likelihood is also marginalised over
    the calibration uncertainty of the detectors (``gwsl.calibration.marginal``): the data are calibrated with the mean
    of the prior before the summary data are built, the contribution of each bin to <d | h> and <h | h> is kept rather
    than summed, and the splines of the calibration are evaluated at the centres of the bins.
    """
    from .calibration import marginal

    t = single_precision_tables(fd, detectors, trigger_time, f_ref, fiducial, t_detectors, epsilon, df_max, waveform,
                                calibration)
    model = AMPLITUDE_PHASE[waveform]
    f_e, width, scale, a_0, phi_0, t_0, x = (t[k] for k in ("f_edges", "widths", "scale", "a_0", "phi_0", "t_0", "bins"))
    dets, gmst = t["detectors"], t["gmst"]
    if calibration is not None:
        bases, sigma2 = t["bases"], t["sigma2"]

    def log_likelihood(p):
        dtype = jnp.result_type(*p.values())
        with jax.enable_x64(False), warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Explicitly requested dtype float64")
            p = {k: jnp.asarray(v, jnp.float32) for k, v in p.items()}
            amp, phi = model(f_e, p, f_ref)
            ratio = jnp.where(a_0 > 0, (amp / scale) / np.where(a_0 > 0, a_0, 1), 0)
            dphi = phi - phi_0
            cos_iota = jnp.cos(p["iota"])
            plus = 0.5 * (1 + cos_iota ** 2)
            z_parts, hh_parts = [], []
            for det in dets:
                f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
                angle = dphi - (2 * np.pi) * f_e * ((p["t_c"] + delay) - t_0[det.name])
                r = ratio * jax.lax.complex(jnp.cos(angle), jnp.sin(angle))
                r_0, r_1 = 0.5 * (r[1:] + r[:-1]), (r[1:] - r[:-1]) / width
                y = x[det.name]
                factor = (f_plus * plus - 1j * f_cross * cos_iota) / p["d_L"]
                z_parts.append(factor * (r_0 * y["A0"] + r_1 * y["A1"]))
                hh_parts.append(jnp.abs(factor) ** 2 * (y["B0"] * jnp.abs(r_0) ** 2
                                                        + 2 * y["B1"] * jnp.real(jnp.conj(r_0) * r_1)
                                                        + y["B2"] * jnp.abs(r_1) ** 2))
            if calibration is None:
                out = log_i0(jnp.abs(sum(jnp.sum(z) for z in z_parts))) - 0.5 * sum(jnp.sum(h) for h in hh_parts)
            else:
                out = marginal(z_parts, hh_parts, bases, sigma2)
        return out.astype(dtype)

    log_likelihood.n_bins = len(width)
    log_likelihood.linear_free = t["linear_free"]
    return log_likelihood


C_FLOOR = 0.02         # the floor of the fiducial's twist in a detector, as a fraction of its largest value
H_FLOOR = 1e-6         # the floor of each mode of the fiducial, as a fraction of its largest value: a mode that passes
                       # through ~0 at a bin edge makes h / h' overflow in single precision (the reference's RB_HFLOOR)


def _pieces(p, f, f_ref):
    """The modes of IMRPhenomXPHM at unit distance and zero phase, and their twist, for the physical parameters p."""
    from . import xphm
    from .prior import component_masses, lal_frame_spins

    iota, chi_1, chi_2 = lal_frame_spins(p, f_ref)
    m_1, m_2 = component_masses(p["M_c"], p["q"])
    return xphm.mode_pieces(m_1, m_2, chi_1, chi_2, 1.0, iota, 0.0, f, f_ref)[:3]


_precessing_pieces = jax.jit(_pieces, static_argnames="f_ref")


def precessing_binned_likelihood(fd, detectors, trigger_time, f_ref, fiducial, epsilon=EPSILON, c_floor=C_FLOOR,
                                 n_phase=None, single=False, calibration=None, pieces=None):
    """Build the log likelihood of IMRPhenomXPHM, marginalised over the reference phase, with relative binning around
    a fiducial, following Narola et al. (2023).

    With precession, the ratio of the waveform to the fiducial is not smooth as a whole, since the twist of each mode
    passes through zeros at different frequencies for different parameters. Instead, for each mode k and detector, the
    co-precessing mode h_k and its twist as the detector sees it, C_k = F_+ T_+k + F_x T_xk (see ``gwsl.xphm``), are
    each divided by the fiducial's. The ratio

        u_k(f) = (h_k / h'_k) (C_k / C'_k) exp(-2 pi i f (T - T')) / d_L,

    with T and T' the arrival times in the detector, is close to linear in each bin, and the inner products of the
    likelihood, <d | h_k> and <h_k | h_l>, are sums over the bins of u_k and of the summary data of the fiducial,
    H'_k = h'_k C'_k exp(-2 pi i f T'), as in ``binned_likelihood``. The twist of the fiducial is kept away from zero:
    |C'_k| is replaced by |C'_k| + ``c_floor`` max |C'_k|, which changes the summary data and the ratio alike, so that
    the likelihood is unchanged where u_k is linear. The likelihood is then marginalised over the phase from the four
    groups of modes with the same m', as in ``gwsl.likelihood.precessing_likelihood``.

    Args:
        fd, detectors, trigger_time, f_ref: as for ``gwsl.likelihood.phase_marginalised_likelihood``.
        fiducial: the physical parameters of the fiducial, intrinsic and extrinsic (those of
            ``gwsl.likelihood.precessing_likelihood``).
        epsilon: the phase tolerance of the bins (see ``bin_edges``).
        c_floor: the floor of the twist of the fiducial.
        n_phase: the number of phases of the marginalisation (by default that of ``precessing_likelihood``).
        single: if True, everything after the waveform (the ratios u_k, the time shifts, the sums over the bins, the
            inner products of the modes and the marginalisation over the phase) is computed in single precision, and
            the waveform itself in double precision, as the set-up of the angles of the multiple-scale analysis fails
            in single precision. The time shift enters as the difference of the arrival times, and u_k and the summary
            data of each detector are scaled by kappa = sqrt(max |B0|) such that the inner products are of order
            one. The matrix products use the full single precision, rather than the reduced precision (TF32) that
            JAX uses for them by default on recent NVIDIA GPUs.
        calibration: if given (with ``single``), the prior on the calibration of each detector
            (``gwsl.calibration.calibration_prior``): the data are calibrated with the mean of the prior before the
            summary data are built, and the likelihood is marginalised over the fluctuations about it at each phase
            (``gwsl.calibration.phase_terms``), with the contributions of each bin kept and the splines evaluated at
            the centres of the bins.
        pieces: if given, the modes and twist of the fiducial (a function of its parameters, the frequencies and
            f_ref, as ``_pieces``) in place of those of IMRPhenomXPHM, as for the SpinTaylor angles
            (``gwsl.kernels.spintaylor_pieces``).
    """
    from jax.scipy.special import logsumexp

    from . import xphm
    from .calibration import calibrated, spline_basis, variances
    from .likelihood import N_PHASE

    if calibration is not None:
        if not single:
            raise NotImplementedError("the calibration marginal is only built for the single-precision likelihood")
        fd = calibrated(fd, calibration)
    n_phase = n_phase or N_PHASE
    f = fd.f
    edges = bin_edges(f, epsilon)
    n_bins = len(edges) - 1
    f_e = jnp.asarray(f[edges])
    f_lo, f_hi = f_e[:-1], f_e[1:]
    which = np.clip(np.searchsorted(f[edges], f, side="right") - 1, 0, n_bins - 1)
    f_rel = f - 0.5 * (f[edges[:-1]] + f[edges[1:]])[which]
    dets = [detector(name) for name in detectors]
    gmst = sidereal_time(trigger_time)
    t_trigger = trigger_time - fd.t_start
    group = jnp.asarray([[float(m == g) for m in xphm.M_PRIME] for g in (1, 2, 3, 4)])        # (4 groups, 5 modes)
    e = jnp.exp(1j * jnp.arange(1, 5)[:, None] * (2 * jnp.pi * jnp.arange(n_phase) / n_phase)[None, :])

    def binsum(x):
        flat = x.reshape(-1, x.shape[-1])
        out = [np.bincount(which, r.real, n_bins) + 1j * np.bincount(which, r.imag, n_bins) for r in flat]
        return np.stack(out).reshape(x.shape[:-1] + (n_bins,))

    def floor(c):
        a = np.abs(c)
        return c / np.where(a > 0, a, 1.0) * (a + c_floor * a.max(axis=1, keepdims=True))

    fid = {k: jnp.asarray(float(v)) for k, v in fiducial.items()}
    fiducial_pieces = _precessing_pieces if pieces is None else pieces
    h_f, tp_f, tc_f = (np.asarray(x) for x in fiducial_pieces(fid, jnp.asarray(f), f_ref))
    h_fe, tp_fe, tc_fe = (np.asarray(x) for x in fiducial_pieces(fid, f_e, f_ref))
    # a fiducial whose waveform is not finite would make every summary datum, and so every likelihood, NaN
    if not all(np.isfinite(x).all() for x in (h_f, tp_f, tc_f, h_fe, tp_fe, tc_fe)):
        raise FloatingPointError(f"the waveform of the fiducial of relative binning is not finite: {fiducial}")
    h_max = np.abs(h_f).max(axis=1, keepdims=True)
    h_floor = lambda h: h / np.where(np.abs(h) > 0, np.abs(h), 1.0) * (np.abs(h) + H_FLOOR * h_max)
    h_f, h_fe = h_floor(h_f), h_floor(h_fe)
    s = {}
    for det in dets:
        f_plus, f_cross, delay = (float(x) for x in response(det, fid["ra"], fid["dec"], fid["psi"],
                                                               gmst + OMEGA_EARTH * fid["t_c"]))
        t_fid = t_trigger + float(fid["t_c"]) + delay
        H = h_f * floor(f_plus * tp_f + f_cross * tc_f) * np.exp(-2j * np.pi * f * t_fid)                 # (5, n_freq)
        w = 4 * fd.df / fd.psd[det.name]
        a = np.conj(fd.data[det.name]) * w * H
        b = np.conj(H)[:, None, :] * H[None, :, :] * w
        s[det.name] = {k: jnp.asarray(v) for k, v in {
            "t": t_fid, "c": floor(f_plus * tp_fe + f_cross * tc_fe), "A0": binsum(a), "A1": binsum(a * f_rel),
            "B0": binsum(b), "B1": binsum(b * f_rel), "B2": binsum(b * f_rel ** 2)}.items()}
    h_0 = jnp.asarray(h_fe)
    nonzero = jnp.abs(h_0) > 0
    # what the linear-free time of the fourth rung needs (see ``gwsl.coordinates.linear_free_shift``): the (2, 2) mode
    # of IMRPhenomD at the components of the fiducial's spins along the orbital angular momentum, its phase at the
    # edges of the bins and its signal-to-noise ratio squared in each bin
    aligned = {"M_c": fid["M_c"], "q": fid["q"], "chi_1": fid["a_1"] * jnp.cos(fid["tilt_1"]),
               "chi_2": fid["a_2"] * jnp.cos(fid["tilt_2"])}
    h_aligned = np.asarray(_face_on(jnp.asarray(f), {k: float(v) for k, v in aligned.items()}, f_ref, "IMRPhenomD"))
    weights = sum(np.bincount(which, 4 * fd.df * np.abs(h_aligned) ** 2 / fd.psd[det.name], n_bins) for det in dets)
    phase = np.asarray(_amplitude_phase(f_e, aligned, f_ref, "IMRPhenomD")[1])
    linear_free = {"f_centres": np.asarray(0.5 * (f_lo + f_hi)), "f_edges": np.asarray(f_e), "weights": weights,
                   "phase": phase}
    if single:
        cal = None
        if calibration is not None:
            centres = 0.5 * (f[edges[1:]] + f[edges[:-1]])
            cal = {d.name: (spline_basis(centres, calibration[d.name]["f"]).astype(np.float32),
                            variances(calibration, [d.name]).astype(np.float32)) for d in dets}
        out = _single_precision(s, h_0, nonzero, dets, gmst, t_trigger, f_e, group, e, f_ref, n_bins, cal)
        out.linear_free = linear_free
        return out

    def log_likelihood(p):
        h, t_plus, t_cross = _pieces(p, f_e, f_ref)
        r = jnp.where(nonzero, h / jnp.where(nonzero, h_0, 1.0), 0.0)
        log_l = 0.0
        for det in dets:
            x = s[det.name]
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            u = (r * (f_plus * t_plus + f_cross * t_cross) / x["c"]
                 * jnp.exp(-2j * jnp.pi * f_e * (t_trigger + p["t_c"] + delay - x["t"])) / p["d_L"])
            u_0, u_1 = 0.5 * (u[:, 1:] + u[:, :-1]), (u[:, 1:] - u[:, :-1]) / (f_hi - f_lo)
            z = jnp.sum(u_0 * x["A0"] + u_1 * x["A1"], axis=-1)                                     # <d | h_k>
            g = (jnp.einsum("kb,lb,klb->kl", jnp.conj(u_0), u_0, x["B0"])
                 + jnp.einsum("kb,lb,klb->kl", jnp.conj(u_0), u_1, x["B1"])
                 + jnp.einsum("kb,lb,klb->kl", jnp.conj(u_1), u_0, x["B1"])
                 + jnp.einsum("kb,lb,klb->kl", jnp.conj(u_1), u_1, x["B2"]))                       # <h_k | h_l>
            z, g = group @ z, group @ g @ group.T
            log_l = log_l + jnp.real(z @ e) - 0.5 * jnp.real(jnp.einsum("an,ab,bn->n", jnp.conj(e), g, e))
        out = logsumexp(log_l) - jnp.log(n_phase)
        return jnp.where(jnp.isfinite(out), out, -jnp.inf)

    log_likelihood.n_bins = n_bins
    log_likelihood.linear_free = linear_free
    return log_likelihood


def _single_precision(s, h_0, nonzero, dets, gmst, t_trigger, f_e, group, e, f_ref, n_bins, calibration=None):
    """The log likelihood of ``precessing_binned_likelihood`` with ``single=True``; ``calibration`` holds, for each
    detector, the spline basis at the centres of the bins and the prior variances."""
    from jax.scipy.special import logsumexp

    from .calibration import phase_terms

    highest = jax.lax.Precision.HIGHEST
    f_32 = np.asarray(f_e, np.float32)
    width = np.diff(np.asarray(f_e)).astype(np.float32)
    group, e = np.asarray(group, np.float32), np.asarray(e, np.complex64)
    x32 = {}
    for name, x in s.items():
        kappa = float(np.sqrt(np.max(np.abs(np.asarray(x["B0"])))))
        x32[name] = {"t": float(x["t"]) - t_trigger, "c": np.asarray(x["c"]),
                     **{k: (np.asarray(x[k]) / kappa).astype(np.complex64) for k in ("A0", "A1")},
                     **{k: (np.asarray(x[k]) / kappa ** 2).astype(np.complex64) for k in ("B0", "B1", "B2")},
                     "kappa": kappa}

    def log_likelihood(p):
        dtype = jnp.result_type(*p.values())
        h, t_plus, t_cross = _pieces(p, f_e, f_ref)
        r = jnp.where(nonzero, h / jnp.where(nonzero, h_0, 1.0), 0.0)
        log_l = jnp.zeros(e.shape[1], jnp.float32)
        for det in dets:
            x = x32[det.name]
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            v = (r * (f_plus * t_plus + f_cross * t_cross) / x["c"] * (x["kappa"] / p["d_L"])).astype(jnp.complex64)
            angle = (-2 * np.pi) * f_32 * (p["t_c"] + delay - x["t"]).astype(jnp.float32)
            u = v * jax.lax.complex(jnp.cos(angle), jnp.sin(angle))
            u_0, u_1 = 0.5 * (u[:, 1:] + u[:, :-1]), (u[:, 1:] - u[:, :-1]) / width
            if calibration is None:
                z = jnp.sum(u_0 * x["A0"] + u_1 * x["A1"], axis=-1)
                g = (jnp.einsum("kb,lb,klb->kl", jnp.conj(u_0), u_0, x["B0"], precision=highest)
                     + jnp.einsum("kb,lb,klb->kl", jnp.conj(u_0), u_1, x["B1"], precision=highest)
                     + jnp.einsum("kb,lb,klb->kl", jnp.conj(u_1), u_0, x["B1"], precision=highest)
                     + jnp.einsum("kb,lb,klb->kl", jnp.conj(u_1), u_1, x["B2"], precision=highest))
            else:
                # the contributions of each bin are kept for the calibration marginal
                z_bins = jnp.matmul(group, u_0 * x["A0"] + u_1 * x["A1"], precision=highest)            # (4, bins)
                g_bins = (jnp.einsum("kb,lb,klb->klb", jnp.conj(u_0), u_0, x["B0"], precision=highest)
                          + jnp.einsum("kb,lb,klb->klb", jnp.conj(u_0), u_1, x["B1"], precision=highest)
                          + jnp.einsum("kb,lb,klb->klb", jnp.conj(u_1), u_0, x["B1"], precision=highest)
                          + jnp.einsum("kb,lb,klb->klb", jnp.conj(u_1), u_1, x["B2"], precision=highest))
                g_bins = jnp.einsum("ak,klb,cl->bac", group, g_bins, group, precision=highest)           # (bins, 4, 4)
                z = jnp.matmul(group, jnp.sum(u_0 * x["A0"] + u_1 * x["A1"], axis=-1), precision=highest)
                g = jnp.sum(g_bins, axis=0)
            if calibration is None:
                z = jnp.matmul(group, z, precision=highest)
                g = jnp.matmul(jnp.matmul(group, g, precision=highest), group.T, precision=highest)
            log_l = log_l + (jnp.real(jnp.matmul(z, e, precision=highest))
                             - 0.5 * jnp.real(jnp.einsum("an,ab,bn->n", jnp.conj(e), g, e, precision=highest)))
            if calibration is not None:
                basis, sigma2 = calibration[det.name]
                y = jnp.matmul(z_bins, basis, precision=highest)
                log_l = log_l + phase_terms(y, g_bins, basis, sigma2, e)
        out = logsumexp(log_l) - np.float32(np.log(e.shape[1]))
        return jnp.where(jnp.isfinite(out), out, -jnp.inf).astype(dtype)

    log_likelihood.n_bins = n_bins
    # what the compiled likelihood (gwsl.kernels.precessing_binned_likelihood) needs of it
    log_likelihood.summary = {"detectors": dets, "gmst": gmst, "f_edges": np.asarray(f_e), "h_0": np.asarray(h_0),
                              "nonzero": np.asarray(nonzero), "data": x32, "calibration": calibration,
                              "n_phase": e.shape[1]}
    return log_likelihood
