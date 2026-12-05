"""The Gaussian noise likelihood, marginalised over the phase of the signal.

For data d in a set of detectors with noise PSDs S_n, and a signal h, the log likelihood (relative to the noise-only
hypothesis) is

    ln L = Re <d | h> - <h | h> / 2,    with    <a | b> = 4 df sum_f a*(f) b(f) / S_n(f),

summed over the detectors. For a waveform of the dominant (2, 2) mode, the phase of the signal only multiplies h by
a constant complex phase, so that the likelihood can be integrated over a uniform prior on the phase in closed form,
which gives

    ln L = ln I_0(|<d | h>|) - <h | h> / 2,

where I_0 is the modified Bessel function of the first kind, and h is evaluated at zero phase.
"""
import jax.numpy as jnp
from jax.scipy.special import i0e

from .detectors import OMEGA_EARTH, detector, project, response, sidereal_time
from .waveforms import WAVEFORMS


def log_i0(x):
    """ln I_0(x) for x >= 0, computed without overflow for large x."""
    return jnp.log(i0e(x)) + x


def phase_marginalised_likelihood(fd, detectors, trigger_time, f_ref, waveform="IMRPhenomD"):
    """Build the log likelihood of a waveform model (by default IMRPhenomD), marginalised over the phase, for the data
    of one event.

    Args:
        fd: the data in the frequency domain (a ``gwsl.data.FrequencyData``).
        detectors: the names of the detectors to use, e.g. ``["H1", "L1"]``.
        trigger_time: the GPS time to which the time parameter ``t_c`` is relative.
        f_ref: the reference frequency of the waveform [Hz].
        waveform: the name of the model in ``gwsl.waveforms.WAVEFORMS``.

    Returns:
        A function of a dictionary of parameters (the intrinsic parameters of the model, ``d_L``, ``iota``, ``ra``,
        ``dec``, ``psi`` and ``t_c``, the arrival time at the centre of the Earth minus the trigger time), which returns
        the log likelihood relative to the noise-only hypothesis.
    """
    f = jnp.asarray(fd.f)
    dets = [detector(name) for name in detectors]
    weight = {name: 4 * fd.df / jnp.asarray(fd.psd[name]) for name in detectors}
    data = {name: jnp.conj(jnp.asarray(fd.data[name])) * weight[name] for name in detectors}
    gmst = sidereal_time(trigger_time)
    t_trigger = trigger_time - fd.t_start
    model = WAVEFORMS[waveform]

    def log_likelihood(p):
        h_plus, h_cross = model(f, p, f_ref)
        d_h, h_h = 0.0, 0.0
        for det in dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            h = project(f, h_plus, h_cross, f_plus, f_cross, t_trigger + p["t_c"] + delay)
            d_h = d_h + jnp.sum(data[det.name] * h)
            h_h = h_h + jnp.sum(weight[det.name] * jnp.abs(h) ** 2)
        return log_i0(jnp.abs(d_h)) - 0.5 * h_h

    return log_likelihood


N_PHASE = 1024         # points of the grid on which a precessing likelihood is marginalised over the reference phase


def precessing_likelihood(fd, detectors, trigger_time, f_ref, waveform="IMRPhenomXPHM", settings=None,
                          n_phase=N_PHASE, calibration=None, f_min=None):
    """Build the log likelihood of a precessing waveform with higher modes (IMRPhenomXPHM or
    IMRPhenomXPHM-SpinTaylor), marginalised over the reference phase, for the data of one event.

    With higher modes and precession the phase no longer multiplies the whole waveform, but each mode with m' = 1, 2, 3,
    4 by exp(i m' phi) (see ``gwsl.xphm_st``). Writing the signal in a detector as h(phi) = sum_m R_m exp(i m phi), with
    R_m the sum of the modes with m' = m, the log likelihood at any phase follows from the four inner products
    <d | R_m> and the sixteen <R_m | R_m'>, and we average the likelihood over ``n_phase`` phases spaced evenly over
    [0, 2 pi).

    Args:
        fd, detectors, trigger_time, f_ref: as for ``phase_marginalised_likelihood``.
        waveform: "IMRPhenomXPHM" (``gwsl.xphm``) or "IMRPhenomXPHM-SpinTaylor" (``gwsl.xphm_st``).
        settings: the static settings of IMRPhenomXPHM-SpinTaylor (``gwsl.xphm_st.settings``).
        n_phase: the number of phases.
        calibration: if given, the prior on the calibration of each detector (``gwsl.calibration.calibration_prior``),
            over which the likelihood is also marginalised, at each phase (``gwsl.calibration.phase_terms``).

    Returns:
        A function of a dictionary of parameters (``M_c``, ``q``, ``a_1``, ``a_2``, ``tilt_1``, ``tilt_2``,
        ``phi_12``, ``phi_jl``, ``theta_jn``, ``d_L``, ``ra``, ``dec``, ``psi`` and ``t_c``), which returns the log
        likelihood relative to the noise-only hypothesis, or minus infinity where the waveform could not be computed.
    """
    from jax.scipy.special import logsumexp

    from .calibration import phase_terms

    parts = _precessing_parts(fd, detectors, trigger_time, f_ref, waveform, settings, n_phase, calibration, f_min)
    e = parts["e"]

    def log_likelihood(p):
        log_l = 0.0
        ok, responses = parts["responses"](p)
        for name, r in responses:
            data, weight = parts["data"][name], parts["weight"][name]
            z = r @ data                                                                       # <d | R_m>
            g = jnp.einsum("an,bn,n->ab", jnp.conj(r), r, weight)                              # <R_m | R_m'>
            log_l = log_l + jnp.real(z @ e) - 0.5 * jnp.real(jnp.einsum("an,ab,bn->n", jnp.conj(e), g, e))
            if calibration is not None:
                y = (r * data) @ parts["bases"][name]
                gram = jnp.conj(r).T[:, :, None] * r.T[:, None, :] * weight[:, None, None]
                log_l = log_l + phase_terms(y, gram, parts["bases"][name], parts["sigma2"][name], e)
        out = logsumexp(log_l) - jnp.log(n_phase)
        return jnp.where(ok & jnp.isfinite(out), out, -jnp.inf)

    return log_likelihood


def precessing_calibration_posterior(fd, detectors, trigger_time, f_ref, calibration, waveform="IMRPhenomXPHM",
                                     settings=None, n_phase=N_PHASE, f_min=None):
    """The posterior of the calibration conditional on the source parameters, for the likelihood of
    ``precessing_likelihood`` with ``calibration`` (the same arguments), which marginalises it analytically.

    Returns:
        A function of a dict of the parameters of one sample, which returns the log likelihood at each phase (with the
        calibration marginal; ``n_phase``), and for each detector the mean and covariance of the fluctuations of the
        calibration at each phase (``gwsl.calibration.conditional_nodes``). ``gwsl.calibration.draw_nodes`` draws the
        values at the nodes from these.
    """
    from .calibration import conditional_nodes, phase_terms

    parts = _precessing_parts(fd, detectors, trigger_time, f_ref, waveform, settings, n_phase, calibration, f_min)
    e = parts["e"]

    def posterior(p):
        log_l, conditional = 0.0, {}
        _, responses = parts["responses"](p)
        for name, r in responses:
            data, weight, basis, sigma2 = (parts[k][name] for k in ("data", "weight", "bases", "sigma2"))
            z = r @ data
            g = jnp.einsum("an,bn,n->ab", jnp.conj(r), r, weight)
            y = (r * data) @ basis
            gram = jnp.conj(r).T[:, :, None] * r.T[:, None, :] * weight[:, None, None]
            log_l = (log_l + jnp.real(z @ e) - 0.5 * jnp.real(jnp.einsum("an,ab,bn->n", jnp.conj(e), g, e))
                     + phase_terms(y, gram, basis, sigma2, e))
            conditional[name] = conditional_nodes(y, gram, basis, sigma2, e)
        return log_l, conditional

    return posterior


def _precessing_parts(fd, detectors, trigger_time, f_ref, waveform, settings, n_phase, calibration, f_min):
    """What ``precessing_likelihood`` builds once: the weighted data, the weights, the phases, the calibration splines
    and variances, and a function of the parameters that returns whether the waveform was computed and, for each
    detector, the groups of modes R_m projected on it (4, n_freq)."""
    from . import xphm, xphm_st
    from .calibration import calibrated, spline_basis, variances
    from .prior import component_masses, lal_frame_spins

    def pieces(*args):
        if waveform == "IMRPhenomXPHM":
            return xphm.mode_pieces(*args)
        return xphm_st.mode_pieces(*args, f_min, fd.df, **settings)

    out = {}
    if calibration is not None:
        fd = calibrated(fd, calibration)
        out["bases"] = {name: jnp.asarray(spline_basis(fd.f, calibration[name]["f"])) for name in detectors}
        out["sigma2"] = {name: jnp.asarray(variances(calibration, [name])) for name in detectors}
    f = jnp.asarray(fd.f)
    dets = [detector(name) for name in detectors]
    out["weight"] = {name: 4 * fd.df / jnp.asarray(fd.psd[name]) for name in detectors}
    out["data"] = {name: jnp.conj(jnp.asarray(fd.data[name])) * out["weight"][name] for name in detectors}
    gmst = sidereal_time(trigger_time)
    t_trigger = trigger_time - fd.t_start
    group = jnp.asarray([[float(m == g) for m in xphm.M_PRIME] for g in (1, 2, 3, 4)])       # (4 groups, 5 modes)
    phases = 2 * jnp.pi * jnp.arange(n_phase) / n_phase
    out["e"] = jnp.exp(1j * jnp.arange(1, 5)[:, None] * phases[None, :])                       # (4, n_phase)
    f_min = float(fd.f[0] if f_min is None else f_min)          # where the waveform starts (the SpinTaylor angles)

    def responses(p):
        iota, chi_1, chi_2 = lal_frame_spins(p, f_ref)
        m_1, m_2 = component_masses(p["M_c"], p["q"])
        h, t_plus, t_cross, ok = pieces(m_1, m_2, chi_1, chi_2, p["d_L"], iota, 0.0, f, f_ref)
        rs = []
        for det in dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            shift = jnp.exp(-2j * jnp.pi * f * (t_trigger + p["t_c"] + delay))
            rs.append((det.name, group @ (h * (f_plus * t_plus + f_cross * t_cross)) * shift))     # (4, n_freq)
        return ok, rs

    out["responses"] = responses
    return out


def calibrated_likelihood(fd, detectors, trigger_time, f_ref, calibration, waveform="IMRPhenomD"):
    """The likelihood of ``phase_marginalised_likelihood``, also marginalised over the calibration uncertainty of the
    detectors (see ``gwsl.calibration``), on every frequency.

    Args:
        fd, detectors, trigger_time, f_ref, waveform: as for ``phase_marginalised_likelihood``.
        calibration: the prior on the calibration of each detector (``gwsl.calibration.calibration_prior``).
    """
    from .calibration import calibrated, marginal, spline_basis, variances

    fd = calibrated(fd, calibration)
    f = jnp.asarray(fd.f)
    dets = [detector(name) for name in detectors]
    weight = {name: 4 * fd.df / jnp.asarray(fd.psd[name]) for name in detectors}
    data = {name: jnp.conj(jnp.asarray(fd.data[name])) * weight[name] for name in detectors}
    bases = [jnp.asarray(spline_basis(fd.f, calibration[name]["f"])) for name in detectors]
    sigma2 = jnp.asarray(variances(calibration, detectors))
    gmst = sidereal_time(trigger_time)
    t_trigger = trigger_time - fd.t_start
    model = WAVEFORMS[waveform]

    def log_likelihood(p):
        h_plus, h_cross = model(f, p, f_ref)
        z_parts, hh_parts = [], []
        for det in dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            h = project(f, h_plus, h_cross, f_plus, f_cross, t_trigger + p["t_c"] + delay)
            z_parts.append(data[det.name] * h)
            hh_parts.append(weight[det.name] * jnp.abs(h) ** 2)
        return marginal(z_parts, hh_parts, bases, sigma2)

    return log_likelihood
