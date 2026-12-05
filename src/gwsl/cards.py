"""Cards for a folder of results, so that the folder can be put on Hugging Face as it is.

A folder of results holds one folder per run, ``<event>/<waveform>/<rung>/<hardware>/seed<N>``, as written by
``gwsl.run.save``. We refer to an event, waveform and rung together as a *setup*. The card of a setup is a single page,
``card.pdf``, which puts every run of the setup together, whatever its seed and hardware and whoever ran it: what was
run, a table of the runs, the posterior of every run, the data with the reconstructed signal, the evidences and run
times, and the agreement between the runs. The layout is as follows:

    <root>/README.md                                  one line per setup, and the layout
    <root>/runs.csv                                   one row per run, which the Hugging Face viewer shows as a table
    <root>/<event>/README.md                          the setups of an event
    <root>/<event>/<waveform>/<rung>/card.pdf         the card of a setup
    <root>/<event>/<waveform>/<rung>/card.png         the same page as an image, which the README shows
    <root>/<event>/<waveform>/<rung>/README.md

A card depends only on the runs in the folder of its setup (and on the data of the event, from the dataset), so adding
runs to a setup and remaking its card is all that is needed to update it, whoever made the runs and whenever.

A rerun of a seed with other settings or code goes in ``seed<N>-<variant>`` (e.g. ``seed1-escalated``) next to
``seed<N>``, and the card says what its runs do differently. Where a run has been reweighted to the exact likelihood
(``exact.npz``, see ``gwsl.reweight``), its posterior and evidence are those of the exact likelihood. The grey reference
under the runs is the previous rung of the same waveform, or with ``reference="lvk"`` the LVK posterior of the event
reweighted to the prior of the runs (``gwsl.lvk``).
"""
import csv
import json
import textwrap
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np

from . import __version__
from .run import _commit
from .rungs import DESCRIPTIONS

PARAMETERS = ["M_c", "q", "chi_1", "chi_2", "d_L", "iota", "ra", "dec", "psi", "t_c"]
PRECESSING = ["M_c", "q", "chi_eff", "chi_p", "d_L", "theta_jn", "ra", "dec", "psi", "t_c"]   # those of the card
LABELS = {"M_c": r"$\mathcal{M}$ [M$_\odot$]", "q": r"$q$", "chi_1": r"$\chi_1$", "chi_2": r"$\chi_2$",
          "d_L": r"$d_L$ [Mpc]", "iota": r"$\iota$", "ra": r"$\alpha$", "dec": r"$\delta$", "psi": r"$\psi$",
          "t_c": r"$t_c - t_{\rm trig}$ [ms]", "chi_eff": r"$\chi_{\rm eff}$", "chi_p": r"$\chi_p$",
          "theta_jn": r"$\theta_{JN}$"}
LINESTYLES = ["-", "--", ":", "-."]   # one per kind of hardware; each run has its own colour
N_DRAWS = 200          # posterior draws for the waveform reconstruction
N_CALIBRATION = 200    # posterior draws for the calibration of the detectors (IMRPhenomXPHM-SpinTaylor)
N_JSD = 5000           # equal-weight samples per run for the Jensen-Shannon divergences
KDE_REFINE = 16        # the fine grid of the density estimates of the JSDs: at least this many nodes per interval
KDE_STEP = 1 / 40      # and a spacing of at most this fraction of the bandwidth
JSD_UNIT = ("mbit", 1e3)               # the unit the card quotes the Jensen-Shannon divergences in, per bit
CARD_DPI = 110         # the resolution of card.png
CALIBRATION_CHUNK = 25                 # the posterior draws whose calibration is worked out together
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")   # set to 1 in the processes


def find_runs(root):
    """Every run under ``root``, as a list of dictionaries with the folder of the run (``dir``) and its
    ``result.json`` (``info``), sorted by setup, hardware and seed."""
    runs = [{"dir": p.parent, "info": json.loads(p.read_text())} for p in Path(root).glob("*/*/*/*/seed*/result.json")]
    return sorted(runs, key=lambda r: (*setup_of(r), r["info"]["hardware"]["label"], variant(r),
                                       r["info"]["settings"]["seed"]))


def setup_of(run):
    """The setup of a run: its event, waveform and rung."""
    i = run["info"]
    return i["event"], i["waveform"], i["rung"]


def variant(run):
    """The variant of a rerun, from its folder ``seed<N>-<variant>``, or "" for a run in ``seed<N>``."""
    return run["dir"].name.partition("-")[2]


def parameters(waveform):
    """The parameters on the card of a waveform: for the precessing ones, the effective spins rather than the six
    spin parameters."""
    return PRECESSING if waveform.startswith("IMRPhenomXPHM") else PARAMETERS


def load_samples(run, keys=PARAMETERS):
    """The samples of the physical parameters of a run (``t_c`` in ms), and their normalised weights: those of the
    exact likelihood where the run has been reweighted to it (``exact.npz``), from ``card.npz`` where the run has one
    (``gwsl.posterior``). For a precessing waveform every sampled
    parameter is kept (the reconstruction needs them), with chi_eff and chi_p."""
    from .posterior import read
    from .rungs import PRECESSING_PARAMETERS

    precessing = "chi_eff" in keys
    x, w, _ = read(run["dir"], PRECESSING_PARAMETERS if precessing else keys)
    if precessing:
        x["chi_eff"], x["chi_p"] = effective_spins(x)
    if "t_c" in x:
        x["t_c"] = 1e3 * x["t_c"]
    return x, w / w.sum()


def effective_spins(x):
    """chi_eff and the single-spin chi_p, as in the LVK releases, from the spin magnitudes and tilts."""
    q = x["q"]
    chi_eff = (x["a_1"] * np.cos(x["tilt_1"]) + q * x["a_2"] * np.cos(x["tilt_2"])) / (1 + q)
    chi_p = np.maximum(x["a_1"] * np.sin(x["tilt_1"]), (4 * q + 3) / (4 + 3 * q) * q * x["a_2"] * np.sin(x["tilt_2"]))
    return chi_eff, chi_p


def evidence(run):
    """The log evidence of a run and its error, and the ESS fraction of its reweighting to the exact likelihood:
    those of the exact likelihood where the run has been reweighted to it, else the sampler's (and no ESS)."""
    from .reweight import exact_evidence

    if "exact" not in run:
        run["exact"] = exact_evidence(run["dir"])
    e, i = run["exact"], run["info"]
    if e is None:
        return i["log_evidence"], i["log_evidence_error"], None
    return e["log_evidence_exact"], e["log_evidence_exact_error"], e["ess_fraction"]


def equal_weight(x, w, n, rng):
    """``n`` samples drawn from weighted samples, with replacement."""
    i = rng.choice(len(w), size=n, p=w)
    return {k: v[i] for k, v in x.items()}


def jsd(a, b, n_grid=300):
    """The Jensen-Shannon divergence between the distributions of two sets of samples [bits], from Gaussian kernel
    density estimates (those of scipy's ``gaussian_kde``, with Scott's bandwidth) on ``n_grid`` points spanning both
    sets (``kde_on_grid``)."""
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if hi <= lo:
        return 0.0
    p, q = kde_on_grid(a, lo, hi, n_grid), kde_on_grid(b, lo, hi, n_grid)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(u, v):
        keep = u > 0
        return np.sum(u[keep] * np.log2(u[keep] / v[keep]))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def kde_on_grid(x, lo, hi, n_grid=300):
    """The Gaussian kernel density estimate of the samples x (scipy's ``gaussian_kde``: Scott's bandwidth, the
    standard deviation with one degree of freedom less) at ``np.linspace(lo, hi, n_grid)``, for samples within
    [lo, hi]. Rather than a sum over every sample at every point, the samples are shared linearly between the nodes
    of a finer grid, whose every ``refine``-th node is a point of the coarse grid (``refine`` at least ``KDE_REFINE``,
    and such that the spacing is at most ``KDE_STEP`` of the bandwidth), and the counts are convolved with the kernel;
    the error is of order (spacing / bandwidth)^2 / 8 of the density, below 1e-4. For a set without spread it falls
    back to scipy, which then fails as before."""
    from scipy.signal import oaconvolve

    x = np.asarray(x, float)
    n = len(x)
    sigma = np.std(x, ddof=1) * n ** -0.2
    if not sigma > 0:
        from scipy.stats import gaussian_kde

        return gaussian_kde(x)(np.linspace(lo, hi, n_grid))
    refine = max(KDE_REFINE, int(np.ceil((hi - lo) / (n_grid - 1) / (KDE_STEP * sigma))))
    m = (n_grid - 1) * refine + 1
    step = (hi - lo) / (m - 1)
    u = np.clip((x - lo) / step, 0, m - 1)
    j = np.minimum(np.floor(u).astype(int), m - 2)
    t = u - j
    counts = np.bincount(j, 1 - t, m) + np.bincount(j + 1, t, m)
    half = min(m - 1, int(np.ceil(10 * sigma / step)))
    offsets = step * np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma * n)
    density = oaconvolve(counts, kernel, mode="full")[half:half + m]
    return np.maximum(density[::refine], 0.0)


def reconstruction(run, draws, rng):
    """The whitened data of each detector, and the whitened signal of each posterior draw.

    The phase is not sampled, since the likelihood is marginalised over it, so for each draw we draw the phase from its
    conditional posterior given the other parameters, which is a von Mises distribution. Returns, for each detector,
    the times relative to the trigger [s], the whitened data and the whitened signals (one row per draw), in units of
    the standard deviation of the noise.
    """
    import jax
    import jax.numpy as jnp

    from .data import frequency_domain, recorded_window_power
    from .detectors import OMEGA_EARTH, detector, project, response, sidereal_time
    from .run import finite_detectors, get_event
    from .waveforms import phenomd

    data = run["info"]["data"]
    if "revision" in data:
        event, _ = get_event(run["info"]["event"], data["commit"])
    elif Path(data["source"]).is_dir():
        event, _ = get_event(data["source"])
    else:
        return None
    event, _ = finite_detectors(event)
    s = event.settings
    fd = frequency_domain(event, rule=recorded_window_power(run["info"], "none"))
    f = jnp.asarray(fd.f)
    gmst = sidereal_time(s["trigger_time"])
    t_trigger = s["trigger_time"] - fd.t_start
    dets = [detector(name) for name in event.detectors]
    weight = np.stack([4 * fd.df / fd.psd[det] for det in event.detectors])
    d = np.stack([fd.data[det] for det in event.detectors])
    p = {k: jnp.asarray(v) for k, v in draws.items()}
    p["t_c"] = p["t_c"] / 1e3

    if run["info"]["waveform"].startswith("IMRPhenomXPHM"):
        h = _precessing_signals(run["info"], event, fd, p, d, weight, rng)
    else:
        def signal(p):
            h_plus, h_cross = phenomd(f, p["M_c"], p["q"], p["chi_1"], p["chi_2"], p["d_L"], p["iota"], s["f_ref"])
            out = []
            for det in dets:
                f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
                out.append(project(f, h_plus, h_cross, f_plus, f_cross, t_trigger + p["t_c"] + delay))
            return jnp.stack(out)

        h = np.asarray(jax.jit(jax.vmap(signal))(p))
        d_h = np.sum(np.conj(d) * weight * h, axis=(1, 2))
        phase = rng.vonmises(-np.angle(d_h), np.abs(d_h))
        h = h * np.exp(1j * phase)[:, None, None]
    out = {}
    duration = s["duration"]
    for j, det in enumerate(event.detectors):
        rate = event.strain[det][2]
        n = round(duration * rate)
        args = (round(fd.f[0] / fd.df), np.sqrt(fd.psd[det] * duration / 2), n)
        out[det] = {"t": fd.t_start + np.arange(n) / rate - s["trigger_time"], "data": _whiten(d[j], *args),
                    "model": _whiten(h[:, j], *args)}
    return out


def _precessing_signals(info, event, fd, p, d, weight, rng):
    """The signal of each draw in each detector for a precessing waveform with higher modes, with the phase drawn from
    its conditional posterior: as in ``gwsl.likelihood.precessing_likelihood``, the signal is sum_m R_m exp(i m phi),
    so the likelihood of each phase on a grid follows from <d | R_m> and <R_m | R_m'>."""
    import jax
    import jax.numpy as jnp

    from . import xphm, xphm_st
    from .data import waveform_f_min
    from .detectors import OMEGA_EARTH, detector, response, sidereal_time
    from .likelihood import N_PHASE
    from .prior import component_masses, lal_frame_spins
    from .rungs import PRECESSING_PARAMETERS

    s = event.settings
    f = jnp.asarray(fd.f)
    if info["waveform"] == "IMRPhenomXPHM":
        pieces = xphm.mode_pieces
    else:                                   # the static settings of the SpinTaylor angles, as in the run
        prior = info["analysis"]["prior"]
        f_min = waveform_f_min(event, fd)
        total_mass = sum(component_masses(prior["M_c"][0], 1.0))
        eta = prior["q_min"] / (1 + prior["q_min"]) ** 2
        static = xphm_st.settings(f_min, s["f_ref"], fd.df, float(fd.f[-1]), 0.99 * total_mass, 0.99 * eta)
        pieces = lambda *args: xphm_st.mode_pieces(*args, f_min, fd.df, **static)
    dets = [detector(name) for name in event.detectors]
    gmst = sidereal_time(s["trigger_time"])
    t_trigger = s["trigger_time"] - fd.t_start
    group = jnp.asarray([[float(m == g) for m in xphm.M_PRIME] for g in (1, 2, 3, 4)])

    def modes(p):
        iota, chi_1, chi_2 = lal_frame_spins(p, s["f_ref"])
        m_1, m_2 = component_masses(p["M_c"], p["q"])
        h, t_plus, t_cross, _ = pieces(m_1, m_2, chi_1, chi_2, p["d_L"], iota, 0.0, f, s["f_ref"])
        out = []
        for det in dets:
            f_plus, f_cross, delay = response(det, p["ra"], p["dec"], p["psi"], gmst + OMEGA_EARTH * p["t_c"])
            shift = jnp.exp(-2j * jnp.pi * f * (t_trigger + p["t_c"] + delay))
            out.append(group @ (h * (f_plus * t_plus + f_cross * t_cross)) * shift)
        return jnp.stack(out)

    from .kernels import available

    if info["waveform"] != "IMRPhenomXPHM" and available("cpu"):          # the compiled waveform: nothing to compile
        r = kernel_responses(info, event, fd, {k: np.asarray(p[k], float) for k in PRECESSING_PARAMETERS})
    else:
        r = np.asarray(jax.jit(lambda q: jax.lax.map(modes, q, batch_size=10))({k: p[k] for k in PRECESSING_PARAMETERS}))
    z = np.einsum("dn,xdmn,dn->xm", np.conj(d), r, weight)                            # <d | R_m>, (draws, 4)
    g = np.einsum("xdmn,xdkn,dn->xmk", np.conj(r), r, weight)                          # <R_m | R_k>
    phases = 2 * np.pi * np.arange(N_PHASE) / N_PHASE
    e = np.exp(1j * np.arange(1, 5)[:, None] * phases[None, :])                        # (4, phases)
    log_l = np.real(z @ e) - 0.5 * np.real(np.einsum("mp,xmk,kp->xp", np.conj(e), g, e))
    prob = np.exp(log_l - log_l.max(axis=1, keepdims=True))
    pick = np.array([rng.choice(N_PHASE, p=row / row.sum()) for row in prob])
    phi = phases[pick] + rng.uniform(0, 2 * np.pi / N_PHASE, len(pick))
    return np.einsum("xdmn,xm->xdn", r, np.exp(1j * np.arange(1, 5)[None, :] * phi[:, None]))


def kernel_responses(info, event, fd, p, chunk=16):
    """The groups of modes R_m of IMRPhenomXPHM-SpinTaylor projected on each detector (draws, detectors, 4, n_freq),
    as in ``gwsl.likelihood.precessing_likelihood``, from the compiled waveform on the CPU (``xphm_st.h``, the
    waveform of the exact likelihood) at every frequency of ``fd``, with the end of the SpinTaylor angles of the run.
    ``p``: arrays of the parameters of ``gwsl.rungs.PRECESSING_PARAMETERS`` (t_c in seconds)."""
    import jax

    from .data import waveform_f_min
    from .detectors import OMEGA_EARTH, detector, response, sidereal_time
    from .kernels import SPINTAYLOR_TOLERANCE, spintaylor_pieces_many
    from .kernels.exact import _source
    from .xphm import M_PRIME

    s = event.settings
    f = np.asarray(fd.f, float)
    end = info.get("settings", {}).get("spintaylor_end", "root")
    pieces = spintaylor_pieces_many(waveform_f_min(event, fd), fd.df, float(f[-1]), SPINTAYLOR_TOLERANCE, end)
    keys = ("M_c", "q", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn")
    frame = np.asarray(_source({k: jax.numpy.asarray(p[k]) for k in keys}, float(s["f_ref"])), float)
    params = np.concatenate([frame[:, :8], np.asarray(p["d_L"], float)[:, None], frame[:, 8:9]], axis=1)
    gmst = sidereal_time(s["trigger_time"])
    t_trigger = s["trigger_time"] - fd.t_start
    group = np.asarray([[float(m == g) for m in M_PRIME] for g in (1, 2, 3, 4)])          # (4 groups, 5 modes)
    projections = []
    for name in event.detectors:
        det = detector(name)
        fp, fx, delay = (np.asarray(v, float) for v in jax.jit(jax.vmap(
            lambda ra, dec, psi, t, det=det: response(det, ra, dec, psi, gmst + OMEGA_EARTH * t)))(
            *(jax.numpy.asarray(p[k]) for k in ("ra", "dec", "psi", "t_c"))))
        projections.append((fp, fx, np.asarray(p["t_c"], float) + delay))
    out = np.empty((len(params), len(event.detectors), 4, len(f)), complex)
    for start in range(0, len(params), chunk):
        part = slice(start, start + chunk)
        z, ok = pieces(params[part], f, float(s["f_ref"]))
        h, t_plus, t_cross = z[:, 0], z[:, 1], z[:, 2]                                      # (n, 5, n_freq)
        for d, (fp, fx, time) in enumerate(projections):
            shift = np.exp(-2j * np.pi * f[None, :] * (t_trigger + time[part])[:, None])
            pattern = fp[part, None, None] * t_plus + fx[part, None, None] * t_cross
            out[part, d] = np.einsum("gm,nmf->ngf", group, h * pattern) * shift[:, None, :]
        out[part][~ok] = np.nan
    return out


def calibration_draws(run, n, rng):
    """Draws of the calibration of each detector from its posterior under a run of IMRPhenomXPHM-SpinTaylor: for each
    of n draws of the run's posterior (under the exact likelihood where the run was reweighted to it), a phase and then
    the values at the nodes from the Gaussian of the analytic calibration marginal at that phase
    (``gwsl.calibration.conditional_nodes`` and ``draw_nodes``). The algebra is in NumPy, as XLA's linear algebra on
    the CPU can hang in worker processes. Returns the prior (``calibration_prior``) and, for each detector, the values
    (n, 2, nodes) of the amplitude and the phase at the nodes; None where the run has no data or calibration."""
    from .calibration import SHIFT_MAX, calibrated, draw_nodes, event_calibration, spline_basis, variances
    from .data import frequency_domain, recorded_window_power
    from .likelihood import N_PHASE
    from .posterior import read
    from .run import finite_detectors, get_event
    from .rungs import PRECESSING_PARAMETERS

    info = run["info"]
    if "revision" not in info["data"]:
        return None
    event, _ = get_event(info["event"], info["data"]["commit"])
    event, _ = finite_detectors(event)
    prior = event_calibration(event)
    if prior is None:
        return None
    fd = frequency_domain(event, rule=recorded_window_power(info, "none"))
    x, w, exact = read(run["dir"], PRECESSING_PARAMETERS)
    pick = rng.choice(len(w), n, p=w if exact else w / w.sum())
    r = kernel_responses(info, event, fd, {k: v[pick] for k, v in x.items()})
    fc = calibrated(fd, prior)
    phases = 2 * np.pi * np.arange(N_PHASE) / N_PHASE
    e = np.exp(1j * np.arange(1, 5)[:, None] * phases[None, :])                        # (4, phases)
    host = {}
    for name in event.detectors:
        weight = 4 * fc.df / np.asarray(fc.psd[name])
        basis = spline_basis(fc.f, prior[name]["f"])
        pairs = (basis[:, :, None] * basis[:, None, :]).reshape(len(basis), -1)          # (n_freq, nodes^2)
        host[name] = (np.conj(np.asarray(fc.data[name])) * weight, weight, basis, np.asarray(variances(prior, [name])),
                      pairs)
    out = {name: np.empty((n, 2, len(prior[name]["f"]))) for name in event.detectors}
    for first in range(0, n, CALIBRATION_CHUNK):
        part = slice(first, min(first + CALIBRATION_CHUNK, n))
        log_l, conditional = 0.0, {}
        for d, name in enumerate(event.detectors):
            data, weight, basis, s2, pairs = host[name]
            x = r[part, d]                                                              # (draws, 4, n_freq)
            nodes = basis.shape[1]
            c = len(x)
            # the products over frequency as real matrix products, with the draws stacked into the matrices
            gram = (np.conj(x)[:, :, None] * x[:, None, :] * weight).reshape(c * 16, -1)  # (draws x (a, b), n_freq)
            g0 = gram.sum(axis=-1).reshape(c, 4, 4)
            log_l = log_l + np.real((x @ data) @ e) - 0.5 * np.real(np.einsum("ap,nab,bp->np", np.conj(e), g0, e))
            y = ((x * data).reshape(c * 4, -1) @ basis).reshape(c, 4, nodes)
            zz = np.einsum("ap,naj->npj", e, y)
            ww = (np.conj(e)[:, None, :] * e[None, :, :]).reshape(16, -1)                # ((a, b), phases)

            gram_re, gram_im = np.ascontiguousarray(gram.real), np.ascontiguousarray(gram.imag)
            table = np.concatenate([basis, pairs], axis=1)                              # (n_freq, nodes + nodes^2)
            re = (gram_re @ table).reshape(c, 16, -1).transpose(1, 0, 2).reshape(16, -1)
            im = (gram_im @ table).reshape(c, 16, -1).transpose(1, 0, 2).reshape(16, -1)
            # Re sum_ab ww[ab, p] (gram @ table)[n, ab, :], as (draws, phases, columns of the table)
            both = (ww.real.T @ re - ww.imag.T @ im).reshape(-1, c, nodes + nodes ** 2).transpose(1, 0, 2)
            hh = both[..., :nodes]                                                      # (draws, phases, nodes)
            hq = both[..., nodes:].reshape(c, -1, nodes, nodes)                         # (draws, phases, nodes, nodes)
            term, ok, means, ms = 0.0, True, [], []
            for g, v in ((np.real(zz) - hh, s2[:nodes]), (-np.imag(zz), s2[nodes:])):
                m = hq + np.diag(1 / v)
                mean = np.linalg.solve(m, g[..., None])[..., 0]
                logdet = np.linalg.slogdet(m)[1]
                term = term + 0.5 * np.einsum("npj,npj->np", g, mean) - 0.5 * logdet - 0.5 * np.sum(np.log(v))
                good = np.max(np.abs(mean) / np.sqrt(v), axis=-1) < SHIFT_MAX
                ok = ok & good
                means.append(np.where(good[..., None], mean, np.nan))
                ms.append(m)
            log_l = log_l + np.where(ok & np.isfinite(term), term, 0.0)
            conditional[name] = (np.concatenate(means, axis=-1), np.stack(ms, axis=2))
        for i in range(part.stop - part.start):
            row = log_l[i] if np.all(np.isfinite(log_l[i])) else np.zeros(N_PHASE)
            draw, _ = draw_nodes(row, {name: (mean[i], _Covariances(m[i])) for name, (mean, m) in conditional.items()},
                                 prior, rng)
            for name in event.detectors:
                out[name][part.start + i] = draw[name]
    return prior, out


class _Covariances:
    """The covariances of the calibration at the nodes at each phase, worked out only at the phase that is drawn:
    indexing gives the inverses of the two precision matrices at that phase (``draw_nodes`` reads one phase)."""

    def __init__(self, precision):
        self.precision = precision                                                      # (phases, 2, nodes, nodes)

    def __getitem__(self, j):
        cov = np.linalg.inv(self.precision[j])
        return (cov + np.swapaxes(cov, -1, -2)) / 2


def _whiten(x, i0, norm, n):
    """The whitened time series of a Fourier transform held from frequency bin i0 on, for a segment of n samples, in
    units of the standard deviation of the noise (norm is the square root of S_n T / 2)."""
    full = np.zeros(x.shape[:-1] + (n // 2 + 1,), complex)
    full[..., i0:i0 + x.shape[-1]] = x / norm
    return np.fft.irfft(full, n) * np.sqrt(n)



def compare(runs, samples, rng, keys=PARAMETERS):
    """The pooled equal-weight samples of all the runs, and for each parameter the largest Jensen-Shannon divergence
    between the one-dimensional marginals of any two runs [bits], with the two runs."""
    draws = [equal_weight(x, w, N_JSD, rng) for x, w in samples]
    pooled = _pool(draws)
    worst = {}
    for k in keys:
        pairs = [(jsd(draws[a][k], draws[b][k]), a, b) for a, b in combinations(range(len(runs)), 2)]
        worst[k] = max(pairs) if pairs else None
    return pooled, worst


def find_reference(root, event, waveform, rung):
    """The reference of a setup in a folder of results: the runs of the previous rung of the same waveform on the same
    event, or None for the first rung or if the previous rung has no runs."""
    n = int(rung.removeprefix("rung"))
    if n <= 1:
        return None
    previous = f"rung{n - 1}"
    runs = [{"dir": p.parent, "info": json.loads(p.read_text())}
            for p in sorted(Path(root).glob(f"{event}/{waveform}/{previous}/*/seed*/result.json"))]
    return {"name": _rung(previous), "runs": runs} if runs else None


def lvk_reference(runs):
    """The reference of a setup in the LVK's posterior for its event, reweighted to the prior of its runs."""
    return {"name": "LVK", "lvk": runs[0]["info"]}


def _reference(reference, rng, keys=PARAMETERS):
    """The pooled equal-weight samples, evidence (or None), total times and description of a reference."""
    if "lvk" in reference:
        from .lvk import reweighted

        lvk = reweighted(reference["lvk"])
        x = dict(lvk["samples"])
        x["chi_eff"], x["chi_p"] = effective_spins(x)
        x["t_c"] = 1e3 * x["t_c"]
        z, dz = lvk["log_bayes_factor"], lvk["log_bayes_factor_error"]
        text = (f"Reference: the LVK posterior ({lvk['analysis']}), reweighted to the prior of the runs (ESS "
                f"{lvk['ess']:,.0f})" + (f", with ln BF = {z:.2f} +/- {dz or 0:.2f} on that prior" if z is not None
                                         else "; the LVK released no evidence on this prior"))
        return {**reference, "label": "LVK, reweighted to our prior", "text": text,
                "pooled": equal_weight({k: x[k] for k in keys}, lvk["weights"], N_JSD, rng),
                "log_evidence": z, "log_evidence_spread": dz or 0.0, "times": {}}
    samples = [load_samples(r, keys) for r in reference["runs"]]
    pooled = _pool([equal_weight({k: x[k] for k in keys}, w, N_JSD, rng) for x, w in samples])
    z = np.array([evidence(r)[0] for r in reference["runs"]])
    spread = np.std(z, ddof=1) if len(z) > 1 else evidence(reference["runs"][0])[1]
    times = {}
    for r in reference["runs"]:
        times.setdefault(r["info"]["hardware"]["label"], []).append(_total(r["info"]))
    text = (f"Reference: {reference['name']} ({_count(len(reference['runs']), 'run')}), with ln Z = {z.mean():.2f} "
            f"+/- {spread:.2f}")
    return {**reference, "label": reference["name"], "text": text, "pooled": pooled, "log_evidence": float(z.mean()),
            "log_evidence_spread": float(spread), "times": {label: float(np.median(t)) for label, t in times.items()}}


def card(runs, folder, reference=None, rng=None, warnings=(), chosen=None):
    """Make the card of a setup from its runs: ``card.pdf`` and ``card.png`` in ``folder``.

    The ``reference`` (see ``find_reference`` and ``lvk_reference``) is drawn in grey under the runs, with the
    Jensen-Shannon divergence of all the runs together against it, its evidence, and its total time on the same
    hardware. The ``warnings`` (lines of text, e.g. flags from a comparison made elsewhere) go under what was run, in
    the colour of a warning. For IMRPhenomXPHM-SpinTaylor the card also shows the calibration of each detector under
    the run named ``chosen`` (its hardware and folder, e.g. ``rtx-4500-ada/seed1-escalated``, or the folder alone where
    the runs are on one kind of hardware; the first run if None).
    """
    import corner
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullFormatter

    from .plotting import C, use_style

    rng = np.random.default_rng(0) if rng is None else rng
    plt = use_style()
    tex = plt.rcParams["text.usetex"]
    keys = parameters(runs[0]["info"]["waveform"])
    samples = [load_samples(r, keys) for r in runs]
    # a parameter that the prior fixes (the sky position of GW170817) is kept for the reconstruction but not shown
    keys = [k for k in keys if any(np.ptp(x[k]) > 0 for x, _ in samples)]
    K = len(keys)
    pooled, worst = compare(runs, samples, rng, keys)
    ref = _reference(reference, rng, keys) if reference else None
    to_ref = {k: jsd(pooled[k], ref["pooled"][k]) for k in keys} if ref else None
    i = rng.choice(len(pooled["M_c"]), N_DRAWS, replace=False)
    rec = reconstruction(runs[0], {k: v[i] for k, v in pooled.items()}, rng)
    cal_run = next((r for r in runs if chosen in (Path(r["dir"]).name, _hardware_name(r))), runs[0])
    cal = None
    if runs[0]["info"]["waveform"] == "IMRPhenomXPHM-SpinTaylor":
        try:
            cal = calibration_draws(cal_run, N_CALIBRATION, np.random.default_rng(1))
        except Exception:                                       # noqa: BLE001 - the card is made without it
            cal = None
    labels = list(dict.fromkeys(r["info"]["hardware"]["label"] for r in runs))
    colours = run_colours(len(runs))
    style = {label: LINESTYLES[j % len(LINESTYLES)] for j, label in enumerate(labels)}
    info = runs[0]["info"]
    differ = _differences(runs)
    variants = any(variant(r) for r in runs)

    # the page is laid out in inches from the top left; the top holds the text and the table of runs, the bottom the
    # corner plot (left) and the reconstruction, evidences, times and agreement between the runs (right)
    W, row = 16.5, 0.24
    settings = _settings_lines(info, differ, tex, runs, ref)
    settings += [(_tex(part, tex), C["comparison"]) for line in warnings
                 for part in textwrap.wrap(line, 215, subsequent_indent="    ")]
    y_table = 1.25 + 0.24 * len(settings) + 0.15
    y_bottom = y_table + row * (len(runs) + 1) + 0.45
    n_det = len(info["analysis"]["detectors"])
    right = [("rec", 1.25 * n_det + 0.15), ("runs", 1.9 + 0.5 * variants), ("table", row * (K + 1) + 0.1)]
    if cal is not None:
        right.append(("calibration", 1.25 * n_det + 0.15))
    side = sum(h for _, h in right) + 0.75 * len(right)
    H = y_bottom + max(9.2, side + 0.25) + 0.3
    fig = plt.figure(figsize=(W, H))

    def box(x0, y0, w, h):
        return [x0 / W, 1 - (y0 + h) / H, w / W, h / H]

    # corner plot of every run, one colour per hardware, made first since corner needs the figure's only axes
    x0, y0, size = 0.95, y_bottom + 0.05, 8.3
    gs = fig.add_gridspec(K, K, left=x0 / W, right=(x0 + size) / W, top=1 - y0 / H, bottom=1 - (y0 + size) / H,
                          wspace=0.06, hspace=0.06)
    for a in range(K):
        for b in range(K):
            fig.add_subplot(gs[a, b])
    ranges = []
    for k in keys:
        lo, hi = np.quantile(pooled[k], [0.001, 0.999])
        if ref:
            a_, b_ = np.quantile(ref["pooled"][k], [0.001, 0.999])
            lo, hi = min(lo, a_), max(hi, b_)
        ranges.append((lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)))
    if ref:
        corner.corner(np.column_stack([ref["pooled"][k] for k in keys]), fig=fig, labels=[LABELS[k] for k in keys],
                      range=ranges, bins=30, smooth=1.0, levels=(0.68, 0.95), color=C["reference"],
                      plot_datapoints=False, fill_contours=True, max_n_ticks=3, label_kwargs={"fontsize": 15},
                      labelpad=0.1, hist_kwargs={"density": True, "histtype": "stepfilled", "alpha": 0.5, "lw": 0})
    if ref:
        fig.legend(handles=[Patch(color=C["reference"], alpha=0.5, lw=0, label=_tex(ref["label"], tex))],
                   loc="upper right", bbox_to_anchor=((x0 + size) / W, 1 - (y0 - 0.05) / H), fontsize=12,
                   frameon=False)
    for r, (x, w), c in zip(runs, samples, colours, strict=True):
        label = r["info"]["hardware"]["label"]
        corner.corner(np.column_stack([x[k] for k in keys]), weights=w, fig=fig, labels=[LABELS[k] for k in keys],
                      range=ranges, bins=30, smooth=1.0, levels=(0.68, 0.95), color=c,
                      plot_datapoints=False, plot_density=False, fill_contours=False, no_fill_contours=True,
                      max_n_ticks=3, label_kwargs={"fontsize": 15}, labelpad=0.1,
                      contour_kwargs={"linewidths": 1.0, "linestyles": style[label]},
                      hist_kwargs={"density": True, "histtype": "step", "lw": 1.0, "ls": style[label]})
    # ticks away from the edges of each panel, so that the labels of neighbouring panels never touch
    ticks = []
    for lo, hi in ranges:
        inner = (lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo))
        ticks.append([t for t in MaxNLocator(3).tick_values(*inner) if inner[0] <= t <= inner[1]])
    grid = np.array(fig.axes).reshape(K, K)
    for a in range(K):
        for b in range(a + 1):
            ax = grid[a, b]
            ax.tick_params(labelsize=9)
            ax.minorticks_off()
            ax.xaxis.set_major_locator(FixedLocator(ticks[b]))
            if b < a:
                ax.yaxis.set_major_locator(FixedLocator(ticks[a]))

    # title and what was run
    fig.text(0.5 / W, 1 - 0.35 / H, _tex(info["event"], tex), fontsize=26, va="top")
    fig.text(0.5 / W, 1 - 0.85 / H, _tex(f"{info['waveform']}, {_rung(info['rung'])}; {_count(len(runs), 'run')} on "
                                         f"{_count(len(labels), 'kind')} of hardware", tex), fontsize=15, va="top")
    for j, (text, c) in enumerate(settings):
        fig.text(0.5 / W, 1 - (1.3 + 0.24 * j) / H, text, fontsize=10.5, va="top", color=c)

    # the runs
    exact = any(evidence(r)[2] is not None for r in runs)
    cols = [("", 0.5), ("Hardware", 0.8), ("Seed", 4.0 if variants else 5.0), (r"$\ln Z$", 5.6), ("Iterations", 7.0),
            ("ESS", 8.0), ("Total", 8.9), ("Compilation", 10.0), ("JAX", 11.2), ("Code", 12.0), ("Finished", 13.2)]
    if exact:          # the ESS of the reweighting to the exact likelihood, and narrower columns after it
        cols = cols[:6] + [("Exact ESS", 8.8), ("Total", 10.0), ("Compilation", 10.9), ("JAX", 12.0), ("Code", 12.6),
                           ("Finished", 13.6)]
    rows = []
    for r in runs:
        i_ = r["info"]
        z, dz, ess = evidence(r)
        rows.append(["", _tex(_chip(i_["hardware"]), tex), _tex(_seed(r), tex), rf"${z:.2f} \pm {dz:.2f}$",
                     str(i_["n_iterations"]), f"{i_['ess']:,.0f}"] + ([f"{ess:.3f}" if ess is not None else "-"]
                                                                       if exact else [])
                    + [_duration(_total(i_)), _duration(i_["time_compile"]),
                       i_["code"].get("packages", {}).get("jax", "-"), f"{(i_['code']['commit'] or 'unknown')[:7]}",
                       i_["finished"][:16].replace("T", " ")])
    _table(fig, W, H, cols, rows, y_table, row, 16.0, fontsize=10.5)
    for j, r in enumerate(runs):
        y = 1 - (y_table + row * (j + 1.5)) / H
        label = r["info"]["hardware"]["label"]
        fig.add_artist(Line2D([0.5 / W, 0.72 / W], [y, y], transform=fig.transFigure, color=colours[j], lw=2.5,
                              ls=style[label]))

    # right column
    xr, wr = 10.4, 5.6
    y = y_bottom + 0.3
    t_lo = -float(np.clip(2.18 * (1.21 / np.median(pooled["M_c"])) ** (5 / 3) * (100 / 40.0) ** (8 / 3), 0.15, 0.4))
    tm = np.median(pooled["t_c"]) / 1e3
    axs = []
    for j, det in enumerate(info["analysis"]["detectors"]):
        ax = fig.add_axes(box(xr, y + 1.25 * j, wr, 1.15), sharex=axs[0] if axs else None)
        if rec is not None:
            d = rec[det]
            m = (d["t"] > tm + t_lo - 0.05) & (d["t"] < tm + 0.1)
            ax.plot(d["t"][m], d["data"][m], color=C["data"], lw=0.8, label="whitened data")
            lo, med, hi = np.percentile(d["model"][:, m], [5, 50, 95], axis=0)
            ax.fill_between(d["t"][m], lo, hi, color=C["reference"], alpha=0.6, lw=0,
                            label=r"signal, 90\% of the posterior" if tex else "signal, 90% of the posterior")
            ax.plot(d["t"][m], med, color=C["truth"], lw=0.8)
        ax.set_xlim(tm + t_lo, tm + 0.05)
        ax.text(0.985, 0.92, det, transform=ax.transAxes, fontsize=13, va="top", ha="right")
        ax.set_ylabel(r"$\sigma$", fontsize=13)
        ax.tick_params(labelsize=9)
        if j < n_det - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
        axs.append(ax)
    axs[-1].set_xlabel(r"$t - t_{\rm trig}$ [s]", fontsize=13)
    if rec is not None:
        axs[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10, ncol=2, frameon=False,
                      borderaxespad=0.1)
    y += 1.25 * n_det + 0.15 + 0.75

    a = fig.add_axes(box(xr, y, 2.5, 1.9))
    b = fig.add_axes(box(xr + 3.1, y, 2.5, 1.9))
    pos, xs, ticks = 0, [], []
    for label in labels:
        for r in runs:
            if r["info"]["hardware"]["label"] == label:
                xs.append(pos)
                ticks.append(_tex(_seed(r), tex))
                pos += 1
        pos += 1
    ordered = [r for label in labels for r in runs if r["info"]["hardware"]["label"] == label]
    t = np.array([_total(r["info"]) for r in ordered])
    for xx, r in zip(xs, ordered, strict=True):
        c = colours[runs.index(r)]
        a.errorbar(xx, *evidence(r)[:2], fmt="o", color=c, ms=5, lw=1.5)
        b.plot(xx, _total(r["info"]), "o", color=c, ms=5)
    if ref and ref["log_evidence"] is not None:
        z, dz = ref["log_evidence"], ref["log_evidence_spread"]
        a.axhspan(z - dz, z + dz, color=C["reference"], alpha=0.3, lw=0)
        a.axhline(z, color=C["reference"], lw=1.0)
        a.text(0.02, 0.96, _tex(ref["name"], tex), transform=a.transAxes, fontsize=9, color=C["reference"], va="top")
        start = 0
        for label in labels:
            n = sum(r["info"]["hardware"]["label"] == label for r in runs)
            if label in ref["times"]:
                b.plot([start - 0.4, start + n - 0.6], [ref["times"][label]] * 2, color=C["reference"], lw=1.5, ls="--")
                b.text(start - 0.4, ref["times"][label] * 1.15, _tex(ref["name"], tex), fontsize=9, color=C["reference"])
            start += n + 1
    a.ticklabel_format(axis="y", useOffset=False)
    a.set_ylabel(r"$\ln Z$", fontsize=13)
    b.set_yscale("log")
    b.set_ylabel(r"$t_{\rm total}$ [s]", fontsize=13)
    top = max([t.max(), *(ref["times"].values() if ref else [])])
    b.set_ylim(min(t.min(), top) / 3, top * 3)
    b.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.yaxis.set_minor_formatter(NullFormatter())
    for ax in (a, b):
        ax.set_xticks(xs, ticks, rotation=90 if variants else 0)
        ax.set_xlim(-0.8, pos - 1.2)
        ax.set_xlabel("seed", fontsize=13)
        ax.tick_params(labelsize=9)
        ax.minorticks_off()
    y += 1.9 + 0.75 + 0.5 * variants

    unit, per_bit = JSD_UNIT
    cols = [("Parameter", xr), ("Median, 90\\%" if tex else "Median, 90%", xr + 1.3),
            (f"Largest JSD [{unit}]", xr + 2.5)] + ([(f"JSD to {ref['name']} [{unit}]", xr + 4.05)] if ref else [])
    rows = []
    for k in keys:
        v = worst[k][0] if worst[k] is not None else None
        rows.append([LABELS[k], _interval(pooled[k]), "-" if v is None else f"{per_bit * v:.1f}"]
                    + ([f"{per_bit * to_ref[k]:.1f}"] if ref else []))
    _table(fig, W, H, cols, rows, y, row, xr + wr, fontsize=10.5)
    y += row * (K + 1) + 0.1 + 0.75
    if cal is not None:
        name = (f"seed {_seed(cal_run)}" + (f" on the {_chip(cal_run['info']['hardware'])}" if len(labels) > 1 else "")
                + (" (chosen run)" if chosen is not None else ""))
        _calibration_panels(fig, box, cal, xr, y, wr, tex, _tex(name, tex), C)

    made = f"gwsl {__version__} ({(_commit() or 'unknown commit')[:7]})"
    fig.text(0.5 / W, 0.2 / H, _tex(f"Made by {made} on {datetime.now(UTC):%Y-%m-%d} from the "
                                    f"{_count(len(runs), 'run')} in {info['event']}/{info['waveform']}/{info['rung']}. "
                                    "Each colour is one run and each line style one kind of hardware, and the contours "
                                    "hold 68 and 95 per cent of each run's posterior"
                                    + (f", with {ref['label']} in grey" if ref else "")
                                    + (" (posteriors and ln Z under the exact likelihood)" if exact else "")
                                    + ".\nThe signal is reconstructed from "
                                    f"{N_DRAWS} draws from all the runs together, with the phase drawn from its "
                                    "conditional posterior, and the largest JSD (in millibits, mbit) is between the one-dimensional marginals "
                                    f"of any two runs, from {N_JSD} samples of each."
                                    + (f" The calibration is drawn from its posterior under seed {_seed(cal_run)} at "
                                       f"{N_CALIBRATION} draws of that run's posterior, against the 90 per cent of its "
                                       "prior (dashed)." if cal is not None else ""), tex), fontsize=9,
             color=C["reference"], va="bottom", linespacing=1.5)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "card.pdf", bbox_inches=None)
    if not png_from_pdf(folder / "card.pdf", folder / "card.png", CARD_DPI):
        fig.savefig(folder / "card.png", dpi=CARD_DPI, bbox_inches=None)
    plt.close(fig)


def png_from_pdf(pdf, png, dpi):
    """Render the page of a PDF as a PNG with poppler's ``pdftoppm``, if it is installed: a card's text is set with
    LaTeX, and drawing it again for the PNG takes longer than rendering the PDF. Returns whether the PNG was made."""
    import shutil
    import subprocess

    exe = shutil.which("pdftoppm")
    if exe is None:
        return False
    png = Path(png)
    done = subprocess.run([exe, "-png", "-r", str(dpi), "-singlefile", str(pdf), str(png.with_suffix(""))],
                          check=False, capture_output=True)
    return done.returncode == 0 and png.exists()


def _calibration_panels(fig, box, cal, x0, y0, width, tex, name, C):
    """The amplitude and the phase of the calibration of each detector: the median and 90 per cent of the posterior
    draws of ``calibration_draws`` (orange) and the 90 per cent of the prior (dashed), against frequency."""
    from .calibration import spline_basis

    prior, draws = cal
    pct = r"\%" if tex else "%"
    rng = np.random.default_rng(2)
    for j, det in enumerate(draws):
        nodes = np.asarray(prior[det]["f"], float)
        f = np.geomspace(nodes[0], nodes[-1], 200)
        basis = spline_basis(f, nodes)
        mu = np.stack([prior[det]["mu_A"], prior[det]["mu_phi"]])
        sd = np.stack([prior[det]["sigma_A"], prior[det]["sigma_phi"]])
        sampled = mu[None] + sd[None] * rng.standard_normal((5000, 2, len(nodes)))
        for c, (scale, unit) in enumerate(((100.0, rf"$\delta A$ [{pct}]"), (180 / np.pi, r"$\delta\phi$ [deg]"))):
            ax = fig.add_axes(box(x0 + c * (width / 2 + 0.3), y0 + 1.25 * j, width / 2 - 0.3, 1.15))
            lo, hi = np.percentile((sampled[:, c] @ basis.T) * scale, [5, 95], axis=0)
            ax.plot(f, lo, "k--", lw=0.8)
            ax.plot(f, hi, "k--", lw=0.8)
            q5, q50, q95 = np.percentile((draws[det][:, c] @ basis.T) * scale, [5, 50, 95], axis=0)
            ax.fill_between(f, q5, q95, color=C["main"], alpha=0.4, lw=0)
            ax.plot(f, q50, color=C["main"], lw=1.2)
            ax.axhline(0, color="k", lw=0.5, alpha=0.3)
            ax.set_xscale("log")
            ax.set_xlim(f[0], f[-1])
            ax.minorticks_off()
            ticks = [t for t in (20, 50, 100, 200, 500, 1000, 2000) if f[0] <= t <= f[-1]]
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.tick_params(labelsize=8)
            ax.set_ylabel(unit, fontsize=10)
            ax.text(0.98, 0.92, det, transform=ax.transAxes, fontsize=11, va="top", ha="right")
            if j == len(draws) - 1:
                ax.set_xlabel("frequency [Hz]", fontsize=10)
            else:
                ax.set_xticklabels([])
            if j == 0 and c == 0:
                ax.set_title(f"calibration posterior, {name}", fontsize=10, loc="left")


def run_colours(n):
    """One colour per run, evenly spaced along the plasma colour map (without its palest end)."""
    from matplotlib import colormaps

    return [colormaps["plasma"](x) for x in (np.linspace(0.0, 0.85, n) if n > 1 else [0.55])]


def _table(fig, W, H, cols, rows, y0, row, x_end, fontsize):
    """A table with rules above and below the header and at the bottom, from y0 inches below the top of the page."""
    from matplotlib.lines import Line2D

    x0 = cols[0][1]
    for y in (y0, y0 + row, y0 + row * (len(rows) + 1) + 0.04):
        fig.add_artist(Line2D([x0 / W, x_end / W], [1 - y / H] * 2, transform=fig.transFigure, color="k", lw=0.8))
    for name, x in cols:
        fig.text(x / W, 1 - (y0 + row / 2) / H, name, fontsize=fontsize, va="center")
    for j, values in enumerate(rows):
        for (_, x), v in zip(cols, values, strict=True):
            fig.text(x / W, 1 - (y0 + row * (j + 1.5)) / H, v, fontsize=fontsize, va="center")


def _settings_lines(info, differ, tex, runs=(), ref=None):
    """The lines that say what was run and what it is compared with, with a warning if the runs do not share it."""
    from .plotting import C

    plain = [r for r in runs if not variant(r)] or list(runs)
    a, d, s = plain[0]["info"]["analysis"], info["data"], plain[0]["info"]["settings"]
    data = (f"{d['source']} at {d['revision']} (commit {d['commit'][:12]})" if "revision" in d else
            f"read from {d['source']}")
    lines = [(f"Data: {data}; {'+'.join(a['detectors'])}; a {a['duration']:g} s segment ending "
             f"{a['post_trigger_duration']:g} s after the trigger time, GPS {a['trigger_time']}; the band {_band(a)}; "
             f"a reference frequency of {a['f_ref']:g} Hz."),
             f"Prior: {_prior(a['prior'])}.",
             "Sampler: " + ", ".join(f"{k} = {v}" for k, v in s.items() if k not in PER_RUN and v not in (None, "")) + "."]
    if info["rung"] in DESCRIPTIONS:
        lines.append(f"{_rung(info['rung']).capitalize()}: {DESCRIPTIONS[info['rung']]}.")
    lines += _variant_lines(runs, plain[0])
    if ref:
        speed = []
        for label in dict.fromkeys(r["info"]["hardware"]["label"] for r in runs):
            if label in ref["times"]:
                mine = np.median([_total(r["info"]) for r in runs if r["info"]["hardware"]["label"] == label])
                name = _chip(next(r["info"]["hardware"] for r in runs if r["info"]["hardware"]["label"] == label))
                speed.append(f"{ref['times'][label] / mine:.1f} times faster on the {name}")
        lines.append(ref["text"] + (f"; this rung is {', '.join(speed)} (median total time)" if speed else "") + ".")
    out = [(_tex(part, tex), "k") for line in lines for part in textwrap.wrap(line, 215, subsequent_indent="    ")]
    if differ:
        out.append((_tex(f"Warning: the runs do not all share the same {', '.join(differ)}.", tex), C["comparison"]))
    return out


def _pool(draws):
    """Equal-weight samples of several runs put together."""
    return {k: np.concatenate([d[k] for d in draws]) for k in draws[0]}


def _total(info):
    """The total time of a run [s]: the sampling time for runs that record nothing else."""
    return info.get("time_total", info["time_sampling"])


def _chip(hw):
    name = hw["name"].replace("NVIDIA ", "")
    if hw.get("platform") == "cpu":
        name = f"{name[:40]}, {hw.get('threads')} threads"
    return name


def setup_readme(folder, runs):
    """The README of a setup, which shows the card."""
    event, waveform, rung = setup_of(runs[0])
    reruns = sorted({variant(r) for r in runs} - {""})
    text = (f"# {event}: {waveform}, {_rung(rung)}\n\n"
            f"Every run of {waveform} at {_rung(rung)} on {event}: {_count(len(runs), 'run')} on "
            f"{_count(len({r['info']['hardware']['label'] for r in runs}), 'kind')} of hardware. The card is "
            "[card.pdf](card.pdf), and each run is in `<hardware>/seed<N>/`"
            + (f" (the reruns in `<hardware>/seed<N>-<variant>/`: {', '.join(reruns)})" if reruns else "")
            + ".\n\n![The card](card.png)\n")
    (folder / "README.md").write_text(text)


def event_card(root, event, setups):
    """Write the README of an event, with one line per setup."""
    lines = [f"# {event}", "", (f"The results for {event}, with one line per setup (a waveform and a rung of the ladder). "
             "Each setup has its own card, with every run of it."), "",
             "| Waveform | Rung | Runs | Hardware | ln Z | Total time (median) |", "|---|---|---|---|---|---|"]
    lines += [_setup_row(s, Path(root) / event) for s in setups]
    (Path(root) / event / "README.md").write_text("\n".join(lines) + "\n")


LADDER = """The runs of the ladder of [gw-speed-limit](https://github.com/speed-limits/gw-speed-limit), i.e. every rung of every
ladder, each run with several seeds and on several kinds of hardware, so that both the posteriors and the run times
can be compared."""


def _window_note(setups):
    """A paragraph of the README on the power of the window in the PSD, where any run goes without it."""
    applied = [_analysis(r["info"])["window_power"] for s in setups for r in s["runs"]]
    if all(applied):
        return ""
    which = "The runs" if not any(applied) else f"{applied.count(False)} of the {len(applied)} runs"
    return f"""
## The power of the window

The LVK analyses of GWTC-1 to GWTC-3 multiplied the PSD by the power of the Tukey window of the segment,
$\\overline{{w^2}}$, and `gwsl catalogue run` does the same for the events of those releases (`--window-power lvk`,
its default), as do the runs of the catalogue ([speed-limits/catalogue](https://huggingface.co/datasets/speed-limits/catalogue)).
The ladder is run without the factor (`--window-power none`, the default of `gwsl run`, `gwsl ladder` and `gwsl pp`).
{which} here do not (`analysis.window_power` in `result.json`; runs from before it was recorded had no factor), so
their likelihood is that of a PSD larger by $1/\\overline{{w^2}}$. For GW150914, whose 4 s segment has
$\\overline{{w^2}} = 0.875$, ln Z is about 261 without the factor and about 303 with it; for the 128 s segment of
GW170817 ($\\overline{{w^2}} = 0.996$), ln L at the peak changes by about 2.
"""


RUN_COLUMNS = ["event", "waveform", "rung", "hardware", "seed", "variant", "log_evidence", "log_evidence_error",
               "log_evidence_exact", "log_evidence_exact_error", "ess_exact", "n_iterations", "ess", "time_total",
               "time_sampling", "time_compile", "code_commit", "data_revision", "finished", "path"]


def write_runs(root, runs, annotations=None):
    """Write ``runs.csv`` in ``root``: one row per run (folders under ``root``), with the ``annotations`` of the runs
    (see ``build``) as extra columns."""
    root = Path(root)
    extra = (annotations or {}).get("runs", {})
    more = list(dict.fromkeys(k for v in extra.values() for k in v))
    columns = [*RUN_COLUMNS, *more]
    with open(root / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in runs:
            i = r["info"]
            z, dz, ess = evidence(r)
            exact = [f"{z:.4f}", f"{dz:.4f}", f"{ess:.4f}"] if ess is not None else ["", "", ""]
            w.writerow([i["event"], i["waveform"], i["rung"], i["hardware"]["label"], i["settings"]["seed"],
                        variant(r), f"{i['log_evidence']:.4f}", f"{i['log_evidence_error']:.4f}", *exact,
                        i["n_iterations"], f"{i['ess']:.1f}", f"{_total(i):.2f}", f"{i['time_sampling']:.2f}",
                        f"{i['time_compile']:.2f}", i["code"]["commit"], i["data"].get("revision", i["data"]["source"]),
                        i["finished"], _rel(r["dir"], root),
                        *(_cell(extra.get(_rel(r["dir"], root), {}).get(k)) for k in more)])


def dataset_card(root, setups, repo_id=None, title="gw-speed-limit: the ladder", about=LADDER, notes="",
                 annotations=None, window_note=True):
    """Write the README of the whole folder, and ``runs.csv``. The ``title``, the paragraph ``about`` the runs and
    the ``notes`` after the layout (Markdown) say what the folder is; by default, the ladder. The ``annotations`` of
    the runs (see ``build``) are extra columns of ``runs.csv``. ``window_note``: the section on runs without the
    power of the window in the PSD (``_window_note``), which the catalogue leaves out since it says it itself."""
    root = Path(root)
    repo_id = repo_id or "<namespace>/<name>"
    write_runs(root, [r for s in setups for r in s["runs"]], annotations)
    n_runs = sum(len(s["runs"]) for s in setups)
    example = (f"root = snapshot_download(\"{repo_id}\", repo_type=\"dataset\", allow_patterns=\"{setups[0]['event']}/"
               f"{setups[0]['waveform']}/{setups[0]['rung']}/*\")") if setups else ""
    extra = ""
    if any((r["dir"] / "exact.npz").exists() for s in setups for r in s["runs"]):
        extra += "\n  exact.npz                                the posterior reweighted to the exact likelihood (gwsl reweight)"
    if any(variant(r) for s in setups for r in s["runs"]):
        extra += ("\n<event>/<waveform>/<rung>/<hardware>/seed<N>-<variant>/"
                  "\n                                           a rerun of seed N with other settings or code, as above")
    text = f"""---
license: cc-by-4.0
pretty_name: {title.replace(":", ",")}
tags:
- gravitational-waves
- parameter-estimation
configs:
- config_name: default
  data_files:
  - split: train
    path: runs.csv
---

# {title}

{about} The data for every event come from
[speed-limits/lvk-catalogue](https://huggingface.co/datasets/speed-limits/lvk-catalogue), and every run records the
revision of the dataset it used. At present there {'is' if len(setups) == 1 else 'are'} {_count(len(setups), 'setup')}
and {_count(n_runs, 'run')}:

| Event | Waveform | Rung | Runs | Hardware | ln Z | Total time (median) |
|---|---|---|---|---|---|---|
""" + "\n".join(f"| [{s['event']}]({s['event']}) " + _setup_row(s, root) for s in setups) + f"""

## Layout

```
README.md                                  this card
runs.csv                                   one row per run
<event>/README.md                          the setups of an event
<event>/<waveform>/<rung>/card.pdf         every run of a setup on one page (card.png is the same page)
<event>/<waveform>/<rung>/<hardware>/seed<N>/
  result.json                              what was run and on what, the evidence and the run times
  samples.npz                              samples, posterior weights, log likelihoods and log priors{extra}
```

The hardware folders are named by a short label of the chip, e.g. `rtx-4500-ada` or `a100-sxm4-80gb` for a GPU, and
`intel-core-i9-14900k-16t` for a CPU with 16 threads. The runs of a setup can be downloaded as follows:

```python
from huggingface_hub import snapshot_download

{example}
```

The cards are made from the runs by `gwsl cards`.
""" + (_window_note(setups) if window_note else "") + (f"\n{notes.strip()}\n" if notes else "")
    (root / "README.md").write_text(text)


def build(root, repo_id=None, only=None, log=print, reference="rung", jobs=1, annotations=None, hardware=None,
          **readme):
    """Make the card of every setup under ``root`` (or only of the setups in ``only``, a set of (event, waveform,
    rung)), and the READMEs of the events and of the folder (``readme``: the arguments of ``dataset_card``). With
    ``hardware`` (a label, e.g. ``rtx-4500-ada``) only the runs on that hardware go on the cards, the READMEs and
    ``runs.csv``.

    The reference of each card is the previous rung (``reference="rung"``) or the LVK posterior (``"lvk"``). With
    ``jobs`` > 1 the cards are made in that many processes. ``annotations`` holds what a comparison made elsewhere
    says of the runs: ``{"runs": {<run folder>: {<column>: <value>}}, "setups": {<setup folder>: [<warning>]}}``, with
    the folders relative to ``root``; the columns go in ``runs.csv`` and the warnings on the cards."""
    annotations = annotations or {}
    runs = [r for r in find_runs(root) if hardware is None or r["info"]["hardware"]["label"] == hardware]
    setups, todo = [], []
    for key in sorted({setup_of(r) for r in runs}):
        mine = [r for r in runs if setup_of(r) == key]
        folder = Path(root).joinpath(*key)
        if only is None or key in only:
            ref = lvk_reference(mine) if reference == "lvk" else find_reference(root, *key)
            chosen = next((_hardware_name(r) for r in mine
                           if "chosen" in annotations.get("runs", {}).get(_rel(r["dir"], root), {}).get("flags", [])),
                          None)
            todo.append((key, mine, folder, ref, annotations.get("setups", {}).get("/".join(key), []), chosen))
        setups.append({"event": key[0], "waveform": key[1], "rung": key[2], "runs": mine, "folder": folder,
                       "hardware": _by_hardware(mine)})
    if jobs > 1:
        import os
        from multiprocessing import get_context

        # one thread of linear algebra in each process (unless set otherwise): a card is faster on one thread than on
        # several, and the processes already use the cores
        threads = {k: os.environ.get(k) for k in THREAD_VARIABLES}
        os.environ.update({k: v or "1" for k, v in threads.items()})
        try:
            with get_context("spawn").Pool(jobs) as pool:
                for key, n in pool.imap_unordered(_setup_card, todo):
                    if log:
                        log(f"{'/'.join(key)}: {_count(n, 'run')}")
        finally:
            for k, v in threads.items():
                if v is None:
                    os.environ.pop(k, None)
    else:
        for item in todo:
            if log:
                log(f"{'/'.join(item[0])}: {_count(len(item[1]), 'run')}")
            _setup_card(item)
    for event in sorted({s["event"] for s in setups}):
        event_card(root, event, [s for s in setups if s["event"] == event])
    dataset_card(root, setups, repo_id, annotations=annotations, **readme)
    return setups


def _setup_card(item):
    """The card and README of one setup."""
    key, runs, folder, ref, warnings, chosen = item
    card(runs, folder, ref, warnings=warnings, chosen=chosen)
    setup_readme(folder, runs)
    return key, len(runs)


def injection_files(root):
    """The files of the P-P tests in a folder of results, relative to it: the set of each waveform
    (``<event>/<waveform>/injections.json``), every injection run (``inj<N>/result.json`` and ``samples.npz``) and the
    score of each folder of hardware (``pp.json``, ``pp.pdf``, ``stream.json``)."""
    root = Path(root)
    patterns = ["*/*/injections.json", "*/*/rung*/*/inj*/result.json", "*/*/rung*/*/inj*/samples.npz",
                "*/*/rung*/*/pp.json", "*/*/rung*/*/pp.pdf", "*/*/rung*/*/stream.json"]
    return sorted({p.relative_to(root) for pattern in patterns for p in root.glob(pattern)})


def publish(root, repo_id, private=True, message=None, log=print):
    """Add the runs in a local folder to a dataset on Hugging Face, and remake the cards of their setups.

    The local folder only needs to hold the new runs. The other runs of the same setups are downloaded from the
    dataset (their ``card.npz`` where they have one, see ``gwsl.posterior``, else their ``samples.npz``), the cards of those setups are remade from all of them, and the new runs and the cards are committed
    together. The commit is made on top of the revision that was downloaded, so if someone else publishes to the
    dataset in the meantime it fails, and running it again remakes the cards with their runs included. A run that is
    already in the dataset at the same path is replaced. The dataset is created (private) if it does not exist.

    The injections of P-P tests in the folder (``injection_files``) are added as they are, without cards.
    """
    import shutil
    import tempfile

    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

    from .posterior import CARD_DATA, has_posterior
    from .posterior import write as write_card_data

    local = find_runs(root)
    injections = injection_files(root)
    if not local and not injections:
        raise FileNotFoundError(f"there are no runs in {root}")
    touched = {setup_of(r) for r in local}
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    head = api.repo_info(repo_id, repo_type="dataset").sha
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        previous = {(e, w, f"rung{int(r.removeprefix('rung')) - 1}") for e, w, r in touched}
        setups = ["/".join(k) for k in touched | previous]
        patterns = ["*/*/*/*/seed*/result.json", *(f"{k}/*/seed*/{n}" for k in setups for n in ("exact.npz", CARD_DATA))]
        snapshot_download(repo_id, repo_type="dataset", revision=head, local_dir=stage, allow_patterns=patterns)
        # samples.npz only for the runs of those setups without card.npz (see gwsl.posterior)
        lacking = sorted({r["dir"].relative_to(stage).as_posix() for r in find_runs(stage)
                          if "/".join(setup_of(r)) in setups and not has_posterior(r["dir"])})
        if lacking:
            snapshot_download(repo_id, repo_type="dataset", revision=head, local_dir=stage,
                              allow_patterns=[f"{p}/samples.npz" for p in lacking])
        files = []
        for r in local:
            path = r["dir"].relative_to(root)
            (stage / path).mkdir(parents=True, exist_ok=True)
            for name in ("result.json", "samples.npz", "exact.npz", CARD_DATA):
                if (r["dir"] / name).exists():
                    shutil.copyfile(r["dir"] / name, stage / path / name)
                    files.append(path / name)
            if not (stage / path / CARD_DATA).exists() and write_card_data(stage / path) is not None:
                files.append(path / CARD_DATA)
        if local:
            build(stage, repo_id, only=touched, log=log)
            files += [Path(*k) / name for k in sorted(touched) for name in ("card.pdf", "card.png", "README.md")]
            files += [Path(e) / "README.md" for e in sorted({k[0] for k in touched})]
            files += [Path("README.md"), Path("runs.csv")]
        operations = [CommitOperationAdd(f.as_posix(), str(stage / f)) for f in files]
        operations += [CommitOperationAdd(f.as_posix(), str(Path(root) / f)) for f in injections]
        n_injections = sum(f.name == "result.json" for f in injections)
        parts = [f"{_count(len(local), 'run')} to " + ", ".join("/".join(k) for k in sorted(touched))] if local else []
        parts += [f"{_count(n_injections, 'injection')} of P-P tests"] if n_injections else []
        default = "Add " + " and ".join(parts)
        return api.create_commit(repo_id, operations, commit_message=message or default, repo_type="dataset",
                                 parent_commit=head)


def _cell(value):
    """A value of ``runs.csv``: lists joined with spaces, nothing for None."""
    if value is None:
        return ""
    return " ".join(map(str, value)) if isinstance(value, list | tuple) else value


def _rung(rung):
    return rung.replace("rung", "rung ")


def _tex(text, tex):
    if not tex:
        return text
    for c in "_%&#{}":
        text = text.replace(c, "\\" + c)
    return text.replace("<", "$<$").replace(">", "$>$")


def _rel(path, start):
    return Path(path).relative_to(start).as_posix()


def _count(n, word):
    return f"{n} {word}{'s' if n != 1 else ''}"


def _duration(t):
    if t < 120:
        return f"{t:.1f} s"
    if t < 7200:
        return f"{t / 60:.1f} min"
    return f"{t / 3600:.1f} h"


def _interval(x):
    lo, med, hi = np.quantile(x, [0.05, 0.5, 0.95])
    width = min(med - lo, hi - med)
    digits = max(0, 1 - int(np.floor(np.log10(width)))) if width > 0 else 2
    return f"${med:.{digits}f}^{{+{hi - med:.{digits}f}}}_{{-{med - lo:.{digits}f}}}$"


def _by_hardware(runs):
    out = {}
    for r in runs:
        out.setdefault(r["info"]["hardware"]["name"], []).append(r)
    return out


def _setup_row(s, start):
    runs = s["runs"]
    z = [evidence(r)[0] for r in runs if not variant(r)] or [evidence(r)[0] for r in runs]    # the reruns aside
    times = "; ".join(f"{name.replace('NVIDIA ', '')}: {_duration(np.median([_total(r['info']) for r in rs]))}"
                      for name, rs in s["hardware"].items())
    lnz = f"{np.mean(z):.2f} ± {np.std(z, ddof=1):.2f}" if len(z) > 1 else f"{z[0]:.2f}"
    return (f"| {s['waveform']} | [{_rung(s['rung'])}]({_rel(s['folder'], start)}) | {len(runs)} | "
            f"{', '.join(n.replace('NVIDIA ', '') for n in s['hardware'])} | {lnz} | {times} |")


def _band(a):
    lo, hi = set(a["f_min"].values()), set(a["f_max"].values())
    if len(lo) == 1 and len(hi) == 1:
        return f"{lo.pop():g} to {hi.pop():g} Hz"
    return ", ".join(f"{det} {a['f_min'][det]:g} to {a['f_max'][det]:g} Hz" for det in a["detectors"])


def _prior(p):
    return (f"a detector-frame chirp mass from {p['M_c'][0]:.2f} to {p['M_c'][1]:.2f} solar masses, a mass ratio above "
            f"{p['q_min']:g}, spin magnitudes below {p['a_max']:g}, a luminosity distance from {p['d_L'][0]:g} to "
            f"{p['d_L'][1]:g} Mpc and an arrival time within {p['t_c'][0]:+.3g} to {p['t_c'][1]:+.3g} s of the trigger")


PER_RUN = ("seed", "log_x0")       # sampler settings of each run: its seed, and the start of its prior volume


def _analysis(i):
    """The analysis settings of a run, as the runs of a setup should share them. Records written before the
    ``window_power`` of the PSD was recorded had no factor, and ``lvk_prior`` is a record of the LVK prior of the event
    (which the data already pin down) rather than a setting, so neither makes the runs differ by being missing."""
    a = {k: v for k, v in i["analysis"].items() if k != "lvk_prior"}
    a["window_power"] = a.get("window_power", {}).get("applied", False)
    return a


def _settings(i):
    """The settings of a run, as the runs of a setup should share them. A run of IMRPhenomXPHM-SpinTaylor records
    ``spintaylor_end`` only where it was given, so one without it took the rung's default (``root``)."""
    s = {k: v for k, v in i["settings"].items() if k not in PER_RUN}
    if i.get("waveform") == "IMRPhenomXPHM-SpinTaylor":
        s.setdefault("spintaylor_end", "root")
    return s


CHECKS = {"data": lambda i: {k: v for k, v in i["data"].items() if k != "source"},
          "analysis settings": _analysis,
          "sampler settings": _settings}


def _hardware_name(run):
    """``<hardware>/<folder>`` of a run, e.g. ``rtx-4500-ada/seed1``: its name among the runs of a setup."""
    return f"{run['info']['hardware']['label']}/{Path(run['dir']).name}"


def _differences(runs):
    """The parts of the record that should be shared by the runs of a setup of the same variant, but are not."""
    out = []
    for v in dict.fromkeys(variant(r) for r in runs):
        mine = [r["info"] for r in runs if variant(r) == v]
        out += [name for name, get in CHECKS.items() if any(get(i) != get(mine[0]) for i in mine[1:])]
    return list(dict.fromkeys(out))


def _variant_lines(runs, plain):
    """One line per variant of rerun: what its runs do differently from the plain runs (``plain`` is one of them)."""
    lines = []
    for v in dict.fromkeys(variant(r) for r in runs if variant(r)):
        i, p = next(r["info"] for r in runs if variant(r) == v), plain["info"]
        diff = [f"{k} = {i['settings'][k]}" for k in i["settings"]
                if k not in PER_RUN and i["settings"][k] != p["settings"].get(k)]
        diff += [name for name in ("data", "analysis settings") if CHECKS[name](i) != CHECKS[name](p)]
        if i["code"].get("commit") != p["code"].get("commit"):
            diff.append(f"code {(i['code'].get('commit') or 'unknown')[:7]}")
        lines.append(f"Runs marked {v}: " + (", ".join(diff) if diff else "the same recorded settings as the others")
                     + ".")
    return lines


def _seed(run):
    """The seed of a run as the card shows it, with its variant."""
    v = variant(run)
    return str(run["info"]["settings"]["seed"]) + (f" {v}" if v else "")
