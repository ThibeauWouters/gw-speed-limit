"""Orbit-averaged SpinTaylorT4 precession equations used by IMRPhenomX SpinTaylor angles.

Port of the pieces of ``LALSimInspiralSpinTaylor.c`` exercised by
``IMRPhenomX_InspiralAngles_SpinTaylor`` (``LALSimIMRPhenomX_precession.c``):

* ``XLALSimInspiralSpinTaylorT4Setup`` with phaseO=7, spinO=6, tideO=12 (no tides,
  lambda=0), lscorr=0, phenomtp=0 and BH quadrupole parameters (quadparam=1 by default).
* ``XLALSimInspiralSpinTaylorT4DerivativesAvg`` / ``XLALSimInspiralSpinDerivativesAvg``.
* ``XLALSimInspiralSpinTaylorStoppingTest``.

LAL integrates the system with GSL's adaptive RKF45 (``gsl_odeiv_step_rkf45`` with the
standard ``y`` control, tolerances 1e-12) inside ``XLALAdaptiveRungeKutta4Hermite`` and
interpolates onto a uniform time grid.  ``integrate_rkf45_hermite`` replicates that
algorithm step for step (accept/reject logic, step-size update, stopping test, Hermite
interpolation) inside a ``jax.lax.scan`` over a static maximum number of step attempts,
so that the set of grid samples (in particular the last one, which sets the end of the
PN inspiral) matches LAL.

State vector (14 components, time in units of total mass M), as in LAL:
    y = [phi, omega, LNhat(3), S1(3), S2(3), E1(3)]
with omega = pi M f_GW and spins normalised by M^2 (S_i = (m_i/M)^2 chi_i).
The phase and E1 do not feed back into the other variables, but GSL's step-size
control uses the error estimate of *all* components, so they are evolved too.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from gwsl.ripple_st.constants import PI

EULER_GAMMA = 0.577215664901532860606512090082402431


class SpinTaylorT4Coeffs(NamedTuple):
    """Constant coefficients of the orbit-averaged SpinTaylorT4 system."""

    eta: Array
    wdotnewt: Array
    wdotcoeff: Array  # (8,)
    wdotlogcoeff: Array
    wdot3S1O: Array
    wdot3S2O: Array
    wdot4S1S2Avg: Array
    wdot4S1OS2OAvg: Array
    wdot4S1S1: Array  # S1S1Avg + QMS1S1Avg
    wdot4S2S2: Array
    wdot4S1OS1O: Array  # S1OS1OAvg + QMS1OS1OAvg
    wdot4S2OS2O: Array
    wdot5S1O: Array
    wdot5S2O: Array
    wdot6S1O: Array
    wdot6S2O: Array
    wdot6S1S2Avg: Array
    wdot6S1OS2OAvg: Array
    wdot6S1S1: Array
    wdot6S2S2: Array
    wdot6S1OS1O: Array
    wdot6S2OS2O: Array
    # spin precession
    S1dot3: Array
    S2dot3: Array
    S1dot4QMS1OAvg: Array
    S2dot4QMS2OAvg: Array
    S1dot5: Array
    S2dot5: Array
    S1dot6S2Avg: Array
    S2dot6S1Avg: Array
    S1dot6S2OAvg: Array
    S1dot6S1OAvg: Array
    S2dot6S1OAvg: Array
    S2dot6S2OAvg: Array
    S1dot6QMS1OAvg: Array
    S2dot6QMS2OAvg: Array
    L1PN: Array
    omegashiftS1: Array
    omegashiftS2: Array
    # energy (stopping test)
    Ecoeff: Array  # (8,)
    E3S1O: Array
    E3S2O: Array
    E4S1S2Avg: Array
    E4S1OS2OAvg: Array
    E4QMS1S1Avg: Array
    E4QMS2S2Avg: Array
    E4QMS1OS1OAvg: Array
    E4QMS2OS2OAvg: Array
    E5S1O: Array
    E5S2O: Array
    E6S1S2Avg: Array
    E6S1OS2OAvg: Array
    E6S1S1: Array
    E6S2S2: Array
    E6S1OS1O: Array
    E6S2OS2O: Array


def _t4_coeffs(**kw) -> SpinTaylorT4Coeffs:
    return SpinTaylorT4Coeffs(**{k: jnp.asarray(v) for k, v in kw.items()})


S1DOT4S2AVG = 0.5  # XLALSimInspiralSpinDot_4PNS2CoeffAvg
S1DOT4S2OAVG = -1.5  # XLALSimInspiralSpinDot_4PNS2OCoeffAvg


def spintaylor_t4_coeffs(
    m1: Float[Array, ""] | float,
    m2: Float[Array, ""] | float,
    quadparam1: float = 1.0,
    quadparam2: float = 1.0,
) -> SpinTaylorT4Coeffs:
    """Coefficients of XLALSimInspiralSpinTaylorT4Setup (phaseO=7, spinO=6, no tides).

    m1, m2 in solar masses (only the ratios matter).
    """
    M = m1 + m2
    m1M = m1 / M
    m2M = m2 / M
    eta = m1M * m2M
    pi = PI

    wdotcoeff = jnp.array(
        [
            1.0,
            0.0,
            -(1.0 / 336.0) * (743.0 + 924.0 * eta),
            4.0 * pi,
            (34103.0 + 122949.0 * eta + 59472.0 * eta * eta) / 18144.0,
            -(1.0 / 672.0) * pi * (4159.0 + 15876.0 * eta),
            (
                16447.322263 / 139.7088
                - 1712.0 / 105.0 * EULER_GAMMA
                - 561.98689 / 2.17728 * eta
                + pi * pi * (16.0 / 3.0 + 451.0 / 48.0 * eta)
                + 541.0 / 896.0 * eta * eta
                - 5605.0 / 2592.0 * eta * eta * eta
                - 856.0 / 105.0 * jnp.log(16.0)
            ),
            (pi / 12096.0) * (-13245.0 + 717350.0 * eta + 731960.0 * eta * eta),
        ]
    )

    def w3SO(m):
        return -19.0 / 6.0 - 25.0 / 4.0 / m

    def w4S1S1(m):
        return 7.0 / 96.0 / m / m

    def w4S1OS1O(m):
        return -1.0 / 96.0 / m / m

    def w4QMS1S1(m):
        return -2.5 / m / m

    def w4QMS1OS1O(m):
        return 7.5 / m / m

    def w5SO(m):
        return -809.0 / (84.0 * m) + 13.795 / 1.008 - 527.0 * m / 24.0 - 79.0 * m * m / 6.0

    def w6SO(m):
        return pi * (-37.0 / 3.0 - 151.0 / 6.0 / m)

    def w6S1S1(m):
        return 101.9 / (6.4 * m * m) + 2.51 / (5.76 * m) + 13.33 / 5.76

    def w6S1OS1O(m):
        return -49.3 / (6.4 * m * m) + 197.47 / (5.76 * m) + 56.45 / 5.76

    def w6QMS1S1(m):
        return -6.59 / (2.24 * m * m) + 7.3 / (4.8 * m) - 43.0 / 4.0

    def w6QMS1OS1O(m):
        return 19.77 / (2.24 * m * m) - 7.3 / (1.6 * m) + 129.0 / 4.0

    def sdot3(m):
        return 3.0 / 2.0 - m - m * m / 2.0

    def sdot5(m):
        return (
            9.0 / 8.0
            - m / 2.0
            + 7.0 * m * m / 12.0
            - 7.0 * m * m * m / 6.0
            - m * m * m * m / 24.0
        )

    def sdot4QMSO(m):
        return 1.5 * (1.0 - 1.0 / m)

    def sd6S2(m):
        return -1.5 - m

    def sd6S2n(m):
        return 1.5 + 2.0 * m + m * m

    def sd6S2v(m):
        return 1.5 + m

    def sd6S1n(m):
        return 3.5 - 3.0 / m - 0.5 * m * m

    def sd6S1v(m):
        return 3.0 - 1.5 * m - 1.5 / m

    def sd6QMSn(m):
        return 3.0 * (0.5 / m + 1.0 - m - 0.5 * m * m)

    def sd6QMSv(m):
        return 3.0 * (1.0 / m - 1.0)

    def sd6S2Avg(m):
        return sd6S2(m) + 0.5 * (sd6S2n(m) + sd6S2v(m))

    def sd6S2OAvg(m):
        return -0.5 * (sd6S2n(m) + sd6S2v(m))

    def sd6S1OAvg(m):
        return -0.5 * (sd6S1n(m) + sd6S1v(m))

    def sd6QMSOAvg(m):
        return -0.5 * (sd6QMSn(m) + sd6QMSv(m))

    Ecoeff = jnp.array(
        [
            1.0,
            0.0,
            -(0.75 + eta / 12.0),
            0.0,
            -(27.0 / 8.0 - 19.0 / 8.0 * eta + 1.0 / 24.0 * eta * eta),
            0.0,
            -(
                67.5 / 6.4
                - (344.45 / 5.76 - 20.5 / 9.6 * pi * pi) * eta
                + 15.5 / 9.6 * eta * eta
                + 3.5 / 518.4 * eta * eta * eta
            ),
            0.0,
        ]
    )

    def E3SO(m):
        return 2.0 / 3.0 + 2.0 / m

    def E5SO(m):
        return 5.0 / 3.0 + 3.0 / m + 29.0 * m / 9.0 + m * m / 9.0

    def E6S1S1(m):
        return -1.0 / (m * m) - 1.0 / 6.0 / m - 0.5

    def E6S1OS1O(m):
        return 6.0 / (m * m) - 1.5 / m - 1.1 / 1.8

    def E6QMS1S1(m):
        return 1.25 / m / m + 1.25 / m + 5.0 / 12.0

    def E6QMS1OS1O(m):
        return -3.75 / m / m - 3.75 / m - 1.25

    return _t4_coeffs(
        eta=eta,
        wdotnewt=96.0 / 5.0 * eta,
        wdotcoeff=wdotcoeff,
        wdotlogcoeff=jnp.asarray(-(1712.0 / 105.0)),
        wdot3S1O=w3SO(m1M),
        wdot3S2O=w3SO(m2M),
        wdot4S1S2Avg=-247.0 / 48.0 / eta,
        wdot4S1OS2OAvg=721.0 / 48.0 / eta,
        wdot4S1S1=w4S1S1(m1M) + quadparam1 * w4QMS1S1(m1M),
        wdot4S2S2=w4S1S1(m2M) + quadparam2 * w4QMS1S1(m2M),
        wdot4S1OS1O=w4S1OS1O(m1M) + quadparam1 * w4QMS1OS1O(m1M),
        wdot4S2OS2O=w4S1OS1O(m2M) + quadparam2 * w4QMS1OS1O(m2M),
        wdot5S1O=w5SO(m1M),
        wdot5S2O=w5SO(m2M),
        wdot6S1O=w6SO(m1M),
        wdot6S2O=w6SO(m2M),
        wdot6S1S2Avg=108.79 / (6.72 * eta) + 75.25 / 2.88,
        wdot6S1OS2OAvg=162.25 / (2.24 * eta) - 129.31 / 2.88,
        wdot6S1S1=w6S1S1(m1M) + quadparam1 * w6QMS1S1(m1M),
        wdot6S2S2=w6S1S1(m2M) + quadparam2 * w6QMS1S1(m2M),
        wdot6S1OS1O=w6S1OS1O(m1M) + quadparam1 * w6QMS1OS1O(m1M),
        wdot6S2OS2O=w6S1OS1O(m2M) + quadparam2 * w6QMS1OS1O(m2M),
        S1dot3=sdot3(m1M),
        S2dot3=sdot3(m2M),
        S1dot4QMS1OAvg=quadparam1 * sdot4QMSO(m1M),
        S2dot4QMS2OAvg=quadparam2 * sdot4QMSO(m2M),
        S1dot5=sdot5(m1M),
        S2dot5=sdot5(m2M),
        S1dot6S2Avg=sd6S2Avg(m1M),
        S2dot6S1Avg=sd6S2Avg(m2M),
        S1dot6S2OAvg=sd6S2OAvg(m1M),
        S1dot6S1OAvg=sd6S1OAvg(m1M),
        S2dot6S1OAvg=sd6S2OAvg(m2M),
        S2dot6S2OAvg=sd6S1OAvg(m2M),
        S1dot6QMS1OAvg=quadparam1 * sd6QMSOAvg(m1M),
        S2dot6QMS2OAvg=quadparam2 * sd6QMSOAvg(m2M),
        L1PN=1.5 + eta / 6.0,
        omegashiftS1=0.5 + 1.5 / m1M,
        omegashiftS2=0.5 + 1.5 / m2M,
        Ecoeff=Ecoeff,
        E3S1O=E3SO(m1M),
        E3S2O=E3SO(m2M),
        E4S1S2Avg=1.0 / eta,
        E4S1OS2OAvg=-3.0 / eta,
        E4QMS1S1Avg=quadparam1 * 0.5 / m1M / m1M,
        E4QMS2S2Avg=quadparam2 * 0.5 / m2M / m2M,
        E4QMS1OS1OAvg=quadparam1 * (-1.5) / m1M / m1M,
        E4QMS2OS2OAvg=quadparam2 * (-1.5) / m2M / m2M,
        E5S1O=E5SO(m1M),
        E5S2O=E5SO(m2M),
        E6S1S2Avg=2.0 / eta - 11.0 / 6.0,
        E6S1OS2OAvg=-11.0 / 3.0 / eta + 2.3 / 1.8,
        E6S1S1=E6S1S1(m1M) + quadparam1 * E6QMS1S1(m1M),
        E6S2S2=E6S1S1(m2M) + quadparam2 * E6QMS1S1(m2M),
        E6S1OS1O=E6S1OS1O(m1M) + quadparam1 * E6QMS1OS1O(m1M),
        E6S2OS2O=E6S1OS1O(m2M) + quadparam2 * E6QMS1OS1O(m2M),
    )


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _rhs_components(y, c: SpinTaylorT4Coeffs) -> tuple:
    """d y / d(t/M) for the orbit-averaged SpinTaylorT4 system (spinO=6, lscorr=0), as a 14-tuple of scalars.

    y = [phi, omega, LNhat(3), S1(3), S2(3), E1(3)] exactly as in LAL.

    Tuples of scalars on purpose: this body runs six times per RKF45 attempt, thousands of times per waveform, and
    the GPU latency per attempt depends on what XLA fuses it into (see _rkf45_attempt): arrays built with jnp.array /
    jnp.concatenate each become a kernel, and a concatenate root re-emits the shared expressions per operand.
    """
    omega = y[1]
    LN = (y[2], y[3], y[4])
    S1 = (y[5], y[6], y[7])
    S2 = (y[8], y[9], y[10])
    E1 = (y[11], y[12], y[13])

    v = jnp.cbrt(omega)
    v2 = v * v
    v11 = omega * omega * omega * v2

    LNhdotS1 = _dot(LN, S1)
    LNhdotS2 = _dot(LN, S2)
    S1dotS2 = _dot(S1, S2)
    S1sq = _dot(S1, S1)
    S2sq = _dot(S2, S2)

    wspin6 = (
        c.wdot6S1O * LNhdotS1
        + c.wdot6S2O * LNhdotS2
        + c.wdot6S1OS2OAvg * LNhdotS1 * LNhdotS2
        + c.wdot6S1S2Avg * S1dotS2
        + c.wdot6S1S1 * S1sq
        + c.wdot6S2S2 * S2sq
        + c.wdot6S1OS1O * LNhdotS1 * LNhdotS1
        + c.wdot6S2OS2O * LNhdotS2 * LNhdotS2
    )
    wspin5 = c.wdot5S1O * LNhdotS1 + c.wdot5S2O * LNhdotS2
    wspin4 = (
        c.wdot4S1S2Avg * S1dotS2
        + c.wdot4S1OS2OAvg * LNhdotS1 * LNhdotS2
        + c.wdot4S1S1 * S1sq
        + c.wdot4S2S2 * S2sq
        + c.wdot4S1OS1O * LNhdotS1 * LNhdotS1
        + c.wdot4S2OS2O * LNhdotS2 * LNhdotS2
    )
    wspin3 = c.wdot3S1O * LNhdotS1 + c.wdot3S2O * LNhdotS2
    w = c.wdotcoeff
    domega = (
        c.wdotnewt
        * v11
        * (
            w[0]
            + v
            * (
                w[1]
                + v
                * (
                    w[2]
                    + v
                    * (
                        w[3]
                        + wspin3
                        + v
                        * (
                            w[4]
                            + wspin4
                            + v
                            * (
                                w[5]
                                + wspin5
                                + v
                                * (
                                    w[6]
                                    + wspin6
                                    + c.wdotlogcoeff * jnp.log(v)
                                    + v * (w[7])
                                )
                            )
                        )
                    )
                )
            )
        )
    )

    # Spin derivatives (XLALSimInspiralSpinDerivativesAvg)
    omega2 = omega * omega
    v5 = omega * v2
    v7 = omega2 * v
    v8 = omega2 * v2
    LNhcS1 = _cross(LN, S1)
    LNhcS2 = _cross(LN, S2)
    S1cS2 = _cross(S1, S2)

    # prefactors of each term (same accumulation order per component as LAL)
    aS1L = c.S1dot3 * v5
    aS2L = c.S2dot3 * v5
    aS1NNL = c.S1dot5 * v7
    aS2NNL = c.S2dot5 * v7
    bS1 = S1DOT4S2OAVG * LNhdotS2
    bS2 = S1DOT4S2OAVG * LNhdotS1
    qS1 = omega2 * c.S1dot4QMS1OAvg * LNhdotS1
    qS2 = omega2 * c.S2dot4QMS2OAvg * LNhdotS2
    n3S1 = c.S1dot6S1OAvg * LNhdotS1 + c.S1dot6S2OAvg * LNhdotS2
    n3S2 = c.S2dot6S1OAvg * LNhdotS1 + c.S2dot6S2OAvg * LNhdotS2
    q3S1 = v8 * (c.S1dot6QMS1OAvg * LNhdotS1)
    q3S2 = v8 * (c.S2dot6QMS2OAvg * LNhdotS2)

    def terms(i):
        s1 = LNhcS1[i]
        s2 = LNhcS2[i]
        s12 = S1cS2[i]
        dS1L = aS1L * s1
        dS2L = aS2L * s2
        dS1NL = omega2 * (-S1DOT4S2AVG * s12 + bS1 * s1) + qS1 * s1
        dS2NL = omega2 * (S1DOT4S2AVG * s12 + bS2 * s2) + qS2 * s2
        dS1NNL = aS1NNL * s1
        dS2NNL = aS2NNL * s2
        dS1N3L = v8 * (-c.S1dot6S2Avg * s12 + n3S1 * s1) + q3S1 * s1
        dS2N3L = v8 * (c.S2dot6S1Avg * s12 + n3S2 * s2) + q3S2 * s2
        dS1 = ((dS1L + dS1NL) + dS1NNL) + dS1N3L
        dS2 = ((dS2L + dS2NL) + dS2NNL) + dS2N3L
        # LAL order of accumulation for dLNhat
        dL = -(dS1L + dS2L)
        dL = dL + (-(dS1NL + dS2NL))
        dL = dL - (dS1NNL + dS2NNL)
        dL = dL - (dS1N3L + dS2N3L)
        return dS1, dS2, dL

    x, yy, z = terms(0), terms(1), terms(2)
    dS1 = (x[0], yy[0], z[0])
    dS2 = (x[1], yy[1], z[1])

    LN0mag = c.eta / v
    LNmag = LN0mag + LN0mag * v2 * c.L1PN
    dLNhat = (x[2] / LNmag, yy[2] / LNmag, z[2] / LNmag)
    Om = _cross(LN, dLNhat)
    dLN = _cross(Om, LN)
    dE1 = _cross(Om, E1)

    # dphi/dt with the 3PN precession shift (omegashift in LAL)
    OmS1 = c.omegashiftS1
    OmS2 = c.omegashiftS2
    oshift = -0.25 * (
        OmS1 * OmS1 * (S1sq - LNhdotS1 * LNhdotS1)
        + OmS2 * OmS2 * (S2sq - LNhdotS2 * LNhdotS2)
        + 2.0 * OmS1 * OmS2 * (S1dotS2 - LNhdotS1 * LNhdotS2)
    )
    dphi = omega * (1.0 + omega * omega * oshift)

    return (dphi, domega, *dLN, *dS1, *dS2, *dE1)


def spintaylor_t4_rhs(y: Float[Array, " 14"], c: SpinTaylorT4Coeffs) -> Float[Array, " 14"]:
    """d y / d(t/M) for the orbit-averaged SpinTaylorT4 system (spinO=6, lscorr=0), see ``_rhs_components``."""
    return jnp.stack(_rhs_components(tuple(y[i] for i in range(14)), c))


def spintaylor_energy_test(y: Float[Array, " 14"], c: SpinTaylorT4Coeffs) -> Float[Array, ""]:
    """PN expansion of dE/domega without prefactor; energy increases with omega iff < 0."""
    omega = y[1]
    LN = (y[2], y[3], y[4])
    S1 = (y[5], y[6], y[7])
    S2 = (y[8], y[9], y[10])
    v = jnp.cbrt(omega)
    LNhdotS1 = _dot(LN, S1)
    LNhdotS2 = _dot(LN, S2)
    S1dotS2 = _dot(S1, S2)
    S1sq = _dot(S1, S1)
    S2sq = _dot(S2, S2)
    Espin6 = (
        c.E6S1S2Avg * S1dotS2
        + c.E6S1OS2OAvg * LNhdotS1 * LNhdotS2
        + c.E6S1S1 * S1sq
        + c.E6S2S2 * S2sq
        + c.E6S1OS1O * LNhdotS1 * LNhdotS1
        + c.E6S2OS2O * LNhdotS2 * LNhdotS2
    )
    Espin5 = c.E5S1O * LNhdotS1 + c.E5S2O * LNhdotS2
    Espin4 = (
        c.E4S1S2Avg * S1dotS2
        + c.E4S1OS2OAvg * LNhdotS1 * LNhdotS2
        + c.E4QMS1S1Avg * S1sq
        + c.E4QMS2S2Avg * S2sq
        + c.E4QMS1OS1OAvg * LNhdotS1 * LNhdotS1
        + c.E4QMS2OS2OAvg * LNhdotS2 * LNhdotS2
    )
    Espin3 = c.E3S1O * LNhdotS1 + c.E3S2O * LNhdotS2
    E = c.Ecoeff
    return 2.0 + v * v * (
        4.0 * E[2]
        + v
        * (
            5.0 * (E[3] + Espin3)
            + v
            * (
                6.0 * (E[4] + Espin4)
                + v * (7.0 * (E[5] + Espin5) + v * (8.0 * (E[6] + Espin6) + v * (9.0 * E[7])))
            )
        )
    )




# --- GSL rkf45 (gsl/ode-initval/rkf45.c) -----------------------------------------------
_AH = (1.0 / 4.0, 3.0 / 8.0, 12.0 / 13.0, 1.0, 1.0 / 2.0)
_B3 = (3.0 / 32.0, 9.0 / 32.0)
_B4 = (1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0)
_B5 = (8341.0 / 4104.0, -32832.0 / 4104.0, 29440.0 / 4104.0, -845.0 / 4104.0)
_B6 = (
    -6080.0 / 20520.0,
    41040.0 / 20520.0,
    -28352.0 / 20520.0,
    9295.0 / 20520.0,
    -5643.0 / 20520.0,
)
_C1 = 902880.0 / 7618050.0
_C3 = 3953664.0 / 7618050.0
_C4 = 3855735.0 / 7618050.0
_C5 = -1371249.0 / 7618050.0
_C6 = 277020.0 / 7618050.0
_EC1 = 1.0 / 360.0
_EC3 = -128.0 / 4275.0
_EC4 = -2197.0 / 75240.0
_EC5 = 1.0 / 50.0
_EC6 = 2.0 / 55.0

ST4_TOL = 1.0e-12  # LAL_ST4_ABSOLUTE_TOLERANCE = LAL_ST4_RELATIVE_TOLERANCE
_DBL_MIN = 2.2250738585072014e-308


def _rkf45_apply(y, h, k1, c):
    """gsl rkf45 step on 14-tuples of scalars: (y_new, yerr, dydt_out, k6, dfail). [gwsl] + dfail"""

    def combo(*terms):
        out = []
        for i, yi in enumerate(y):
            acc = terms[0][0] * terms[0][1][i]
            for coef, k in terms[1:]:
                acc = acc + coef * k[i]
            out.append(yi + h * acc)
        return tuple(out)

    f = lambda yy: _rhs_components(yy, c)
    y2 = tuple(yi + _AH[0] * h * ki for yi, ki in zip(y, k1))
    k2 = f(y2)
    y3 = combo((_B3[0], k1), (_B3[1], k2))
    k3 = f(y3)
    y4 = combo((_B4[0], k1), (_B4[1], k2), (_B4[2], k3))
    k4 = f(y4)
    y5 = combo((_B5[0], k1), (_B5[1], k2), (_B5[2], k3), (_B5[3], k4))
    k5 = f(y5)
    y6 = combo((_B6[0], k1), (_B6[1], k2), (_B6[2], k3), (_B6[3], k4), (_B6[4], k5))
    k6 = f(y6)
    y_new = combo((_C1, k1), (_C3, k3), (_C4, k4), (_C5, k5), (_C6, k6))
    dydt_out = f(y_new)
    # [gwsl] LAL's derivative function (XLALSimInspiralSpinTaylorT4DerivativesAvg) returns an error
    # (LALSIMINSPIRAL_ST_DERIVATIVE_OMEGANONPOS) when a stage's omega <= 0; gsl's rkf45 then fails the step (y restored) and
    # LAL's integrator (XLALAdaptiveRungeKutta4Hermite) retries it with h / 10, up to integrator->retries = 6 times in a row
    # (_rkf45_attempt). ripple-phenom evaluated those stages (NaN from log(v)) and ended the integration after one step.
    dfail = (y2[1] <= 0.0) | (y3[1] <= 0.0) | (y4[1] <= 0.0) | (y5[1] <= 0.0) | (y6[1] <= 0.0) | (y_new[1] <= 0.0)

    yerr = tuple(
        h * (_EC1 * a1 + _EC3 * a3 + _EC4 * a4 + _EC5 * a5 + _EC6 * a6)
        for a1, a3, a4, a5, a6 in zip(k1, k3, k4, k5, k6)
    )
    return y_new, yerr, dydt_out, k6, dfail


def _std_control_hadjust(y, yerr, h_old, tol=ST4_TOL):
    """gsl_odeiv_control_y_new(tol, tol) hadjust with order 5, on 14-tuples (LAL: tol = 1e-12).

    Returns (h_new, status) with status -1 (DEC), 0 (NIL) or +1 (INC).
    """
    rmax = jnp.asarray(_DBL_MIN)
    for yi, ei in zip(y, yerr):
        rmax = jnp.maximum(rmax, jnp.abs(ei) / jnp.abs(tol * jnp.abs(yi) + tol))
    r_dec = jnp.maximum(0.9 / jnp.power(rmax, 1.0 / 5.0), 0.2)
    r_inc = jnp.clip(0.9 / jnp.power(rmax, 1.0 / 6.0), 1.0, 5.0)
    dec = rmax > 1.1
    inc = rmax < 0.5
    h_new = jnp.where(dec, r_dec * h_old, jnp.where(inc, r_inc * h_old, h_old))
    status = jnp.where(dec, -1, jnp.where(inc, 1, 0))
    return h_new, status


class RKF45Steps(NamedTuple):
    """Accepted adaptive steps (padded); only the first ``n_acc`` entries are valid."""

    t_old: Array  # (n_att,)
    t_new: Array
    y_old: Array  # (n_att, 14)
    y_new: Array
    k1: Array
    k6: Array
    accepted: Array  # (n_att,) bool
    stopped: Array  # bool: the stopping test fired (normal termination)


def _rkf45_attempt(forward, c: SpinTaylorT4Coeffs, omega_end, lean: bool = False, tol=ST4_TOL):
    """One ``gsl_odeiv_step_apply`` attempt of LAL's adaptive loop, on a 14-tuple state:
    carry -> carry, (t, t_new, y, y_new, k1, k6, accepted) with y, y_new, k1, k6 stacked (14,).

    The RHS at the state is deliberately recomputed although the last attempt computed it (7 evaluations, not 6): carrying it
    needs 14 more selects per attempt and gave no gain per iteration on the GV100. ``lean``: outputs (t, y, k6) with y and k6 (13,) = all but the orbital
    phase, which nothing reads: every output is a kernel launch per iteration on a GPU; see ``_rkf45_lean_scan``.
    """

    def attempt(carry, _):
        t, h, y, alive, prev_domega, retries = carry                       # [gwsl] + retries (LAL's)
        k1 = _rhs_components(y, c)
        y_new, yerr, dydt_out, k6, dfail = _rkf45_apply(y, h, k1, c)     # [gwsl] dfail: a stage with omega <= 0
        t_new = t + h
        h_new, status = _std_control_hadjust(y_new, yerr, h, tol)
        reject = (status == -1) & (jnp.abs(h_new) < jnp.abs(h)) & (t_new + h_new != t_new)
        h_next = jnp.where((status == -1) & ~reject, h, h_new)
        # [gwsl] a failed step is retried from the same state with h / 10 (LAL), at most 6 times in a row; then the
        # integration ends (LAL: integrator->returncode = status, break)
        h_next = jnp.where(dfail, h / 10.0, h_next)
        reject = reject | dfail
        retries_next = jnp.where(dfail, retries - 1, 6)
        give_up = alive & dfail & (retries <= 0)
        accepted = alive & ~reject

        # stopping test on accepted step (values = y_new, dvalues = dydt_out)
        omega = y_new[1]
        ddomega = dydt_out[1] - prev_domega
        ddomega = jnp.where((~forward) & (prev_domega != 0.0), -ddomega, ddomega)
        test = spintaylor_energy_test(y_new, c)
        freq_fail = jnp.where(forward, omega > omega_end, omega < omega_end)
        fail = (
            freq_fail
            | (test < 0.0)
            | jnp.isnan(omega)
            | (jnp.cbrt(omega) >= 1.0)
            | (ddomega <= 0.0)
        )
        alive_next = alive & ~(accepted & fail) & ~give_up                 # [gwsl] give_up
        t_c = jnp.where(accepted, t_new, t)
        y_c = tuple(jnp.where(accepted, a, b) for a, b in zip(y_new, y))
        pd_c = jnp.where(accepted, dydt_out[1], prev_domega)
        h_c = jnp.where(alive, h_next, h)
        if lean:
            out = (t, jnp.stack(y[1:]), jnp.stack(k6[1:]))
        else:
            out = (t, t_new, jnp.stack(y), jnp.stack(y_new), jnp.stack(k1), jnp.stack(k6), accepted)
        return (t_c, h_c, y_c, alive_next, pd_c, jnp.where(alive, retries_next, retries)), out   # [gwsl] retries

    return attempt


def _rkf45_scan(y0, h0, omega_start, omega_end, c: SpinTaylorT4Coeffs, n_attempts: int) -> RKF45Steps:
    attempt = _rkf45_attempt(jnp.asarray(omega_end > omega_start), c, omega_end)
    carry0 = (jnp.array(0.0), h0, tuple(y0[i] for i in range(14)), jnp.array(True), jnp.array(0.0), jnp.array(6))   # [gwsl] retries
    carry, (t_old, t_new, y_old, y_new, k1, k6, accepted) = jax.lax.scan(
        attempt, carry0, None, length=n_attempts
    )
    return RKF45Steps(t_old, t_new, y_old, y_new, k1, k6, accepted, ~carry[3])


def _rkf45_while_batched(y0, h0, omega_start, omega_end, c: SpinTaylorT4Coeffs, n_attempts: int) -> RKF45Steps:
    """``_rkf45_scan`` of a batch (leading axis on every input) in one while loop that ends when every member stopped.

    A plain vmap of a while loop cannot do this cheaply: with a batched condition it selects old against new values
    of the whole carry at each iteration, output buffers included. Here the attempt counter is shared, so the buffers
    are updated in place. Unused entries hold t_old = 0, t_new = 1, zero states, accepted = False (never read through
    the masks; finite so that masked arithmetic downstream stays finite).
    """
    B = y0.shape[0]
    forward = omega_end > omega_start
    y = tuple(y0[:, i] for i in range(14))

    def step(carry, f, ci, oe):
        return _rkf45_attempt(f, ci, oe)(carry, None)

    vstep = jax.vmap(step)
    zero = jnp.zeros(B)
    carry0 = (zero, h0, y, jnp.ones(B, dtype=bool), zero, jnp.full(B, 6))   # [gwsl] retries
    state = (jnp.zeros((B, n_attempts, 14)),) * 4
    buffers0 = (jnp.zeros((B, n_attempts)), jnp.ones((B, n_attempts)), *state, jnp.zeros((B, n_attempts), dtype=bool))

    def cond(loop):
        i, carry, _ = loop
        return (i < n_attempts) & jnp.any(carry[3])

    def body(loop):
        i, carry, buffers = loop
        carry, out = vstep(carry, forward, c, omega_end)
        return i + 1, carry, tuple(b.at[:, i].set(o) for b, o in zip(buffers, out))

    _, carry, (t_old, t_new, y_old, y_new, k1, k6, accepted) = jax.lax.while_loop(
        cond, body, (jnp.int32(0), carry0, buffers0)
    )
    return RKF45Steps(t_old, t_new, y_old, y_new, k1, k6, accepted, ~carry[3])


def _rkf45_early_exit(y0, h0, omega_start, omega_end, c: SpinTaylorT4Coeffs, n_attempts: int) -> RKF45Steps:
    """Single call: the scan. vmap: ``_rkf45_while_batched`` through a custom batching rule."""

    @jax.custom_batching.custom_vmap
    def run(y0, h0, omega_start, omega_end, c):
        return _rkf45_scan(y0, h0, omega_start, omega_end, c, n_attempts)

    @run.def_vmap
    def rule(axis_size, in_batched, y0, h0, omega_start, omega_end, c):
        args = jax.tree.map(
            lambda x, b: x if b else jnp.broadcast_to(x, (axis_size, *jnp.shape(x))),
            (y0, h0, omega_start, omega_end, c),
            tuple(in_batched),
        )
        out = _rkf45_while_batched(*args, n_attempts)
        return out, jax.tree.map(lambda _: True, out)

    return run(y0, h0, omega_start, omega_end, c)


def rkf45_adaptive_steps(
    y0: Float[Array, " 14"],
    h0: Float[Array, ""],
    omega_start: Float[Array, ""],
    omega_end: Float[Array, ""],
    c: SpinTaylorT4Coeffs,
    n_attempts: int,
    early_exit: bool = False,
) -> RKF45Steps:
    """Run LAL's adaptive RKF45 loop (XLALAdaptiveRungeKutta4Hermite) for at most n_attempts tries.

    Every iteration is one ``gsl_odeiv_step_apply`` attempt, i.e. either an accepted
    step or a rejected one (h decreased, step retried).  Integration stops on
    XLALSimInspiralSpinTaylorStoppingTest (stopontestonly = 1).

    ``early_exit``: under vmap, stop as soon as every batch member has stopped instead of running all n_attempts:
    same accepted steps, far less GPU latency (it scales with the number of iterations, not the batch). Not reverse
    differentiable under vmap (while loop); keep False for gradients.
    """
    if early_exit:
        return _rkf45_early_exit(y0, h0, omega_start, omega_end, c, n_attempts)
    return _rkf45_scan(y0, h0, omega_start, omega_end, c, n_attempts)


def hermite_grid_samples(
    steps: RKF45Steps, deltat: Float[Array, ""], n_out: int
) -> tuple[Float[Array, "n 14"], Float[Array, " n"]]:
    """Grid samples t_k = k deltat (k = 0..n_out-1) as produced by LAL's Hermite interpolation.

    Sample k > 0 is produced inside the first accepted step whose end satisfies
    t_k^2 < t_end^2.  Returns the samples and the validity mask (LAL's output length).
    """
    acc = steps.accepted
    n_att = acc.shape[0]
    # compact accepted steps to the front (stable order)
    order = jnp.argsort(~acc, stable=True)
    t_old = steps.t_old[order]
    t_new = steps.t_new[order]
    y_old = steps.y_old[order]
    y_new = steps.y_new[order]
    k1 = steps.k1[order]
    k6 = steps.k6[order]
    n_acc = jnp.sum(acc)
    abs_tnew = jnp.where(jnp.arange(n_att) < n_acc, jnp.abs(t_new), jnp.inf)

    k = jnp.arange(n_out)
    # LAL accumulates tintp += deltat; reproduce the rounding by a cumulative sum
    tk = jnp.cumsum(jnp.where(k == 0, 0.0, deltat))
    idx = jnp.searchsorted(abs_tnew, jnp.abs(tk), side="right")
    valid = (idx < n_acc) | (k == 0)
    idx = jnp.clip(idx, 0, n_att - 1)

    told = t_old[idx]
    hUsed = t_new[idx] - told
    theta = (tk - told) / hUsed
    i0 = 1.0 + theta * theta * (3.0 - 4.0 * theta)
    i1 = -theta * (theta - 1.0)
    i6 = -4.0 * theta * theta * (theta - 1.0)
    iend = theta * theta * (4.0 * theta - 3.0)
    ys = (
        i0[:, None] * y_old[idx]
        + iend[:, None] * y_new[idx]
        + (hUsed * i1)[:, None] * k1[idx]
        + (hUsed * i6)[:, None] * k6[idx]
    )
    ys = ys.at[0].set(steps.y_old[0])
    return ys, valid


class HermiteGrid(NamedTuple):
    """Accepted steps compacted to the front plus the grid -> step lookup (shared by all components)."""

    t_old: Array
    t_new: Array
    y_old: Array
    y_new: Array
    k1: Array
    k6: Array
    tk: Array  # (n_out,) grid times as LAL accumulates them
    idx: Array  # (n_out,) step index of each grid time
    valid: Array  # (n_out,) LAL's output length
    y0: Array  # (14,) initial state (sample 0)


def hermite_grid(steps: RKF45Steps, deltat: Float[Array, ""], n_out: int) -> HermiteGrid:
    """Step lookup of ``hermite_grid_samples`` without evaluating the interpolant."""
    acc = steps.accepted
    n_att = acc.shape[0]
    order = jnp.argsort(~acc, stable=True)
    t_old = steps.t_old[order]
    t_new = steps.t_new[order]
    n_acc = jnp.sum(acc)
    abs_tnew = jnp.where(jnp.arange(n_att) < n_acc, jnp.abs(t_new), jnp.inf)
    k = jnp.arange(n_out)
    tk = jnp.cumsum(jnp.where(k == 0, 0.0, deltat))
    # idx_k = searchsorted(abs_tnew, |t_k|, "right") = #{s : abs_tnew_s <= |t_k|}. |t_k| is non-decreasing, so with
    # r_s = #{k : |t_k| < abs_tnew_s} (a search of the few step ends among the many grid times) the count is
    # #{s : r_s <= k}: a histogram of r and a cumulative sum (same integers, no per-sample search).
    r = jnp.searchsorted(jnp.abs(tk), abs_tnew, side="left")
    idx = jnp.cumsum(jnp.zeros(n_out + 1, dtype=jnp.int32).at[r].add(1))[:n_out]
    valid = (idx < n_acc) | (k == 0)
    idx = jnp.clip(idx, 0, n_att - 1)
    return HermiteGrid(
        t_old, t_new, steps.y_old[order], steps.y_new[order], steps.k1[order], steps.k6[order], tk, idx, valid,
        steps.y_old[0],
    )


def _hermite_eval(g: HermiteGrid, tk, idx, comps):
    told = g.t_old[idx]
    hUsed = g.t_new[idx] - told
    theta = (tk - told) / hUsed
    i0 = 1.0 + theta * theta * (3.0 - 4.0 * theta)
    i1 = -theta * (theta - 1.0)
    i6 = -4.0 * theta * theta * (theta - 1.0)
    iend = theta * theta * (4.0 * theta - 3.0)
    return (
        i0[..., None] * g.y_old[:, comps][idx]
        + iend[..., None] * g.y_new[:, comps][idx]
        + (hUsed * i1)[..., None] * g.k1[:, comps][idx]
        + (hUsed * i6)[..., None] * g.k6[:, comps][idx]
    )


def hermite_components(g: HermiteGrid, comps: slice) -> Float[Array, "n c"]:
    """Components ``comps`` of every grid sample (same values as ``hermite_grid_samples``)."""
    ys = _hermite_eval(g, g.tk, g.idx, comps)
    return ys.at[0].set(g.y0[comps])


def hermite_point(g: HermiteGrid, k) -> Float[Array, " 14"]:
    """Full state at grid index ``k`` (same value as ``hermite_grid_samples(...)[0][k]``)."""
    y = _hermite_eval(g, g.tk[k], g.idx[k], slice(None))
    return jnp.where(k == 0, g.y0, y)


class DenseSolution(NamedTuple):
    """Accepted RKF45 steps (compacted to the front) with their Hermite dense output, in LAL's scaled time t/M."""

    t_old: Array  # (n_att,)
    t_new: Array
    y_old: Array  # (n_att, 14)
    y_new: Array
    k1: Array
    k6: Array
    n_acc: Array  # number of accepted steps
    stopped: Array  # stopping test fired (normal termination)
    dt: Array  # signed coarse sampling step (scaled), LAL's grid t_k = k dt
    omega_end: Array
    forward: Array
    norm1: Array
    norm2: Array


def _dense_inputs(m1, m2, fStart, fEnd, deltaT, chi1, chi2, LNhat, E1):
    MTSUN = 4.925490947641266978197229498498379006e-6
    m1sec = m1 * MTSUN
    m2sec = m2 * MTSUN
    Msec = m1sec + m2sec
    norm1 = m1sec * m1sec / Msec / Msec
    norm2 = m2sec * m2sec / Msec / Msec
    y0 = jnp.concatenate([jnp.array([0.0, PI * Msec * fStart]), LNhat, norm1 * chi1, norm2 * chi2, E1])
    forward = fEnd > fStart
    dt = jnp.where(forward, 1.0, -1.0) * deltaT / Msec
    return y0, dt, PI * Msec * fStart, PI * Msec * fEnd, forward, norm1, norm2


def _dense_from_steps(steps: RKF45Steps, dt, omega_end, forward, norm1, norm2) -> DenseSolution:
    order = jnp.argsort(~steps.accepted, stable=True)
    return DenseSolution(
        steps.t_old[order], steps.t_new[order], steps.y_old[order], steps.y_new[order], steps.k1[order],
        steps.k6[order], jnp.sum(steps.accepted), steps.stopped, dt, omega_end, forward, norm1, norm2,
    )


def rkf45_dense_solution(
    m1, m2, fStart, fEnd, deltaT, chi1, chi2, LNhat, E1, n_attempts: int, c: SpinTaylorT4Coeffs,
    early_exit: bool = False,
) -> DenseSolution:
    """LAL's adaptive RKF45 integration (as in ``spintaylor_pn_evolve_orbit``) without sampling it on a grid."""
    y0, dt, om0, om1, forward, norm1, norm2 = _dense_inputs(m1, m2, fStart, fEnd, deltaT, chi1, chi2, LNhat, E1)
    steps = rkf45_adaptive_steps(y0, dt, om0, om1, c, n_attempts, early_exit)
    return _dense_from_steps(steps, dt, om1, forward, norm1, norm2)


def _rkf45_pair_early_exit(y0, h0, omega_start, omega_end, c: SpinTaylorT4Coeffs, n_attempts: int) -> RKF45Steps:
    """Two integrations from the same state (h0, omega_end of shape (2,)) in one loop; output leaves have a leading
    axis 2. Single call: two scans. vmap: one while loop over all 2 B integrations (see ``_rkf45_while_batched``)."""

    @jax.custom_batching.custom_vmap
    def run(y0, h0, omega_start, omega_end, c):
        return jax.vmap(lambda h, oe: _rkf45_scan(y0, h, omega_start, oe, c, n_attempts))(h0, omega_end)

    @run.def_vmap
    def rule(axis_size, in_batched, y0, h0, omega_start, omega_end, c):
        y0, h0, omega_start, omega_end, c = jax.tree.map(
            lambda x, b: x if b else jnp.broadcast_to(x, (axis_size, *jnp.shape(x))),
            (y0, h0, omega_start, omega_end, c),
            tuple(in_batched),
        )
        twice = lambda x: jnp.repeat(x, 2, axis=0)
        out = _rkf45_while_batched(
            twice(y0), h0.reshape(-1), twice(omega_start), omega_end.reshape(-1), jax.tree.map(twice, c), n_attempts
        )
        out = jax.tree.map(lambda x: x.reshape((axis_size, 2, *x.shape[1:])), out)
        return out, jax.tree.map(lambda _: True, out)

    return run(y0, h0, omega_start, omega_end, c)


def rkf45_dense_pair(
    m1, m2, fStart, fEnd_a, fEnd_b, deltaT, chi1, chi2, LNhat, E1, n_a: int, n_b: int, c: SpinTaylorT4Coeffs
) -> tuple[DenseSolution, DenseSolution]:
    """``rkf45_dense_solution`` (early exit) of the integrations fStart -> fEnd_a and fStart -> fEnd_b, sharing one loop:
    under vmap the GPU latency follows the longer integration of the batch instead of the sum of both. Same accepted
    steps as separate calls with n_a, n_b attempts; ``stopped`` is False if a member needed more than its own buffer."""
    ia = _dense_inputs(m1, m2, fStart, fEnd_a, deltaT, chi1, chi2, LNhat, E1)
    ib = _dense_inputs(m1, m2, fStart, fEnd_b, deltaT, chi1, chi2, LNhat, E1)
    y0, _, om0, *_ = ia
    n = max(n_a, n_b)
    both = _rkf45_pair_early_exit(
        y0, jnp.stack([ia[1], ib[1]]), om0, jnp.stack([ia[3], ib[3]]), c, n
    )

    def member(k, n_k, inp):
        st = jax.tree.map(lambda x: x[k], both)
        fits = ~jnp.any(st.accepted[n_k:])
        cut = RKF45Steps(
            st.t_old[:n_k], st.t_new[:n_k], st.y_old[:n_k], st.y_new[:n_k], st.k1[:n_k], st.k6[:n_k], st.accepted[:n_k],
            st.stopped & fits,
        )
        return _dense_from_steps(cut, inp[1], inp[3], inp[4], inp[5], inp[6])

    return member(0, n_a, ia), member(1, n_b, ib)


class LeanSteps(NamedTuple):
    """Adaptive RKF45 attempts for sampling; y and k6 hold omega, LNhat, S1, S2, E1 (13,).

    Row i is the state before attempt i (rows after the last attempt repeat the final state), so only t, y, k6 are written
    in the loop: a step was accepted iff t[i + 1] != t[i], and its end state is y[i + 1].
    """

    t: Array  # (n_att + 1,)
    y: Array  # (n_att + 1, 13)
    k6: Array  # (n_att, 13)
    stopped: Array


def _rkf45_lean_scan(y0, h0, omega_start, omega_end, c: SpinTaylorT4Coeffs, n_attempts: int, tol=ST4_TOL) -> LeanSteps:
    attempt = _rkf45_attempt(jnp.asarray(omega_end > omega_start), c, omega_end, lean=True, tol=tol)
    carry0 = (jnp.array(0.0), h0, tuple(y0[i] for i in range(14)), jnp.array(True), jnp.array(0.0), jnp.array(6))   # [gwsl] retries
    carry, (t, ys, k6) = jax.lax.scan(attempt, carry0, None, length=n_attempts)
    return LeanSteps(
        jnp.concatenate([t, carry[0][None]]), jnp.concatenate([ys, jnp.stack(carry[2][1:])[None]]), k6, ~carry[3]
    )


def _rkf45_lean_while(y0, h0, omega_start, omega_end, c: SpinTaylorT4Coeffs, n_attempts: int, tol) -> LeanSteps:
    """``_rkf45_lean_scan`` of a batch in one while loop on a shared counter that ends when every member stopped."""
    B = y0.shape[0]
    forward = omega_end > omega_start
    y = tuple(y0[:, i] for i in range(14))

    def step(carry, f, ci, oe, tl):
        return _rkf45_attempt(f, ci, oe, lean=True, tol=tl)(carry, None)

    vstep = jax.vmap(step)
    zero = jnp.zeros(B)
    carry0 = (zero, h0, y, jnp.ones(B, dtype=bool), zero, jnp.full(B, 6))   # [gwsl] retries
    buffers0 = (jnp.zeros((B, n_attempts + 1)), jnp.zeros((B, n_attempts + 1, 13)), jnp.zeros((B, n_attempts, 13)))

    def cond(loop):
        i, carry, _ = loop
        return (i < n_attempts) & jnp.any(carry[3])

    def body(loop):
        i, carry, buffers = loop
        carry, out = vstep(carry, forward, c, omega_end, tol)
        return i + 1, carry, tuple(b.at[:, i].set(o) for b, o in zip(buffers, out))

    i, carry, (t, ys, k6) = jax.lax.while_loop(cond, body, (jnp.int32(0), carry0, buffers0))
    unwritten = jnp.arange(n_attempts + 1) >= i
    t = jnp.where(unwritten, carry[0][:, None], t)
    ys = jnp.where(unwritten[:, None], jnp.stack(carry[2][1:], axis=1)[:, None, :], ys)
    return LeanSteps(t, ys, k6, ~carry[3])


def _rkf45_lean_pair_early_exit(y0, h0, omega_start, omega_end, c: SpinTaylorT4Coeffs, n_attempts: int, tol) -> LeanSteps:
    """Two integrations from the same state (h0, omega_end, tol of shape (2,)); under vmap one while loop over 2 B members."""

    @jax.custom_batching.custom_vmap
    def run(y0, h0, omega_start, omega_end, c, tol):
        return jax.vmap(lambda h, oe, tl: _rkf45_lean_scan(y0, h, omega_start, oe, c, n_attempts, tl))(h0, omega_end, tol)

    @run.def_vmap
    def rule(axis_size, in_batched, y0, h0, omega_start, omega_end, c, tol):
        y0, h0, omega_start, omega_end, c, tol = jax.tree.map(
            lambda x, b: x if b else jnp.broadcast_to(x, (axis_size, *jnp.shape(x))),
            (y0, h0, omega_start, omega_end, c, tol),
            tuple(in_batched),
        )
        twice = lambda x: jnp.repeat(x, 2, axis=0)
        out = _rkf45_lean_while(
            twice(y0), h0.reshape(-1), twice(omega_start), omega_end.reshape(-1), jax.tree.map(twice, c), n_attempts, tol.reshape(-1)
        )
        out = jax.tree.map(lambda x: x.reshape((axis_size, 2, *x.shape[1:])), out)
        return out, jax.tree.map(lambda _: True, out)

    return run(y0, h0, omega_start, omega_end, c, tol)


class LeanDense(NamedTuple):
    """``LeanSteps`` with what the dense output needs. k1 is recomputed after the loop, not stored in it."""

    t: Array  # (n + 1,) monotone in |t|
    y: Array  # (n + 1, 13)
    k1: Array  # (n + 1, 13)
    k6: Array  # (n, 13)
    accepted: Array  # (n,)
    stopped: Array
    dt: Array
    omega_end: Array
    forward: Array
    norm1: Array
    norm2: Array


def _lean_dense(st: LeanSteps, c, inp) -> LeanDense:
    _, dt, _, omega_end, forward, norm1, norm2 = inp
    y = (jnp.zeros_like(st.y[:, 0]), *(st.y[:, i] for i in range(13)))
    k1 = jnp.stack(_rhs_components(y, c)[1:], axis=1)
    return LeanDense(st.t, st.y, k1, st.k6, st.t[1:] != st.t[:-1], st.stopped, dt, omega_end, forward, norm1, norm2)


def rkf45_lean_pair(
    m1, m2, fStart, fEnd_a, fEnd_b, deltaT, chi1, chi2, LNhat, E1, n_a: int, n_b: int, c: SpinTaylorT4Coeffs,
    early_exit: bool = False, tol_a: float = ST4_TOL,
) -> tuple[LeanDense, LeanDense]:
    """The integrations fStart -> fEnd_a and fStart -> fEnd_b. Same steps as ``rkf45_dense_solution`` when ``tol_a`` is LAL's
    tolerance. ``early_exit``: under vmap they share one loop that ends with the slowest batch member (not reverse
    differentiable under vmap); ``stopped`` is False if a member needed more than its own buffer."""
    ia = _dense_inputs(m1, m2, fStart, fEnd_a, deltaT, chi1, chi2, LNhat, E1)
    ib = _dense_inputs(m1, m2, fStart, fEnd_b, deltaT, chi1, chi2, LNhat, E1)
    if not early_exit:
        sa = _rkf45_lean_scan(ia[0], ia[1], ia[2], ia[3], c, n_a, tol_a)
        sb = _rkf45_lean_scan(ib[0], ib[1], ib[2], ib[3], c, n_b)
        return _lean_dense(sa, c, ia), _lean_dense(sb, c, ib)
    n = max(n_a, n_b)
    both = _rkf45_lean_pair_early_exit(
        ia[0], jnp.stack([ia[1], ib[1]]), ia[2], jnp.stack([ia[3], ib[3]]), c, n, jnp.array([tol_a, ST4_TOL])
    )

    def member(k, n_k, inp):
        st = jax.tree.map(lambda x: x[k], both)
        fits = ~jnp.any(st.t[n_k + 1 :] != st.t[n_k:-1])
        return _lean_dense(LeanSteps(st.t[: n_k + 1], st.y[: n_k + 1], st.k6[:n_k], st.stopped & fits), c, inp)

    return member(0, n_a, ia), member(1, n_b, ib)


def _rkf45_lean_early_exit(y0, h0, omega_start, omega_end, c: SpinTaylorT4Coeffs, n_attempts: int) -> LeanSteps:
    """Single call: the scan. vmap: ``_rkf45_lean_while`` through a custom batching rule."""

    @jax.custom_batching.custom_vmap
    def run(y0, h0, omega_start, omega_end, c):
        return _rkf45_lean_scan(y0, h0, omega_start, omega_end, c, n_attempts)

    @run.def_vmap
    def rule(axis_size, in_batched, y0, h0, omega_start, omega_end, c):
        args = jax.tree.map(
            lambda x, b: x if b else jnp.broadcast_to(x, (axis_size, *jnp.shape(x))),
            (y0, h0, omega_start, omega_end, c),
            tuple(in_batched),
        )
        out = _rkf45_lean_while(*args, n_attempts, jnp.full(axis_size, ST4_TOL))
        return out, jax.tree.map(lambda _: True, out)

    return run(y0, h0, omega_start, omega_end, c)


def rkf45_lean_solution(
    m1, m2, fStart, fEnd, deltaT, chi1, chi2, LNhat, E1, n_attempts: int, c: SpinTaylorT4Coeffs, early_exit: bool = False
) -> LeanDense:
    """One integration fStart -> fEnd, same steps as ``rkf45_dense_solution``."""
    inp = _dense_inputs(m1, m2, fStart, fEnd, deltaT, chi1, chi2, LNhat, E1)
    run = _rkf45_lean_early_exit if early_exit else _rkf45_lean_scan
    return _lean_dense(run(inp[0], inp[1], inp[2], inp[3], c, n_attempts), c, inp)


def _lean_hermite(sol: LeanDense, s, tq, comps):
    """LAL's Hermite dense output of attempt row ``s`` at time ``tq``."""
    h = sol.t[s + 1] - sol.t[s]
    h = jnp.where(h == 0.0, 1.0, h)  # rejected rows are masked by the callers; keep them finite
    theta = (tq - sol.t[s]) / h
    i0 = 1.0 + theta * theta * (3.0 - 4.0 * theta)
    i1 = -theta * (theta - 1.0)
    i6 = -4.0 * theta * theta * (theta - 1.0)
    iend = theta * theta * (4.0 * theta - 3.0)
    return (
        i0[..., None] * sol.y[s][..., comps]
        + iend[..., None] * sol.y[s + 1][..., comps]
        + (h * i1)[..., None] * sol.k1[s][..., comps]
        + (h * i6)[..., None] * sol.k6[s][..., comps]
    )


def lean_dense_at_time(sol: LeanDense, t, comps=slice(None)):
    """Dense output (omega, LNhat, S1, S2, E1)[comps] at (scaled) time(s) t: the row whose end first exceeds |t|, which is an
    accepted step since |t| is monotone over the rows."""
    n = sol.k6.shape[0]
    s = jnp.clip(jnp.searchsorted(jnp.abs(sol.t[1:]), jnp.abs(t), side="right"), 0, n - 1)
    return _lean_hermite(sol, s, t, comps)


def lean_coarse_count(sol: LeanDense, n_iter: int = 24):
    """``coarse_sample_count`` without a knot search per bisection step: the first sample beyond f_end lies in the first
    accepted step that ends beyond f_end (omega is monotone), or is the first sample after it; 24 levels cover 2^24
    samples in one step."""
    adt = jnp.abs(sol.dt)
    n_valid = jnp.maximum(jnp.ceil(jnp.abs(sol.t[-1]) / adt).astype(jnp.int32), 1)
    om = sol.y[:, 0]
    past = jnp.where(sol.forward, om[1:] > sol.omega_end, om[1:] < sol.omega_end) & sol.accepted
    s = jnp.argmax(past)
    any_past = jnp.any(past)

    def beyond(k):
        o = _lean_hermite(sol, s, k * sol.dt, slice(0, 1))[..., 0]
        return jnp.where(sol.forward, o > sol.omega_end, o < sol.omega_end)

    def body(_, lohi):
        lo, hi = lohi
        mid = (lo + hi) // 2
        b = beyond(mid)
        return jnp.where(b, lo, mid), jnp.where(b, mid, hi)

    lo0 = jnp.ceil(jnp.abs(sol.t[s]) / adt).astype(jnp.int32) - 1
    hi0 = jnp.minimum(jnp.ceil(jnp.abs(sol.t[s + 1]) / adt).astype(jnp.int32), n_valid)
    _, hi = jax.lax.fori_loop(0, n_iter, body, (lo0, hi0))
    hi = jnp.where(any_past, hi, n_valid)
    return jnp.where(hi < n_valid, hi + 1, n_valid)


def dense_eval(sol: DenseSolution, s, theta, comps=slice(None)):
    """Hermite dense output of accepted step ``s`` at fraction ``theta`` of the step (LAL's interpolant)."""
    h = sol.t_new[s] - sol.t_old[s]
    i0 = 1.0 + theta * theta * (3.0 - 4.0 * theta)
    i1 = -theta * (theta - 1.0)
    i6 = -4.0 * theta * theta * (theta - 1.0)
    iend = theta * theta * (4.0 * theta - 3.0)
    return (
        i0[..., None] * sol.y_old[s][..., comps]
        + iend[..., None] * sol.y_new[s][..., comps]
        + (h * i1)[..., None] * sol.k1[s][..., comps]
        + (h * i6)[..., None] * sol.k6[s][..., comps]
    )


def dense_at_time(sol: DenseSolution, t, comps=slice(None)):
    """Dense output at (scaled) time(s) t inside the integrated range (step: first accepted end beyond |t|)."""
    n_att = sol.t_old.shape[0]
    abs_tnew = jnp.where(jnp.arange(n_att) < sol.n_acc, jnp.abs(sol.t_new), jnp.inf)
    s = jnp.clip(jnp.searchsorted(abs_tnew, jnp.abs(t), side="right"), 0, n_att - 1)
    theta = (t - sol.t_old[s]) / (sol.t_new[s] - sol.t_old[s])
    return dense_eval(sol, s, theta, comps)


def coarse_sample_count(sol: DenseSolution, n_iter: int = 40):
    """Length of LAL's output on the grid t_k = k dt (``spintaylor_pn_evolve_orbit`` mask), without the grid:
    samples k with |t_k| < |t_end| of the last accepted step, cut after the first sample beyond f_end (omega is
    monotone, found by bisection)."""
    n_att = sol.t_old.shape[0]
    adt = jnp.abs(sol.dt)
    t_last = jnp.abs(sol.t_new[jnp.clip(sol.n_acc - 1, 0, n_att - 1)])
    n_valid = jnp.maximum(jnp.ceil(t_last / adt).astype(jnp.int32), 1)

    def beyond(k):
        om = dense_at_time(sol, k * sol.dt, slice(1, 2))[..., 0]
        om = jnp.where(k == 0, sol.y_old[0, 1], om)
        return jnp.where(sol.forward, om > sol.omega_end, om < sol.omega_end)

    def body(_, lohi):
        lo, hi = lohi
        mid = (lo + hi) // 2
        b = beyond(mid)
        return jnp.where(b, lo, mid), jnp.where(b, mid, hi)

    _, hi = jax.lax.fori_loop(0, n_iter, body, (jnp.int32(-1), n_valid))
    return jnp.where(hi < n_valid, hi + 1, n_valid)


def spintaylor_pn_evolve_orbit_lean(
    m1, m2, fStart, fEnd, deltaT, chi1, chi2, LNhat, E1, n_attempts: int, n_out: int, c: SpinTaylorT4Coeffs
):
    """``spintaylor_pn_evolve_orbit`` returning only V and LNhat on the whole grid (the full state is available
    per sample through ``state_at``): the grid can have millions of samples, of which the angle construction only
    needs omega and LNhat; spins and E1 are needed at single samples.

    Returns (V, LNhat (n,3), mask, steps, state_at) with state_at(k) -> (V, LNhat, chi1, chi2, E1) at sample k.
    """
    MTSUN = 4.925490947641266978197229498498379006e-6
    m1sec = m1 * MTSUN
    m2sec = m2 * MTSUN
    Msec = m1sec + m2sec
    norm1 = m1sec * m1sec / Msec / Msec
    norm2 = m2sec * m2sec / Msec / Msec
    y0 = jnp.concatenate([jnp.array([0.0, PI * Msec * fStart]), LNhat, norm1 * chi1, norm2 * chi2, E1])
    forward = fEnd > fStart
    sgn = jnp.where(forward, 1.0, -1.0)
    dt = sgn * deltaT / Msec
    omega_end = PI * Msec * fEnd
    steps = rkf45_adaptive_steps(y0, dt, PI * Msec * fStart, omega_end, c, n_attempts)
    g = hermite_grid(steps, dt, n_out)
    ys = hermite_components(g, slice(1, 5))  # omega, LNhat
    omega = ys[:, 0]
    beyond = jnp.where(forward, omega > omega_end, omega < omega_end) & g.valid
    first_beyond = jnp.argmax(beyond)
    keep = jnp.where(jnp.any(beyond), jnp.arange(n_out) <= first_beyond, True)
    mask = g.valid & keep

    def state_at(k):
        y = hermite_point(g, k)
        return jnp.cbrt(y[1]), y[2:5], y[5:8] / norm1, y[8:11] / norm2, y[11:14]

    return jnp.cbrt(omega), ys[:, 1:4], mask, steps, state_at


def spintaylor_pn_evolve_orbit(
    m1: Float[Array, ""] | float,
    m2: Float[Array, ""] | float,
    fStart: Float[Array, ""],
    fEnd: Float[Array, ""],
    deltaT: Float[Array, ""],
    chi1: Float[Array, " 3"],
    chi2: Float[Array, " 3"],
    LNhat: Float[Array, " 3"],
    E1: Float[Array, " 3"],
    n_attempts: int,
    n_out: int,
    c: SpinTaylorT4Coeffs | None = None,
    early_exit: bool = False,
):
    """JAX port of XLALSimInspiralSpinTaylorPNEvolveOrbit (SpinTaylorT4, spinO=6, phaseO=7).

    Masses in solar masses; deltaT in seconds; chi_i dimensionless.  Returns samples in
    *integration order* (index 0 = fStart; for backward integration LAL reverses them):
        V, LNhat (n,3), chi1 (n,3), chi2 (n,3), E1 (n,3), mask (n,)
    The mask reproduces LAL's output length including the ``cutlen`` trimming at fEnd.
    """
    if c is None:
        c = spintaylor_t4_coeffs(m1, m2)
    MTSUN = 4.925490947641266978197229498498379006e-6
    m1sec = m1 * MTSUN
    m2sec = m2 * MTSUN
    Msec = m1sec + m2sec
    norm1 = m1sec * m1sec / Msec / Msec
    norm2 = m2sec * m2sec / Msec / Msec
    y0 = jnp.concatenate(
        [
            jnp.array([0.0, PI * Msec * fStart]),
            LNhat,
            norm1 * chi1,
            norm2 * chi2,
            E1,
        ]
    )
    forward = fEnd > fStart
    sgn = jnp.where(forward, 1.0, -1.0)
    dt = sgn * deltaT / Msec
    omega_start = PI * Msec * fStart
    omega_end = PI * Msec * fEnd
    steps = rkf45_adaptive_steps(y0, dt, omega_start, omega_end, c, n_attempts, early_exit)
    ys, valid = hermite_grid_samples(steps, dt, n_out)

    # cutlen trimming: keep samples up to and including the first one beyond fEnd
    omega = ys[:, 1]
    beyond = jnp.where(forward, omega > omega_end, omega < omega_end) & valid
    first_beyond = jnp.argmax(beyond)
    any_beyond = jnp.any(beyond)
    keep = jnp.where(any_beyond, jnp.arange(n_out) <= first_beyond, True)
    mask = valid & keep

    V = jnp.cbrt(omega)
    return (
        V,
        ys[:, 2:5],
        ys[:, 5:8] / norm1,
        ys[:, 8:11] / norm2,
        ys[:, 11:14],
        mask,
        steps,
    )
