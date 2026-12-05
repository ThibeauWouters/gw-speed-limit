"""IMRPhenomXHM higher-mode amplitudes, release 122019 (fits/frequencies version 122018).

JAX port of the ``IMRPhenomXHMReleaseVersion == 122019`` branch of
``IMRPhenomXHM_GetAmplitudeCoefficients`` (LALSimIMRPhenomXHM_internals.c) and of the
122018 amplitude ansaetze (LALSimIMRPhenomXHM_{inspiral,intermediate,ringdown}.c), as
used by IMRPhenomXPNR (which forces XHM release 122019).

Branching on parameter values (vetoes, polynomial orders, corner cases) is done with
``jnp.where`` over all candidate reconstructions.  Two documented approximations:

* the intermediate-polynomial coefficients are obtained by solving the defining linear
  system (values/derivatives at the collocation points) instead of LAL's closed forms;
* ``ChoosePolOrder`` zero-crossing tests are evaluated by sign changes of the polynomial
  on a dense sample of the intermediate interval (LAL: analytic / GSL roots).
* the numerical (finite-difference) boundary derivatives are replaced by exact AD
  derivatives (as elsewhere in ripple).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from gwsl.ripple_st.constants import PI
from gwsl.ripple_st.waveforms.cbc.IMRPhenomX import IMRPhenomXHM_fits122018 as fits

_PREFACTORS = {21: jnp.sqrt(2.0) / 3.0, 33: 0.75 * jnp.sqrt(5.0 / 7.0), 32: jnp.sqrt(5.0 / 7.0) / 3.0, 44: 4 * jnp.sqrt(2.0) / 9 * jnp.sqrt(5.0 / 7.0)}
_EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------------------
# 21 mode: TD PN amplitude (useFAmpPN = 1), Get21PNAmplitudeCoefficients
# --------------------------------------------------------------------------------------
def pn21_coefficients(eta, delta, chi1, chi2):
    m1 = 0.5 * (1.0 + delta)
    m2 = 0.5 * (1.0 - delta)
    m12, m22 = m1 * m1, m2 * m2
    m13, m23 = m12 * m1, m22 * m2
    m14, m24 = m13 * m1, m23 * m2
    m15, m25 = m14 * m1, m24 * m2
    m16 = m15 * m1
    chiS = (chi1 + chi2) * 0.5
    chiA = (chi1 - chi2) * 0.5
    chi12 = chi1 * chi1
    chi22 = chi2 * chi2
    Sc = m12 * chi1 + m22 * chi2
    Sigmac = m2 * chi2 - m1 * chi1
    logof2 = jnp.log(2.0)
    log4 = 1.3862943611198906
    EG = _EULER_GAMMA
    pi = PI
    p2 = lambda x: 2.0**x  # powers of 2
    pp = lambda x: pi**x
    I = 1j
    c = {}
    c["PNTDfactor"] = 8 * eta * pp(2 / 3) * p2(2 / 3) * jnp.sqrt(pi) / jnp.sqrt(5.0)
    c["x05"] = I * delta / 3 * p2(1 / 3) * pp(1 / 3)
    c["x1"] = -I * 0.5 * (chiA + chiS * delta) * p2(2 / 3) * pp(2 / 3)
    c["x15"] = I * delta * (-17.0 / 28 + 5 * eta / 7.0) / 3.0 * 2.0 * pi
    c["x2"] = (I * (-43.0 / 21 * delta * Sc + (-79.0 + 139 * eta) / 42.0 * Sigmac) + I / 3 * delta * (pi + I * (-0.5 - 2 * logof2))) * p2(4 / 3) * pp(4 / 3)
    c["x25"] = I * delta * ((-43 - 509 * eta) / 126.0 + 79 * eta * eta / 168.0) / 3.0 * p2(5 / 3) * pp(5 / 3)
    c["x3"] = I * delta * ((-17.0 + 6.0 * eta) / 28.0 * pi + I * (17 / 56.0 + eta * (-353 / 28.0 - 3.0 * logof2 / 7.0) + 17.0 * logof2 / 14.0)) / 3.0 * 4.0 * pi * pi
    c["xdot5"] = -(m1 * m2 * (-838252800 * m1 * m2 - 419126400 * m12 - 419126400 * m22) / 3.274425e7) * p2(10 / 3) * pp(10 / 3)
    c["xdot6"] = -(m1 * m2 * (1152597600 * m2 * m13 + 926818200 * m22 + 2494800 * m1 * m2 * (743 + 462 * m22) + 1247400 * m12 * (743 + 1848 * m22)) / 3.274425e7) * p2(4.0) * pp(4.0)
    c["xdot65"] = -(
        m1
        * m2
        * (
            -34927200 * m1 * m2 * (-(m2 * (75 * chi1 + 376 * chi2 * m2)) + 96 * pi)
            - 34927200 * (-(m2 * (75 * chi2 + 188 * (chi1 + chi2) * m2)) + 48 * pi) * m12
            - 2619540000 * chi1 * m13
            + 13132627200 * chi1 * m2 * m13
            + 6566313600 * chi1 * m14
            - 34927200 * (chi2 * (75 - 188 * m2) * m2 + 48 * pi) * m22
        )
        / 3.274425e7
    ) * p2(13 / 3) * pp(13 / 3)
    c["xdot7"] = -(
        m1
        * m2
        * (
            207900 * m2 * (-13661 - 19908 * chi1 * chi2 + 10206 * chi12 + 10206 * chi22) * m13
            - 23100 * (34103 + 91854 * chi22) * m22
            - 1373803200 * m14 * m22
            + 23100 * m1 * m2 * (-2 * (34103 + 45927 * chi12 + 45927 * chi22) + 9 * (-13661 - 19908 * chi1 * chi2 + 10206 * chi12 + 10206 * chi22) * m22)
            - 2747606400 * m13 * m23
            - 23100 * m12 * (34103 + 91854 * chi12 - 18 * (-13661 - 19908 * chi1 * chi2 + 10206 * chi12 + 10206 * chi22) * m22 + 59472 * m24)
        )
        / 3.274425e7
    ) * p2(14 / 3) * pp(14 / 3)
    c["xdot75"] = -(
        m1
        * m2
        * (
            -4036586400 * chi1 * m13
            + 5821200 * m2 * (5861 * chi1 + 1701 * pi) * m13
            + 17059026600 * chi1 * m14
            + 14721814800 * chi1 * m2 * m14
            - 34962127200 * chi1 * m2 * m15
            + 207900 * (2 * chi2 * m2 * (-9708 + 41027 * m2) + 12477 * pi) * m22
            - 14721814800 * chi2 * m13 * m22
            - 69924254400 * chi1 * m14 * m22
            - 34962127200 * (chi1 + chi2) * m13 * m23
            + 207900 * m12 * (3 * pi * (4159 + 31752 * m22) + 2 * m2 * (9708 * chi2 + 41027 * (chi1 + chi2) * m2 - 35406 * chi1 * m22 - 168168 * chi2 * m23))
            + 415800 * m1 * m2 * (9708 * chi1 * m2 + 82054 * chi2 * m22 + 3 * pi * (4159 + 7938 * m22) + 35406 * chi2 * m23 - 84084 * chi2 * m24)
        )
        / 3.274425e7
    ) * p2(15 / 3) * pp(15 / 3)
    c["xdot8"] = -(
        m1
        * m2
        * (
            -10548014400 * chi1 * pi * m13
            - 63392868000 * chi1 * chi2 * m2 * m14
            + 34927200 * chi1 * (-375 * chi1 + 752 * pi) * m14
            + 63392868000 * chi12 * m15
            - 153213984000 * m2 * chi12 * m15
            - 76606992000 * chi12 * m16
            - 63392868000 * chi1 * (chi1 - chi2) * m13 * m22
            - 51975 * (4869 + 2711352 * chi1 * chi2 + 1702428 * chi12 + 228508 * chi22) * m14 * m22
            - 103950 * (4869 + 2711352 * chi1 * chi2 + 228508 * chi12 + 228508 * chi22) * m13 * m23
            + 906328500 * m15 * m23
            + 1812657000 * m14 * m24
            + 906328500 * m13 * m25
            + 1925 * m2 * m13 * (56198689 + 13635864 * chi1 * chi2 + 27288576 * chi1 * pi + 30746952 * chi12 + 3617892 * chi22 - 2045736 * pi * pi)
            - 3
            * m22
            * (
                16447322263
                - 2277918720 * EG
                - 23284800 * chi2 * m2 * (-151 + 376 * m2) * pi
                - 2277918720 * log4
                + 2321480700 * chi22
                + 4365900000 * chi22 * m22
                - 21130956000 * chi22 * m23
                + 25535664000 * chi22 * m24
                + 745113600 * pi * pi
            )
            + m12
            * (
                6833756160 * EG
                + 10548014400 * chi2 * m2 * pi
                + 63392868000 * (chi1 - chi2) * chi2 * m23
                - 51975 * (4869 + 2711352 * chi1 * chi2 + 228508 * chi12 + 1702428 * chi22) * m24
                - 3850 * m22 * (-56198689 + 13580136 * chi1 * chi2 - 6822144 * (chi1 + chi2) * pi - 6976422 * chi12 - 6976422 * chi22 + 2045736 * pi * pi)
                - 3 * (16447322263 - 2277918720 * log4 + 2321480700 * chi12 + 745113600 * pi * pi)
            )
            + m1
            * m2
            * (
                13667512320 * EG
                + 10548014400 * chi1 * m2 * pi
                - 63392868000 * chi1 * chi2 * m23
                - 153213984000 * chi22 * m24
                - 1925 * m22 * (-56198689 - 13635864 * chi1 * chi2 - 27288576 * chi2 * pi - 3617892 * chi12 - 30746952 * chi22 + 2045736 * pi * pi)
                - 6 * (16447322263 - 2277918720 * log4 + 1160740350 * chi12 + 1160740350 * chi22 + 745113600 * pi * pi)
            )
        )
        / 3.274425e7
    ) * p2(16 / 3) * pp(16 / 3)
    c["xdot8Log"] = -(m1 * m2 * 3416878080) / 3.274425e7 * p2(16 / 3) * pp(16 / 3)
    c["xdot85"] = -(
        m1
        * m2
        * (
            -14891068500 * chi1 * m13
            + 1925 * m2 * (97151928 * chi1 + 6613488 * chi2 - 12912300 * pi) * m13
            + 87143248500 * chi1 * m14
            + 33313480200 * chi1 * m2 * m14
            - 198816225300 * chi1 * m2 * m15
            + 57750 * (2 * chi2 * m2 * (-128927 + 754487 * m2) + 7947 * pi) * m22
            - 33313480200 * chi2 * m13 * m22
            - 138600 * (3399633 * chi1 + 530712 * chi2 + 182990 * pi) * m14 * m22
            - 35665037100 * chi1 * m15 * m22
            + 84184254000 * chi1 * m16 * m22
            - 23100 * m1 * m2 * (15 * pi * (-2649 + 71735 * m22) + m2 * (-(chi1 * (644635 + 551124 * m2)) + chi2 * m2 * (-8095994 - 1442142 * m2 + 8606763 * m22)))
            - 69300 * (4991769 * (chi1 + chi2) + 731960 * pi) * m13 * m23
            + 35665037100 * chi2 * m14 * m23
            + 170726094000 * chi1 * m15 * m23
            + 2357586000 * chi2 * m15 * m23
            + 35665037100 * chi1 * m13 * m24
            + 88899426000 * (chi1 + chi2) * m14 * m24
            + 9702000 * (243 * chi1 + 17597 * chi2) * m13 * m25
            - 11550
            * m12
            * (
                15 * pi * (-2649 + 286940 * m22 + 146392 * m24)
                + 2 * m2 * (-644635 * chi2 - 4874683 * (chi1 + chi2) * m2 + 1442142 * chi1 * m22 + 54 * (58968 * chi1 + 377737 * chi2) * m23 + 1543941 * chi2 * m24 - 3644340 * chi2 * m25)
            )
        )
        / 3.274425e7
    ) * p2(17 / 3) * pp(17 / 3)
    c["log2pi_two_thirds"] = jnp.log(pp(2 / 3) * p2(2 / 3))
    return c


def pn21_td_amp_rescaled(f, c, ampNorm):
    """IMRPhenomXHM_Inspiral_PNAmp_21Ansatz divided by RescaleFactor 1 (ampNorm f^-7/6)."""
    x_to_m_one_four = 0.8908987181403393 * PI ** (-1.0 / 6.0) * f ** (-1.0 / 6.0)
    C = (
        f ** (1 / 3) * c["x05"]
        + f ** (2 / 3) * c["x1"]
        + f * c["x15"]
        + f ** (4 / 3) * c["x2"]
        + f ** (5 / 3) * c["x25"]
        + f**2 * c["x3"]
    )
    C = C * f ** (2 / 3) * c["PNTDfactor"]
    f53 = f ** (5 / 3)
    f83 = f ** (8 / 3)
    f73 = f ** (7 / 3)
    XdotT4 = (
        f53 * f53 * c["xdot5"]
        + f**4 * c["xdot6"]
        + f83 * f53 * c["xdot65"]
        + f73 * f73 * c["xdot7"]
        + f83 * f73 * c["xdot75"]
        + f83 * f83 * c["xdot8"]
        + (jnp.log(f) * 2.0 / 3.0 + c["log2pi_two_thirds"]) * f83 * f83 * c["xdot8Log"]
        + f83 * f83 * f ** (1 / 3) * c["xdot85"]
    )
    pnAmp = 2.0 * jnp.sqrt(PI) * 0.5773502691896257 * jnp.abs(C) * x_to_m_one_four / jnp.sqrt(XdotT4)
    return pnAmp / (ampNorm * f ** (-7.0 / 6.0))


# --------------------------------------------------------------------------------------
# intermediate polynomial reconstruction
# --------------------------------------------------------------------------------------
# constraint sets: list of ("v"|"d", index) with index 1..4 -> (F_i, V_i) / (F_i, d_i)
_CONSTRAINTS = {
    101: [("v", 1), ("v", 4)],
    102: [("v", 1), ("v", 4), ("d", 4)],
    1032: [("v", 1), ("v", 4), ("d", 1), ("d", 4)],
    103: [("v", 1), ("v", 2), ("v", 3), ("v", 4)],
    1043: [("v", 1), ("v", 2), ("v", 3), ("v", 4), ("d", 4)],
    1042: [("v", 1), ("d", 1), ("v", 3), ("v", 4), ("d", 4)],
    104: [("v", 1), ("d", 1), ("v", 2), ("v", 4), ("d", 4)],
    105: [("v", 1), ("v", 2), ("v", 3), ("v", 4), ("d", 1), ("d", 4)],
}


def _poly_coeffs(flag, F, V, D):
    cons = _CONSTRAINTS[flag]
    n = len(cons)
    rows = []
    rhs = []
    for kind, i in cons:
        f = F[i]
        if kind == "v":
            rows.append(jnp.stack([f**k for k in range(n)]))
            rhs.append(V[i])
        else:
            rows.append(jnp.stack([jnp.zeros_like(f)] + [k * f ** (k - 1) for k in range(1, n)]))
            rhs.append(D[i])
    a = jnp.linalg.solve(jnp.stack(rows), jnp.stack(rhs))
    return jnp.concatenate([a, jnp.zeros(6 - n)])


def _poly_eval(a, f):
    return sum(a[k] * f**k for k in range(6))


def _crosses_zero(a, fstart, fend, n=400):
    x = jnp.linspace(0.0, 1.0, n)
    f = fstart + (fend - fstart) * x
    p = _poly_eval(a, f)
    return jnp.any(p[:-1] * p[1:] <= 0.0)


def _choose_pol_order(version, F, V, D, fstart, fend):
    """Mirror ChoosePolOrder; returns the final polynomial coefficients (6,)."""
    c = {flag: _poly_coeffs(flag, F, V, D) for flag in _CONSTRAINTS}
    cz = {flag: _crosses_zero(c[flag], fstart, fend) for flag in c}
    # terminal chains
    final_102 = jnp.where(cz[102], c[101], c[102])
    final_1032 = jnp.where(cz[1032], final_102, c[1032])
    final_103 = jnp.where(cz[103], final_102, c[103])
    final_104 = jnp.where(cz[104], final_1032, c[104])
    final_1042 = jnp.where(cz[1042], final_1032, c[1042])
    final_1043 = jnp.where(cz[1043], final_1032, c[1043])
    # 105: on a crossing LAL recomputes with the 1042 constraints but labels the order 104
    final_105 = jnp.where(cz[105], jnp.where(cz[1042], final_1032, c[1042]), c[105])
    table = {101: c[101], 102: final_102, 1032: final_1032, 103: final_103, 104: final_104, 1042: final_1042, 1043: final_1043, 105: final_105}
    out = jnp.zeros(6)
    for flag, val in table.items():
        out = jnp.where(version == flag, val, out)
    return out


def _wavy(p1, p2, p3):
    return ((p1 > p2) & (p2 < p3)) | ((p1 < p2) & (p2 > p3))


# --------------------------------------------------------------------------------------
# main setup
# --------------------------------------------------------------------------------------
def amp122019_setup(
    ell: int,
    emm: int,
    pWFHM,
    pWF22: dict[str, Any],
    pn_coeffs,
    s2s: Callable | None = None,
):
    """Return amp(Mf) (full strain units without the distance prefactor) for mode (ell, emm).

    pn_coeffs: complex PN polynomial coefficients (``_xhm_pn_amp_coeffs``).
    s2s: for the mode-mixing 32 mode, Mf -> complex spheroidal-to-spherical waveform in
         RingdownAmpVersion-0 units (LAL SpheroidalToSpherical).
    """
    modeTag = ell * 10 + emm
    eta = pWF22["eta"]
    delta = pWF22["delta"]
    chi1L = pWF22["chi1L"]
    chi2L = pWF22["chi2L"]
    ampNorm = pWF22["ampNorm"]
    q = (1.0 + delta) / (1.0 - delta)
    chieff = pWF22["chi_eff"]
    w = {"eta": eta, "chiPNHat": pWF22["chiPN"], "dchi": pWF22["dchi"], "STotR": pWF22["STotR"], "chi1L": chi1L, "chi2L": chi2L}
    fRING = pWFHM.fRING
    fDAMP = pWFHM.fDAMP
    fMECOlm = pWFHM.fMECOlm
    fISCO = pWF22["fISCO22"] * emm * 0.5
    mixing = modeTag == 32

    PNgf = (2.0 / emm) ** (-7.0 / 6.0) * _PREFACTORS[modeTag]
    useFAmpPN = (modeTag == 21) & (eta >= 0.0237954)
    c21 = pn21_coefficients(eta, delta, chi1L, chi2L) if modeTag == 21 else None

    def pn_rescaled(f):
        poly = PNgf * jnp.abs(sum(pn_coeffs[k] * f ** (k / 3.0) for k in range(7)))
        if modeTag == 21:
            return jnp.where(useFAmpPN, pn21_td_amp_rescaled(f, c21, ampNorm), poly)
        return poly

    # ---- cutting frequencies (122018)
    chi1 = chi1L
    fcutEMR = 1.25 * emm * ((0.011671068725758493 - 0.0000858396080377194 * chi1 + 0.000316707064291237 * chi1**2) * (0.8447212540381764 + 6.2873167352395125 * eta)) / (1.2857082764038923 - 0.9977728883419751 * chi1)
    if modeTag == 21:
        fcutI = jnp.where(eta < 0.023795359904818562, fcutEMR, fMECOlm + (0.75 - 0.235 * chieff - 5.0 / 6.0 * chieff * chieff) * jnp.abs(fISCO - fMECOlm))
        fcutR = 0.75 * fRING
    elif modeTag == 33:
        fcutI = jnp.where(eta < 0.04535147392290249, fcutEMR, fMECOlm + (0.75 - 0.235 * chieff - 5.0 / 6.0 * chieff) * jnp.abs(fISCO - fMECOlm))
        fcutR = 0.95 * fRING
    elif modeTag == 32:
        fcutI = jnp.where(
            eta < 0.04535147392290249,
            fcutEMR,
            (fMECOlm + (0.75 - 0.235 * jnp.abs(chieff)) * jnp.abs(fISCO - fMECOlm)) * fRING / pWF22["fRING22"],
        )
        fRD22 = pWF22["fRING22"]
        cc, r = 0.5, 5.0
        fcutR = jnp.where(eta < 0.0453515, (fRING * jnp.exp(cc * r) + fRD22 * jnp.exp(r * chi1)) / (jnp.exp(cc * r) + jnp.exp(r * chi1)) - fDAMP, fRD22)
        fcutR = jnp.where((0.02126654064272212 < eta) & (eta < 0.12244897959183673) & (chi1 > 0.95), fRING - 2.0 * fDAMP, fcutR)
    else:  # 44
        fcutI = jnp.where(eta < 0.04535147392290249, fcutEMR, fMECOlm + (0.75 - 0.235 * chieff) * jnp.abs(fISCO - fMECOlm))
        fcutR = 0.9 * fRING
    fAmpMatchIM = fcutR
    dfI = fAmpMatchIM - fcutI
    Fint2 = fcutI + dfI / 3.0
    Fint3 = fcutI + dfI * 2.0 / 3.0

    # ---- inspiral collocation points and vetoes
    f1, f2, f3 = fcutI, 0.75 * fcutI, 0.5 * fcutI
    PNf1, PNf2, PNf3 = pn_rescaled(f1), pn_rescaled(f2), pn_rescaled(f3)
    tag = {21: "21", 33: "33", 32: "32", 44: "44"}[modeTag]
    cv1 = jnp.abs(getattr(fits, f"Insp_Amp_{tag}_iv1")(w))
    cv2 = jnp.abs(getattr(fits, f"Insp_Amp_{tag}_iv2")(w))
    cv3 = jnp.abs(getattr(fits, f"Insp_Amp_{tag}_iv3")(w))
    iv1, iv2, iv3 = cv1 - PNf1, cv2 - PNf2, cv3 - PNf3
    version = jnp.array(3)
    if modeTag == 21:
        veto = q < 8.0
        thr = 0.2 / ampNorm
        c1 = veto & (cv1 < thr * f1 ** (7.0 / 6.0))
        iv1 = jnp.where(c1, 0.0, iv1)
        version = jnp.where(c1, 2, version)
        c2 = veto & (cv2 < thr * f2 ** (7.0 / 6.0))
        iv2 = jnp.where(c2, 0.0, iv2)
        version = jnp.where(c2, version - 1, version)
        c3 = veto & (cv3 < thr * f3 ** (7.0 / 6.0))
        iv3 = jnp.where(c3, 0.0, iv3)
        version = jnp.where(c3, version - 1, version)
    if modeTag == 32:
        version = jnp.where((q > 2.5) & (chi1L < -0.9) & (chi2L < -0.9), 0, version)
        cc32 = (q > 2.5) & (chi1L < -0.6) & (chi2L > 0.0) & (iv1 != 0)
        version = jnp.where(cc32, version - 1, version)
        iv1 = jnp.where(cc32, 0.0, iv1)
    if modeTag == 33:
        cc33 = (1.2 > q) & (q > 1.0) & (chi1L < -0.1) & (chi2L > 0.0) & (iv1 != 0)
        version = jnp.where(cc33, version - 1, version)
        iv1 = jnp.where(cc33, 0.0, iv1)
    if modeTag in (21, 32):  # WavyInsp
        wv = (version == 3) & _wavy(cv1 * f1 ** (-7.0 / 6.0), cv2 * f2 ** (-7.0 / 6.0), cv3 * f3 ** (-7.0 / 6.0))
        iv2 = jnp.where(wv, 0.0, iv2)
        version = jnp.where(wv, version - 1, version)
    fc = fcutI
    # shuffles
    s2 = iv2 == 0
    iv2, iv3, f2 = jnp.where(s2, iv3, iv2), jnp.where(s2, 0.0, iv3), jnp.where(s2, f3, f2)
    s1 = iv1 == 0
    iv1, f1 = jnp.where(s1, iv2, iv1), jnp.where(s1, f2, f1)
    fc = jnp.where(s1, f1, fc)
    iv2, iv3, f2 = jnp.where(s1, iv3, iv2), jnp.where(s1, 0.0, iv3), jnp.where(s1, f3, f2)
    fc = jnp.where(version == 0, fMECOlm, fc)
    fAmpMatchIN = fc

    # pseudo-PN coefficients
    a73, a83, a3 = lambda x: x ** (7.0 / 3.0), lambda x: x ** (8.0 / 3.0), lambda x: x**3.0
    o3 = lambda x: x ** (1.0 / 3.0)
    den3 = a73(f1) * (o3(f1) - o3(f2)) * a73(f2) * (o3(f1) - o3(f3)) * (o3(f2) - o3(f3)) * a73(f3)
    rho1_3 = (a73(fc) * (-(f1**3 * a83(f3) * iv2) + a83(f1) * f3**3 * iv2 + f2**3 * (a83(f3) * iv1 - a83(f1) * iv3) + a83(f2) * (-(f3**3 * iv1) + f1**3 * iv3))) / den3
    rho2_3 = (-(a83(fc) * (-(f1**3 * a73(f3) * iv2) + a73(f1) * f3**3 * iv2 + f2**3 * (a73(f3) * iv1 - a73(f1) * iv3) + a73(f2) * (-(f3**3 * iv1) + f1**3 * iv3)))) / den3
    rho3_3 = (a3(fc) * (a73(f1) * (-o3(f1) + o3(f3)) * a73(f3) * iv2 + a73(f2) * (-(a83(f3) * iv1) + a83(f1) * iv3) + a83(f2) * (a73(f3) * iv1 - a73(f1) * iv3))) / den3
    den2 = a73(f1) * (o3(f1) - o3(f2)) * a73(f2)
    rho1_2 = (a73(fc) * (-(a83(f2) * iv1) + a83(f1) * iv2)) / den2
    rho2_2 = (-(a83(fc) * (-(a73(f2) * iv1) + a73(f1) * iv2))) / den2
    rho1_1 = (a73(fc) * iv1) / a73(f1)
    rho1 = jnp.where(version == 3, rho1_3, jnp.where(version == 2, rho1_2, jnp.where(version == 1, rho1_1, 0.0)))
    rho2 = jnp.where(version == 3, rho2_3, jnp.where(version == 2, rho2_2, 0.0))
    rho3 = jnp.where(version == 3, rho3_3, 0.0)

    def insp_rescaled(f):
        return pn_rescaled(f) + (f / fc) ** (7.0 / 3.0) * rho1 + (f / fc) ** (8.0 / 3.0) * rho2 + (f / fc) ** 3.0 * rho3

    # ---- ringdown (version 0)
    alam = jnp.abs(getattr(fits, f"RD_Amp_{tag}_alambda")(w))
    lam = getattr(fits, f"RD_Amp_{tag}_lambda")(w)
    sig = getattr(fits, f"RD_Amp_{tag}_sigma")(w)
    lc = 1.0 / 12.0

    def rd_v0(f, a0):
        dfr = f - fRING
        dfd = fDAMP * sig
        return (fDAMP * jnp.abs(a0) * sig) * jnp.exp(-dfr * lam / dfd) / (dfr * dfr + dfd * dfd) * f ** (-lc)

    if modeTag in (33, 44):
        useInspRD = (q > 7.0) & (chi1L > 0.95)
        alam = jnp.where(useInspRD, 0.9 * jnp.abs(insp_rescaled(fc) / (rd_v0(fAmpMatchIM, alam) / alam)), alam)
    else:
        useInspRD = jnp.array(False)

    if mixing:
        assert s2s is not None, "the mode-mixing (3,2) amplitude needs s2s"
        rd_rescaled = lambda f: jnp.abs(s2s(f))
    else:
        rd_rescaled = lambda f: rd_v0(f, alam)

    # ---- intermediate
    F1 = fc
    F2 = Fint2
    F3 = Fint3
    F4 = fAmpMatchIM
    inspF1 = insp_rescaled(F1)
    rdF4 = rd_rescaled(F4)
    dinsp = jax.grad(lambda f: insp_rescaled(f))(F1)
    drd = jax.grad(lambda f: rd_rescaled(f))(F4)
    d1 = (7.0 / 6.0) * F1 ** (1.0 / 6.0) / inspF1 - F1 ** (7.0 / 6.0) * dinsp / (inspF1 * inspF1)
    d4 = (7.0 / 6.0) * F4 ** (1.0 / 6.0) / rdF4 - F4 ** (7.0 / 6.0) * drd / (rdF4 * rdF4)
    iversion = jnp.array(105)
    V1 = F1 ** (-7.0 / 6.0) * inspF1
    V2 = jnp.abs(getattr(fits, f"Inter_Amp_{tag}_int1")(w))
    V3 = jnp.abs(getattr(fits, f"Inter_Amp_{tag}_int2")(w))
    V4 = F4 ** (-7.0 / 6.0) * rdF4
    V2 = jnp.where(useInspRD, 1.0, V2)
    V3 = jnp.where(useInspRD, 1.0, V3)
    iversion = jnp.where(useInspRD, 101, iversion)
    V1, V2, V3, V4 = 1.0 / V1, 1.0 / V2, 1.0 / V3, 1.0 / V4

    AmpEMR = (eta < 0.013886133703630232) & (chi1L <= 0.9)
    # first intermediate region for EMR (4th order, v1,d1,v0,d0 + v2 slot)
    F0 = F1 + (F2 - F1) / 3.0
    V0 = getattr(fits, f"Inter_Amp_{tag}_int0")(w)
    dd0 = getattr(fits, f"Inter_Amp_{tag}_dint0")(w)
    dd0 = (7.0 / 6.0) / (V0 * F0) - dd0 / (V0 * V0 * F0 ** (7.0 / 6.0))
    V0 = 1.0 / V0
    alpha_emr = _poly_coeffs(104, {1: F1, 2: F2, 4: F0}, {1: V1, 2: V2, 4: V0}, {1: d1, 4: dd0})

    # vetoes (single / second intermediate region)
    thr = 0.2 / ampNorm
    if modeTag == 21:
        iv_on = (q < 8.0) & (iversion == 105) & ~AmpEMR
        cA = iv_on & (1.0 / V2 < thr)
        cB = iv_on & (1.0 / V3 < thr)
        V2n = jnp.where(cA, 1.0, V2)
        V3n = jnp.where(cA & cB, 1.0, jnp.where(~cA & cB, 1.0, V3))
        iversion = jnp.where(cA, jnp.where(cB, 1032, 1042), jnp.where(cB, 1042, iversion))
        V2, V3 = V2n, V3n
    if modeTag in (21, 32):
        if modeTag == 32:
            cR = (1.0 / V4 < 0.1 / ampNorm) & ~AmpEMR
            iversion = jnp.where(cR, 101, iversion)
        else:
            cR = (1.0 / V4 < 0.01 / ampNorm) & ~AmpEMR
            iversion = jnp.where(cR, 1032, iversion)
        V2 = jnp.where(cR, 1.0, V2)
        V3 = jnp.where(cR, 1.0, V3)
    if modeTag == 21:  # WavyInt
        wv = (iversion == 105) & _wavy(V2, V3, V4) & ~AmpEMR
        V3, F3, V2 = jnp.where(wv, V2, V3), jnp.where(wv, F2, F3), jnp.where(wv, 1.0, V2)
        iversion = jnp.where(wv, 1042, iversion)
    extra = (q > 40.0) & (chi1L > 0.9) & (V2 != 1) & (V3 != 1)
    if modeTag == 32:
        extra = extra | ((iversion != 101) & (((q > 2.5) & (chi1L < -0.6) & (chi2L > 0)) | ((chi1L < -0.9) & (chi2L < -0.9))))
    if modeTag == 21:
        extra = extra | ((eta < 0.23) & (chi1L > 0.7) & (chi2L < -0.5))
    extra = extra & ~AmpEMR
    V2 = jnp.where(extra, 1.0, V2)
    V3 = jnp.where(extra, 1.0, V3)
    iversion = jnp.where(extra, 1032, iversion)
    # EMR replaces the start of the (second) region
    F1 = jnp.where(AmpEMR, F0, F1)
    V1 = jnp.where(AmpEMR, V0, V1)
    d1 = jnp.where(AmpEMR, dd0, d1)
    sh = V3 == 1.0
    V3, F3, V2 = jnp.where(sh, V2, V3), jnp.where(sh, F2, F3), jnp.where(sh, 1.0, V2)

    Fd = {1: F1, 2: F2, 3: F3, 4: F4}
    Vd = {1: V1, 2: V2, 3: V3, 4: V4}
    Dd = {1: d1, 4: d4}
    poly = _choose_pol_order(iversion, Fd, Vd, Dd, fAmpMatchIN, fAmpMatchIM)
    fAmpMatchInt12 = jnp.where(AmpEMR, F0, 0.0)
    Ampzero = (modeTag == 33) & (q == 1.0) & (chi1L == chi2L)

    def amp(Mf):
        A_ins = insp_rescaled(Mf) * Mf ** (-7.0 / 6.0) * ampNorm
        A_rd = rd_rescaled(Mf) * Mf ** (-7.0 / 6.0) * ampNorm
        A_int = ampNorm / _poly_eval(poly, Mf)
        A_int1 = ampNorm / _poly_eval(alpha_emr, Mf)
        A = jnp.where(
            Mf < fAmpMatchIN,
            A_ins,
            jnp.where(Mf >= fAmpMatchIM, A_rd, jnp.where(AmpEMR & (Mf < fAmpMatchInt12), A_int1, A_int)),
        )
        return jnp.where(Ampzero, 0.0, A)

    info = {"fAmpMatchIN": fAmpMatchIN, "fAmpMatchIM": fAmpMatchIM, "version_insp": version, "version_int": iversion, "poly": poly}
    return amp, info
