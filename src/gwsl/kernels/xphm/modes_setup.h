// The set-up of the co-precessing modes of IMRPhenomXPHM (modes.h): from the parameters of a source to the coefficients
// of each mode in each of its regions of frequency, in double precision.
//
// We follow IMRPhenomXAS and IMRPhenomXHM of ripple (gwsl.ripple_st, IMRPhenomXAS.py, IMRPhenomXHM.py), with the final
// spin of the remnant that the caller gives (it depends on the precession version, see xphm.h). The fit values of
// fits.h go to one record (fit_record); the set-up then solves the conditions that join them: linear systems of 4 to 8
// unknowns, and the continuity of each phase and amplitude and of their slopes between the regions.
//
// Where ripple takes a derivative with jax.grad, we write it out. Three things differ from ripple, none by more than
// the rounding of the last digits:
//   - ripple takes the slope of the phase of the (3, 2) ringdown at its start from a central difference of step 1e-7;
//     we take it from its formula, without the rounding error of the difference (about 1e-7 of the slope);
//   - a region of the (2, 2) phase is selected here by Mf < bound, where ripple takes the mean of the two regions at
//     the bound itself (the evaluation, xas_mode22, takes the mean as ripple does);
//   - nothing calls pow: a power k/3 or k/6 of a frequency comes from one cube root (and one square root), and the
//     pseudo-PN coefficients of the inspiral amplitudes from a constant 3 x 3 matrix (fits::pseudo_pn), where ripple
//     writes out the solution of its 3 x 3 system.
#pragma once

#include "modes.h"

namespace gwsl {
namespace xphm {

constexpr double ETA_EMR = 0.05;     // etaEMR of IMRPhenomXHM: below it, a mode takes its extreme-mass-ratio branch

// ------------------------------------------------------------------------------------------------------ the remnant
// The final spin of aligned spins (XLALSimIMRPhenomXFinalSpin2017, m1 >= m2)
GWSL_HD double final_spin_aligned(double eta, double chi1, double chi2) {
    const double delta = sqrt(fmax(1.0 - 4.0 * eta, 0.0)), m1 = 0.5 * (1.0 + delta), m2 = 0.5 * (1.0 - delta);
    const double m1s = m1 * m1, m2s = m2 * m2, eta2 = eta * eta, eta3 = eta2 * eta;
    const double s = (m1s * chi1 + m2s * chi2) / (m1s + m2s), s2 = s * s, s3 = s2 * s, dchi = chi1 - chi2;
    return (3.4641016151377544 * eta + 20.0830030082033 * eta2 - 12.333573402277912 * eta3) / (1.0 + 7.2388440419467335 * eta)
         + ((m1s + m2s) * s
            + ((-0.8561951310209386 * eta - 0.09939065676370885 * eta2 + 1.668810429851045 * eta3) * s
               + (0.5881660363307388 * eta - 2.149269067519131 * eta2 + 3.4768263932898678 * eta3) * s2
               + (0.142443244743048 * eta - 0.9598353840147513 * eta2 + 1.9595643107593743 * eta3) * s3)
                  / (1.0 + (-0.9142232693081653 + 2.3191363426522633 * eta - 9.710576749140989 * eta3) * s))
         + (0.3223660562764661 * dchi * delta * (1.0 + 9.332575956437443 * eta) * eta2
            - 0.059808322561702126 * dchi * dchi * eta3
            + 2.3170397514509933 * dchi * delta * (1.0 - 3.2624649875884852 * eta) * eta3 * s);
}

// The radiated energy of aligned spins: the final mass is 1 minus this
GWSL_HD double radiated_energy(double eta, double chi1, double chi2) {
    const double delta = sqrt(fmax(1.0 - 4.0 * eta, 0.0)), m1 = 0.5 * (1.0 + delta), m2 = 0.5 * (1.0 - delta);
    const double eta2 = eta * eta, eta3 = eta2 * eta, eta4 = eta3 * eta;
    const double s = (m1 * m1 * chi1 + m2 * m2 * chi2) / (m1 * m1 + m2 * m2), s2 = s * s, s3 = s2 * s, dchi = chi1 - chi2;
    return ((0.057190958417936644 * eta + 0.5609904135313374 * eta2 - 0.84667563764404 * eta3 + 3.145145224278187 * eta4)
            * (1.0 + (-0.13084389181783257 - 1.1387311580238488 * eta + 5.49074464410971 * eta2) * s
               + (-0.17762802148331427 + 2.176667900182948 * eta2) * s2
               + (-0.6320191645391563 + 4.952698546796005 * eta - 10.023747993978121 * eta2) * s3))
               / (1.0 + (-0.9919475346968611 + 0.367620218664352 * eta + 4.274567337924067 * eta2) * s)
         + (-0.09803730445895877 * dchi * delta * (1.0 - 3.2283713377939134 * eta) * eta2
            + 0.01118530335431078 * dchi * dchi * eta3
            - 0.01978238971523653 * dchi * delta * (1.0 - 4.91667749015812 * eta) * eta * s);
}

// The ringdown and damping frequencies of the (2, 2) mode, and the damping frequency of the (2, 1) mode, for the final
// spin a, in units of the final mass
GWSL_HD double qnm_ring22(double a) {
    const double a2 = a * a, a3 = a2 * a, a4 = a3 * a, a5 = a4 * a, a6 = a5 * a, a7 = a6 * a;
    return (0.05947169566573468 - 0.14989771215394762 * a + 0.09535606290986028 * a2 + 0.02260924869042963 * a3
            - 0.02501704155363241 * a4 - 0.005852438240997211 * a5 + 0.0027489038393367993 * a6
            + 0.0005821983163192694 * a7)
         / (1 - 2.8570126619966296 * a + 2.373335413978394 * a2 - 0.6036964688511505 * a4 + 0.0873798215084077 * a6);
}

GWSL_HD double qnm_damp22(double a) {
    const double a2 = a * a, a3 = a2 * a, a4 = a3 * a, a5 = a4 * a, a6 = a5 * a;
    return (0.014158792290965177 - 0.036989395871554566 * a + 0.026822526296575368 * a2 + 0.0008490933750566702 * a3
            - 0.004843996907020524 * a4 - 0.00014745235759327472 * a5 + 0.0001504546201236794 * a6)
         / (1 - 2.5900842798681376 * a + 1.8952576220623967 * a2 - 0.31416610693042507 * a4 + 0.009002719412204133 * a6);
}

GWSL_HD double qnm_damp21(double a) {
    const double a2 = a * a, a3 = a2 * a, a4 = a2 * a2, a5 = a3 * a2;
    return (2.0696914454467294 - 3.1358071947583093 * a + 0.14456081596393977 * a2 + 1.2194717985037946 * a3
            - 0.2947372598589144 * a4 + 0.002943057145913646 * a5)
         / (146.1779212636481 - 219.81790388304876 * a + 17.7141194900164 * a2 + 75.90115083917898 * a3
            - 18.975287709794745 * a4);
}

// The frequency of the minimum energy circular orbit of IMRPhenomX, in Mf
GWSL_HD double meco_frequency(double eta, double chi1, double chi2) {
    const double delta = sqrt(fmax(1.0 - 4.0 * eta, 0.0)), m1 = 0.5 * (1.0 + delta), m2 = 0.5 * (1.0 - delta);
    const double eta2 = eta * eta, eta3 = eta2 * eta, eta4 = eta3 * eta, dchi = chi1 - chi2;
    const double s = (m1 * chi1 + m2 * chi2 - (38.0 / 113.0) * eta * (chi1 + chi2)) / (1.0 - 76.0 * eta / 113.0);
    const double s2 = s * s, s3 = s2 * s;
    return (0.018744340279608845 + 0.0077903147004616865 * eta + 0.003940354686136861 * eta2
            - 0.00006693930988501673 * eta3)
               / (1.0 - 0.10423384680638834 * eta)
         + (s * (0.00027180386951683135 - 0.00002585252361022052 * s
                 + eta4 * (-0.0006807631931297156 + 0.022386313074011715 * s - 0.0230825153005985 * s2)
                 + eta2 * (0.00036556167661117023 - 0.000010021140796150737 * s - 0.00038216081981505285 * s2)
                 + eta * (0.00024422562796266645 - 0.00001049013062611254 * s - 0.00035182990586857726 * s2)
                 + eta3 * (-0.0005418851224505745 + 0.000030679548774047616 * s + 4.038390455349854e-6 * s2)
                 - 0.00007547517256664526 * s2))
               / (0.026666543809890402
                  + (-0.014590539285641243 - 0.012429476486138982 * eta + 1.4861197211952053 * eta4
                     + 0.025066696514373803 * eta2 + 0.005146809717492324 * eta3) * s
                  + (-0.0058684526275074025 - 0.02876774751921441 * eta - 2.551566872093786 * eta4
                     - 0.019641378027236502 * eta2 - 0.001956646166089053 * eta3) * s2
                  + (0.003507640638496499 + 0.014176504653145768 * eta + 1.0 * eta4 + 0.012622225233586283 * eta2
                     - 0.00767768214056772 * eta3) * s3)
         + (dchi * dchi * (0.00034375176678815234 + 0.000016343732281057392 * eta) * eta2
            + dchi * delta * eta * (0.08064665214195679 * eta2 + eta * (-0.028476219509487793 - 0.005746537021035632 * s)
                                    - 0.0011713735642446144 * s));
}

// ---------------------------------------------------------------------------------------------- the fit values
// The values of the source that every fit reads
GWSL_HD fits::Base base_of(double m1, double m2, double chi1, double chi2) {
    const double m1_s = m1 * MTSUN, m2_s = m2 * MTSUN, m = m1_s + m2_s;
    fits::Base b;
    b.eta = m1_s * m2_s / (m * m);
    b.delta = sqrt(fmax(1.0 - 4.0 * b.eta, 0.0));
    const double mm1 = 0.5 * (1.0 + b.delta), mm2 = 0.5 * (1.0 - b.delta);
    b.s = (mm1 * chi1 + mm2 * chi2 - (38.0 / 113.0) * b.eta * (chi1 + chi2)) / (1.0 - 76.0 * b.eta / 113.0);
    b.s_tot = (mm1 * mm1 * chi1 + mm2 * mm2 * chi2) / (mm1 * mm1 + mm2 * mm2);
    b.dchi = chi1 - chi2;
    b.chi1 = chi1;
    b.chi2 = chi2;
    return b;
}

// The final spins of the remnant that the modes use: that of the (2, 2) ringdown and damping frequencies, and that
// of the other modes (the two differ only for PhenomXPFinalSpinMod 3, see xphm.h)
struct FinalSpin {
    double ring22, higher;
};

// The record of the fit values of a source (fits.h): the plain fits, then the remnant and the quasi-normal modes
// The values of the record after its plain items: the remnant and the ringdowns of the higher modes
GWSL_HD void fit_record_tail(const fits::Base& b, FinalSpin af, double* F);

GWSL_HD void fit_record(const fits::Base& b, FinalSpin af, double* F) {
    for (int item = 0; item < fits::N_PLAIN; ++item) fits::plain_item(item, b, F);
    fit_record_tail(b, af, F);
}

GWSL_HD void fit_record_tail(const fits::Base& b, FinalSpin af, double* F) {
    // the final mass, f_MECO, f_ISCO (from the final spin of aligned spins), f_ring and f_damp of (2, 2)
    {
        const double a = final_spin_aligned(b.eta, b.chi1, b.chi2), mass = 1.0 - radiated_energy(b.eta, b.chi1, b.chi2);
        const double a2 = a * a;
        double z1 = 1.0 + cbrt(1.0 - a2) * (cbrt(1.0 + a) + cbrt(1.0 - a));
        if (z1 > 3.0) z1 = 3.0;
        const double z2 = sqrt(3.0 * a2 + z1 * z1);
        const double rr = 3.0 + z2 - sign_of(a) * sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2)), rs = sqrt(rr);
        double* o = F + fits::REMNANT;
        o[0] = af.higher;
        o[1] = mass;
        o[2] = meco_frequency(b.eta, b.chi1, b.chi2);
        o[3] = 1.0 / (rs * rs * rs + a) / PI;
        o[4] = qnm_ring22(af.ring22) / mass;
        o[5] = qnm_damp22(af.ring22) / mass;
    }
    const double a = af.higher;
    double* o = F + fits::HM + fits::HM_RING;
    o[0] = fits::evaluate_QNMfit_fring21(a);
    o[1] = fits::evaluate_QNMfit_fdamp21(a);
    o += fits::HM_SIZE;
    o[0] = fits::evaluate_QNMfit_fring33(a);
    o[1] = fits::evaluate_QNMfit_fdamp33(a);
    o += fits::HM_SIZE;
    o[0] = fits::evaluate_QNMfit_fring44(a);
    o[1] = fits::evaluate_QNMfit_fdamp44(a);
    o = F + fits::M32;
    o[fits::M32_RING] = fits::evaluate_QNMfit_fring32(a);
    o[fits::M32_DAMP] = fits::evaluate_QNMfit_fdamp32(a);
    fits::xhm_qnm_mu_l3m2(a, o + fits::M32_MU);
}

// --------------------------------------------------------------------------------------------- the (2, 2) mode
// The values of the source that every part of the set-up uses (ripple's build_pWF22). Frequencies are Mf.
struct Wf22 {
    double chi1, chi2;
    double eta, delta, s, s_tot, dchi;
    double mass;
    double f_meco, f_isco, f_ring, f_damp;
    double amp_norm, mf_ref;
};

GWSL_HD Wf22 wf22_of(const fits::Base& b, double total_mass, double f_ref, const double* F) {
    const double* o = F + fits::REMNANT;
    return {b.chi1, b.chi2, b.eta, b.delta, b.s, b.s_tot, b.dchi, o[1], o[2], o[3], o[4], o[5],
            sqrt(2.0 * b.eta / 3.0) * fits::PI_M16, f_ref * (total_mass * MTSUN)};
}

// The phase of the (2, 2) mode (IMRPhenomXAS.Phase) without the factor 1 / eta, in its three regions
struct XasPhase {
    double tf2[10];         // phi0, phi2, phi3, phi4, phi5L, phi6, phi6L, phi7, phi8, phi8L
    double sigma[4];        // the pseudo-PN coefficients
    double c[12], l[3];     // the inspiral: sum_k (c_k + l_k log f) s^(k - 5), s = f^(1/3), l for k = 5, 6, 8
    double f1, f2, f_ring, f_damp;
    double b[5], cl, alpha0, alpha1;    // the intermediate region: b0..b4, the Lorentzian, the shift to the inspiral
    double r[4], beta0, beta1;          // the merger-ringdown: c0, c1, c2, c4 and the shift to the intermediate region
    double inv_eta;
};

GWSL_HD D2 xas_ins(const XasPhase& p, double f) {
    const double s = cbrt(f), lf = log(f), s2 = s * s;
    double pw = 1.0 / (s2 * s2 * s), v = 0.0, d1 = 0.0, d2 = 0.0;
    for (int k = 0; k < 12; ++k) {
        const double lk = k == 5 ? p.l[0] : (k == 6 ? p.l[1] : (k == 8 ? p.l[2] : 0.0));
        const double ck = p.c[k] + lk * lf, e = (k - 5) / 3.0;
        v += ck * pw;
        d1 += (e * ck + lk) * pw;
        d2 += (e * (e - 1.0) * ck + lk * (2.0 * e - 1.0)) * pw;
        pw *= s;
    }
    return {v, d1 / f, d2 / (f * f)};
}

// With the shift alpha0 + alpha1 f
GWSL_HD D2 xas_int(const XasPhase& p, double f) {
    const double inv = 1.0 / f, x = f - p.f_ring, den = 4.0 * p.f_damp * p.f_damp + x * x, b0 = p.b[0] + p.alpha1;
    return {b0 * f + p.b[1] * log(f) - inv * (p.b[2] + inv * (p.b[3] / 2.0 + inv * (p.b[4] / 3.0)))
                + (2.0 * p.cl / p.f_damp) * atan(x / (2.0 * p.f_damp)) + p.alpha0,
            b0 + inv * (p.b[1] + inv * (p.b[2] + inv * (p.b[3] + inv * p.b[4]))) + 4.0 * p.cl / den,
            -inv * inv * (p.b[1] + inv * (2.0 * p.b[2] + inv * (3.0 * p.b[3] + inv * 4.0 * p.b[4])))
                - 8.0 * p.cl * x / (den * den)};
}

// With the shift beta0 + beta1 f
GWSL_HD D2 xas_mrd(const XasPhase& p, double f) {
    const double s = cbrt(f), inv = 1.0 / f, i2 = inv * inv, x = f - p.f_ring, den = p.f_damp * p.f_damp + x * x;
    return {(p.r[0] + p.beta1) * f + 1.5 * p.r[1] * s * s - p.r[2] * inv - (p.r[3] / 3.0) * i2 * inv
                + (p.cl / p.f_damp) * atan(x / p.f_damp) + p.beta0,
            p.r[0] + p.beta1 + p.r[1] / s + p.r[2] * i2 + p.r[3] * i2 * i2 + p.cl / den,
            -p.r[1] / (3.0 * s * f) - 2.0 * p.r[2] * i2 * inv - 4.0 * p.r[3] * i2 * i2 * inv - 2.0 * p.cl * x / (den * den)};
}

// IMRPhenomXAS.Phase at Mf = f, with 1 / eta, and its derivatives in Mf
GWSL_HD D2 xas_phase(const XasPhase& p, double f) {
    if (!(f < XAS_CUT)) return {0.0, 0.0, 0.0};
    const D2 r = f < p.f1 ? xas_ins(p, f) : (f < p.f2 ? xas_int(p, f) : xas_mrd(p, f));
    return {r.v * p.inv_eta, r.d1 * p.inv_eta, r.d2 * p.inv_eta};
}

GWSL_HD void xas_phase_setup(const Wf22& w, const double* F, XasPhase* p) {
    const double eta = w.eta, f_rd = w.f_ring, fd = w.f_damp;
    const double* cv = F + fits::XAS_PHASE;
    double a[MAX_SYSTEM][MAX_SYSTEM], v[MAX_SYSTEM];
    p->inv_eta = 1.0 / eta;
    p->f_ring = f_rd;
    p->f_damp = fd;
    p->alpha0 = p->alpha1 = p->beta0 = p->beta1 = 0.0;
    for (int k = 0; k < 10; ++k) p->tf2[k] = F[fits::TF2 + k];
    // the inspiral: the pseudo-PN coefficients from 4 collocation points
    {
        const double lo = 0.0026, width = 1.020 * w.f_meco - lo;
        constexpr double g[4] = {0.0, 1.0 / 4.0, 3.0 / 4.0, 1.0};
        for (int i = 0; i < 4; ++i) {
            const double cp = g[i] * width + lo, t = cbrt(cp);
            a[i][0] = 1.0;
            a[i][1] = t;
            a[i][2] = t * t;
            a[i][3] = cp;
            v[i] = cv[i];
        }
        v[0] += v[2];
        v[1] += v[2];
        v[3] += v[2];
        solve(4, a, v);
        p->sigma[0] = (-5.0 / 3.0) * v[0];
        p->sigma[1] = (-5.0 / 4.0) * v[1];
        p->sigma[2] = (-5.0 / 5.0) * v[2];
        p->sigma[3] = (-5.0 / 6.0) * v[3];
    }
    const double* t = p->tf2;
    const double c[12] = {t[0], 0.0, t[1], t[2], t[3], 0.0, t[5], t[7], t[8] + p->sigma[0], p->sigma[1], p->sigma[2],
                          p->sigma[3]};
    for (int k = 0; k < 12; ++k) p->c[k] = fits::PHI_N * c[k];
    p->l[0] = fits::PHI_N * t[4];
    p->l[1] = fits::PHI_N * t[6];
    p->l[2] = fits::PHI_N * t[9];
    // the merger-ringdown: 5 collocation points
    const double f_im = 0.6 * (0.5 * f_rd + w.f_isco);
    double rd0, rd3;
    {
        const double lo = f_im, width = f_rd + 1.25 * fd - lo;
        const double cp[5] = {0.0 * width + lo, fits::G5_A * width + lo, 0.5 * width + lo, f_rd, 1.0 * width + lo};
        for (int i = 0; i < 5; ++i) v[i] = cv[8 + i];
        rd3 = v[3];
        v[4] += v[3];
        v[2] += v[3];
        v[1] += v[3];
        v[0] += v[1];
        rd0 = v[0];
        for (int i = 0; i < 5; ++i) {
            const double i2 = 1.0 / (cp[i] * cp[i]), x = cp[i] - f_rd;
            a[i][0] = 1.0;
            a[i][1] = 1.0 / cbrt(cp[i]);
            a[i][2] = i2;
            a[i][3] = i2 * i2;
            a[i][4] = -fits::DPHASE0 / (fd * fd + x * x);
        }
        solve(5, a, v);
        for (int i = 0; i < 4; ++i) p->r[i] = v[i];
        p->cl = -(fits::DPHASE0 * v[4]);
    }
    // the intermediate region: 5 collocation points between its two bounds
    const double df = (f_im - w.f_meco) * 0.03;
    p->f1 = w.f_meco - 1.0 * df;
    p->f2 = f_im + 0.5 * df;
    const D2 ins1 = xas_ins(*p, p->f1);
    {
        const double width = p->f2 - p->f1;
        constexpr double g[5] = {0.0, fits::G5_A, 0.5, fits::G5_B, 1.0};
        v[0] = ins1.d1;
        v[1] = 0.75 * (cv[4] + rd3) + 0.25 * cv[6];
        v[2] = cv[5] + rd3;
        v[3] = cv[7] + v[2];
        v[4] = rd0;
        for (int i = 0; i < 5; ++i) {
            const double cp = g[i] * width + p->f1, q = f_rd / cp, x = cp - f_rd;
            a[i][0] = 1.0;
            a[i][1] = q;
            a[i][2] = q * q;
            a[i][3] = q * q * q;
            a[i][4] = (q * q) * (q * q);
            v[i] -= (4.0 * p->cl) / (4.0 * fd * fd + x * x);
        }
        solve(5, a, v);
        double scale = 1.0;
        for (int i = 0; i < 5; ++i) {
            p->b[i] = v[i] * scale;
            scale *= f_rd;
        }
    }
    // the shifts that make the phase and its slope continuous at the two bounds
    const D2 int1 = xas_int(*p, p->f1);
    p->alpha1 = ins1.d1 - int1.d1;
    p->alpha0 = ins1.v - int1.v - p->alpha1 * p->f1;
    const D2 int2 = xas_int(*p, p->f2), mrd2 = xas_mrd(*p, p->f2);
    p->beta1 = int2.d1 - mrd2.d1;
    p->beta0 = int2.v - mrd2.v - p->beta1 * p->f2;
}

// The (2, 2) phase with the values that every other mode needs from it
struct Common {
    XasPhase p;
    double t0;          // the linear term of the phase (IMRPhenomX_TimeShift_22)
    double phi_ref;     // the constant that makes the phase of the (2, 2) mode pi / 4 at f_ref
    double delta_t;     // -2 pi (500 + psi4tostrain)
};

GWSL_HD void common_setup(const Wf22& w, const double* F, Common* c) {
    xas_phase_setup(w, F, &c->p);
    c->delta_t = -2.0 * PI * (500.0 + F[fits::PSI4]);
    c->t0 = F[fits::LINB] - xas_phase(c->p, w.f_ring - w.f_damp).d1 + c->delta_t;
    c->phi_ref = -xas_phase(c->p, w.mf_ref).v - c->t0 * w.mf_ref + PI / 4.0;
}

// The amplitude of the (2, 2) mode (IMRPhenomXAS.Amp) without amp_norm and Mf^(-7/6)
struct XasAmp {
    double f_in, f_rd_min;                  // the bounds of the regions
    double pn[5], rho[3];                   // the inspiral: A2..A6 and the pseudo-PN coefficients
    double delta[5];                        // the intermediate region: Mf^(7/6) / (polynomial)
    double gamma_r, gamma_d13, gamma_d2;    // the ringdown
};

GWSL_HD void xas_amp_setup(const Wf22& w, const double* F, XasAmp* q) {
    const double f_rd = w.f_ring, fd = w.f_damp;
    const double* cv = F + fits::XAS_AMP;
    const double f1 = w.f_meco + 0.25 * (w.f_isco - w.f_meco), s = cbrt(f1), s6 = sqrt(s);
    q->f_in = f1;
    for (int k = 0; k < 5; ++k) q->pn[k] = F[fits::AMP_PN + k];
    fits::pseudo_pn(cv, q->rho);    // of (Mf / f_in)^(7/3), ^(8/3), ^3
    q->rho[0] /= f1 * f1 * s;
    q->rho[1] /= f1 * f1 * s * s;
    q->rho[2] /= f1 * f1 * f1;
    const double g2 = cv[4], g3 = cv[5];
    q->f_rd_min = g2 <= 1.0 ? fabs(f_rd + fd * g3 * (sqrt(1.0 - g2 * g2) - 1.0) / g2) : fabs(f_rd + fd * (-1.0) * g3 / g2);
    const double f4 = q->f_rd_min;
    const double g1 = (cv[6] / (fd * g3)) * (f4 * f4 - 2.0 * f4 * f_rd + f_rd * f_rd + fd * fd * g3 * g3)
                    * exp(((f4 - f_rd) * g2) / (fd * g3));
    q->gamma_r = g2 / (fd * g3);
    q->gamma_d2 = (g3 * fd) * (g3 * fd);
    q->gamma_d13 = fd * g1 * g3;
    // the intermediate region: the values and slopes of the two other regions at its bounds, and one fit value
    const double cf[10] = {1.0, 0.0, q->pn[0], q->pn[1], q->pn[2], q->pn[3], q->pn[4], q->rho[0], q->rho[1], q->rho[2]};
    double ins = 0.0, d_ins = 0.0, pw = 1.0;
    for (int k = 0; k < 10; ++k) {
        ins += cf[k] * pw;
        d_ins += (k / 3.0) * cf[k] * pw;
        pw *= s;
    }
    d_ins /= f1;
    const double x = f4 - f_rd, den = x * x + q->gamma_d2, rd = exp(-x * q->gamma_r) * q->gamma_d13 / den;
    const double d_rd = rd * (-q->gamma_r - 2.0 * x / den), t6 = sqrt(cbrt(f4));     // s6, t6: f1^(1/6), f4^(1/6)
    const double d1 = ((7.0 / 6.0) * s6 / ins) - ((f1 * s6) * d_ins / (ins * ins));
    const double d4 = ((7.0 / 6.0) * t6 / rd) - ((f4 * t6) * d_rd / (rd * rd));
    fits::xas_amp_delta(f1, f1 + (1.0 / 2.0) * (f4 - f1), f4, d1, d4, (f1 * s6) / ins, 1.0 / cv[3], (f4 * t6) / rd,
                        q->delta);
}

GWSL_HD void mode22_setup(const Wf22& w, const Common& c, const XasAmp& q, Mode22* m) {
    const XasPhase& p = c.p;
    const double ie = p.inv_eta, scale = w.amp_norm;
    m->t0 = c.t0;
    m->phi_ref = c.phi_ref;
    m->phase_f1 = p.f1;
    m->phase_f2 = p.f2;
    m->amp_f1 = q.f_in;
    m->amp_f2 = q.f_rd_min;
    m->f_ring = p.f_ring;
    m->f_damp = p.f_damp;
    for (int k = 0; k < 12; ++k) m->phase_ins[k] = p.c[k] * ie;
    for (int k = 0; k < 3; ++k) m->phase_ins_log[k] = p.l[k] * ie;
    const double pi[7] = {p.b[0] + p.alpha1, p.b[1], -p.b[2], -p.b[3] / 2.0, -p.b[4] / 3.0, 2.0 * p.cl / p.f_damp, p.alpha0};
    for (int k = 0; k < 7; ++k) m->phase_int[k] = pi[k] * ie;
    const double pr[6] = {p.r[0] + p.beta1, 1.5 * p.r[1], -p.r[2], -(p.r[3] / 3.0), p.cl / p.f_damp, p.beta0};
    for (int k = 0; k < 6; ++k) m->phase_rd[k] = pr[k] * ie;
    const double ai[10] = {1.0, 0.0, q.pn[0], q.pn[1], q.pn[2], q.pn[3], q.pn[4], q.rho[0], q.rho[1], q.rho[2]};
    for (int k = 0; k < 10; ++k) m->amp_ins[k] = ai[k] * scale;
    for (int k = 0; k < 5; ++k) m->amp_int[k] = q.delta[k] / scale;
    m->amp_rd[0] = q.gamma_r;
    m->amp_rd[1] = q.gamma_d13 * scale;
    m->amp_rd[2] = q.gamma_d2;
}

// ----------------------------------------------------------------------------------------------- the higher modes
// One higher mode (ripple's xhm_set_waveform_variables). j: 0, 1, 2 for (2, 1), (3, 3), (4, 4); 3 for (3, 2).
struct Hm {
    int ell, emm, tag, mode;            // mode: ripple's modeInt, 0..3 for (2, 1), (3, 3), (3, 2), (4, 4)
    double f_ring, f_damp, f_meco;      // of this mode; f_meco = fMECO m / 2
    const double* fit;                  // the values of this mode in the record
};

GWSL_HD Hm hm_of(int j, const Wf22& w, const double* F) {
    constexpr int ell[4] = {2, 3, 4, 3}, emm[4] = {1, 3, 4, 2}, mode[4] = {0, 1, 3, 2};
    const double* fit = j < 3 ? F + fits::HM + j * fits::HM_SIZE : F + fits::M32;
    const int ring = j < 3 ? fits::HM_RING : fits::M32_RING;
    return {ell[j], emm[j], ell[j] * 10 + emm[j], mode[j], fit[ring] / w.mass, fit[ring + 1] / w.mass,
            w.f_meco * emm[j] / 2.0, fit};
}

// The inspiral amplitude of a higher mode: amp_norm Mf^(-7/6) (pn_gf |PN(Mf)| + sum_j rho_j (Mf / f_in)^((7 + j) / 3))
struct InsAmp {
    double pn_gf, rho[3], f_in, s_in;   // s_in: f_in^(1/3)
    double v_in, dv_in;                 // the amplitude and its slope at f_in
};

// |PN(f)| and its derivative. pn: 7 complex coefficients of f^(k/3). s: f^(1/3).
GWSL_HD void pn_abs(const double* pn, double f, double s, double* v, double* d) {
    double re = 0.0, im = 0.0, dre = 0.0, dim = 0.0, pw = 1.0;
    for (int k = 0; k < 7; ++k) {
        re += pn[2 * k] * pw;
        im += pn[2 * k + 1] * pw;
        dre += (k / 3.0) * pn[2 * k] * pw;
        dim += (k / 3.0) * pn[2 * k + 1] * pw;
        pw *= s;
    }
    *v = sqrt(re * re + im * im);
    *d = (re * dre + im * dim) / (*v * f);
}

// pn: the 14 values of the PN coefficients. iv: the fit values at the 3 collocation points.
GWSL_HD void ins_amp_setup(const Hm& h, const Wf22& w, const double* pn, const double* iv, InsAmp* a) {
    const double power = fits::emm_power(h.emm), dominant = w.amp_norm * power;
    a->pn_gf = power * fits::amp_prefactor(h.mode);
    // the end of the inspiral amplitude (_xhm_fAmpMatchIN)
    double cut;
    fits::xhm_fcut_emr((double)h.emm, w.eta, w.chi1, h.f_meco, &cut);
    a->f_in = w.eta > 20.0 / 441.0 ? h.f_meco : cut;
    a->s_in = cbrt(a->f_in);
    // the pseudo-PN coefficients from the fit values at f_in / 2, 3 f_in / 4, f_in
    const double f[3] = {0.5 * a->f_in, 0.75 * a->f_in, a->f_in};
    const double s[3] = {fits::CBRT_HALF * a->s_in, fits::CBRT_34 * a->s_in, a->s_in};
    double v[3], c[3], value = 0.0, slope = 0.0;
    for (int i = 0; i < 3; ++i) {
        pn_abs(pn, f[i], s[i], &value, &slope);
        const double f76 = f[i] * sqrt(s[i]);   // f^(7/6)
        v[i] = (fabs(iv[i]) - a->pn_gf * value * w.amp_norm / f76) * f76 / dominant;
    }
    fits::pseudo_pn(v, c);
    for (int i = 0; i < 3; ++i) a->rho[i] = c[i] * power;
    // the amplitude and its slope at f_in (value and slope are those at f_in after the loop)
    const double vv = a->pn_gf * value + a->rho[0] + a->rho[1] + a->rho[2];
    const double dvv = a->pn_gf * slope + ((7.0 / 3.0) * a->rho[0] + (8.0 / 3.0) * a->rho[1] + 3.0 * a->rho[2]) / a->f_in;
    const double fm = w.amp_norm / (a->f_in * sqrt(a->s_in));
    a->v_in = fm * vv;
    a->dv_in = fm * (dvv - (7.0 / 6.0) * vv / a->f_in);
}

// The polynomial of an intermediate amplitude, Mf^(-7/6) sum_j c_j Mf^j, through n conditions: the value val[i] at
// f[i], or its slope where bit i of slopes is set. val becomes c.
GWSL_HD void inter_amp_solve(int n, const double* f, double* val, unsigned slopes) {
    double a[MAX_SYSTEM][MAX_SYSTEM];
    for (int i = 0; i < n; ++i) {
        const double base = 1.0 / (f[i] * sqrt(cbrt(f[i])));
        double pw = (slopes >> i) & 1 ? base / f[i] : base;
        for (int j = 0; j < n; ++j) {
            a[i][j] = (slopes >> i) & 1 ? (j - 7.0 / 6.0) * pw : pw;
            pw *= f[i];
        }
    }
    solve(n, a, val);
}

// The Lorentzian of a ringdown amplitude, num / (exp(lambda x / dfd) (x^2 + dfd^2)) with x = f - f_ring: its value, and
// its first and second derivative divided by the value
GWSL_HD D2 lorentz(double num, double lambda, double dfd, double f_ring, double f) {
    const double x = f - f_ring, den = x * x + dfd * dfd, q = -lambda / dfd - 2.0 * x / den;
    return {num / (exp(lambda * x / dfd) * den), q, q * q - 2.0 / den + 4.0 * x * x / (den * den)};
}

// The amplitude of a mode without mixing (ripple's xhm_get_amp_coefficients). j: 0, 1, 2 for (2, 1), (3, 3), (4, 4).
GWSL_HD void hm_amp_setup(int j, const Wf22& w, const double* F, ModeHM* m) {
    const Hm h = hm_of(j, w, F);
    const double fr = h.f_ring, fd = h.f_damp, f_im = fr - fd;
    const double *pn = h.fit + fits::HM_PN, *rd = h.fit + fits::HM_RD_AMP, *it = h.fit + fits::HM_INTER_AMP;
    InsAmp ia;
    ins_amp_setup(h, w, pn, h.fit + fits::HM_INS_AMP, &ia);
    // the ringdown: the 3 fit values, limited, give the Lorentzian
    const double rd1 = fabs(rd[0]), rd2 = fabs(rd[1]), safe1 = rd1 > 0.0 ? rd1 : 1e-30;
    double rd3 = fabs(rd[2]);
    if (rd3 >= rd2 * rd2 / safe1) rd3 = 0.5 * rd2 * rd2 / safe1;
    if (rd3 > rd2) rd3 = 0.5 * rd2;
    if (rd1 < rd2 && rd3 > rd1) rd3 = rd1;
    const double safe2 = rd2 > 0.0 ? rd2 : 1e-30, safe3 = rd3 > 0.0 ? rd3 : 1e-30;
    double deno = sqrt(safe1 / safe3) - safe1 / safe2;
    if (deno <= 0.0) deno = 1e-16;
    const double alambda = safe1 * fd / deno, sigma = sqrt(alambda / (safe2 * fd));
    const double lambda = 0.5 * sigma * log(safe1 / safe3);
    const double dfd = fd * sigma, ffall = fr + 2.0 * fd;
    const D2 fall = lorentz(alambda * fd, lambda, dfd, fr, ffall), at_im = lorentz(alambda * fd, lambda, dfd, fr, f_im);
    // the intermediate polynomial through the two other regions and the fit values between them
    const double step = (f_im - ia.f_in) / 5.0;
    const double vin = fabs(ia.v_in) < 1e-15 ? 1e-15 : ia.v_in, vim = fabs(at_im.v) < 1e-15 ? 1e-15 : at_im.v;
    double poly[MAX_SYSTEM] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (h.tag == 21) {
        const double f[5] = {ia.f_in, ia.f_in + step, ia.f_in + 3.0 * step, f_im, f_im};
        poly[0] = vin;
        poly[1] = fabs(it[0]);
        poly[2] = fabs(it[2]);
        poly[3] = vim;
        poly[4] = at_im.v * at_im.d1;
        inter_amp_solve(5, f, poly, 1u << 4);
    } else {
        const double f[8] = {ia.f_in, ia.f_in, ia.f_in + step, ia.f_in + 2.0 * step, ia.f_in + 3.0 * step,
                             ia.f_in + 4.0 * step, f_im, f_im};
        poly[0] = vin;
        poly[1] = ia.dv_in;
        for (int i = 0; i < 4; ++i) poly[2 + i] = fabs(it[i]);
        poly[6] = vim;
        poly[7] = at_im.v * at_im.d1;
        inter_amp_solve(8, f, poly, (1u << 1) | (1u << 7));
    }
    m->amp_f_in = ia.f_in;
    m->amp_f_im = f_im;
    for (int k = 0; k < 14; ++k) m->amp_pn[k] = w.amp_norm * ia.pn_gf * pn[k];
    const double f2 = ia.f_in * ia.f_in;
    m->amp_rho[0] = w.amp_norm * ia.rho[0] / (f2 * ia.s_in);
    m->amp_rho[1] = w.amp_norm * ia.rho[1] / (f2 * ia.s_in * ia.s_in);
    m->amp_rho[2] = w.amp_norm * ia.rho[2] / (f2 * ia.f_in);
    for (int k = 0; k < 8; ++k) m->amp_int[k] = poly[k];
    m->rd_numerator = alambda * fd;
    m->rd_lambda = lambda;
    m->rd_dfd = dfd;
    m->f_fall = ffall;
    m->amp_fall = fall.v;
    m->fall_slope = -fall.d1;
}

// The phase of a mode without mixing (ripple's xhm_get_phase_coefficients)
GWSL_HD void hm_phase_setup(int j, const Wf22& w, const double* F, const Common& c, ModeHM* m) {
    const XasPhase& p = c.p;
    const Hm h = hm_of(j, w, F);
    const int ell = h.ell, emm = h.emm;
    const double eta = w.eta, fr = h.f_ring, fd = h.f_damp, m2 = 0.5 * emm;
    double a[MAX_SYSTEM][MAX_SYSTEM], v[MAX_SYSTEM];
    const double f_in = h.f_meco, f_im = fr - fd, fcut = (1.0 + 0.001 * (0.25 / eta - 1.0)) * m2 * w.f_meco;
    const double fq[6] = {fcut, (sqrt(3.0) * (fcut - fr) + 2.0 * (fcut + fr)) / 4.0, (3.0 * fcut + fr) / 4.0,
                          (fcut + fr) / 2.0, (fcut + 3.0 * fr) / 4.0, (fcut + 7.0 * fr) / 8.0};
    double val[6];
    for (int i = 0; i < 6; ++i) val[i] = h.fit[fits::HM_INTER_PHASE + i] + c.delta_t;
    const bool high = w.s_tot >= 0.8;
    if (h.tag == 21 && high) {      // the first two values follow the slope of the (2, 2) phase
        const double i0 = xas_phase(p, (2.0 / emm) * fq[0]).d1, i1 = xas_phase(p, (2.0 / emm) * fq[1]).d1;
        const double i2 = xas_phase(p, (2.0 / emm) * fq[2]).d1;
        val[1] = val[2] + (i1 - i2);
        val[0] = val[1] + (i0 - i1);
    }
    const double alpha2 = ((ell == emm ? 2.0 : emm / 3.0) / (fr * fr)) * F[fits::ALPHA2];
    const double alpha_l = (1.0 / eta) * F[fits::ALPHA_L];
    const double phi0_rd = -fr * fr * alpha2 / f_im + alpha_l * atan((f_im - fr) / fd);
    const double dphi0_rd = fr * fr * alpha2 / (f_im * f_im) + alpha_l * fd / (fd * fd + (f_im - fr) * (f_im - fr));
    // 5 of the 6 collocation points
    const bool other = eta < ETA_EMR || (ell == emm && high) || (h.tag == 33 && w.s_tot < 0.0);
    const int i2 = other ? 3 : 2, i3 = (other || (h.tag == 21 && high)) ? 4 : 3;
    const int pick[5] = {0, 1, i2, i3, 5};
    for (int i = 0; i < 5; ++i) {
        const double f = fq[pick[i]], inv = 1.0 / f, x = f - fr;
        a[i][0] = 1.0;
        a[i][1] = fd / (fd * fd + x * x);
        a[i][2] = inv;
        a[i][3] = inv * inv;
        a[i][4] = (inv * inv) * (inv * inv);
        v[i] = val[pick[i]];
    }
    solve(5, a, v);
    const double c0 = v[0], cl = v[1], c1 = v[2], c2 = v[3], c4 = v[4];
    auto inter = [&](double f, double* value, double* slope) {
        const double inv = 1.0 / f, x = f - fr;
        *value = c0 * f + c1 * log(f) - c2 * inv - (c4 / 3.0) * inv * inv * inv + cl * atan(x / fd);
        *slope = c0 + c1 * inv + c2 * inv * inv + c4 * (inv * inv) * (inv * inv) + cl * fd / (fd * fd + x * x);
    };
    // the inspiral phase is (m / 2) / eta phi_22(2 Mf / m) + LambdaPN Mf; the shifts make it continuous at f_in
    const double lambda_pn = fits::xhm_insp_phase_LambdaPN(h.tag, eta);
    const D2 ins = xas_ins(p, 2.0 * f_in / emm);
    double iv, id;
    inter(f_in, &iv, &id);
    const double c1_insp = id - (ins.d1 * p.inv_eta + lambda_pn);
    const double c_insp = iv - (m2 * p.inv_eta * ins.v + lambda_pn * f_in) - c1_insp * f_in;
    inter(f_im, &iv, &id);
    const double c1_rd = id - dphi0_rd, c_rd = iv - phi0_rd - c1_rd * f_im;
    // the constant that aligns the mode with the (2, 2) mode at f_align
    const double f_align = eta > ETA_EMR ? 0.6 * m2 * w.f_meco : m2 * w.f_meco;
    const double phi22 = p.inv_eta * xas_ins(p, (1.0 / m2) * f_align).v;
    const double phi_al = m2 * p.inv_eta * xas_ins(p, 2.0 * f_align / emm).v + lambda_pn * f_align + c1_insp * f_align
                        + c_insp;
    double dphi = m2 * phi22 + c.t0 * f_align - 3.0 * PI / 4.0 * (1.0 - m2) - phi_al;
    if (h.tag == 21) {      // the sign of the PN amplitude at Mf = 0.008
        const double d = w.delta;
        const double sign = eta * (fits::SIGN21_A * d + fits::SIGN21_B * (w.chi1 - w.chi2 + d * (w.chi1 + w.chi2))
                                   + fits::SIGN21_C * (306.0 * d - 360.0 * d * eta));
        if (sign >= 0.0) dphi += PI;
    }
    dphi = mod_2pi(dphi);

    m->phase_f_in = f_in;
    m->phase_f_im = f_im;
    m->f_ring = fr;
    m->f_damp = fd;
    // the inspiral series in t = Mf^(1/3) and log Mf: phi_22 at x = (2 / m) Mf, so x^(k/3) = (2 / m)^(k/3) t^k
    {
        const double scale = 0.5 * emm / eta, lr = log(2.0 / emm);
        for (int k = 0; k < 12; ++k) {
            const double lk = k == 5 ? p.l[0] : (k == 6 ? p.l[1] : (k == 8 ? p.l[2] : 0.0));
            const double g = scale * fits::ratio_power(emm, k);
            m->phase_ins[k] = g * (p.c[k] + lk * lr);
            if (k == 5) m->phase_ins_log[0] = g * lk;
            if (k == 6) m->phase_ins_log[1] = g * lk;
            if (k == 8) m->phase_ins_log[2] = g * lk;
        }
        m->phase_ins[8] += lambda_pn + c1_insp;
        m->phase_ins[5] += c_insp;
    }
    m->phase_int[PHASE_C0] = c0;
    m->phase_int[PHASE_C1] = c1;
    m->phase_int[PHASE_C2] = c2;
    m->phase_int[PHASE_C4_3] = c4 / 3.0;
    m->phase_int[PHASE_CL] = cl;
    m->phase_rd[RD_C1] = c1_rd;
    m->phase_rd[RD_C] = c_rd;
    m->phase_rd[RD_A2] = fr * fr * alpha2;
    m->phase_rd[RD_AL] = alpha_l;
    m->phase_shift = dphi + (emm / 2.0) * c.phi_ref;
}

// ------------------------------------------------------------------------------------------------ the (3, 2) mode
// ripple's _compute_32_hlm, in four steps: m32_first needs only the record; m32_ringdown the (2, 2) phase and
// amplitude; then m32_amp and m32_phase.

// One part w a exp(i phi) of the ringdown of the (3, 2) mode, added to z and its two derivatives. a1, a2: the
// derivatives of a. w: the mixing coefficient.
GWSL_HD void add_part(Complex w, double a, double a1, double a2, D2 phi, Complex* z) {
    const Complex u = cmul(w, phasor(phi.v)), e = {a * u.re, a * u.im};
    z[0] = cadd(z[0], e);
    const Complex d = cmul(u, Complex{a1, a * phi.d1});
    const Complex dd = cmul(u, Complex{a2 - a * phi.d1 * phi.d1, 2.0 * a1 * phi.d1 + a * phi.d2});
    z[1] = cadd(z[1], d);
    z[2] = cadd(z[2], dd);
}

// The ringdown of the (3, 2) mode at Mf = f: the sum of its (2, 2) part and its spheroidal part, with the first and
// second derivative in z[1], z[2]
GWSL_HD void ringdown32(const Mode32& m, const Common& c, double f, Complex* z) {
    z[0] = z[1] = z[2] = {0.0, 0.0};
    const double inv = 1.0 / f;
    {
        const double d = f - m.a22_f_ring, den = d * d + m.a22_gamma_d2;
        const double a = exp(-d * m.a22_gamma_r) * m.a22_gamma_d13 / den * m.amp_norm / (f * sqrt(cbrt(f)));
        const double q = -m.a22_gamma_r - 2.0 * d / den - (7.0 / 6.0) * inv;
        D2 phi = xas_phase(c.p, f);
        phi.v += c.t0 * f + c.phi_ref;
        phi.d1 += c.t0;
        add_part({m.mu22[0], m.mu22[1]}, a, a * q,
                 a * (q * q - 2.0 / den + 4.0 * d * d / (den * den) + (7.0 / 6.0) * inv * inv), phi, z);
    }
    {
        double a, a1, a2;
        if (f < m.f_aux) {
            const double* k = m.aux;
            a = k[0] + f * (k[1] + f * (k[2] + f * k[3]));
            a1 = k[1] + f * (2.0 * k[2] + f * 3.0 * k[3]);
            a2 = 2.0 * k[2] + 6.0 * k[3] * f;
        } else if (f < m.f_fall) {
            const D2 l = lorentz(m.lor_numerator, m.lor_lambda, m.lor_dfd, m.f_ring, f);
            a = l.v;
            a1 = l.v * l.d1;
            a2 = l.v * l.d2;
        } else {
            a = m.amp_fall * exp(-m.fall_slope * (f - m.f_fall));
            a1 = -m.fall_slope * a;
            a2 = m.fall_slope * m.fall_slope * a;
        }
        const double fd = m.f_damp, x = f - m.f_ring, den = fd * fd + x * x, i2 = inv * inv;
        const D2 phi = {m.s_phi0 + m.s_alpha0 * f - m.s_alpha2 * inv - (1.0 / 3.0) * m.s_alpha4 * i2 * inv
                            + m.s_alpha_l * atan(x / fd),
                        m.s_alpha0 + m.s_alpha2 * i2 + m.s_alpha4 * i2 * i2 + m.s_alpha_l * fd / den,
                        -2.0 * m.s_alpha2 * i2 * inv - 4.0 * m.s_alpha4 * i2 * i2 * inv
                            - 2.0 * m.s_alpha_l * fd * x / (den * den)};
        add_part({m.mu32[0], m.mu32[1]}, a, a1, a2, phi, z);
    }
}

// What the steps of the (3, 2) mode hand to each other
struct Link32 {
    double f_in, f_im, v_in, dv_in;     // the bounds of the amplitude; the inspiral amplitude and slope at f_in
    double z_abs, d_abs;                // the ringdown at f_im: |z| and its slope ...
    double phi0_rd, dphi0_rd, d2phi0_rd;        // ... arg z and its two derivatives
};

// The values that need only the record: the inspiral amplitude, the amplitude of the spheroidal part, the mixing
// coefficients, and the phase of the spheroidal part before its two shifts
GWSL_HD void m32_first(const Wf22& w, const double* F, Mode32* m, Link32* k) {
    const Hm h = hm_of(3, w, F);
    const double fr = h.f_ring, fd = h.f_damp;
    const double* fit = h.fit;
    double a[MAX_SYSTEM][MAX_SYSTEM], v[MAX_SYSTEM];
    m->amp_norm = w.amp_norm;
    m->f_ring = fr;
    m->f_damp = fd;
    const double* mu = fit + fits::M32_MU;    // mu322 = -(mu[0] + i mu[1]), mu323 = -(mu[2] + i mu[3]): their conjugates
    m->mu22[0] = -mu[0];
    m->mu22[1] = mu[1];
    m->mu32[0] = -mu[2];
    m->mu32[1] = mu[3];
    // the phase of the spheroidal part from 4 collocation points (_xhm_get_spheroidal_coeffs)
    {
        const double f[4] = {w.f_ring, fr - 1.5 * fd, fr - 0.5 * fd, fr + 0.5 * fd};
        for (int i = 0; i < 4; ++i) {
            const double i2 = 1.0 / (f[i] * f[i]), x = f[i] - fr;
            a[i][0] = 1.0;
            a[i][1] = fd / (fd * fd + x * x);
            a[i][2] = i2;
            a[i][3] = i2 * i2;
            v[i] = fit[fits::M32_RD_PHASE + i];
        }
        solve(4, a, v);
        m->s_alpha0 = v[0];
        m->s_alpha_l = v[1];
        m->s_alpha2 = v[2];
        m->s_alpha4 = v[3];
    }
    // the inspiral amplitude
    InsAmp ia;
    ins_amp_setup(h, w, fit + fits::M32_PN, fit + fits::M32_INS_AMP, &ia);
    const double f_in = ia.f_in, f_im = w.f_ring - 0.5 * w.f_damp, f_aux = fr - fd, f_fall = fr + 2.0 * fd;
    k->f_in = f_in;
    k->f_im = f_im;
    k->v_in = ia.v_in;
    k->dv_in = ia.dv_in;
    m->f_in = f_in;
    m->f_im = f_im;
    m->pn_gf = ia.pn_gf;
    for (int i = 0; i < 14; ++i) m->amp_pn[i] = fit[fits::M32_PN + i];
    for (int i = 0; i < 3; ++i) m->rho[i] = ia.rho[i];
    m->inv_cbrt_f_in = 1.0 / ia.s_in;
    // the amplitude of the spheroidal part: a cubic below f_aux, the Lorentzian to f_fall, an exponential above
    {
        const double *lam = fit + fits::M32_RD_FIT, *aux = fit + fits::M32_RD_AUX;
        const double num = fabs(lam[0]) * fd, dfd = fd * lam[2], mid = 0.5 * (f_im + f_aux);
        const D2 at_aux = lorentz(num, lam[1], dfd, fr, f_aux), at_fall = lorentz(num, lam[1], dfd, fr, f_fall);
        const double f[3] = {f_im, mid, f_aux};
        for (int i = 0; i < 3; ++i) {
            a[i][0] = 1.0;
            a[i][1] = f[i];
            a[i][2] = f[i] * f[i];
            a[i][3] = f[i] * f[i] * f[i];
        }
        a[3][0] = 0.0;
        a[3][1] = 1.0;
        a[3][2] = 2.0 * f_aux;
        a[3][3] = 3.0 * f_aux * f_aux;
        v[0] = fabs(aux[0]);
        v[1] = fabs(aux[1]);
        v[2] = at_aux.v;
        v[3] = at_aux.v * at_aux.d1;
        solve(4, a, v);
        for (int i = 0; i < 4; ++i) m->aux[i] = v[i];
        m->f_aux = f_aux;
        m->f_fall = f_fall;
        m->lor_numerator = num;
        m->lor_lambda = lam[1];
        m->lor_dfd = dfd;
        m->amp_fall = at_fall.v;
        m->fall_slope = at_fall.v > 0.0 ? -at_fall.d1 : 0.0;
    }
}

// The (2, 2) part of the ringdown, the two shifts of the spheroidal phase, and the ringdown at its start f_im
GWSL_HD void m32_ringdown(const Wf22& w, const double* F, const Common& c, const XasAmp& q, Mode32* m, Link32* k) {
    const XasPhase& p = c.p;
    const double fr = m->f_ring, fd = m->f_damp;
    m->a22_f_ring = w.f_ring;
    m->a22_gamma_r = q.gamma_r;
    m->a22_gamma_d2 = q.gamma_d2;
    m->a22_gamma_d13 = q.gamma_d13;
    m->p22_c0 = p.r[0];
    m->p22_c1 = p.r[1];
    m->p22_c2 = p.r[2];
    m->p22_c4_3 = p.r[3] / 3.0;
    m->p22_cl_fd = p.cl / p.f_damp;
    m->p22_f_ring = p.f_ring;
    m->p22_f_damp = p.f_damp;
    m->p22_beta0 = p.beta0;
    m->p22_beta1 = p.beta1;
    m->p22_inv_eta = p.inv_eta;
    m->t0 = c.t0;
    m->phi_ref = c.phi_ref;
    // the slope and the value of the spheroidal phase follow the (2, 2) phase at two frequencies, with the fit shifts
    {
        const double alpha_l = m->s_alpha_l, alpha2 = m->s_alpha2, alpha4 = m->s_alpha4;
        const double ft = w.f_ring + w.f_damp, xt = ft - fr, it2 = 1.0 / (ft * ft);
        const double slope = m->s_alpha0 + alpha2 * it2 + alpha4 * it2 * it2 + alpha_l * fd / (fd * fd + xt * xt);
        const double alpha0 = m->s_alpha0 + (xas_phase(p, ft).d1 + c.t0) + F[fits::M32 + fits::M32_TIME_SHIFT] - slope;
        const double fp = w.f_ring, phi22 = xas_phase(p, fp).v + c.t0 * fp + c.phi_ref;
        const double phi32 = alpha0 * fp - alpha2 / fp - (1.0 / 3.0) * alpha4 / (fp * fp * fp)
                           + alpha_l * atan((fp - fr) / fd);
        m->s_phi0 = phi22 - phi32 + F[fits::M32 + fits::M32_PHASE_SHIFT];
        m->s_alpha0 = alpha0;
    }
    Complex z[3];
    ringdown32(*m, c, k->f_im, z);
    const double zz = z[0].re * z[0].re + z[0].im * z[0].im;
    const Complex q1 = {(z[1].re * z[0].re + z[1].im * z[0].im) / zz, (z[1].im * z[0].re - z[1].re * z[0].im) / zz};
    const Complex q2 = {(z[2].re * z[0].re + z[2].im * z[0].im) / zz, (z[2].im * z[0].re - z[2].re * z[0].im) / zz};
    k->z_abs = sqrt(zz);
    k->d_abs = k->z_abs * q1.re;
    k->dphi0_rd = q1.im;
    k->d2phi0_rd = q2.im - 2.0 * q1.re * q1.im;
    k->phi0_rd = atan2(z[0].im, z[0].re);
    if (k->phi0_rd > 0.0) k->phi0_rd -= 2.0 * PI;
}

// The intermediate amplitude: 8 conditions
GWSL_HD void m32_amp(const double* F, const Link32& k, Mode32* m) {
    const double* it = F + fits::M32 + fits::M32_INTER_AMP;
    const double f_in = k.f_in, f_im = k.f_im, step = (f_im - f_in) / 5.0;
    const double f[8] = {f_in, f_in, f_in + step, f_in + 2.0 * step, f_in + 3.0 * step, f_in + 4.0 * step, f_im, f_im};
    double poly[8] = {fabs(k.v_in) < 1e-15 ? 1e-15 : k.v_in, k.dv_in, fabs(it[0]), fabs(it[1]), fabs(it[2]),
                      fabs(it[3]), fabs(k.z_abs) < 1e-15 ? 1e-15 : k.z_abs, k.d_abs};
    inter_amp_solve(8, f, poly, (1u << 1) | (1u << 7));
    for (int i = 0; i < 8; ++i) m->amp_int[i] = poly[i];
}

// The phase below the ringdown: 6 conditions for the intermediate region, then the shifts of the three regions
GWSL_HD void m32_phase(const Wf22& w, const double* F, const Common& c, const Link32& k, Mode32* m) {
    const XasPhase& p = c.p;
    const Hm h = hm_of(3, w, F);
    const double eta = w.eta, fr = h.f_ring, fd = h.f_damp, f_im = k.f_im;
    double a[MAX_SYSTEM][MAX_SYSTEM], v[MAX_SYSTEM];
    const double f_match = h.f_meco, fcut = (1.0 + 0.001 * (0.25 / eta - 1.0)) * w.f_meco;
    const double fq[5] = {fcut, (sqrt(3.0) * (fcut - f_im) + 2.0 * (fcut + f_im)) / 4.0, (3.0 * fcut + f_im) / 4.0,
                          (fcut + f_im) / 2.0, f_im};
    for (int i = 0; i < 5; ++i) {
        const double f = fq[i], inv = 1.0 / f, x = f - fr;
        a[i][0] = 1.0;
        a[i][1] = fd / (fd * fd + x * x);
        a[i][2] = inv;
        a[i][3] = inv * inv;
        a[i][4] = (inv * inv) * (inv * inv);
        a[i][5] = inv * inv * inv;
        v[i] = h.fit[fits::M32_INTER_PHASE + i] + c.delta_t;
    }
    if (eta > ETA_EMR) v[4] = k.dphi0_rd;
    {
        const double inv = 1.0 / f_im, x = f_im - fr, den = fd * fd + x * x, i2 = inv * inv;
        a[5][0] = 0.0;
        a[5][1] = -2.0 * fd * x / (den * den);
        a[5][2] = -i2;
        a[5][3] = -2.0 * i2 * inv;
        a[5][4] = -4.0 * i2 * i2 * inv;
        a[5][5] = -3.0 * i2 * i2;
        v[5] = k.d2phi0_rd;
    }
    solve(6, a, v);
    double c0 = v[0];
    const double cl = v[1], c1 = v[2], c2 = v[3], c4 = v[4], c3 = v[5];
    auto inter = [&](double f, double* value, double* slope) {
        const double inv = 1.0 / f, x = f - fr, i2 = inv * inv;
        *value = c0 * f + cl * atan(x / fd) + c1 * log(f) - c2 * inv - (1.0 / 3.0) * c4 * i2 * inv - 0.5 * c3 * i2;
        *slope = c0 + cl * fd / (fd * fd + x * x) + c1 * inv + c2 * i2 + c4 * i2 * i2 + c3 * i2 * inv;
    };
    double iv, id;
    inter(f_im, &iv, &id);
    if (eta <= ETA_EMR) c0 += k.dphi0_rd - id;
    const double lambda_pn = fits::xhm_insp_phase_LambdaPN(32, eta);
    const D2 ins = xas_ins(p, f_match);
    inter(f_match, &iv, &id);
    const double c1_insp = id - (ins.d1 * p.inv_eta + lambda_pn);
    const double c_insp = iv - (ins.v * p.inv_eta + lambda_pn * f_match) - c1_insp * f_match;
    const double f_align = eta > ETA_EMR ? 0.6 * w.f_meco : w.f_meco, phi22 = p.inv_eta * xas_ins(p, f_align).v;
    const double dphi = mod_2pi(phi22 + c.t0 * f_align - (phi22 + lambda_pn * f_align + c1_insp * f_align + c_insp));
    inter(f_im, &iv, &id);
    const double c1_rd = id - k.dphi0_rd, c_rd = iv - k.phi0_rd - c1_rd * f_im;

    m->f_match_in = f_match;
    for (int i = 0; i < 10; ++i) m->tf2[i] = p.tf2[i];
    for (int i = 0; i < 4; ++i) m->sigma[i] = p.sigma[i];
    m->ins_scale = fits::PHI_N * (1.0 / eta);
    m->ins_linear = lambda_pn + c1_insp;
    m->ins_const = c_insp + dphi + c.phi_ref;
    m->phase_int[P32_C0] = c0;
    m->phase_int[P32_CL] = cl;
    m->phase_int[P32_C1] = c1;
    m->phase_int[P32_C2] = c2;
    m->phase_int[P32_C4] = c4;
    m->phase_int[P32_C3] = c3;
    m->phase_int[P32_CONST] = dphi + c.phi_ref;
    m->rd_linear = c1_rd;
    m->rd_const = c_rd + dphi + c.phi_ref;
}

// ------------------------------------------------------------------------------------------------- the set-up
// The coefficients of the five modes of a source. m1 >= m2 [solar masses]; chi1, chi2: the spins along the orbital
// angular momentum; f_ref [Hz]; af: the final spins of the remnant.
// One part of the set-up of the modes from the fit record F (fit_record): 0 the (2, 2) mode, 1..3 the (2, 1), (3, 3),
// (4, 4) modes, 4 the (3, 2) mode; the parts are independent, so that the threads of a GPU make them side by side
GWSL_HD void modes_part(double m1, double m2, double chi1, double chi2, double f_ref, const double* F, int part, Modes* out) {
    const fits::Base b = base_of(m1, m2, chi1, chi2);
    const Wf22 w = wf22_of(b, m1 + m2, f_ref, F);
    Common c;
    common_setup(w, F, &c);
    if (part >= 1 && part <= 3) {
        ModeHM* hm[3] = {&out->m21, &out->m33, &out->m44};
        hm_amp_setup(part - 1, w, F, hm[part - 1]);
        hm_phase_setup(part - 1, w, F, c, hm[part - 1]);
        return;
    }
    XasAmp q;
    xas_amp_setup(w, F, &q);
    if (part == 0) {
        mode22_setup(w, c, q, &out->m22);
        return;
    }
    Link32 k;
    m32_first(w, F, &out->m32, &k);
    m32_ringdown(w, F, c, q, &out->m32, &k);
    m32_amp(F, k, &out->m32);
    m32_phase(w, F, c, k, &out->m32);
}

GWSL_HD void modes_setup(double m1, double m2, double chi1, double chi2, double f_ref, FinalSpin af, Modes* out) {
    double F[fits::FIT_COUNT];
    const fits::Base b = base_of(m1, m2, chi1, chi2);
    fit_record(b, af, F);
    const Wf22 w = wf22_of(b, m1 + m2, f_ref, F);
    Common c;
    XasAmp q;
    Link32 k;
    common_setup(w, F, &c);
    xas_amp_setup(w, F, &q);
    mode22_setup(w, c, q, &out->m22);
    ModeHM* hm[3] = {&out->m21, &out->m33, &out->m44};
    for (int j = 0; j < 3; ++j) {
        hm_amp_setup(j, w, F, hm[j]);
        hm_phase_setup(j, w, F, c, hm[j]);
    }
    m32_first(w, F, &out->m32, &k);
    m32_ringdown(w, F, c, q, &out->m32, &k);
    m32_amp(F, k, &out->m32);
    m32_phase(w, F, c, k, &out->m32);
}

}  // namespace xphm
}  // namespace gwsl
