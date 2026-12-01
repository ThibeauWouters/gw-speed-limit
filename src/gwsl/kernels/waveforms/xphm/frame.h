// The frame of the total angular momentum J of IMRPhenomXPHM at the reference frequency, and the spin-weighted
// spherical harmonics of the line of sight in it, in double precision.
//
// The spins are given in LAL's frame at f_ref, in which the orbital angular momentum L is along z and the line of sight
// is in the x-z plane. J is L, at the order of the precession version, plus the spins. We follow ripple's
// compute_thetaJN_kappa_and_zeta (gwsl.ripple_st, IMRPhenomX/LALSimIMRPhenomX_precession.py) for PrecVersion 223 and
// j_frame of SpinTaylor_angles.py for PrecVersion 320: the two differ only in the spin-orbit terms of L.
#pragma once

#include "waveforms/xphm/common.h"

namespace gwsl {
namespace xphm {

struct Vec3 {
    double x, y, z;
};

// A rotation about an axis, by cos and sin of its angle
struct Rotation {
    double c, s;
};

GWSL_HD Rotation rotation(double angle) {
    return {cos(angle), sin(angle)};
}
GWSL_HD Vec3 rotate_z(Rotation r, Vec3 v) {
    return {v.x * r.c - v.y * r.s, v.x * r.s + v.y * r.c, v.z};
}
GWSL_HD Vec3 rotate_y(Rotation r, Vec3 v) {
    return {v.x * r.c + v.z * r.s, v.y, -v.x * r.s + v.z * r.c};
}

// The J frame of a source: the polar and azimuthal angles of J in the L frame, the angle kappa of the line of sight
// about J, the angle theta_JN between J and the line of sight, and the rotation zeta of the polarisations
struct JFrame {
    double theta_j, phi_j, kappa, theta_jn, zeta;
};

// The orbital angular momentum at f_ref is the 3PN series of PrecVersion 223 (msa = true) or of the SpinTaylor angles
// of PrecVersion 320 (msa = false). m1 >= m2 [solar masses]; chi1, chi2: the spins in the L frame at f_ref.
GWSL_HD JFrame j_frame(double m1, double m2, const double* chi1, const double* chi2, double phi_ref, double inclination,
                       double f_ref, bool msa) {
    const Vec3 c1 = {chi1[0], chi1[1], chi1[2]}, c2 = {chi2[0], chi2[1], chi2[2]};
    const double total = m1 + m2, a = m1 / total, b = m2 / total, eta = a * b, a2 = a * a, b2 = b * b;
    const double m_sec = total * MTSUN;
    const double delta = sqrt(fmax(1.0 - 4.0 * eta, 0.0)), sx = c1.x * a2 + c2.x * b2, sy = c1.y * a2 + c2.y * b2;
    const double v = cbrt(PI * m_sec * f_ref), x = v * v;
    const double l2 = 1.5 + eta / 6.0, l4 = (81 + (-57 + eta) * eta) / 24.0;
    double l3, l5;
    if (msa) {
        const double sum = c1.z + c2.z, dif = c1.z - c2.z;
        l3 = (-7.0 * (sum + dif * delta) + 5.0 * sum * eta) / 6.0;
        l5 = (-1650.0 * (sum + dif * delta) + 1336.0 * sum * eta + 511.0 * dif * delta * eta + 28.0 * sum * eta * eta)
           / 600.0;
    } else {
        l3 = (5.0 * (c1.z * (-2 - 2 * delta + eta) + c2.z * (-2 + 2 * delta + eta))) / 6.0;
        l5 = (-7 * (c1.z * (72 + delta * (72 - 31 * eta) + eta * (-121 + 2 * eta))
                    + c2.z * (72 + eta * (-121 + 2 * eta) + delta * (-72 + 31 * eta))))
           / 144.0;
    }
    const double l6 = (10935 + eta * (-62001 + eta * (1674 + 7 * eta) + 2214 * PI * PI)) / 1296.0;
    const double l_ref = (eta / v) * (1.0 + l2 * x + l3 * (x * v) + l4 * x * x + l5 * (x * x * v) + l6 * x * x * x);
    const Vec3 j = {sx, sy, a2 * c1.z + b2 * c2.z + l_ref};
    const double j0 = sqrt(j.x * j.x + j.y * j.y + j.z * j.z);
    const double theta_j = j0 < 1e-10 ? 0.0 : acos(j.z / j0);
    const double phi_j = (fabs(j.x) < 1e-15 && fabs(j.y) < 1e-15) ? 0.0 : atan2(j.y, j.x);
    const double si = sin(inclination), ci = cos(inclination);
    const Vec3 n = {si * cos(PI / 2.0 - phi_ref), si * sin(PI / 2.0 - phi_ref), ci};
    const Rotation rp = rotation(-phi_j), rt = rotation(-theta_j);
    const Vec3 nj = rotate_y(rt, rotate_z(rp, n));
    const double kappa = (fabs(nj.y) < 1e-15 && fabs(nj.x) < 1e-15) ? 0.0 : atan2(nj.y, nj.x);
    const double theta_jn = acos((j.x * n.x + j.y * n.y + j.z * n.z) / j0);
    // zeta: the angle of the x axis of the wave frame in the plane of the sky of the J frame
    const Vec3 xw = rotate_z(rotation(-kappa),
                             rotate_y(rt, rotate_z(rp, {-ci * sin(phi_ref), -ci * cos(phi_ref), si})));
    return {theta_j, phi_j, kappa, theta_jn, atan2(xw.y, xw.x * cos(theta_jn) - xw.z * sin(theta_jn))};
}

// The harmonics -2Y_lm(theta, 0): y[0..4] for l = 2, y[5..11] for l = 3, y[12..20] for l = 4, each for m = -l..l
constexpr int N_HARMONICS = 21;
constexpr int Y2 = 0, Y3 = 5, Y4 = 12;

GWSL_HD void harmonics(double theta, double* y) {
    const double c = cos(theta), s = sin(theta), ch = cos(theta / 2.0), sh = sin(theta / 2.0);
    const double s2 = sin(2.0 * theta), s3 = sin(3.0 * theta), s4 = sin(4.0 * theta), c2 = cos(2.0 * theta);
    const double ch2 = ch * ch, ch4 = ch2 * ch2, sh2 = sh * sh, sh4 = sh2 * sh2;
    y[0] = sqrt(5.0 / (64.0 * PI)) * (1.0 - c) * (1.0 - c);
    y[1] = sqrt(5.0 / (16.0 * PI)) * s * (1.0 - c);
    y[2] = sqrt(15.0 / (32.0 * PI)) * s * s;
    y[3] = sqrt(5.0 / (16.0 * PI)) * s * (1.0 + c);
    y[4] = sqrt(5.0 / (64.0 * PI)) * (1.0 + c) * (1.0 + c);
    y[5] = sqrt(21.0 / (2.0 * PI)) * ch * (sh4 * sh);
    y[6] = sqrt(7.0 / (4.0 * PI)) * (2.0 + 3.0 * c) * sh4;
    y[7] = sqrt(35.0 / (2.0 * PI)) * (s + 4.0 * s2 - 3.0 * s3) / 32.0;
    y[8] = (sqrt(105.0 / (2.0 * PI)) * c * (s * s)) / 4.0;
    y[9] = -sqrt(35.0 / (2.0 * PI)) * (s - 4.0 * s2 - 3.0 * s3) / 32.0;
    y[10] = sqrt(7.0 / PI) * ch4 * (-2.0 + 3.0 * c) / 2.0;
    y[11] = -sqrt(21.0 / (2.0 * PI)) * (ch4 * ch) * sh;
    y[12] = 3.0 * sqrt(7.0 / PI) * ch2 * (sh4 * sh2);
    y[13] = 3.0 * sqrt(7.0 / (2.0 * PI)) * ch * (1.0 + 2.0 * c) * (sh4 * sh);
    y[14] = 3.0 * (9.0 + 14.0 * c + 7.0 * c2) * sh4 / (4.0 * sqrt(PI));
    y[15] = 3.0 * (3.0 * s + 2.0 * s2 + 7.0 * s3 - 7.0 * s4) / (32.0 * sqrt(2.0 * PI));
    y[16] = 3.0 * sqrt(5.0 / (2.0 * PI)) * (5.0 + 7.0 * c2) * (s * s) / 16.0;
    y[17] = 3.0 * (3.0 * s - 2.0 * s2 + 7.0 * s3 + 7.0 * s4) / (32.0 * sqrt(2.0 * PI));
    y[18] = 3.0 * ch4 * (9.0 - 14.0 * c + 7.0 * c2) / (4.0 * sqrt(PI));
    y[19] = -3.0 * sqrt(7.0 / (2.0 * PI)) * (ch4 * ch) * (-1.0 + 2.0 * c) * sh;
    y[20] = 3.0 * sqrt(7.0 / PI) * (ch4 * ch2) * sh2;
}

}  // namespace xphm
}  // namespace gwsl
