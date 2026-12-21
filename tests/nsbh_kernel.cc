// The entry of tests/test_nsbh.py into the header of IMRPhenomNSBH (src/gwsl/kernels/waveforms/nsbh.h), for ctypes.
#include "likelihood/tables.h"

using namespace gwsl;

extern "C" {

// The amplitude at 1 Mpc and the phase of n sources at the frequencies f. params: (n, 5): M_c, q, chi_1, chi_2,
// lambda_2. form: 0 for double precision, 1 for single precision with the set-up in double precision (the CPU), 2 for
// single precision throughout (the GPU). out: (n, n_f, 2).
void nsbh_batch(int n, const double* params, int n_f, const double* f, double f_ref, const float* f_ringdown,
                const float* f_damping, int n_qnm, int form, double* out) {
    const QNMTables qnm = {f_ringdown, f_damping, n_qnm};
    for (int i = 0; i < n; i++) {
        const double* p = params + 5 * i;
        const NSBHT<double> w = nsbh_setup<BOTH_PARTS, double>(p[0], p[1], p[2], p[3], p[4], f_ref, qnm);
        NSBH ws;
        if (form == 1) round_to_single(w, ws);
        if (form == 2) ws = nsbh_setup<BOTH_PARTS, float>(p[0], p[1], p[2], p[3], p[4], f_ref, qnm);
        for (int j = 0; j < n_f; j++) {
            double* o = out + 2 * ((size_t)i * n_f + j);
            if (form == 0) {
                nsbh_amplitude_phase(w, f[j], o, o + 1);
                continue;
            }
            float powers[N_POWERS], amplitude, phase;
            edge_powers((float)f[j], powers);
            const int regions = f[j] < ws.phase.f1 ? NSBH_INSPIRAL : (f[j] < ws.phase.f2 ? NSBH_INTERMEDIATE : NSBH_ALL);
            nsbh_at(ws.phase, ws.amplitude, powers, &amplitude, &phase, regions);
            o[0] = amplitude;
            o[1] = phase;
        }
    }
}

// y^2 of nsbh_tidal_radius in double and in single precision, for n pairs of a and k
void tidal_radius_batch(int n, const double* a, const double* k, double* out, float* out_single) {
    for (int i = 0; i < n; i++) {
        out[i] = nsbh_tidal_radius<double>(a[i], k[i]);
        out_single[i] = nsbh_tidal_radius<float>((float)a[i], (float)k[i]);
    }
}
}
