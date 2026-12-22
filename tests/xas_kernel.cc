// The entry of tests/test_xas.py into the header of IMRPhenomXAS_NRTidalv3 (waveforms/xasnrtidal.h), for ctypes.
#include <chrono>
#include <vector>

#include "waveforms/xasnrtidal.h"

using namespace gwsl;

static void rounded(const XasNRTidalT<double>& from, XasNRTidal& to) {
    const double* a = reinterpret_cast<const double*>(&from);
    float* b = reinterpret_cast<float*>(&to);
    for (size_t i = 0; i < sizeof(to) / sizeof(float); i++) b[i] = (float)a[i];
}

extern "C" {

// The amplitude at 1 Mpc and the phase of n sources at the frequencies f. params: (n, 6): M_c, q, chi_1, chi_2,
// lambda_1, lambda_2. form: 0 for double precision, 1 for single precision with the set-up in double precision, 2 for
// single precision throughout. out: (n, n_f, 2).
void xas_batch(int n, const double* params, int n_f, const double* f, double f_ref, int form, double* out) {
    for (int i = 0; i < n; i++) {
        const double* p = params + 6 * i;
        XasNRTidalT<double> w;
        xas_setup<BOTH_PARTS, double>(p[0], p[1], p[2], p[3], p[4], p[5], f_ref, &w.phase, &w.amplitude);
        XasNRTidal ws;
        if (form == 1) rounded(w, ws);
        if (form == 2) xas_setup<BOTH_PARTS, float>(p[0], p[1], p[2], p[3], p[4], p[5], f_ref, &ws.phase, &ws.amplitude);
        for (int j = 0; j < n_f; j++) {
            double* o = out + 2 * ((size_t)i * n_f + j);
            if (form == 0) {
                xas_amplitude_phase(w, f[j], o, o + 1);
                continue;
            }
            float powers[N_POWERS];
            double exact[N_POWERS];
            xas_powers<double>((float)f[j], exact);
            for (int k = 0; k < N_POWERS - 1; k++) powers[k] = (float)exact[k];
            const int regions = f[j] < xas_simple(ws.phase, ws.amplitude) ? XAS_INSPIRAL : XAS_ALL;
            o[0] = xas_amplitude_at(ws.amplitude, powers, regions);
            o[1] = xas_phase_at(ws.phase, powers, regions);
        }
    }
}
}
