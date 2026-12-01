// The entry of tests/test_xphm_kernel.py into the headers of IMRPhenomXPHM (src/gwsl/kernels/xphm): the pieces of n
// sources at the same frequencies, for ctypes.
#include "xphm/xphm.h"

using namespace gwsl::xphm;

extern "C" {

// params: (n, 12): m1, m2, chi1 (3), chi2 (3), distance, inclination, phi_ref, f_ref. f: (n_f,). out: (n, 3, 5, n_f, 2):
// h, t_plus, t_cross of each mode at each frequency, (re, im). twist_float: the twist in single precision.
void xphm_pieces_batch(int n, const double* params, int n_f, const double* f, int final_spin_mod, int twist_float,
                       double* out) {
    for (int i = 0; i < n; ++i) {
        const double* p = params + 12 * i;
        XPHM w;
        xphm_setup(p[0], p[1], p + 2, p + 5, p[8], p[9], p[10], p[11], &w, final_spin_mod);
        double* o = out + (size_t)i * 3 * N_MODES * n_f * 2;
        for (int j = 0; j < n_f; ++j) {
            Complex pieces[3][N_MODES];
            if (twist_float)
                xphm_pieces<float>(w, f[j], pieces[0], pieces[1], pieces[2]);
            else
                xphm_pieces<double>(w, f[j], pieces[0], pieces[1], pieces[2]);
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < N_MODES; ++k) {
                    double* z = o + ((size_t)(a * N_MODES + k) * n_f + j) * 2;
                    z[0] = pieces[a][k].re;
                    z[1] = pieces[a][k].im;
                }
        }
    }
}

}
