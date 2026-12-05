// The entry of tests/test_xphm_kernel.py into the headers of IMRPhenomXPHM (src/gwsl/kernels/waveforms/xphm): the
// pieces of n sources at the same frequencies, with the MSA and with the SpinTaylor angles, for ctypes.
#include <vector>

#include "waveforms/xphm/xphm_st.h"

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

// The same with the SpinTaylor angles. settings: f_min, delta_f, f_top, tol and lal_end (1: LAL's end of the inspiral
// angles, see SpinTaylorSettings). route: (n,) 0 for the SpinTaylor angles, 1 for the MSA angles, -1 where the source
// has no waveform (the pieces are then NaN). ends: (n, 2), the frequencies [Hz] of the first of the last time samples
// and of the start of the MRD angles (NaN with the MSA angles).
void xphm_st_pieces_batch(int n, const double* params, int n_f, const double* f, const double* settings, int twist_float,
                          double* out, int* route, double* ends) {
    const SpinTaylorSettings s = {settings[0], settings[1], settings[2], settings[3], settings[4] == 1.0};
    int capacity = 256;
    std::vector<double> memory;
    for (int i = 0; i < n; ++i) {
        const double* p = params + 12 * i;
        XPHMST w;
        int status;
        for (;;) {
            memory.assign((size_t)2 * capacity * (1 + NODE + NODE_T), 0.0);
            double* m = memory.data();
            const NodeSlots slots = {{m, m + capacity},
                                     {m + 2 * capacity, m + (2 + NODE) * capacity},
                                     {m + (2 + 2 * NODE) * capacity, m + (2 + 2 * NODE + NODE_T) * capacity},
                                     capacity};
            status = xphm_st_setup(p[0], p[1], p + 2, p + 5, p[8], p[9], p[10], p[11], s, slots, &w);
            if (status != FULL) break;
            capacity *= 2;
        }
        route[i] = status == VALID ? (w.msa ? 1 : 0) : -1;
        const bool st = status == VALID && !w.msa;
        ends[2 * i] = st ? w.head.x0 / w.w.m_sec : NAN;
        ends[2 * i + 1] = st ? w.head.f_trans / w.w.m_sec : NAN;
        double* o = out + (size_t)i * 3 * N_MODES * n_f * 2;
        for (int j = 0; j < n_f; ++j) {
            Complex pieces[3][N_MODES];
            if (status != VALID)
                for (int a = 0; a < 3; ++a)
                    for (int k = 0; k < N_MODES; ++k) pieces[a][k] = {NAN, NAN};
            else if (twist_float)
                xphm_st_pieces<float>(w, f[j], pieces[0], pieces[1], pieces[2]);
            else
                xphm_st_pieces<double>(w, f[j], pieces[0], pieces[1], pieces[2]);
            for (int a = 0; a < 3; ++a)
                for (int k = 0; k < N_MODES; ++k) {
                    double* z = o + ((size_t)(a * N_MODES + k) * n_f + j) * 2;
                    z[0] = pieces[a][k].re;
                    z[1] = pieces[a][k].im;
                }
        }
    }
}

// LAL's last time sample of each source with the SpinTaylor angles, with LAL's integration of the end of the inspiral
// only where spintaylor_end_needed asks for it (gate) or for every source. params: (n, 12) as above; settings as above,
// with lal_end 1.
// last: (n,) the index of LAL's last sample (NaN without the SpinTaylor angles); gated: (n,) whether the gate asked.
void xphm_st_last_batch(int n, const double* params, const double* settings, int gate, double* last, int* gated) {
    const SpinTaylorSettings s = {settings[0], settings[1], settings[2], settings[3], settings[4] == 1.0};
    int capacity = 256;
    std::vector<double> memory;
    for (int i = 0; i < n; ++i) {
        const double* p = params + 12 * i;
        XPHMST w;
        int status;
        for (;;) {
            memory.assign((size_t)2 * capacity * (1 + NODE + NODE_T), 0.0);
            double* m = memory.data();
            const NodeSlots slots = {{m, m + capacity},
                                     {m + 2 * capacity, m + (2 + NODE) * capacity},
                                     {m + (2 + 2 * NODE) * capacity, m + (2 + 2 * NODE + NODE_T) * capacity},
                                     capacity};
            status = xphm_st_setup(p[0], p[1], p + 2, p + 5, p[8], p[9], p[10], p[11], s, slots, &w, gate != 0);
            if (status != FULL) break;
            capacity *= 2;
        }
        const bool st = status == VALID && !w.msa;
        last[i] = st ? w.head.last : NAN;
        gated[i] = 0;
        if (st) {       // the gate again, on a fresh solve of the source
            memory.assign((size_t)2 * capacity * (1 + NODE + NODE_T), 0.0);
            double* m = memory.data();
            const NodeSlots slots = {{m, m + capacity},
                                     {m + 2 * capacity, m + (2 + NODE) * capacity},
                                     {m + (2 + 2 * NODE) * capacity, m + (2 + 2 * NODE + NODE_T) * capacity},
                                     capacity};
            SideResult r[2];
            for (int side = 0; side < 2; ++side) r[side] = solve_side(w.row, side, s.tol, slots);
            gated[i] = spintaylor_end_needed(w.row, slots, r);
        }
    }
}
}
