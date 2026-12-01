// The binned likelihood as an XLA custom call on the CPU: the points are spread over threads with OpenMP, and each
// runs the four steps of likelihood.h in turn.
#include <omp.h>

#include <vector>

#include "bindings.h"
#include "density.h"
#include "exact.h"
#include "latent.h"
#include "stage.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace gwsl {

// What the form for one thread needs besides the tables: the powers of f of the edges and the products of the
// calibration basis, made once for a call
struct CpuTables {
    Tables t;
    std::vector<float> powers, pairs, nodes;
    explicit CpuTables(const Tables& tables) : t(tables) {
        finish_tables(t);
        powers.resize((size_t)t.n_edges * N_POWERS);
        fill_powers(t, powers.data());
        pairs.resize((size_t)t.n_detectors * t.n_bins * PAIRS_PADDED);
        nodes.resize((size_t)t.n_detectors * t.n_bins * NODES_PADDED);
        if (t.n_nodes > 0) calibration_products(t, pairs.data(), nodes.data());
    }
};

// The workspace and scratch of one thread
struct ThreadState {
    std::vector<float> memory, phasors;
    Workspace ws;
    ThreadScratch scratch;
    ThreadState(const Tables& t, const CpuTables& f) : memory(workspace_size(t)), phasors(2 * t.n_edges) {
        ws = workspace(t, memory.data());
        scratch = ThreadScratch{f.pairs.data(), f.nodes.data(), phasors.data()};
    }
};

static ffi::Error likelihood_cpu(Floats params, Floats edges, Floats widths, Floats bins, Floats detectors,
                                 Floats basis, Floats variances, Floats qnm_ringdown, Floats qnm_damping, float f_ref,
                                 float df, float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                                 int32_t waveform, ffi::ResultBuffer<ffi::F32> log_likelihood,
                                 ffi::ResultBuffer<ffi::F32> shift) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    ffi::Error error = check(t, params);
    if (error.failure()) return error;
    const int n = (int)params.dimensions()[0];
    const float* p = params.typed_data();
    float* out = log_likelihood->typed_data();
    float* out_shift = shift->typed_data();
    CpuTables fast(t);
#pragma omp parallel
    {
        ThreadState state(fast.t, fast);
#pragma omp for schedule(static)
        for (int j = 0; j < n; j++) {
            const float* pj = p + N_PARAMETERS * j;
            double intrinsic[N_PARAMETERS];
            for (int i = 0; i < N_PARAMETERS; i++) intrinsic[i] = pj[i];
            Waveform w = setup_waveform_double(fast.t, intrinsic);
            float s = linear_free_shift(fast.t, edges_fast(fast.t, w, state.ws.edges));
            Extrinsic x = extrinsic(fast.t, pj, s);
            bins_by_detector(fast.t, x, state.ws.edges, state.scratch.phasors, state.ws.bins);
            moments_by_bin(fast.t, state.scratch.pairs, state.scratch.nodes, state.ws.bins, state.ws.moments);
            out[j] = marginalise_fast(fast.t, state.ws.moments);
            out_shift[j] = s;
        }
    }
    return ffi::Error::Success();
}

// The density ln(L pi V) of points of the unit cube (density.h)
static ffi::Error density_cpu(Floats points, Floats chart, Floats edges, Floats widths, Floats bins, Floats detectors,
                              Floats basis, Floats variances, Floats qnm_ringdown, Floats qnm_damping, float f_ref,
                              float df, float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                              int32_t waveform, ffi::ResultBuffer<ffi::F32> log_density_out) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    if (chart.element_count() != CHART_SIZE) return ffi::Error::InvalidArgument("the chart has the wrong size");
    Chart c = chart_from(chart.typed_data());
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (d != c.n_dimensions) return ffi::Error::InvalidArgument("the points do not have the chart's dimensions");
    const float* u = points.typed_data();
    float* out = log_density_out->typed_data();
    CpuTables fast(t);
#pragma omp parallel
    {
        ThreadState state(fast.t, fast);
#pragma omp for schedule(dynamic, 16)
        for (int j = 0; j < n; j++) out[j] = log_density_fast(c, fast.t, u + (size_t)d * j, state.ws, state.scratch);
    }
    return ffi::Error::Success();
}


static ffi::Error de_stage_cpu(Floats u0, Floats l0, Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart,
                               Floats edges, Floats widths, Floats bins, Floats detectors, Floats basis,
                               Floats variances, Floats qnm_ringdown, Floats qnm_damping, float f_ref, float df,
                               float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                               int32_t waveform, int32_t n_delete, int32_t n_steps, int32_t max_iter, float dlogz,
                               ffi::ResultBuffer<ffi::S32> iterations, ffi::ResultBuffer<ffi::F32> live_u,
                               ffi::ResultBuffer<ffi::F32> live_l, ffi::ResultBuffer<ffi::F32> dead_u,
                               ffi::ResultBuffer<ffi::F32> dead_l) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    Chart c = chart_from(chart.typed_data());
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1], K = n_delete;
    if (d != c.n_dimensions || (N - K) / 2 < 2) return ffi::Error::InvalidArgument("bad sizes");
    const uint64_t seed = ((uint64_t)seed_words.typed_data()[0] << 32) | seed_words.typed_data()[1];
    CpuTables fast(t);
    auto evolve = [&](const Iteration& it, float* u, float* l) {
#pragma omp parallel
        {
            ThreadState state(fast.t, fast);
#pragma omp for schedule(dynamic, 4)
            for (int w = 0; w < K; w++) {
                float x[MAX_DIMENSIONS], proposal[MAX_DIMENSIONS];
                std::memcpy(x, &it.starts[(size_t)it.start[w] * d], sizeof(float) * d);
                float lx = it.start_l[it.start[w]];
                Random r(stream_key(seed, (uint64_t)it.index + 1, (uint64_t)w));
                for (int s = 0; s < n_steps; s++) {
                    DEMove m = draw_move(r, it.n_pairs, d);
                    if (!propose(m, x, it.donors, d, proposal)) continue;
                    float lp = log_density_fast(c, fast.t, proposal, state.ws, state.scratch);
                    if (lp > it.lstar) {
                        std::memcpy(x, proposal, sizeof(float) * d);
                        lx = lp;
                    }
                }
                std::memcpy(&u[(size_t)w * d], x, sizeof(float) * d);
                l[w] = lx;
            }
        }
    };
    iterations->typed_data()[0] = de_stage(N, d, K, max_iter, dlogz, seed, log_x0.typed_data()[0], u0.typed_data(),
                                           l0.typed_data(), dead_u->typed_data(), dead_l->typed_data(),
                                           live_u->typed_data(), live_l->typed_data(), evolve);
    return ffi::Error::Success();
}


// One stage of the sampler of gwsl.latent (latent.h)
static ffi::Error latent_stage_cpu(Floats u0, Floats l0, Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart,
                                   Floats mirrors, Floats edges, Floats widths, Floats bins, Floats detectors,
                                   Floats basis, Floats variances, Floats qnm_ringdown, Floats qnm_damping, float f_ref,
                                   float df, float gmst, float inv_scale, float shift_max, float calibration_shift_max,
                                   int32_t waveform, int32_t n_delete, int32_t n_candidates, int32_t n_modes,
                                   int32_t n_blocks, int32_t max_iter, int32_t mode_mask, int32_t adapt, float width,
                                   float rscale, float dlogz, float initial_blocks, float min_blocks, float target,
                                   float smooth, float factor, std::string_view head, std::string_view block,
                                   ffi::ResultBuffer<ffi::S32> iterations, ffi::ResultBuffer<ffi::F32> live_u,
                                   ffi::ResultBuffer<ffi::F32> live_l, ffi::ResultBuffer<ffi::F32> dead_u,
                                   ffi::ResultBuffer<ffi::F32> dead_l) {
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    Chart c = chart_from(chart.typed_data());
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1];
    if (d != c.n_dimensions) return ffi::Error::InvalidArgument("bad sizes");
    const uint64_t seed = ((uint64_t)seed_words.typed_data()[0] << 32) | seed_words.typed_data()[1];
    LatentSettings s{N, n_delete, n_candidates, n_modes, max_iter, std::string(head), std::string(block), n_blocks,
                     width, rscale, dlogz, (uint32_t)mode_mask, adapt != 0, initial_blocks, min_blocks, target, smooth,
                     factor};
    std::vector<double> planes(mirrors.typed_data(), mirrors.typed_data() + mirrors.element_count());
    CpuTables fast(t);
    const int threads = omp_get_max_threads();
    std::vector<ThreadState*> states(threads);
    for (int i = 0; i < threads; i++) states[i] = new ThreadState(fast.t, fast);
    auto evaluate = [&](const float* points, int K, int S, char* valid, float* out, int n, float lstar, bool lazy) {
#pragma omp parallel for schedule(dynamic, 4)
        for (int k = 0; k < K; k++) {
            ThreadState& st = *states[omp_get_thread_num()];
            bool done = false;
            for (int j = 0; j < S; j++) {
                const size_t i = (size_t)k * S + j;
                if (j >= n || done || !valid[i]) {
                    out[i] = -INFINITY;
                    valid[i] = valid[i] && !done && j < n;
                    continue;
                }
                out[i] = log_density_fast(c, fast.t, points + i * d, st.ws, st.scratch);
                if (lazy && out[i] > lstar) done = true;
            }
        }
    };
    CpuMover<decltype(evaluate)> mover(s, c, planes, d, seed, evaluate);
    iterations->typed_data()[0] = latent_stage(s, (int)planes.size() / 4, d, seed, log_x0.typed_data()[0],
                                               u0.typed_data(), l0.typed_data(), dead_u->typed_data(),
                                               dead_l->typed_data(), live_u->typed_data(), live_l->typed_data(), mover);
    for (ThreadState* p : states) delete p;
    return ffi::Error::Success();
}

}  // namespace gwsl

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_density_cpu, gwsl::density_cpu,
                              xla::ffi::Ffi::Bind()
                                  .Arg<gwsl::Floats>()   // points
                                  .Arg<gwsl::Floats>()   // chart
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Attr<float>("f_ref")
                                  .Attr<float>("df")
                                  .Attr<float>("gmst")
                                  .Attr<float>("inv_scale")
                                  .Attr<float>("shift_max")
                                  .Attr<float>("calibration_shift_max")
                                  .Attr<int32_t>("waveform")
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_likelihood_cpu, gwsl::likelihood_cpu, GWSL_BIND_LIKELIHOOD(xla::ffi::Ffi::Bind()));

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_de_stage_cpu, gwsl::de_stage_cpu,
                              xla::ffi::Ffi::Bind()
                                  .Arg<gwsl::Floats>()                     // u0
                                  .Arg<gwsl::Floats>()                     // l0
                                  .Arg<gwsl::Floats>()                     // log_x0
                                  .Arg<xla::ffi::Buffer<xla::ffi::U32>>()  // the seed, two words
                                  .Arg<gwsl::Floats>()                     // chart
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Attr<float>("f_ref")
                                  .Attr<float>("df")
                                  .Attr<float>("gmst")
                                  .Attr<float>("inv_scale")
                                  .Attr<float>("shift_max")
                                  .Attr<float>("calibration_shift_max")
                                  .Attr<int32_t>("waveform")
                                  .Attr<int32_t>("n_delete")
                                  .Attr<int32_t>("n_steps")
                                  .Attr<int32_t>("max_iter")
                                  .Attr<float>("dlogz")
                                  .Ret<xla::ffi::Buffer<xla::ffi::S32>>()  // iterations
                                  .Ret<gwsl::Floats>()                     // live points
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()                     // dead points
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_latent_stage_cpu, gwsl::latent_stage_cpu,
                              xla::ffi::Ffi::Bind()
                                  .Arg<gwsl::Floats>()                     // u0
                                  .Arg<gwsl::Floats>()                     // l0
                                  .Arg<gwsl::Floats>()                     // log_x0
                                  .Arg<xla::ffi::Buffer<xla::ffi::U32>>()  // the seed
                                  .Arg<gwsl::Floats>()                     // chart
                                  .Arg<gwsl::Floats>()                     // mirrors (m, 4)
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Arg<gwsl::Floats>()
                                  .Attr<float>("f_ref")
                                  .Attr<float>("df")
                                  .Attr<float>("gmst")
                                  .Attr<float>("inv_scale")
                                  .Attr<float>("shift_max")
                                  .Attr<float>("calibration_shift_max")
                                  .Attr<int32_t>("waveform")
                                  .Attr<int32_t>("n_delete")
                                  .Attr<int32_t>("n_candidates")
                                  .Attr<int32_t>("n_modes")
                                  .Attr<int32_t>("n_blocks")
                                  .Attr<int32_t>("max_iter")
                                  .Attr<int32_t>("mode_mask")
                                  .Attr<int32_t>("adapt")
                                  .Attr<float>("width")
                                  .Attr<float>("rscale")
                                  .Attr<float>("dlogz")
                                  .Attr<float>("initial_blocks")
                                  .Attr<float>("min_blocks")
                                  .Attr<float>("target")
                                  .Attr<float>("smooth")
                                  .Attr<float>("factor")
                                  .Attr<std::string_view>("head")
                                  .Attr<std::string_view>("block")
                                  .Ret<xla::ffi::Buffer<xla::ffi::S32>>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>());

// The exact likelihood of the refits (exact.h), called from Python with ctypes: the candidates are on the host
extern "C" int gwsl_exact_log_likelihood(int n_frequencies, int n_detectors, int n_nodes, const double* f,
                                         const double* data, const double* weight, const double* basis,
                                         const double* detectors, const double* variances, double df, double f_ref,
                                         double t_trigger, double gmst, double shift_max, const float* f_ringdown,
                                         const float* f_damping, int n_qnm, int tidal, int n, int n_parameters,
                                         const double* candidates, double* out) {
    if (n_nodes != gwsl::EXACT_NODES || n_detectors > gwsl::MAX_DETECTORS) return 1;
    gwsl::ExactTables t;
    t.n_frequencies = n_frequencies;
    t.n_detectors = n_detectors;
    t.n_nodes = n_nodes;
    t.f = f;
    t.data = data;
    t.weight = weight;
    t.basis = basis;
    t.detectors = detectors;
    t.df = df;
    t.f_ref = f_ref;
    t.t_trigger = t_trigger;
    t.gmst = gmst;
    t.qnm = gwsl::QNMTables{f_ringdown, f_damping, n_qnm};
    t.tidal = tidal;
    t.calibration_shift_max = shift_max;
    gwsl::finish_exact_tables(t, variances);
    gwsl::exact_log_likelihoods(t, n, n_parameters, candidates, out);
    return 0;
}
