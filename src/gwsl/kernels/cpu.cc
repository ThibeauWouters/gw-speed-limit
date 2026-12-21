// The handlers of the CPU: the binned likelihood, the densities and the stages of the samplers as XLA custom calls,
// with the points (or the walkers' candidates) spread over threads with OpenMP, each thread computing a point in turn;
// and, called from Python with ctypes, the exact likelihoods of the refits and the SpinTaylor pieces of the summary
// data.
#include <omp.h>

#include <vector>

#include "bindings.h"
#include "density/density.h"
#include "likelihood/exact.h"
#include "samplers/latent.h"
#include "likelihood/precessing_cpu.h"
#include "samplers/stage.h"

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

// ------------------------------------------------------------------------------------------------ the densities
// A density of the samplers on the CPU is an object with a State (the memory of one thread) and the density of a point
// of the cube with a state, so that the density and the stages below serve every likelihood.

// The binned likelihood of the aligned-spin waveforms (aligned.h)
struct AlignedDensity {
    const Chart& chart;
    CpuTables fast;
    struct State {
        ThreadState s;
        explicit State(const AlignedDensity& a) : s(a.fast.t, a.fast) {}
    };
    AlignedDensity(const Chart& c, const Tables& t) : chart(c), fast(t) {}
    float operator()(State& st, const float* u) const {
        return log_density_fast(chart, fast.t, u, st.s.ws, st.s.scratch);
    }
};

// The likelihood of IMRPhenomXPHM (precessing.h), in the form for the CPU (precessing_cpu.h)
struct PrecessingDensity {
    const Chart& chart;
    PrecessingTables t;
    std::vector<float> phasors;
    std::vector<double> powers;
    PrecessingCpuTables cpu;
    struct State {
        std::vector<float> floats;
        std::vector<double> doubles;
        PrecessingWorkspace ws;
        PrecessingCpuScratch scratch;
        explicit State(const PrecessingDensity& p)
            : floats(precessing_floats(p.t)), doubles(precessing_doubles(p.t, xphm::MAX_CAPACITY)), scratch(p.t) {
            ws = precessing_workspace(p.t, floats.data(), doubles.data(), xphm::MAX_CAPACITY);
        }
    };
    PrecessingDensity(const Chart& c, const PrecessingTables& tables)
        : chart(c), t(tables), phasors(8 * t.n_phase), powers(xphm::EDGE_POWERS * t.n_edges), cpu(tables) {
        precessing_phasors(t.n_phase, phasors.data());
        precessing_powers(t, powers.data());
        t.phasors = phasors.data();
        t.powers = powers.data();
    }
    float operator()(State& st, const float* u) const {
        return precessing_log_density_cpu(chart, t, cpu, u, st.ws, st.scratch);
    }
};

// The density of n points of the cube (n, d)
template <class Density>
static void densities(const Density& density, const float* u, int n, int d, float* out) {
#pragma omp parallel
    {
        typename Density::State state(density);
#pragma omp for schedule(dynamic, 16)
        for (int j = 0; j < n; j++) out[j] = density(state, u + (size_t)d * j);
    }
}

// One stage of nested sampling with differential-evolution moves (de.h, stage.h): the walkers of an iteration are
// spread over threads
template <class Density>
static int de_stage_run(const Density& density, int N, int d, int K, int n_steps, int max_iter, float dlogz,
                        uint64_t seed, double log_x0, const float* u0, const float* l0, float* dead_u, float* dead_l,
                        float* live_u, float* live_l) {
    auto evolve = [&](const Iteration& it, float* u, float* l) {
#pragma omp parallel
        {
            typename Density::State state(density);
#pragma omp for schedule(dynamic, 4)
            for (int w = 0; w < K; w++) {
                float x[MAX_DIMENSIONS], proposal[MAX_DIMENSIONS];
                std::memcpy(x, &it.starts[(size_t)it.start[w] * d], sizeof(float) * d);
                float lx = it.start_l[it.start[w]];
                Random r(stream_key(seed, (uint64_t)it.index + 1, (uint64_t)w));
                for (int s = 0; s < n_steps; s++) {
                    DEMove m = draw_move(r, it.n_pairs, d);
                    if (!propose(m, x, it.donors, d, proposal)) continue;
                    float lp = density(state, proposal);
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
    return de_stage(N, d, K, max_iter, dlogz, seed, log_x0, u0, l0, dead_u, dead_l, live_u, live_l, evolve);
}

// One stage of the sampler of gwsl.latent (latent.h): the candidates of the walkers are spread over threads
template <class Density>
static int latent_stage_run(const Density& density, const LatentSettings& s, const Chart& c,
                            const std::vector<double>& planes, int d, uint64_t seed, double log_x0, const float* u0,
                            const float* l0, float* dead_u, float* dead_l, float* live_u, float* live_l) {
    const int threads = omp_get_max_threads();
    std::vector<typename Density::State*> states(threads);
    for (int i = 0; i < threads; i++) states[i] = new typename Density::State(density);
    auto evaluate = [&](const float* points, int K, int S, char* valid, float* out, int n, float lstar, bool lazy) {
#pragma omp parallel for schedule(dynamic, 4)
        for (int k = 0; k < K; k++) {
            typename Density::State& st = *states[omp_get_thread_num()];
            bool done = false;
            for (int j = 0; j < S; j++) {
                const size_t i = (size_t)k * S + j;
                if (j >= n || done || !valid[i]) {
                    out[i] = -INFINITY;
                    valid[i] = valid[i] && !done && j < n;
                    continue;
                }
                out[i] = density(st, points + i * d);
                if (lazy && out[i] > lstar) done = true;
            }
        }
    };
    CpuMover<decltype(evaluate)> mover(s, c, planes, d, seed, evaluate);
    const int it = latent_stage(s, (int)planes.size() / 4, d, seed, log_x0, u0, l0, dead_u, dead_l, live_u, live_l, mover);
    for (auto* p : states) delete p;
    return it;
}

static uint64_t seed_of(const ffi::Buffer<ffi::U32>& words) {
    return ((uint64_t)words.typed_data()[0] << 32) | words.typed_data()[1];
}

// ------------------------------------------------------------------------------------- the aligned-spin handlers
// The density ln(L pi V) of points of the unit cube (density.h)
static ffi::Error density_cpu(Floats points, Floats chart, Floats edges, Floats widths, Floats bins, Floats detectors,
                              Floats basis, Floats variances, Floats qnm_ringdown, Floats qnm_damping, Floats scalars,
                              float shift_max, float calibration_shift_max, int32_t waveform,
                              ffi::ResultBuffer<ffi::F32> log_density_out) {
    const float* v = scalars.typed_data();          // 1 / the scale of the fiducial, f_ref, df and gmst
    const float inv_scale = v[0], f_ref = v[1], df = v[2], gmst = v[3];
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    if (chart.element_count() != CHART_SIZE) return ffi::Error::InvalidArgument("the chart has the wrong size");
    Chart c = chart_from(chart.typed_data());
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (d != c.n_dimensions) return ffi::Error::InvalidArgument("the points do not have the chart's dimensions");
    densities(AlignedDensity(c, t), points.typed_data(), n, d, log_density_out->typed_data());
    return ffi::Error::Success();
}

static ffi::Error de_stage_cpu(Floats u0, Floats l0, Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart,
                               Floats edges, Floats widths, Floats bins, Floats detectors, Floats basis,
                               Floats variances, Floats qnm_ringdown, Floats qnm_damping, Floats scalars,
                               float shift_max, float calibration_shift_max, int32_t waveform, int32_t n_delete,
                               int32_t n_steps, int32_t max_iter, float dlogz, ffi::ResultBuffer<ffi::S32> iterations,
                               ffi::ResultBuffer<ffi::F32> live_u, ffi::ResultBuffer<ffi::F32> live_l,
                               ffi::ResultBuffer<ffi::F32> dead_u, ffi::ResultBuffer<ffi::F32> dead_l) {
    const float* v = scalars.typed_data();          // 1 / the scale of the fiducial, f_ref, df and gmst
    const float inv_scale = v[0], f_ref = v[1], df = v[2], gmst = v[3];
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    Chart c = chart_from(chart.typed_data());
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1], K = n_delete;
    if (d != c.n_dimensions || (N - K) / 2 < 2) return ffi::Error::InvalidArgument("bad sizes");
    iterations->typed_data()[0] = de_stage_run(AlignedDensity(c, t), N, d, K, n_steps, max_iter, dlogz,
                                               seed_of(seed_words), log_x0.typed_data()[0], u0.typed_data(),
                                               l0.typed_data(), dead_u->typed_data(), dead_l->typed_data(),
                                               live_u->typed_data(), live_l->typed_data());
    return ffi::Error::Success();
}

static LatentSettings latent_settings(int N, int32_t n_delete, int32_t n_candidates, int32_t n_modes, int32_t n_blocks,
                                      int32_t max_iter, int32_t mode_mask, int32_t adapt, float width, float rscale,
                                      float dlogz, float initial_blocks, float min_blocks, float target, float smooth,
                                      float factor, std::string_view head, std::string_view block) {
    return LatentSettings{N, n_delete, n_candidates, n_modes, max_iter, std::string(head), std::string(block),
                          n_blocks, width, rscale, dlogz, (uint32_t)mode_mask, adapt != 0, initial_blocks, min_blocks,
                          target, smooth, factor};
}

// One stage of the sampler of gwsl.latent (latent.h)
static ffi::Error latent_stage_cpu(Floats u0, Floats l0, Floats log_x0, ffi::Buffer<ffi::U32> seed_words, Floats chart,
                                   Floats mirrors, Floats edges, Floats widths, Floats bins, Floats detectors,
                                   Floats basis, Floats variances, Floats qnm_ringdown, Floats qnm_damping,
                                   Floats scalars, float shift_max, float calibration_shift_max, int32_t waveform,
                                   int32_t n_delete, int32_t n_candidates, int32_t n_modes, int32_t n_blocks,
                                   int32_t max_iter, int32_t mode_mask, int32_t adapt, float width, float rscale,
                                   float dlogz, float initial_blocks, float min_blocks, float target, float smooth,
                                   float factor, std::string_view head, std::string_view block,
                                   ffi::ResultBuffer<ffi::S32> iterations, ffi::ResultBuffer<ffi::F32> live_u,
                                   ffi::ResultBuffer<ffi::F32> live_l, ffi::ResultBuffer<ffi::F32> dead_u,
                                   ffi::ResultBuffer<ffi::F32> dead_l) {
    const float* v = scalars.typed_data();          // 1 / the scale of the fiducial, f_ref, df and gmst
    const float inv_scale = v[0], f_ref = v[1], df = v[2], gmst = v[3];
    Tables t = tables(edges, widths, bins, detectors, basis, variances, qnm_ringdown, qnm_damping, f_ref, df, gmst,
                      inv_scale, shift_max, calibration_shift_max, waveform);
    Chart c = chart_from(chart.typed_data());
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1];
    if (d != c.n_dimensions) return ffi::Error::InvalidArgument("bad sizes");
    const LatentSettings s = latent_settings(N, n_delete, n_candidates, n_modes, n_blocks, max_iter, mode_mask, adapt,
                                             width, rscale, dlogz, initial_blocks, min_blocks, target, smooth, factor,
                                             head, block);
    std::vector<double> planes(mirrors.typed_data(), mirrors.typed_data() + mirrors.element_count());
    iterations->typed_data()[0] = latent_stage_run(AlignedDensity(c, t), s, c, planes, d, seed_of(seed_words),
                                                   log_x0.typed_data()[0], u0.typed_data(), l0.typed_data(),
                                                   dead_u->typed_data(), dead_l->typed_data(), live_u->typed_data(),
                                                   live_l->typed_data());
    return ffi::Error::Success();
}

// ---------------------------------------------------------------------------------------- the precessing handlers
#define GWSL_PRECESSING_ARGUMENTS                                                                                    \
    Words doubles, Floats floats, Floats qnm_ringdown, Floats qnm_damping, int32_t n_detectors, int32_t n_edges,  \
        int32_t n_nodes, int32_t n_phase, int32_t waveform, double f_ref, double gmst, double f_min, double delta_f, \
        double f_top, double tol, int32_t spintaylor_end, float df, float prune, float calibration_shift_max,   \
        float shift_max
#define GWSL_PRECESSING_TABLES                                                                                       \
    precessing_tables(doubles, floats, qnm_ringdown, qnm_damping, n_detectors, n_edges, n_nodes, n_phase, waveform,  \
                      f_ref, gmst, f_min, delta_f, f_top, tol, spintaylor_end, df, prune, calibration_shift_max,   \
                      shift_max)

// The precessing likelihood of a batch of physical points (n, N_PRECESSING_PARAMETERS) with the linear-free shift of
// each, called from the loop of a JAX sampler
static ffi::Error precessing_likelihood_cpu(Doubles params, GWSL_PRECESSING_ARGUMENTS,
                                            ffi::ResultBuffer<ffi::F32> log_likelihood, ffi::ResultBuffer<ffi::F32> shift) {
    const PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    if (params.dimensions().size() != 2 || params.dimensions()[1] != N_PRECESSING_PARAMETERS)
        return ffi::Error::InvalidArgument("the parameters must be of shape (n, 14)");
    const int n = (int)params.dimensions()[0];
    const double* x = params.typed_data();
    float* out = log_likelihood->typed_data();
    float* out_shift = shift->typed_data();
    const Chart none{};
    const PrecessingDensity density(none, t);
#pragma omp parallel
    {
        PrecessingDensity::State state(density);
#pragma omp for schedule(dynamic, 16)
        for (int j = 0; j < n; j++) {
            PrecessingPoint p;
            out_shift[j] = precessing_physical_point(density.t, x + (size_t)N_PRECESSING_PARAMETERS * j, &p);
            out[j] = precessing_log_likelihood_cpu(density.t, density.cpu, p, state.ws, state.scratch);
        }
    }
    return ffi::Error::Success();
}

static ffi::Error precessing_density_cpu(Floats points, Floats chart, GWSL_PRECESSING_ARGUMENTS,
                                         ffi::ResultBuffer<ffi::F32> log_density_out) {
    const PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    if (chart.element_count() != CHART_SIZE) return ffi::Error::InvalidArgument("the chart has the wrong size");
    Chart c = chart_from(chart.typed_data());
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (d != c.n_dimensions || !c.precessing) return ffi::Error::InvalidArgument("the points do not fit the chart");
    densities(PrecessingDensity(c, t), points.typed_data(), n, d, log_density_out->typed_data());
    return ffi::Error::Success();
}

static ffi::Error precessing_de_stage_cpu(Floats u0, Floats l0, Floats log_x0, ffi::Buffer<ffi::U32> seed_words,
                                          Floats chart, GWSL_PRECESSING_ARGUMENTS, int32_t n_delete, int32_t n_steps,
                                          int32_t max_iter, float dlogz, ffi::ResultBuffer<ffi::S32> iterations,
                                          ffi::ResultBuffer<ffi::F32> live_u, ffi::ResultBuffer<ffi::F32> live_l,
                                          ffi::ResultBuffer<ffi::F32> dead_u, ffi::ResultBuffer<ffi::F32> dead_l) {
    const PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    Chart c = chart_from(chart.typed_data());
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1], K = n_delete;
    if (d != c.n_dimensions || (N - K) / 2 < 2) return ffi::Error::InvalidArgument("bad sizes");
    iterations->typed_data()[0] = de_stage_run(PrecessingDensity(c, t), N, d, K, n_steps, max_iter, dlogz,
                                               seed_of(seed_words), log_x0.typed_data()[0], u0.typed_data(),
                                               l0.typed_data(), dead_u->typed_data(), dead_l->typed_data(),
                                               live_u->typed_data(), live_l->typed_data());
    return ffi::Error::Success();
}

static ffi::Error precessing_latent_stage_cpu(Floats u0, Floats l0, Floats log_x0, ffi::Buffer<ffi::U32> seed_words,
                                              Floats chart, Floats mirrors, GWSL_PRECESSING_ARGUMENTS, int32_t n_delete,
                                              int32_t n_candidates, int32_t n_modes, int32_t n_blocks, int32_t max_iter,
                                              int32_t mode_mask, int32_t adapt, float width, float rscale, float dlogz,
                                              float initial_blocks, float min_blocks, float target, float smooth,
                                              float factor, std::string_view head, std::string_view block,
                                              ffi::ResultBuffer<ffi::S32> iterations, ffi::ResultBuffer<ffi::F32> live_u,
                                              ffi::ResultBuffer<ffi::F32> live_l, ffi::ResultBuffer<ffi::F32> dead_u,
                                              ffi::ResultBuffer<ffi::F32> dead_l) {
    const PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    Chart c = chart_from(chart.typed_data());
    const int N = (int)u0.dimensions()[0], d = (int)u0.dimensions()[1];
    if (d != c.n_dimensions) return ffi::Error::InvalidArgument("bad sizes");
    const LatentSettings s = latent_settings(N, n_delete, n_candidates, n_modes, n_blocks, max_iter, mode_mask, adapt,
                                             width, rscale, dlogz, initial_blocks, min_blocks, target, smooth, factor,
                                             head, block);
    std::vector<double> planes(mirrors.typed_data(), mirrors.typed_data() + mirrors.element_count());
    iterations->typed_data()[0] = latent_stage_run(PrecessingDensity(c, t), s, c, planes, d, seed_of(seed_words),
                                                   log_x0.typed_data()[0], u0.typed_data(), l0.typed_data(),
                                                   dead_u->typed_data(), dead_l->typed_data(), live_u->typed_data(),
                                                   live_l->typed_data());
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
                                  .Arg<gwsl::Floats>()  // (4,): 1 / the scale of the fiducial, f_ref, df, gmst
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
                                  .Arg<gwsl::Floats>()  // (4,): 1 / the scale of the fiducial, f_ref, df, gmst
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
                                  .Arg<gwsl::Floats>()  // (4,): 1 / the scale of the fiducial, f_ref, df, gmst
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
                                         const float* f_damping, int n_qnm, int waveform, int n, int n_parameters,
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
    t.waveform = waveform;
    t.calibration_shift_max = shift_max;
    gwsl::finish_exact_tables(t, variances);
    gwsl::exact_log_likelihoods(t, n, n_parameters, candidates, out);
    return 0;
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_precessing_likelihood_cpu, gwsl::precessing_likelihood_cpu,
                              GWSL_BIND_PRECESSING(xla::ffi::Ffi::Bind().Arg<gwsl::Doubles>())   // params
                                  .Ret<gwsl::Floats>()                                         // log_likelihood
                                  .Ret<gwsl::Floats>());                                       // shift

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_precessing_density_cpu, gwsl::precessing_density_cpu,
                              GWSL_BIND_PRECESSING(xla::ffi::Ffi::Bind()
                                                       .Arg<gwsl::Floats>()     // points
                                                       .Arg<gwsl::Floats>())    // chart
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_precessing_de_stage_cpu, gwsl::precessing_de_stage_cpu,
                              GWSL_BIND_PRECESSING(xla::ffi::Ffi::Bind()
                                                       .Arg<gwsl::Floats>()                       // u0
                                                       .Arg<gwsl::Floats>()                       // l0
                                                       .Arg<gwsl::Floats>()                       // log_x0
                                                       .Arg<xla::ffi::Buffer<xla::ffi::U32>>()    // the seed
                                                       .Arg<gwsl::Floats>())                      // chart
                                  .Attr<int32_t>("n_delete")
                                  .Attr<int32_t>("n_steps")
                                  .Attr<int32_t>("max_iter")
                                  .Attr<float>("dlogz")
                                  .Ret<xla::ffi::Buffer<xla::ffi::S32>>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>()
                                  .Ret<gwsl::Floats>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_precessing_latent_stage_cpu, gwsl::precessing_latent_stage_cpu,
                              GWSL_BIND_PRECESSING(xla::ffi::Ffi::Bind()
                                                       .Arg<gwsl::Floats>()                       // u0
                                                       .Arg<gwsl::Floats>()                       // l0
                                                       .Arg<gwsl::Floats>()                       // log_x0
                                                       .Arg<xla::ffi::Buffer<xla::ffi::U32>>()    // the seed
                                                       .Arg<gwsl::Floats>()                       // chart
                                                       .Arg<gwsl::Floats>())                      // mirrors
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

// The modes of IMRPhenomXPHM with the SpinTaylor angles (and LAL's MSA fallback) at any frequencies, for the summary
// data of the fiducial and the exact likelihood of the refits, called from Python with ctypes. params: (n, 10) m_1,
// m_2 [solar masses], chi_1, chi_2 (LAL's frame), d_L [Mpc], iota; settings: f_min, delta_f, f_top, tol and lal_end
// (1 for LAL's end of the inspiral angles, see SpinTaylorSettings). out: (n, 3, 5, n_f, 2) h, the twist of h_+ and that
// of h_x, as pairs; ok: (n,) whether the source has a waveform. A solve that fills its slots is done again with slots of
// twice the size, up to MAX_CAPACITY nodes a side (the nodes do not depend on the capacity).
extern "C" int gwsl_xphm_st_pieces(int n, const double* params, int n_f, const double* f, double f_ref,
                                   const double* settings, double* out, int* ok) {
    using namespace gwsl::xphm;
    const SpinTaylorSettings s = {settings[0], settings[1], settings[2], settings[3], settings[4] == 1.0};
#pragma omp parallel
    {
        std::vector<double> memory;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; ++i) {
            const double* p = params + 10 * i;
            XPHMST w;
            int status, capacity = 256;
            for (;;) {
                memory.assign((size_t)2 * capacity * (1 + NODE + NODE_T), 0.0);
                double* m = memory.data();
                const NodeSlots slots = {{m, m + capacity},
                                         {m + 2 * capacity, m + (2 + NODE) * capacity},
                                         {m + (2 + 2 * NODE) * capacity, m + (2 + 2 * NODE + NODE_T) * capacity},
                                         capacity};
                status = xphm_st_setup(p[0], p[1], p + 2, p + 5, p[8], p[9], 0.0, f_ref, s, slots, &w);
                if (status != FULL) break;
                capacity *= 2;
            }
            ok[i] = status == VALID;
            double* o = out + (size_t)i * 3 * N_MODES * n_f * 2;
            for (int j = 0; j < n_f; ++j) {
                Complex pieces[3][N_MODES];
                if (status == VALID) {
                    xphm_st_pieces<double>(w, f[j], pieces[0], pieces[1], pieces[2]);
                } else {
                    for (int a = 0; a < 3; ++a)
                        for (int k = 0; k < N_MODES; ++k) pieces[a][k] = {0.0, 0.0};
                }
                for (int a = 0; a < 3; ++a)
                    for (int k = 0; k < N_MODES; ++k) {
                        double* z = o + ((size_t)(a * N_MODES + k) * n_f + j) * 2;
                        z[0] = pieces[a][k].re;
                        z[1] = pieces[a][k].im;
                    }
            }
        }
    }
    return 0;
}

// The exact likelihood of the refits of IMRPhenomXPHM (exact.h), called from Python with ctypes. candidates: (n,
// XP_COUNT) m_1, m_2, chi_1, chi_2 (LAL's frame), iota, d_L, ra, dec, psi, t_c; settings: f_min, delta_f, f_top, tol and
// lal_end of the SpinTaylor angles
extern "C" int gwsl_exact_precessing_log_likelihood(int n_frequencies, int n_detectors, int n_nodes, const double* f,
                                                    const double* data, const double* weight, const double* basis,
                                                    const double* detectors, const double* variances, double df,
                                                    double f_ref, double t_trigger, double gmst, double shift_max,
                                                    int spintaylor, const double* settings, int n_phase, double prune,
                                                    int n, const double* candidates, double* out) {
    if (n_nodes != gwsl::EXACT_NODES || n_detectors > gwsl::MAX_DETECTORS || n_phase < 1) return 1;
    gwsl::ExactTables t = {};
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
    t.calibration_shift_max = shift_max;
    gwsl::finish_exact_tables(t, variances);
    const gwsl::xphm::SpinTaylorSettings st = {settings[0], settings[1], settings[2], settings[3], settings[4] == 1.0};
    const gwsl::ExactPrecessing x = {spintaylor, st, n_phase, prune};
    gwsl::exact_precessing_log_likelihoods(t, x, n, candidates, out);
    return 0;
}
