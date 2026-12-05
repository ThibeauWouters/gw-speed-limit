// The density of IMRPhenomXPHM as an XLA custom call on the GPU, for a batch of points (precessing_gpu.cuh), the
// likelihood of a batch of physical points (the eighth rung) and the density of the rows of a latent stage
// (samplers.cu).
#include "gpu/common.cuh"
#include "likelihood/precessing_gpu.cuh"

namespace gwsl {

// The phasors of the phase grid and the powers of f of the edges on the device (in memory from take)
template <class Take>
static bool precessing_device_tables(cudaStream_t stream, PrecessingTables& t, Take take, AcctTables* at) {
    std::vector<double> f_edges(t.n_edges), powers((size_t)xphm::EDGE_POWERS * t.n_edges);
    std::vector<float> phasors((size_t)8 * t.n_phase);
    cudaMemcpyAsync(f_edges.data(), t.f_edges, sizeof(double) * t.n_edges, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int e = 0; e < t.n_edges; e++) xphm::edge_powers(f_edges[e], powers.data() + xphm::EDGE_POWERS * e);
    precessing_phasors(t.n_phase, phasors.data());
    std::vector<float> variances((size_t)2 * t.n_detectors * t.n_nodes), pre((size_t)2 * t.n_detectors * PRE);
    std::vector<double> weights((size_t)t.n_detectors * 5 * t.n_edges * 2);
    std::vector<float> weights32((size_t)t.n_detectors * t.n_edges * COPR_STRIDE * 2, 0.0f);
    cudaMemcpyAsync(weights.data(), t.weights, sizeof(double) * weights.size(), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int d = 0; d < t.n_detectors; d++)         // a record of the five modes and a pad for each (detector, edge)
        for (int k = 0; k < 5; k++)
            for (int e = 0; e < t.n_edges; e++)
                for (int c = 0; c < 2; c++)
                    weights32[(((size_t)d * t.n_edges + e) * COPR_STRIDE + k) * 2 + c] =
                        (float)weights[(((size_t)d * 5 + k) * t.n_edges + e) * 2 + c];
    if (t.n_nodes > 0) {
        cudaMemcpyAsync(variances.data(), t.variances, sizeof(float) * variances.size(), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        precessing_pre(t, variances.data(), pre.data());
    }
    double* p = static_cast<double*>(take(sizeof(double) * powers.size()));
    float* q = static_cast<float*>(take(sizeof(float) * phasors.size()));
    float* v = static_cast<float*>(take(sizeof(float) * pre.size()));
    float* w32 = static_cast<float*>(take(sizeof(float) * weights32.size()));
    if (!p || !q || !v || !w32) return false;
    cudaMemcpyAsync(w32, weights32.data(), sizeof(float) * weights32.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(p, powers.data(), sizeof(double) * powers.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(q, phasors.data(), sizeof(float) * phasors.size(), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(v, pre.data(), sizeof(float) * pre.size(), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);     // the host copies go out of scope
    t.powers = p;
    t.phasors = q;
    t.pre = v;
    t.weights32 = w32;
    // the constants of acct_kernel, where phi is the spline basis that its Chebyshev moments assume
    *at = AcctTables{};
    if (t.n_nodes > 1) {
        const size_t D = t.n_detectors, B = t.n_bins;
        std::vector<float> widths(B), a0(D * 5 * B * 2), a1(a0.size()), b0(D * 25 * B * 2), b1(b0.size()), b2(b0.size()),
            phi(D * B * N_PHI), range(D * t.n_nodes), k1((size_t)(t.n_nodes - 1) * N_PHI * t.n_nodes),
            kk((size_t)(t.n_nodes - 1) * N_PHI_PAIRS * (t.n_nodes * (t.n_nodes + 1) / 2));
        auto get = [&](std::vector<float>& h, const float* dev) {
            cudaMemcpyAsync(h.data(), dev, sizeof(float) * h.size(), cudaMemcpyDeviceToHost, stream);
        };
        get(widths, t.widths);
        get(a0, t.a0);
        get(a1, t.a1);
        get(b0, t.b0);
        get(b1, t.b1);
        get(b2, t.b2);
        get(phi, t.phi);
        get(range, t.range);
        get(k1, t.k1);
        get(kk, t.kk);
        cudaStreamSynchronize(stream);
        std::vector<float> constants;
        std::vector<int> order;
        int longest = 0;
        const double worst = acct_constants(t, widths.data(), a0.data(), a1.data(), b0.data(), b1.data(), b2.data(),
                                            phi.data(), range.data(), constants, order, &longest);
        if (worst < 1e-6) {
            std::vector<int2> k1_list, kq_list;
            std::vector<int> k1_n, kq_n;
            acct_lists(t, k1.data(), kk.data(), k1_list, k1_n, kq_list, kq_n);
            float4* c = static_cast<float4*>(take(sizeof(float) * constants.size()));
            int* o = static_cast<int*>(take(sizeof(int) * order.size()));
            int2* l1 = static_cast<int2*>(take(sizeof(int2) * k1_list.size()));
            int2* lq = static_cast<int2*>(take(sizeof(int2) * kq_list.size()));
            int* n1 = static_cast<int*>(take(sizeof(int) * k1_n.size()));
            int* nq = static_cast<int*>(take(sizeof(int) * kq_n.size()));
            if (!c || !o || !l1 || !lq || !n1 || !nq) return false;
            cudaMemcpyAsync(c, constants.data(), sizeof(float) * constants.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(o, order.data(), sizeof(int) * order.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(l1, k1_list.data(), sizeof(int2) * k1_list.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(lq, kq_list.data(), sizeof(int2) * kq_list.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(n1, k1_n.data(), sizeof(int) * k1_n.size(), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(nq, kq_n.data(), sizeof(int) * kq_n.size(), cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);
            *at = AcctTables{c, o, longest, l1, n1, lq, nq};
        } else {
            fprintf(stderr, "precessing: phi is not the spline basis of acct_kernel (difference %g)\n", worst);
        }
    }
    return true;
}

// The density of a batch of rows of the precessing likelihood (precessing_gpu.cuh), with the memory of max_rows rows
template <class Take>
static BatchDensity precessing_density_of(cudaStream_t stream, const Chart& c, PrecessingTables t, int d, int max_rows,
                                          Take take, PrecessingRows* rows_out = nullptr, const double* params = nullptr,
                                          float* shift = nullptr) {
    AcctTables at;
    if (!precessing_device_tables(stream, t, take, &at)) return {};
    void* base = take(precessing_rows_bytes(t, max_rows));
    if (!base) return {};
    const PrecessingRows r = precessing_rows(t, max_rows, base);
    cudaMemsetAsync(r.tally, 0, 2 * sizeof(unsigned long long), stream);
    if (rows_out) *rows_out = r;
    const size_t acc_bytes = sizeof(float) * ((size_t)t.n_bins * N_HARMONICS + (size_t)(t.n_nodes > 0 ? t.n_nodes - 1 : 0) * N_MOMENTS);
    if (cudaFuncSetAttribute(precessing_acc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)acc_bytes) != cudaSuccess)
        return {};
    if (cudaFuncSetAttribute(precessing_solve, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SOLVE_SHARED)
        != cudaSuccess)
        return {};
    int device = 0, sms = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    const int item_blocks = (sms > 0 ? sms : 60) * ITEM_GRID;
    // the modes beside the solve on a side stream
    static PrecessingStreams streams;
    if (!streams.make()) return {};
    const PrecessingStreams ps = streams;
    return [=](cudaStream_t s, const float* rows, const int* count, const int* index, int n, float* out) {
        precessing_batch_density(s, ps, c, t, r, rows, count, index, n, d, out, item_blocks, at, params, shift);
    };
}

BatchDensity precessing_stage_density(cudaStream_t stream, const Chart& c, const PrecessingTables& t, int d,
                                      int max_rows, const Take& take, unsigned long long** tally) {
    PrecessingRows r = {};
    BatchDensity density = precessing_density_of(stream, c, t, d, max_rows, take, &r);
    *tally = r.tally;
    return density;
}

void report_resolves(cudaStream_t stream, const unsigned long long* device_tally) {
    unsigned long long tally[2] = {0, 0};
    cudaMemcpyAsync(tally, device_tally, sizeof(tally), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    if (tally[0]) fprintf(stderr, "precessing stage: %llu rows filled %d nodes and were solved again; %llu of them "
                          "found no place in the pool\n", tally[0], PRECESSING_CAPACITY, tally[1]);
}

__global__ void identity_rows(int n, int* count, int* index) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j == 0) *count = n;
    if (j < n) index[j] = j;
}

static ffi::Error precessing_density_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Floats points,
                                          Floats chart, GWSL_PRECESSING_ARGUMENTS,
                                          ffi::ResultBuffer<ffi::F32> log_density_out) {
    PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    if (chart.element_count() != CHART_SIZE) return ffi::Error::InvalidArgument("the chart has the wrong size");
    std::vector<float> chart_host(CHART_SIZE);
    cudaMemcpyAsync(chart_host.data(), chart.typed_data(), sizeof(float) * CHART_SIZE, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const Chart c = chart_from(chart_host.data());
    const int n = (int)points.dimensions()[0], d = (int)points.dimensions()[1];
    if (d != c.n_dimensions || !c.precessing) return ffi::Error::InvalidArgument("the points do not fit the chart");
    if (n == 0) return ffi::Error::Success();
    auto take = [&](size_t bytes) -> void* {
        auto memory = scratch.Allocate(bytes, 16);
        return memory.has_value() ? *memory : nullptr;
    };
    int* rows = static_cast<int*>(take(sizeof(int) * (n + 1)));
    BatchDensity density = precessing_density_of(stream, c, t, d, n, take);
    if (!rows || !density) return ffi::Error::Internal("could not allocate the memory of the density");
    identity_rows<<<(n + 127) / 128, 128, 0, stream>>>(n, rows, rows + 1);
    density(stream, points.typed_data(), rows, rows + 1, n, log_density_out->typed_data());
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

// The precessing likelihood of a batch of physical points (n, N_PRECESSING_PARAMETERS) with the linear-free shift of
// each, called from the loop of a JAX sampler: the steps of the density after its front (precessing_front_physical),
// with the MSA angles
static ffi::Error precessing_likelihood_cuda(cudaStream_t stream, ffi::ScratchAllocator scratch, Doubles params,
                                             GWSL_PRECESSING_ARGUMENTS, ffi::ResultBuffer<ffi::F32> log_likelihood,
                                             ffi::ResultBuffer<ffi::F32> shift) {
    PrecessingTables t = GWSL_PRECESSING_TABLES;
    ffi::Error error = check(t, doubles, floats);
    if (error.failure()) return error;
    if (t.waveform != XPHM_MSA)
        return ffi::Error::InvalidArgument("the likelihood of physical points is built for the MSA angles only");
    if (params.dimensions().size() != 2 || params.dimensions()[1] != N_PRECESSING_PARAMETERS)
        return ffi::Error::InvalidArgument("the parameters must be of shape (n, 14)");
    const int n = (int)params.dimensions()[0];
    if (n == 0) return ffi::Error::Success();
    auto take = [&](size_t bytes) -> void* {
        auto memory = scratch.Allocate(bytes, 16);
        return memory.has_value() ? *memory : nullptr;
    };
    int* rows = static_cast<int*>(take(sizeof(int) * (n + 1)));
    BatchDensity density = precessing_density_of(stream, Chart{}, t, 0, n, take, nullptr, params.typed_data(),
                                                 shift->typed_data());
    if (!rows || !density) return ffi::Error::Internal("could not allocate the memory of the likelihood");
    identity_rows<<<(n + 127) / 128, 128, 0, stream>>>(n, rows, rows + 1);
    density(stream, nullptr, rows, rows + 1, n, log_likelihood->typed_data());
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
}

}  // namespace gwsl

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_precessing_likelihood_cuda, gwsl::precessing_likelihood_cuda,
                              GWSL_BIND_PRECESSING(xla::ffi::Ffi::Bind()
                                                       .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                                       .Ctx<xla::ffi::ScratchAllocator>()
                                                       .Arg<gwsl::Doubles>())   // params
                                  .Ret<gwsl::Floats>()                          // log_likelihood
                                  .Ret<gwsl::Floats>());                        // shift

XLA_FFI_DEFINE_HANDLER_SYMBOL(gwsl_precessing_density_cuda, gwsl::precessing_density_cuda,
                              GWSL_BIND_PRECESSING(xla::ffi::Ffi::Bind()
                                                       .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                                       .Ctx<xla::ffi::ScratchAllocator>()
                                                       .Arg<gwsl::Floats>()     // points
                                                       .Arg<gwsl::Floats>())    // chart
                                  .Ret<gwsl::Floats>());
