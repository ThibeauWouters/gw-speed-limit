// What the handlers of the GPU (aligned.cu, precessing.cu, samplers.cu) share: the density of a batch of rows, the
// tables of the aligned-spin likelihood on the device, and the arguments of the precessing handlers.
//
// Built with nvcc -O3 -arch=<the GPU's> -use_fast_math, from the CUDA toolkit of the runtime that JAX uses (12.9
// here); see CMakeLists.txt.
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <functional>
#include <vector>

#include "bindings.h"
#include "likelihood/aligned_gpu.cuh"

namespace gwsl {

// The density of a batch of rows whose number is on the device: (stream, rows, count, index, max_rows, out)
using BatchDensity = std::function<void(cudaStream_t, const float*, const int*, const int*, int, float*)>;

// The first n floats of an argument on the device, copied to the host (the values of a fiducial and of an event that
// change between the stages and events of a run are arguments rather than attributes, so that the call is compiled
// once)
static void host_floats(cudaStream_t stream, const Floats& x, float* out, int n) {
    cudaMemcpyAsync(out, x.typed_data(), sizeof(float) * n, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
}

// Memory from XLA's scratch (nullptr if there is none)
using Take = std::function<void*(size_t)>;

// The tables of the device: the values that finish_tables computes, from host copies, and the powers of f on the
// device (in memory from XLA's scratch); with stage, also the tables of the staged form (aligned_gpu.cuh), if they can
// be made (*staged)
static ffi::Error device_tables(cudaStream_t stream, ffi::ScratchAllocator& scratch, Tables& t,
                                StageTables* stage = nullptr, bool* staged = nullptr) {
    std::vector<float> edges(4 * t.n_edges), widths(t.n_bins), variances(2 * t.n_detectors * t.n_nodes);
    std::vector<float> bins, basis;
    cudaMemcpyAsync(edges.data(), t.edges, sizeof(float) * edges.size(), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(widths.data(), t.widths, sizeof(float) * widths.size(), cudaMemcpyDeviceToHost, stream);
    if (!variances.empty())
        cudaMemcpyAsync(variances.data(), t.variances, sizeof(float) * variances.size(), cudaMemcpyDeviceToHost, stream);
    if (stage) {
        bins.resize((size_t)7 * t.n_detectors * t.n_bins);
        basis.resize((size_t)t.n_detectors * t.n_bins * t.n_nodes);
        cudaMemcpyAsync(bins.data(), t.bins, sizeof(float) * bins.size(), cudaMemcpyDeviceToHost, stream);
        if (!basis.empty())
            cudaMemcpyAsync(basis.data(), t.basis, sizeof(float) * basis.size(), cudaMemcpyDeviceToHost, stream);
    }
    cudaStreamSynchronize(stream);
    Tables host = t;
    host.edges = edges.data();
    host.widths = widths.data();
    host.variances = variances.data();
    host.bins = bins.data();
    host.basis = basis.data();
    finish_tables(host);
    std::vector<float> powers((size_t)t.n_edges * N_POWERS);
    fill_powers(host, powers.data());
    StageTablesHost stage_host;
    const bool made = stage && stage_tables(host, stage_host);
    const size_t n_powers = (powers.size() + 3) / 4, n_stage = made ? stage_host.data.size() : 0;
    auto memory = scratch.Allocate(sizeof(float4) * (n_powers + n_stage), sizeof(float4));
    if (!memory.has_value()) return ffi::Error::Internal("could not allocate the tables");
    float4* base = static_cast<float4*>(*memory);
    cudaMemcpyAsync(base, powers.data(), sizeof(float) * powers.size(), cudaMemcpyHostToDevice, stream);
    if (made) {
        cudaMemcpyAsync(base + n_powers, stage_host.data.data(), sizeof(float4) * n_stage, cudaMemcpyHostToDevice, stream);
        stage_pointers(stage_host, base + n_powers);
        *stage = stage_host.t;
    }
    if (staged) *staged = made;
    host.edges = t.edges;
    host.widths = t.widths;
    host.variances = t.variances;
    host.bins = t.bins;
    host.basis = t.basis;
    host.powers = reinterpret_cast<float*>(base);
    t = host;
    return ffi::Error::Success();
}

#define GWSL_PRECESSING_ARGUMENTS                                                                                    \
    Words doubles, Floats floats, Floats qnm_ringdown, Floats qnm_damping, int32_t n_detectors, int32_t n_edges,  \
        int32_t n_nodes, int32_t n_phase, int32_t waveform, double f_ref, double gmst, double f_min, double delta_f, \
        double f_top, double tol, int32_t spintaylor_end, float df, float prune, float calibration_shift_max,   \
        float shift_max
#define GWSL_PRECESSING_TABLES                                                                                       \
    precessing_tables(doubles, floats, qnm_ringdown, qnm_damping, n_detectors, n_edges, n_nodes, n_phase, waveform,  \
                      f_ref, gmst, f_min, delta_f, f_top, tol, spintaylor_end, df, prune, calibration_shift_max,   \
                      shift_max)

// The density of the precessing likelihood for the rows of a latent stage (precessing.cu), with the memory of
// max_rows rows from take; *tally: the counts of the rows whose solve filled their slots (report_resolves)
BatchDensity precessing_stage_density(cudaStream_t stream, const Chart& c, const PrecessingTables& t, int d,
                                      int max_rows, const Take& take, unsigned long long** tally);

// How often a solve of the SpinTaylor angles filled the slots of a row, to the standard error
void report_resolves(cudaStream_t stream, const unsigned long long* tally);

}  // namespace gwsl
