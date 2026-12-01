// The DE stage on the GPU: the walkers of a group take their moves in the rounds of the staged density
// (aligned_gpu.cuh, whose comment describes them), and the iterations run on the device as one CUDA graph.
#pragma once

#include <cuda_runtime.h>

#include "likelihood/aligned_gpu.cuh"
#include "samplers/stage.h"

namespace gwsl {

// ------------------------------------------------------------------------------------------------- the moves
// The state of a stage whose iterations run on the device (iteration_loop below)
struct StageState {
    int iteration;                     // the iterations done
    float lstar;                       // the likelihood constraint of the next
    double log_z, log_x;
};

// What the walkers of an iteration start from (stage.h's Iteration on the device), and where they end; with state, the
// iteration (state's count less one) and the constraint are read from it
struct WalkerArgs {
    int K, d, n_steps, n_pairs, iteration;
    float lstar;
    uint64_t seed;
    const StageState* state;
    const float* starts;
    const float* start_l;
    const float* donors;
    const int* start;
    float* out_u;
    float* out_l;
};

// The service warp: thread (w, k) draws move made + k of walker w, for the moves up to QUEUE ahead of those taken
template <class G>
__device__ __forceinline__ void draw_moves(G& g, const WalkerArgs& a, const Random& stream, int& made, int done,
                                           bool on, int w, int k) {
    const int per = 32 / G::WALKERS;
    const int n = on ? min(per, min(a.n_steps, done + QUEUE) - made) : 0;
    if (k < n) {
        Random r = stream;
        r.counter = (uint32_t)((made + k) * move_draws(a.d));
        const DEMove m = draw_move(r, a.n_pairs, a.d);
        g.queue[w][(made + k) % QUEUE] = drawn_move(m, a.donors, a.d);
    }
    if (n > 0) made += n;
}

// The candidates of walker w for the next round, from the moves that are drawn: slot 0, its next move inside the cube;
// with three candidates, slot 1, the inside move after it from the same point, and slot 2, that from slot 0's point.
// The moves outside the cube before slot 0 are taken here when no inside move is ready.
template <class G>
__device__ __forceinline__ void propose_candidates(G& g, int n_steps, int d, bool live, int w) {
    constexpr int C = G::SLOTS / G::WALKERS;
    const int s0 = g.done[w], ready = g.ready[w], b = w * C;
    for (int k = 0; k < C; k++) g.has[b + k] = 0;
    int s = s0;
    bool found = false;
    while (live && s < n_steps && s < ready) {
        if (propose(g.queue[w][s % QUEUE], g.x[w], d, g.candidate[b])) {
            found = true;
            break;
        }
        s++;
    }
    if (!found) {
        g.done[w] = s;
        g.finished[w] = !live || s >= n_steps;
        return;
    }
    g.move_of[b] = s;
    g.has[b] = 1;
    if (C == 3) {
        for (int k = 1; k < 3; k++) {          // from the point before (k = 1) and from slot 0's point (k = 2)
            const float* from = k == 1 ? g.x[w] : g.candidate[b];
            int s2 = s + 1;
            bool inside = false;
            while (s2 < n_steps && s2 < ready) {
                if (propose(g.queue[w][s2 % QUEUE], from, d, g.candidate[b + k])) {
                    inside = true;
                    break;
                }
                s2++;
            }
            g.move_of[b + k] = s2;
            g.has[b + k] = inside;
        }
    }
}

// The moves of walker w that its candidates decide, in the order of its chain
template <class G>
__device__ __forceinline__ void accept_moves(G& g, float lstar, int d, int w) {
    constexpr int C = G::SLOTS / G::WALKERS;
    const int b = w * C;
    if (!g.has[b]) return;
    const bool first = g.out[b] > lstar;
    int take = first ? b : -1, done = g.move_of[b] + 1;
    if (C == 3) {
        const int n = first ? b + 2 : b + 1;   // the second move, from the point that the first leaves
        if (g.has[n]) {
            if (g.out[n] > lstar) take = n;
            done = g.move_of[n] + 1;
        } else {
            done = g.move_of[n];
        }
    }
    if (take >= 0) {
        for (int i = 0; i < d; i++) g.x[w][i] = g.candidate[take][i];
        g.lx[w] = g.out[take];
    }
    g.done[w] = done;
}

template <class G>
__device__ __forceinline__ bool any_walking(const G& g) {
    int any = 0;
    for (int w = 0; w < G::WALKERS; w++) any |= !g.finished[w];
    return any != 0;
}

// ------------------------------------------------------------------------------------------------- the kernels
template <int NW, int CANDIDATES, int EDGE_WARPS = NW * CANDIDATES, bool WINDOW_FORM = false, int EPL = 0>
__global__ void __launch_bounds__(32 * (EDGE_WARPS + 1))
    staged_walkers(Chart c, Tables t, StageTables global_tables, WalkerArgs a) {
    using G = Group<NW, CANDIDATES, EDGE_WARPS>;
    extern __shared__ float4 shared_memory[];
    G& g = *reinterpret_cast<G*>(shared_memory);
    float* scratch = reinterpret_cast<float*>(shared_memory + (sizeof(G) + 15) / 16);
    const StageTables& s = global_tables;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const SolveLayout l = solve_layout<CANDIDATES>(s, t, G::SLOTS);
    // the thread of each walker in the solve stage, and the threads of the service warp
    const int per_walker = CANDIDATES * l.per_slot;
    const int solve_walker = warp * l.walkers_per_warp + lane / per_walker;
    const bool walker_thread = warp < l.warps && lane % per_walker == 0 && lane / per_walker < l.walkers_per_warp
                               && solve_walker < NW;
    const bool service = warp == G::EDGES && lane < NW * (32 / NW);
    const int w = service ? lane % NW : min(solve_walker, NW - 1), k = lane / NW;
    const int global = blockIdx.x * NW + w;
    const bool live = global < a.K;
    const int iteration = a.state ? a.state->iteration - 1 : a.iteration;   // the bookkeeping has counted it
    const float lstar = a.state ? a.state->lstar : a.lstar;
    const Random stream(stream_key(a.seed, (uint64_t)iteration + 1, (uint64_t)min(global, a.K - 1)));
    int made = 0;                                       // service thread: the moves of its walker drawn
#ifdef GWSL_PROFILE
    long long mark_ = clock64();
#endif
    if (walker_thread) {
        const int from = live ? a.start[global] : 0;
        for (int i = 0; i < a.d; i++) g.x[w][i] = a.starts[(size_t)from * a.d + i];
        g.lx[w] = a.start_l[from];
        g.done[w] = 0;
        g.ready[w] = 0;
        g.finished[w] = !live;
        for (int i = 0; i < CANDIDATES; i++) g.has[w * CANDIDATES + i] = 0;
    }
    __syncthreads();
    if (service) {
        for (int pass = 0; pass < 2; pass++) draw_moves(g, a, stream, made, 0, live, w, k);
        if (k == 0) g.ready[w] = made;
    }
    __syncthreads();
    if (walker_thread) propose_candidates(g, a.n_steps, a.d, live, w);
    __syncthreads();
    // every round takes a move of each walker that is not done, or draws moves for it: a bound on the rounds that
    // cannot be reached is a guard against a fault
    for (int round = 0; any_walking(g) && round < 4 * a.n_steps + 64; round++) {
        int done = 0;
        bool on = false;
        if (service) {
            done = g.done[w];
            on = !g.finished[w];
        }
        scalar_stage(c, t, g, warp, lane);
        __syncthreads();
        STAGE_MARK(0)
        for (int slot = warp; warp < G::EDGES && slot < G::SLOTS; slot += G::EDGES)
            edge_stage<WINDOW_FORM, EPL>(c, t, s, g, scratch + warp * (slot_scratch_bytes(s) / 4), slot, lane);
        if (service) {
            for (int pass = 0; pass < (32 / NW < 4 ? 2 : 1); pass++) draw_moves(g, a, stream, made, done, on, w, k);
            if (k == 0) g.ready[w] = made;
        }
        __syncthreads();
        STAGE_MARK(1)
        if (warp < l.warps) {
            solve_stage(c, t, s, g, l, warp, lane);
            PART_START
            if (walker_thread) {
                accept_moves(g, lstar, a.d, w);
                propose_candidates(g, a.n_steps, a.d, live, w);
            }
            PART_MARK(10)
        }
        __syncthreads();
        STAGE_MARK(2)
#ifdef GWSL_PROFILE
        if (blockIdx.x == 0 && threadIdx.x == 0) stage_cycles[3]++;
#endif
    }
    if (walker_thread && live) {
        for (int i = 0; i < a.d; i++) a.out_u[(size_t)global * a.d + i] = g.x[w][i];
        a.out_l[global] = g.lx[w];
    }
}

// ------------------------------------------------------------------------------------- the iterations on the device
// stage.h's loop on the device: the live set sorted, the bookkeeping of an iteration (the stopping rule, the dead points,
// the evidence, the pairs of survivors and the starts of the walkers) and the walkers, as a CUDA graph whose while node
// runs the iterations until the stopping rule. The sort is stage.h's (ascending, ties in the order of the points, NaN
// as -inf); the evidence is the same sums in double precision, those over the points in a fixed tree order.
struct StageBuffers {
    int N, K, d, H, max_iter;
    double dlogz;
    uint64_t seed;
    float* u;                          // (N, d): the live set, the walkers' points first, then the survivors
    float* l;
    float* su;                         // the live set sorted
    float* sl;
    float* starts;                     // (H, d), as stage.h's Iteration
    float* start_l;
    float* donors;
    int* start;
    float* dead_u;                     // (max_iter K, d)
    float* dead_l;
    StageState* state;
};

constexpr int SORT_THREADS = 256, BOOK_THREADS = 1024;

// The rank of the points of block b (32 b .. 32 b + 31) among all, its threads splitting the comparisons in 8 parts
__global__ void __launch_bounds__(SORT_THREADS) sort_live(StageBuffers b) {
    extern __shared__ float keys[];
    __shared__ int rank[32];
    for (int i = threadIdx.x; i < b.N; i += blockDim.x) {
        const float v = b.l[i];
        keys[i] = v == v ? v : -INFINITY;
    }
    if (threadIdx.x < 32) rank[threadIdx.x] = 0;
    __syncthreads();
    const int e = threadIdx.x % 32, part = threadIdx.x / 32, i = blockIdx.x * 32 + e;
    const int parts = SORT_THREADS / 32, per = (b.N + parts - 1) / parts;
    if (i < b.N) {
        const float k = keys[i];
        int n = 0;
        for (int j = part * per; j < min(b.N, (part + 1) * per); j++) n += (keys[j] < k) | ((keys[j] == k) & (j < i));
        atomicAdd(&rank[e], n);
    }
    __syncthreads();
    if (part == 0 && i < b.N) {
        const int r = rank[e];
        for (int c = 0; c < b.d; c++) b.su[(size_t)r * b.d + c] = b.u[(size_t)i * b.d + c];
        b.sl[r] = keys[i];
    }
}

__device__ double block_total(double x, double* shared) {          // the same order on every call
    for (int o = 16; o > 0; o /= 2) x += __shfl_xor_sync(FULL_WARP, x, o);
    __syncthreads();
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = x;
    __syncthreads();
    double s = 0.0;
    for (int w = 0; w < (int)blockDim.x / 32; w++) s += shared[w];
    __syncthreads();
    return s;
}

__device__ double block_largest(double x, double* shared) {
    for (int o = 16; o > 0; o /= 2) x = fmax(x, __shfl_xor_sync(FULL_WARP, x, o));
    __syncthreads();
    if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = x;
    __syncthreads();
    double s = -INFINITY;
    for (int w = 0; w < (int)blockDim.x / 32; w++) s = fmax(s, shared[w]);
    __syncthreads();
    return s;
}

__device__ double add_log(double a, double b) {                    // stage.h's log_add_exp
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return fmax(a, b) + log1p(exp(-fabs(a - b)));
}

// The bookkeeping of an iteration (one block of BOOK_THREADS threads, K <= BOOK_THREADS), and the condition of the
// while node: whether the iterations go on
__global__ void __launch_bounds__(BOOK_THREADS) bookkeeping(StageBuffers b, cudaGraphConditionalHandle handle) {
    __shared__ double shared[BOOK_THREADS / 32];
    __shared__ double scan[BOOK_THREADS];
    const int tid = threadIdx.x, N = b.N, K = b.K, d = b.d;
    const StageState s = *b.state;
    // the stopping rule: the evidence of the live set against that of the dead points
    const double top = b.sl[N - 1];
    double part = 0.0;
    for (int i = tid; i < N; i += blockDim.x) part += exp((double)b.sl[i] - top);
    const double live = top + log(block_total(part, shared)) - log((double)N) + s.log_x;
    const bool go = s.iteration < b.max_iter && add_log(s.log_z, live) - s.log_z > b.dlogz;
    if (!go) {
        if (tid == 0) cudaGraphSetConditional(handle, 0u);
        return;
    }
    const int it = s.iteration;
    for (int i = tid; i < K * d; i += blockDim.x) b.dead_u[(size_t)it * K * d + i] = b.su[i];
    for (int j = tid; j < K; j += blockDim.x) b.dead_l[(size_t)it * K + j] = b.sl[j];
    // the dead points' terms: ln X before each, from the prefix sums of -1 / (N - j)
    const double dlx = tid < K ? -1.0 / (double)(N - tid) : 0.0;
    scan[tid] = dlx;
    __syncthreads();
    for (int o = 1; o < BOOK_THREADS; o *= 2) {                    // inclusive scan
        const double v = tid >= o ? scan[tid - o] : 0.0;
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }
    const double before = scan[tid] - dlx, total = scan[K - 1];
    const double term = tid < K ? (double)b.sl[tid] + s.log_x + before + log(-expm1(dlx)) : -INFINITY;
    const double top_term = block_largest(fmax(term, s.log_z), shared);
    double log_z = -INFINITY;
    if (top_term > -INFINITY) {
        const double sum = block_total(tid < K ? exp(term - top_term) : 0.0, shared) + exp(s.log_z - top_term);
        log_z = top_term + log(sum);
    }
    // the pairs of survivors: one side starts the walkers, the other gives the donors; the survivors stay
    const int side = (int)(split_mix(stream_key(b.seed, 0xB0B0ull, (uint64_t)it)) & 1u);
    for (int i = tid; i < 2 * b.H * d; i += blockDim.x) {
        const int row = i / d, c = i - row * d, h = row / 2, k = row % 2;
        const float x = b.su[(size_t)(K + row) * d + c];
        if (k == side) b.starts[(size_t)h * d + c] = x;
        else b.donors[(size_t)h * d + c] = x;
    }
    for (int h = tid; h < b.H; h += blockDim.x) b.start_l[h] = b.sl[K + 2 * h + side];
    for (int k = tid; k < K; k += blockDim.x)
        b.start[k] = (int)(split_mix(stream_key(b.seed, 0x57A27ull + (uint64_t)it, (uint64_t)k)) % (uint64_t)b.H);
    for (int i = tid; i < (N - K) * d; i += blockDim.x) b.u[(size_t)K * d + i] = b.su[(size_t)K * d + i];
    for (int i = tid; i < N - K; i += blockDim.x) b.l[K + i] = b.sl[K + i];
    if (tid == 0) {
        StageState next = {it + 1, b.sl[K - 1], log_z, s.log_x + total};
        *b.state = next;
        cudaGraphSetConditional(handle, 1u);
    }
}

__global__ void start_stage(StageState* state, const float* log_x0) {
    *state = StageState{0, 0.0f, -INFINITY, (double)*log_x0};
}

// Runs a stage on stream: the graph of its iterations, whose first node is the walkers' kernel (walkers: its launch, with
// pointers to arguments that the caller keeps). Returns false if the graph could not be made.
inline bool iteration_loop(cudaStream_t stream, const StageBuffers& b, const cudaKernelNodeParams& walkers) {
    cudaGraph_t graph = nullptr, body;
    cudaGraphExec_t exec = nullptr;
    cudaGraphConditionalHandle handle;
    bool ok = cudaGraphCreate(&graph, 0) == cudaSuccess
              && cudaGraphConditionalHandleCreate(&handle, graph, 0u, cudaGraphCondAssignDefault) == cudaSuccess;
    StageBuffers args = b;
    void* sort_args[] = {&args};
    void* book_args[] = {&args, &handle};
    cudaKernelNodeParams sort = {}, book = {};
    sort.func = (void*)sort_live;
    sort.gridDim = dim3((b.N + 31) / 32);
    sort.blockDim = dim3(SORT_THREADS);
    sort.sharedMemBytes = sizeof(float) * b.N;
    sort.kernelParams = sort_args;
    book.func = (void*)bookkeeping;
    book.gridDim = dim3(1);
    book.blockDim = dim3(BOOK_THREADS);
    book.kernelParams = book_args;
    cudaGraphNode_t first_sort, first_book, loop, walk, again_sort, again_book;
    ok = ok && cudaFuncSetAttribute(sort_live, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sort.sharedMemBytes)
                   == cudaSuccess;
    ok = ok && cudaGraphAddKernelNode(&first_sort, graph, nullptr, 0, &sort) == cudaSuccess;
    ok = ok && cudaGraphAddKernelNode(&first_book, graph, &first_sort, 1, &book) == cudaSuccess;
    cudaGraphNodeParams conditional = {};
    conditional.type = cudaGraphNodeTypeConditional;
    conditional.conditional.handle = handle;
    conditional.conditional.type = cudaGraphCondTypeWhile;
    conditional.conditional.size = 1;
#if CUDART_VERSION >= 13000
    ok = ok && cudaGraphAddNode(&loop, graph, &first_book, nullptr, 1, &conditional) == cudaSuccess;
#else
    ok = ok && cudaGraphAddNode(&loop, graph, &first_book, 1, &conditional) == cudaSuccess;
#endif
    if (ok) {
        body = conditional.conditional.phGraph_out[0];
        ok = cudaGraphAddKernelNode(&walk, body, nullptr, 0, &walkers) == cudaSuccess
             && cudaGraphAddKernelNode(&again_sort, body, &walk, 1, &sort) == cudaSuccess
             && cudaGraphAddKernelNode(&again_book, body, &again_sort, 1, &book) == cudaSuccess;
    }
    ok = ok && cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess && cudaGraphLaunch(exec, stream) == cudaSuccess;
    if (exec) cudaGraphExecDestroy(exec);                 // freed when the launch completes
    if (graph) cudaGraphDestroy(graph);
    return ok;
}

}  // namespace gwsl
