// SPDX-License-Identifier: MIT
#if !defined(__CUDACC__) && !defined(__CUDA__) && !defined(PTX_SIM)
#define PTX_SIM
#endif
#include <ptx_sim/cuda_bridge.cuh>
#include <cstdio>

using namespace ptx_sim;
constexpr unsigned M = 23, N = 13, K = 80; // K is a multiple of 16, with a half-tile tail.

// An eight-row wavefront visits all 32 banks once.
struct alignas(16) Stage {
    int8_t a[16][32], b[8][32];
    PTX_SIM_DEVICE static unsigned offset(unsigned r, unsigned h) {
        return 16 * (h ^ ((r >> 2) & 1));
    }
};

PTX_SIM_DEVICE void prefetch(Stage& s, const int8_t* a, const int8_t* b, unsigned tile) {
    unsigned l = threadIdx.x, r = l % 16, h = l / 16;
    unsigned m = 16 * blockIdx.y + r, k = 32 * tile + 16 * h;
    // A masked copy still needs a valid destination. Avoid out-of-range source arithmetic.
    bool valid = m < M && k < K;
    cp_async_cg_16(s.a[r] + Stage::offset(r, h), valid ? a + m * K + k : a, valid);
    if (r < 8) {
        unsigned n = 8 * blockIdx.x + r;
        valid = n < N && k < K;
        cp_async_cg_16(s.b[r] + Stage::offset(r, h), valid ? b + n * K + k : b, valid);
    }
    cp_async_commit_group();
}

// One warp per CTA. B is stored as N contiguous columns of K elements.
PTX_SIM_DEVICE void gemm(Stage* stages, const int8_t* a, const int8_t* b, uint32_t* out) {
    unsigned l = threadIdx.x;
    uint32_t d[4]{};
    prefetch(stages[0], a, b, 0);
    for (unsigned i = 0; i < (K + 31) / 32; ++i) {
        bool more = 32 * (i + 1) < K;
        if (more)
            prefetch(stages[(i + 1) % 2], a, b, i + 1);
        // Retire this tile while leaving the next group in flight.
        cp_async_wait_group(more ? 1 : 0);
        __syncthreads();
        Stage& s = stages[i % 2];
        uint32_t ar[4], br[2];
        ldmatrix_sync_m8n8_x4_b16(ar, s.a[l % 16] + Stage::offset(l % 16, l / 16));
        ldmatrix_sync_m8n8_x2_b16(br, s.b[l % 8] + Stage::offset(l % 8, (l / 8) % 2));
        mma_sync_m16n8k32_row_col_s32_s8_s8_s32(d, ar, br, d);
        __syncthreads(); // All readers are done before this stage is reused.
    }
    // Each lane owns two adjacent columns on two rows, eight rows apart.
    for (unsigned j = 0; j < 4; ++j) {
        unsigned m = 16 * blockIdx.y + l / 4 + 8 * (j / 2),
                 n = 8 * blockIdx.x + 2 * (l % 4) + j % 2;
        if (m < M && n < N)
            out[m * N + n] = d[j];
    }
}

#ifdef PTX_SIM
int main() {
    alignas(16) int8_t a[M * K], b[N * K];
    for (unsigned i = 0; i < M * K; ++i)
        a[i] = int((i * 17 + 3) % 59) - 29;
    for (unsigned i = 0; i < N * K; ++i)
        b[i] = int((i * 31 + 5) % 67) - 33;
    Stage stages[2]{};
    uint32_t out[M * N]{};
    Simulator sim;
    sim.launch({(N + 7) / 8, (M + 15) / 16}, 32, [&] { gemm(stages, a, b, out); });
    for (unsigned m = 0; m < M; ++m)
        for (unsigned n = 0; n < N; ++n) {
            int ref = 0;
            for (unsigned k = 0; k < K; ++k)
                ref += a[m * K + k] * b[n * K + k];
            if (out[m * N + n] != uint32_t(ref))
                throw std::runtime_error("GEMM mismatch");
        }
    if (sim.bank_conflicts())
        throw std::runtime_error("bank conflict");
    std::printf("%u x %u x %u INT8 GEMM matched, 0 bank conflicts\n", M, N, K);
}
#else
// Launch with grid ((N+7)/8, (M+15)/16) and block (32,1,1).
__global__ void ampere_gemm(const int8_t* a, const int8_t* b, uint32_t* out) {
    __shared__ Stage stages[2];
    gemm(stages, a, b, out);
}
#endif
