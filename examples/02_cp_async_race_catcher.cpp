// SPDX-License-Identifier: MIT
#include <ptx_sim/ptx_sim.hpp>
#include <cstdio>

using namespace ptx_sim;
int main() {
    Simulator sim;
    alignas(16) unsigned char src[32] = {42}, shared[32] = {7};
    sim.launch(1, 1, [&] {
        cp_async_cg_16(shared, src);
        cp_async_commit_group();
        unsigned before = shared[0];
        cp_async_wait_group<0>();
        unsigned after = shared[0];
        std::printf("Before wait: %u, after wait: %u\n", before, after);
        if (before != 7 || after != 42)
            throw std::runtime_error("unexpected visibility");
    });
    // Warp 0 stages eight rows for warp 1. wait_group alone does not publish them.
    alignas(16) unsigned char rows[8][16]{}, tile[8][16]{};
    auto stage_and_load = [&](bool barrier) {
        sim.launch(1, 64, [&] {
            unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            if (!warp && lane < 8)
                cp_async_cg_16(tile[lane], rows[lane]);
            cp_async_commit_group();
            cp_async_wait_group<0>();
            if (barrier)
                __syncthreads();
            uint32_t d[1];
            if (warp)
                ldmatrix_sync_m8n8_x1_b16(d, tile[lane % 8]);
        });
    };
    stage_and_load(true);
    try {
        stage_and_load(false);
        throw std::runtime_error("expected missing barrier error");
    } catch (const std::logic_error& e) {
        std::puts(e.what());
    }
    try {
        sim.launch(1, 1, [&] { cp_async_ca(shared + 1, src, 8); });
        throw std::runtime_error("expected alignment error");
    } catch (const std::invalid_argument& e) {
        std::puts(e.what());
    }
    try {
        sim.launch(1, 1, [&] {
            cp_async_cg_16(shared, src);
            cp_async_commit_group();
        });
        throw std::runtime_error("expected outstanding group error");
    } catch (const std::logic_error& e) {
        std::puts(e.what());
    }
}
