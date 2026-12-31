// SPDX-License-Identifier: MIT
#include <ptx_sim/ptx_sim.hpp>
using namespace ptx_sim;
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr))                                                                               \
            throw std::runtime_error(#expr);                                                       \
    } while (false)

template <unsigned S, class Load> void matrix(Load load, bool trans) {
    alignas(128) uint16_t tile[32][16]{};
    for (unsigned r = 0; r < 32; ++r)
        for (unsigned c = 0; c < 8; ++c)
            tile[r][c] = uint16_t(0x8000 + 100 * r + c);
    Simulator sim;
    sim.launch(1, 32, [&] {
        unsigned i = threadIdx.x, g = i / 4, j = 2 * (i % 4);
        uint32_t d[S]{};
        load(d, i < 8 * S ? tile[i] : nullptr);
        for (unsigned s = 0; s < S; ++s) {
            auto value = [&](unsigned col) -> uint32_t {
                return trans ? tile[8 * s + col][g] : tile[8 * s + g][col];
            };
            CHECK(d[s] == (value(j) | (value(j + 1) << 16)));
        }
    });
    CHECK(sim.stats().ldmatrix == 1 && sim.bank_conflicts() == 16 * S);
    CHECK(sim.wavefront_replays() == S);
    // Swap the 16-byte halves of every second group of four rows.
    sim.reset_stats();
    sim.launch(1, 32, [&] {
        unsigned r = threadIdx.x;
        uint32_t d[S];
        load(d, tile[r] + 8 * ((r >> 2) & 1));
    });
    CHECK(sim.stats().ldmatrix == 1);
    CHECK(sim.bank_conflicts() == 0 && sim.wavefront_replays() == 0);
    try {
        sim.launch(1, 32, [&] {
            unsigned i = threadIdx.x;
            uint32_t d[S];
            load(d, tile[i] + (i == 8 * S - 1));
        });
        throw std::runtime_error("misaligned row accepted");
    } catch (const std::invalid_argument&) {
    }
}
int main() {
    matrix<1>(ldmatrix_sync_m8n8_x1_b16, false);
    matrix<2>(ldmatrix_sync_m8n8_x2_b16, false);
    matrix<4>(ldmatrix_sync_m8n8_x4_b16, false);
    matrix<1>(ldmatrix_sync_m8n8_x1_trans_b16, true);
    matrix<2>(ldmatrix_sync_m8n8_x2_trans_b16, true);
    matrix<4>(ldmatrix_sync_m8n8_x4_trans_b16, true);
    alignas(128) unsigned char memory[4096]{};
    Simulator sim;
    sim.launch(1, 32, [&] {
        unsigned i = threadIdx.x;
        for (unsigned bytes : {1, 2, 4, 8, 16}) {
            check_warp_smem_access(memory, memory + i * bytes, bytes);
            check_warp_smem_access(memory, memory, bytes);
        }
        for (unsigned c = 0; c < 4; ++c)
            check_warp_smem_access(memory, memory + i * 64 + 16 * (c ^ ((i / 2) % 4)), 16);
    });
    CHECK(sim.bank_conflicts() == 0 && sim.wavefront_replays() == 0);
    auto probe = [&](auto kernel, unsigned conflicts, unsigned replays) {
        sim.reset_stats();
        sim.launch(1, 32, kernel);
        CHECK(sim.bank_conflicts() == conflicts && sim.wavefront_replays() == replays);
    };
    probe([&] { check_warp_smem_access(memory, memory + 128 * (threadIdx.x % 3), 4); }, 2, 2);
    probe(
        [&] {
            if (threadIdx.x < 4)
                check_warp_smem_access(memory, memory + 128 * threadIdx.x, 4, 15);
        },
        3, 3);
    // Bank 0 is three-way and bank 1 two-way: three extra words, but only two replays.
    probe(
        [&] {
            unsigned i = threadIdx.x % 5;
            check_warp_smem_access(memory, memory + (i < 3 ? 128 * i : 4 + 128 * (i - 3)), 4);
        },
        3, 2);
    auto reject = [&](const void* base, const void* ptr, size_t bytes) {
        try {
            sim.launch(1, 32, [&] { check_warp_smem_access(base, ptr, bytes); });
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("invalid access accepted");
    };
    for (size_t bytes : {0, 3, 32})
        reject(memory, memory, bytes);
    reject(memory + 16, memory + 18, 4);
    reject(memory, memory + 8, 16);
    reject(memory + 16, memory, 4);
    reject(nullptr, memory, 4);
    reject(memory, nullptr, 4);
}
