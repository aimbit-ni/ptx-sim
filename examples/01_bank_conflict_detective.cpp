// SPDX-License-Identifier: MIT
#include <ptx_sim/ptx_sim.hpp>
#include <array>
#include <cstdio>

using namespace ptx_sim;
using Product = std::array<uint32_t, 128>;

Product run(bool swizzle) {
    alignas(128) std::int8_t tile[16][32];
    auto half = [&](unsigned r, unsigned h) {
        unsigned physical = swizzle ? h ^ ((r >> 2) & 1) : h;
        return tile[r] + 16 * physical;
    };
    for (unsigned r = 0; r < 16; ++r)
        for (unsigned k = 0; k < 32; ++k)
            half(r, k / 16)[k % 16] = int((r * 13 + k * 7) % 29) - 14;

    Product product{};
    Simulator sim;
    sim.launch(1, 32, [&] {
        unsigned l = threadIdx.x;
        uint32_t a[4], b[2], d[4]{};
        ldmatrix_sync_m8n8_x4_b16(a, half(l % 16, l / 16));
        // Multiply by the transpose of the first eight rows of the same tile.
        b[0] = a[0];
        b[1] = a[2];
        mma_sync_m16n8k32_row_col_s32_s8_s8_s32(d, a, b, d);
        for (unsigned j = 0; j < 4; ++j)
            product[(l / 4 + 8 * (j / 2)) * 8 + 2 * (l % 4) + j % 2] = d[j];
    });
    std::printf("%-12s %llu bank conflicts\n", swizzle ? "XOR" : "row-major",
                static_cast<unsigned long long>(sim.bank_conflicts()));
    if (sim.bank_conflicts() != (swizzle ? 0u : 64u))
        throw std::runtime_error("unexpected conflict count");
    return product;
}
int main() {
    auto plain = run(false);
    if (plain != run(true))
        throw std::runtime_error("swizzle changed the product");
    std::puts("All 128 accumulator values match.");
}
