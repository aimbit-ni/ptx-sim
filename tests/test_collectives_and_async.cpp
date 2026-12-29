// SPDX-License-Identifier: MIT
#include <ptx_sim/cuda_bridge.cuh>
#include <climits>

using namespace ptx_sim;
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr))                                                                               \
            throw std::runtime_error(#expr);                                                       \
    } while (false)

template <class Error, class F> void expect(F fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

int main() {
    Simulator sim;
    unsigned count = 0, lo = 99, hi = 0, bits = 0;
    sim.launch({2, 1, 2}, {16, 2, 2}, [&] {
        unsigned i = threadIdx.x + 16 * threadIdx.y + 32 * threadIdx.z, l = i % 32;
        CHECK(blockDim.z == 2 && gridDim.x == 2 && blockIdx.x < 2 && blockIdx.z < 2);
        atomic_add(&count, 1u);
        atomic_max(&hi, i);
        atomic_min(&lo, i);
        atomic_or(&bits, 1u << l);
        __syncthreads();
        CHECK(bits == ~0u);
        CHECK(ballot_sync(~0u, l % 2) == 0xaaaaaaaau);
        CHECK(any_sync(~0u, l == 3) && !all_sync(~0u, l < 31));
        if (l % 2 == 0) {
            __syncwarp(0x55555555u);
            CHECK(all_sync(0x55555555u, l % 2 == 0));
            CHECK(shfl_sync(0x55555555u, i, 2, 8) == (i & ~7u) + 2);
        }
        struct Pair {
            uint32_t x, y;
        };
        auto pair = shfl_xor_sync(~0u, Pair{i, ~i}, 4);
        CHECK(pair.x == (i ^ 4) && pair.y == ~(i ^ 4));
        CHECK(shfl_up_sync(~0u, i, 1, 8) == (i % 8 ? i - 1 : i));
        CHECK(shfl_down_sync(~0u, i, 1, 8) == (i % 8 == 7 ? i : i + 1));
        CHECK(shfl_sync(~0u, (1ull << 44) + l, 7) == (1ull << 44) + 7);
    });
    CHECK(count == 256 && lo == 0 && hi == 63 && sim.stats().ctas == 4 &&
          sim.stats().barriers == 12);
    sim.launch(1, 37, [] {
        CHECK(ballot_sync(~0u, true) == (threadIdx.x < 32 ? ~0u : 31u));
        CHECK(all_sync(~0u, true));
    });
    alignas(16) uint32_t rows[64][4]{}, staged[64][4]{};
    sim.launch(1, 64, [&] {
        unsigned i = threadIdx.x, peer = i ^ 32;
        rows[i][0] = i + 1;
        cp_async_cg_16(staged[i], rows[i]);
        cp_async_commit_group();
        __syncthreads();
        CHECK(staged[peer][0] == 0);
        __syncthreads();
        cp_async_wait_group<0>();
        __syncthreads();
        CHECK(staged[peer][0] == peer + 1);
    });
    int x = INT_MAX;
    CHECK(atomic_add(&x, 1) == INT_MAX && x == INT_MIN);
    CHECK(atomic_exch(&x, 3) == INT_MIN && atomic_cas(&x, 2, 8) == 3 && x == 3);
    CHECK(atomic_cas(&x, 3, 7) == 3 && atomic_and(&x, 6) == 7 && atomic_xor(&x, 2) == 6 && x == 4);

    alignas(16) uint32_t src[4] = {1, 2, 3, 4}, dst[4] = {8, 8, 8, 8};
    sim.reset_stats();
    sim.launch(1, 1, [&] {
        cp_async_ca(dst, src, 4);
        src[0] = 99;
        cp_async_wait_group<0>();
        CHECK(dst[0] == 8);
        cp_async_commit_group();
        cp_async_ca(dst + 2, src + 2, 8);
        cp_async_commit_group();
        cp_async_wait_group(1);
        CHECK(dst[0] == 1 && dst[1] == 8 && dst[2] == 8);
        cp_async_wait_group<0>();
        CHECK(dst[2] == 3 && dst[3] == 4);
        cp_async_cg_16(dst, nullptr, false);
        cp_async_wait_all();
        for (auto v : dst)
            CHECK(v == 0);
    });
    CHECK(sim.stats().copies == 3);
    expect<std::invalid_argument>(
        [&] { sim.launch(1, 1, [&] { cp_async_ca(dst + 1, src, 8, false); }); });
    expect<std::invalid_argument>([&] { sim.launch(1, 1, [&] { cp_async_cg_16(dst, src + 1); }); });
    expect<std::invalid_argument>([&] { sim.launch(1, 1, [&] { cp_async_ca(dst, src, 2); }); });
    expect<std::logic_error>([&] { sim.launch(1, 1, [&] { cp_async_ca(dst, src, 4); }); });
    expect<std::logic_error>([&] {
        sim.launch(1, 8, [] {
            if (threadIdx.x)
                __syncthreads();
        });
    });
    expect<std::logic_error>([&] {
        sim.launch(1, 8, [] {
            if (threadIdx.x)
                __syncwarp();
        });
    });
    expect<std::logic_error>([&] { sim.launch(1, 8, [] { shfl_sync(~0u, 0, 9); }); });
    expect<std::invalid_argument>([&] { sim.launch(1, 8, [] { shfl_sync(~0u, 0, 0, 3); }); });
    expect<std::invalid_argument>([&] { sim.launch(1, 1025, [] {}); });
    sim.launch(2, 8, [] { __syncthreads(); });
}
