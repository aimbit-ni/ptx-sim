// SPDX-License-Identifier: MIT
#include <ptx_sim/cuda_bridge.cuh>
#include <climits>
#include <string>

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

// Match the message too: most hazards share one exception type.
template <class F> void hazard(const char* message, F fn) {
    try {
        fn();
    } catch (const std::logic_error& e) {
        if (std::string(e.what()) != message)
            throw std::runtime_error(std::string("expected ") + message + ", got " + e.what());
        return;
    }
    throw std::runtime_error(std::string("missed: ") + message);
}

void shuffles() {
    Simulator sim;
    sim.launch(1, 32, [] {
        unsigned i = threadIdx.x;
        for (unsigned arg = 0; arg < 100; ++arg) {
            unsigned b = arg % 32;
            CHECK(shfl_sync(~0u, i, arg) == b);
            CHECK(shfl_xor_sync(~0u, i, arg) == (i ^ b));
            CHECK(shfl_up_sync(~0u, i, arg) == (i >= b ? i - b : i));
            CHECK(shfl_down_sync(~0u, i, arg) == (i + b < 32 ? i + b : i));
        }
        CHECK(shfl_xor_sync(~0u, i, 33) == (i ^ 1));
        CHECK(shfl_up_sync(~0u, i, 33, 8) == (i % 8 ? i - 1 : i));
        CHECK(shfl_down_sync(~0u, i, ~0u) == (i ? i : 31));
    });
}

enum class Barrier { none, warp, cta };
void barrier(Barrier b) {
    if (b == Barrier::warp)
        __syncwarp();
    if (b == Barrier::cta)
        __syncthreads();
}
// Warp 0 stages eight rows. Lanes of `reader` consume them after `b`.
template <class Read> void staged_read(Schedule order, unsigned reader, Barrier b, Read read) {
    alignas(16) uint32_t src[8][4], dst[8][4]{};
    for (unsigned i = 0; i < 32; ++i)
        src[i / 4][i % 4] = i + 1;
    Simulator sim;
    sim.set_schedule(order);
    sim.launch(1, 64, [&] {
        unsigned l = threadIdx.x % 32, w = threadIdx.x / 32;
        if (w == 0 && l < 8)
            cp_async_cg_16(dst[l], src[l]);
        cp_async_wait_all();
        barrier(b);
        if (w == reader)
            read(l, dst);
    });
}
void visibility() {
    using Rows = uint32_t (&)[8][4];
    const char* missing = "cross-thread read of cp.async without barrier";
    auto matrix = [](unsigned l, Rows rows) {
        uint32_t d[1];
        ldmatrix_sync_m8n8_x1_b16(d, rows[l % 8]);
        CHECK(d[0] == l + 1);
    };
    auto peer = [](unsigned l, Rows rows) {
        check_warp_smem_access(rows, rows[(l + 1) % 8], 16);
    };
    for (auto order : {Schedule::fifo, Schedule::round_robin_warps}) {
        for (unsigned reader : {0, 1}) {
            hazard(missing, [&] { staged_read(order, reader, Barrier::none, matrix); });
            hazard(missing, [&] { staged_read(order, reader, Barrier::none, peer); });
            staged_read(order, reader, Barrier::cta, matrix);
            staged_read(order, reader, Barrier::cta, peer);
        }
        staged_read(order, 0, Barrier::warp, matrix);
        staged_read(order, 0, Barrier::warp, peer);
        hazard(missing, [&] { staged_read(order, 1, Barrier::warp, matrix); });
        hazard(missing, [&] { staged_read(order, 1, Barrier::warp, peer); });
    }
    // The writer may read its own copy after wait_group. A partial __syncwarp
    // publishes to its members only.
    alignas(16) uint32_t src[4] = {1, 2, 3, 4}, dst[4]{};
    auto partial = [&](unsigned reader, uint32_t members) {
        Simulator sim;
        sim.launch(1, 32, [&] {
            unsigned l = threadIdx.x;
            if (l == 0)
                cp_async_cg_16(dst, src);
            cp_async_wait_all();
            if (members & (1u << l))
                __syncwarp(members);
            if (l == reader)
                check_warp_smem_access(dst, dst + 1, 4, 1u << l);
        });
    };
    partial(0, 0);
    partial(1, 3);
    hazard(missing, [&] { partial(1, 0); });
    hazard(missing, [&] { partial(2, 3); });
    hazard(missing, [&] { partial(2, 6); }); // The writer did not participate.
}
void in_flight() {
    alignas(16) uint32_t src[8][4]{}, dst[8][4]{};
    const char* unretired = "shared read races with unretired cp.async";
    auto run = [&](unsigned n, auto kernel) {
        Simulator sim;
        sim.launch(1, n, [&] { kernel(threadIdx.x); });
    };
    for (bool commit : {false, true}) {
        hazard(unretired, [&] {
            run(32, [&](unsigned l) {
                if (l < 8)
                    cp_async_cg_16(dst[l], src[l]);
                if (commit)
                    cp_async_commit_group();
                __syncthreads(); // A barrier does not complete a copy.
                uint32_t d[1];
                ldmatrix_sync_m8n8_x1_b16(d, dst[l % 8]);
                cp_async_wait_all();
            });
        });
        hazard(unretired, [&] {
            run(1, [&](unsigned) {
                cp_async_ca(dst[0], src[0], 8);
                if (commit)
                    cp_async_commit_group();
                check_warp_smem_access(dst, dst[0] + 1, 4, 1);
                cp_async_wait_all();
            });
        });
    }
    hazard("overlapping in-flight cp.async", [&] {
        run(1, [&](unsigned) {
            cp_async_cg_16(dst[0], src[0]);
            cp_async_ca(dst[0] + 2, src[1], 8);
            cp_async_wait_all();
        });
    });
    hazard("overlapping in-flight cp.async", [&] {
        run(64, [&](unsigned i) {
            if (i % 32 == 0)
                cp_async_cg_16(dst[0], src[0]);
            __syncthreads();
            cp_async_wait_all();
        });
    });
    auto overwrite = [&](unsigned second, Barrier b) {
        run(64, [&](unsigned i) {
            if (i == 0)
                cp_async_cg_16(dst[0], src[0]);
            cp_async_wait_all();
            barrier(b);
            if (i == second)
                cp_async_cg_16(dst[0], src[1]);
            cp_async_wait_all();
        });
    };
    overwrite(0, Barrier::none);
    overwrite(1, Barrier::warp);
    overwrite(32, Barrier::cta);
    hazard("unsynchronized cp.async overwrite", [&] { overwrite(1, Barrier::none); });
    hazard("unsynchronized cp.async overwrite", [&] { overwrite(32, Barrier::warp); });
    // Adjacent copies do not overlap. Neither hazards nor copies cross CTAs.
    Simulator sim;
    sim.launch(2, 8, [&] {
        unsigned i = (threadIdx.x + blockIdx.x) % 8;
        cp_async_cg_16(dst[i], src[i]);
        cp_async_wait_all();
    });
    // A failed launch leaves no hazard state behind.
    expect<std::logic_error>([&] { sim.launch(1, 1, [&] { cp_async_cg_16(dst[0], src[0]); }); });
    sim.launch(1, 2, [&] {
        if (threadIdx.x)
            cp_async_cg_16(dst[0], src[0]);
        cp_async_wait_all();
    });
}

void wait_group_bounds() {
    alignas(16) uint32_t src[8][4]{}, dst[8][4]{};
    for (unsigned i = 0; i < 8; ++i)
        src[i][0] = i + 1;
    auto issue = [&](unsigned i) {
        cp_async_cg_16(dst[i], src[i]);
        cp_async_commit_group();
    };
    Simulator sim;
    for (unsigned pending = 0; pending <= 7; ++pending) {
        std::memset(dst, 0, sizeof dst);
        sim.launch(1, 1, [&] {
            for (unsigned i = 0; i < pending; ++i)
                issue(i);
            cp_async_wait_group<7>();
            cp_async_wait_group(7);
            for (unsigned i = 0; i < pending; ++i)
                CHECK(dst[i][0] == 0); // At most seven groups pending: nothing retires.
            cp_async_wait_all();
            for (unsigned i = 0; i < pending; ++i)
                CHECK(dst[i][0] == i + 1);
        });
    }
    // An eighth group retires exactly the oldest one.
    auto eighth = [&](auto wait) {
        std::memset(dst, 0, sizeof dst);
        sim.launch(1, 1, [&] {
            for (unsigned i = 0; i < 8; ++i)
                issue(i);
            wait();
            for (unsigned i = 0; i < 8; ++i)
                CHECK(dst[i][0] == (i == 0 ? 1 : 0));
            cp_async_wait_all();
        });
    };
    eighth([] { cp_async_wait_group<7>(); });
    eighth([] { cp_async_wait_group(7); });
    for (int n : {-1, 8, 100})
        expect<std::invalid_argument>(
            [&] { sim.launch(1, 1, [&] { cp_async_wait_group(n); }); });
}

void same_destination() {
    alignas(16) uint32_t src[2][4]{}, dst[4]{};
    for (bool commit : {false, true})
        hazard("overlapping in-flight cp.async", [&] {
            Simulator sim;
            sim.launch(1, 1, [&] {
                cp_async_cg_16(dst, src[0]);
                if (commit)
                    cp_async_commit_group();
                cp_async_cg_16(dst, src[1]);
                cp_async_wait_all();
            });
        });
}

// Two stages, one group per tile, one row per lane. Sums every row of every tile.
void double_buffered(Simulator& sim, unsigned tiles) {
    struct alignas(16) Row {
        uint32_t x[4];
    };
    std::vector<Row> src(32 * tiles + 1);
    for (unsigned i = 0; i < 32 * tiles; ++i)
        src[i].x[0] = i + 1;
    Row stages[2][32]{};
    uint32_t sums[32]{};
    sim.reset_stats();
    sim.launch(1, 32, [&] {
        unsigned l = threadIdx.x, peer = (l + 1) % 32;
        auto prefetch = [&](unsigned tile) {
            cp_async_cg_16(&stages[tile % 2][l], &src[32 * tile + l]);
            cp_async_commit_group();
        };
        if (tiles)
            prefetch(0);
        for (unsigned i = 0; i < tiles; ++i) {
            bool more = i + 1 < tiles;
            if (more)
                prefetch(i + 1);
            cp_async_wait_group(more ? 1 : 0);
            __syncthreads();
            sums[l] += stages[i % 2][peer].x[0];
            __syncthreads(); // All readers are done before this stage is reused.
        }
    });
    CHECK(sim.stats().copies == 32 * tiles);
    for (unsigned l = 0; l < 32; ++l) {
        uint32_t expected = 0;
        for (unsigned i = 0; i < tiles; ++i)
            expected += 32 * i + (l + 1) % 32 + 1;
        CHECK(sums[l] == expected);
    }
}
void pipelines() {
    Simulator sim;
    for (unsigned tiles : {1, 2, 5})
        double_buffered(sim, tiles);
    double_buffered(sim, 0);
    CHECK(sim.stats().copies == 0 && sim.stats().ctas == 1);
}

void schedules() {
    Simulator sim;
    CHECK(sim.schedule() == Schedule::fifo);
    constexpr unsigned n = 69; // Two full warps and a five-lane tail.
    for (auto order : {Schedule::fifo, Schedule::reverse, Schedule::round_robin_warps}) {
        sim.set_schedule(order);
        CHECK(sim.schedule() == order);
        std::vector<unsigned> expected;
        if (order == Schedule::round_robin_warps) {
            for (unsigned l = 0; l < 32; ++l)
                for (unsigned i = l; i < n; i += 32)
                    expected.push_back(i);
        } else
            for (unsigned i = 0; i < n; ++i)
                expected.push_back(order == Schedule::fifo ? i : n - 1 - i);
        std::vector<unsigned> start, release;
        sim.launch(1, n, [&] {
            start.push_back(threadIdx.x);
            __syncthreads();
            release.push_back(threadIdx.x);
            __syncthreads();
            CHECK(ballot_sync(activemask(), true) == activemask());
        });
        CHECK(start == expected);
        // The last lane to arrive releases the barrier and keeps running.
        expected.insert(expected.begin(), expected.back());
        expected.pop_back();
        CHECK(release == expected);
    }
}

void repeated_launches() {
    Simulator sim;
    for (unsigned k = 1; k <= 3; ++k)
        sim.launch({k, 1, 2}, {8 * k, 2}, [&] {
            CHECK(gridDim.x == k && gridDim.z == 2 && blockDim.x == 8 * k && blockDim.y == 2);
            __syncthreads();
        });
#ifdef PTX_SIM_ASAN
    // Every lane keeps its worker thread, and so its thread-local storage.
    for (unsigned k = 1; k <= 3; ++k)
        sim.launch(1, 40, [&] {
            thread_local unsigned visits = 0;
            CHECK(++visits == k);
        });
#endif
}

int main() {
    shuffles();
    visibility();
    in_flight();
    wait_group_bounds();
    same_destination();
    pipelines();
    schedules();
    repeated_launches();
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
        CHECK(activemask() == (threadIdx.x < 32 ? ~0u : 31u));
        CHECK(ballot_sync(activemask(), true) == (threadIdx.x < 32 ? ~0u : 31u));
        CHECK(all_sync(activemask(), true));
    });
    hazard("sync mask names lanes outside blockDim",
           [&] { sim.launch(1, 37, [] { all_sync(~0u, true); }); });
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
                __syncwarp(activemask());
        });
    });
    hazard("inactive shuffle source", [&] {
        sim.launch(1, 32, [] {
            if (threadIdx.x < 8)
                shfl_sync(0xffu, 0, 9);
        });
    });
    expect<std::invalid_argument>([&] { sim.launch(1, 8, [] { shfl_sync(~0u, 0, 0, 3); }); });
    expect<std::invalid_argument>([&] { sim.launch(1, 1025, [] {}); });
    sim.launch(2, 8, [] { __syncthreads(); });
}
