// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nikolaos Ioannidis
// Independent clean-room simulator; not affiliated with or endorsed by NVIDIA Corporation.
#pragma once

#define PTX_SIM_VERSION "0.2.1"
#if defined(__SANITIZE_ADDRESS__) || defined(PTX_SIM_USE_STD_THREAD)
#define PTX_SIM_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define PTX_SIM_ASAN 1
#endif
#endif

#ifdef _MSC_VER
#include <intrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(PTX_SIM_ASAN)
#include <condition_variable>
#include <mutex>
#include <thread>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 600
#define PTX_SIM_UNDEF_XOPEN
#endif
#include <ucontext.h>
#ifdef PTX_SIM_UNDEF_XOPEN
#undef _XOPEN_SOURCE
#undef PTX_SIM_UNDEF_XOPEN
#endif
#include <setjmp.h>
#endif

namespace ptx_sim {
using std::int32_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;
using std::uintptr_t;

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
inline thread_local dim3 threadIdx, blockIdx, blockDim, gridDim;
struct Stats {
    uint64_t ctas = 0, barriers = 0, mma = 0, ldmatrix = 0, copies = 0, total_bank_conflicts = 0;
    uint64_t wavefront_replays = 0;
};
// Order in which lanes start a CTA and leave __syncthreads().
enum class Schedule { fifo, reverse, round_robin_warps };

namespace detail {
template <class To, class From> To bits(From x) {
    static_assert(sizeof(To) == sizeof(From));
    To y;
    std::memcpy(&y, &x, sizeof y);
    return y;
}
template <bool Signed, unsigned Width> int unpack(uint32_t x) {
    constexpr int sign = 1 << (Width - 1);
    int v = int(x & (2 * sign - 1));
    return Signed ? (v ^ sign) - sign : v;
}
template <bool A, bool B> uint32_t dot4(uint32_t a, uint32_t b, uint32_t c) {
    for (unsigned j = 0; j < 32; j += 8)
        c += unpack<A, 8>(a >> j) * unpack<B, 8>(b >> j);
    return c;
}
} // namespace detail
inline int32_t dp4a_s32_s32(uint32_t a, uint32_t b, int32_t c = 0) {
    return detail::bits<int32_t>(detail::dot4<true, true>(a, b, c));
}
inline int32_t dp4a_s32_u32(uint32_t a, uint32_t b, int32_t c = 0) {
    return detail::bits<int32_t>(detail::dot4<true, false>(a, b, c));
}
inline int32_t dp4a_u32_s32(uint32_t a, uint32_t b, int32_t c = 0) {
    return detail::bits<int32_t>(detail::dot4<false, true>(a, b, c));
}
inline uint32_t dp4a_u32_u32(uint32_t a, uint32_t b, uint32_t c = 0) {
    return detail::dot4<false, false>(a, b, c);
}
inline int32_t dp4a(uint32_t a, uint32_t b, int32_t c = 0) {
    return dp4a_s32_s32(a, b, c);
}
inline uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint64_t ab = a | (uint64_t(b) << 32);
    uint32_t d = 0;
    for (int j = 0; j < 4; ++j, sel >>= 4) {
        uint32_t byte = (ab >> (8 * (sel & 7))) & 255;
        if (sel & 8)
            byte = (byte & 128) ? 255 : 0;
        d |= byte << (8 * j);
    }
    return d;
}
template <uint8_t Imm8> uint32_t lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d = 0;
    for (unsigned i = 0; i < 32; ++i) {
        unsigned index = 4 * ((a >> i) & 1) + 2 * ((b >> i) & 1) + ((c >> i) & 1);
        d |= ((Imm8 >> index) & 1u) << i;
    }
    return d;
}
inline uint32_t lop3_ca(uint32_t a, uint32_t b, uint32_t c) {
    return lop3_b32<0xca>(a, b, c);
}
inline uint32_t funnelshift_l(uint32_t lo, uint32_t hi, unsigned shift) {
    return uint32_t(((uint64_t(hi) << 32 | lo) << (shift & 31)) >> 32);
}
inline uint32_t funnelshift_r(uint32_t lo, uint32_t hi, unsigned shift) {
    return uint32_t((uint64_t(hi) << 32 | lo) >> (shift & 31));
}
inline uint64_t add_cc_addc(uint32_t al, uint32_t ah, uint32_t bl, uint32_t bh) {
    return ((uint64_t(ah) << 32) | al) + ((uint64_t(bh) << 32) | bl);
}
inline uint64_t sub_cc_subc(uint32_t al, uint32_t ah, uint32_t bl, uint32_t bh) {
    return ((uint64_t(ah) << 32) | al) - ((uint64_t(bh) << 32) | bl);
}

namespace detail {
// Extend the significand without rounding. Preserve signed zero and NaN payload bits.
template <unsigned E, unsigned M, bool Finite = false> float decode(uint32_t x) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr unsigned maxExp = (1u << E) - 1, bias = maxExp / 2;
    uint32_t sign = (x >> (E + M)) << 31, mant = x & ((1u << M) - 1), exp = (x >> M) & maxExp;
    if (exp == maxExp && (!Finite || mant == (1u << M) - 1))
        return bits<float>(sign | 0x7f800000u | (mant << (23 - M)));
    if (!exp) {
        if (!mant)
            return bits<float>(sign);
        float sub = std::ldexp(float(mant), 1 - int(bias) - int(M));
        return sign ? -sub : sub;
    }
    return bits<float>(sign | ((exp + 127 - bias) << 23) | (mant << (23 - M)));
}
} // namespace detail
inline float fp16_to_f32(uint16_t x) {
    return detail::decode<5, 10>(x);
}
inline float bf16_to_f32(uint16_t x) {
    return detail::bits<float>(uint32_t(x) << 16);
}
inline float e4m3fn_to_f32(uint8_t x) {
    return detail::decode<4, 3, true>(x);
}
inline float e5m2_to_f32(uint8_t x) {
    return detail::decode<5, 2>(x);
}

namespace detail {
struct Copy {
    void* dst;
    uintptr_t addr;
    size_t bytes;
    unsigned char data[16];
};
// A landed copy stays visible only to its writer until a barrier publishes it.
struct RetiredCopy {
    uintptr_t addr;
    size_t bytes;
    unsigned writer;
    uint32_t warp_visible;
    bool visible_to(unsigned tid) const {
        return writer == tid || (writer / 32 == tid / 32 && (warp_visible & (1u << (tid % 32))));
    }
};
inline bool overlaps(uintptr_t a, size_t alen, uintptr_t b, size_t blen) {
    return a < b + blen && b < a + alen;
}
struct Async {
    std::vector<Copy> ops;
    std::vector<size_t> ends;
    void wait(size_t n, std::vector<RetiredCopy>& retired, unsigned tid, size_t& inflight) {
        if (ends.size() <= n)
            return;
        size_t groups = ends.size() - n, count = ends[groups - 1];
        for (size_t i = 0; i < count; ++i) {
            auto& op = ops[i];
            std::memcpy(op.dst, op.data, op.bytes);
            retired.push_back({op.addr, op.bytes, tid, 1u << (tid % 32)});
        }
        ops.erase(ops.begin(), ops.begin() + count);
        inflight -= count;
        ends.erase(ends.begin(), ends.begin() + groups);
        for (auto& end : ends)
            end -= count;
    }
};
struct Fiber {
#if defined(PTX_SIM_ASAN)
    std::thread worker;
    std::condition_variable ready;
    bool runnable = false;
#elif defined(_WIN32)
    void* handle = nullptr;
    ~Fiber() {
        if (handle)
            DeleteFiber(handle);
    }
#else
    std::unique_ptr<char[]> stack{new char[65536]};
    jmp_buf resume;
#endif
    dim3 idx;
    bool suspended = false;
    Async async;
};
struct Lane {
    uint64_t value = 0, result = 0;
    unsigned source = 0;
    uintptr_t address = 0;
    void* dst = nullptr;
    uint32_t c[4]{};
};
struct Rendezvous {
    uint32_t waiting = 0, mask = 0;
    int kind = 0;
};
struct Warp {
    Lane lane[32];
    Rendezvous slot[32];
    uint32_t occupied = 0;
    // Separate input registers permit D and C to alias.
    uint32_t a[32][4]{}, b[32][2]{};
    uint32_t active = 0;
};
struct Context;
inline thread_local Context* cur = nullptr;
inline unsigned first_lane(uint32_t mask) {
#ifdef _MSC_VER
    unsigned long i;
    _BitScanForward(&i, mask);
    return unsigned(i);
#else
    return unsigned(__builtin_ctz(mask));
#endif
}

#if !defined(PTX_SIM_ASAN) && !defined(_WIN32) && defined(__GLIBC__) && __USE_FORTIFY_LEVEL > 0
// glibc's checked longjmp assumes a single downward-growing stack. Use the
// ordinary POSIX entry point when resuming an independently allocated stack.
extern "C" [[noreturn]] void switch_stack(jmp_buf, int) asm("_longjmp");
#elif !defined(PTX_SIM_ASAN) && !defined(_WIN32)
[[noreturn]] inline void switch_stack(jmp_buf target, int value) {
    _longjmp(target, value);
}
#endif

// Only the selected lane executes. All backends share one ready queue,
// including its deadlock detection and deterministic ordering of atomics.
struct Context {
    Stats stats;
    std::vector<std::unique_ptr<Fiber>> pool;
    std::vector<Warp> warps;
    std::vector<RetiredCopy> retired; // Since the last CTA barrier.
    size_t inflight = 0;              // Unretired cp.async copies, summed over the pool.
    std::function<void()> kernel;
    std::exception_ptr error;
    unsigned id = 0, count = 0, finished = 0, arrived = 0, head = 0, tail = 0;
    unsigned queue[1024]{};
    Schedule schedule = Schedule::fifo;
    dim3 launch_grid{}, launch_block{};
    Fiber& fiber() { return *pool[id]; }
    Warp& warp() { return warps[id / 32]; }
    unsigned lane() const { return id % 32; }
    void enqueue(unsigned i) { queue[tail++ & 1023] = i; }
    void enqueue_all(int skip = -1) {
        auto add = [&](unsigned i) {
            if (i < count && int(i) != skip)
                enqueue(i);
        };
        if (schedule == Schedule::round_robin_warps) {
            for (unsigned l = 0; l < 32; ++l)
                for (unsigned w = 0; w < (count + 31) / 32; ++w)
                    add(32 * w + l);
        } else
            for (unsigned i = 0; i < count; ++i)
                add(schedule == Schedule::reverse ? count - 1 - i : i);
    }
    template <class Visit> void overlapping_ops(uintptr_t addr, size_t bytes, Visit visit) {
        if (!inflight)
            return;
        for (unsigned u = 0; u < count; ++u)
            for (auto& op : pool[u]->async.ops)
                if (overlaps(addr, bytes, op.addr, op.bytes))
                    visit();
    }
    void check_smem_write(uintptr_t addr, size_t bytes, unsigned tid) {
        if (!inflight && retired.empty())
            return;
        overlapping_ops(addr, bytes, [] {
            throw std::logic_error("overlapping in-flight cp.async");
        });
        for (auto& r : retired)
            if (overlaps(addr, bytes, r.addr, r.bytes) && !r.visible_to(tid))
                throw std::logic_error("unsynchronized cp.async overwrite");
    }
    // Nonzero warp_consumers: a collective read by those lanes of the reader's warp.
    void check_smem_read(uintptr_t addr, size_t bytes, unsigned reader_tid,
                         uint32_t warp_consumers) {
        if (!inflight && retired.empty())
            return;
        overlapping_ops(addr, bytes, [] {
            throw std::logic_error("shared read races with unretired cp.async");
        });
        for (auto& r : retired) {
            if (!overlaps(addr, bytes, r.addr, r.bytes))
                continue;
            bool visible = warp_consumers
                               ? r.writer / 32 == reader_tid / 32 &&
                                     (r.warp_visible & warp_consumers) == warp_consumers
                               : r.visible_to(reader_tid);
            if (!visible)
                throw std::logic_error("cross-thread read of cp.async without barrier");
        }
    }
    void execute() {
        try {
            kernel();
        } catch (...) {
            if (!error)
                error = std::current_exception();
        }
        ++finished;
    }
#if defined(PTX_SIM_ASAN)
    std::mutex mutex;
    std::condition_variable returned;
    bool stopping = false, idle = true;
    dim3 block;
    struct Cancel {};
    ~Context() { close(); }
    bool await(Fiber& f, std::unique_lock<std::mutex>& lock) {
        f.ready.wait(lock, [&] { return stopping || f.runnable; });
        f.runnable = false;
        return !stopping;
    }
    void hand_back() {
        idle = true;
        returned.notify_one();
    }
    void grow() {
        auto& f = fiber();
        f.worker = std::thread([this, &f] {
            cur = this;
            std::unique_lock<std::mutex> lock(mutex);
            while (await(f, lock)) {
                threadIdx = f.idx;
                blockIdx = block;
                gridDim = launch_grid;
                blockDim = launch_block;
                lock.unlock();
                execute();
                lock.lock();
                hand_back();
            }
            cur = nullptr;
        });
    }
    void yield() {
        auto& f = fiber();
        std::unique_lock<std::mutex> lock(mutex);
        hand_back();
        if (!await(f, lock))
            throw Cancel{};
    }
    void resume() {
        std::unique_lock<std::mutex> lock(mutex);
        block = blockIdx;
        idle = false;
        fiber().runnable = true;
        fiber().ready.notify_one();
        returned.wait(lock, [this] { return idle; });
    }
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
            for (auto& f : pool)
                f->ready.notify_one();
        }
        for (auto& f : pool)
            if (f->worker.joinable())
                f->worker.join();
        pool.clear();
        stopping = false;
    }
    void finish_launch() {} // Keep the workers for the next launch.
#elif defined(_WIN32)
    void* host = nullptr;
    bool converted = false;
    static VOID WINAPI entry(void*) {
        for (;;) {
            cur->execute();
            cur->yield();
        }
    }
    void grow() {
        fiber().handle = CreateFiber(65536, entry, nullptr);
        if (!fiber().handle)
            throw std::runtime_error("CreateFiber");
    }
    void yield() { SwitchToFiber(host); }
    void resume() { SwitchToFiber(fiber().handle); }
    void finish_launch() {
        if (converted)
            ConvertFiberToThread();
        converted = false;
    }
    void close() { finish_launch(); }
#else
    jmp_buf host;
    void yield() {
        if (_setjmp(fiber().resume))
            return;
        // Transfer directly to the next ready lane. Bootstrap, cancellation
        // and errors must return to the scheduler on the host stack.
        if (head != tail && !cancelling && !error) {
            id = queue[head++ & 1023];
            threadIdx = fiber().idx;
            switch_stack(fiber().resume, 1);
        }
        switch_stack(host, 1);
    }
    void resume() {
        if (!_setjmp(host))
            switch_stack(fiber().resume, 1);
    }
    static void entry() {
        for (;;) {
            cur->yield();
            cur->execute();
        }
    }
#if defined(__APPLE__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    void grow() {
#if defined(__APPLE__)
        // Darwin omits the inline machine state if another header loaded
        // ucontext_t before _XOPEN_SOURCE. getcontext still writes that tail.
        struct {
            ucontext_t uc;
            std::remove_pointer_t<mcontext_t> storage;
        } frame{};
        auto& uc = frame.uc;
#else
        ucontext_t uc{};
#endif
        if (getcontext(&uc))
            throw std::runtime_error("getcontext");
        uc.uc_stack.ss_sp = fiber().stack.get();
        uc.uc_stack.ss_size = 65536;
        uc.uc_stack.ss_flags = 0;
        uc.uc_link = nullptr;
        makecontext(&uc, entry, 0);
        if (!_setjmp(host)) {
            setcontext(&uc);
            throw std::runtime_error("setcontext");
        }
    }
#if defined(__APPLE__)
#pragma GCC diagnostic pop
#endif
    void finish_launch() {}
    void close() {}
#endif
    bool cancelling = false;
    void park() {
        fiber().suspended = true;
        yield();
        fiber().suspended = false;
        if (cancelling)
            throw std::logic_error("launch cancelled");
    }
    void cancel() {
        // Unwind parked kernels on their own stacks, including local RAII objects.
        cancelling = true;
        for (id = 0; id < pool.size(); ++id)
            if (fiber().suspended) {
                threadIdx = fiber().idx;
                resume();
            }
        cancelling = false;
    }
    void prepare(unsigned n) {
        head = tail = 0;
#if defined(_WIN32) && !defined(PTX_SIM_ASAN)
        if (IsThreadAFiber())
            host = GetCurrentFiber();
        else {
            host = ConvertThreadToFiber(nullptr);
            if (!host)
                throw std::runtime_error("ConvertThreadToFiber");
            converted = true;
        }
#endif
        count = n;
        launch_grid = gridDim;
        launch_block = blockDim;
        while (pool.size() < n) {
            id = unsigned(pool.size());
            pool.emplace_back(std::make_unique<Fiber>());
            grow();
        }
        warps.resize((n + 31) / 32);
        for (unsigned i = 0; i < n; ++i) {
            pool[i]->idx = {i % blockDim.x, (i / blockDim.x) % blockDim.y,
                            i / (blockDim.x * blockDim.y)};
            if (!(i % 32))
                warps[i / 32].active = ~0u >> (32 - (std::min)(n - i, 32u));
        }
    }
    void run() {
        head = tail = finished = arrived = 0;
        retired.clear();
        inflight = 0;
        enqueue_all();
        while (head != tail) {
            id = queue[head++ & 1023];
            threadIdx = fiber().idx;
            resume();
            if (error)
                std::rethrow_exception(error);
        }
        if (finished != count)
            throw std::logic_error("divergent CTA or warp collective");
        for (unsigned i = 0; i < count; ++i) {
            auto& a = pool[i]->async;
            if (!a.ops.empty())
                throw std::logic_error("unretired cp.async");
            a.ends.clear();
        }
        ++stats.ctas;
    }
    template <class Complete> void sync(uint32_t mask, int kind, Complete complete) {
        Warp& w = warp();
        if (mask & ~w.active)
            throw std::logic_error("sync mask names lanes outside blockDim");
        uint32_t bit = 1u << lane();
        if (!(mask & bit))
            throw std::logic_error("caller outside sync mask");
        // A subset may still be voting while other lanes have reached the next
        // full-warp operation. Index slots by a waiting lane, not by mask LSB.
        unsigned index = lane();
        for (auto pending = w.occupied; pending; pending &= pending - 1) {
            unsigned j = first_lane(pending);
            if (w.slot[j].mask == mask) {
                index = j;
                break;
            }
        }
        auto& s = w.slot[index];
        if (s.waiting && s.kind != kind)
            throw std::logic_error("inconsistent warp collective");
        w.occupied |= 1u << index;
        s.mask = mask;
        s.kind = kind;
        s.waiting |= bit;
        if (s.waiting != mask) {
            park();
            return;
        }
        w.occupied &= ~(1u << index);
        s.waiting = 0;
        complete(w, mask);
        for (uint32_t m = mask ^ bit; m; m &= m - 1)
            enqueue((id & ~31u) + first_lane(m));
    }
};
inline Context& context() {
    if (!cur)
        throw std::logic_error("instruction outside launch");
    return *cur;
}
} // namespace detail

class Simulator {
    detail::Context ctx;

  public:
    const Stats& stats() const { return ctx.stats; }
    uint64_t bank_conflicts() const { return stats().total_bank_conflicts; }
    uint64_t wavefront_replays() const { return stats().wavefront_replays; }
    void reset_stats() { ctx.stats = {}; }
    void set_schedule(Schedule s) { ctx.schedule = s; }
    Schedule schedule() const { return ctx.schedule; }
    template <class Kernel> void launch(dim3 grid, dim3 block, Kernel&& kernel) {
        if (detail::cur)
            throw std::logic_error("nested launch");
        if (!block.x || !block.y || !block.z || block.x > 1024 || block.y > 1024 ||
            block.z > 1024 || block.x * block.y * block.z > 1024)
            throw std::invalid_argument("invalid block dimensions");
        gridDim = grid;
        blockDim = block;
        ctx.kernel = std::forward<Kernel>(kernel);
        detail::cur = &ctx;
        try {
            ctx.prepare(block.x * block.y * block.z);
            for (unsigned z = 0; z < grid.z; ++z)
                for (unsigned y = 0; y < grid.y; ++y)
                    for (unsigned x = 0; x < grid.x; ++x) {
                        blockIdx = {x, y, z};
                        ctx.run();
                    }
        } catch (...) {
            ctx.cancel();
            ctx.close();
            detail::cur = nullptr;
            ctx.kernel = {};
            ctx.pool.clear();
            ctx.warps.clear();
            ctx.retired.clear();
            ctx.inflight = 0;
            ctx.error = nullptr;
            throw;
        }
        ctx.finish_launch();
        detail::cur = nullptr;
        ctx.kernel = {};
    }
};
inline uint32_t activemask() {
    return detail::context().warp().active;
}
inline void __syncthreads() {
    auto& c = detail::context();
    if (++c.arrived == c.count) {
        ++c.stats.barriers;
        c.arrived = 0;
        c.retired.clear();
        c.enqueue_all(int(c.id));
    } else
        c.park();
}
inline void __syncwarp(uint32_t mask = ~0u) {
    detail::context().sync(mask, 1, [](auto&, uint32_t m) {
        auto& c = *detail::cur;
        ++c.stats.barriers;
        for (auto& r : c.retired)
            if (r.writer / 32 == c.id / 32 && (m & (1u << (r.writer % 32))))
                r.warp_visible |= m;
    });
}
namespace detail {
inline uint32_t vote(uint32_t mask, bool pred, int kind) {
    auto& c = context();
    auto& l = c.warp().lane[c.lane()];
    l.value = pred;
    c.sync(mask, kind, [kind](Warp& w, uint32_t m) {
        uint32_t votes = 0;
        for (auto a = m; a; a &= a - 1)
            if (w.lane[first_lane(a)].value)
                votes |= 1u << first_lane(a);
        for (auto a = m; a; a &= a - 1)
            w.lane[first_lane(a)].result = kind == 4 ? uint32_t(votes == m) : votes;
    });
    return uint32_t(l.result);
}
enum class Shuffle { index, butterfly, up, down };
template <class T> T shuffle(uint32_t mask, T x, unsigned arg, unsigned width, Shuffle mode) {
    static_assert((sizeof(T) == 4 || sizeof(T) == 8) && std::is_trivially_copyable_v<T>);
    auto& c = context();
    if (!width || width > 32 || (width & (width - 1)))
        throw std::invalid_argument("shuffle width");
    // shfl.sync reads only b[4:0].
    unsigned i = c.lane(), base = i & ~(width - 1), bval = arg & 31u;
    auto& l = c.warp().lane[i];
    switch (mode) {
    case Shuffle::index:
        l.source = base | (bval & (width - 1));
        break;
    case Shuffle::butterfly:
        l.source = (i ^ bval) < base + width ? (i ^ bval) : i;
        break;
    case Shuffle::up:
        l.source = bval <= i - base ? i - bval : i;
        break;
    case Shuffle::down:
        l.source = bval < base + width - i ? i + bval : i;
        break;
    }
    std::memcpy(&l.value, &x, sizeof x);
    c.sync(mask, 10 + int(mode) * 2 + int(sizeof(T) == 8), [](Warp& w, uint32_t m) {
        for (auto a = m; a; a &= a - 1) {
            auto& d = w.lane[first_lane(a)];
            if (!(m & (1u << d.source)))
                throw std::logic_error("inactive shuffle source");
            d.result = w.lane[d.source].value;
        }
    });
    std::memcpy(&x, &l.result, sizeof x);
    return x;
}
} // namespace detail
inline uint32_t ballot_sync(uint32_t m, bool p) {
    return detail::vote(m, p, 2);
}
inline bool any_sync(uint32_t m, bool p) {
    return detail::vote(m, p, 3) != 0;
}
inline bool all_sync(uint32_t m, bool p) {
    return detail::vote(m, p, 4) != 0;
}
template <class T> T shfl_sync(uint32_t m, T x, unsigned src, unsigned width = 32) {
    return detail::shuffle(m, x, src, width, detail::Shuffle::index);
}
template <class T> T shfl_xor_sync(uint32_t m, T x, unsigned bit, unsigned width = 32) {
    return detail::shuffle(m, x, bit, width, detail::Shuffle::butterfly);
}
template <class T> T shfl_up_sync(uint32_t m, T x, unsigned delta, unsigned width = 32) {
    return detail::shuffle(m, x, delta, width, detail::Shuffle::up);
}
template <class T> T shfl_down_sync(uint32_t m, T x, unsigned delta, unsigned width = 32) {
    return detail::shuffle(m, x, delta, width, detail::Shuffle::down);
}

template <class T> T atomic_add(T* p, T x) {
    T old = *p;
    if constexpr (std::is_integral_v<T>) {
        using U = std::make_unsigned_t<T>;
        *p = detail::bits<T>(U(U(old) + U(x)));
    } else
        *p += x;
    return old;
}
template <class T> T atomic_max(T* p, T x) {
    T old = *p;
    if (old < x)
        *p = x;
    return old;
}
template <class T> T atomic_min(T* p, T x) {
    T old = *p;
    if (old > x)
        *p = x;
    return old;
}
template <class T> T atomic_exch(T* p, T x) {
    return std::exchange(*p, x);
}
template <class T> T atomic_cas(T* p, T compare, T x) {
    T old = *p;
    if (old == compare)
        *p = x;
    return old;
}
template <class T> T atomic_and(T* p, T x) {
    T old = *p;
    *p &= x;
    return old;
}
template <class T> T atomic_or(T* p, T x) {
    T old = *p;
    *p |= x;
    return old;
}
template <class T> T atomic_xor(T* p, T x) {
    T old = *p;
    *p ^= x;
    return old;
}

inline void cp_async_ca(void* dst, const void* src, size_t bytes, bool pred = true) {
    if (bytes != 4 && bytes != 8 && bytes != 16)
        throw std::invalid_argument("cp.async size");
    if (!dst || reinterpret_cast<uintptr_t>(dst) % bytes ||
        (pred && (!src || reinterpret_cast<uintptr_t>(src) % bytes)))
        throw std::invalid_argument("null or misaligned cp.async pointer");
    auto& c = detail::context();
    auto addr = reinterpret_cast<uintptr_t>(dst);
    c.check_smem_write(addr, bytes, c.id);
    auto& op = c.fiber().async.ops.emplace_back();
    ++c.inflight;
    op.dst = dst;
    op.addr = addr;
    op.bytes = bytes;
    if (pred)
        std::memcpy(op.data, src, bytes);
    else
        std::memset(op.data, 0, bytes);
    ++c.stats.copies;
}
inline void cp_async_cg_16(void* dst, const void* src, bool pred = true) {
    cp_async_ca(dst, src, 16, pred);
}
inline void cp_async_commit_group() {
    auto& a = detail::context().fiber().async;
    a.ends.push_back(a.ops.size());
}
inline void cp_async_wait_group(int n) {
    if (n < 0 || n > 7)
        throw std::invalid_argument("cp.async.wait_group count out of 0..7 range");
    auto& c = detail::context();
    c.fiber().async.wait(size_t(n), c.retired, c.id, c.inflight);
}
template <int N> void cp_async_wait_group() {
    static_assert(N >= 0 && N <= 7, "cp.async.wait_group count out of 0..7 range");
    cp_async_wait_group(N);
}
inline void cp_async_wait_all() {
    cp_async_commit_group();
    cp_async_wait_group<0>();
}

namespace detail {
// One wavefront per (at most) 128 bytes. Each bank serves one distinct word per
// pass: count the extra words over all banks, and the replays of the worst bank.
inline void banks(Warp& w, uint32_t mask, size_t bytes) {
    unsigned width = bytes <= 4 ? 32 : bytes <= 8 ? 16 : 8;
    for (unsigned base = 0; base < 32; base += width) {
        // A lane touches a bank at most once, so 32 ways suffice.
        uintptr_t words[32][32];
        unsigned ways[32]{}, max_ways = 0;
        for (unsigned i = base; i < base + width; ++i)
            if (mask & (1u << i)) {
                uintptr_t a = w.lane[i].address;
                for (uintptr_t word = a / 4; word <= (a + bytes - 1) / 4; ++word) {
                    auto& bank = words[word % 32];
                    auto& n = ways[word % 32];
                    if (std::find(bank, bank + n, word) != bank + n)
                        continue;
                    bank[n++] = word;
                    max_ways = (std::max)(max_ways, n);
                    cur->stats.total_bank_conflicts += n > 1;
                }
            }
        if (max_ways)
            cur->stats.wavefront_replays += max_ways - 1;
    }
}
template <unsigned S, bool Trans> void load(uint32_t (&d)[S], const void* row) {
    auto& c = context();
    if (c.warp().active != ~0u)
        throw std::logic_error("ldmatrix requires full warp");
    auto& l = c.warp().lane[c.lane()];
    l.address = reinterpret_cast<uintptr_t>(row);
    if (c.lane() < 8 * S && (!row || l.address % 16))
        throw std::invalid_argument("ldmatrix row alignment");
    l.dst = d;
    c.sync(~0u, 20 + S + int(Trans) * 5, [](Warp& w, uint32_t) {
        for (unsigned q = 0; q < 8 * S; ++q)
            cur->check_smem_read(w.lane[q].address, 16, cur->id & ~31u, ~0u);
        ++cur->stats.ldmatrix;
        banks(w, ~0u >> (32 - 8 * S), 16);
        for (unsigned s = 0; s < S; ++s) {
            auto element = [&](unsigned r, unsigned col) {
                uint16_t x;
                auto p = reinterpret_cast<const unsigned char*>(w.lane[8 * s + r].address);
                std::memcpy(&x, p + 2 * col, 2);
                return uint32_t(x);
            };
            for (unsigned i = 0; i < 32; ++i) {
                unsigned g = i / 4, j = 2 * (i % 4);
                auto dst = static_cast<uint32_t*>(w.lane[i].dst);
                if constexpr (Trans)
                    dst[s] = element(j, g) | (element(j + 1, g) << 16);
                else
                    dst[s] = element(g, j) | (element(g, j + 1) << 16);
            }
        }
    });
}
} // namespace detail
inline void check_warp_smem_access(const void* base, const void* ptr, size_t bytes,
                                   uint32_t mask = ~0u) {
    if (!bytes || bytes > 16 || (bytes & (bytes - 1)))
        throw std::invalid_argument("access width");
    auto b = reinterpret_cast<uintptr_t>(base), p = reinterpret_cast<uintptr_t>(ptr);
    if (!base || !ptr || p < b || p % bytes)
        throw std::invalid_argument("null, out-of-range or misaligned shared pointer");
    auto& c = detail::context();
    c.warp().lane[c.lane()].address = p - b;
    c.sync(mask, 32 + int(bytes), [bytes, b](auto& w, uint32_t m) {
        auto& ctx = *detail::cur;
        for (auto a = m; a; a &= a - 1) {
            unsigned i = detail::first_lane(a);
            ctx.check_smem_read(b + w.lane[i].address, bytes, (ctx.id & ~31u) + i, 0);
        }
        detail::banks(w, m, bytes);
    });
}
#define PTX_SIM_LOAD(S, SUFFIX, TRANS)                                                             \
    inline void ldmatrix_sync_m8n8_x##S##SUFFIX(uint32_t (&d)[S], const void* p) {                 \
        detail::load<S, TRANS>(d, p);                                                              \
    }
PTX_SIM_LOAD(1, _b16, false)
PTX_SIM_LOAD(2, _b16, false)
PTX_SIM_LOAD(4, _b16, false)
PTX_SIM_LOAD(1, _trans_b16, true)
PTX_SIM_LOAD(2, _trans_b16, true)
PTX_SIM_LOAD(4, _trans_b16, true)
#undef PTX_SIM_LOAD

namespace detail {
enum class Format { s8, u8, s4, u4, f16, bf16, e4m3, e5m2 };
template <Format F> auto scalar(uint32_t x) {
    if constexpr (F == Format::s8)
        return std::int8_t(unpack<true, 8>(x));
    if constexpr (F == Format::u8)
        return uint8_t(x);
    if constexpr (F == Format::s4)
        return std::int8_t(unpack<true, 4>(x));
    if constexpr (F == Format::u4)
        return uint8_t(x & 15);
    if constexpr (F == Format::f16)
        return fp16_to_f32(uint16_t(x));
    if constexpr (F == Format::bf16)
        return bf16_to_f32(uint16_t(x));
    if constexpr (F == Format::e4m3)
        return e4m3fn_to_f32(uint8_t(x));
    if constexpr (F == Format::e5m2)
        return e5m2_to_f32(uint8_t(x));
}

// Decode packed A and column-major B once per warp. Each pair of A registers
// covers the low and high eight rows at one common K offset.
template <unsigned K, Format A, Format B, bool Sat, class D, class C, unsigned R>
void mma(D (&d)[4], const uint32_t (&a)[R * 2], const uint32_t (&b)[R], const C (&c)[4]) {
    auto& ctx = context();
    auto& w = ctx.warp();
    if (w.active != ~0u)
        throw std::logic_error("mma requires full warp");
    unsigned i = ctx.lane();
    w.lane[i].dst = d;
    std::memcpy(w.lane[i].c, c, 16);
    std::memcpy(w.a[i], a, sizeof a);
    std::memcpy(w.b[i], b, sizeof b);
    constexpr int kind = 100 + int(A) * 32 + int(B) * 4 + 2 * int(Sat) + int(R == 2);
    ctx.sync(~0u, kind, [](Warp& warp, uint32_t) {
        ++cur->stats.mma;
        constexpr unsigned P = K / (4 * R);
        using X = decltype(scalar<A>(0));
        using Y = decltype(scalar<B>(0));
        X lhs[16][K];
        Y rhs[8][K];
        for (unsigned lane = 0; lane < 32; ++lane) {
            unsigned g = lane / 4, t = lane % 4;
            for (unsigned r = 0; r < R; ++r)
                for (unsigned j = 0; j < P; ++j) {
                    unsigned k = P * (4 * r + t) + j, shift = (32 / P) * j;
                    lhs[g][k] = scalar<A>(warp.a[lane][2 * r] >> shift);
                    lhs[g + 8][k] = scalar<A>(warp.a[lane][2 * r + 1] >> shift);
                    rhs[g][k] = scalar<B>(warp.b[lane][r] >> shift);
                }
        }
        for (unsigned m = 0; m < 16; ++m)
            for (unsigned n = 0; n < 8; ++n) {
                auto& out = warp.lane[4 * (m % 8) + n / 2];
                unsigned j = 2 * (m / 8) + n % 2;
                uint32_t result;
                if constexpr (std::is_same_v<X, float>) {
                    float sum = bits<float>(out.c[j]);
                    for (unsigned k = 0; k < K; ++k)
                        sum = std::fma(lhs[m][k], rhs[n][k], sum);
                    result = bits<uint32_t>(sum);
                } else {
                    int dot = 0;
                    for (unsigned k = 0; k < K; ++k)
                        dot += int(lhs[m][k]) * int(rhs[n][k]);
                    if constexpr (Sat) {
                        std::int64_t sum = std::int64_t(bits<int32_t>(out.c[j])) + dot;
                        result = uint32_t(std::clamp<std::int64_t>(sum, INT32_MIN, INT32_MAX));
                    } else
                        result = out.c[j] + uint32_t(dot);
                }
                std::memcpy(static_cast<unsigned char*>(out.dst) + 4 * j, &result, 4);
            }
    });
}
} // namespace detail

#define PTX_SIM_INT(K, A, B, R)                                                                    \
    inline void mma_sync_m16n8k##K##_row_col_s32_##A##_##B##_s32(                                  \
        uint32_t (&d)[4], const uint32_t (&a)[2 * R], const uint32_t (&b)[R],                      \
        const uint32_t (&c)[4]) {                                                                  \
        detail::mma<K, detail::Format::A, detail::Format::B, false>(d, a, b, c);                   \
    }                                                                                              \
    inline void mma_sync_m16n8k##K##_row_col_s32_##A##_##B##_s32_satfinite(                        \
        uint32_t (&d)[4], const uint32_t (&a)[2 * R], const uint32_t (&b)[R],                      \
        const uint32_t (&c)[4]) {                                                                  \
        detail::mma<K, detail::Format::A, detail::Format::B, true>(d, a, b, c);                    \
    }
PTX_SIM_INT(16, s8, s8, 1)
PTX_SIM_INT(16, s8, u8, 1)
PTX_SIM_INT(16, u8, s8, 1)
PTX_SIM_INT(16, u8, u8, 1)
PTX_SIM_INT(32, s8, s8, 2)
PTX_SIM_INT(32, s8, u8, 2)
PTX_SIM_INT(32, u8, s8, 2)
PTX_SIM_INT(32, u8, u8, 2)
PTX_SIM_INT(64, s4, s4, 2)
PTX_SIM_INT(64, s4, u4, 2)
PTX_SIM_INT(64, u4, s4, 2)
PTX_SIM_INT(64, u4, u4, 2)
#undef PTX_SIM_INT

#define PTX_SIM_FLOAT(K, A, B)                                                                     \
    template <class D, class C>                                                                    \
    inline void mma_sync_m16n8k##K##_row_col_f32_##A##_##B##_f32(                                  \
        D(&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const C(&c)[4]) {                \
        static_assert(std::is_same_v<D, float> || std::is_same_v<D, uint32_t>);                    \
        static_assert(std::is_same_v<C, float> || std::is_same_v<C, uint32_t>);                    \
        detail::mma<K, detail::Format::A, detail::Format::B, false>(d, a, b, c);                   \
    }
PTX_SIM_FLOAT(16, f16, f16)
PTX_SIM_FLOAT(16, bf16, bf16)
PTX_SIM_FLOAT(32, e4m3, e4m3)
PTX_SIM_FLOAT(32, e4m3, e5m2)
PTX_SIM_FLOAT(32, e5m2, e4m3)
PTX_SIM_FLOAT(32, e5m2, e5m2)
#undef PTX_SIM_FLOAT
} // namespace ptx_sim
