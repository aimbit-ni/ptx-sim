// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Nikolaos Ioannidis
// Independent clean-room simulator; not affiliated with or endorsed by NVIDIA Corporation.
#pragma once

// Use unqualified CUDA builtins inside a PTX_SIM_DEVICE function with
// "using namespace ptx_sim". Pass shared storage from the launch wrapper.
#if defined(PTX_SIM) || (!defined(__CUDACC__) && !defined(__CUDA__))
#include "ptx_sim.hpp"
#define PTX_SIM_DEVICE inline
#else
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "ptx-sim bridge requires sm_80 or newer"
#endif
#define PTX_SIM_DEVICE __device__ __forceinline__
namespace ptx_sim {
PTX_SIM_DEVICE uint32_t activemask() {
    return __activemask();
}
// Shared-memory hazards and bank conflicts are modeled by the simulator only.
PTX_SIM_DEVICE void check_warp_smem_access(const void*, const void*, size_t, uint32_t = ~0u) {}
PTX_SIM_DEVICE uint32_t ballot_sync(uint32_t m, bool p) {
    return __ballot_sync(m, p);
}
PTX_SIM_DEVICE bool any_sync(uint32_t m, bool p) {
    return __any_sync(m, p);
}
PTX_SIM_DEVICE bool all_sync(uint32_t m, bool p) {
    return __all_sync(m, p);
}
#define PTX_BRIDGE_SHFL(NAME)                                                                      \
    template <class T> PTX_SIM_DEVICE T NAME(uint32_t m, T v, unsigned i, unsigned width = 32) {   \
        static_assert(std::is_trivially_copyable_v<T> && (sizeof(T) == 4 || sizeof(T) == 8));      \
        uint32_t words[sizeof(T) / 4];                                                             \
        memcpy(words, &v, sizeof v);                                                               \
        for (auto& x : words)                                                                      \
            x = __##NAME(m, x, i, width);                                                          \
        memcpy(&v, words, sizeof v);                                                               \
        return v;                                                                                  \
    }
PTX_BRIDGE_SHFL(shfl_sync)
PTX_BRIDGE_SHFL(shfl_up_sync)
PTX_BRIDGE_SHFL(shfl_down_sync)
PTX_BRIDGE_SHFL(shfl_xor_sync)
#undef PTX_BRIDGE_SHFL
// CUDA declares 64-bit atomics on (unsigned) long long, while LP64 Linux defines
// uint64_t as unsigned long. Only min and max depend on the sign.
template <class T, bool Ordered>
using atomic_word = std::conditional_t<
    std::is_integral_v<T> && sizeof(T) == 8 && sizeof(unsigned long long) == 8,
    std::conditional_t<Ordered && std::is_signed_v<T>, long long, unsigned long long>, T>;
#define PTX_BRIDGE_ATOM(NAME, OP, ORDERED)                                                         \
    template <class T> PTX_SIM_DEVICE T atomic_##NAME(T* p, T x) {                                 \
        using W = atomic_word<T, ORDERED>;                                                         \
        return T(atomic##OP(reinterpret_cast<W*>(p), W(x)));                                       \
    }
PTX_BRIDGE_ATOM(add, Add, false)
PTX_BRIDGE_ATOM(max, Max, true)
PTX_BRIDGE_ATOM(min, Min, true)
PTX_BRIDGE_ATOM(exch, Exch, false)
PTX_BRIDGE_ATOM(and, And, false)
PTX_BRIDGE_ATOM(or, Or, false)
PTX_BRIDGE_ATOM(xor, Xor, false)
#undef PTX_BRIDGE_ATOM
template <class T> PTX_SIM_DEVICE T atomic_cas(T* p, T v, T x) {
    using W = atomic_word<T, false>;
    return T(atomicCAS(reinterpret_cast<W*>(p), W(v), W(x)));
}

// Same bits as the simulator's decoder, including signed zero and NaN payloads.
template <unsigned E, unsigned M, bool Finite = false>
PTX_SIM_DEVICE float decode_f32(uint32_t x) {
    constexpr unsigned maxExp = (1u << E) - 1, bias = maxExp / 2;
    uint32_t sign = (x >> (E + M)) << 31, mant = x & ((1u << M) - 1), exp = (x >> M) & maxExp;
    if (exp == maxExp && (!Finite || mant == (1u << M) - 1))
        return __uint_as_float(sign | 0x7f800000u | (mant << (23 - M)));
    if (!exp) {
        if (!mant)
            return __uint_as_float(sign);
        float sub = ldexpf(float(mant), 1 - int(bias) - int(M));
        return sign ? -sub : sub;
    }
    return __uint_as_float(sign | ((exp + 127 - bias) << 23) | (mant << (23 - M)));
}
PTX_SIM_DEVICE float fp16_to_f32(uint16_t x) {
    return decode_f32<5, 10>(x);
}
PTX_SIM_DEVICE float bf16_to_f32(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}
PTX_SIM_DEVICE float e4m3fn_to_f32(uint8_t x) {
    return decode_f32<4, 3, true>(x);
}
PTX_SIM_DEVICE float e5m2_to_f32(uint8_t x) {
    return decode_f32<5, 2>(x);
}

PTX_SIM_DEVICE void cp_async_cg_16(void* d, const void* s, bool pred = true) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(
                     unsigned(__cvta_generic_to_shared(d))),
                 "l"(s), "r"(pred ? 16 : 0)
                 : "memory");
}
template <int Bytes> PTX_SIM_DEVICE void issue_ca(void* d, const void* s, bool pred) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;" ::"r"(
                     unsigned(__cvta_generic_to_shared(d))),
                 "l"(s), "n"(Bytes), "r"(pred ? Bytes : 0)
                 : "memory");
}
PTX_SIM_DEVICE void cp_async_ca(void* d, const void* s, size_t bytes, bool pred = true) {
    switch (bytes) {
    case 4:
        issue_ca<4>(d, s, pred);
        break;
    case 8:
        issue_ca<8>(d, s, pred);
        break;
    case 16:
        issue_ca<16>(d, s, pred);
        break;
    default:
        asm volatile("trap;");
    }
}
PTX_SIM_DEVICE void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> PTX_SIM_DEVICE void cp_async_wait_group() {
    static_assert(N >= 0 && N <= 7);
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
PTX_SIM_DEVICE void cp_async_wait_group(int n) {
    switch (n) {
    case 0:
        return cp_async_wait_group<0>();
    case 1:
        return cp_async_wait_group<1>();
    case 2:
        return cp_async_wait_group<2>();
    case 3:
        return cp_async_wait_group<3>();
    case 4:
        return cp_async_wait_group<4>();
    case 5:
        return cp_async_wait_group<5>();
    case 6:
        return cp_async_wait_group<6>();
    case 7:
        return cp_async_wait_group<7>();
    default:
        asm volatile("trap;");
    }
}
PTX_SIM_DEVICE void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;" ::: "memory");
}
#define PTX_BRIDGE_LOAD(S, SUFFIX, TRANS, REGS, ...)                                               \
    PTX_SIM_DEVICE void ldmatrix_sync_m8n8_x##S##SUFFIX(uint32_t (&d)[S], const void* row) {       \
        asm volatile("ldmatrix.sync.aligned.m8n8.x" #S TRANS ".shared.b16 " REGS ", [%" #S "];"    \
                     : __VA_ARGS__                                                                 \
                     : "r"(unsigned(__cvta_generic_to_shared(row)))                                \
                     : "memory");                                                                  \
    }
#define PTX_BRIDGE_LOADS(SUFFIX, TRANS)                                                            \
    PTX_BRIDGE_LOAD(1, SUFFIX, TRANS, "{%0}", "=r"(d[0]))                                          \
    PTX_BRIDGE_LOAD(2, SUFFIX, TRANS, "{%0,%1}", "=r"(d[0]), "=r"(d[1]))                           \
    PTX_BRIDGE_LOAD(4, SUFFIX, TRANS, "{%0,%1,%2,%3}", "=r"(d[0]), "=r"(d[1]), "=r"(d[2]),         \
                    "=r"(d[3]))
PTX_BRIDGE_LOADS(_b16, "")
PTX_BRIDGE_LOADS(_trans_b16, ".trans")
#undef PTX_BRIDGE_LOADS
#undef PTX_BRIDGE_LOAD

#define PTX_BRIDGE_I(K, A, B, R, SUFFIX, SAT)                                                      \
    PTX_SIM_DEVICE void mma_sync_m16n8k##K##_row_col_s32_##A##_##B##_s32##SUFFIX(                  \
        uint32_t (&d)[4], const uint32_t (&a)[R * 2], const uint32_t (&b)[R],                      \
        const uint32_t (&c)[4]) {                                                                  \
        if constexpr (R == 1) {                                                                    \
            asm volatile("mma.sync.aligned.m16n8k" #K ".row.col" SAT ".s32." #A "." #B ".s32 "     \
                         "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%8,%9,%10};"                              \
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])                          \
                         : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(c[0]), "r"(c[1]), "r"(c[2]),       \
                           "r"(c[3]));                                                             \
        } else {                                                                                   \
            asm volatile("mma.sync.aligned.m16n8k" #K ".row.col" SAT ".s32." #A "." #B ".s32 "     \
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"                  \
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])                          \
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),       \
                           "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));                            \
        }                                                                                          \
    }
#define PTX_BRIDGE_INTS(K, A, B, R)                                                                \
    PTX_BRIDGE_I(K, A, B, R, , "")                                                                 \
    PTX_BRIDGE_I(K, A, B, R, _satfinite, ".satfinite")
PTX_BRIDGE_INTS(16, s8, s8, 1)
PTX_BRIDGE_INTS(16, s8, u8, 1)
PTX_BRIDGE_INTS(16, u8, s8, 1)
PTX_BRIDGE_INTS(16, u8, u8, 1)
PTX_BRIDGE_INTS(32, s8, s8, 2)
PTX_BRIDGE_INTS(32, s8, u8, 2)
PTX_BRIDGE_INTS(32, u8, s8, 2)
PTX_BRIDGE_INTS(32, u8, u8, 2)
PTX_BRIDGE_INTS(64, s4, s4, 2)
PTX_BRIDGE_INTS(64, s4, u4, 2)
PTX_BRIDGE_INTS(64, u4, s4, 2)
PTX_BRIDGE_INTS(64, u4, u4, 2)
#undef PTX_BRIDGE_INTS
#undef PTX_BRIDGE_I

#define PTX_BRIDGE_F(K, A, B)                                                                      \
    template <class D, class C>                                                                    \
    PTX_SIM_DEVICE void mma_sync_m16n8k##K##_row_col_f32_##A##_##B##_f32(                          \
        D(&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const C(&c)[4]) {                \
        static_assert(std::is_same_v<D, float> || std::is_same_v<D, uint32_t>);                    \
        static_assert(std::is_same_v<C, float> || std::is_same_v<C, uint32_t>);                    \
        float input[4], output[4];                                                                 \
        memcpy(input, c, 16);                                                                      \
        asm volatile("mma.sync.aligned.m16n8k" #K ".row.col.f32." #A "." #B ".f32 "                \
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"                      \
                     : "=f"(output[0]), "=f"(output[1]), "=f"(output[2]), "=f"(output[3])          \
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),           \
                       "f"(input[0]), "f"(input[1]), "f"(input[2]), "f"(input[3]));                \
        memcpy(d, output, 16);                                                                     \
    }
PTX_BRIDGE_F(16, f16, f16)
PTX_BRIDGE_F(16, bf16, bf16)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
PTX_BRIDGE_F(32, e4m3, e4m3)
PTX_BRIDGE_F(32, e4m3, e5m2)
PTX_BRIDGE_F(32, e5m2, e4m3)
PTX_BRIDGE_F(32, e5m2, e5m2)
#endif
#undef PTX_BRIDGE_F

#define PTX_BRIDGE_DP(A, B, T)                                                                     \
    PTX_SIM_DEVICE T dp4a_##A##_##B(uint32_t a, uint32_t b, T c = 0) {                             \
        T d;                                                                                       \
        asm("dp4a." #A "." #B " %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));                 \
        return d;                                                                                  \
    }
PTX_BRIDGE_DP(s32, s32, int32_t)
PTX_BRIDGE_DP(s32, u32, int32_t)
PTX_BRIDGE_DP(u32, s32, int32_t)
PTX_BRIDGE_DP(u32, u32, uint32_t)
#undef PTX_BRIDGE_DP
PTX_SIM_DEVICE int32_t dp4a(uint32_t a, uint32_t b, int32_t c = 0) {
    return dp4a_s32_s32(a, b, c);
}
PTX_SIM_DEVICE uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t d;
    asm("prmt.b32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
    return d;
}
template <uint8_t Imm> PTX_SIM_DEVICE uint32_t lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0,%1,%2,%3,%4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(int(Imm)));
    return d;
}
PTX_SIM_DEVICE uint32_t lop3_ca(uint32_t a, uint32_t b, uint32_t c) {
    return lop3_b32<0xca>(a, b, c);
}
PTX_SIM_DEVICE uint32_t funnelshift_l(uint32_t a, uint32_t b, unsigned s) {
    return __funnelshift_l(a, b, s);
}
PTX_SIM_DEVICE uint32_t funnelshift_r(uint32_t a, uint32_t b, unsigned s) {
    return __funnelshift_r(a, b, s);
}
PTX_SIM_DEVICE uint64_t add_cc_addc(uint32_t al, uint32_t ah, uint32_t bl, uint32_t bh) {
    return ((uint64_t(ah) << 32) | al) + ((uint64_t(bh) << 32) | bl);
}
PTX_SIM_DEVICE uint64_t sub_cc_subc(uint32_t al, uint32_t ah, uint32_t bl, uint32_t bh) {
    return ((uint64_t(ah) << 32) | al) - ((uint64_t(bh) << 32) | bl);
}
} // namespace ptx_sim
#endif
