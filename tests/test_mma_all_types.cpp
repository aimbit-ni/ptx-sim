// SPDX-License-Identifier: MIT
#include <ptx_sim/ptx_sim.hpp>
using namespace ptx_sim;
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr))                                                                               \
            throw std::runtime_error(#expr);                                                       \
    } while (false)

// Pack from matrix coordinates. The reference product never reads a fragment.
template <unsigned K, unsigned Bits, class Sample, unsigned R>
void pack(uint32_t (&a)[R * 2], uint32_t (&b)[R], Sample sample) {
    constexpr unsigned P = 32 / Bits;
    static_assert(K == 4 * P * R);
    unsigned l = threadIdx.x;
    for (unsigned k = 0; k < K; ++k) {
        if ((k / P) % 4 != l % 4)
            continue;
        unsigned r = k / (4 * P), shift = Bits * (k % P);
        for (unsigned row = l / 4; row < 16; row += 8)
            a[2 * r + row / 8] |= sample(row, k, false) << shift;
        b[r] |= sample(l / 4, k, true) << shift;
    }
}
template <unsigned K, unsigned Bits, class Op>
void integer(Simulator& sim, bool sa, bool sb, bool sat, Op op) {
    constexpr unsigned R = K * Bits / 128;
    auto sample = [](unsigned i, unsigned k, bool right) {
        return ((right ? 19u : 7u) * i + k * (right ? 5u : 11u) + k / 3 + i * k + 13u) &
               ((1u << Bits) - 1);
    };
    auto value = [&](unsigned i, unsigned k, bool right) {
        int x = int(sample(i, k, right));
        return (right ? sb : sa) && x >= (1 << (Bits - 1)) ? x - (1 << Bits) : x;
    };
    sim.launch(1, 32, [&] {
        uint32_t a[2 * R]{}, b[R]{}, d[4]{0, 17, 0x7fffffffu, 0x80000000u};
        pack<K, Bits>(a, b, sample);
        op(d, a, b, d);
        for (unsigned j = 0; j < 4; ++j) {
            int32_t initial[4] = {0, 17, INT32_MAX, INT32_MIN};
            std::int64_t ref = initial[j];
            unsigned m = threadIdx.x / 4 + 8 * (j / 2), n = 2 * (threadIdx.x % 4) + j % 2;
            for (unsigned k = 0; k < K; ++k)
                ref += value(m, k, false) * value(n, k, true);
            if (sat)
                ref = std::clamp<std::int64_t>(ref, INT32_MIN, INT32_MAX);
            CHECK(d[j] == uint32_t(ref));
        }
    });
}
struct Encoding {
    uint32_t one, neg, half;
    float tiny;
};
template <unsigned K, class Op> void floating(Simulator& sim, Encoding x, Encoding y, Op op) {
    auto index = [](unsigned i, unsigned k, bool right) {
        return (i * 3 + k * (right ? 3 : 1) + i * k + k / 5 + right) % 5;
    };
    auto sample = [&](unsigned i, unsigned k, bool right) {
        auto e = right ? y : x;
        uint32_t words[] = {0, e.one, e.neg, e.half, 1};
        return words[index(i, k, right)];
    };
    auto value = [&](unsigned i, unsigned k, bool right) {
        float values[] = {0, 1, -1, 0.5f, right ? y.tiny : x.tiny};
        return values[index(i, k, right)];
    };
    sim.launch(1, 32, [&] {
        uint32_t a[4]{}, b[2]{}, raw[4]{};
        float c[4] = {0, 1, -2, 3}, d[4]{};
        pack<K, 256 / K>(a, b, sample);
        op(d, a, b, c);
        std::memcpy(raw, c, 16);
        op(raw, a, b, raw);
        CHECK(std::memcmp(raw, d, 16) == 0);
        for (unsigned j = 0; j < 4; ++j) {
            float ref = c[j];
            unsigned m = threadIdx.x / 4 + 8 * (j / 2), n = 2 * (threadIdx.x % 4) + j % 2;
            for (unsigned k = 0; k < K; ++k)
                ref = std::fma(value(m, k, false), value(n, k, true), ref);
            CHECK(d[j] == ref);
        }
    });
}
#define INT_CASE(K, W, A, B, SA, SB)                                                               \
    integer<K, W>(sim, SA, SB, false, mma_sync_m16n8k##K##_row_col_s32_##A##_##B##_s32);           \
    integer<K, W>(sim, SA, SB, true, mma_sync_m16n8k##K##_row_col_s32_##A##_##B##_s32_satfinite)
#define FP_CASE(K, A, B)                                                                           \
    floating<K>(sim, A, B, [](auto& d, auto& a, auto& b, auto& c) {                                \
        mma_sync_m16n8k##K##_row_col_f32_##A##_##B##_f32(d, a, b, c);                              \
    })

int main() {
    Simulator sim;
    INT_CASE(16, 8, s8, s8, true, true);
    INT_CASE(16, 8, s8, u8, true, false);
    INT_CASE(16, 8, u8, s8, false, true);
    INT_CASE(16, 8, u8, u8, false, false);
    INT_CASE(32, 8, s8, s8, true, true);
    INT_CASE(32, 8, s8, u8, true, false);
    INT_CASE(32, 8, u8, s8, false, true);
    INT_CASE(32, 8, u8, u8, false, false);
    INT_CASE(64, 4, s4, s4, true, true);
    INT_CASE(64, 4, s4, u4, true, false);
    INT_CASE(64, 4, u4, s4, false, true);
    INT_CASE(64, 4, u4, u4, false, false);
    Encoding f16{0x3c00, 0xbc00, 0x3800, 0x1p-24f}, bf16{0x3f80, 0xbf80, 0x3f00, 0x1p-133f};
    Encoding e4m3{0x38, 0xb8, 0x30, 0x1p-9f}, e5m2{0x3c, 0xbc, 0x38, 0x1p-16f};
    FP_CASE(16, f16, f16);
    FP_CASE(16, bf16, bf16);
    FP_CASE(32, e4m3, e4m3);
    FP_CASE(32, e4m3, e5m2);
    FP_CASE(32, e5m2, e4m3);
    FP_CASE(32, e5m2, e5m2);
    CHECK(sim.stats().mma == 36);
    CHECK(std::signbit(fp16_to_f32(0x8000)) && fp16_to_f32(0x8001) == -0x1p-24f);
    CHECK(fp16_to_f32(0x7bff) == 65504 && std::isinf(fp16_to_f32(0xfc00)));
    CHECK(std::isnan(fp16_to_f32(0x7e01)) && bf16_to_f32(1) == 0x1p-133f);
    CHECK(bf16_to_f32(0xc000) == -2 && std::isnan(bf16_to_f32(0x7fc0)));
    CHECK(e4m3fn_to_f32(0x7e) == 448 && e4m3fn_to_f32(0xfe) == -448);
    CHECK(std::isnan(e4m3fn_to_f32(0x7f)) && std::isnan(e4m3fn_to_f32(0xff)));
    CHECK(e4m3fn_to_f32(1) == 0x1p-9f && e5m2_to_f32(1) == 0x1p-16f);
    CHECK(std::isinf(e5m2_to_f32(0x7c)) && std::isnan(e5m2_to_f32(0xfd)));
    CHECK(dp4a(0x80ff0203, 0x0102ff01, 5) == -124);
    CHECK(dp4a_s32_u32(255, 255) == -255 && dp4a_u32_s32(255, 255) == -255);
    CHECK(dp4a_u32_u32(~0u, ~0u) == 4 * 255 * 255);
    CHECK(prmt_b32(0x807fff00, 0x008001ff, 0xfb98) == 0x00ffff00);
    CHECK(prmt_b32(0x03020100, 0x07060504, 0x2745) == 0x02070405);
    CHECK(lop3_ca(0xff00, 0x1234, 0xabcd) == 0x12cd);
    CHECK(lop3_b32<0x96>(0xf0, 0xcc, 0xaa) == 0x96);
    CHECK(lop3_b32<0x81>(0xf0, 0xcc, 0xaa) == 0xffffff81u);
    CHECK(funnelshift_l(0x89000000, 0x12345678, 8) == 0x34567889);
    CHECK(funnelshift_r(0x12345678, 0x89, 40) == 0x89123456);
    CHECK(add_cc_addc(~0u, 2, 1, 4) == (7ull << 32));
    CHECK(sub_cc_subc(0, 7, 1, 4) == 0x2ffffffffull);
}
