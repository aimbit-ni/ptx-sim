# ptx-sim

[![CI](https://github.com/aimbit-ni/ptx-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/aimbit-ni/ptx-sim/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-32689b)](CMakeLists.txt)
[![Lean 4](https://img.shields.io/badge/Lean_4-verified-227c69)](https://github.com/aimbit-ni/math/tree/main/entries/ptx-sim-verification)
[![MIT](https://img.shields.io/badge/license-MIT-7258aa)](LICENSE)

**Debug a Tensor Core kernel on your laptop.** Run the C++ body of a warp,
inspect registers in a debugger and test the shared-memory pipeline in CPU CI.
One C++17 header. No GPU, CUDA toolkit or third-party library required on the host.

![INT8 tile from global memory through a swizzled shared tile and warp registers to INT32 results](assets/header.svg)

## See a bank conflict disappear

```sh
c++ -O2 -std=c++17 -pthread -Iinclude examples/01_bank_conflict_detective.cpp -o detective
./detective
```

```text
row-major    64 bank conflicts
XOR          0 bank conflicts
All 128 accumulator values match.
```

Eight lanes supply eight 16-byte rows per wavefront. At a 32-byte stride,
rows 0 and 4 hit the same four banks. Store and load half `h` of row `r` at
`h ^ ((r >> 2) & 1)` to spread the reads across all 32 banks.
[Compare the layouts](examples/01_bank_conflict_detective.cpp) or follow a
[double-buffered INT8 GEMM](examples/03_ampere_int8_gemm.cpp) through ragged edges.

## A wait is observable

```cpp
#include <ptx_sim/ptx_sim.hpp>
#include <cstdio>

int main() {
    using namespace ptx_sim;
    Simulator sim;
    alignas(16) uint32_t src[32][4]{}, tile[32][4]{};
    sim.launch(1, 32, [&] {
        unsigned i = threadIdx.x;
        src[i][0] = i + 1;
        cp_async_cg_16(tile[i], src[i]);
        cp_async_commit_group();
        unsigned before = tile[i][0];
        cp_async_wait_group<0>();
        __syncthreads();
        if (i == 0)
            std::printf("before %u, peer after %u\n", before, tile[31][0]);
    });
    return sim.stats().copies == 32 ? 0 : 1;
}
```

This prints `before 0, peer after 32`. Issue captures the source bytes. Commit
seals a per-thread group. Waiting retires the oldest committed groups until
at most N remain. A CTA barrier alone never retires a copy. `wait_all` commits
and drains. [Try the error cases](examples/02_cp_async_race_catcher.cpp).

## Build and integrate

```sh
make test      # Release, three tests and three examples
make san       # ASan + UBSan, the same six programs
make examples  # run only the examples
```

Copy [ptx_sim.hpp](include/ptx_sim/ptx_sim.hpp) or use CMake 3.20+ with an
existing application target named `app`.

```cmake
# SPDX-License-Identifier: MIT
include(FetchContent)
FetchContent_Declare(ptx_sim
    GIT_REPOSITORY https://github.com/aimbit-ni/ptx-sim.git
    GIT_TAG v0.2.1)
FetchContent_MakeAvailable(ptx_sim)
target_link_libraries(app PRIVATE ptx_sim::ptx_sim)
```

For an installed package, set `PREFIX` to an install directory, then run
`cmake -S . -B build` and `cmake --install build --prefix "$PREFIX"`. Use
`find_package(ptx_sim 0.2 CONFIG REQUIRED)` and the same target. Set
`CMAKE_PREFIX_PATH` to the install prefix if needed. The options
`PTX_SIM_BUILD_TESTS` and `PTX_SIM_BUILD_EXAMPLES` default off in subprojects.
`PTX_SIM_ENABLE_SANITIZERS=ON` enables both sanitizers with recovery disabled.

### One kernel, two builds

Include [cuda_bridge.cuh](include/ptx_sim/cuda_bridge.cuh), mark the shared
function `PTX_SIM_DEVICE`, and use unqualified CUDA builtins with
`using namespace ptx_sim;`. Pass shared storage from the launch wrapper.
The [90-line example](examples/03_ampere_int8_gemm.cpp) includes both wrappers.

```sh
c++ -std=c++17 -O2 -pthread -DPTX_SIM -Iinclude examples/03_ampere_int8_gemm.cpp -o gemm
./gemm
nvcc -std=c++17 -arch=sm_80 -Iinclude -x cu -c examples/03_ampere_int8_gemm.cpp -o gemm.o
```

The device build emits a kernel object. Use `sm_89` or later for FP8. Supply
valid, aligned device addresses and a group wait immediate from 0 to 7.
Host-only instrumentation and exception diagnostics stay outside device code.

The bridge also provides `activemask`, the decoders `fp16_to_f32`,
`bf16_to_f32`, `e4m3fn_to_f32` and `e5m2_to_f32`, and 64-bit integer atomics
on LP64 Linux. `check_warp_smem_access` compiles to a zero-cost no-op there,
so probes can stay in shared kernels.

## Instruction matrix

| Family | Host operations and formats |
|---|---|
| Launch | `Simulator::launch(grid, block, callable)`, `dim3`, `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, up to 1,024 threads per CTA, `Simulator::set_schedule(Schedule::{fifo, reverse, round_robin_warps})` |
| Synchronization and votes | `__syncthreads`, `__syncwarp`, `activemask`, `ballot_sync`, `any_sync`, `all_sync`. Strict `sm_70+` masks: on a partial tail warp, pass `activemask()` instead of `~0u` |
| Shuffles | `shfl_sync`, `shfl_xor_sync`, `shfl_up_sync`, `shfl_down_sync` on 32/64-bit trivially copyable values, power-of-two widths up to 32 |
| Shared atomics | `atomic_add`, `atomic_max`, `atomic_min`, `atomic_exch`, `atomic_cas`, `atomic_and`, `atomic_or`, `atomic_xor` return the previous value |
| `cp.async` | `cp_async_ca` (4/8/16 bytes), `cp_async_cg_16`, predicate zero-fill, `cp_async_commit_group`, `cp_async_wait_group(N)` or `<N>()` with N in `0..7`, `cp_async_wait_all` |
| Shared banks | `check_warp_smem_access(base, ptr, bytes, mask)` for 1/2/4/8/16 bytes with null, range and alignment checks, 32 banks, identical-word broadcasts, `bank_conflicts()` (`total_bank_conflicts`) and `wavefront_replays()` |
| `ldmatrix.sync.aligned.m8n8` | x1, x2 and x4, both b16 and trans.b16. Lanes 0 through 8S−1 supply 16-byte-aligned rows |
| `mma.sync` sm_80 INT8 | m16n8k16 and m16n8k32, all signed/unsigned pairs, wrapping or saturating S32 |
| `mma.sync` sm_80 INT4 | m16n8k64, all signed/unsigned pairs (`s4`/`u4`), wrapping or saturating S32 |
| `mma.sync` sm_80 floating | m16n8k16, F16×F16 and BF16×BF16, F32 accumulation |
| `mma.sync` sm_89 floating | m16n8k32, all E4M3FN/E5M2 pairs, F32 accumulation |
| Decoders | `fp16_to_f32`, `bf16_to_f32`, `e4m3fn_to_f32`, `e5m2_to_f32` |
| Packed arithmetic | `dp4a_{s32,u32}_{s32,u32}`, signed `dp4a` alias, `prmt_b32`, `lop3_b32<Imm8>`, `lop3_ca`, `funnelshift_l/r`, `add_cc_addc`, `sub_cc_subc` |

For example, call `mma_sync_m16n8k32_row_col_s32_s8_u8_s32(d,a,b,c)`.
Append `_satfinite` for saturation. A and B use packed 32-bit registers,
with B indexed by column then K. C and D may alias. Floating accumulators
accept floats or their raw 32-bit representations. See the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
and CUTLASS [SM80](https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_traits_sm80.hpp)
and [SM89](https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_traits_sm89.hpp) traits.

## What the simulator checks

- The scheduler runs one lane at a time in a deterministic order. `set_schedule`
  picks the order in which lanes start a CTA and leave `__syncthreads`: `fifo`
  (default), `reverse` or `round_robin_warps`. Running a kernel under all three
  helps expose code that depends on lane order.
- Divergent rendezvous, inactive shuffle sources and outstanding copies at CTA
  exit raise `std::logic_error`. So does a collective mask that names lanes
  missing from an incomplete warp, the strict reading of the `sm_70+` rules.
  `activemask()` returns the lanes that exist in the warp. It does not track
  divergent control flow.
- `ldmatrix` and `check_warp_smem_access` raise `std::logic_error` when they read
  a `cp.async` target that is still in flight, or one that another thread wrote
  and no barrier has published. `__syncthreads` publishes to the CTA and
  `__syncwarp` to the lanes in its mask, provided the writer is one of them. A
  `cp_async` that overlaps any copy in flight, or an unpublished copy of another
  thread, is rejected as well. Chained partial-mask `__syncwarp` barriers are
  flagged conservatively, even if they order the read.
- Misaligned copies or active matrix rows raise `std::invalid_argument`, as do
  null, out-of-range or misaligned probes. A false copy predicate ignores the source.
- `cp_async_wait_group` enforces the PTX `0..7` bound on both host and device. The
  template form rejects other counts with a `static_assert`. The runtime form raises
  `std::invalid_argument` on the host and traps on the device.
- `stats()` accumulates `ctas`, `barriers` (CTA and warp), `mma`, `ldmatrix`,
  `copies`, `total_bank_conflicts` and `wavefront_replays`. Use `reset_stats()`
  between measurements. For matrix loads and explicit probes,
  `total_bank_conflicts` counts additional distinct words over all banks, while
  `wavefront_replays` counts the additional passes of the worst bank in each
  wavefront. The row-major load above has 16 conflicts but one replay per
  wavefront. As in Nsight Compute's N-way metric, a conflict-free access takes a
  single pass. The counts are not calibrated against hardware counters.
  Ordinary C++ memory accesses are invisible.
- Integer products are bit-exact for the modeled arithmetic. Floating formats
  decode to binary32 and accumulate with sequential `std::fma`. GPU rounding
  trees, scheduling, cache timing and arbitrary data races are outside the model.
- POSIX uses pooled 64 KiB stacks. Windows uses Fibers. ASan or
  `-DPTX_SIM_USE_STD_THREAD` selects native threads with synchronized handoffs.
  Use consistent flags across translation units, keep large buffers off lane
  stacks, and allow one host thread per lane on the thread backend.

## Case study · MultiFloat

A Lean audit identified a rounding overflow fixed upstream in
[srose69/mf@ef4ab5e](https://github.com/srose69/mf/commit/ef4ab5e).
In a separate integration test on an Apple M1 Max, a dual-target Ampere
MultiFloat GEMM ran **13,260 times and matched 25,958,988 (25.96M) exact
128-bit outputs**. The simulator counted 10,216,704 warp MMA operations,
11,238,208 matrix loads and zero matrix-load bank conflicts. This external
suite uses the [MultiFloat sources](https://zenodo.org/records/25727245).
The six bundled programs run independently of it.

[Formal verification in Lean 4](https://github.com/aimbit-ni/math/tree/main/entries/ptx-sim-verification) holds over 600 proofs in stock Lean 4 with zero external imports. They cover Tensor Core fragment bijections, XOR bank swizzles and replay counters,
PTX `shfl.sync` 5-bit `b[4:0]` semantics, integer dot-product bounds, small-float decoders, `cp.async` group queues,
shared-memory hazard detection, double-buffered pipelines, and incomplete-warp masks.
The proofs cover mathematical models. Tests connect those models to the C++ implementation.

| If you need to… | Start with |
|---|---|
| Inspect individual lane registers and copy visibility in a C++ CPU test | **ptx-sim** |
| Study cycle-level GPU architecture and performance | [GPGPU-Sim](https://github.com/gpgpu-sim/gpgpu-sim_distribution) |
| Investigate device-specific floating-point MMA arithmetic | [MMA-Sim](https://github.com/microsoft/MMA-Sim) |
| Diagnose memory and synchronization errors on a CUDA device | [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) |

## Citation

Metadata is available in [CITATION.cff](CITATION.cff) (or via GitHub's *Cite this repository* panel):

```bibtex
@software{ioannidis2026ptxsim,
  author  = {Ioannidis, Nikolaos},
  title   = {ptx-sim: Header-Only C++17 Simulator for NVIDIA PTX Warp Collectives, Async Copies, and Tensor Core Kernels},
  year    = {2026},
  version = {0.2.1},
  url     = {https://github.com/aimbit-ni/ptx-sim},
  license = {MIT}
}
```

## Status & License

Released under the [MIT License](LICENSE). Shared as-is from local kernel research, without maintenance guarantees; issues and pull requests are not actively monitored.

## Trademark Notice

NVIDIA, CUDA, PTX, GeForce, RTX, Ampere, Ada Lovelace, Hopper, and Tensor Core are trademarks and/or registered trademarks of NVIDIA Corporation. `ptx-sim` is an independent, clean-room open-source specification simulator and is not affiliated with, endorsed by, or sponsored by NVIDIA Corporation.
