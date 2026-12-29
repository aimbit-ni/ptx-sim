# Where does each register go?

[PtxLayoutVerify.lean](PtxLayoutVerify.lean) contains 19 theorems in
`PtxSim.Formal`. They use only stock Lean 4.33.1, with no imports or external
packages. The C++ build has no Lean dependency.

## Reproduce the check

Install [Elan](https://github.com/leanprover/elan) and make sure its `lean`
comes first on your `PATH`. From the repository root, run

```sh
lean formal/PtxLayoutVerify.lean
```

Elan reads `lean-toolchain` and downloads Lean 4.33.1 on first use. After
installation, the check takes a few seconds and exits silently on success.
You can also copy `formal/` on its own and run `lean PtxLayoutVerify.lean`
inside it. Its [toolchain file](lean-toolchain) pins the same version.

## Fragment layouts

| Fragment | Packed slots per lane | Coordinates | Elements |
|---|---:|---|---:|
| A, INT8 or FP8 | 4 × 4 | 16 × 32 | 512 |
| B, INT8 or FP8 | 2 × 4 | 8 × 32 | 256 |
| A, FP16 or BF16 | 4 × 2 | 16 × 16 | 256 |
| B, FP16 or BF16 | 2 × 2 | 8 × 16 | 128 |
| A, INT4 | 4 × 8 | 16 × 64 | 1,024 |
| B, INT4 | 2 × 8 | 8 × 64 | 512 |
| C and D, all shapes | 4 | 16 × 8 | 128 |

B coordinates are (column, K). For each row of the table, one theorem proves
that legal slots land inside the tile and equal coordinates imply equal slots.
A companion coverage theorem constructs a legal lane, register and packed index
for every coordinate. Together these prove a bijection. For example, lane 5,
register 2, byte 3 of INT8 A lands at row 1 and K index 23. Swapping registers
1 and 2 would instead select row 9 and K index 7.

`transInvolution` proves that swapping the two `Fin 8` indices twice restores
the original coordinate. The [matrix tests](../tests/test_ldmatrix_and_banks.cpp)
also check the individual low and high halfwords of a single transpose.

## One wavefront, 32 distinct banks

Eight rows each contribute four 32-bit words. Fix one logical 16-byte sector
across the rows. For row `r` and word `w`, the bank is the following index modulo 32.

| Row stride | Bank index before reduction |
|---|---|
| 32 bytes | `8*r + 4*(h ^ ((r/4) % 2)) + w` |
| 64 bytes | `16*r + 4*(c ^ ((r/2) % 4)) + w` |

For every valid sector, equality of banks forces equality of both row and word.
This rules out conflicts for the entire modeled wavefront. A common word offset
only rotates the bank numbers. The proof does not cover arbitrary per-row sectors.

## Scope of the proofs

Lean's kernel checks all 19 proofs. They use only Lean's three standard
axioms. The finite bank checks use kernel reduction.

These results permanently exclude collisions and missing slots **in the stated
maps**. A different permutation could still be bijective. The C++ tests compare
against the specified coordinates and products to catch that mistake. Changes
to the implementation, the model or the access pattern require a fresh check.
