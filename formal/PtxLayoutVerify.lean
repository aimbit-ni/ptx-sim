-- SPDX-License-Identifier: MIT

namespace PtxSim.Formal

-- For each operand: in bounds and injective between equal-size finite sets.
-- l is a lane, r a register, b the packed element within the register.

-- 512 slots, 16 × 32 coordinates.
theorem m16n8k32ABijection (l r b l' r' b' : Nat)
    (hl : l < 32) (hr : r < 4) (hb : b < 4)
    (hl' : l' < 32) (_hr' : r' < 4) (hb' : b' < 4) :
    let i := l / 4 + 8 * (r % 2)
    let k := 4 * (l % 4) + b + 16 * (r / 2)
    i < 16 ∧ k < 32 ∧ (i = l' / 4 + 8 * (r' % 2) →
      k = 4 * (l' % 4) + b' + 16 * (r' / 2) → l = l' ∧ r = r' ∧ b = b') := by
        intro i
        intro k
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · intro h
            intro h1
            refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

-- 256 slots, 8 × 32 coordinates.
theorem m16n8k32BBijection (l r b l' r' b' : Nat)
    (hl : l < 32) (hr : r < 2) (hb : b < 4)
    (_hl' : l' < 32) (_hr' : r' < 2) (hb' : b' < 4) :
    let i := l / 4
    let k := 4 * (l % 4) + b + 16 * r
    i < 8 ∧ k < 32 ∧ (i = l' / 4 →
      k = 4 * (l' % 4) + b' + 16 * r' → l = l' ∧ r = r' ∧ b = b') := by
        intro i
        intro k
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · intro h
            intro h1
            refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

-- 256 slots, 16 × 16 coordinates.
theorem m16n8k16ABijection (l r b l' r' b' : Nat)
    (hl : l < 32) (hr : r < 4) (hb : b < 2)
    (hl' : l' < 32) (_hr' : r' < 4) (hb' : b' < 2) :
    let i := l / 4 + 8 * (r % 2)
    let k := 2 * (l % 4) + b + 8 * (r / 2)
    i < 16 ∧ k < 16 ∧ (i = l' / 4 + 8 * (r' % 2) →
      k = 2 * (l' % 4) + b' + 8 * (r' / 2) → l = l' ∧ r = r' ∧ b = b') := by
        intro i
        intro k
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · intro h
            intro h1
            refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

-- 128 slots, 8 × 16 coordinates.
theorem m16n8k16BBijection (l r b l' r' b' : Nat)
    (hl : l < 32) (hr : r < 2) (hb : b < 2)
    (_hl' : l' < 32) (_hr' : r' < 2) (hb' : b' < 2) :
    let i := l / 4
    let k := 2 * (l % 4) + b + 8 * r
    i < 8 ∧ k < 16 ∧ (i = l' / 4 →
      k = 2 * (l' % 4) + b' + 8 * r' → l = l' ∧ r = r' ∧ b = b') := by
        intro i
        intro k
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · intro h
            intro h1
            refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

-- 1024 slots, 16 × 64 coordinates.
theorem m16n8k64ABijection (l r b l' r' b' : Nat)
    (hl : l < 32) (hr : r < 4) (hb : b < 8)
    (hl' : l' < 32) (_hr' : r' < 4) (hb' : b' < 8) :
    let i := l / 4 + 8 * (r % 2)
    let k := 8 * (l % 4) + b + 32 * (r / 2)
    i < 16 ∧ k < 64 ∧ (i = l' / 4 + 8 * (r' % 2) →
      k = 8 * (l' % 4) + b' + 32 * (r' / 2) → l = l' ∧ r = r' ∧ b = b') := by
        intro i
        intro k
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · intro h
            intro h1
            refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

-- 512 slots, 8 × 64 coordinates.
theorem m16n8k64BBijection (l r b l' r' b' : Nat)
    (hl : l < 32) (hr : r < 2) (hb : b < 8)
    (_hl' : l' < 32) (_hr' : r' < 2) (hb' : b' < 8) :
    let i := l / 4
    let k := 8 * (l % 4) + b + 32 * r
    i < 8 ∧ k < 64 ∧ (i = l' / 4 →
      k = 8 * (l' % 4) + b' + 32 * r' → l = l' ∧ r = r' ∧ b = b') := by
        intro i
        intro k
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · intro h
            intro h1
            refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

-- 128 slots, 16 × 8 coordinates, shared by every shape.
theorem cdBijection (l r l' r' : Nat) (hl : l < 32) (hr : r < 4)
    (hl' : l' < 32) (hr' : r' < 4) :
    let m := l / 4 + 8 * (r / 2)
    let n := 2 * (l % 4) + r % 2
    m < 16 ∧ n < 8 ∧ (m = l' / 4 + 8 * (r' / 2) →
      n = 2 * (l' % 4) + r' % 2 → l = l' ∧ r = r') := by
        intro m
        intro n
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · intro h
            intro h1
            refine ⟨?_, ?_⟩
            · omega
            · omega

-- Explicit right inverses: every coordinate has a legal slot.
theorem m16n8k32ACoverage (i k : Nat) (hi : i < 16) (hk : k < 32) :
    let l := 4 * (i % 8) + (k / 4) % 4
    let r := i / 8 + 2 * (k / 16)
    let b := k % 4
    l < 32 ∧ r < 4 ∧ b < 4 ∧ l / 4 + 8 * (r % 2) = i ∧
      4 * (l % 4) + b + 16 * (r / 2) = k := by
        intro l
        intro r
        intro b
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

theorem m16n8k32BCoverage (i k : Nat) (hi : i < 8) (hk : k < 32) :
    let l := 4 * (i % 8) + (k / 4) % 4
    let r := k / 16
    let b := k % 4
    l < 32 ∧ r < 2 ∧ b < 4 ∧ l / 4 = i ∧
      4 * (l % 4) + b + 16 * r = k := by
        intro l
        intro r
        intro b
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

theorem m16n8k16ACoverage (i k : Nat) (hi : i < 16) (hk : k < 16) :
    let l := 4 * (i % 8) + (k / 2) % 4
    let r := i / 8 + 2 * (k / 8)
    let b := k % 2
    l < 32 ∧ r < 4 ∧ b < 2 ∧ l / 4 + 8 * (r % 2) = i ∧
      2 * (l % 4) + b + 8 * (r / 2) = k := by
        intro l
        intro r
        intro b
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

theorem m16n8k16BCoverage (i k : Nat) (hi : i < 8) (hk : k < 16) :
    let l := 4 * (i % 8) + (k / 2) % 4
    let r := k / 8
    let b := k % 2
    l < 32 ∧ r < 2 ∧ b < 2 ∧ l / 4 = i ∧
      2 * (l % 4) + b + 8 * r = k := by
        intro l
        intro r
        intro b
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

theorem m16n8k64ACoverage (i k : Nat) (hi : i < 16) (hk : k < 64) :
    let l := 4 * (i % 8) + (k / 8) % 4
    let r := i / 8 + 2 * (k / 32)
    let b := k % 8
    l < 32 ∧ r < 4 ∧ b < 8 ∧ l / 4 + 8 * (r % 2) = i ∧
      8 * (l % 4) + b + 32 * (r / 2) = k := by
        intro l
        intro r
        intro b
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

theorem m16n8k64BCoverage (i k : Nat) (hi : i < 8) (hk : k < 64) :
    let l := 4 * (i % 8) + (k / 8) % 4
    let r := k / 32
    let b := k % 8
    l < 32 ∧ r < 2 ∧ b < 8 ∧ l / 4 = i ∧
      8 * (l % 4) + b + 32 * r = k := by
        intro l
        intro r
        intro b
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · refine ⟨?_, ?_⟩
            · omega
            · refine ⟨?_, ?_⟩
              · omega
              · omega

theorem cdCoverage (m n : Nat) (hm : m < 16) (hn : n < 8) :
    let l := 4 * (m % 8) + n / 2
    let r := 2 * (m / 8) + n % 2
    l < 32 ∧ r < 4 ∧ l / 4 + 8 * (r / 2) = m ∧
      2 * (l % 4) + r % 2 = n := by
        intro l
        intro r
        refine ⟨?_, ?_⟩
        · omega
        · refine ⟨?_, ?_⟩
          · omega
          · refine ⟨?_, ?_⟩
            · omega
            · omega

def transpose (p : Fin 8 × Fin 8) := (p.2, p.1)

theorem transInvolution (p : Fin 8 × Fin 8) : transpose (transpose p) = p := by rfl

-- A wavefront reads four words per row at one fixed logical sector.
def bank32 (h r w : Nat) := (8*r + 4*(h ^^^ ((r / 4) % 2)) + w) % 32
def bank64 (c r w : Nat) := (16*r + 4*(c ^^^ ((r / 2) % 4)) + w) % 32

set_option maxHeartbeats 4000000

theorem wave32 : decide (∀ (h : Fin 2) (i j : Fin 8) (u v : Fin 4),
    bank32 h i u = bank32 h j v → i = j ∧ u = v) = true := by decide

theorem xor32ConflictFree : ∀ (h : Fin 2) (i j : Fin 8) (u v : Fin 4),
    bank32 h i u = bank32 h j v → i = j ∧ u = v := by simpa using PtxSim.Formal.wave32

theorem wave64 : decide (∀ (c : Fin 4) (i j : Fin 8) (u v : Fin 4),
    bank64 c i u = bank64 c j v → i = j ∧ u = v) = true := by ((try simp only [*]); decide +kernel)

theorem xor64ConflictFree : ∀ (c : Fin 4) (i j : Fin 8) (u v : Fin 4),
    bank64 c i u = bank64 c j v → i = j ∧ u = v := by simpa using PtxSim.Formal.wave64

end PtxSim.Formal
