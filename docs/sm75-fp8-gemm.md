# SM75 (Turing) FP8 GEMM

Design and measurement report for the `sm75` backend: a dense FP8 GEMM for Volta-generation
tensor cores (`mma.sync.aligned.m16n8k8` + `ldmatrix`, no TMA / `cp.async` / `wgmma`).

Status: functional and measured on RTX 2080 Ti and Tesla T4. Scoped to what Turing can actually
do — **FP8 is a storage format here, not a compute format**.

## 1. Why this is not a port of the SM90 kernel

| Capability | SM75 | SM90 | Consequence for the kernel |
|---|---|---|---|
| TMA | ✗ | ✓ | operands are plain pointers + strides |
| `cp.async` | ✗ | ✓ | staging is `ld.global` → registers → `st.shared` |
| mbarrier / clusters | ✗ | ✓ | one `__syncthreads()` per k-block |
| `wgmma` (SS desc) | ✗ | ✓ | per-warp fragments only, `ldmatrix` |
| `stmatrix` | ✗ | ✓ | scalar `st.global` epilogue |
| MMA | `m16n8k8` | `64xNx32` | 16x fewer MACs per instruction |
| FP8 MMA | ✗ | ✓ | FP8 → FP16 in registers, then FP16 MMA |
| BF16 MMA | ✗ | ✓ | BF16 inputs unsupported |
| PDL (`griddepcontrol`) | ✗ | ✓ | no dependent launch |
| smem / SM | 64 KiB | 228 KiB | 2-3 stages, one CTA per SM |
| registers / SM | 64K | 64K | accumulator size caps the tile |

Turing has no FP8 tensor core and no FP8→FP16 conversion instruction (`cvt.rn.f16x2.e4m3x2` is
SM89+), so every FP8 byte is converted by hand. Peak throughput equals the FP16 tensor core
peak; the only architectural win of FP8 is halved bytes.

## 2. Files

| File | Lines | Role |
|---|---|---|
| `deep_gemm/include/deep_gemm/mma/sm75.cuh` | 65 | `ldmatrix.x4` and `mma.m16n8k8` wrappers, fragment layouts |
| `deep_gemm/include/deep_gemm/impls/sm75_fp8_gemm.cuh` | 405 | the kernel |
| `csrc/jit_kernels/impls/sm75_fp8_gemm.hpp` | 146 | host launcher, warp-tile selection, JIT instantiation |
| `csrc/jit_kernels/heuristics/sm75.hpp` | 156 | `SM75ArchSpec`: block-N rule, stages, launch config |
| `tests/test_sm75.py` | 78 | correctness + tolerance check, skipped off SM7 |

Wiring: `csrc/apis/gemm.hpp` (arch-7 dispatch), `src/utils/layout.hpp` (default recipe `(1,1,128)`,
K-major requirement), `csrc/apis/layout.hpp` (FP32 SF layout on SM75). Two shared headers needed
portability fixes, see §8.

## 3. Kernel design

### 3.1 Dataflow per k-block

```
gmem E4M3 --8B ld.global--> regs --bit-trick--> FP16 --16B st.shared--> smem
smem --ldmatrix.x4--> fragments --mma.m16n8k8--> accum(FP32) --promote--> final_accum
final_accum --st.global--> gmem (D, optionally + C read back)
```

There is no async copy, so the classic multi-stage pattern is used: one stage is prefetched into
registers while the MMAs of the current stage run, then converted and stored. Per stage the
pipeline does `__syncthreads()` → issue global loads → MMA → store → next iteration.

### 3.2 Shared memory layout and swizzle

Each stage is a flat array of 128-byte tiles:

```
A: [k8][m8][8 rows][8 halves]     B: [k8][n8][8 rows][8 halves]
tile index = k8 * (BLOCK_M/8) + m8          (B tiles follow the A tiles)
```

A 128-byte tile is exactly one bank sweep, so without a permutation every tile at the same
in-tile row offset maps to the same bank: the staging stores were 4-way conflicted. Rows are
therefore XOR-permuted per tile,

```
storage row of tile t = row ^ (t & 7)
ldmatrix lane l reads offset (l ^ (tile & 7)) * 16 within tile t
```

`tile & 7` is a compile-time constant per `ldmatrix` call for A (`2*mt + r` plus the warp offset)
and one runtime AND for B, so the permutation costs a handful of ALU ops per call and makes both
the stores and the `ldmatrix` reads bank-conflict free.

### 3.3 Warp tiling and thread count

| Block | Warp tile | Warps | Threads | Where used |
|---|---|---|---|---|
| 128x256 | 64x32 | 16 | 512 | M >= 256, pre-scaled |
| 128x128 | 32x32 | 16 | 512 | M < 256, pre-scaled |
| 128x128 | 64x32 | 8 | 256 | promotion path |
| 128x64 | 32x32 | 8 | 256 | small M, pre-scaled |

`BLOCK_M` is always 128: narrow M tiles were measured to lose badly (§7).

Staging: one 8-byte global load (8 FP8) becomes one 16-byte shared store (8 FP16).
`k8` varies fastest across threads so the `BLOCK_K/8` lanes covering one row read a single
contiguous 32-byte segment instead of one 8-byte slice of four different sectors (the rows are
`K` bytes apart).

### 3.4 Scaling factors

Two modes, selected by `DG_SM75_PRESCALE`:

- **promotion** (default, exact): the accumulator is cleared every 128 elements of K and
  folded into a second accumulator as `final += (sfa * sfb) * accum`. Costs
  `kMTiles * kNTiles * 4` extra registers (128 floats per lane for a 64x32 warp tile), which
  is what pins this path to 8 warps.
- **pre-scaled** (opt-in): A and B are multiplied by their scaling factors while being
  dequantized, so the accumulator *is* the result and the second array disappears. Trades
  ~5e-4 relative accuracy per operand (each product is rounded to FP16 before the MMA) and
  overflows above `|a * sf| > 65504`. Freed registers are what make 128x256 possible.

Measured cost of the accuracy trade, `calc_diff` against an fp32 reference built from the same
FP8 bytes: 6.7e-7 (pre-scaled) vs 1.1e-12 (promotion).

### 3.5 Host-side selection

`SM75ArchSpec::get_layout_candidates` returns exactly one layout, chosen from measurements:

```
BN = 256 if M >= 256 (pre-scaled only) else 128
if last-wave utilization < 0.7: try BN = 64, take it if its utilization >= 0.9
stages = smem_capacity / stage_bytes, clamped to [2, 16]
```

Rationale, both measured on a 2080 Ti: wide tiles amortize the ~1000-cycle fixed cost of one
pipeline iteration, but they need enough rows to keep the SMs busy. `M=64` prefers `N=64`
(187 us vs 231), `M=1` prefers `N=128` (135 us vs 176), `M=256` prefers `N=256` (260 us vs 293).

## 4. API contract

```python
deep_gemm.fp8_gemm_nt((a, sfa), (b, sfb), d, c=None)   # D = C + A @ B.T
```

- A `[M, K]`, B `[N, K]`, K-major (NT only; `nn/tn/tt` would need MN-major staging).
- `K % 32 == 0`; base pointers 16-byte aligned; A/B contiguous.
- `sfa [M, ceil(K/128)]`, `sfb [N, ceil(K/128)]`, FP32, MN-major (`stride(0) == 1`).
  The library transforms row-major input into this layout on first use.
- D FP32 or BF16, contiguous. `c` present means `D += C` (`c` may alias `d`).
- Rejected on this path: `alpha`, custom epilogues, bias, FP4, 1D2D scales, grouped variants.

Knobs: `DG_SM75_PRESCALE=1` enables the pre-scaled path; `DG_SM75_BLOCK_N=<64|128|192|256>`
pins the tile for tuning.

## 5. Performance

### 5.1 Calibration

RTX 2080 Ti, 68 SMs, 1875 MHz under load, 616 GB/s, 22 GB. The FP16 tensor core rate with FP32
accumulation is **half** the marketing number on GeForce parts, which the measurements confirm:

| | measured | if full rate (512 MAC/clk) | if half rate (256 MAC/clk) |
|---|---|---|---|
| peak (1.875 GHz) | — | 130.6 TF | **65.3 TF** |
| cuBLAS FP16, 8192^3 | 51.2 TF | 39 % (implausible) | **78 %** |
| this kernel, 8192^3 | 35.9 TF | 27 % | **55 %** |

### 5.2 Measured (warm clocks, same process for all rows)

| shape | this kernel | cuBLAS FP16 | ratio |
|---|---|---|---|
| 8192^3 | 35.9 TF (30.7 ms) | 51.2 TF | 0.70 |
| 4096^3 | 35.7 TF (3.85 ms) | 51.5 TF | 0.69 |
| 256 x 7168 x 2048 | 28.7 TF | — | — |
| 128 x 7168 x 2048 | 23.0 TF | — | — |
| 64 x 4096 x 4096 | 11.4 TF (188 us) | — | — |
| 1 x 7168 x 2048 | 141 us | — | — |

Achieved DRAM bandwidth: 210 GB/s = 34 % of peak, i.e. compute-bound, as the arithmetic
intensity of a 128x256 FP8 tile (171 FLOP/byte) exceeds this GPU's critical value (106).

### 5.3 Where the 45 % goes

Per 128x256x32 iteration (8192^3, 7455 cycles measured, 4096-cycle MMA floor):

| item | cycles |
|---|---|
| MMA (tensor pipe occupancy) | 4096 |
| `ldmatrix` (192 instructions x 4 cycles) | 768 |
| shared stores (48 x 4) | 192 |
| global loads (48 x ~8) | ~400 |
| barrier / convoy | ~100 |
| **sum if fully serialized** | **5556** |
| **measured** | **7455** |

The measured time is worse than the fully serialized sum, so the loss is latency, not a
saturated resource: without `cp.async` the staging sits on the same instruction stream as the
MMA, and one `__syncthreads()` per k-block convoys all warps. cuBLAS reaches 5222 cycles for the
same work (~22 % overhead) with a deeper, register-double-buffered pipeline.

### 5.4 T4 / T10 projection

Turing low-end parts are full-rate (65 TF at 1.59 GHz) but have half the bandwidth:

| GPU | peak | BW | AI_crit | 128x256 tile (AI 171) | ceiling with this tile |
|---|---|---|---|---|---|
| 2080 Ti | 65.3 TF | 616 GB/s | 106 | compute-bound (1.6x) | 65.3 TF |
| T4 / T10 | 65.0 TF | 320 GB/s | 203 | **memory-bound (0.84x)** | **54.6 TF** |
| V100 | 125 TF | 900 GB/s | 139 | compute-bound (1.2x) | 125 TF |

At the same 55 % efficiency the T4 should land near 36 TFLOPS. The T4 run used for correctness
was on a clock-capped VM (585 MHz of 1590), so its absolute numbers are not comparable; the
design decisions above were all taken on the 2080 Ti and transfer because per-SM bandwidth is
almost identical (5.0 vs 5.3 bytes/cycle/SM).

### 5.5 FP8 versus FP16, and memory

Bytes per MAC for a `BM x BN` tile: `(BM+BN)/(BM*BN)` = 0.0117 at 128x256.

| | 2080 Ti | T4/T10 |
|---|---|---|
| bandwidth needed at compute peak, FP8 | 382 GB/s (62 %) ✓ | 382 GB/s (119 %) ✗ |
| bandwidth needed at compute peak, FP16 | 765 GB/s (124 %) ✗ | 765 GB/s (239 %) ✗ |
| ceiling with FP8 | 65.3 TF | 54.6 TF |
| ceiling with FP16 | 52.6 TF | 27.3 TF |

So FP8 storage is worth **2x on T4/T10** and only preserves headroom on the 2080 Ti. There is no
FLOP win on either. Storing FP8 in shared memory as well was rejected: it would double the stage
count but the conversion would run 4x redundantly (A tiles are read by every N warp), costing
~20 % to buy back ~19 % of tile size.

Memory: the path allocates **nothing** per call (no split-K buffer, no tensormap buffer) and never
materializes FP16 operands — dequantization is streamed through registers. A cuBLASLt fallback
would need a full FP16 copy, i.e. 2x the weights. SF overhead is `mn*k/32` bytes = 3.1 % of the
FP8 data. For reference, 7B parameters at FP8 = 7.0 GB + 0.22 GB of SF.

## 6. Correctness

`tests/test_sm75.py` compares against a float32 reference built from the *same* FP8 bytes, so the
only differences are accumulation order and the pre-scale rounding:

```
FP8 -> FP16 is exact for all 240 normal E4M3 values (verified exhaustively, 256/256 bytes
including zeros); subnormals are flushed, bounding the error at 3.05e-5 of the E4M3 maximum.

FP32 output, promotion:    diff 1e-13 .. 1e-12
BF16 output, promotion:    diff 1e-11 .. 1e-9
any output, pre-scaled:    diff 6.5e-8 .. 8.0e-7
```

Cases covered: block-aligned, 1024x1024x2048, GEMV (M=1), ragged M/N with a partial 128-K group
(K=96), in-place accumulation. Verified on both a T4 and a 2080 Ti.

A standalone Python simulator mirrors the staging map, swizzle, `ldmatrix` addressing, fragment
layout, promotion and epilogue, and reproduces the reference bit-exactly for every tile
configuration (including 128x192 and 128x256 with 2 stages). It caught three real bugs during
development: an incorrect zero-exponent mask in the FP8 conversion, a missing byte spread before
that conversion, and a missing A-region offset for B tiles.

## 7. Rejected alternatives (measured, not guessed)

| Idea | Result | Why |
|---|---|---|
| Warp-specialized producer/consumer | **12x slower** (2.7 vs 33.8 TF) | 640 threads cap the register budget at 96 and ptxas spills 800 B; the consumer path needs 112-128. Only the `N=64` config fits (384 threads, 166 regs) — the case with least to gain |
| `BLOCK_M = 32/64` narrow tiles for small M | 341 us vs 183 us at M=64 | arithmetic intensity collapses to 43; wasting rows is cheaper than shrinking the tile |
| FP8 in shared memory | not implemented | 4x redundant conversion, ~20 % cost for ~19 % tile gain |
| Split-K | not implemented | only helps shapes with too few blocks, which are already 140-200 us; needs a reduction pass that would eat the gain |
| `BLOCK_K = 64` | not implemented | halves barriers but doubles stage bytes, leaving one stage on a 64 KiB part |

## 8. Pre-existing portability issues fixed

Both are guarded by `__CUDA_ARCH__`, so SM90/SM100 code generation is unchanged:

- `common/math.cuh`: `fast_exp_ftz` used `__fmul2_rn` (Blackwell packed-FP32) unconditionally;
  added a scalar fallback for `__CUDA_ARCH__ < 1000`.
- `impls/smxx_layout.cuh`: `transpose_fp32` emitted `griddepcontrol.wait` (SM90+) unconditionally;
  wrapped in `wait_for_primary_kernel()` which is a no-op below SM90.

## 9. Build and verify

Requirements are the library's usual ones (CUDA >= 12.9, gcc >= 13 for `<format>`); `sm_75` is
still accepted by CUDA 12.9 and 13.x, while `sm_70` (Volta) needs CUDA <= 12.x.

```bash
./develop.sh
PYTHONPATH=$PWD python tests/test_sm75.py
DG_PRINT_CONFIGS=1 PYTHONPATH=$PWD python tests/test_sm75.py   # show the chosen tile
```

## 10. Limits

- Dense FP8 NT only, 1D1D scaling, `K % 32 == 0`, one CTA per SM.
- No grouped / masked / k-grouped variants, no MQA, no FP4, no BF16 operands.
- At 0.70x cuBLAS on large shapes and 55 % of the hardware peak, this is the convergence point of
  a design without `cp.async`: the remaining gap is pipeline overlap that the register file and
  the absent async copy engine will not allow.
