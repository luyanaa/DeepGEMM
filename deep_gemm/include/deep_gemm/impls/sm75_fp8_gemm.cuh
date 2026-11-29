#pragma once

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cstdint>

#include <cutlass/numeric_types.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm75.cuh>
#include <deep_gemm/scheduler/gemm.cuh>

namespace deep_gemm {

namespace sm75 {

/// FP8 E4M3 -> FP16 conversion of 2 packed bytes (`v = b0 | (b1 << 8)`).
///
/// The two bytes are first spread into their own 16-bit lanes, then E4M3 (bias 7)
/// maps onto FP16 (bias 15) by shifting exponent/mantissa left by 7 and adding
/// `8 << 10`, while the sign bit moves from bit 7 to bit 15.
///
/// `e == 0` (zero and subnormal inputs) is flushed to a zero with the right sign.
/// The absolute error is bounded by the largest E4M3 subnormal (0.013671875), i.e.
/// 3.05e-5 of the largest finite E4M3 value (448), far below the quantization error
/// of the input itself. E4M3 NaN (`0x7F`/`0xFF`) has no FP16 counterpart under this
/// mapping, but DeepGEMM's casters clamp to +-448 and never emit it.
CUTLASS_DEVICE static uint32_t fp8x2_to_fp16x2(const uint32_t& v) {
    // Spread the 2 packed bytes into the low byte of each 16-bit lane
    const uint32_t w = (v & 0x000000FFu) | ((v & 0x0000FF00u) << 8);
    const uint32_t sign = (w & 0x00800080u) << 8;
    const uint32_t norm = ((w & 0x007F007Fu) << 7) + 0x20002000u;
    // Bit 7 (resp. 23) is set iff the exponent of the corresponding byte is non-zero:
    // a zero exponent leaves `0x7F` (bit 7 clear) while any exponent is at least 8,
    // so the sum reaches `0x87` (bit 7 set). No carry can cross the 16-bit boundary.
    const uint32_t exp_nz = ((w & 0x00780078u) + 0x007F007Fu) & 0x00800080u;
    // Broadcast each lane's flag across the lane: bit 0 -> 0x0000FFFF, bit 16 -> 0xFFFF0000
    const uint32_t keep_mask = (exp_nz >> 7) * 0xFFFFu;
    return (norm | sign) & keep_mask;
}

CUTLASS_DEVICE static void fp8x8_to_fp16x8(const uint64_t& v,
                                           uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3) {
    h0 = fp8x2_to_fp16x2(static_cast<uint32_t>(v) & 0xFFFFu);
    h1 = fp8x2_to_fp16x2(static_cast<uint32_t>(v >> 16) & 0xFFFFu);
    h2 = fp8x2_to_fp16x2(static_cast<uint32_t>(v >> 32) & 0xFFFFu);
    h3 = fp8x2_to_fp16x2(static_cast<uint32_t>(v >> 48) & 0xFFFFu);
}

/// 2 x FP16 -> 2 x FP16 with one multiply, used by the pre-scaled path
CUTLASS_DEVICE static uint32_t hmul2(const uint32_t& a, const uint32_t& b) {
    const auto x = *reinterpret_cast<const __half2*>(&a);
    const auto y = *reinterpret_cast<const __half2*>(&b);
    const auto z = __hmul2(x, y);
    return *reinterpret_cast<const uint32_t*>(&z);
}

CUTLASS_DEVICE static uint32_t splat_half2(const float& x) {
    const auto h = __float2half2_rn(x);
    return *reinterpret_cast<const uint32_t*>(&h);
}

}  // namespace sm75

/// Dense FP8 (E4M3) x FP8 (E4M3) GEMM for SM75 (Turing), `D = C + A @ B.T`.
///
/// A and B are K-major and stored as FP8; the scaling factors are FP32 with a
/// granularity of `(1, 1, 128)` (per row/column, per 128 elements along K), laid out
/// as `sf[sf_k][mn]` with `sf_k` the outermost dimension.
///
/// `kPreScale` folds the scaling factors into A/B while they are dequantized:
/// the accumulator then *is* the final result, which drops the second accumulator
/// array (`kMTiles * kNTiles * 4` floats per thread) at the cost of rounding each
/// operand product to FP16 before the MMA (~5e-4 relative per element) and of
/// overflowing when `|a * sf| > 65504`. Off by default.
///
/// There are no TMA, `cp.async` or `wgmma` units on this architecture, so the kernel
/// uses the classic multi-stage pipeline: global loads are prefetched into registers
/// one stage ahead, dequantized to FP16 while being written to shared memory, and
/// consumed by `ldmatrix` + `mma.m16n8k8`.
///
/// Shared memory layout (per stage): `[k8][tile][row][8 halves]`, 128-byte tiles,
/// with the rows of a tile permuted by `row ^ (tile & 7)`. A 128-byte tile is exactly
/// one bank sweep, so without the permutation every tile at the same in-tile offset
/// hits the same bank; the XOR gives the staging stores 8 distinct bank groups.
/// `ldmatrix` reads tile `t`'s row `r` at `base + t * 128 + (r ^ (t & 7)) * 16`.
template <uint32_t SHAPE_M, uint32_t SHAPE_N, uint32_t SHAPE_K,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kWarpM_,
          uint32_t kNumStages, uint32_t kNumSMs,
          bool kWithAccumulation, bool kPreScale, typename cd_dtype_t>
CUTLASS_GLOBAL __launch_bounds__((BLOCK_M / kWarpM_) * (BLOCK_N / 32) * 32, 1) void
sm75_fp8_gemm_impl(const uint8_t* a, const float* sfa,
                   const uint8_t* b, const float* sfb,
                   cd_dtype_t* d,
                   uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                   uint32_t sfa_stride, uint32_t sfb_stride) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 750)) or defined(__CLION_IDE__)
    // Every warp owns a `kWarpM x 32` tile. `kWarpM == 64` gives 8 warps per `128 x 128`
    // block and is the only variant whose register budget (two accumulators) fits; the
    // pre-scaled path needs one accumulator and runs better with `kWarpM == 32`
    // (16 warps, i.e. twice the latency hiding at identical shared-memory footprint).
    constexpr uint32_t kWarpM = kWarpM_, kWarpN = 32;
    constexpr uint32_t kNumWarpsM = BLOCK_M / kWarpM;
    constexpr uint32_t kNumWarpsN = BLOCK_N / kWarpN;
    constexpr uint32_t kNumWarps = kNumWarpsM * kNumWarpsN;
    constexpr uint32_t kNumThreads = kNumWarps * 32;

    // Warp tile decomposition
    constexpr uint32_t kMTiles = kWarpM / 16;  // m16 tiles per warp
    constexpr uint32_t kNTiles = kWarpN / 8;   // n8 tiles per warp
    constexpr uint32_t kNumK8 = BLOCK_K / 8;

    // Staging: one 8-byte global load (8 FP8) becomes one 16-byte shared store (8 FP16)
    constexpr uint32_t kNumM8 = BLOCK_M / 8;
    constexpr uint32_t kNumN8 = BLOCK_N / 8;
    constexpr uint32_t kNumChunksA = BLOCK_M * BLOCK_K / 8;
    constexpr uint32_t kNumChunksB = BLOCK_N * BLOCK_K / 8;
    constexpr uint32_t kNumChunks = kNumChunksA + kNumChunksB;
    constexpr uint32_t kChunksPerThread = math::constexpr_ceil_div(kNumChunks, kNumThreads);
    constexpr uint32_t kSmemStageBytes = kNumChunks * 16;

    // One scaling factor per 128 elements along K
    constexpr uint32_t kPromotePeriod = 128 / BLOCK_K;

    DG_STATIC_ASSERT(kNumThreads == kNumWarps * 32, "Invalid thread count");
    DG_STATIC_ASSERT(BLOCK_M % kWarpM == 0 and BLOCK_N % kWarpN == 0, "Invalid block sizes");
    DG_STATIC_ASSERT(kNumK8 <= 8 and BLOCK_K % 8 == 0 and 128 % BLOCK_K == 0, "Invalid block K");
    DG_STATIC_ASSERT(kNumStages >= 2, "At least two stages are required");
    DG_STATIC_ASSERT(kNumStages <= 16, "Too many stages");

    // Overwrite shape constants if the compiler gives
    shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;
    shape_n = SHAPE_N != 0 ? SHAPE_N : shape_n;
    shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;

    const uint32_t warp_idx = threadIdx.x / 32;
    const uint32_t lane_idx = threadIdx.x % 32;
    const uint32_t warp_m_idx = warp_idx % kNumWarpsM;
    const uint32_t warp_n_idx = warp_idx / kNumWarpsM;


    // `(tile & 7)` of the first tile of each `ldmatrix.x4`, hoisted out of the k loop
    const uint32_t warp_m_phase = (warp_m_idx * (kWarpM / 8)) & 7;
    const uint32_t warp_n_phase = (warp_n_idx * (kWarpN / 8)) & 7;

    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    // Block scheduler, shared with the SM90 kernels; no cluster nor multicast here
    uint32_t m_block_idx, n_block_idx;
    auto scheduler = sched::Scheduler<GemmType::Normal, BLOCK_M, BLOCK_N, 1, 1, false, kNumSMs>(
        shape_m, shape_n, shape_k);

    while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
        const uint32_t m_base = m_block_idx * BLOCK_M;
        const uint32_t n_base = n_block_idx * BLOCK_N;
        const uint32_t num_k_blocks = shape_k / BLOCK_K;
        // Number of scaling-factor rows minus one, only used by the pre-scaled path
        [[maybe_unused]] const uint32_t sf_k_limit = (shape_k + 127) / 128 - 1;

        // `accum` holds the current 128-K group, `final_accum` the promoted result
        float accum[kMTiles][kNTiles][4];
        float final_accum[kMTiles][kNTiles][4] = {};

        // Prefetched global data, one stage ahead of the shared memory writes
        uint64_t buf[kChunksPerThread];

        auto load_stage = [&](const uint32_t& kb) {
            const bool k_valid = kb < num_k_blocks;
            const uint32_t k_base = kb * BLOCK_K;
            #pragma unroll
            for (uint32_t i = 0; i < kChunksPerThread; ++ i) {
                // `k8` varies fastest so that the `kNumK8` lanes covering one row read a
                // single contiguous `kNumK8 * 8`-byte segment instead of one 8-byte slice
                // of `kNumK8` different sectors (the rows are `shape_k` apart).
                const uint32_t j = threadIdx.x + i * kNumThreads;
                uint64_t v = 0;
                if (k_valid and j < kNumChunks) {
                    if (j < kNumChunksA) {
                        const uint32_t m8 = j / (8 * kNumK8);
                        const uint32_t row = (j / kNumK8) % 8;
                        const uint32_t k8 = j % kNumK8;
                        const uint32_t m_idx = m_base + m8 * 8 + row;
                        if (m_idx < shape_m) {
                            const auto ptr = a + static_cast<uint64_t>(m_idx) * shape_k + k_base + k8 * 8;
                            v = *reinterpret_cast<const uint64_t*>(ptr);
                        }
                    } else {
                        const uint32_t jj = j - kNumChunksA;
                        const uint32_t n8 = jj / (8 * kNumK8);
                        const uint32_t row = (jj / kNumK8) % 8;
                        const uint32_t k8 = jj % kNumK8;
                        const uint32_t n_idx = n_base + n8 * 8 + row;
                        if (n_idx < shape_n) {
                            const auto ptr = b + static_cast<uint64_t>(n_idx) * shape_k + k_base + k8 * 8;
                            v = *reinterpret_cast<const uint64_t*>(ptr);
                        }
                    }
                }
                buf[i] = v;
            }
        };

        auto store_stage = [&](const uint32_t& stage, const uint32_t& sf_k) {
            uint8_t* base = smem_buffer + stage * kSmemStageBytes;
            #pragma unroll
            for (uint32_t i = 0; i < kChunksPerThread; ++ i) {
                // Same (tile, row) decomposition as `load_stage`
                const uint32_t j = threadIdx.x + i * kNumThreads;
                if (j >= kNumChunks)
                    continue;
                const bool is_a = j < kNumChunksA;
                uint32_t tile, row, mn_idx;
                if (is_a) {
                    const uint32_t m8 = j / (8 * kNumK8);
                    row = (j / kNumK8) % 8;
                    tile = (j % kNumK8) * kNumM8 + m8;
                    mn_idx = m_base + m8 * 8 + row;
                } else {
                    const uint32_t jj = j - kNumChunksA;
                    const uint32_t n8 = jj / (8 * kNumK8);
                    row = (jj / kNumK8) % 8;
                    // B tiles live right after the `kNumChunksA / 8` A tiles
                    tile = kNumChunksA / 8 + (jj % kNumK8) * kNumN8 + n8;
                    mn_idx = n_base + n8 * 8 + row;
                }

                uint32_t h0, h1, h2, h3;
                sm75::fp8x8_to_fp16x8(buf[i], h0, h1, h2, h3);

                // Fold the scaling factors in while the data is still in registers
                if constexpr (kPreScale) {
                    // Prefetched k-blocks past the end hold zeros; their scale must still
                    // be a valid address, so both indices are clamped
                    const uint32_t limit = (is_a ? shape_m : shape_n) - 1;
                    const uint32_t sf_k_idx = sf_k < sf_k_limit ? sf_k : sf_k_limit;
                    const auto sf_ptr = (is_a ? sfa : sfb) +
                        static_cast<uint64_t>(sf_k_idx) * (is_a ? sfa_stride : sfb_stride);
                    const uint32_t s = sm75::splat_half2(sf_ptr[mn_idx < limit ? mn_idx : limit]);
                    h0 = sm75::hmul2(h0, s), h1 = sm75::hmul2(h1, s);
                    h2 = sm75::hmul2(h2, s), h3 = sm75::hmul2(h3, s);
                }

                *reinterpret_cast<uint4*>(base + (tile * 8 + (row ^ (tile & 7))) * 16) =
                    make_uint4(h0, h1, h2, h3);
            }
        };

        // Consumes one stage: `ldmatrix` the warp's A/B tiles and issue the MMAs
        auto mma_stage = [&](const uint32_t& stage) {
            const auto base = smem_buffer + stage * kSmemStageBytes;
            // Lane `l` supplies the address of tile `l / 8`, row `l % 8`
            const uint32_t tile_off = lane_idx >> 3;
            #pragma unroll
            for (uint32_t k8 = 0; k8 < kNumK8; ++ k8) {
                uint32_t a_frag[kMTiles][2];
                uint32_t b_frag[kNTiles];

                // `kMTiles / 2` x4 loads = the `kWarpM` rows of the warp
                const uint32_t a_tile = k8 * kNumM8 + warp_m_idx * (kWarpM / 8);
                #pragma unroll
                for (uint32_t mt8 = 0; mt8 < kMTiles / 2; ++ mt8) {
                    const uint32_t a_row = (lane_idx & 7) ^ ((warp_m_phase + mt8 * 4 + tile_off) & 7);
                    mma::sm75::SM75_U32x4_LDSM_N::copy(
                        a_frag[2 * mt8][0], a_frag[2 * mt8][1], a_frag[2 * mt8 + 1][0], a_frag[2 * mt8 + 1][1],
                        base + (a_tile + mt8 * 4 + tile_off) * 128 + a_row * 16);
                }

                // 4 consecutive 8x8 B tiles = the 32 columns of the warp
                const uint32_t b_tile = kNumChunksA / 8 + k8 * kNumN8 + warp_n_idx * kNTiles;
                const uint32_t b_row = (lane_idx & 7) ^ ((warp_n_phase + tile_off) & 7);
                mma::sm75::SM75_U32x4_LDSM_N::copy(b_frag[0], b_frag[1], b_frag[2], b_frag[3],
                                                   base + (b_tile + tile_off) * 128 + b_row * 16);

                #pragma unroll
                for (uint32_t mt = 0; mt < kMTiles; ++ mt) {
                    #pragma unroll
                    for (uint32_t nt = 0; nt < kNTiles; ++ nt) {
                        mma::sm75::FP16MMA::mma(
                            accum[mt][nt][0], accum[mt][nt][1], accum[mt][nt][2], accum[mt][nt][3],
                            a_frag[mt][0], a_frag[mt][1], b_frag[nt]);
                    }
                }
            }
        };

        // `final_accum += (sfa * sfb) * accum` for one 128-K group
        float sb[kNTiles][2];
        auto promote = [&](const uint32_t& sf_k) {
            const float* sfa_ptr = sfa + static_cast<uint64_t>(sf_k) * sfa_stride;
            const float* sfb_ptr = sfb + static_cast<uint64_t>(sf_k) * sfb_stride;
            const uint32_t col_base = n_base + warp_n_idx * kWarpN + 2 * (lane_idx % 4);
            const uint32_t row_base = m_base + warp_m_idx * kWarpM + lane_idx / 4;

            #pragma unroll
            for (uint32_t nt = 0; nt < kNTiles; ++ nt) {
                const uint32_t c = col_base + nt * 8;
                sb[nt][0] = sfb_ptr[c < shape_n ? c : shape_n - 1];
                sb[nt][1] = sfb_ptr[c + 1 < shape_n ? c + 1 : shape_n - 1];
            }

            #pragma unroll
            for (uint32_t mt = 0; mt < kMTiles; ++ mt) {
                const uint32_t r0 = row_base + mt * 16;
                const uint32_t r1 = r0 + 8;
                const float sa0 = sfa_ptr[r0 < shape_m ? r0 : shape_m - 1];
                const float sa1 = sfa_ptr[r1 < shape_m ? r1 : shape_m - 1];
                #pragma unroll
                for (uint32_t nt = 0; nt < kNTiles; ++ nt) {
                    final_accum[mt][nt][0] = fmaf(sa0 * sb[nt][0], accum[mt][nt][0], final_accum[mt][nt][0]);
                    final_accum[mt][nt][1] = fmaf(sa0 * sb[nt][1], accum[mt][nt][1], final_accum[mt][nt][1]);
                    final_accum[mt][nt][2] = fmaf(sa1 * sb[nt][0], accum[mt][nt][2], final_accum[mt][nt][2]);
                    final_accum[mt][nt][3] = fmaf(sa1 * sb[nt][1], accum[mt][nt][3], final_accum[mt][nt][3]);
                }
            }
        };

        // Pre-scaled mode has no per-group promotion, so `accum` is the final result
        // and only needs to be cleared once per block
        if constexpr (kPreScale) {
            #pragma unroll
            for (uint32_t mt = 0; mt < kMTiles; ++ mt)
                #pragma unroll
                for (uint32_t nt = 0; nt < kNTiles; ++ nt)
                    accum[mt][nt][0] = accum[mt][nt][1] = accum[mt][nt][2] = accum[mt][nt][3] = 0.0f;
        }

        // Prologue: fill all but the last stage
        #pragma unroll
        for (uint32_t s = 0; s < kNumStages - 1; ++ s) {
            load_stage(s);
            store_stage(s, s / kPromotePeriod);
        }

        for (uint32_t kb = 0; kb < num_k_blocks; ++ kb) {
            // The barrier (1) releases the stage written in the previous iteration and
            // (2) acquires the stage written `kNumStages - 1` iterations ago
            __syncthreads();

            // Global loads of the stage that will be consumed `kNumStages - 1` iterations later
            load_stage(kb + kNumStages - 1);

            if constexpr (!kPreScale) {
                if (kb % kPromotePeriod == 0) {
                    #pragma unroll
                    for (uint32_t mt = 0; mt < kMTiles; ++ mt)
                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTiles; ++ nt)
                            accum[mt][nt][0] = accum[mt][nt][1] = accum[mt][nt][2] = accum[mt][nt][3] = 0.0f;
                }
            }

            mma_stage(kb % kNumStages);
            store_stage((kb + kNumStages - 1) % kNumStages, (kb + kNumStages - 1) / kPromotePeriod);

            if constexpr (!kPreScale) {
                if (kb % kPromotePeriod == kPromotePeriod - 1 or kb + 1 == num_k_blocks)
                    promote(kb / kPromotePeriod);
            }
        }

        // The next block's prologue must not overwrite stages still being consumed
        __syncthreads();

        // Epilogue: the result is already scaled, D is read back for accumulation.
        // NOTES: scalar stores are used because the row stride makes vectorized
        // `float2`/`bfloat162` accesses unaligned when `n` is odd.
        float (&result)[kMTiles][kNTiles][4] = kPreScale ? accum : final_accum;
        const uint32_t epilogue_row = m_base + warp_m_idx * kWarpM + lane_idx / 4;
        const uint32_t epilogue_col = n_base + warp_n_idx * kWarpN + 2 * (lane_idx % 4);
        #pragma unroll
        for (uint32_t mt = 0; mt < kMTiles; ++ mt) {
            #pragma unroll
            for (uint32_t row_offset = 0; row_offset < 2; ++ row_offset) {
                const uint32_t r = epilogue_row + mt * 16 + row_offset * 8;
                if (r >= shape_m)
                    continue;
                cd_dtype_t* row_ptr = d + static_cast<uint64_t>(r) * shape_n;
                #pragma unroll
                for (uint32_t nt = 0; nt < kNTiles; ++ nt) {
                    const uint32_t c = epilogue_col + nt * 8;
                    #pragma unroll
                    for (uint32_t j = 0; j < 2; ++ j) {
                        if (c + j >= shape_n)
                            continue;
                        float value = result[mt][nt][row_offset * 2 + j];
                        if constexpr (kWithAccumulation)
                            value += static_cast<float>(row_ptr[c + j]);
                        row_ptr[c + j] = cd_dtype_t(value);
                    }
                }
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports sm_75 or higher");
#endif
}

}  // namespace deep_gemm

#pragma clang diagnostic pop
