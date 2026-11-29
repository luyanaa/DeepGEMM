#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/exception.cuh>

// SM75 (Turing) tensor core primitives.
//
// NOTES: `ldmatrix` and `mma.sync.aligned.m16n8k8` are supported by SM75 and newer
// architectures, so this header is not guarded by `__CUDA_ARCH__`; the dispatch in
// `csrc/apis/gemm.hpp` is what keeps it on SM7.5 devices. Do not expect these
// instructions to work on SM70 (Volta has neither `ldmatrix` nor `m16n8k8`).
namespace deep_gemm::mma::sm75 {

/// `ldmatrix.sync.aligned.x4.m8n8.shared.b16`
///
/// Loads 4 consecutive 8x8 tiles of 16-bit elements. The tiles must be contiguous
/// in shared memory (4 x 128 bytes) and `smem_ptr` must point to the first one:
/// thread `t` provides the address of row `t % 8` of tile `t / 8`.
///
/// Each output register holds 2 elements of one tile for the calling lane:
/// `{d[i][2 * (lane % 4)], d[i][2 * (lane % 4) + 1]}` of row `lane / 4`.
/// This is exactly the A/B fragment layout of `mma.sync.aligned.m16n8k8`.
struct SM75_U32x4_LDSM_N {
    CUTLASS_DEVICE static void
    copy(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3, const void* smem_ptr) {
        const auto smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                     : "r"(smem_int_ptr));
    }
};

/// `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`
///
/// A is 16x8 and row-major, B is 8x8 and column-major (i.e. `[N, K]` with K contiguous,
/// the NT layout of DeepGEMM).
///
/// Fragment layout:
///   a = {a0, a1}: 2 registers = 4 halves, row `lane / 4` (a0) and `lane / 4 + 8` (a1),
///                 columns `2 * (lane % 4)` and `2 * (lane % 4) + 1`;
///   b = {b0}: 1 register = 2 halves, row `lane / 4` of the `[N, K]` tile (i.e. `n`),
///             columns `2 * (lane % 4)` and `2 * (lane % 4) + 1` (i.e. `k`);
///   d: 4 floats, `{d[0], d[1]}` are columns `2 * (lane % 4)`, `+ 1` of row `lane / 4`,
///      and `{d[2], d[3]}` are the same columns of row `lane / 4 + 8`.
struct FP16MMA {
    static constexpr int M = 16;
    static constexpr int N = 8;
    static constexpr int K = 8;
    static constexpr int kNumAccum = 4;

    CUTLASS_DEVICE static void
    mma(float& d0, float& d1, float& d2, float& d3,
        const uint32_t& a0, const uint32_t& a1, const uint32_t& b0) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(a0), "r"(a1), "r"(b0));
    }
};

}  // namespace deep_gemm::mma::sm75
