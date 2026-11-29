#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include <cute/arch/mma_sm100_desc.hpp>
// Reuse some types in the JIT modules
#include <deep_gemm/common/types.cuh>

#include "common.hpp"
#include "utils.hpp"
#include "../../utils/exception.hpp"

namespace deep_gemm {

// Heuristics for the SM75 (Turing) FP8 GEMM.
//
// The kernel is a classic multi-stage pipeline instead of a TMA/wgmma one, so the
// only knobs are the block sizes (BLOCK_M is fixed to 128, BLOCK_N is 64 or 128) and
// the number of stages, which is limited by the shared memory of the device.
struct SM75ArchSpec {
    static constexpr int kBlockM = 128;
    static constexpr int kBlockK = 32;
    // FP16 staging, one warp per `32 x 32` output tile
    static constexpr int kMinStages = 2;
    static constexpr int kMaxStages = 16;
    // Conservative: `sharedMemPerBlockOptin` already excludes the driver reservation
    // on most devices, but a 1 KiB margin costs at most one stage on a 64 KiB part
    static constexpr int kReservedSmemBytes = 1024;

    /// The pre-scaled path is the only one whose register budget tolerates wide blocks
    static bool is_prescaled() {
        return deep_jit::get_env<int>("DG_SM75_PRESCALE", 0) > 0;
    }

    static int get_smem_capacity() {
        return jit->device.get_num_smem_bytes() - kReservedSmemBytes;
    }

    /// Bytes per cycle per SM: V100 (80 SMs, 900 GB/s), T4 (40, 320) and 2080 Ti (68, 616)
    /// are 7.35, 5.03 and 5.33 respectively
    static double get_bw_bytes_per_cycle_per_sm() {
        return jit->device.get_arch_minor() == 0 ? 7.35 : 5.1;
    }

    /// FP16 tensor core throughput: 512 MACs per cycle per SM on both SM70 and SM75
    static constexpr int kMacsPerCyclePerSm = 512;

    static StorageConfig get_storage_config(const GemmDesc& desc, const Layout& layout) {
        // No TMA and no swizzling: the kernel owns its shared-memory layout
        return {layout.block_m, layout.block_n, layout.block_m, layout.block_n, 0, 0, 0};
    }

    static PipelineConfig get_pipeline_config(const GemmDesc& desc, const Layout& layout, const StorageConfig& storage_config) {
        const int smem_per_stage = (layout.block_m + layout.block_n) * layout.block_k * static_cast<int>(sizeof(uint16_t));
        const int num_stages = std::min(get_smem_capacity() / smem_per_stage, kMaxStages);
        return {num_stages * smem_per_stage, num_stages, 0};
    }

    static LaunchConfig get_launch_config(const GemmDesc& desc, const Layout& layout) {
        // One warp per `64 x 32` output tile, i.e. 8 warps for a `128 x 128` block.
        // The launcher overrides this for the pre-scaled path, which uses 32-row warps.
        // `block_m < 64` is covered by 32-row warps; the launcher sets the exact value
        const int num_threads = std::max(layout.block_m / 64, 1) * (layout.block_n / 32) * 32;
        return {
            desc.num_sms, 1, num_threads,
            0, num_threads,
            num_threads, 0
        };
    }

    /// Fraction of the SMs that find work in the last wave
    static double get_wave_utilization(const int& expected_m, const int& expected_n,
                                       const int& block_m, const int& block_n, const int& num_sms) {
        const int num_blocks = ceil_div(expected_m, block_m) * ceil_div(expected_n, block_n);
        return static_cast<double>(num_blocks) / (ceil_div(num_blocks, num_sms) * num_sms);
    }

    static std::vector<Layout> get_layout_candidates(const GemmDesc& desc) {
        DG_HOST_ASSERT(desc.kernel_type == KernelType::Kernel1D1D);
        const int expected_m = desc.get_expected_m();
        const int expected_n = desc.get_expected_n();

        // Wide tiles amortize the ~1100-cycle fixed cost of one pipeline iteration, but
        // they need enough rows to keep the SMs busy: measured on a 2080 Ti, `N=256` wins
        // from `M >= 256` up (`M=256` with `N=256` is 260 us vs 293 with `N=128`), while
        // below that a narrower tile that fills the last wave wins (`M=64` is 187 us with
        // `N=64` vs 231 with `N=128`), except when even the wide tile already keeps the
        // SMs busy (`M=1`: 135 us with `N=128` vs 176 with `N=64`).
        const bool wide_allowed = is_prescaled();
        int block_n = (expected_m >= 256 and wide_allowed) ? 256 : 128;
        const double util = get_wave_utilization(expected_m, expected_n, kBlockM, block_n, desc.num_sms);
        if (util < 0.7) {
            for (const int candidate: {64, 128}) {
                if (candidate >= block_n)
                    break;
                if (get_wave_utilization(expected_m, expected_n, kBlockM, candidate, desc.num_sms) >= 0.9) {
                    block_n = candidate;
                    break;
                }
            }
            // A 2-stage 256-wide tile is only worth its traffic when the SMs stay busy
            if (block_n == 128 and wide_allowed and
                get_wave_utilization(expected_m, expected_n, kBlockM, 256, desc.num_sms) >= 0.9)
                block_n = 256;
        }
        block_n = std::min(block_n, 256);

        const int forced_block_n = deep_jit::get_env<int>("DG_SM75_BLOCK_N", 0);
        if (forced_block_n != 0)
            block_n = forced_block_n;
        DG_HOST_ASSERT(block_n <= 128 or wide_allowed);

        const Layout layout{0, kBlockM, block_n, kBlockK, 1, 1};
        const auto pipeline = get_pipeline_config(desc, layout, get_storage_config(desc, layout));
        DG_HOST_ASSERT(pipeline.num_stages >= kMinStages and "Not enough shared memory for SM75 GEMM");
        return {layout};
    }

    static LayoutInfo get_layout_info(const GemmDesc& desc, const Layout& layout) {
        const int64_t expected_m = desc.get_expected_m();
        const int64_t expected_n = desc.get_expected_n();
        const int64_t expected_k = desc.get_expected_k();
        const int64_t num_sms = desc.num_sms;

        const int64_t num_blocks = ceil_div(expected_m, static_cast<int64_t>(layout.block_m)) *
                                   ceil_div(expected_n, static_cast<int64_t>(layout.block_n));
        const int64_t num_waves = ceil_div(num_blocks, num_sms);
        const int64_t num_last_blocks = num_blocks % num_sms;
        const int64_t last_wave_util = num_last_blocks == 0 ? num_sms : num_last_blocks;

        // HBM traffic: A is re-read once per N block, B once per M block (FP8 operands)
        const int64_t num_bytes = expected_k *
            (ceil_div(expected_n, static_cast<int64_t>(layout.block_n)) * expected_m +
             ceil_div(expected_m, static_cast<int64_t>(layout.block_m)) * expected_n);
        const int64_t num_bw_cycles = static_cast<int64_t>(
            static_cast<double>(num_bytes) / (get_bw_bytes_per_cycle_per_sm() * static_cast<double>(num_sms)));
        // Charge the padded tile: a narrow block on a small `M` does redundant math
        const int64_t padded_m = ceil_div(expected_m, static_cast<int64_t>(layout.block_m)) * layout.block_m;
        const int64_t padded_n = ceil_div(expected_n, static_cast<int64_t>(layout.block_n)) * layout.block_n;
        const int64_t num_tc_cycles = padded_m * padded_n * expected_k /
            (static_cast<int64_t>(kMacsPerCyclePerSm) * num_sms);

        const auto wave_efficiency = static_cast<double>(num_blocks) / static_cast<double>(num_waves * num_sms);
        const auto num_cycles = static_cast<int64_t>(
            static_cast<double>(std::max(num_bw_cycles, num_tc_cycles)) / wave_efficiency);
        return {static_cast<int>(num_waves), static_cast<int>(last_wave_util), num_cycles, layout};
    }

    static bool compare(const LayoutInfo& a, const LayoutInfo& b) {
        return a.num_cycles < b.num_cycles;
    }
};

}  // namespace deep_gemm
