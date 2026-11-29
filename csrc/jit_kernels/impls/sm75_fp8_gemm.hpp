#pragma once

#include <cstdint>
#include <format>
#include <torch/python.h>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/sm75.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

class SM75FP8GemmRuntime final {
public:
    struct Args {
        GemmDesc gemm_desc;
        GemmConfig gemm_config;
        deep_jit::cuda::LaunchOptions options;

        void *a, *sfa, *b, *sfb, *d;
        uint32_t sfa_stride, sfb_stride;
        uint32_t warp_m;
        bool pre_scale;
    };

    static void compile_and_launch(const std::string& tag, const Args& args) {
        const auto kernel = jit->compile(tag, std::format(R"(
#include <deep_gemm/impls/sm75_fp8_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm75_fp8_gemm_impl<
        {}, {}, {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {}
    >);
}};
)",
            get_compiled_dim(args.gemm_desc.m, 'm', args.gemm_desc.compiled_dims),
            get_compiled_dim(args.gemm_desc.n, 'n', args.gemm_desc.compiled_dims),
            get_compiled_dim(args.gemm_desc.k, 'k', args.gemm_desc.compiled_dims),
            args.gemm_config.layout.block_m, args.gemm_config.layout.block_n, args.gemm_config.layout.block_k,
            args.warp_m,
            args.gemm_config.pipeline_config.num_stages,
            args.gemm_config.launch_config.num_sms,
            args.gemm_desc.with_accumulation,
            args.pre_scale,
            to_string(args.gemm_desc.cd_dtype)));

        // Launch
        jit->launch(
            kernel, args.options,
            args.a, args.sfa, args.b, args.sfb, args.d,
            static_cast<uint32_t>(args.gemm_desc.m),
            static_cast<uint32_t>(args.gemm_desc.n),
            static_cast<uint32_t>(args.gemm_desc.k),
            args.sfa_stride, args.sfb_stride
        );
    }
};

static void sm75_fp8_gemm_1d1d(const torch::Tensor& a, const torch::Tensor& sfa,
                               const torch::Tensor& b, const torch::Tensor& sfb,
                               const std::optional<torch::Tensor>& c,
                               const torch::Tensor& d,
                               const int& m, const int& n, const int& k,
                               const cute::UMMA::Major& major_a, const cute::UMMA::Major& major_b,
                               const std::string& compiled_dims) {
    // Only the NT layout (both operands K-major) is implemented
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);
    DG_HOST_ASSERT(a.is_contiguous() and b.is_contiguous());
    DG_HOST_ASSERT(a.scalar_type() == torch::kFloat8_e4m3fn and b.scalar_type() == torch::kFloat8_e4m3fn);

    // The kernel does 8-byte global loads of A/B rows, so K must be a multiple of the block
    DG_HOST_ASSERT(k % 32 == 0 and "SM75 FP8 GEMM requires K % 32 == 0");
    // 16-byte alignment of the base pointers is required by the vectorized staging loads
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0);
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0);

    DG_HOST_ASSERT(d.scalar_type() == torch::kFloat or d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(d.is_contiguous());
    DG_HOST_ASSERT(not c.has_value() or d.scalar_type() == c->scalar_type());

    // Scaling factors are FP32, MN-major and TMA-aligned: `sf[sf_k][align(mn, 4)]`
    DG_HOST_ASSERT(sfa.scalar_type() == torch::kFloat and sfb.scalar_type() == torch::kFloat);
    DG_HOST_ASSERT(sfa.dim() == 2 and sfb.dim() == 2);
    DG_HOST_ASSERT(sfa.stride(0) == 1 and sfb.stride(0) == 1);
    DG_HOST_ASSERT(sfa.size(0) == m and sfb.size(0) == n);
    DG_HOST_ASSERT(sfa.size(1) == ceil_div(k, 128) and sfb.size(1) == ceil_div(k, 128));

    const auto desc = GemmDesc {
        .gemm_type = GemmType::Normal,
        .kernel_type = KernelType::Kernel1D1D,
        .m = m, .n = n, .k = k, .num_groups = 1,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = major_a, .major_b = major_b,
        .with_accumulation = c.has_value(),
        .num_sms = runtime->get_num_sms(),
        .tc_util = runtime->get_tc_util(),
        .compiled_dims = compiled_dims
    };
    auto config = get_best_config<SM75ArchSpec>(desc);

    // Warp tile: the two-accumulator path needs 64-row warps (8 warps per 128x128 block);
    // the pre-scaled path fits 32-row warps, but only while the block stays at <= 512
    // threads, since 1024 threads at ~70 registers would exceed the register file
    const bool pre_scale = deep_jit::get_env<int>("DG_SM75_PRESCALE", 0) > 0;
    const bool fits_32_row_warps =
        (config.layout.block_m / 32) * (config.layout.block_n / 32) * 32 <= 512;
    // A 32-row block can only be covered by 32-row warps
    const uint32_t warp_m = (config.layout.block_m <= 32) ? 32
                          : (pre_scale and fits_32_row_warps) ? 32 : 64;
    config.launch_config.num_threads =
        (config.layout.block_m / static_cast<int>(warp_m)) * (config.layout.block_n / 32) * 32;
    config.launch_config.num_math_threads = config.launch_config.num_threads;

    // Compile and launch
    SM75FP8GemmRuntime::compile_and_launch("sm75_fp8_gemm_1d1d", {
        .gemm_desc = desc,
        .gemm_config = config,
        .options = {
            .num_smem_bytes = config.pipeline_config.smem_size,
            .grid_dim = dim3(config.launch_config.num_sms, 1, 1),
            .block_dim = dim3(config.launch_config.num_threads, 1, 1),
            .cluster_dim = dim3(1, 1, 1),
        },
        .a = a.data_ptr(), .sfa = sfa.data_ptr(),
        .b = b.data_ptr(), .sfb = sfb.data_ptr(),
        .d = d.data_ptr(),
        .sfa_stride = static_cast<uint32_t>(sfa.stride(1)),
        .sfb_stride = static_cast<uint32_t>(sfb.stride(1)),
        .warp_m = warp_m,
        // Opt-in: folds the scaling factors into A/B, dropping the second accumulator.
        // Trades ~5e-4 relative accuracy per operand for a much smaller register budget.
        .pre_scale = pre_scale,
    });
}

}  // namespace deep_gemm
