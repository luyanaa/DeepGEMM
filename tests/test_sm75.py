import random
import torch

import deep_gemm
from deep_gemm.testing import assert_check, calc_diff, get_arch_major

# SM75 (Turing) FP8 GEMM: the only kernel implemented for this architecture.
# Skipped on every other device, so the file can live in the same directory as the
# SM90/SM100 tests.


def cast_to_fp8_per_token_block(x: torch.Tensor, gran_k: int = 128):
    """`[mn, k]` -> (`[mn, k]` E4M3, `[mn, ceil(k / gran_k)]` FP32), max-normalized per block."""
    mn, k = x.shape
    sf_k = (k + gran_k - 1) // gran_k
    k_padded = sf_k * gran_k
    padded = torch.zeros((mn, k_padded), device=x.device, dtype=torch.float32)
    padded[:, :k] = x.float()
    blocks = padded.reshape(mn, sf_k, gran_k)
    sf = blocks.abs().amax(dim=-1).clamp_min(1e-8) / 448.0
    quantized = (blocks / sf.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return quantized.reshape(mn, k_padded)[:, :k].contiguous(), sf


def dequantize(x: torch.Tensor, sf: torch.Tensor, gran_k: int = 128) -> torch.Tensor:
    mn, k = x.shape
    sf_k = sf.shape[1]
    k_padded = sf_k * gran_k
    padded = torch.zeros((mn, k_padded), device=x.device, dtype=torch.float32)
    padded[:, :k] = x.float()
    return (padded.reshape(mn, sf_k, gran_k) * sf.unsqueeze(-1)).reshape(mn, k_padded)[:, :k]


def run_case(m: int, n: int, k: int, accumulate: bool, out_dtype: torch.dtype, label: str) -> None:
    a = torch.randn((m, k), device='cuda', dtype=torch.bfloat16) * 4
    b = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    a_q, sfa = cast_to_fp8_per_token_block(a)
    b_q, sfb = cast_to_fp8_per_token_block(b)

    d = torch.randn((m, n), device='cuda', dtype=out_dtype) if accumulate else \
        torch.empty((m, n), device='cuda', dtype=out_dtype)
    initial_d = d.clone()

    deep_gemm.fp8_gemm_nt((a_q, sfa), (b_q, sfb), d, c=d if accumulate else None)

    ref = dequantize(a_q, sfa) @ dequantize(b_q, sfb).t()
    if accumulate:
        ref = ref + initial_d.float()
    ref = ref.to(out_dtype).float()

    diff = calc_diff(d.float(), ref)
    assert_check(diff < 1e-4, f'{label}: m={m}, n={n}, k={k}, accumulate={accumulate}, diff={diff:.3e}')
    print(f' > {label} (m={m:5}, n={n:5}, k={k:5}, acc={int(accumulate)}, '
          f'{"FP32" if out_dtype == torch.float else "BF16"}): diff={diff:.2e}')


def test_gemm() -> None:
    if get_arch_major() != 7:
        print('Skipping SM75 test on a non-SM7 device')
        return

    print('Testing SM75 FP8 GEMM:')
    for out_dtype in (torch.float, torch.bfloat16):
        run_case(128, 128, 128, False, out_dtype, 'block-aligned')
        run_case(1024, 1024, 2048, False, out_dtype, 'large')
        run_case(1, 4096, 7168, False, out_dtype, 'gemv')
        run_case(127, 63, 96, False, out_dtype, 'ragged, partial 128-K group')
        run_case(256, 384, 512, True, out_dtype, 'accumulate (in-place C)')


if __name__ == '__main__':
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    test_gemm()
