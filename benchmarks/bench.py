import torch
import torch.nn.functional as F
import triton

from attn_reference.reference import naive_attention
from flash_attn_triton.kernels import TritonAttention

B, H, D = 2, 16, 64

compiled_naive = torch.compile(naive_attention)

### Forward ###
@triton.testing.perf_report(
    [
        triton.testing.Benchmark(
            x_names=["N"],
            x_vals=[512, 1024, 2048, 4096],
            line_arg="provider",
            line_vals=["triton", "sdpa", "naive", "compiled"],
            line_names=["Triton", "SDPA", "Naive", "Naive + compile"],
            ylabel="TFLOP/s",
            plot_name=f"attention-forward-causal={causal}",
            args={"causal": causal},
        )
        for causal in [True,False]
    ]
)
@torch.no_grad()
def bench_forward(N, provider, causal):
    torch.cuda.empty_cache()

    # torch.OutOfMemoryError when running naive with N=4096
    if N==4096 and provider=="naive":
        return torch.nan

    q, k, v = (torch.randn(B, H, N, D, device="cuda", dtype=torch.float16) for _ in range(3))
    scale = D ** -0.5

    attention = {
        "triton": lambda: TritonAttention.apply(q, k, v, causal, scale),
        "sdpa": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale),
        "naive": lambda: naive_attention(q, k, v, None, causal, scale),
        "compiled": lambda: compiled_naive(q, k, v, None ,causal, scale),
    }
    ms = triton.testing.do_bench(attention[provider])

    flops = 4 * B * H * N**2 * D * (0.5 if causal else 1)
    return flops / ms * 1e-9  # TFLOP/s


### Backward ###
@triton.testing.perf_report(
    [
        triton.testing.Benchmark(
            x_names=["N"],
            x_vals=[512, 1024, 2048, 4096],
            line_arg="provider",
            line_vals=["triton", "sdpa", "naive", "compiled"],
            line_names=["Triton", "SDPA", "Naive", "Naive + compile"],
            ylabel="TFLOP/s",
            plot_name=f"attention-backward-causal={causal}",
            args={"causal": causal},
        )
    for causal in [True,False]
    ]
)
def bench_backward(N, provider, causal):
    torch.cuda.empty_cache()

    # torch.OutOfMemoryError when running naive with N=4096
    if N==4096 and (provider=="naive" or provider=="compiled"):
        return torch.nan

    q, k, v = (torch.randn(B, H, N, D, device="cuda", dtype=torch.float16).requires_grad_() for _ in range(3))
    scale = D ** -0.5

    attention = {
        "triton": lambda: TritonAttention.apply(q, k, v, causal, scale),
        "sdpa": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale),
        "naive": lambda: naive_attention(q, k, v, None, causal, scale),
        "compiled": lambda: compiled_naive(q, k, v, None ,causal, scale),
    }
    dO = torch.randn_like(q).to(device="cuda")
    ms = triton.testing.do_bench(lambda: attention[provider]().backward(dO),grad_to_none=[q,k,v])

    # For backward, it first does a forward pass then compute S,dV,dP,dQ,dK so 5x 2dN^2
    flops = ((4 * B * H * N**2 * D) + (10 * B * H * N**2 * D)) * (0.5 if causal else 1)
    return flops / ms * 1e-9  # TFLOP/s


bench_forward.run(print_data=True, save_path="results")
bench_backward.run(print_data=True, save_path="results")
