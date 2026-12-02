import pytest
import torch

from attn_reference.reference import naive_attention, pop_grad
from flash_attn_triton.kernels import TritonAttention


def check_op(BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM, causal, dtype=torch.float16):
    Q = (
        torch.empty(
            (BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device="cuda"
        )
        .normal_(mean=0.0, std=0.5)
        .requires_grad_()
    )
    K = (
        torch.empty(
            (BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device="cuda"
        )
        .normal_(mean=0.0, std=0.5)
        .requires_grad_()
    )
    V = (
        torch.empty(
            (BATCH_SIZE, NUM_HEADS, SEQ_LEN, HEAD_DIM), dtype=dtype, device="cuda"
        )
        .normal_(mean=0.0, std=0.5)
        .requires_grad_()
    )

    softmax_scale = 1 / (HEAD_DIM**0.5)
    dO = torch.randn_like(Q)

    # reference implementation
    ref_O, ref_dQ, ref_dK, ref_dV = naive_attention(Q,K,V,dO,causal,softmax_scale)

    # triton implementation
    tri_out = TritonAttention.apply(Q, K, V, causal, softmax_scale).half()
    tri_out.backward(dO)
    tri_dV = pop_grad(V)
    tri_dK = pop_grad(K)
    tri_dQ = pop_grad(Q)

    # compare
    rtol = 0.0
    atol = 1e-2
    print(f"Ref_O={ref_O}")
    print(f"tri_out={tri_out}")
    torch.testing.assert_close(ref_O, tri_out, atol=atol, rtol=rtol)
    torch.testing.assert_close(ref_dK, tri_dK, atol=atol, rtol=rtol)
    torch.testing.assert_close(ref_dV, tri_dV, atol=atol, rtol=rtol)
    torch.testing.assert_close(ref_dQ, tri_dQ, atol=atol, rtol=rtol)

@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("SEQ_LEN", [128, 512, 1024])
@pytest.mark.parametrize("HEAD_DIM", [64, 128])
def test_attention(SEQ_LEN, HEAD_DIM, causal):
    # Batch, num head, seq len, head dim
    check_op(2, 8, SEQ_LEN, HEAD_DIM, causal)
