import torch


def pop_grad(t: torch.Tensor) -> torch.Tensor:
    """Retrieve the gradient of the tensor and set the new one to None"""
    assert t.grad is not None, "Gradient has not been calculated"
    g = t.grad.clone()
    t.grad = None
    return g

def naive_attention(Q, K, V, dO, causal, softmax_scale):
    N = Q.shape[-2] # SEQ_LEN
    MASK = torch.tril(torch.ones((N,N),device="cuda"))
    S = Q@K.transpose(-2,-1) * softmax_scale
    if causal:
        S[:,:,MASK==0.] = float("-inf")
    P = torch.softmax(S.float(),dim=-1).half() # half=to(fp16)
    ref_O = P@V
    if dO is not None:
        ref_O.backward(dO)
        ref_dQ = pop_grad(Q)
        ref_dK = pop_grad(K)
        ref_dV = pop_grad(V)
        return ref_O, ref_dQ, ref_dK, ref_dV
    return ref_O
