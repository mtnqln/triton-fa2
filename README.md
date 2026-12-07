# Triton FA2 kernel benchmark

A FlashAttention 2 implementation in Triton (forward and backward, causal and non-causal), tested against a naive PyTorch reference and benchmarked against PyTorch SDPA, naive attention, and naive attention with `torch.compile`.


## Results
All results: FP16, batch 2, 16 heads, head dim 64. Throughput in TFLOP/s, counting `4·B·H·N²·d` FLOPs for the forward (halved for causal attention) and 3.5× that for forward + backward. Naive attention is skipped at N = 4096, where it runs out of memory. Raw numbers are in `results/` (CSV).
 
> **Setup.** Run on a Jetson Orin Nano Super (Ampere, 8 SMs, 8 GB of DRAM shared between CPU and GPU), JetPack 7.2, CUDA 13.2, PyTorch 2.15, Triton 3.9. Power mode `MAXN_SUPER`, clocks pinned with `sudo jetson_clocks`.

### Forward
 
| Causal | Non-causal |
|---|---|
| ![forward causal](results/attention-forward-causal=True.png) | ![forward non-causal](results/attention-forward-causal=False.png) |
 
### Forward + backward
 
| Causal | Non-causal |
|---|---|
| ![backward causal](results/attention-backward-causal=True.png) | ![backward non-causal](results/attention-backward-causal=False.png) |

### Takeaways
 
- **Forward**: the Triton kernel reaches 88–97% of SDPA's FlashAttention backend, and is 10–25× faster than naive attention.
- **Backward**: on par with SDPA at small N (and faster in the causal case at N = 512), then the gap grows with N, down to 70–76% at N = 4096. A likely cause is the two-kernel design (`dK`/`dV`, then `dQ`), which recomputes the attention scores and `dP` twice.
- **Naive attention** materializes the N × N score matrix: it is memory-bound and runs out of memory at N = 4096, which is exactly what FlashAttention avoids.
- **`torch.compile`** matches SDPA in the non-causal forward: Inductor recognizes the `softmax(QKᵀ)·V` pattern and replaces it with a fused attention kernel. With the causal mask written as a masked fill, the pattern is not recognized, and the compiled version only gets a 2–3× gain over naive attention.

### Comparison with the previous environment
 
Earlier runs, on JetPack 6.2 with the NGC PyTorch container (`25.06-py3-igpu`) and an earlier version of the kernel, are in `results-jetpack6.2/`.
 
| Forward, causal | Forward + backward, causal |
|---|---|
| ![forward causal, JetPack 6.2](results-jetpack6.2/attention-forward-causal.png) | ![backward causal, JetPack 6.2](results-jetpack6.2/attention-backward-causal.png) |
 
 Running the same code with Jetpack7.2 and the new stack made the backward ~55% faster (from 1.7–1.9 to 2.6–3.0 TFLOP/s in the causal case), due to a new Triton compiler. The backward then got its causal optimization and autotuning, which roughly doubled it again (up to 5.6 TFLOP/s).
 
Note: the JetPack 6.2 forward + backward plot counts only the forward FLOPs, so its values are 3.5× lower than with the convention used above; the numbers in this section are converted.

## Implementation notes
 
- Forward: one program (i.e. one Cuda block) per block of queries, online softmax, causal attention split into an unmasked stage (blocks left of the diagonal) and a masked stage (the diagonal block); blocks above the diagonal are skipped.
- Backward: `D = rowsum(dO ∘ O)` is precomputed, `P` is recomputed from the stored logsumexp, and two kernels compute `dK`/`dV` (key block fixed, loop over queries) and `dQ` (query block fixed, loop over keys).
- Both backward kernels skip the fully masked blocks in causal mode
- All kernels are autotuned by Triton to find the best parameters combinations (BLOCK_SIZE_Q, BLOCK_SIZE_KV)
- Limitation: `SEQ_LEN` must be a multiple of 128.
 
## Usage
The project has fixed torch and triton version. torch==2.15 and triton==3.9

**uv**
```bash
uv sync
uv run pytest
uv run -m benchmarks.bench
```
**pip**
```bash
python -m venv .venv
source .venv/bin/activate # .fish if your shell is fish
pip install .
pytest
python -m benchmarks.bench
```
**docker**

In a container/environment that already provides PyTorch and Triton,
install the package without its dependencies instead: `pip install -e . --no-deps` (using setuptools as build backend) and the rest of the libraries: `pip install pandas matplotlib pytest`

You can find and use a container for the Jetson with Jetpack7.2 using:
```bash
docker pull nvcr.io/nvidia/pytorch:26.09-py3 # triton 3.8 ; cuda 13.4 ; torch 2.14
docker run -it --ipc=host --runtime=nvidia --volume ~/path_to_this_project:/workspace nvcr.io/nvidia/pytorch:26.09-py3
```

## A few ideas

- Use `exp2` with the scale folded into Q, and widen the forward autotune space.
- Profile the backward at large N, and try a single-pass backward.
- Support arbitrary sequence lengths with masked loads.

## Credits
Based on Umar Jamil's FlashAttention video and the official Triton fused-attention tutorial
