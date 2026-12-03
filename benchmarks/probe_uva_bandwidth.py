# SPDX-License-Identifier: Apache-2.0
"""Host <-> device bandwidths that decide the GGUF MoE offload design.

Copy engine vs kernels reading pinned memory through UVA, the vec kernel's
effective PCIe rate, and copies into UVA views (weight loading). Uses about
3.4 GB of pinned memory (a GLM-5.3-Flash expert layer).
"""

import time

import torch
from gguf import GGMLQuantizationType as T
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

from vllm_gguf_plugin import ops


def timed(fn, iters: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def packed(experts: int, rows: int, blocks: int, block_bytes: int) -> torch.Tensor:
    w = torch.randint(0, 255, (experts, rows, blocks, block_bytes), dtype=torch.uint8)
    w[..., 0], w[..., 1] = 0, 0x20  # fp16 scale 0.0078
    return w.view(experts, rows, -1).pin_memory()


def main() -> None:
    E, H, N, K = 288, 4096, 2048, 8
    cpu13 = packed(E, 2 * N, H // 256, 110)  # IQ3_S
    cpu2 = packed(E, H, N // 256, 136)  # IQ4_XS
    u13 = get_accelerator_view_from_cpu_tensor(cpu13)
    u2 = get_accelerator_view_from_cpu_tensor(cpu2)
    print(f"layer bytes {(cpu13.numel() + cpu2.numel()) / 1e9:.2f} GB")

    chunk = 32
    dev = torch.empty_like(u13[:chunk])
    nbytes = dev.numel()
    dt = timed(lambda: dev.copy_(u13[:chunk]))
    print(f"copy engine, UVA view -> device: {nbytes / dt / 1e9:.1f} GB/s")
    rows = chunk * 2 * N
    dt = timed(lambda: ops.ggml_dequantize(u13[:chunk], T.IQ3_S, rows, H, None))
    print(f"IQ3_S dequantize reading through UVA: {nbytes / dt / 1e9:.1f} GB/s")
    dt = timed(lambda: ops.ggml_dequantize(dev, T.IQ3_S, rows, H, None))
    print(f"IQ3_S dequantize from VRAM: {nbytes / dt / 1e9:.1f} GB/s")

    per_expert = cpu13[0].numel() + cpu2[0].numel()
    for tokens in (1, 4, 16, 64):
        x = torch.randn(tokens, H, dtype=torch.bfloat16, device="cuda")
        ids = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(tokens)])
        ids = ids.int()

        def vec(x=x, ids=ids, tokens=tokens):
            out = ops.ggml_moe_a8_vec(x, u13, ids, K, T.IQ3_S, 2 * N, tokens)
            out = out[:, :N].contiguous()
            ops.ggml_moe_a8_vec(out, u2, ids, 1, T.IQ4_XS, H, tokens * K)

        dt = timed(vec)
        rate = tokens * K * per_expert / dt / 1e9
        print(f"vec kernel, {tokens} tokens: {dt * 1e3:.2f} ms ({rate:.1f} GB/s)")

    src = torch.randint(0, 255, cpu13[0].shape, dtype=torch.uint8)
    start = time.perf_counter()
    for e in range(64):
        u13[e].copy_(src)
    torch.cuda.synchronize()
    rate = 64 * src.numel() / (time.perf_counter() - start) / 1e9
    print(f"pageable CPU -> UVA view copy_ (weight loading): {rate:.1f} GB/s")


if __name__ == "__main__":
    main()
