# SPDX-License-Identifier: Apache-2.0
"""Time one GGUF MoE layer with experts in host memory (UVA) or on the device.

Default shape is a GLM-5.3-Flash layer: 288 experts, top-8, hidden 4096,
moe_intermediate 2048, IQ3_S gate/up and IQ4_XS down (3.36 GB packed).

    python benchmarks/bench_moe_offload.py --tokens 1 8 32 64 512 2048
"""

from __future__ import annotations

import argparse
import time

import torch
from gguf import GGML_QUANT_SIZES
from gguf import GGMLQuantizationType as T
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

from vllm_gguf_plugin.quantization.moe_kernels import (
    GGUFMoEKernel,
    run_gguf_moe,
    select_moe_kernel,
)


def packed_experts(
    ggml_type: T, experts: int, rows: int, cols: int, device: str
) -> torch.Tensor:
    """Random blocks with a small fp16 scale in the leading ``d`` field."""
    block, size = GGML_QUANT_SIZES[ggml_type]
    w = torch.randint(0, 256, (experts, rows, cols // block, size), dtype=torch.uint8)
    # fp16 0.0078 in every scale field, so random blocks stay finite.
    if ggml_type in (T.Q6_K, T.Q3_K):  # d is the last field
        w[..., size - 2], w[..., size - 1] = 0, 0x20
    else:
        w[..., 0], w[..., 1] = 0, 0x20
    if ggml_type in (T.Q2_K, T.Q4_K, T.Q5_K):  # dmin follows d
        w[..., 2], w[..., 3] = 0, 0x20
    w = w.view(experts, rows, -1)
    if device == "host":
        return get_accelerator_view_from_cpu_tensor(w.pin_memory())
    return w.cuda()


def timed(fn, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experts", type=int, default=288)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--w13-type", default="IQ3_S")
    parser.add_argument("--w2-type", default="IQ4_XS")
    parser.add_argument("--where", nargs="+", default=["host", "device"])
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 32, 512, 2048])
    parser.add_argument("--kernels", nargs="+", default=["vec", "dequant_grouped"])
    parser.add_argument("--max-vec-routes", type=int, default=4096)
    parser.add_argument("--clamp-limit", type=float, default=10.0)
    args = parser.parse_args()

    w13_type, w2_type = T[args.w13_type], T[args.w2_type]
    E, K, H, N = args.experts, args.top_k, args.hidden, args.intermediate
    for where in args.where:
        w13 = packed_experts(w13_type, E, 2 * N, H, where)
        w2 = packed_experts(w2_type, E, H, N, where)
        gb = (w13.numel() + w2.numel()) / 1e9
        print(f"# {where}: {gb:.2f} GB packed experts")
        for tokens in args.tokens:
            x = torch.randn(tokens, H, dtype=torch.bfloat16, device="cuda")
            scores = torch.rand(tokens, E, device="cuda")
            weights, ids = scores.topk(K, dim=-1)
            weights = weights.to(torch.bfloat16)
            ids = ids.int()
            auto = select_moe_kernel(
                tokens, K, E, w13_type, w2_type, host_resident=where == "host"
            )
            for name in args.kernels:
                kernel = GGUFMoEKernel(name)
                if kernel == GGUFMoEKernel.VEC and tokens * K > args.max_vec_routes:
                    continue
                if kernel == GGUFMoEKernel.MMQ and not (
                    {w13_type, w2_type} <= {T.Q4_K, T.Q6_K, T.Q3_K, T.Q5_K, T.Q2_K}
                ):
                    continue

                def run(
                    kernel=kernel,
                    x=x,
                    weights=weights,
                    ids=ids,
                    w13=w13,
                    w2=w2,
                    host=where == "host",
                ):
                    return run_gguf_moe(
                        kernel,
                        x,
                        w13,
                        w2,
                        weights,
                        ids,
                        int(w13_type),
                        int(w2_type),
                        "silu",
                        clamp_limit=args.clamp_limit,
                        w13_host_resident=host,
                        w2_host_resident=host,
                    )

                iters = 3 if tokens * K >= 512 or where == "host" else 10
                seconds = timed(run, iters)
                marker = " *" if kernel == auto else ""
                print(
                    f"{where:6s} tokens={tokens:5d} {kernel.value:16s} "
                    f"{seconds * 1e3:9.2f} ms  {seconds * 1e3 / tokens:8.3f} ms/token"
                    f"{marker}"
                )
        del w13, w2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
