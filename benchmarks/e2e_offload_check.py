# SPDX-License-Identifier: Apache-2.0
"""End-to-end check: a GGUF MoE model with its experts UVA-offloaded.

    python benchmarks/e2e_offload_check.py <model.gguf> --cpu-offload-gb 2

Prints the generated text, and the GPU memory vLLM reports for the weights
in its log ("Model loading took ..."), to compare with and without offload.
"""

from __future__ import annotations

import argparse

from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--hf-config-path", default=None)
    parser.add_argument("--cpu-offload-gb", type=float, default=0.0)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    kwargs = {}
    if args.cpu_offload_gb:
        kwargs = dict(
            offload_backend="uva",
            cpu_offload_gb=args.cpu_offload_gb,
            cpu_offload_params={"experts"},
        )
    llm = LLM(
        model=args.model,
        tokenizer=args.tokenizer,
        hf_config_path=args.hf_config_path,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.5,
        enforce_eager=args.enforce_eager,
        **kwargs,
    )
    prompts = [
        "The capital of France is",
        "Write a haiku about the ocean:",
        "1, 2, 3, 4, 5,",
    ]
    outputs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=32))
    for output in outputs:
        print(repr(output.prompt), "->", repr(output.outputs[0].text))


if __name__ == "__main__":
    main()
