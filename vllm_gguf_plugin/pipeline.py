# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which GGUF tensors a pipeline-parallel rank needs.

Without this every rank reads (and converts) every tensor of every shard,
then hands the model weights it drops (``is_pp_missing_parameter``). An
adapter can instead leave the other ranks' tensors out of its name map: the
GGUF iterator skips names that are not in the map before touching their
data, so unselected tensors are never read.

The rule follows vLLM's layout: decoder layer ``N`` (GGUF ``blk.N.``) lives
on the rank whose ``get_pp_indices`` range holds it, the input embedding on
the first rank, the final norm and LM head on the last, and multimodal
encoders on the first.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineStage:
    """One rank's share of a pipeline-parallel model."""

    rank: int
    world_size: int
    #: Decoder layers this rank builds.
    layers: range

    def __post_init__(self) -> None:
        if not 0 <= self.rank < self.world_size:
            raise ValueError(
                f"rank {self.rank} outside a {self.world_size}-stage pipeline"
            )

    @classmethod
    def single(cls, num_layers: int) -> PipelineStage:
        return cls(rank=0, world_size=1, layers=range(num_layers))

    @property
    def is_first(self) -> bool:
        return self.rank == 0

    @property
    def is_last(self) -> bool:
        return self.rank == self.world_size - 1


def current_stage(num_layers: int) -> PipelineStage:
    """This process's stage, as vLLM's ``make_layers`` computes it; a single
    stage when distributed state is not initialised (tests, tools)."""
    from vllm.distributed import parallel_state
    from vllm.distributed.utils import get_pp_indices

    if not parallel_state.model_parallel_is_initialized():
        return PipelineStage.single(num_layers)
    group = parallel_state.get_pp_group()
    start, end = get_pp_indices(num_layers, group.rank_in_group, group.world_size)
    return PipelineStage(
        rank=group.rank_in_group, world_size=group.world_size, layers=range(start, end)
    )


def gguf_block_index(name: str) -> int | None:
    """The decoder layer of a backbone tensor ``blk.N.…``; None otherwise
    (globals, and ``v.blk.N`` encoder blocks)."""
    head, _, rest = name.partition(".")
    if head != "blk":
        return None
    index = rest.partition(".")[0]
    return int(index) if index.isdigit() else None


_FIRST_STAGE_PREFIXES = ("v.", "mm.", "a.")
_LAST_STAGE_TENSORS = ("output.", "output_norm.")


def keep_for_stage(
    name: str,
    stage: PipelineStage,
    *,
    num_layers: int,
    tied_embeddings: bool = False,
    keep_extra_blocks: bool = False,
) -> bool:
    """Whether the rank of *stage* loads GGUF tensor *name*.

    ``blk.N`` with ``N >= num_layers`` (MTP / NextN blocks past the trunk)
    is kept only with *keep_extra_blocks*. *tied_embeddings* keeps
    ``token_embd`` on the last stage too (it doubles as the LM head).
    Unknown global tensors are kept.
    """
    block = gguf_block_index(name)
    if block is not None:
        if block >= num_layers:
            return keep_extra_blocks
        return block in stage.layers
    if name.startswith("token_embd."):
        return stage.is_first or (tied_embeddings and stage.is_last)
    if name.startswith(_LAST_STAGE_TENSORS):
        return stage.is_last
    if name.startswith(_FIRST_STAGE_PREFIXES):
        return stage.is_first
    return True
