"""Special-token ids and their small trainable embedding table (HF embedding matrix is not resized)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

Tensor = torch.Tensor
SPECIAL_TOKENS = ("<scene>", "</scene>", "<p>", "</p>", "<SEG>")


@dataclass(frozen=True)
class SpecialTokenIds:
    """Virtual ids placed after the LLM vocabulary: id = vocab_size + index."""

    vocab_size: int

    def id(self, token: str) -> int:
        return self.vocab_size + SPECIAL_TOKENS.index(token)

    @property
    def scene_open(self) -> int: return self.id("<scene>")
    @property
    def scene_close(self) -> int: return self.id("</scene>")
    @property
    def p_open(self) -> int: return self.id("<p>")
    @property
    def p_close(self) -> int: return self.id("</p>")
    @property
    def seg(self) -> int: return self.id("<SEG>")


class SpecialTokenEmbedding(nn.Module):
    """Embeds ids: base LLM embedding for normal ids, a small trainable table for special ids."""

    def __init__(self, vocab_size: int, dim: int, init_std: float = 0.02):
        super().__init__()
        self.ids = SpecialTokenIds(vocab_size)
        self.table = nn.Embedding(len(SPECIAL_TOKENS), dim)
        nn.init.normal_(self.table.weight, std=init_std)

    def forward(self, input_ids: Tensor, base_embed: Callable[[Tensor], Tensor]) -> Tensor:
        """input_ids [B,L] -> [B,L,D] in the base embedding's dtype."""
        v = self.ids.vocab_size
        is_special = input_ids >= v
        assert int(input_ids.max()) < v + len(SPECIAL_TOKENS), "id beyond special range"
        base = base_embed(input_ids.clamp(max=v - 1))
        spec = self.table((input_ids - v).clamp(min=0)).to(base.dtype)
        return torch.where(is_special[..., None], spec, base)
