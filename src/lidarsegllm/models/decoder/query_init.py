"""Learnable queries with gated <SEG> injection (content queries only)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .layers import MLP

Tensor = torch.Tensor


class QueryInit(nn.Module):
    """queries = query_feat + tanh(gate) * seg_proj(h_seg); also owns the learnable query position embeddings."""

    def __init__(self, num_queries: int, d_model: int, d_llm: int, gate_zero_init: bool = True):
        super().__init__()
        self.query_feat = nn.Embedding(num_queries, d_model)
        self.query_pos = nn.Embedding(num_queries, d_model)
        self.seg_proj = MLP(d_llm, d_model, d_model, 2)
        self.gate = nn.Parameter(torch.zeros(1) if gate_zero_init else torch.full((1,), 0.5))

    def forward(self, h_seg: Tensor | None, batch_size: int | None = None) -> tuple[Tensor, Tensor]:
        """h_seg [B,D_llm] (None = LLM-free stage 1, then give batch_size) -> (queries [B,N,D], query_pos [B,N,D])."""
        if h_seg is None:
            assert batch_size is not None, "batch_size is required without h_seg"
            return (self.query_feat.weight[None].expand(batch_size, -1, -1),
                    self.query_pos.weight[None].expand(batch_size, -1, -1))
        assert h_seg.ndim == 2, f"h_seg must be [B,D_llm], got {tuple(h_seg.shape)}"
        b = h_seg.shape[0]
        inject = torch.tanh(self.gate) * self.seg_proj(h_seg)[:, None]
        return self.query_feat.weight[None] + inject, self.query_pos.weight[None].expand(b, -1, -1)
