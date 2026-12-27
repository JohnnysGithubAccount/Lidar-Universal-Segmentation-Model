"""Mask2Former decoder building blocks (post-norm). Attention masks are bool with True = may attend."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor


class MLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, num_layers: int):
        super().__init__()
        dims = [d_in] + [d_hidden] * (num_layers - 1) + [d_out]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.h, self.dropout = num_heads, dropout
        self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model) for _ in range(4))

    def forward(self, q: Tensor, k: Tensor, v: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        """q [B,Nq,D], k/v [B,Nk,D], attn_mask [B,Nq,Nk] bool (True = attend) -> [B,Nq,D]."""
        b, nq, d = q.shape
        split = lambda x: x.view(b, x.shape[1], self.h, d // self.h).transpose(1, 2)  # noqa: E731
        if attn_mask is not None:
            assert attn_mask.shape == (b, nq, k.shape[1]), f"mask {tuple(attn_mask.shape)}"
            attn_mask = attn_mask[:, None]
        out = F.scaled_dot_product_attention(split(self.q(q)), split(self.k(k)), split(self.v(v)),
                                             attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(b, nq, d))


class MaskedCrossAttentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn, self.norm, self.drop = MultiHeadAttention(d_model, num_heads, dropout), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, query: Tensor, query_pos: Tensor, memory: Tensor, memory_pos: Tensor,
                attn_mask: Tensor | None) -> Tensor:
        out = self.attn(query + query_pos, memory + memory_pos, memory, attn_mask)
        return self.norm(query + self.drop(out))


class SelfAttentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn, self.norm, self.drop = MultiHeadAttention(d_model, num_heads, dropout), nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, query: Tensor, query_pos: Tensor) -> Tensor:
        qk = query + query_pos
        return self.norm(query + self.drop(self.attn(qk, qk, query)))


class FFNLayer(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.ReLU(True), nn.Dropout(dropout), nn.Linear(ffn_dim, d_model))
        self.norm, self.drop = nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x + self.drop(self.net(x)))


class DecoderLayer(nn.Module):
    """masked cross-attn -> self-attn -> FFN."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.cross = MaskedCrossAttentionLayer(d_model, num_heads, dropout)
        self.self_attn = SelfAttentionLayer(d_model, num_heads, dropout)
        self.ffn = FFNLayer(d_model, ffn_dim, dropout)

    def forward(self, query, query_pos, memory, memory_pos, attn_mask):
        query = self.cross(query, query_pos, memory, memory_pos, attn_mask)
        return self.ffn(self.self_attn(query, query_pos))
