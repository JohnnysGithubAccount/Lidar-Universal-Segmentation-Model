"""Gather <SEG> hidden state and pool class-name spans from the LLM's last hidden states."""
from __future__ import annotations

import torch
import torch.nn as nn

from ...types import PromptBatch

Tensor = torch.Tensor


class Readout(nn.Module):
    def __init__(self, pool: str = "mean"):
        super().__init__()
        assert pool in ("mean", "end"), f"unknown pool '{pool}'"
        self.pool = pool

    def forward(self, hidden: Tensor, prompt: PromptBatch) -> tuple[Tensor, Tensor, Tensor]:
        """hidden [B,L,D] -> (h_seg [B,D], cond [B,K_max,D], class_valid [B,K_max]); float32, padded cond = 0."""
        b, l, d = hidden.shape
        assert int(prompt.seg_index.max()) < l and int(prompt.class_end_index.max()) < l, "index beyond sequence"
        hidden = hidden.float()
        h_seg = hidden[torch.arange(b, device=hidden.device), prompt.seg_index]
        valid = prompt.class_valid
        if self.pool == "end":
            cond = torch.gather(hidden, 1, prompt.class_end_index[..., None].expand(-1, -1, d))
        else:
            pos = torch.arange(l, device=hidden.device)[None, None]  # [1,1,L]
            s, e = prompt.class_spans[..., 0:1], prompt.class_spans[..., 1:2]
            w = ((pos >= s) & (pos < e) & valid[..., None]).to(hidden.dtype)  # [B,K,L]
            cond = torch.einsum("bkl,bld->bkd", w, hidden) / w.sum(-1, keepdim=True).clamp(min=1.0)
        return h_seg, cond * valid[..., None].to(cond.dtype), valid
