"""Condition-embedding classifier: query embedding vs class-name condition, plus a no-object logit."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP

Tensor = torch.Tensor
PAD_LOGIT = -1e4


class ConditionClassHead(nn.Module):
    def __init__(self, d_model: int, d_llm: int, learnable_logit_scale: bool = True):
        super().__init__()
        self.cls_embed = MLP(d_model, d_model, d_model, 2)
        self.cond_proj = MLP(d_llm, d_model, d_model, 2)
        self.no_object = nn.Parameter(torch.randn(d_model) * 0.02)
        init = torch.tensor(math.log(1 / 0.07))
        if learnable_logit_scale:
            self.logit_scale = nn.Parameter(init)
        else:
            self.register_buffer("logit_scale", init)

    def forward(self, q: Tensor, cond: Tensor, class_valid: Tensor) -> Tensor:
        """q [B,N,D], cond [B,K,D_llm], class_valid [B,K] -> logits [B,N,K+1] (float32)."""
        assert cond.shape[:2] == class_valid.shape and q.shape[0] == cond.shape[0]
        with torch.autocast(device_type=q.device.type, enabled=False):  # cosine logits x ~14: keep fp32
            qe = F.normalize(self.cls_embed(q.float()).float(), dim=-1)
            ce = F.normalize(self.cond_proj(cond.float()).float(), dim=-1)
            ne = F.normalize(self.no_object.float(), dim=-1)
            scale = self.logit_scale.float().clamp(max=math.log(100.0)).exp()
            cls = scale * torch.einsum("bnd,bkd->bnk", qe, ce)
            cls = cls.masked_fill(~class_valid[:, None], PAD_LOGIT)
            return torch.cat([cls, (scale * qe @ ne)[..., None]], dim=-1)
