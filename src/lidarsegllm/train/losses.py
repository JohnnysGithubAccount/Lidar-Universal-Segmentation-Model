"""Mask2Former-style set loss on points: Hungarian matching + CE (with no-object) + BCE + dice, deep supervision.

The pairwise-cost and mask-loss functions are Hugging Face's Mask2Former ones (the same code X2SAM uses); only the
point sampling and the matching loop are written for point clouds. Only `valid` points (labelled, in range, real)
contribute: unlabelled points are unknown, not background.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from transformers.models.mask2former.modeling_mask2former import (
    dice_loss, pair_wise_dice_loss, pair_wise_sigmoid_cross_entropy_loss, sigmoid_cross_entropy_loss)

from ..types import SegOutput

Tensor = torch.Tensor


@dataclass
class LossConfig:
    num_points: int = 12544  # sampled valid points per scan for matching and mask losses
    w_cls: float = 2.0
    w_mask: float = 5.0
    w_dice: float = 5.0
    eos_coef: float = 0.1  # weight of the no-object class
    w_name: float = 1.0  # name-embedding cosine loss (needs out.name_embeds and targets' name_emb)
    w_lm: float = 1.0  # LM loss weight (applied in the run loop; X2SAM uses 1.0)


class SetCriterion(nn.Module):
    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg

    @torch.no_grad()
    def _match(self, logits: Tensor, masks: Tensor, tgt: dict, sel: Tensor) -> tuple[Tensor, Tensor]:
        """logits [N,K+1], masks [N,P] -> (query idx, target idx) of the Hungarian assignment."""
        prob = logits.softmax(-1)
        pm, tm = masks[:, sel].float(), tgt["masks"][:, sel].float()
        cost = (self.cfg.w_cls * -prob[:, tgt["labels"]] + self.cfg.w_mask * pair_wise_sigmoid_cross_entropy_loss(pm, tm)
                + self.cfg.w_dice * pair_wise_dice_loss(pm, tm))
        r, c = linear_sum_assignment(cost.float().cpu().numpy())
        return torch.as_tensor(r, device=logits.device), torch.as_tensor(c, device=logits.device)

    def _set_loss(self, logits: Tensor, masks: Tensor, targets: list, sels: list, num_masks: float, name_embeds=None):
        """One prediction set. logits [B,N,K+1], masks [B,N,P]. targets[b] is None for samples without seg targets."""
        logits, masks = logits.float(), masks.float()
        b, n, k1 = logits.shape
        cls_t = torch.full((b, n), k1 - 1, dtype=torch.long, device=logits.device)  # no-object everywhere
        l_mask = l_dice = l_name = logits.new_zeros(())
        for i, (tg, sel) in enumerate(zip(targets, sels)):
            if tg is None or sel is None or tg["labels"].numel() == 0:
                continue
            q, t = self._match(logits[i], masks[i], tg, sel)
            cls_t[i, q] = tg["labels"][t]
            src, dst = masks[i][q][:, sel].float(), tg["masks"][t][:, sel].float()
            l_mask = l_mask + sigmoid_cross_entropy_loss(src, dst, num_masks)
            l_dice = l_dice + dice_loss(src, dst, num_masks)
            if name_embeds is not None and tg.get("name_emb") is not None:
                l_name = l_name + (1 - F.cosine_similarity(name_embeds[i][q].float(), tg["name_emb"][t], dim=-1)).sum() / num_masks
        w = torch.ones(k1, device=logits.device)
        w[-1] = self.cfg.eos_coef
        use = torch.tensor([t is not None for t in targets], device=logits.device)
        l_cls = F.cross_entropy(logits[use].transpose(1, 2), cls_t[use], weight=w) if bool(use.any()) else logits.new_zeros(())
        return l_cls, l_mask, l_dice, l_name

    def forward(self, out: SegOutput, targets: list) -> dict[str, Tensor]:
        """targets[b]: None (no seg loss for this sample) or dict(labels [M], masks [M,P_max] bool, valid [P_max] bool,
        optional name_emb [M,E]). Returns the weighted sum under 'loss' plus the parts for logging."""
        sels = []
        for i, tg in enumerate(targets):
            if tg is None:
                sels.append(None)
                continue
            ok = (tg["valid"] & out.point_mask[i] & out.in_range[i]).nonzero().squeeze(1)
            sels.append(ok[torch.randperm(len(ok), device=ok.device)[: self.cfg.num_points]] if len(ok) else None)
        num_masks = max(1.0, float(sum(t["labels"].numel() for t, s in zip(targets, sels) if t is not None and s is not None)))
        sets = [(a["pred_logits"], a["pred_masks"], None) for a in out.aux] + [(out.pred_logits, out.pred_masks, out.name_embeds)]
        total = {"loss_cls": 0.0, "loss_mask": 0.0, "loss_dice": 0.0}
        name_loss = 0.0
        for j, (lg, mk, ne) in enumerate(sets):
            c, m, d, nm = self._set_loss(lg, mk, targets, sels, num_masks, ne)
            total["loss_cls"] = total["loss_cls"] + c
            total["loss_mask"] = total["loss_mask"] + m
            total["loss_dice"] = total["loss_dice"] + d
            if j == len(sets) - 1:
                name_loss = nm  # final prediction only
        loss = (self.cfg.w_cls * total["loss_cls"] + self.cfg.w_mask * total["loss_mask"] + self.cfg.w_dice * total["loss_dice"]
                + self.cfg.w_name * name_loss)
        return {"loss": loss, "loss_name": name_loss, **total}
