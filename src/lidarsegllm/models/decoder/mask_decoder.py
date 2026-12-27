"""Mask2Former-style transformer decoder over the BEV pyramid, with point-level masks."""
from __future__ import annotations

import torch
import torch.nn as nn

from ...config import DecoderConfig
from ...types import LidarFeatures
from ...utils.indexing import scatter_mean_cells
from .class_head import ConditionClassHead
from .layers import MLP, DecoderLayer
from .pos_encoding import sine_pos_encoding_2d

Tensor = torch.Tensor
NUM_LEVELS = 3


class MaskTransformerDecoder(nn.Module):
    def __init__(self, cfg: DecoderConfig, pyramid_channels: list[int], d_llm: int,
                 point_cloud_range: tuple[float, ...]):
        super().__init__()
        assert len(pyramid_channels) == NUM_LEVELS, "expected a 3-level BEV pyramid"
        d = cfg.d_model
        self.cfg, self.xy_range = cfg, point_cloud_range
        self.input_proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, d, 1), nn.GroupNorm(32, d)) for c in pyramid_channels)
        self.level_embed = nn.Embedding(NUM_LEVELS, d)
        self.layers = nn.ModuleList(
            DecoderLayer(d, cfg.num_heads, cfg.ffn_dim, cfg.dropout) for _ in range(cfg.num_layers))
        self.norm = nn.LayerNorm(d)
        self.mask_embed = MLP(d, d, d, cfg.mask_embed_layers)
        self.class_head = ConditionClassHead(d, d_llm, cfg.learnable_logit_scale)

    def _memory(self, feats: LidarFeatures) -> tuple[list[Tensor], list[Tensor]]:
        assert len(feats.bev_pyramid) == NUM_LEVELS
        mems, poss = [], []
        for i, (x, centers) in enumerate(zip(feats.bev_pyramid, feats.bev_cell_centers)):
            m = self.input_proj[i](x).flatten(2).transpose(1, 2) + self.level_embed.weight[i]
            pe = sine_pos_encoding_2d(centers, self.xy_range[:2], self.xy_range[3:5], self.cfg.d_model)
            mems.append(m), poss.append(pe[None].to(m.dtype))
        return mems, poss

    def _predict(self, q: Tensor, point_emb: Tensor, cond: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        qn = self.norm(q)
        masks = torch.einsum("bnd,bpd->bnp", self.mask_embed(qn), point_emb)
        return self.class_head(qn, cond, valid), masks

    @torch.no_grad()
    def _attn_mask(self, masks: Tensor, cell_idx: Tensor, num_cells: int) -> Tensor:
        """Point masks [B,N,P] -> BEV attention mask [B,N,HW] (True = attend); empty cells are masked."""
        prob = scatter_mean_cells(masks.float().sigmoid(), cell_idx, num_cells)
        allowed = prob >= 0.5
        return allowed | ~allowed.any(-1, keepdim=True)  # never mask a query completely

    def forward(self, queries: Tensor, query_pos: Tensor, feats: LidarFeatures, point_emb: Tensor,
                cond: Tensor, class_valid: Tensor):
        """-> (pred_logits [B,N,K+1], pred_masks [B,N,P], aux list of dicts, query_embeds [B,N,D] after the final norm)."""
        assert point_emb.shape[:2] == feats.point_mask.shape, "point embeddings / features mismatch"
        mems, poss = self._memory(feats)
        preds = [self._predict(queries, point_emb, cond, class_valid)]
        q = queries
        for i, layer in enumerate(self.layers):
            lvl = i % NUM_LEVELS
            attn_mask = None
            if self.cfg.masked_attention:
                attn_mask = self._attn_mask(preds[-1][1], feats.point_to_cell[lvl], mems[lvl].shape[1])
            q = layer(q, query_pos, mems[lvl], poss[lvl], attn_mask)
            preds.append(self._predict(q, point_emb, cond, class_valid))
        aux = [{"pred_logits": l, "pred_masks": m} for l, m in preds[:-1]]
        return preds[-1][0], preds[-1][1], aux, self.norm(q)
