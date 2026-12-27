"""View-Aware Transformer (VAT) + projector: BEV map -> LLM scene tokens.

Ported from LiDAR-LLM's `forward_lidar` (https://github.com/Yangsenqiao/LiDAR-LLM, model.py, commit 57edc01):
1x1 conv -> + view embeddings by azimuth sector (6 views) -> Linear+LayerNorm -> BLIP-2 Q-Former
(vendored from LAVIS, 576 queries, cross-attention every 2 layers) -> vision_proj to the LLM width.
Parameter names match upstream (bev_conv1, bev_proj, bev_proj_norm, angle_pos_embd, Qformer, query_tokens,
vision_proj). Differences, all deliberate: the view mask sum is computed as an einsum (same result, far less
memory); the view index is always -1 (whole scene), so the queries get the mean view embedding; the mean
token / L2-normalisation are config flags (see VATConfig); the input has `in_channels` channels (ours: 256).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import VATConfig
from ...third_party.lavis_qformer.Qformer import BertConfig, BertLMHeadModel

Tensor = torch.Tensor

# From upstream: degree ranges of the 6 views (azimuth, 0 = front).
VIEW_RANGE = [
    [[0, 35], [325, 360]],  # FRONT
    [[270, 340]],  # FRONT_LEFT
    [[20, 90]],  # FRONT_RIGHT
    [[125, 235]],  # BACK
    [[75, 145]],  # BACK_LEFT
    [[215, 285]],  # BACK_RIGHT
]


def generate_view_masks(h: int, w: int) -> Tensor:
    """Upstream `generate_angles` without the channel dim: [6, H, W] bool."""
    assert h == w, "upstream's view masks assume a square BEV"
    x = torch.arange(-w // 2, w // 2)
    y = torch.arange(-h // 2, h // 2)
    xx, yy = torch.meshgrid(x, y, indexing="ij")
    angles = (torch.atan2(xx, yy) * 180 / 3.14159265 + 360) % 360
    masks = torch.zeros(len(VIEW_RANGE), h, w, dtype=torch.bool)
    for i, ranges in enumerate(VIEW_RANGE):
        for lo, hi in ranges:
            masks[i] |= (angles >= lo) & (angles <= hi)
    return masks


class ViewAwareTransformer(nn.Module):
    def __init__(self, in_channels: int, cfg: VATConfig, out_dim: int):
        super().__init__()
        self.cfg, w = cfg, cfg.width
        self.num_tokens = cfg.num_queries + int(cfg.include_mean_token)
        self.bev_conv1 = nn.Conv2d(in_channels, w, kernel_size=1)
        self.bev_proj = nn.Linear(w, w)
        self.bev_proj_norm = nn.LayerNorm(w)
        self.vision_proj = nn.Linear(w, out_dim)
        self.angle_pos_embd = nn.Parameter(torch.ones(len(VIEW_RANGE), 1, 1, 1, w))  # ones, as upstream
        self.Qformer, self.query_tokens = self._init_qformer(cfg)
        self._masks: dict[tuple, Tensor] = {}

    @staticmethod
    def _init_qformer(cfg: VATConfig):
        """Upstream `init_Qformer`: BERT with query cross-attention; text-side embeddings / FFNs dropped."""
        conf = BertConfig.from_pretrained(cfg.bert_name)
        conf.encoder_width, conf.add_cross_attention = cfg.width, True
        conf.cross_attention_freq, conf.query_length = cfg.cross_attention_freq, cfg.num_queries
        if cfg.init_bert_weights:
            qformer = BertLMHeadModel.from_pretrained(cfg.bert_name, config=conf)
        else:
            qformer = BertLMHeadModel(conf)
        query_tokens = nn.Parameter(torch.zeros(1, cfg.num_queries, conf.hidden_size))
        query_tokens.data.normal_(mean=0.0, std=conf.initializer_range)
        qformer.cls = None
        qformer.bert.embeddings.word_embeddings = None
        qformer.bert.embeddings.position_embeddings = None
        for layer in qformer.bert.encoder.layer:
            layer.output = None
            layer.intermediate = None
        return qformer, query_tokens

    def _view_masks(self, h: int, w: int, device) -> Tensor:
        key = (h, w, str(device))
        if key not in self._masks:
            self._masks[key] = generate_view_masks(h, w).to(device)
        return self._masks[key]

    def forward(self, bev: Tensor, view_index: Tensor | None = None) -> Tensor:
        """bev [B,C,H,W], view_index [B] long (0..5 = one camera view, -1 / None = whole scene)
        -> scene tokens [B, num_tokens, out_dim]. As upstream, the selected view's embedding is added to the queries
        (the mean of the six when the index is -1)."""
        b, c, h, w = bev.shape
        x = self.bev_conv1(bev.float()).permute(0, 2, 3, 1)  # [B,H,W,width]
        views = self.angle_pos_embd.view(len(VIEW_RANGE), -1)  # [6,width]
        x = x + torch.einsum("vhw,vc->hwc", self._view_masks(h, w, bev.device).to(x.dtype), views)
        x = self.bev_proj_norm(self.bev_proj(x)).reshape(b, h * w, -1)
        att = torch.ones(x.shape[:-1], dtype=torch.long, device=x.device)
        if view_index is None:
            view_index = torch.full((b,), -1, dtype=torch.long, device=bev.device)
        assert view_index.shape == (b,) and int(view_index.max()) < len(VIEW_RANGE), "bad view_index"
        sel = torch.where((view_index >= 0)[:, None], views[view_index.clamp(min=0)], views.mean(0, keepdim=True))
        queries = self.query_tokens.expand(b, -1, -1) + sel[:, None]
        out = self.Qformer.bert(query_embeds=queries, encoder_hidden_states=x,
                                encoder_attention_mask=att, return_dict=True).last_hidden_state
        if self.cfg.include_mean_token:
            out = torch.cat([out.mean(dim=1, keepdim=True), out], dim=1)
        out = self.vision_proj(out)
        return F.normalize(out, dim=-1) if self.cfg.l2_normalize else out
