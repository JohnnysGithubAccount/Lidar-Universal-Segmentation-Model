"""Top-level model: wiring only. points + class names -> point masks and class logits."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..types import SegOutput
from ..utils.padding import pad_points
from .decoder.mask_decoder import MaskTransformerDecoder
from .decoder.query_init import QueryInit
from .encoders.mink_unet_encoder import MinkUNetEncoder
from .encoders.point_embedding import PointEmbeddingHead
from .encoders.vat import ViewAwareTransformer
from .llm.llm_wrapper import LLMWrapper
from .llm.prompt_builder import PromptBuilder
from .llm.readout import Readout

Tensor = torch.Tensor


class UniversalSegModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        rng, d = cfg.encoder.point_cloud_range, cfg.decoder.d_model
        self.llm = None
        if cfg.use_llm:
            self.llm = LLMWrapper(cfg.llm)
            d_llm = self.llm.hidden_size
        else:
            d_llm = cfg.llm_hidden_size
            self.objectness_cond = nn.Parameter(torch.randn(1, 1, d_llm) * 0.02)  # the single "object" class condition
        self.encoder = MinkUNetEncoder(cfg.encoder)
        if cfg.use_llm:
            self.vat = ViewAwareTransformer(self.encoder.bev_channels, cfg.vat, d_llm)
            self.prompt_builder = PromptBuilder(self.llm.tokenizer, self.llm.special.ids, cfg.prompt, self.vat.num_tokens)
            self.readout = Readout(cfg.prompt.pool)
        self.query_init = QueryInit(cfg.decoder.num_queries, d, d_llm, cfg.decoder.gate_zero_init)
        self.point_head = PointEmbeddingHead(d, self.encoder.point_voxel_dim, self.encoder.pyramid_channels[-1], rng)
        self.decoder = MaskTransformerDecoder(cfg.decoder, self.encoder.pyramid_channels, d_llm, rng)
        self.name_head = (nn.Sequential(nn.Linear(d, d), nn.ReLU(True), nn.Linear(d, cfg.name_embed_dim))
                          if cfg.name_embed_dim > 0 else None)

    def forward(self, points: list[Tensor], class_names: list[list[str]] | None = None,
                instructions: list[str] | None = None, responses: list[str | None] | None = None,
                view_index: Tensor | None = None) -> SegOutput:
        """points: B x [P_b, 4]; class_names: B lists of names (a sample may have none: referring / reasoning, then
        h_seg is its single class condition). instructions / responses: optional per-sample text (the response, e.g.
        a caption or reasoning, is placed before <SEG> and labelled for the LM loss). view_index [B]: see the VAT.
        With cfg.use_llm=False all text arguments are ignored and the output has a single "object" class (K_max=1)."""
        feats = self.encoder(points)
        padded, _ = pad_points(points)
        lm_logits = lm_targets = None
        if self.llm is None:
            b = len(points)
            cond = self.objectness_cond.expand(b, -1, -1)
            valid = torch.ones(b, 1, dtype=torch.bool, device=padded.device)
            queries, query_pos = self.query_init(None, b)
        else:
            assert class_names is not None and len(points) == len(class_names), "one class list per scan"
            scene = self.vat(feats.bev_final, view_index)  # [B, S, D_llm]
            prompt = self.prompt_builder.build(class_names, padded.device, instructions, responses)
            hidden = self.llm(prompt, scene)  # [B, L, D_llm]
            h_seg, cond, valid = self.readout(hidden, prompt)
            no_names = ~valid.any(1)  # referring / instruction / reasoning: the <SEG> state is the condition
            if bool(no_names.any()):
                cond = cond.clone()
                cond[no_names, 0] = h_seg[no_names]
                valid = valid.clone()
                valid[no_names, 0] = True
            queries, query_pos = self.query_init(h_seg)
            lm_logits, lm_targets = self.llm.lm_logits(hidden, prompt.labels)
        point_emb = self.point_head(padded, feats)
        logits, masks, aux, q_emb = self.decoder(queries, query_pos, feats, point_emb, cond, valid)
        names = self.name_head(q_emb) if self.name_head is not None else None
        return SegOutput(pred_logits=logits, pred_masks=masks, aux=aux, class_valid=valid,
                         point_mask=feats.point_mask, in_range=feats.in_range, name_embeds=names,
                         lm_logits=lm_logits, lm_targets=lm_targets)
