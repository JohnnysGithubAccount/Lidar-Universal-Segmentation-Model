"""Shared dataclasses passed between model modules."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

Tensor = torch.Tensor


@dataclass
class LidarFeatures:
    """Encoder output. P_max = longest scan in the batch; scales are coarse -> fine.

    bev_final:         [B, C, H, W]                final BEV map (input of the VAT)
    bev_pyramid:       3 x [B, C_s, H_s, W_s]      decoder memory
    bev_cell_centers:  3 x [H_s, W_s, 2]           metric (x, y) of each cell centre
    point_voxel_feats: [B, P_max, C_v]             finest sparse-voxel feature per point (0 if invalid)
    point_xy_norm:     [B, P_max, 2]               (x, y) scaled to [-1, 1] over the range (grid_sample order)
    point_to_cell:     3 x [B, P_max] long         flat cell index iy * W_s + ix, -1 if invalid
    point_mask:        [B, P_max] bool             True for real (non-padding) points
    in_range:          [B, P_max] bool             real point inside the voxel range
    bev_final_level:   index in the pyramid that has bev_final's resolution
    """

    bev_final: Tensor
    bev_pyramid: list[Tensor]
    bev_cell_centers: list[Tensor]
    point_voxel_feats: Tensor
    point_xy_norm: Tensor
    point_to_cell: list[Tensor]
    point_mask: Tensor
    in_range: Tensor
    bev_final_level: int = 1


@dataclass
class PromptBatch:
    """Tokenised prompt. Text tensors are *without* scene tokens; positions are *with* them.

    input_ids:        [B, L_text] long   text ids (special ids are >= the LLM vocab size)
    attention_mask:   [B, L_text] long   1 for real tokens (right padded)
    scene_start:      [B] long           text index at which the scene tokens are spliced in
    seg_index:        [B] long           position of <SEG> in the spliced sequence
    class_spans:      [B, K_max, 2] long [start, end) of each class name, markers excluded (spliced coords)
    class_end_index:  [B, K_max] long    position of each </p> (spliced coords)
    class_valid:      [B, K_max] bool; a sample with no class names has all False (the model then
                      uses h_seg as its single class condition, as X2SAM does for referring / reasoning)
    labels:           [B, L_text+S] long LM targets in spliced coords; -100 = ignore. Only the optional
                      response text and its <SEG> are labelled.
    num_scene_tokens: number of spliced scene tokens
    """

    input_ids: Tensor
    attention_mask: Tensor
    scene_start: Tensor
    seg_index: Tensor
    class_spans: Tensor
    class_end_index: Tensor
    class_valid: Tensor
    labels: Tensor
    num_scene_tokens: int


@dataclass
class SegOutput:
    """pred_logits [B,N,K_max+1] (last = no-object); pred_masks [B,N,P_max] point logits.

    aux: one {"pred_logits", "pred_masks"} dict per intermediate prediction (deep supervision).
    """

    pred_logits: Tensor
    pred_masks: Tensor
    aux: list[dict[str, Tensor]] = field(default_factory=list)
    class_valid: Tensor | None = None  # [B, K_max]
    point_mask: Tensor | None = None  # [B, P_max]
    in_range: Tensor | None = None  # [B, P_max]
    name_embeds: Tensor | None = None  # [B, N, name_embed_dim] per-query name embedding (None if disabled)
    lm_logits: Tensor | None = None  # [N_resp, vocab+special] logits at labelled response positions (shifted)
    lm_targets: Tensor | None = None  # [N_resp] their target ids (compute CE outside the model)
