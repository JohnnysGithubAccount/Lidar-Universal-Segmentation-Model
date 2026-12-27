"""Pad / unpad helpers and sequence splicing."""
from __future__ import annotations

import torch

Tensor = torch.Tensor


def pad_points(points: list[Tensor]) -> tuple[Tensor, Tensor]:
    """list of [P_b, C] -> (padded [B, P_max, C], mask [B, P_max] bool)."""
    assert len(points) > 0, "empty batch"
    c = points[0].shape[-1]
    for p in points:
        assert p.ndim == 2 and p.shape[-1] == c, f"expected [P, {c}] points, got {tuple(p.shape)}"
    p_max = max(p.shape[0] for p in points)
    assert p_max > 0, "all scans are empty"
    padded = points[0].new_zeros(len(points), p_max, c)
    mask = torch.zeros(len(points), p_max, dtype=torch.bool, device=points[0].device)
    for b, p in enumerate(points):
        padded[b, : p.shape[0]] = p
        mask[b, : p.shape[0]] = True
    return padded, mask


def unpad(x: Tensor, mask: Tensor) -> list[Tensor]:
    """x [B, P_max, ...], mask [B, P_max] -> list of [P_b, ...]."""
    assert x.shape[:2] == mask.shape, f"{tuple(x.shape[:2])} vs {tuple(mask.shape)}"
    return [x[b][mask[b]] for b in range(x.shape[0])]


def lengths_to_mask(lengths: Tensor, max_len: int) -> Tensor:
    """[B] -> [B, max_len] bool."""
    return torch.arange(max_len, device=lengths.device)[None] < lengths[:, None]


def splice_sequence(
    text_embeds: Tensor, text_mask: Tensor, scene: Tensor, scene_start: Tensor
) -> tuple[Tensor, Tensor]:
    """Insert scene tokens into the text embeddings at per-sample positions.

    text_embeds [B, L, D], text_mask [B, L], scene [B, S, D], scene_start [B]
    -> embeds [B, L+S, D], mask [B, L+S] (long).
    """
    b, l, d = text_embeds.shape
    s = scene.shape[1]
    assert scene.shape[0] == b and scene.shape[2] == d, f"{tuple(scene.shape)} vs {tuple(text_embeds.shape)}"
    assert text_mask.shape == (b, l) and scene_start.shape == (b,)
    j = torch.arange(l + s, device=text_embeds.device)[None]  # [1, L+S]
    st = scene_start[:, None]
    is_scene = (j >= st) & (j < st + s)
    text_idx = torch.where(j < st, j, j - s).clamp(0, l - 1)
    scene_idx = (j - st).clamp(0, s - 1)
    text_part = torch.gather(text_embeds, 1, text_idx[..., None].expand(-1, -1, d))
    scene_part = torch.gather(scene, 1, scene_idx[..., None].expand(-1, -1, d))
    embeds = torch.where(is_scene[..., None], scene_part, text_part)
    mask = torch.where(is_scene, torch.ones_like(text_idx), torch.gather(text_mask, 1, text_idx))
    return embeds, mask.long()
