"""2D sine positional encoding from metric cell-centre coordinates."""
from __future__ import annotations

import math

import torch

Tensor = torch.Tensor


def sine_pos_encoding_2d(
    centers: Tensor,
    xy_min: tuple[float, float],
    xy_max: tuple[float, float],
    dim: int,
    temperature: float = 10000.0,
) -> Tensor:
    """centers [H, W, 2] metric (x, y) -> [H*W, dim], row-major (y, x).

    Coordinates are normalised to [0, 2*pi] over the range; the first dim/2 channels encode y,
    the rest x (as in Mask2Former).
    """
    assert centers.ndim == 3 and centers.shape[-1] == 2, f"bad centers {tuple(centers.shape)}"
    assert dim % 4 == 0, "dim must be divisible by 4"
    half = dim // 2
    lo = centers.new_tensor(xy_min)
    hi = centers.new_tensor(xy_max)
    norm = (centers - lo) / (hi - lo) * (2 * math.pi)  # [H, W, 2]
    freq = torch.arange(half // 2, device=centers.device, dtype=torch.float32)
    freq = temperature ** (freq / (half // 2))  # [half/2]

    def enc(v: Tensor) -> Tensor:  # [H, W] -> [H, W, half]
        a = v[..., None] / freq
        return torch.stack([a.sin(), a.cos()], dim=-1).flatten(-2)

    pe = torch.cat([enc(norm[..., 1]), enc(norm[..., 0])], dim=-1)  # [H, W, dim]
    return pe.flatten(0, 1)
