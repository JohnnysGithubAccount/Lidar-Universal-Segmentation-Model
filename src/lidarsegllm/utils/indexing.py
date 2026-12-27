"""Point <-> BEV-cell scatter / gather helpers."""
from __future__ import annotations

import torch

Tensor = torch.Tensor


def sparse_to_bev_max(feats: Tensor, indices: Tensor, batch_size: int, h: int, w: int) -> Tensor:
    """Max over z of sparse features. feats [N,C], indices [N,4] (b,z,y,x) -> [B,C,H,W] (empty = 0)."""
    assert feats.ndim == 2 and indices.shape == (feats.shape[0], 4)
    cell = (indices[:, 0].long() * h + indices[:, 2].long()) * w + indices[:, 3].long()
    out = feats.new_zeros(batch_size * h * w, feats.shape[1])
    out.scatter_reduce_(0, cell[:, None].expand(-1, feats.shape[1]), feats, reduce="amax", include_self=False)
    return out.view(batch_size, h, w, -1).permute(0, 3, 1, 2).contiguous()


def cell_centers(xy_min: tuple[float, float], cell_size: tuple[float, float], h: int, w: int, device) -> Tensor:
    """Metric (x, y) of every cell centre -> [H, W, 2]."""
    xs = xy_min[0] + (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * cell_size[0]
    ys = xy_min[1] + (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * cell_size[1]
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


def scatter_mean_cells(values: Tensor, cell_idx: Tensor, num_cells: int) -> Tensor:
    """Mean of per-point values inside each BEV cell (0 for empty cells).

    values [B,N,P], cell_idx [B,P] long (-1 = ignore) -> [B,N,num_cells].
    """
    b, n, p = values.shape
    assert cell_idx.shape == (b, p), f"{tuple(cell_idx.shape)} vs {(b, p)}"
    idx = torch.where(cell_idx < 0, torch.full_like(cell_idx, num_cells), cell_idx)
    sums = values.new_zeros(b, n, num_cells + 1).scatter_add_(2, idx[:, None].expand(b, n, p), values)
    counts = values.new_zeros(b, 1, num_cells + 1).scatter_add_(2, idx[:, None], values.new_ones(b, 1, p))
    return (sums / counts.clamp(min=1.0))[..., :num_cells]
