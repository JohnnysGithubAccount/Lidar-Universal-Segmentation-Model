"""PointEmbeddingHead: per-point embeddings the query mask embeddings are dotted with."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...types import LidarFeatures

Tensor = torch.Tensor


class PointEmbeddingHead(nn.Module):
    """Fuses raw (xyz, intensity), the finest voxel feature and the finest BEV feature at the point's xy."""

    def __init__(self, d_model: int, voxel_dim: int, bev_dim: int, point_cloud_range: tuple[float, ...]):
        super().__init__()
        lo = torch.tensor(point_cloud_range[:3])
        hi = torch.tensor(point_cloud_range[3:6])
        self.register_buffer("center", (lo + hi) / 2, persistent=False)
        self.register_buffer("half_extent", (hi - lo) / 2, persistent=False)
        self.raw_mlp = nn.Sequential(nn.Linear(4, 64), nn.ReLU(True), nn.Linear(64, d_model))
        self.voxel_proj = nn.Linear(voxel_dim, d_model)
        self.bev_proj = nn.Linear(bev_dim, d_model)
        self.fuse = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU(),
                                  nn.Linear(d_model, d_model))

    def forward(self, points: Tensor, feats: LidarFeatures) -> Tensor:
        """points [B,P_max,4] (padded), feats -> point embeddings [B,P_max,D]."""
        b, p, c = points.shape
        assert c == 4 and feats.point_voxel_feats.shape[:2] == (b, p), "points / features mismatch"
        raw = torch.cat([(points[..., :3] - self.center) / self.half_extent, points[..., 3:]], dim=-1)
        bev = feats.bev_pyramid[-1]
        grid = feats.point_xy_norm[:, :, None, :].to(bev.dtype)  # [B,P,1,2] (x, y)
        samp = F.grid_sample(bev, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        samp = samp.squeeze(-1).transpose(1, 2)  # [B,P,C_bev]
        z = torch.cat([self.raw_mlp(raw), self.voxel_proj(feats.point_voxel_feats), self.bev_proj(samp)], dim=-1)
        return self.fuse(z)
