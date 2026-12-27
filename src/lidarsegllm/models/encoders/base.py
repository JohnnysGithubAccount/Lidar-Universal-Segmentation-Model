"""Interface every LiDAR encoder implements."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from ...types import LidarFeatures

Tensor = torch.Tensor


class LidarEncoder(nn.Module, ABC):
    """points: list of [P_b, 4] -> LidarFeatures.

    Subclasses must set `bev_channels` (C of bev_final), `pyramid_channels` (3 ints, coarse -> fine)
    and `point_voxel_dim` (C_v of point_voxel_feats).
    """

    bev_channels: int
    pyramid_channels: list[int]
    point_voxel_dim: int

    @abstractmethod
    def forward(self, points: list[Tensor]) -> LidarFeatures: ...
