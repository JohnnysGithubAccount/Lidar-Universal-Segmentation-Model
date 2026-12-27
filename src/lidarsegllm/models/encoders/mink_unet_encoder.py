"""MinkUNet encoder: dynamic voxelisation -> MinkUNet34C-style sparse U-Net (spconv) -> BEV pyramid.

The U-Net is Pointcept's SpUNet (vendored, `third_party/pointcept_spunet`), driven stage by stage so that
intermediate features are available. Pyramid (coarse -> fine) = z-max-pooled sparse maps of
  stride 16: encoder bottleneck, stride 8: decoder stage 3 (this is `bev_final`), stride 4: decoder stage 2.
`point_voxel_feats` = the stride-1 decoder output (the finest voxel feature at each point's voxel).
With default channels (32,64,128,256,256,128,96,96): pyramid channels [256, 256, 128], point_voxel_dim 96.
"""
from __future__ import annotations

import logging
from contextlib import nullcontext

import torch

from ...config import EncoderConfig
from ...third_party.pointcept_spunet.spconv_unet_v1m1_base import SpUNetBase
from ...types import LidarFeatures
from ...utils.indexing import cell_centers, sparse_to_bev_max
from ...utils.padding import pad_points
from .base import LidarEncoder

log = logging.getLogger(__name__)
Tensor = torch.Tensor
STRIDES = (16, 8, 4)  # pyramid order, coarse -> fine


class MinkUNetEncoder(LidarEncoder):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        gx, gy, gz = cfg.grid_size
        assert gx % 16 == 0 and gy % 16 == 0, f"grid {gx}x{gy} must be divisible by 16"
        assert len(cfg.unet_channels) == 8 and len(cfg.unet_layers) == 8, "need 4 encoder + 4 decoder stages"
        self.grid = (gx, gy, gz)
        self.sparse_shape = [-(-gz // 16) * 16, gy, gx]  # z padded so 4 halvings stay exact
        self.unet = SpUNetBase(cfg.in_channels, 0, cfg.unet_channels[0], tuple(cfg.unet_channels),
                               tuple(cfg.unet_layers))
        ch = cfg.unet_channels
        self.pyramid_channels = [ch[3], ch[4], ch[5]]
        self.bev_channels = ch[4]
        self.point_voxel_dim = ch[7]
        if cfg.init_ckpt is not None:
            self._load_ckpt(cfg.init_ckpt, cfg.ckpt_prefix)
        if cfg.freeze:
            self.unet.requires_grad_(False)
            self.unet.eval()

    def _load_ckpt(self, path: str, prefix: str) -> None:
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd)
        sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        assert sd, f"no keys with prefix '{prefix}' in {path}"
        missing, unexpected = self.unet.load_state_dict(sd, strict=False)
        assert len(missing) < len(self.unet.state_dict()), "checkpoint matched no U-Net key"
        log.info("encoder ckpt: %d missing, %d unexpected keys", len(missing), len(unexpected))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.freeze:
            self.unet.eval()  # frozen BN statistics
        return self

    @torch.no_grad()
    def _voxelize(self, padded: Tensor, pmask: Tensor):
        """Dynamic mean-VFE. Returns coords [V,4] (b,z,y,x), feats [V,C], inverse [M], (b_idx,p_idx) [M], idx3 [B,P,3], in_range."""
        gx, gy, gz = self.grid
        lo = padded.new_tensor(self.cfg.point_cloud_range[:3])
        vs = padded.new_tensor(self.cfg.voxel_size)
        idx3 = torch.floor((padded[..., :3] - lo) / vs).long()  # (x, y, z) indices
        lim = idx3.new_tensor([gx, gy, gz])
        in_range = pmask & ((idx3 >= 0) & (idx3 < lim)).all(-1)
        b_idx, p_idx = in_range.nonzero(as_tuple=True)
        assert b_idx.numel() > 0, "no point falls inside the voxel range"
        ix, iy, iz = idx3[b_idx, p_idx].unbind(-1)
        flat = ((b_idx * gz + iz) * gy + iy) * gx + ix
        uniq, inverse = torch.unique(flat, return_inverse=True)
        pts = padded[b_idx, p_idx]
        feats = pts.new_zeros(uniq.numel(), pts.shape[1]).index_add_(0, inverse, pts)
        feats = feats / torch.bincount(inverse, minlength=uniq.numel()).clamp(min=1)[:, None].to(pts.dtype)
        zyx = uniq % (gz * gy * gx)
        coords = torch.stack([uniq // (gz * gy * gx), zyx // (gy * gx), (zyx // gx) % gy, zyx % gx], dim=1)
        return coords, feats, inverse, (b_idx, p_idx), idx3, in_range

    def _run_unet(self, feats: Tensor, coords: Tensor, batch_size: int):
        """Same data flow as SpUNetBase.forward, returning (bottleneck, dec stage 3, dec stage 2, dec stage 0)."""
        import spconv.pytorch as spconv  # sparse-conv tensors only live inside the encoder module

        u = self.unet
        x = spconv.SparseConvTensor(feats, coords.int(), self.sparse_shape, batch_size)
        x = u.conv_input(x)
        skips = [x]
        for s in range(u.num_stages):
            x = u.enc[s](u.down[s](x))
            skips.append(x)
        x = skips.pop(-1)
        bottleneck, dec = x, {}
        for s in reversed(range(u.num_stages)):
            x = u.up[s](x)
            x = x.replace_feature(torch.cat((x.features, skips.pop(-1).features), dim=1))
            x = u.dec[s](x)
            dec[s] = x
        return bottleneck, dec[3], dec[2], dec[0]

    def forward(self, points: list[Tensor]) -> LidarFeatures:
        padded, pmask = pad_points(points)
        assert padded.shape[-1] == self.cfg.in_channels, f"expected {self.cfg.in_channels} channels"
        b, p_max, _ = padded.shape
        coords, vfeats, inverse, (b_idx, p_idx), idx3, in_range = self._voxelize(padded, pmask)
        # spconv has no bf16 inference kernels (eval / frozen mode fails under autocast), so run the U-Net in fp32
        with (torch.no_grad() if self.cfg.freeze else nullcontext()), torch.autocast(device_type=padded.device.type, enabled=False):
            s16, s8, s4, s1 = self._run_unet(vfeats.float(), coords, b)
        assert torch.equal(s1.indices, coords.int()), "stride-1 voxel order changed"  # features align with voxels
        gx, gy, _ = self.grid
        pyramid = [sparse_to_bev_max(t.features, t.indices, b, gy // s, gx // s) for t, s in zip((s16, s8, s4), STRIDES)]

        pv = s1.features.new_zeros(b, p_max, s1.features.shape[1])
        pv[b_idx, p_idx] = s1.features[inverse]
        lo = padded.new_tensor(self.cfg.point_cloud_range[:2])
        hi = padded.new_tensor(self.cfg.point_cloud_range[3:5])
        xy_norm = (padded[..., :2] - lo) / (hi - lo) * 2 - 1
        vs_xy = self.cfg.voxel_size[:2]
        centers, cells = [], []
        for s, feat in zip(STRIDES, pyramid):
            h, w = feat.shape[-2:]
            assert (h, w) == (gy // s, gx // s), f"stride {s}: {(h, w)} vs {(gy // s, gx // s)}"
            centers.append(cell_centers(self.cfg.point_cloud_range[:2], (vs_xy[0] * s, vs_xy[1] * s), h, w, padded.device))
            cell = (idx3[..., 1] // s) * w + idx3[..., 0] // s
            cells.append(torch.where(in_range, cell, torch.full_like(cell, -1)))
        return LidarFeatures(bev_final=pyramid[1], bev_pyramid=pyramid, bev_cell_centers=centers,
                             point_voxel_feats=pv, point_xy_norm=xy_norm, point_to_cell=cells,
                             point_mask=pmask, in_range=in_range, bev_final_level=1)
