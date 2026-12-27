# Vendored: Pointcept SpUNet (spconv MinkUNet)

- Source: https://github.com/Pointcept/Pointcept, `pointcept/models/sparse_unet/spconv_unet_v1m1_base.py`, commit `77f87ab`
- License: MIT (`LICENSE`, Copyright (c) 2023 Pointcept)
- Why: MinkUNet-style backbone. Default config = MinkUNet34C layout: stem 32, channels (32,64,128,256,256,128,96,96),
  blocks (2,3,4,6,2,2,2,2). MinkowskiEngine itself needs a CUDA/C++ build (no nvcc/gcc here); this runs on spconv.
- Modifications: only the import block (see `compat.patch`): local stand-ins for the `pointcept` registry,
  `offset2batch`, and timm/torch_geometric helpers. The network classes are untouched. We do not call
  `SpUNetBase.forward` (it returns only the final features); `mink_unet_encoder.py` drives the same submodules
  stage by stage to also expose the intermediate decoder features.
