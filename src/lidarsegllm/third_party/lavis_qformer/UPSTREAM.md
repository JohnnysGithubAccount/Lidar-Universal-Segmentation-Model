# Vendored: BLIP-2 Q-Former (BertLMHeadModel with query cross-attention)

- Source: https://github.com/salesforce/LAVIS, `lavis/models/blip2_models/Qformer.py`, commit `05cb670` (repo archived)
- License: BSD-3-Clause (`LICENSE.txt`, Copyright (c) 2022 Salesforce, Inc.)
- Why: LiDAR-LLM's `model.py` (https://github.com/Yangsenqiao/LiDAR-LLM, commit `57edc01`) imports `.Qformer`
  (`BertConfig, BertLMHeadModel`) for its View-Aware Transformer; this is the canonical Q-Former it comes from.
- Modifications (see `compat.patch`; everything else is untouched):
  1. Import block: three helpers are imported from `transformers.pytorch_utils` (compat).
  2. `BertSelfAttention.forward`: a fused `F.scaled_dot_product_attention` branch (same additive mask and attention
     dropout as the eager path, used when no attention maps / head masks are requested). Without it the
     576 x 32,400 cross-attention scores do not fit on a 24 GB GPU.
- Requires transformers 4.x (it uses `ModuleUtilsMixin` methods and imports removed in 5.x). Pin
  `transformers>=4.57,<5` (4.57 is the first release with Qwen3-VL).
