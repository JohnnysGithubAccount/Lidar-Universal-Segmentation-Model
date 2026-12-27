"""The three training stages as data. Everything else (loop, losses, data) is shared; see markdown_note/TRAINING_PLAN.md (local note).

1. backbone pretraining, LLM-free: class-agnostic objectness only (no semantics; the LLM learns those in stage 2).
2. vision-language alignment + localization: VAT + LoRA + decoder; encoder trainable at low LR; open-vocab masks + per-view captions.
3. joint multi-task: everything trainable at low LR; pseudo-label open-vocab data stays in the mix with manual labels.
Referring / instruction / reasoning data are deferred (the model already supports them: empty class list + response).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StageSpec:
    use_llm: bool
    mode: str  # DataConfig.mode
    freeze_encoder: bool
    lr: dict  # lr per group: encoder / main (VAT, queries, decoder, heads) / llm (LoRA + special-token table)
    p_caption: float  # chance of a caption sample on scans that have captions (nuScenes pseudo-labels)
    w_name: float  # optional CLIP-name embedding loss weight (0 = off; override with --w-name)
    w_lm: float
    default_mix: dict = field(default_factory=dict)  # source name -> sampling weight
    max_steps: int = 20_000  # optimizer steps
    warmup: int = 200


STAGES = {
    1: StageSpec(use_llm=False, mode="agnostic", freeze_encoder=False, lr=dict(encoder=1e-4, main=1e-4, llm=0.0),
                 p_caption=0.0, w_name=0.0, w_lm=0.0, default_mix=dict(kitti_pseudo=0.8, nusc_pseudo=0.2)),
    2: StageSpec(use_llm=True, mode="openvocab", freeze_encoder=False, lr=dict(encoder=2e-5, main=1e-4, llm=2e-4),
                 p_caption=0.3, w_name=0.0, w_lm=1.0, default_mix=dict(kitti_pseudo=0.7, nusc_pseudo=0.3), max_steps=30_000),
    3: StageSpec(use_llm=True, mode="openvocab", freeze_encoder=False, lr=dict(encoder=2e-5, main=5e-5, llm=5e-5),
                 p_caption=0.15, w_name=0.0, w_lm=1.0, default_mix=dict(kitti_pseudo=0.4, nusc_pseudo=0.1, kitti_gt=0.5),
                 max_steps=30_000),
}
