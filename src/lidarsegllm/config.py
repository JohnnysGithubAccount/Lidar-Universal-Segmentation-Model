"""Dataclass configuration for the universal LiDAR segmentation model."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass
class EncoderConfig:
    """MinkUNet encoder (Pointcept SpUNet on spconv) over dynamically voxelised points."""

    # [x_min, y_min, z_min, x_max, y_max, z_max] in metres.
    point_cloud_range: tuple[float, ...] = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
    voxel_size: tuple[float, float, float] = (0.075, 0.075, 0.2)
    in_channels: int = 4  # x, y, z, intensity (voxel means)
    # Defaults = MinkUNet34C layout: 4 encoder stages then 4 decoder stages.
    unet_channels: tuple[int, ...] = (32, 64, 128, 256, 256, 128, 96, 96)
    unet_layers: tuple[int, ...] = (2, 3, 4, 6, 2, 2, 2, 2)
    init_ckpt: Optional[str] = None
    ckpt_prefix: str = ""  # prefix stripped from checkpoint keys to match the U-Net's keys
    freeze: bool = False

    @property
    def grid_size(self) -> tuple[int, int, int]:
        """(X, Y, Z) voxel counts."""
        r, v = self.point_cloud_range, self.voxel_size
        return tuple(int(round((r[i + 3] - r[i]) / v[i])) for i in range(3))  # type: ignore[return-value]


@dataclass
class VATConfig:
    """View-Aware Transformer, ported from LiDAR-LLM's model.py (BLIP-2 Q-Former + 6 view embeddings)."""

    num_queries: int = 576
    width: int = 768  # Q-Former / BEV projection width (bert-base)
    cross_attention_freq: int = 2
    bert_name: str = "bert-base-uncased"
    init_bert_weights: bool = True  # upstream starts from pretrained BERT; False = random init
    include_mean_token: bool = False  # upstream prepends the mean query output (577 tokens); spec uses 576
    l2_normalize: bool = True  # upstream L2-normalises the projected tokens


@dataclass
class LLMConfig:
    name_or_path: str = ""
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    attn_implementation: Optional[str] = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = False


@dataclass
class PromptConfig:
    prefix: str = "You are a LiDAR perception assistant. The LiDAR scene is: "
    instruction: str = "Segment every point belonging to the following categories: "
    pool: Literal["mean", "end"] = "mean"  # class-name readout
    add_bos: bool = True


@dataclass
class DecoderConfig:
    d_model: int = 256
    num_heads: int = 8
    ffn_dim: int = 2048
    num_layers: int = 9
    num_queries: int = 100
    dropout: float = 0.0
    masked_attention: bool = True
    gate_zero_init: bool = True  # zero-init the <SEG> injection gate
    learnable_logit_scale: bool = True
    mask_embed_layers: int = 3


@dataclass
class ModelConfig:
    use_llm: bool = True  # False = stage 1: no LLM / VAT / prompt; class-agnostic queries + one learned "object" condition
    llm_hidden_size: int = 2560  # D_llm when use_llm is False (Qwen3-VL-4B); ignored otherwise
    name_embed_dim: int = 0  # >0 adds a head regressing a text embedding (e.g. CLIP, 512) of each mask's name
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    vat: VATConfig = field(default_factory=VATConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
