"""Causal HF decoder (text part of a VLM if needed) + LoRA, with an LM head over [vocab + special tokens].

Builds inputs_embeds itself (text + special table + spliced scene tokens). The LM head reuses the (tied or separate)
HF output weights plus the small special-token table, so the HF embedding matrix is never resized.
Teacher-forced only: `lm_logits` gives logits at the labelled response positions; the CE loss is computed outside.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import LLMConfig
from ...types import PromptBatch
from ...utils.padding import splice_sequence
from .special_tokens import SpecialTokenEmbedding

Tensor = torch.Tensor
_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


class LLMWrapper(nn.Module):
    """Exposes `tokenizer`, `hidden_size`, `special` (ids + trainable table), forward() and lm_logits()."""

    def __init__(self, cfg: LLMConfig):
        super().__init__()
        assert cfg.name_or_path, "llm.name_or_path is required"
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.name_or_path)
        kwargs = {"dtype": _DTYPES[cfg.dtype]}
        if cfg.attn_implementation is not None:
            kwargs["attn_implementation"] = cfg.attn_implementation
        if hasattr(AutoConfig.from_pretrained(cfg.name_or_path), "vision_config"):
            # VLM checkpoint (e.g. Qwen3-VL): load it with its own class so the keys map correctly,
            # then keep the text decoder + LM head only (our LiDAR encoder replaces the vision tower).
            full, info = AutoModelForImageTextToText.from_pretrained(cfg.name_or_path, output_loading_info=True, **kwargs)
            base = full.model.language_model
            bad = [k for k in info["missing_keys"] if "language_model" in k]
        else:
            full, info = AutoModelForCausalLM.from_pretrained(cfg.name_or_path, output_loading_info=True, **kwargs)
            base = full.model
            bad = [k for k in info["missing_keys"] if "lm_head" not in k]
        assert not bad, f"LLM weights missing from checkpoint (would be random): {bad[:5]} ({len(bad)} total)"
        head = full.lm_head
        tied = head.weight.data_ptr() == base.get_input_embeddings().weight.data_ptr()
        self.lm_head: Optional[nn.Linear] = None if tied else head  # tied -> reuse the embedding matrix
        del full
        base.requires_grad_(False)
        if self.lm_head is not None:
            self.lm_head.requires_grad_(False)
        emb = base.get_input_embeddings()
        self.hidden_size: int = base.config.hidden_size
        self.special = SpecialTokenEmbedding(emb.num_embeddings, self.hidden_size,
                                             init_std=float(emb.weight.float().std()))
        if cfg.gradient_checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                          target_modules="all-linear", task_type=TaskType.FEATURE_EXTRACTION)
        self.model = get_peft_model(base, lora)

    def embed_text(self, input_ids: Tensor) -> Tensor:
        """[B,L] -> [B,L,D_llm]."""
        return self.special(input_ids, self.model.get_input_embeddings())

    def forward(self, prompt: PromptBatch, scene_tokens: Tensor) -> Tensor:
        """scene_tokens [B,S,D_llm] -> last-layer hidden states [B, L_text+S, D_llm]."""
        assert scene_tokens.shape[1] == prompt.num_scene_tokens, "scene token count mismatch"
        assert scene_tokens.shape[2] == self.hidden_size, "scene token dim != LLM hidden size"
        text = self.embed_text(prompt.input_ids)
        embeds, mask = splice_sequence(text, prompt.attention_mask, scene_tokens.to(text.dtype), prompt.scene_start)
        return self.model(inputs_embeds=embeds, attention_mask=mask, use_cache=False).last_hidden_state

    def lm_logits(self, hidden: Tensor, labels: Tensor) -> tuple[Optional[Tensor], Optional[Tensor]]:
        """Next-token logits only where a target exists. hidden [B,L,D], labels [B,L] (-100 = ignore)
        -> (logits [N, vocab+special] float32, targets [N]) or (None, None) if nothing is labelled.
        Special ids (>= vocab) index the extra columns, so <SEG> can be predicted and generated."""
        assert hidden.shape[:2] == labels.shape, f"{tuple(hidden.shape)} vs {tuple(labels.shape)}"
        sel = labels[:, 1:] != -100
        if not bool(sel.any()):
            return None, None
        h, tgt = hidden[:, :-1][sel], labels[:, 1:][sel]
        w = self.model.get_input_embeddings().weight if self.lm_head is None else self.lm_head.weight
        logits = torch.cat([F.linear(h, w.to(h.dtype)), F.linear(h, self.special.table.weight.to(h.dtype))], dim=-1)
        return logits.float(), tgt
