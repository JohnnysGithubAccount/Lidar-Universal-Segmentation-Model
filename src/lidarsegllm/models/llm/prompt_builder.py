"""Texts -> token ids plus the index bookkeeping needed by the readout and the LM loss.

Sequence: [BOS] prefix <scene> [scene tokens] </scene> instruction <p>n_1</p> ... <p>n_K</p> [response] <SEG>
Every text piece is tokenised on its own and ids are concatenated, so positions are exact.
Scene tokens are spliced in later (embedding level); indices and labels here already include their offset.
`response` (optional, e.g. a caption / reasoning text / target phrase) is labelled for the LM loss together with
<SEG>, so <SEG> can see it (X2SAM layout). Without a response, <SEG> just ends the prompt and nothing is labelled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ...config import PromptConfig
from ...types import PromptBatch
from .special_tokens import SpecialTokenIds

Tensor = torch.Tensor
IGNORE = -100


@dataclass
class _Piece:
    ids: list[int]
    kind: str  # "text" | "scene" | "class" | "seg"
    k: int = -1  # class index for kind == "class"
    label: bool = False  # contributes LM targets


class PromptBuilder:
    def __init__(self, tokenizer, ids: SpecialTokenIds, cfg: PromptConfig, num_scene_tokens: int):
        self.tok, self.sp, self.cfg, self.n_scene = tokenizer, ids, cfg, num_scene_tokens
        pad = tokenizer.pad_token_id
        self.pad_id = pad if pad is not None else (tokenizer.eos_token_id or 0)
        self._cache: dict[str, list[int]] = {}

    def _encode(self, text: str) -> list[int]:
        if text not in self._cache:
            self._cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self._cache[text]

    def _pieces(self, names: list[str], instruction: str, response: Optional[str]) -> list[_Piece]:
        """The single place that defines the sequence layout (insert new token groups here)."""
        sp, bos = self.sp, self.tok.bos_token_id
        out = []
        if self.cfg.add_bos and bos is not None:
            out.append(_Piece([bos], "text"))
        out += [_Piece(self._encode(self.cfg.prefix), "text"), _Piece([sp.scene_open], "text"),
                _Piece([], "scene"), _Piece([sp.scene_close], "text"), _Piece(self._encode(instruction), "text")]
        for k, name in enumerate(names):
            ids = self._encode(name)
            assert len(ids) > 0, f"class name '{name}' tokenises to nothing"
            out += [_Piece([sp.p_open], "text"), _Piece(ids, "class", k), _Piece([sp.p_close], "text")]
        has_resp = response is not None
        if has_resp and response:
            out.append(_Piece(self._encode(response), "text", label=True))
        out.append(_Piece([sp.seg], "seg", label=has_resp))
        return out

    def build(self, class_names: list[list[str]], device, instructions: Optional[list[str]] = None,
              responses: Optional[list[Optional[str]]] = None) -> PromptBatch:
        """class_names: per sample, possibly empty (then the model uses h_seg as the class condition).
        instructions: per-sample instruction text (default cfg.instruction). responses: per-sample text before
        <SEG> (None = no response / no LM labels)."""
        b = len(class_names)
        assert b > 0
        instructions = instructions or [self.cfg.instruction] * b
        responses = responses or [None] * b
        assert len(instructions) == b and len(responses) == b
        k_max = max(1, max(len(n) for n in class_names))
        seqs, labs, starts, segs, spans, ends = [], [], [], [], [], []
        for names, ins, resp in zip(class_names, instructions, responses):
            ids: list[int] = []
            lab: list[int] = []
            start = seg = -1
            sp_, en_ = {}, {}
            for piece in self._pieces(names, ins, resp):
                if piece.kind == "scene":
                    start = len(ids)
                elif piece.kind == "class":
                    sp_[piece.k] = (len(ids), len(ids) + len(piece.ids))
                    en_[piece.k] = len(ids) + len(piece.ids)  # the </p> that follows
                elif piece.kind == "seg":
                    seg = len(ids)
                ids += piece.ids
                lab += piece.ids if piece.label else [IGNORE] * len(piece.ids)
            seqs.append(ids), labs.append(lab), starts.append(start), segs.append(seg)
            spans.append(sp_), ends.append(en_)
        l_text = max(len(s) for s in seqs)
        n = self.n_scene
        input_ids = torch.full((b, l_text), self.pad_id, dtype=torch.long)
        attn = torch.zeros(b, l_text, dtype=torch.long)
        labels = torch.full((b, l_text + n), IGNORE, dtype=torch.long)
        cspan = torch.zeros(b, k_max, 2, dtype=torch.long)
        cend = torch.zeros(b, k_max, dtype=torch.long)
        valid = torch.zeros(b, k_max, dtype=torch.bool)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s)
            attn[i, : len(s)] = 1
            lab = labs[i][: starts[i]] + [IGNORE] * n + labs[i][starts[i]:]  # splice scene slots
            labels[i, : len(lab)] = torch.tensor(lab)
            for k, (a, e) in spans[i].items():  # every class lies after the scene -> shift by n_scene
                cspan[i, k] = torch.tensor([a + n, e + n])
                cend[i, k] = ends[i][k] + n
                valid[i, k] = True
        return PromptBatch(
            input_ids=input_ids.to(device), attention_mask=attn.to(device),
            scene_start=torch.tensor(starts, device=device),
            seg_index=torch.tensor(segs, device=device) + n,
            class_spans=cspan.to(device), class_end_index=cend.to(device), class_valid=valid.to(device),
            labels=labels.to(device), num_scene_tokens=n)
