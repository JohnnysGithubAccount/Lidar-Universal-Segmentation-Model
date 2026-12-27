"""Training entry point for all three stages:  python -m lidarsegllm.train.run --stage {1,2,3} --out DIR [options]

Single GPU, bf16 autocast, gradient accumulation, AdamW with per-group LR + warmup/cosine, grad clipping, resumable.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from ..config import ModelConfig
from ..models.universal_seg_model import UniversalSegModel
from .data import DataConfig, KittiGTScans, KittiPseudoScans, NuscPseudoScans, SegDataset, collate
from .losses import LossConfig, SetCriterion
from .stages import STAGES

Tensor = torch.Tensor


class NameEmbedder:
    """Frozen CLIP text embeddings (cached) used as the per-mask name target."""

    def __init__(self, model_name: str, device):
        import clip

        self.clip, self.device = clip, device
        self.model, _ = clip.load(model_name, device=device)
        self.model.eval().requires_grad_(False)
        self.cache: dict[str, Tensor] = {}
        self.dim = self.model.text_projection.shape[1]

    @torch.no_grad()
    def __call__(self, names: list[str]) -> Tensor:
        new = [n for n in dict.fromkeys(names) if n not in self.cache]
        if new:
            e = F.normalize(self.model.encode_text(self.clip.tokenize(new, truncate=True).to(self.device)).float(), dim=-1)
            self.cache.update(zip(new, e))
        return torch.stack([self.cache[n] for n in names]) if names else torch.zeros(0, self.dim, device=self.device)


def build_data(args, spec, seed: int):
    """-> (dataset, sampler weights, names) mixing the requested sources."""
    mix = dict(spec.default_mix)
    if args.mix:
        mix = {k: float(v) for k, v in (kv.split("=") for kv in args.mix.split(","))}
    dc = lambda **kw: DataConfig(mode=spec.mode, max_points=args.max_points, **kw)  # noqa: E731
    sources = {}
    if mix.get("kitti_pseudo", 0) > 0:
        assert args.kitti_pseudo, "--kitti-pseudo is required for this mix"
        sources["kitti_pseudo"] = SegDataset(KittiPseudoScans(args.kitti_pseudo, args.kitti_stride), dc(), seed)
    if mix.get("nusc_pseudo", 0) > 0:
        assert args.nusc_pseudo and args.nusc_root, "--nusc-pseudo and --nusc-root are required for this mix"
        sources["nusc_pseudo"] = SegDataset(NuscPseudoScans(args.nusc_pseudo, args.nusc_root), dc(p_caption=spec.p_caption), seed)
    if mix.get("kitti_gt", 0) > 0:
        assert args.kitti_gt_root, "--kitti-gt-root is required for this mix"
        sources["kitti_gt"] = SegDataset(KittiGTScans(args.kitti_gt_root, args.kitti_gt_seqs.split(","), args.kitti_gt_stride), dc(), seed)
    ds = ConcatDataset(list(sources.values()))
    w = [mix[n] / len(d) for n, d in sources.items() for _ in range(len(d))]
    return ds, w, {n: len(d) for n, d in sources.items()}


def build_targets(batch: dict, out, embedder, device) -> list:
    p_max = out.pred_masks.shape[-1]
    targets = []
    for i in range(len(batch["points"])):
        if not batch["use_seg"][i]:
            targets.append(None)
            continue
        m, v = batch["masks"][i], batch["valid"][i]
        tg = dict(labels=batch["labels"][i].to(device),
                  masks=F.pad(m, (0, p_max - m.shape[1])).to(device), valid=F.pad(v, (0, p_max - v.shape[0])).to(device))
        if out.name_embeds is not None and embedder is not None:
            tg["name_emb"] = embedder(batch["name_texts"][i])
        targets.append(tg)
    return targets


def param_groups(model, lrs: dict, wd: float):
    groups: dict[tuple, list] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = "encoder" if n.startswith("encoder.") else "llm" if n.startswith("llm.") else "main"
        groups.setdefault((g, p.ndim >= 2), []).append(p)
    return [dict(params=ps, lr=lrs[g], base_lr=lrs[g], weight_decay=wd if decay else 0.0, name=f"{g}{'' if decay else '_nodecay'}")
            for (g, decay), ps in groups.items()]


def saveable(model) -> dict:
    """Everything except the frozen pretrained LLM weights (they are re-loaded from the HF checkpoint)."""
    frozen = {n for n, p in model.named_parameters() if n.startswith("llm.") and not p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k not in frozen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="checkpoint from the previous stage (model weights only)")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt")
    ap.add_argument("--llm-path", help="HF dir of the LLM (stages 2, 3)")
    ap.add_argument("--clip-model", default="ViT-B/16")
    ap.add_argument("--w-name", type=float, help="enable the optional CLIP-name loss (default 0: off in all stages)")
    ap.add_argument("--kitti-pseudo"), ap.add_argument("--kitti-stride", type=int, default=1)
    ap.add_argument("--nusc-pseudo"), ap.add_argument("--nusc-root")
    ap.add_argument("--kitti-gt-root"), ap.add_argument("--kitti-gt-seqs", default="00"), ap.add_argument("--kitti-gt-stride", type=int, default=5)
    ap.add_argument("--mix", help="e.g. kitti_pseudo=0.5,nusc_pseudo=0.1,kitti_gt=0.4 (default: per stage)")
    ap.add_argument("--max-steps", type=int), ap.add_argument("--warmup", type=int)
    ap.add_argument("--batch-size", type=int, default=1), ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-points", type=int, default=120_000), ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wd", type=float, default=0.05), ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--lr-scale", type=float, default=1.0), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=500), ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--disable-native-triton", action="store_true", help="torch>=2.14 native Triton ops need a C compiler")
    args = ap.parse_args()
    spec = STAGES[args.stage]
    if args.w_name is not None:
        spec = dataclasses.replace(spec, w_name=args.w_name)
    if args.disable_native_triton:
        import torch._native.registry as reg
        reg.deregister_op_overrides(disable_dsl_names="triton")
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")

    cfg = ModelConfig(use_llm=spec.use_llm)
    cfg.encoder.freeze = spec.freeze_encoder
    if spec.use_llm:
        assert args.llm_path, "--llm-path is required for stages 2 and 3"
        cfg.llm.name_or_path, cfg.llm.gradient_checkpointing = args.llm_path, not args.no_grad_ckpt
    embedder = NameEmbedder(args.clip_model, dev) if spec.w_name > 0 else None
    cfg.name_embed_dim = embedder.dim if embedder else 0
    model = UniversalSegModel(cfg).to(dev)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["model"]
        miss, unexp = model.load_state_dict(sd, strict=False)
        frozen = {n for n, p in model.named_parameters() if n.startswith("llm.") and not p.requires_grad}
        miss = [k for k in miss if k not in frozen]  # frozen LLM weights come from the HF checkpoint, not ours
        print(f"init from {args.init}: {len(miss)} missing (new modules), {len(unexp)} unexpected", flush=True)
    model.train()
    crit = SetCriterion(LossConfig(w_name=spec.w_name, w_lm=spec.w_lm)).to(dev)

    ds, weights, sizes = build_data(args, spec, args.seed)
    max_steps = args.max_steps or spec.max_steps
    per_step = args.batch_size * args.accum
    sampler = WeightedRandomSampler(weights, num_samples=max_steps * per_step, replacement=True)
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, collate_fn=collate,
                        persistent_workers=args.workers > 0, prefetch_factor=2 if args.workers > 0 else None)
    lrs = {k: v * args.lr_scale for k, v in spec.lr.items()}
    opt = torch.optim.AdamW(param_groups(model, lrs, args.wd), betas=(0.9, 0.999))
    warmup = args.warmup if args.warmup is not None else spec.warmup
    sched = lambda s: min(1.0, (s + 1) / max(1, warmup)) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max_steps))))  # noqa: E731
    step = 0
    if args.resume and os.path.exists(f"{args.out}/last.pt"):
        ck = torch.load(f"{args.out}/last.pt", map_location="cpu")
        model.load_state_dict(ck["model"], strict=False), opt.load_state_dict(ck["optim"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"stage {args.stage}: sources {sizes} | trainable {ntrain / 1e6:.1f}M | {max_steps} steps x {per_step} scans", flush=True)

    log = open(f"{args.out}/log.jsonl", "a")
    it, t0, acc = iter(loader), time.time(), {}
    for _ in range(step * args.accum):  # fast-forward the sampler stream on resume
        next(it)
    while step < max_steps:
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * sched(step)
        for _ in range(args.accum):
            batch = next(it)
            pts = [p.to(dev, non_blocking=True) for p in batch["points"]]
            view = torch.tensor(batch["view_index"], device=dev) if spec.use_llm else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(pts, batch["class_names"], batch["instruction"], batch["response"], view)
            parts = crit(out, build_targets(batch, out, embedder, dev))
            loss = parts["loss"]
            if out.lm_logits is not None:
                parts["loss_lm"] = F.cross_entropy(out.lm_logits, out.lm_targets)
                loss = loss + spec.w_lm * parts["loss_lm"]
            assert torch.isfinite(loss), f"non-finite loss at step {step}: { {k: float(v) for k, v in parts.items()} }"
            (loss / args.accum).backward()
            parts["loss"] = loss
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + float(v) / args.accum
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.clip_grad)
        opt.step(), opt.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0 or step == max_steps:
            rec = {"step": step, **{k: round(v / args.log_every, 4) for k, v in acc.items()}, "grad_norm": round(float(gn), 3),
                   "lr_main": opt.param_groups[0]["lr"], "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                   "s_per_step": round((time.time() - t0) / args.log_every, 2)}
            print(json.dumps(rec), flush=True), log.write(json.dumps(rec) + "\n"), log.flush()
            acc, t0 = {}, time.time()
        if step % args.save_every == 0 or step == max_steps:
            torch.save({"model": saveable(model), "optim": opt.state_dict(), "step": step, "stage": args.stage}, f"{args.out}/last.pt")
    torch.save({"model": saveable(model), "stage": args.stage}, f"{args.out}/final.pt")
    print(f"done: {args.out}/final.pt", flush=True)


if __name__ == "__main__":
    main()
