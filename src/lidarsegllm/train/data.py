"""Datasets over the pseudo-label pipeline's outputs (+ SemanticKITTI ground truth) and target building.

A `Scan` is one LiDAR scan with per-point name ids, instance ids and a `valid` mask. Only camera-labelled points are
valid in pseudo-label data (~15% of KITTI points): unlabelled points are *unknown*, not background, so losses use `valid`.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE_PREFIX = ("not visible", "occluded", "ignored", "background")
CAM_VIEW = {"CAM_FRONT": 0, "CAM_FRONT_LEFT": 1, "CAM_FRONT_RIGHT": 2, "CAM_BACK": 3, "CAM_BACK_LEFT": 4, "CAM_BACK_RIGHT": 5}
# SemanticKITTI 19-class map, copied from experiment/pseudo_labels/scripts/kitti/common.py
KITTI_C = ["car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist", "motorcyclist", "road", "parking",
           "sidewalk", "other-ground", "building", "fence", "vegetation", "trunk", "terrain", "pole", "traffic-sign"]
_KITTI_RAW = {10: 1, 11: 2, 13: 5, 15: 3, 16: 5, 18: 4, 20: 5, 30: 6, 31: 7, 32: 8, 40: 9, 44: 10, 48: 11, 49: 12, 50: 13,
              51: 14, 60: 9, 70: 15, 71: 16, 72: 17, 80: 18, 81: 19, 252: 1, 253: 7, 254: 6, 255: 8, 256: 5, 257: 5,
              258: 4, 259: 5}
_LUT = np.full(65536, -1, np.int64)
for _k, _v in _KITTI_RAW.items():
    _LUT[_k] = _v - 1

INSTRUCTIONS = {
    "panoptic": "Segment every object and region of the following categories: ",
    "semantic": "Segment all regions of the following categories: ",
    "instance": "Segment each individual instance of the following categories: ",
}


def is_ignored(name: str) -> bool:
    return name.startswith(IGNORE_PREFIX)


@dataclass
class Scan:
    points: np.ndarray  # [P,4] xyz + intensity (0..1)
    label_ids: np.ndarray  # [P] index into vocab
    vocab: list[str]
    inst: np.ndarray  # [P] instance id, 0 = none
    valid: np.ndarray  # [P] bool, labelled with a usable name
    captions: list[tuple[int, str]] = field(default_factory=list)  # (view_index, text)


def _valid_from_vocab(label_ids: np.ndarray, vocab: list[str], extra: Optional[np.ndarray] = None) -> np.ndarray:
    ok = np.array([not is_ignored(n) for n in vocab], bool)[label_ids]
    return ok if extra is None else ok & extra


class KittiPseudoScans(Dataset):
    """experiment/pseudo_labels/wkdrs/kitti_full/<seq>: scans.json, vocab.json, k<seq>_<frame>_points.npz."""

    def __init__(self, root: str, frame_stride: int = 1):
        self.root = root
        self.vocab = json.load(open(f"{root}/vocab.json"))
        scans = [s for s in json.load(open(f"{root}/scans.json")) if os.path.exists(f"{root}/{s['tag']}_points.npz")]
        self.scans = scans[::frame_stride]
        assert self.scans, f"no labelled scans in {root}"

    def __len__(self) -> int:
        return len(self.scans)

    def __getitem__(self, i: int) -> Scan:
        s = self.scans[i]
        d = np.load(f"{self.root}/{s['tag']}_points.npz")
        pts = np.fromfile(s["lidar"], dtype=np.float32).reshape(-1, 4)
        assert len(pts) == len(d["label_id"]), "labels do not match the lidar scan"
        ids = d["label_id"].astype(np.int64)
        return Scan(pts, ids, self.vocab, d["inst"].astype(np.int64), _valid_from_vocab(ids, self.vocab, d["vis"]))


class NuscPseudoScans(Dataset):
    """experiment/pseudo_labels/wkdrs/batch10_final_v7: m??.json, m??_points.npz, m??_names.json (per-camera descriptions)."""

    def __init__(self, root: str, nusc_root: str):
        self.root, self.nusc_root = root, nusc_root
        self.tags = sorted(f[: -len("_points.npz")] for f in os.listdir(root) if f.endswith("_points.npz"))
        assert self.tags, f"no *_points.npz in {root}"

    def __len__(self) -> int:
        return len(self.tags)

    def __getitem__(self, i: int) -> Scan:
        t = self.tags[i]
        meta = json.load(open(f"{self.root}/{t}.json"))
        names = json.load(open(f"{self.root}/{t}_names.json"))
        d = np.load(f"{self.root}/{t}_points.npz")
        raw = np.fromfile(f"{self.nusc_root}/{meta['lidar']}", dtype=np.float32).reshape(-1, 5)
        assert len(raw) == len(d["xyz"]), "labels do not match the lidar scan"
        vocab, ids = np.unique(d["label"], return_inverse=True)
        vocab = vocab.tolist()
        pts = np.concatenate([d["xyz"], raw[:, 3:4] / 255.0], axis=1).astype(np.float32)
        caps = [(CAM_VIEW[c], names[p]["description"]) for c, p in zip(meta["cams"], meta["paths"])
                if p in names and names[p].get("description")]
        return Scan(pts, ids.astype(np.int64), vocab, d["inst"].astype(np.int64), _valid_from_vocab(ids, vocab), caps)


class KittiGTScans(Dataset):
    """SemanticKITTI ground truth (fully labelled, 19 classes, instance ids in the upper 16 bits)."""

    def __init__(self, seq_root: str, seqs: list[str], frame_stride: int = 5):
        self.items = []
        for q in seqs:
            fs = sorted(os.listdir(f"{seq_root}/{q}/labels"))[::frame_stride]
            self.items += [(f"{seq_root}/{q}/velodyne/{f[:-6]}.bin", f"{seq_root}/{q}/labels/{f}") for f in fs]
        self.vocab = [c.replace("-", " ") for c in KITTI_C]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Scan:
        pts = np.fromfile(self.items[i][0], dtype=np.float32).reshape(-1, 4)
        lab = np.fromfile(self.items[i][1], dtype=np.uint32)
        cls = _LUT[(lab & 0xFFFF).astype(np.int64)]
        return Scan(pts, np.maximum(cls, 0), self.vocab, (lab >> 16).astype(np.int64), cls >= 0)


@dataclass
class DataConfig:
    mode: str = "openvocab"  # "agnostic" (stage 1: every mask is class "object") or "openvocab" (named prompt)
    max_points: int = 120_000
    min_mask_points: int = 30
    max_classes: int = 12
    max_negatives: int = 4
    p_keep_all_present: float = 0.5
    task_probs: tuple[float, float, float] = (0.5, 0.25, 0.25)  # panoptic, semantic, instance
    p_caption: float = 0.0  # chance of a caption sample when the scan has captions
    augment: bool = True


def _augment(xyz: np.ndarray, rng: random.Random) -> np.ndarray:
    a = rng.uniform(-np.pi, np.pi)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], np.float32)
    xyz = xyz @ r.T * rng.uniform(0.95, 1.05)
    return xyz * np.array([rng.choice([-1, 1]), rng.choice([-1, 1]), 1], np.float32)


def _objects(scan: Scan, min_pts: int) -> list[tuple[np.ndarray, str, bool]]:
    """(mask [P], name, is_instance): one per instance id, plus one per name for leftover (stuff) points."""
    objs, v, lab = [], scan.valid, scan.label_ids
    for iid in np.unique(scan.inst[v & (scan.inst > 0)]):
        m = (scan.inst == iid) & v
        if m.sum() >= min_pts:
            objs.append((m, scan.vocab[np.bincount(lab[m]).argmax()], True))
    stuff = v & (scan.inst == 0)
    for l in np.unique(lab[stuff]):
        m = stuff & (lab == l)
        if m.sum() >= min_pts:
            objs.append((m, scan.vocab[l], False))
    return objs


def make_sample(scan: Scan, cfg: DataConfig, rng: random.Random, neg_pool: list[str]) -> dict:
    """-> dict(points [P,4] float, class_names, masks [M,P] bool, labels [M] long, valid [P] bool, name_texts [M],
    instruction, response, view_index, use_seg)."""
    pts, valid = scan.points.copy(), scan.valid
    keep = np.arange(len(pts))
    if len(pts) > cfg.max_points:
        keep = np.sort(np.random.RandomState(rng.randrange(2**31)).choice(len(pts), cfg.max_points, replace=False))
    pts, valid = pts[keep], valid[keep]
    scan = Scan(pts, scan.label_ids[keep], scan.vocab, scan.inst[keep], valid, scan.captions)
    if cfg.augment:
        pts[:, :3] = _augment(pts[:, :3], rng)
    base = dict(points=torch.from_numpy(pts), valid=torch.from_numpy(valid), view_index=-1, response=None, use_seg=True)

    if scan.captions and rng.random() < cfg.p_caption:  # caption task: LM loss only (no mask targets)
        view, text = rng.choice(scan.captions)
        names = {0: "front", 1: "front left", 2: "front right", 3: "back", 4: "back left", 5: "back right"}
        return dict(base, class_names=[], masks=torch.zeros(0, len(pts), dtype=torch.bool), labels=torch.zeros(0, dtype=torch.long),
                    name_texts=[], instruction=f"Describe the {names[view]} view of the scene.", response=text,
                    view_index=view, use_seg=False)

    task = rng.choices(["panoptic", "semantic", "instance"], weights=cfg.task_probs)[0] if cfg.mode == "openvocab" else "panoptic"
    objs = _objects(scan, cfg.min_mask_points)
    if task == "instance":
        objs = [o for o in objs if o[2]]
    elif task == "semantic":  # union per name
        merged: dict[str, np.ndarray] = {}
        for m, n, _ in objs:
            merged[n] = merged[n] | m if n in merged else m
        objs = [(m, n, False) for n, m in merged.items()]
    masks = torch.from_numpy(np.stack([o[0] for o in objs])) if objs else torch.zeros(0, len(pts), dtype=torch.bool)
    texts = [o[1] for o in objs]
    if cfg.mode == "agnostic":
        return dict(base, class_names=[], masks=masks, labels=torch.zeros(len(objs), dtype=torch.long), name_texts=texts,
                    instruction="", response=None)

    present = sorted(set(texts))
    chosen = present if (not present or rng.random() < cfg.p_keep_all_present) else rng.sample(present, rng.randint(1, len(present)))
    chosen = rng.sample(chosen, min(len(chosen), cfg.max_classes))
    all_names = {scan.vocab[l] for l in np.unique(scan.label_ids[valid])}
    negs = [n for n in rng.sample(neg_pool, min(len(neg_pool), cfg.max_negatives * 3)) if n not in all_names]
    prompt = chosen + negs[: rng.randint(0, cfg.max_negatives)]
    rng.shuffle(prompt)
    idx = {n: i for i, n in enumerate(prompt)}
    sel = [i for i, n in enumerate(texts) if n in idx]
    return dict(base, class_names=prompt, masks=masks[sel] if sel else masks[:0],
                labels=torch.tensor([idx[texts[i]] for i in sel], dtype=torch.long), name_texts=[texts[i] for i in sel],
                instruction=INSTRUCTIONS[task])


class SegDataset(Dataset):
    """Wraps scan sources -> training samples. One instance per source so stages can mix sources by weight."""

    def __init__(self, scans: Dataset, cfg: DataConfig, seed: int = 0):
        self.scans, self.cfg, self.seed = scans, cfg, seed
        vocab = getattr(scans, "vocab", None)
        self.neg_pool = [n for n in (vocab or []) if not is_ignored(n)]

    def __len__(self) -> int:
        return len(self.scans)

    def __getitem__(self, i: int) -> dict:
        rng = random.Random(self.seed * 1_000_003 + i + random.randrange(2**30))  # new draw every epoch
        return make_sample(self.scans[i], self.cfg, rng, self.neg_pool)


def collate(batch: list[dict]) -> dict:
    return {k: [b[k] for b in batch] for k in batch[0]}
