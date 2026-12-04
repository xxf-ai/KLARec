"""Metrics, meters and small helpers."""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_scores(scores: torch.Tensor, seqs: torch.Tensor) -> torch.Tensor:
    """Mask the input items and the padding index, as in the SASRec protocol."""
    B, L = seqs.shape
    ar = torch.arange(B, device=scores.device)
    for i in range(L):
        scores[ar, seqs[:, i]] = -1e9
    scores[:, 0] = -1e9
    return scores


def recall_mrr_ndcg(scores: torch.Tensor, labels: torch.Tensor, ks):
    """Full-ranking metrics with a single ground-truth item per row."""
    metrics = {}
    labels = F.one_hot(labels, num_classes=scores.size(1))
    answer_count = labels.sum(1).clamp_min(1)
    labels_float = labels.float()
    rank = (-scores).argsort(dim=1)

    cut = rank
    for k in sorted(ks, reverse=True):
        cut = cut[:, :k]
        hits = labels_float.gather(1, cut)
        metrics["Recall@%d" % k] = (hits.sum(1) / torch.min(
            torch.tensor(float(k), device=labels.device), labels.sum(1).float())).mean().item()
        metrics["MRR@%d" % k] = (
            hits / torch.arange(1, k + 1).unsqueeze(0).to(labels.device)
        ).sum(1).mean().item()
        position = torch.arange(2, 2 + k)
        weights = 1.0 / torch.log2(position.float())
        dcg = (hits * weights.to(hits.device)).sum(1)
        idcg = torch.stack([weights[:min(int(n), k)].sum() for n in answer_count]).to(dcg.device)
        metrics["NDCG@%d" % k] = (dcg / idcg).mean().item()
    return metrics


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)


class AverageMeterSet:
    def __init__(self):
        self.meters = {}

    def update(self, name, value):
        if name not in self.meters:
            self.meters[name] = AverageMeter()
        self.meters[name].update(value)

    def averages(self):
        return {k: v.avg for k, v in self.meters.items()}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
