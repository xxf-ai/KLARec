"""Training / evaluation loop for KLARec on ML-1M."""
from __future__ import annotations

import copy
import json
import os
import time

import torch
import torch.nn as nn
from tqdm import tqdm

from .utils import AverageMeterSet, masked_scores, recall_mrr_ndcg, save_json


class Trainer:
    def __init__(self, args, model, train_loader, val_loader, test_loader,
                 out_dir):
        self.args = args
        self.device = args.device
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

        no_decay = ("bias", "norm")
        groups = [
            {"params": [p for n, p in model.named_parameters()
                        if not any(nd in n for nd in no_decay)],
             "weight_decay": args.weight_decay},
            {"params": [p for n, p in model.named_parameters()
                        if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]
        self.optimizer = torch.optim.AdamW(groups, lr=args.lr, eps=1e-9)
        self.ce = nn.CrossEntropyLoss(ignore_index=0,
                                      label_smoothing=getattr(args, "label_smoothing", 0.0))

        # optional linear-warmup + cosine decay
        self.scheduler = None
        if getattr(args, "lr_schedule", "none") == "cosine":
            import math
            total = max(1, args.num_epochs * len(train_loader))
            warm = max(1, getattr(args, "warmup_iters", 100))

            def _lr(step):
                if step < warm:
                    return (step + 1) / warm
                p = (step - warm) / max(1, total - warm)
                return 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, _lr)

        # optional exponential moving average of the weights
        self.ema = None
        if getattr(args, "ema_decay", 0.0) > 0:
            self.ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

        self.best_metric = -1.0
        self.best_state = None
        self.best_epoch = -1
        self.patience = 0
        self.history = []

    # ------------------------------------------------------------------
    def _forward_logits(self, seqs, delta_t):
        return self.model(seqs, delta_t=delta_t)

    def train_epoch(self, epoch, accum_iter):
        self.model.train()
        meters = AverageMeterSet()
        bar = tqdm(self.train_loader, leave=False)
        for batch in bar:
            # validate() leaves the model in eval mode; restore it every step
            self.model.train()
            seqs, labels, delta_t = [x.to(self.device) for x in batch]
            self.optimizer.zero_grad(set_to_none=True)
            if hasattr(self.model, "compute_loss"):
                loss = self.model.compute_loss(seqs, labels, delta_t)
            else:
                logits = self._forward_logits(seqs, delta_t)
                loss = self.ce(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            if self.ema is not None:
                d = self.args.ema_decay
                with torch.no_grad():
                    for k, v in self.model.state_dict().items():
                        if v.dtype.is_floating_point:
                            self.ema[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                        else:
                            self.ema[k] = v.detach().clone()
            meters.update("loss", loss.item())
            accum_iter += 1
            bar.set_description("epoch %d loss %.3f" % (epoch + 1, meters.averages()["loss"]))
            if accum_iter % self.args.val_iterations == 0:
                stop = self.validate(epoch, accum_iter)
                if stop:
                    return accum_iter, True
        return accum_iter, False

    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        backup = None
        if self.ema is not None:                    # evaluate the averaged weights
            backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.model.load_state_dict(self.ema)
        try:
            meters = AverageMeterSet()
            for batch in loader:
                seqs, labels, delta_t = [x.to(self.device) for x in batch]
                scores = self._forward_logits(seqs, delta_t)[:, -1, :]
                scores = masked_scores(scores, seqs)
                metrics = recall_mrr_ndcg(scores, labels.view(-1), self.args.metric_ks)
                for k, v in metrics.items():
                    meters.update(k, v)
            return meters.averages()
        finally:
            if backup is not None:
                self.model.load_state_dict(backup)

    def validate(self, epoch, accum_iter):
        metrics = self.evaluate(self.val_loader)
        self.history.append({"stage": "val", "epoch": epoch + 1,
                             "iter": accum_iter, **metrics})
        metric = metrics["Recall@10"]
        improved = metric > self.best_metric + 1e-6
        if improved:
            self.best_metric = metric
            self.best_epoch = epoch + 1
            self.best_state = copy.deepcopy(
                self.ema if self.ema is not None else self.model.state_dict())
            self.patience = 0
            torch.save({"model": self.best_state, "args": vars(self.args),
                        "epoch": epoch + 1, "val": metrics},
                       os.path.join(self.out_dir, "best_model.pt"))
            print("[val] iter %d epoch %d  Recall@10 %.4f  (best)" % (accum_iter, epoch + 1, metric))
        else:
            self.patience += 1
            print("[val] iter %d epoch %d  Recall@10 %.4f  (patience %d)"
                  % (accum_iter, epoch + 1, metric, self.patience))
        return self.patience >= self.args.early_stopping_patience

    # ------------------------------------------------------------------
    def train(self):
        accum_iter = 0
        t0 = time.time()
        # validation before training guarantees a checkpoint exists
        self.validate(0, accum_iter)
        for epoch in range(self.args.num_epochs):
            accum_iter, stop = self.train_epoch(epoch, accum_iter)
            print("[epoch %d] done, %d iters, %.1f min" % (epoch + 1, accum_iter,
                                                           (time.time() - t0) / 60))
            if stop:
                print("early stopping at epoch %d" % (epoch + 1))
                break
        self.train_time = time.time() - t0
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        # best_state already holds the EMA weights when EMA is enabled, so the
        # EMA branch must be switched off here -- otherwise evaluate() would
        # overwrite the best-epoch weights with the *final* EMA ones.
        self.ema = None
        metrics = self.evaluate(self.test_loader)
        save_json({"best_epoch": self.best_epoch,
                   "best_val_Recall@10": self.best_metric,
                   "train_time_sec": self.train_time,
                   "test": metrics,
                   "history": self.history,
                   "args": vars(self.args)},
                  os.path.join(self.out_dir, "metrics.json"))
        return metrics
