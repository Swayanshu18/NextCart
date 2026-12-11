"""Two-tower retrieval model with a hybrid (ID + text) item tower.

* Item tower: ID embedding + MLP(text embedding). During training the ID part is dropped at random
  (ID dropout, as in DropoutNet), so the model learns item vectors that work from text alone. At
  inference, items with no training interactions (cold items) use the text part only.
* User tower: learned recency-weighted pooling of the history's item vectors, then an MLP.
* Loss: full softmax over the whole catalogue (25k items fits on a 4 GB GPU), so there is no
  sampling bias to correct. Vectors are L2-normalised; serving uses FAISS inner-product search.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MAX_SEQ_LEN, SEED
from .data import Fold
from .metrics import device
from .seq import pad_left, prefix_examples, user_sequences


class TwoTowerNet(nn.Module):
    def __init__(self, n_items: int, text_emb: np.ndarray, dim: int = 64, use_id: bool = True,
                 use_text: bool = True, id_dropout: float = 0.3, max_len: int = MAX_SEQ_LEN, tau: float = 0.05):
        super().__init__()
        assert use_id or use_text
        self.use_id, self.use_text, self.id_dropout, self.tau = use_id, use_text, id_dropout, tau
        self.id_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        self.register_buffer("text", torch.as_tensor(text_emb, dtype=torch.float32))
        self.register_buffer("seen", torch.ones(n_items + 1, dtype=torch.bool))
        t = text_emb.shape[1]
        self.text_mlp = nn.Sequential(nn.Linear(t, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.pos_logit = nn.Parameter(torch.zeros(max_len))
        self.user_mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def item_vec(self, idx: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        v = 0
        if self.use_id:
            e = self.id_emb(idx)
            if self.training and self.id_dropout > 0 and self.use_text:
                keep = (torch.rand(idx.shape, device=idx.device) > self.id_dropout).float()
                e = e * keep.unsqueeze(-1)
            elif not self.training:
                e = e * self.seen[idx].float().unsqueeze(-1)  # cold items: text part only
            v = v + e
        if self.use_text:
            v = v + self.text_mlp(self.text[idx])
        return F.normalize(v, dim=-1) if normalize else v

    def user_vec(self, H: torch.Tensor) -> torch.Tensor:
        e = self.item_vec(H, normalize=False)                       # [B, L, d]
        mask = H > 0
        w = self.pos_logit.expand_as(H).masked_fill(~mask, -1e9).softmax(dim=1)
        pooled = (w.unsqueeze(-1) * e).sum(1)
        return F.normalize(pooled + self.user_mlp(pooled), dim=-1)

    def all_items(self) -> torch.Tensor:
        idx = torch.arange(self.text.shape[0], device=self.text.device)
        return self.item_vec(idx)


class TwoTower:
    def __init__(self, text_emb: np.ndarray, dim: int = 64, use_id: bool = True, use_text: bool = True,
                 id_dropout: float = 0.3, epochs: int = 10, batch_size: int = 512, lr: float = 2e-3,
                 tau: float = 0.05, weight_decay: float = 1e-6, name: str | None = None, verbose: bool = True):
        self.text_emb = text_emb
        self.kw = dict(dim=dim, use_id=use_id, use_text=use_text, id_dropout=id_dropout, tau=tau)
        self.epochs, self.batch_size, self.lr, self.wd, self.verbose = epochs, batch_size, lr, weight_decay, verbose
        kind = "hybrid" if (use_id and use_text) else ("ID only" if use_id else "text only")
        self.name = name or f"Two-tower ({kind})"
        self.history: list[dict] = []

    def fit(self, fold: Fold, eval_fold: Fold | None = None) -> "TwoTower":
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        dev = device()
        H, y = prefix_examples(user_sequences(fold.train), MAX_SEQ_LEN)
        self.net = TwoTowerNet(fold.n_items, self.text_emb, **self.kw).to(dev)
        self.net.seen.copy_(torch.as_tensor(fold.item_seen, device=dev))
        self.net.seen[0] = True
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        Ht, yt = torch.as_tensor(H), torch.as_tensor(y)
        steps = self.epochs * ((len(y) + self.batch_size - 1) // self.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.1)
        for ep in range(self.epochs):
            self.net.train()
            t0, tot, n = time.perf_counter(), 0.0, 0
            perm = torch.randperm(len(yt))
            for s in range(0, len(perm), self.batch_size):
                b = perm[s: s + self.batch_size]
                hb, yb = Ht[b].to(dev, non_blocking=True), yt[b].to(dev, non_blocking=True)
                u = self.net.user_vec(hb)
                items = self.net.all_items()
                logits = u @ items.T / self.net.tau
                logits[:, 0] = -1e9
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(b)
                n += len(b)
            rec = {"epoch": ep + 1, "loss": tot / n, "secs": time.perf_counter() - t0}
            if eval_fold is not None:
                from .metrics import evaluate
                self.net.eval()
                with torch.no_grad():
                    self.item_matrix = self.net.all_items()
                r = evaluate(self, eval_fold)
                rec.update({"val_recall@50": r["recall@50"], "val_ndcg@10": r["ndcg@10"]})
            self.history.append(rec)
            if self.verbose:
                print(f"  [{self.name}] " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                      for k, v in rec.items()), flush=True)
        self.net.eval()
        with torch.no_grad():
            self.item_matrix = self.net.all_items()
        return self

    @torch.no_grad()
    def user_vectors(self, histories: list[np.ndarray]) -> torch.Tensor:
        self.net.eval()
        H = torch.as_tensor(pad_left(histories, MAX_SEQ_LEN), device=self.item_matrix.device)
        return self.net.user_vec(H)

    @torch.no_grad()
    def score(self, histories, users, times=None) -> torch.Tensor:
        return self.user_vectors(histories) @ self.item_matrix.T
