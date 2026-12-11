"""SASRec (Kang & McAuley, 2018): causal self-attention over the purchase sequence.

Trained with full-softmax cross-entropy over the whole catalogue instead of the original
one-negative BCE loss; Klenitskiy & Vasilev (RecSys 2023) showed this change alone makes SASRec
much stronger. Optional hybrid item embeddings (ID + projected text) let it score cold items.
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
from .seq import pad_left, sasrec_windows, user_sequences


class SASRecNet(nn.Module):
    def __init__(self, n_items: int, text_emb: np.ndarray | None, dim: int = 64, n_layers: int = 2,
                 n_heads: int = 2, dropout: float = 0.2, max_len: int = MAX_SEQ_LEN, id_dropout: float = 0.0):
        super().__init__()
        self.id_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        self.use_text = text_emb is not None
        self.id_dropout = id_dropout
        if self.use_text:
            self.register_buffer("text", torch.as_tensor(text_emb, dtype=torch.float32))
            self.text_proj = nn.Sequential(nn.Linear(text_emb.shape[1], 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.register_buffer("seen", torch.ones(n_items + 1, dtype=torch.bool))
        self.pos = nn.Embedding(max_len, dim)
        layer = nn.TransformerEncoderLayer(dim, n_heads, 4 * dim, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.max_len = max_len
        self.n_heads = n_heads

    def item_table(self) -> torch.Tensor:
        w = self.id_emb.weight
        if not self.use_text:
            return w
        if self.training and self.id_dropout > 0:
            keep = (torch.rand(w.shape[0], 1, device=w.device) > self.id_dropout).float()
            w = w * keep
        elif not self.training:
            w = w * self.seen.float().unsqueeze(-1)
        return w + self.text_proj(self.text)

    def forward(self, x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        h = table[x] * (table.shape[1] ** 0.5) + self.pos(torch.arange(L, device=x.device))
        h = self.drop(h) * (x > 0).unsqueeze(-1)
        # One boolean mask (True = blocked): causal + padded keys. The diagonal is always allowed, so
        # padded query rows attend to themselves instead of producing NaN rows that leak into later layers.
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        m = causal.unsqueeze(0) | (x == 0).unsqueeze(1)
        m = m & ~torch.eye(L, dtype=torch.bool, device=x.device)
        h = self.encoder(h, mask=m.repeat_interleave(self.n_heads, 0))
        return self.norm(h)


class SASRec:
    def __init__(self, text_emb: np.ndarray | None = None, dim: int = 64, n_layers: int = 2, n_heads: int = 2,
                 dropout: float = 0.2, epochs: int = 20, batch_size: int = 256, lr: float = 1e-3,
                 id_dropout: float = 0.0, name: str | None = None, verbose: bool = True):
        self.text_emb = text_emb
        self.kw = dict(dim=dim, n_layers=n_layers, n_heads=n_heads, dropout=dropout, id_dropout=id_dropout)
        self.epochs, self.batch_size, self.lr, self.verbose = epochs, batch_size, lr, verbose
        self.name = name or ("SASRec (ID + text)" if text_emb is not None else "SASRec")
        self.history: list[dict] = []

    def fit(self, fold: Fold, eval_fold: Fold | None = None) -> "SASRec":
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        dev = device()
        X, Y = sasrec_windows(user_sequences(fold.train), MAX_SEQ_LEN)
        self.net = SASRecNet(fold.n_items, self.text_emb, **self.kw).to(dev)
        self.net.seen.copy_(torch.as_tensor(fold.item_seen, device=dev))
        self.net.seen[0] = True
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.0)
        Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
        for ep in range(self.epochs):
            self.net.train()
            t0, tot, n = time.perf_counter(), 0.0, 0
            perm = torch.randperm(len(Xt))
            for s in range(0, len(perm), self.batch_size):
                b = perm[s: s + self.batch_size]
                xb, yb = Xt[b].to(dev, non_blocking=True), Yt[b].to(dev, non_blocking=True)
                table = self.net.item_table()
                h = self.net(xb, table)
                valid = yb > 0
                logits = h[valid] @ table.T
                logits[:, 0] = -1e9
                loss = F.cross_entropy(logits, yb[valid])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item() * int(valid.sum())
                n += int(valid.sum())
            rec = {"epoch": ep + 1, "loss": tot / n, "secs": time.perf_counter() - t0}
            if eval_fold is not None:
                from .metrics import evaluate
                self.net.eval()
                with torch.no_grad():
                    self.table = self.net.item_table()
                r = evaluate(self, eval_fold)
                rec.update({"val_recall@50": r["recall@50"], "val_ndcg@10": r["ndcg@10"]})
            self.history.append(rec)
            if self.verbose:
                print(f"  [{self.name}] " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                      for k, v in rec.items()), flush=True)
        self.net.eval()
        with torch.no_grad():
            self.table = self.net.item_table()
        return self

    @torch.no_grad()
    def user_vectors(self, histories: list[np.ndarray]) -> torch.Tensor:
        self.net.eval()
        x = torch.as_tensor(pad_left(histories, MAX_SEQ_LEN), device=self.table.device)
        return self.net(x, self.table)[:, -1]

    @torch.no_grad()
    def score(self, histories, users, times=None) -> torch.Tensor:
        return self.user_vectors(histories) @ self.table.T
