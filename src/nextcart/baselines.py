"""Strong non-neural baselines: recent popularity, ItemKNN (cosine), EASE (Steck, 2019).

Tuned baselines are often competitive with neural recommenders (Dacrema et al., 2019), so every
neural model in this project has to beat these on the same leakage-free split.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from .data import Fold
from .metrics import device

DAY_MS = 86_400_000


def user_item_matrix(fold: Fold) -> sp.csr_matrix:
    tr = fold.train
    n_users = int(tr["user_idx"].max()) + 1
    return sp.csr_matrix(
        (np.ones(len(tr), dtype=np.float32), (tr["user_idx"].to_numpy(), tr["item_idx"].to_numpy())),
        shape=(n_users, fold.n_items + 1),
    )


def history_matrix(histories: list[np.ndarray], n_cols: int) -> sp.csr_matrix:
    rows = np.concatenate([np.full(len(h), i) for i, h in enumerate(histories)])
    cols = np.concatenate(histories)
    return sp.csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(histories), n_cols))


class Popularity:
    """Interaction counts in the last ``window_days`` before the cut-off (None = all time)."""

    def __init__(self, window_days: int | None = 30):
        self.window_days = window_days
        self.name = f"Popularity ({window_days}d)" if window_days else "Popularity (all time)"

    def fit(self, fold: Fold) -> "Popularity":
        tr = fold.train
        if self.window_days:
            tr = tr[tr["ts"] >= fold.cutoff - self.window_days * DAY_MS]
        counts = np.bincount(tr["item_idx"], minlength=fold.n_items + 1).astype(np.float32)
        # tiny all-time term breaks ties among items with no recent interactions
        counts += 1e-3 * np.bincount(fold.train["item_idx"], minlength=fold.n_items + 1) / len(fold.train)
        self.counts = torch.as_tensor(counts, device=device())
        return self

    def score(self, histories, users, times=None) -> torch.Tensor:
        return self.counts.expand(len(histories), -1).clone()


class ItemKNN:
    """Item-item cosine similarity on the binary user-item matrix, top-``k`` neighbours per item.

    A user's score for item j is sum over history items i of sim(i, j) * decay^(age of i in the sequence).
    """

    def __init__(self, k: int = 200, shrink: float = 10.0, decay: float = 1.0):
        self.k, self.shrink, self.decay = k, shrink, decay
        self.name = "ItemKNN"

    def fit(self, fold: Fold) -> "ItemKNN":
        X = user_item_matrix(fold)
        co = (X.T @ X).tocsr().astype(np.float32)
        deg = np.asarray(X.sum(0)).ravel()
        co.setdiag(0)
        co.eliminate_zeros()
        r, c = co.nonzero()
        co.data = co.data / (np.sqrt(deg[r] * deg[c]) + self.shrink)
        self.sim = _top_k_rows(co, self.k)
        self.n_cols = fold.n_items + 1
        return self

    def score(self, histories, users, times=None) -> torch.Tensor:
        if self.decay < 1.0:
            rows, cols, vals = [], [], []
            for i, h in enumerate(histories):
                rows.append(np.full(len(h), i))
                cols.append(h)
                vals.append(self.decay ** np.arange(len(h) - 1, -1, -1, dtype=np.float32))
            H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(len(histories), self.n_cols))
        else:
            H = history_matrix(histories, self.n_cols)
        s = (H @ self.sim).toarray()
        return torch.as_tensor(s, device=device())


def _top_k_rows(m: sp.csr_matrix, k: int) -> sp.csr_matrix:
    m = m.tocsr()
    rows, cols, vals = [], [], []
    for i in range(m.shape[0]):
        a, b = m.indptr[i], m.indptr[i + 1]
        if b == a:
            continue
        d, idx = m.data[a:b], m.indices[a:b]
        if b - a > k:
            sel = np.argpartition(-d, k)[:k]
            d, idx = d[sel], idx[sel]
        rows.append(np.full(len(idx), i))
        cols.append(idx)
        vals.append(d)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=m.shape)


class EASE:
    """Embarrassingly Shallow Autoencoder (Steck, 2019): closed-form item-item weights.

    B = I - P / diag(P), P = (X^T X + lambda I)^-1, restricted to the ``max_items`` most popular items
    so the dense inverse fits in 4 GB of GPU memory. Other items get a score of -inf.
    """

    def __init__(self, lam: float = 500.0, max_items: int = 12000):
        self.lam, self.max_items = lam, max_items
        self.name = "EASE"

    def fit(self, fold: Fold) -> "EASE":
        X = user_item_matrix(fold)
        counts = np.asarray(X.sum(0)).ravel()
        counts[0] = 0
        keep = np.argsort(-counts)[: self.max_items]
        keep = np.sort(keep[counts[keep] > 0])
        Xs = X[:, keep]
        dev = device()
        G = torch.as_tensor((Xs.T @ Xs).toarray(), dtype=torch.float32, device=dev)
        G += self.lam * torch.eye(len(keep), device=dev)
        P = torch.linalg.inv(G)
        del G
        B = P / (-torch.diag(P))
        B.fill_diagonal_(0.0)
        self.B = B
        self.keep = keep
        self.n_cols = fold.n_items + 1
        self.col_of = np.full(self.n_cols, -1)
        self.col_of[keep] = np.arange(len(keep))
        return self

    def score(self, histories, users, times=None) -> torch.Tensor:
        dev = self.B.device
        H = torch.zeros(len(histories), len(self.keep), device=dev)
        for i, h in enumerate(histories):
            c = self.col_of[h]
            c = c[c >= 0]
            H[i, torch.as_tensor(c, device=dev)] = 1.0
        out = torch.full((len(histories), self.n_cols), -torch.inf, device=dev)
        out[:, torch.as_tensor(self.keep, device=dev)] = H @ self.B
        return out
