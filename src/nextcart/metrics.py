"""Full-ranking evaluation (no sampled negatives) for next-item recommendation.

Every model exposes ``score(histories, users) -> torch.Tensor[B, n_items + 1]``. The evaluator masks
padding and already-interacted items, computes the exact rank of the held-out item among *all* items
(ties count half), and derives HitRate/Recall@K, NDCG@K and MRR. It also returns beyond-accuracy
metrics on the top-10 lists: catalogue coverage and popularity concentration.
"""
from __future__ import annotations

import math
import time
from typing import Protocol

import numpy as np
import torch

from .config import KS
from .data import Fold


class Recommender(Protocol):
    name: str

    def score(self, histories: list[np.ndarray], users: np.ndarray, times: np.ndarray | None = None) -> torch.Tensor: ...


DELAY_BUCKETS = (0, 30, 90, 180, 10_000)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mask_unavailable(scores: torch.Tensor, times: np.ndarray | None, item_avail_ts: np.ndarray | None) -> torch.Tensor:
    """Block items that did not exist yet at each row's prediction time."""
    if times is None or item_avail_ts is None:
        return scores
    first = torch.as_tensor(item_avail_ts, device=scores.device)
    t = torch.as_tensor(np.asarray(times, dtype=np.int64), device=scores.device)
    return scores.masked_fill(first.unsqueeze(0) > t.unsqueeze(1), -torch.inf)


def mask_history(scores: torch.Tensor, histories: list[np.ndarray]) -> torch.Tensor:
    scores[:, 0] = -torch.inf
    rows = np.concatenate([np.full(len(h), i) for i, h in enumerate(histories)])
    cols = np.concatenate(histories)
    scores[torch.as_tensor(rows, device=scores.device), torch.as_tensor(cols, device=scores.device)] = -torch.inf
    return scores


@torch.no_grad()
def rank_targets(model: Recommender, fold: Fold, batch_size: int = 512, topn: int = 10):
    """Return (ranks[n_users] 0-based, top-n item ids[n_users, topn])."""
    ranks = np.empty(len(fold.users), dtype=np.float64)
    tops = np.empty((len(fold.users), topn), dtype=np.int64)
    for s in range(0, len(fold.users), batch_size):
        e = min(s + batch_size, len(fold.users))
        hist = fold.histories[s:e]
        times = fold.target_ts[s:e]
        sc = model.score(hist, fold.users[s:e], times).float()
        sc = mask_history(sc, hist)
        sc = mask_unavailable(sc, times, fold.item_avail_ts)
        tgt = torch.as_tensor(np.array(fold.targets[s:e]), device=sc.device)
        t = sc.gather(1, tgt[:, None])
        higher = (sc > t).sum(1)
        ties = (sc == t).sum(1) - 1
        ranks[s:e] = (higher.double() + ties.double() / 2).cpu().numpy()
        tops[s:e] = sc.topk(topn, dim=1).indices.cpu().numpy()
    return ranks, tops


def metrics_from_ranks(ranks: np.ndarray, ks=KS) -> dict:
    out = {}
    for k in ks:
        hit = ranks < k
        out[f"recall@{k}"] = float(hit.mean())
        out[f"ndcg@{k}"] = float(np.where(hit, 1.0 / np.log2(ranks + 2), 0.0).mean())
    out["mrr"] = float((1.0 / (ranks + 1)).mean())
    out["median_rank"] = float(np.median(ranks))
    return out


def beyond_accuracy(tops: np.ndarray, fold: Fold) -> dict:
    counts = np.bincount(fold.train["item_idx"], minlength=fold.n_items + 1).astype(float)
    order = np.argsort(-counts[1:]) + 1
    head = np.zeros(fold.n_items + 1, dtype=bool)
    head[order[: max(1, int(0.01 * fold.n_items))]] = True
    return {
        "coverage@10": float(len(np.unique(tops)) / fold.n_items),
        "top1pct_share@10": float(head[tops].mean()),  # share of recommendations from the 1% most popular items
    }


def evaluate(model: Recommender, fold: Fold, batch_size: int = 512) -> dict:
    t0 = time.perf_counter()
    ranks, tops = rank_targets(model, fold, batch_size)
    secs = time.perf_counter() - t0
    cold = fold.cold_target
    res = {"model": model.name, "fold": fold.name, "n_users": len(ranks)}
    res.update(metrics_from_ranks(ranks))
    res.update(beyond_accuracy(tops, fold))
    if cold.any():
        res.update({f"cold_{k}": v for k, v in metrics_from_ranks(ranks[cold], (10, 50)).items() if "@" in k})
        res.update({f"warm_{k}": v for k, v in metrics_from_ranks(ranks[~cold], (10, 50)).items() if "@" in k})
    res["cold_share"] = float(cold.mean())
    d = fold.delay_days
    for lo, hi in zip(DELAY_BUCKETS[:-1], DELAY_BUCKETS[1:]):
        sel = (d >= lo) & (d < hi)
        if sel.any():
            res[f"recall@50_delay_{lo}_{hi}"] = float((ranks[sel] < 50).mean())
    res["score_ms_per_user"] = 1000 * secs / max(1, len(ranks))
    res["_ranks"] = ranks
    return res


def ndcg_single(rank: float, k: int) -> float:
    return 1.0 / math.log2(rank + 2) if rank < k else 0.0
