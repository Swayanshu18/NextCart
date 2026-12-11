"""Stage 2: LightGBM LambdaRank over the union of retriever candidates. Stage 3: diversity re-ranking.

Training data comes from the *validation* window: retrievers are fit on interactions before T_val,
generate candidates for validation users, and the label is that user's next item. For the test
window, retrievers are re-fit on everything before T_test and the trained ranker is applied
unchanged, so the ranker never sees a test label.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from .baselines import DAY_MS
from .data import Fold
from .metrics import device, mask_history, mask_unavailable


class Features:
    """Per-fold item statistics computed only from interactions before the cut-off."""

    def __init__(self, fold: Fold, items: pd.DataFrame, text_emb: np.ndarray):
        tr = fold.train
        n = fold.n_items + 1
        self.pop_all = np.bincount(tr["item_idx"], minlength=n).astype(np.float32)
        recent = lambda d: tr[tr["ts"] >= fold.cutoff - d * DAY_MS]["item_idx"]
        self.pop_7 = np.bincount(recent(7), minlength=n).astype(np.float32)
        self.pop_30 = np.bincount(recent(30), minlength=n).astype(np.float32)
        first = np.full(n, np.nan, dtype=np.float64)
        f = tr.groupby("item_idx")["ts"].min()
        first[f.index.to_numpy()] = f.to_numpy()
        self.age_days = ((fold.cutoff - first) / DAY_MS).astype(np.float32)  # NaN = cold item
        mean_r = tr.groupby("item_idx")["rating"].mean()
        self.mean_rating = np.full(n, np.nan, dtype=np.float32)
        self.mean_rating[mean_r.index.to_numpy()] = mean_r.to_numpy()
        it = items.set_index("item_idx").reindex(range(n))
        self.price = it["price"].to_numpy(dtype=np.float32)
        self.store = pd.factorize(it["store"].replace("", np.nan))[0]  # -1 = unknown store
        self.cat = pd.factorize(it["category_l2"].fillna(""))[0]
        self.text = text_emb
        last_ts = tr.groupby("user_idx")["ts"].max()
        self.user_last_ts = dict(zip(last_ts.index.to_numpy(), last_ts.to_numpy()))
        self.cutoff = fold.cutoff
        self.first_ts = fold.item_avail_ts
        # listing date from product metadata (NaN when unknown); independent of reviews
        self.listed_ts = it["listed_ts"].to_numpy(dtype=np.float64)


class MultiStageRanker:
    """Candidates from several retrievers -> LightGBM LambdaRank -> optional diversity re-ranking."""

    def __init__(self, retrievers: dict, n_cand: dict, feats: Features, booster=None, name="Multi-stage ranker",
                 max_per_store: int | None = None):
        self.retrievers, self.n_cand, self.feats, self.booster = retrievers, n_cand, feats, booster
        self.name, self.max_per_store = name, max_per_store

    # ---------------------------------------------------------------- candidates and features
    @torch.no_grad()
    def candidates(self, histories, users, times=None, timings: dict | None = None):
        all_scores, cand, allowed = {}, [], None
        for key, model in self.retrievers.items():
            t0 = time.perf_counter()
            raw = model.score(histories, users, times).float()
            if timings is not None:
                if raw.is_cuda:
                    torch.cuda.synchronize()
                timings[key] = 1000 * (time.perf_counter() - t0)
            if allowed is None:
                blocked = mask_unavailable(mask_history(torch.zeros_like(raw), histories), times, self.feats.first_ts)
                allowed = torch.isfinite(blocked)
            # unavailable / already-bought items get the lowest score but keep a finite value for features
            s = torch.nan_to_num(raw, neginf=-1e4).masked_fill(~allowed, -1e9)
            all_scores[key] = s
            cand.append(s.topk(self.n_cand[key], dim=1).indices)
        cand = torch.cat(cand, 1)
        rows = []
        for i in range(len(histories)):
            u = torch.unique(cand[i])
            rows.append(u[allowed[i, u]])
        return rows, all_scores

    def features(self, histories, users, rows, all_scores, times=None) -> tuple[pd.DataFrame, np.ndarray]:
        f = self.feats
        group_sizes = np.array([len(r) for r in rows])
        off = np.concatenate([[0], np.cumsum(group_sizes)])
        b_idx = torch.as_tensor(np.repeat(np.arange(len(rows)), group_sizes), device=device())
        c_idx = torch.cat(rows)
        cols = {}
        for key, s in all_scores.items():
            sc = s[b_idx, c_idx]
            cols[f"score_{key}"] = torch.nan_to_num(sc, neginf=-1e4).cpu().numpy()
        c = c_idx.cpu().numpy()
        b = b_idx.cpu().numpy()
        # rank of each candidate within each retriever's full ranking for that user
        for key, s in all_scores.items():
            ranks = np.empty(len(c), dtype=np.float32)
            for i, r in enumerate(rows):
                lo, hi = off[i], off[i + 1]
                vals = s[i, r]
                ranks[lo:hi] = (s[i].unsqueeze(0) > vals.unsqueeze(1)).sum(1).float().cpu().numpy()
            cols[f"rank_{key}"] = ranks
        last_item = np.array([h[-1] for h in histories])[b]
        hist_len = np.array([len(h) for h in histories], dtype=np.float32)[b]
        last_ts = np.array([f.user_last_ts.get(u, np.nan) for u in users], dtype=np.float64)[b]
        prof = np.stack([f.text[h[-10:]].mean(0) for h in histories])
        prof /= np.linalg.norm(prof, axis=1, keepdims=True) + 1e-9
        hist_store_share = np.empty(len(c), dtype=np.float32)
        hist_cat_share = np.empty(len(c), dtype=np.float32)
        for i, h in enumerate(histories):
            lo, hi = off[i], off[i + 1]
            cc = c[lo:hi]
            hs, hc = f.store[h], f.cat[h]
            hist_store_share[lo:hi] = (f.store[cc][:, None] == hs[None, :]).mean(1)
            hist_cat_share[lo:hi] = (f.cat[cc][:, None] == hc[None, :]).mean(1)
        cols.update(
            pop_all=np.log1p(f.pop_all[c]), pop_7=np.log1p(f.pop_7[c]), pop_30=np.log1p(f.pop_30[c]),
            age_days=f.age_days[c], is_cold=np.isnan(f.age_days[c]).astype(np.float32),
            mean_rating=f.mean_rating[c], price=f.price[c],
            hist_len=hist_len, days_since_last=((f.cutoff - last_ts) / DAY_MS).astype(np.float32),
            text_sim_last=(f.text[c] * f.text[last_item]).sum(1),
            text_sim_profile=(f.text[c] * prof[b]).sum(1),
            same_store_last=(f.store[c] == f.store[last_item]).astype(np.float32),
            same_cat_last=(f.cat[c] == f.cat[last_item]).astype(np.float32),
            hist_store_share=hist_store_share, hist_cat_share=hist_cat_share,
        )
        # Time of the request (known when serving): how fresh each listing is, and how old the model is.
        t = np.full(len(histories), f.cutoff, dtype=np.float64) if times is None else np.asarray(times, dtype=np.float64)
        cols["days_since_listed"] = ((t[b] - f.listed_ts[c]) / DAY_MS).astype(np.float32)
        cols["model_age_days"] = ((t[b] - f.cutoff) / DAY_MS).astype(np.float32)
        X = pd.DataFrame(cols)
        return X, group_sizes

    # ---------------------------------------------------------------- scoring interface
    @torch.no_grad()
    def score(self, histories, users, times=None) -> torch.Tensor:
        rows, all_scores = self.candidates(histories, users, times)
        X, sizes = self.features(histories, users, rows, all_scores, times)
        pred = self.booster.predict(X[self.booster.feature_name()])
        out = torch.full((len(histories), self.feats.text.shape[0]), -torch.inf, device=device())
        lo = 0
        for i, r in enumerate(rows):
            p = pred[lo: lo + len(r)]
            lo += len(r)
            if self.max_per_store:
                p = self._diversify(r.cpu().numpy(), p)
            out[i, r] = torch.as_tensor(p, dtype=torch.float32, device=device()) + 1e6
        return out

    def _diversify(self, cand: np.ndarray, p: np.ndarray, top: int = 10) -> np.ndarray:
        """Greedy: at most ``max_per_store`` items from one store in the top ``top``; the rest keep their order."""
        order = np.argsort(-p)
        chosen, count, rest = [], {}, []
        for j in order:
            s = self.feats.store[cand[j]]
            if len(chosen) < top and (s < 0 or count.get(s, 0) < self.max_per_store):
                chosen.append(j)
                count[s] = count.get(s, 0) + 1
            else:
                rest.append(j)
        new = np.empty_like(p)
        final = chosen + rest
        new[final] = np.arange(len(final), 0, -1, dtype=p.dtype)
        return new


def build_training_frame(ranker: MultiStageRanker, fold: Fold, batch_size: int = 256):
    """Candidates + features + labels for every user in ``fold`` (used on the validation window)."""
    Xs, ys, groups, users_out, hit = [], [], [], [], []
    for s in range(0, len(fold.users), batch_size):
        e = min(s + batch_size, len(fold.users))
        hist, us, tg = fold.histories[s:e], fold.users[s:e], fold.targets[s:e]
        rows, all_scores = ranker.candidates(hist, us, fold.target_ts[s:e])
        X, sizes = ranker.features(hist, us, rows, all_scores, fold.target_ts[s:e])
        c = torch.cat(rows).cpu().numpy()
        y = (c == np.repeat(tg, sizes)).astype(np.int32)
        Xs.append(X)
        ys.append(y)
        groups.append(sizes)
        users_out.append(np.repeat(us, sizes))
        hit.append([int((r.cpu().numpy() == t).any()) for r, t in zip(rows, tg)])
    return (pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(groups),
            np.concatenate(users_out), np.concatenate(hit))
