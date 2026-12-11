"""Load the trained multi-stage system and serve recommendations; FAISS ANN benchmark.

The bundle saved by the pipeline holds the retrievers trained on data before T_test, the ranker
features for that cut-off and the LightGBM ranker.
"""
from __future__ import annotations

import json
import time
from functools import cached_property

import faiss
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from . import config
from .metrics import mask_history, mask_unavailable
from .ranker import MultiStageRanker


class RecService:
    def __init__(self):
        bundle = torch.load(config.ARTIFACT_DIR / "serving.pt", weights_only=False,
                            map_location="cuda" if torch.cuda.is_available() else "cpu")
        booster = lgb.Booster(model_file=str(config.ARTIFACT_DIR / "ranker.txt"))
        self.cutoff = bundle["cutoff"]
        self.retrievers = bundle["retrievers"]
        self.ranker = MultiStageRanker(self.retrievers, bundle["sources"], bundle["features"], booster)
        self.items = pd.read_parquet(config.PROCESSED_DIR / "items.parquet").set_index("item_idx").sort_index()
        inter = pd.read_parquet(config.PROCESSED_DIR / "interactions.parquet")
        self.inter = inter
        hist = inter[inter["ts"] < self.cutoff].groupby("user_idx")["item_idx"].apply(np.asarray)
        self.history = hist.to_dict()
        self.asin_to_idx = dict(zip(self.items["parent_asin"], self.items.index))
        self.seen = bundle["features"].pop_all > 0

    def item_info(self, idx: int) -> dict:
        r = self.items.loc[int(idx)]
        return {"item_idx": int(idx), "asin": r["parent_asin"], "title": r["title"], "store": r["store"],
                "price": None if pd.isna(r["price"]) else float(r["price"]), "new_item": bool(not self.seen[int(idx)])}

    def recommend(self, history: list[int], k: int = 10, at_ms: int | None = None, model: str = "ranker",
                  user_idx: int = -1) -> dict:
        t0 = time.perf_counter()
        h = [np.asarray(history, dtype=np.int64)]
        at = np.array([at_ms if at_ms is not None else self.cutoff], dtype=np.int64)
        m = self.ranker if model == "ranker" else self.retrievers[model]
        with torch.no_grad():
            s = m.score(h, np.array([user_idx]), at).float()
            s = mask_history(s, h)
            s = mask_unavailable(s, at, self.ranker.feats.first_ts)
            top = s.topk(k, dim=1).indices[0].cpu().numpy()
        ms = 1000 * (time.perf_counter() - t0)
        return {"model": model, "latency_ms": round(ms, 1), "items": [self.item_info(i) for i in top]}

    # ------------------------------------------------------------------ step-by-step explanation
    def explain(self, history: list[int], at_ms: int | None = None, user_idx: int = -1, k: int = 10,
                per_source: int = 8) -> dict:
        """Run the multi-stage ranker once and return every intermediate step.

        Returns the funnel sizes and per-stage latency, each retriever's own top items, which retrievers
        proposed each candidate, the ranker's feature table and per-feature contributions (LightGBM
        ``pred_contrib``: SHAP values in log-odds-like ranking-score units) for the final top ``k``.
        """
        rk = self.ranker
        h = [np.asarray(history, dtype=np.int64)]
        at = np.array([at_ms if at_ms is not None else self.cutoff], dtype=np.int64)
        users = np.array([user_idx])
        timings: dict[str, float] = {}
        with torch.no_grad():
            t0 = time.perf_counter()
            rows, all_scores = rk.candidates(h, users, at, timings=timings)
            t1 = time.perf_counter()
            X, _ = rk.features(h, users, rows, all_scores, at)
            t2 = time.perf_counter()
            Xf = X[rk.booster.feature_name()]
            pred = rk.booster.predict(Xf)
            contrib = rk.booster.predict(Xf, pred_contrib=True)
            t3 = time.perf_counter()
        cand = rows[0].cpu().numpy()
        n_allowed = int((next(iter(all_scores.values()))[0] > -1e8).sum().item())

        # each retriever's own ranked list (restricted to allowed items) and who proposed what
        found_by: dict[int, list[tuple[str, int]]] = {}
        sources = {}
        for key, s in all_scores.items():
            n = rk.n_cand.get(key, 0)
            top = s[0].topk(max(n, per_source)).indices.cpu().numpy()
            sources[key] = {"n_candidates": n, "latency_ms": round(timings.get(key, 0.0), 1),
                            "top": [self.item_info(i) for i in top[:per_source]]}
            for r, i in enumerate(top[:n]):
                found_by.setdefault(int(i), []).append((key, r))
        only_one = {key: 0 for key in sources}
        for lst in found_by.values():
            if len(lst) == 1:
                only_one[lst[0][0]] += 1
        for key in sources:
            sources[key]["unique"] = only_one[key]

        names = list(Xf.columns)
        order = np.argsort(-pred)
        final = []
        for pos, j in enumerate(order[:k]):
            item = self.item_info(int(cand[j]))
            item.update(final_rank=pos + 1, score=float(pred[j]), found_by=found_by.get(int(cand[j]), []),
                        contributions=dict(zip(names + ["(baseline)"], contrib[j].tolist())),
                        features={c: float(Xf.iloc[j][c]) for c in names})
            final.append(item)
        cand_rank = {int(cand[j]): pos + 1 for pos, j in enumerate(order)}
        return {
            "funnel": {"catalogue": int(self.items.shape[0]), "allowed": n_allowed, "candidates": int(len(cand)),
                       "final": k},
            "latency_ms": {"retrieval": round(1000 * (t1 - t0), 1), "features": round(1000 * (t2 - t1), 1),
                           "ranking": round(1000 * (t3 - t2), 1), "total": round(1000 * (t3 - t0), 1)},
            "sources": sources, "final": final, "candidate_rank": cand_rank,
        }

    # ------------------------------------------------------------------ ANN retrieval
    @cached_property
    def faiss_index(self):
        tt = self.retrievers["tt"]
        vecs = tt.item_matrix.detach().cpu().numpy().astype(np.float32)
        index = faiss.IndexHNSWFlat(vecs.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.add(vecs)
        index.hnsw.efSearch = 128
        return index

    def similar_items(self, item_idx: int, k: int = 10) -> list[dict]:
        tt = self.retrievers["tt"]
        q = tt.item_matrix[int(item_idx)].detach().cpu().numpy()[None].astype(np.float32)
        _, idx = self.faiss_index.search(q, k + 1)
        return [self.item_info(i) for i in idx[0] if i > 0 and i != item_idx][:k]


def faiss_benchmark(svc: RecService, n_users: int = 2000, k: int = 100) -> dict:
    """Exact (brute force) vs. HNSW search over two-tower vectors: latency and recall of the true top-k."""
    tt = svc.retrievers["tt"]
    users = list(svc.history)[:n_users]
    U = tt.user_vectors([svc.history[u] for u in users]).cpu().numpy().astype(np.float32)
    V = tt.item_matrix.detach().cpu().numpy().astype(np.float32)
    flat = faiss.IndexFlatIP(V.shape[1])
    flat.add(V)
    t0 = time.perf_counter()
    for i in range(len(U)):
        flat.search(U[i: i + 1], k)
    exact_ms = 1000 * (time.perf_counter() - t0) / len(U)
    _, truth = flat.search(U, k)
    out = {"n_items": int(V.shape[0]), "k": k, "exact_ms_per_query": exact_ms, "hnsw": []}
    for ef in (16, 32, 64, 128):
        svc.faiss_index.hnsw.efSearch = ef
        t0 = time.perf_counter()
        for i in range(len(U)):
            svc.faiss_index.search(U[i: i + 1], k)
        ms = 1000 * (time.perf_counter() - t0) / len(U)
        _, got = svc.faiss_index.search(U, k)
        rec = np.mean([len(set(a) & set(b)) / k for a, b in zip(got, truth)])
        out["hnsw"].append({"efSearch": ef, "ms_per_query": ms, "recall_vs_exact": float(rec)})
    svc.faiss_index.hnsw.efSearch = 128
    return out


def latency_benchmark(svc: RecService, n: int = 200) -> dict:
    users = list(svc.history)[:n]
    out = {}
    for model in ("pop30", "sas_text", "tt", "ranker"):
        svc.recommend(svc.history[users[0]].tolist(), model=model)  # warm-up
        times = [svc.recommend(svc.history[u].tolist(), model=model, user_idx=u)["latency_ms"] for u in users]
        out[model] = {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    return out


if __name__ == "__main__":
    svc = RecService()
    res = {"faiss": faiss_benchmark(svc), "latency_single_request": latency_benchmark(svc)}
    (config.ARTIFACT_DIR / "serving_benchmark.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
