"""Evaluation-protocol experiments (run after ``nextcart.pipeline``).

1. Protocol comparison: the common leave-last-out split (each user's last item is the test item,
   everything else, including other users' *future* interactions, is training data) vs. the global
   temporal split used everywhere else in this project. Do the two protocols rank models the same way?
2. Availability leak: the "new arrivals" retriever evaluated with item availability taken from the first
   review (leaky: for some targets the first review *is* the target) vs. from the listing date.

    python -m nextcart.experiments
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config
from .baselines import EASE, ItemKNN, Popularity
from .data import Dataset, Fold, load_dataset
from .metrics import evaluate
from .sasrec import SASRec
from .text import NewArrivals, item_text_embeddings
from .two_tower import TwoTower


def leave_last_out_fold(ds: Dataset, n_eval: int = 15000, seed: int = config.SEED) -> Fold:
    inter = ds.inter
    last = inter.groupby("user_idx", sort=False).tail(1)
    train = inter.drop(last.index)
    hist = train.groupby("user_idx")["item_idx"].apply(np.asarray)
    last = last[last["user_idx"].isin(hist.index)]
    rng = np.random.default_rng(seed)
    last = last.iloc[np.sort(rng.choice(len(last), min(n_eval, len(last)), replace=False))]
    seen = np.zeros(ds.n_items + 1, dtype=bool)
    seen[train["item_idx"].unique()] = True
    users = last["user_idx"].to_numpy()
    return Fold(name="leave-last-out", cutoff=int(inter["ts"].max()) + 1, train=train, users=users,
                histories=[hist[u] for u in users], targets=last["item_idx"].to_numpy(),
                target_ts=last["ts"].to_numpy(), n_items=ds.n_items, item_seen=seen, item_avail_ts=None)


def protocol_comparison(ds: Dataset, emb: np.ndarray, log) -> pd.DataFrame:
    makers = {
        "pop_all": lambda: Popularity(None),
        "itemknn": lambda: ItemKNN(k=200, decay=0.7),
        "ease": lambda: EASE(lam=500),
        "tt": lambda: TwoTower(emb, epochs=6, verbose=False),
        "sas": lambda: SASRec(None, epochs=14, verbose=False),
    }
    loo = leave_last_out_fold(ds)
    log(f"leave-last-out: {len(loo.users)} eval users, {len(loo.train)} train interactions")
    rows = []
    for key, make in makers.items():
        t0 = time.perf_counter()
        r = evaluate(make().fit(loo), loo)
        r.pop("_ranks")
        r["key"] = key
        rows.append(r)
        log(f"  LOO {r['model']:28s} R@10={r['recall@10']:.4f} N@10={r['ndcg@10']:.4f} ({time.perf_counter() - t0:.0f}s)")
    loo_df = pd.DataFrame(rows)[["key", "model", "recall@10", "ndcg@10", "recall@50"]]
    tem = json.loads((config.ARTIFACT_DIR / "results.json").read_text())["test"]["models"]
    tem_df = pd.DataFrame(tem)[["key", "recall@10", "ndcg@10", "recall@50"]]
    keys = list(makers) + ["pop30"]
    df = loo_df.merge(tem_df, on="key", how="outer", suffixes=("_loo", "_temporal"))
    df = df[df["key"].isin(keys)]
    df.loc[df["key"] == "pop30", "model"] = "Popularity (30d)"
    df["rank_loo"] = df["ndcg@10_loo"].rank(ascending=False)
    df["rank_temporal"] = df["ndcg@10_temporal"].rank(ascending=False)
    return df


def availability_leak(ds: Dataset, emb: np.ndarray, log) -> dict:
    test = ds.fold("test")
    leaky = Fold(**{**test.__dict__})
    first = np.full(ds.n_items + 1, np.iinfo(np.int64).max, dtype=np.int64)
    first[ds.items["item_idx"].to_numpy()] = ds.items["first_ts"].to_numpy()
    leaky.item_avail_ts = first
    out = {}
    for name, f in (("first_review", leaky), ("listing_date", test)):
        r = evaluate(NewArrivals(emb).fit(f), f)
        out[name] = {k: r[k] for k in ("recall@10", "ndcg@10", "recall@50", "cold_recall@50")}
        out[name]["target_available_at_its_own_review"] = float((f.item_avail_ts[f.targets] == f.target_ts).mean())
        log(f"  availability from {name:13s} R@10={r['recall@10']:.4f} R@50={r['recall@50']:.4f} cold R@50={r['cold_recall@50']:.4f}")
    return out


def run() -> dict:
    log = lambda s: print(s, flush=True)
    ds = load_dataset()
    emb = item_text_embeddings(ds)
    t0 = time.perf_counter()
    out = {"availability_leak": availability_leak(ds, emb, log)}
    df = protocol_comparison(ds, emb, log)
    out["protocol_comparison"] = df.to_dict(orient="records")
    out["runtime_secs"] = time.perf_counter() - t0
    (config.ARTIFACT_DIR / "experiments.json").write_text(json.dumps(out, indent=1, default=float))
    log(df.to_string(index=False))
    return out


if __name__ == "__main__":
    run()
