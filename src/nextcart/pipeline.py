"""End-to-end run.

1. Validation window (models see data before T_val):
   fit every retriever, evaluate it, build ranker training data from the retrievers' candidates,
   train the LightGBM LambdaRank model (early stopping on 20% of validation users).
2. Test window (models see data before T_test):
   re-fit every retriever with the same settings, apply the already-trained ranker, evaluate
   everything on users the ranker has never seen, with paired bootstrap confidence intervals.

    python -m nextcart.pipeline            # full run (~45 min on a 4 GB laptop GPU)
    python -m nextcart.pipeline --quick    # smoke test with few epochs
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from . import config
from .baselines import EASE, ItemKNN, Popularity
from .data import Fold, load_dataset, summary
from .metrics import evaluate
from .ranker import Features, MultiStageRanker, build_training_frame
from .sasrec import SASRec
from .text import NewArrivals, TextKNN, item_text_embeddings
from .two_tower import TwoTower

# candidates taken from each retriever; 0 = used only as a feature
RANKER_SOURCES = {"sas_text": 100, "sas": 50, "tt": 100, "pop30": 30, "itemknn": 30, "new": 30, "text": 0}
SERVING_KEYS = list(RANKER_SOURCES)


def model_specs(emb: np.ndarray, quick: bool = False) -> dict:
    ep = (lambda n: max(1, n // 5)) if quick else (lambda n: n)
    return {
        "pop_all": lambda: Popularity(None),
        "pop30": lambda: Popularity(30),
        "itemknn": lambda: ItemKNN(k=200, decay=0.7),
        "ease": lambda: EASE(lam=500),
        "text": lambda: TextKNN(emb),
        "new": lambda: NewArrivals(emb),
        "tt_id": lambda: TwoTower(emb, use_text=False, epochs=ep(6), verbose=False),
        "tt_text": lambda: TwoTower(emb, use_id=False, epochs=ep(6), verbose=False),
        "tt": lambda: TwoTower(emb, epochs=ep(6), verbose=False),
        "sas": lambda: SASRec(None, epochs=ep(14), verbose=False),
        "sas_text": lambda: SASRec(emb, epochs=ep(9), id_dropout=0.3, verbose=False),
    }


def fit_all(specs: dict, fold: Fold, log) -> tuple[dict, dict]:
    models, fit_secs = {}, {}
    for key, make in specs.items():
        t0 = time.perf_counter()
        m = make().fit(fold)
        fit_secs[key] = time.perf_counter() - t0
        models[key] = m
        log(f"  fit {key:9s} {fit_secs[key]:7.1f}s")
    return models, fit_secs


def eval_all(models: dict, fold: Fold, fit_secs: dict, log) -> tuple[list[dict], dict]:
    rows, ranks = [], {}
    for key, m in models.items():
        r = evaluate(m, fold)
        ranks[key] = r.pop("_ranks")
        r["key"], r["fit_secs"] = key, fit_secs.get(key, float("nan"))
        rows.append(r)
        log(f"  {fold.name} {m.name:40s} R@10={r['recall@10']:.4f} N@10={r['ndcg@10']:.4f} R@50={r['recall@50']:.4f}"
            f" cold R@50={r.get('cold_recall@50', float('nan')):.4f}")
    return rows, ranks


def _group_offsets(groups: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(groups)])


def train_ranker(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed: int, log):
    rng = np.random.default_rng(seed)
    off = _group_offsets(groups)
    n_g = len(groups)
    order = rng.permutation(n_g)
    hold = np.zeros(n_g, dtype=bool)
    hold[order[: n_g // 5]] = True
    pos = np.add.reduceat(y, off[:-1]) > 0  # groups without the target carry no ranking signal

    def take(mask):
        g = np.flatnonzero(mask)
        idx = np.concatenate([np.arange(off[i], off[i + 1]) for i in g])
        return X.iloc[idx], y[idx], groups[g]

    Xtr, ytr, gtr = take(~hold & pos)
    Xva, yva, gva = take(hold & pos)
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[10, 50], learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambdarank_truncation_level=60, verbose=-1, seed=seed)
    dtr = lgb.Dataset(Xtr, ytr, group=gtr)
    dva = lgb.Dataset(Xva, yva, group=gva, reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    log(f"  ranker: {len(gtr)} train groups, {len(gva)} early-stopping groups, best iteration {booster.best_iteration}")
    return booster, hold


def paired_bootstrap(a: np.ndarray, b: np.ndarray, k: int, n: int = 2000, seed: int = 0) -> dict:
    """Recall@k and NDCG@k difference (a - b) with a 95% percentile interval, resampling users."""
    rng = np.random.default_rng(seed)
    ha, hb = (a < k).astype(float), (b < k).astype(float)
    na = np.where(a < k, 1 / np.log2(a + 2), 0.0)
    nb = np.where(b < k, 1 / np.log2(b + 2), 0.0)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    dr = (ha[idx] - hb[idx]).mean(1)
    dn = (na[idx] - nb[idx]).mean(1)
    rel = lambda d, base: 100 * d / base
    return {
        f"recall@{k}_diff": float((ha - hb).mean()), f"recall@{k}_ci": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
        f"ndcg@{k}_diff": float((na - nb).mean()), f"ndcg@{k}_ci": [float(np.percentile(dn, 2.5)), float(np.percentile(dn, 97.5))],
        f"recall@{k}_rel_pct": float(rel((ha - hb).mean(), hb.mean())),
        f"ndcg@{k}_rel_pct": float(rel((na - nb).mean(), nb.mean())),
    }


def run(quick: bool = False) -> dict:
    t_start = time.perf_counter()
    config.ensure_dirs()
    log = lambda s: print(s, flush=True)
    ds = load_dataset()
    emb = item_text_embeddings(ds)
    specs = model_specs(emb, quick)
    out: dict = {"config": {"quick": quick, "ranker_sources": RANKER_SOURCES}, "data": summary(ds)}
    log(json.dumps(out["data"], indent=1))

    # ---------------------------------------------------------------- validation window
    log("[val] fitting retrievers on data before T_val")
    val = ds.fold("val")
    if quick:
        val = val.subset(np.arange(min(3000, len(val.users))))
    m_val, fit_val = fit_all(specs, val, log)
    val_rows, _ = eval_all(m_val, val, fit_val, log)

    log("[val] building ranker training data")
    feats_val = Features(val, ds.items, emb)
    msr_val = MultiStageRanker({k: m_val[k] for k in RANKER_SOURCES}, RANKER_SOURCES, feats_val)
    X, y, groups, users, hit = build_training_frame(msr_val, val)
    log(f"  candidates per user: {groups.mean():.0f}, candidate recall: {hit.mean():.4f}")
    booster, hold = train_ranker(X, y, groups, config.SEED, log)
    msr_val.booster = booster
    val_hold = val.subset(np.flatnonzero(hold))
    hold_rows = []
    for key in ("pop30", "sas", "sas_text", "tt"):
        r = evaluate(m_val[key], val_hold)
        r.pop("_ranks")
        hold_rows.append(r)
    r = evaluate(msr_val, val_hold)
    r.pop("_ranks")
    hold_rows.append(r)
    for r in hold_rows:
        log(f"  val-holdout {r['model']:40s} R@10={r['recall@10']:.4f} N@10={r['ndcg@10']:.4f} R@50={r['recall@50']:.4f}")
    gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name()).sort_values(ascending=False)
    out["val"] = {"retrievers": val_rows, "holdout": hold_rows, "candidate_recall": float(hit.mean()),
                  "candidates_per_user": float(groups.mean())}
    out["ranker"] = {"best_iteration": booster.best_iteration, "n_features": len(gain),
                     "feature_importance_gain": (gain / gain.sum()).round(5).to_dict()}
    out["training_curves_val"] = {k: m.history for k, m in m_val.items() if hasattr(m, "history")}
    booster.save_model(str(config.ARTIFACT_DIR / "ranker.txt"))
    del m_val, msr_val, feats_val, X
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- test window
    log("[test] re-fitting retrievers on data before T_test")
    test = ds.fold("test")
    if quick:
        test = test.subset(np.arange(min(3000, len(test.users))))
    m_test, fit_test = fit_all(specs, test, log)
    test_rows, test_ranks = eval_all(m_test, test, fit_test, log)
    feats_test = Features(test, ds.items, emb)
    msr = MultiStageRanker({k: m_test[k] for k in RANKER_SOURCES}, RANKER_SOURCES, feats_test, booster,
                           name="Multi-stage: retrievers + LightGBM ranker")
    msr_div = MultiStageRanker(msr.retrievers, RANKER_SOURCES, feats_test, booster, max_per_store=2,
                               name="Multi-stage + diversity re-rank (max 2 per store)")
    for key, m in (("ranker", msr), ("ranker_div", msr_div)):
        r = evaluate(m, test)
        test_ranks[key] = r.pop("_ranks")
        r["key"] = key
        test_rows.append(r)
        log(f"  test {m.name:40s} R@10={r['recall@10']:.4f} N@10={r['ndcg@10']:.4f} R@50={r['recall@50']:.4f}"
            f" cold R@50={r.get('cold_recall@50', float('nan')):.4f} cov@10={r['coverage@10']:.3f}")

    Xt, yt, gt, _, hit_t = build_training_frame(msr, test)
    out["test"] = {"models": test_rows, "candidate_recall": float(hit_t.mean())}
    best_single = max((r for r in test_rows if r["key"] not in ("ranker", "ranker_div")), key=lambda r: r["ndcg@10"])
    out["bootstrap"] = {
        "baseline": best_single["key"],
        "ranker_vs_best_single": {**paired_bootstrap(test_ranks["ranker"], test_ranks[best_single["key"]], 10),
                                  **paired_bootstrap(test_ranks["ranker"], test_ranks[best_single["key"]], 50)},
        "sas_text_vs_sas": {**paired_bootstrap(test_ranks["sas_text"], test_ranks["sas"], 10),
                            **paired_bootstrap(test_ranks["sas_text"], test_ranks["sas"], 50)},
        "ranker_vs_pop30": paired_bootstrap(test_ranks["ranker"], test_ranks["pop30"], 10),
    }
    log(json.dumps(out["bootstrap"], indent=1))

    ranks_df = pd.DataFrame({"user_idx": test.users, "target": test.targets, "target_ts": test.target_ts,
                             "cold": test.cold_target, "delay_days": test.delay_days,
                             "history_len": [len(h) for h in test.histories]})
    for k, v in test_ranks.items():
        ranks_df[f"rank_{k}"] = v
    ranks_df.to_parquet(config.ARTIFACT_DIR / "test_ranks.parquet", index=False)

    if not quick:
        torch.save({"retrievers": {k: m_test[k] for k in SERVING_KEYS}, "features": feats_test,
                    "sources": RANKER_SOURCES, "cutoff": test.cutoff}, config.ARTIFACT_DIR / "serving.pt")
    out["runtime_secs"] = time.perf_counter() - t_start
    name = "results_quick.json" if quick else "results.json"
    (config.ARTIFACT_DIR / name).write_text(json.dumps(out, indent=1, default=float))
    log(f"done in {out['runtime_secs'] / 60:.1f} min")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    run(p.parse_args().quick)
