"""Load Amazon Reviews 2023 (one category), encode ids, build item text and a global temporal split.

Evaluation protocol (leakage-free):
    * Two time cut-offs, T_val < T_test, at quantiles of all timestamps.
    * Fold "val":  models see interactions before T_val; target = each user's first interaction in [T_val, T_test).
    * Fold "test": models see interactions before T_test; target = each user's first interaction after T_test.
    * Only users with at least one earlier interaction are scored (new users get popularity in production).
    * Items whose first interaction is after the cut-off are "cold": no ID model has seen them.
    * Catalogue availability: at prediction time t (the target's timestamp) only items that already
      existed (first interaction <= t) can be recommended. Without this, models could "recommend"
      products that were launched months after the prediction.
    * The model is frozen at the cut-off and serves until the target time, so metrics by
      ``delay_days`` show how fast a model goes stale between retrains.
    * Item metadata fields that are aggregated over all time (average_rating, rating_number) are NOT used,
      because they include future reviews.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

PAD = 0  # item index 0 is padding; real items are 1..n_items


# --------------------------------------------------------------------------------------------- loading
def _clean(x) -> str:
    if x is None:
        return ""
    if isinstance(x, list):
        return " ".join(str(v) for v in x if v)
    return str(x)


def _price(x) -> float:
    try:
        return float(str(x).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return np.nan


def item_text(rec: dict, max_words: int = 80) -> str:
    """Short text for the item tower / cold start: title, store, categories, features, description."""
    parts = [
        _clean(rec.get("title")),
        "by " + _clean(rec.get("store")) if rec.get("store") else "",
        _clean(rec.get("categories")),
        _clean((rec.get("features") or [])[:3]),
        _clean((rec.get("description") or [])[:1]),
    ]
    words = " ".join(p for p in parts if p).split()
    return " ".join(words[:max_words])


def load_meta(asins: set[str]) -> pd.DataFrame:
    rows = []
    with gzip.open(config.META_FILE, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            a = rec.get("parent_asin")
            if a not in asins:
                continue
            cats = rec.get("categories") or []
            details = rec.get("details") or {}
            rows.append(
                {
                    "parent_asin": a,
                    "title": _clean(rec.get("title")),
                    "store": _clean(rec.get("store")),
                    "main_category": _clean(rec.get("main_category")),
                    "category_l2": cats[1] if len(cats) > 1 else (cats[0] if cats else ""),
                    "price": _price(rec.get("price")),
                    "text": item_text(rec),
                    "release_date": details.get("Release date"),
                    "first_available": details.get("Date First Available"),
                }
            )
    meta = pd.DataFrame(rows)
    # Listing date: known the day the product page goes live, independent of any review.
    rel = pd.to_datetime(meta.pop("release_date"), errors="coerce", format="mixed")
    avail = pd.to_datetime(meta.pop("first_available"), errors="coerce", format="mixed")
    listed = pd.concat([rel, avail], axis=1).min(axis=1)
    meta["listed_ts"] = (listed - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)
    return meta


def build_processed() -> None:
    """Raw files -> data/processed/{interactions,items}.parquet."""
    config.ensure_dirs()
    df = pd.read_csv(config.RATINGS_FILE)
    df = df.drop_duplicates(["user_id", "parent_asin"], keep="first")
    meta = load_meta(set(df["parent_asin"].unique()))

    # Item index ordered by first appearance, so "newer" items have larger ids (handy for debugging only).
    first_seen = df.groupby("parent_asin")["timestamp"].min().sort_values()
    items = pd.DataFrame({"parent_asin": first_seen.index, "first_ts": first_seen.values})
    items["item_idx"] = np.arange(1, len(items) + 1)
    items = items.merge(meta, on="parent_asin", how="left")
    for c in ("title", "store", "main_category", "category_l2", "text"):
        items[c] = items[c].fillna("")
    items.loc[items["text"] == "", "text"] = items["title"]
    # Availability for recommendation: listing date if known, but never later than the first review
    # (some products have reviews from before their listed date, e.g. re-listed pages).
    items["avail_ts"] = np.fmin(items["listed_ts"].to_numpy(dtype=float),
                                items["first_ts"].to_numpy(dtype=float)).astype(np.int64)

    users = pd.DataFrame({"user_id": df["user_id"].unique()})
    users["user_idx"] = np.arange(len(users))

    inter = (
        df.merge(items[["parent_asin", "item_idx"]], on="parent_asin")
        .merge(users, on="user_id")[["user_idx", "item_idx", "rating", "timestamp"]]
        .rename(columns={"timestamp": "ts"})
        .sort_values(["user_idx", "ts", "item_idx"], kind="stable")
        .reset_index(drop=True)
    )
    inter.to_parquet(config.PROCESSED_DIR / "interactions.parquet", index=False)
    items.to_parquet(config.PROCESSED_DIR / "items.parquet", index=False)
    users.to_parquet(config.PROCESSED_DIR / "users.parquet", index=False)


# --------------------------------------------------------------------------------------------- split
@dataclass
class Fold:
    """Everything a model may see (train) and what it is scored on (users, histories, targets)."""

    name: str
    cutoff: int
    train: pd.DataFrame                    # interactions with ts < cutoff
    users: np.ndarray                      # evaluated users
    histories: list[np.ndarray]            # chronological item ids before cutoff, per evaluated user
    targets: np.ndarray                    # first item after cutoff, per evaluated user
    target_ts: np.ndarray
    n_items: int
    item_seen: np.ndarray = field(repr=False, default=None)      # bool[n_items+1], item has a train interaction
    item_avail_ts: np.ndarray = field(repr=False, default=None)  # int64[n_items+1], when the item could first be recommended

    @property
    def cold_target(self) -> np.ndarray:
        return ~self.item_seen[self.targets]

    @property
    def delay_days(self) -> np.ndarray:
        """Days between the end of training data and the moment of the prediction (model staleness)."""
        return (self.target_ts - self.cutoff) / 86_400_000

    def subset(self, idx: np.ndarray) -> "Fold":
        return Fold(self.name, self.cutoff, self.train, self.users[idx], [self.histories[i] for i in idx],
                    self.targets[idx], self.target_ts[idx], self.n_items, self.item_seen, self.item_avail_ts)


@dataclass
class Dataset:
    inter: pd.DataFrame
    items: pd.DataFrame
    t_val: int
    t_test: int

    @property
    def n_items(self) -> int:
        return int(self.items["item_idx"].max())

    @property
    def n_users(self) -> int:
        return int(self.inter["user_idx"].max()) + 1

    def fold(self, name: str) -> Fold:
        if name == "val":
            cutoff, end = self.t_val, self.t_test
        elif name == "test":
            cutoff, end = self.t_test, np.iinfo(np.int64).max
        else:
            raise ValueError(name)
        first = np.full(self.n_items + 1, np.iinfo(np.int64).max, dtype=np.int64)
        first[self.items["item_idx"].to_numpy()] = self.items["avail_ts"].to_numpy()
        return make_fold(self.inter, name, cutoff, end, self.n_items, first)


def make_fold(inter: pd.DataFrame, name: str, cutoff: int, end: int, n_items: int,
              item_avail_ts: np.ndarray | None = None) -> Fold:
    train = inter[inter["ts"] < cutoff]
    window = inter[(inter["ts"] >= cutoff) & (inter["ts"] < end)]
    first = window.sort_values(["user_idx", "ts", "item_idx"]).drop_duplicates("user_idx", keep="first")
    hist = train.groupby("user_idx")["item_idx"].apply(np.asarray)
    first = first[first["user_idx"].isin(hist.index)]
    users = first["user_idx"].to_numpy()
    seen = np.zeros(n_items + 1, dtype=bool)
    seen[train["item_idx"].unique()] = True
    return Fold(
        name=name,
        cutoff=int(cutoff),
        train=train,
        users=users,
        histories=[hist[u] for u in users],
        targets=first["item_idx"].to_numpy(),
        target_ts=first["ts"].to_numpy(),
        n_items=n_items,
        item_seen=seen,
        item_avail_ts=item_avail_ts,
    )


def load_dataset() -> Dataset:
    p = config.PROCESSED_DIR
    if not (p / "interactions.parquet").exists():
        build_processed()
    inter = pd.read_parquet(p / "interactions.parquet")
    items = pd.read_parquet(p / "items.parquet").sort_values("item_idx").reset_index(drop=True)
    t_val, t_test = np.quantile(inter["ts"], [config.VAL_QUANTILE, config.TEST_QUANTILE]).astype(np.int64)
    return Dataset(inter, items, int(t_val), int(t_test))


def summary(ds: Dataset) -> dict:
    out = {
        "n_users": ds.n_users,
        "n_items": ds.n_items,
        "n_interactions": len(ds.inter),
        "t_val": pd.to_datetime(ds.t_val, unit="ms").strftime("%Y-%m-%d"),
        "t_test": pd.to_datetime(ds.t_test, unit="ms").strftime("%Y-%m-%d"),
        "items_with_text": int((ds.items["text"].str.len() > 0).sum()),
    }
    for name in ("val", "test"):
        f = ds.fold(name)
        out[name] = {
            "train_interactions": len(f.train),
            "eval_users": len(f.users),
            "cold_target_share": float(f.cold_target.mean()),
            # residual artifact: target became "available" at the very moment of the user's review
            "available_at_target_time_share": float((f.item_avail_ts[f.targets] == f.target_ts).mean()),
            "median_history_len": float(np.median([len(h) for h in f.histories])),
        }
    return out


if __name__ == "__main__":
    build_processed()
    print(json.dumps(summary(load_dataset()), indent=2))
