"""Sequence helpers shared by the neural models."""
from __future__ import annotations

import numpy as np
import pandas as pd


def user_sequences(train: pd.DataFrame) -> list[np.ndarray]:
    """Chronological item sequences per user (``train`` is already sorted by user, ts)."""
    return [g for g in train.groupby("user_idx", sort=False)["item_idx"].apply(np.asarray) if len(g) >= 2]


def pad_left(seqs: list[np.ndarray], max_len: int) -> np.ndarray:
    out = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-max_len:]
        if len(s):
            out[i, max_len - len(s):] = s
    return out


def prefix_examples(seqs: list[np.ndarray], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Every (history prefix -> next item) pair: H [N, max_len] left-padded, y [N]."""
    hs, ys = [], []
    for s in seqs:
        padded = np.concatenate([np.zeros(max_len, dtype=np.int64), s])
        for t in range(1, len(s)):
            hs.append(padded[t: t + max_len])
            ys.append(s[t])
    return np.stack(hs), np.asarray(ys, dtype=np.int64)


def sasrec_windows(seqs: list[np.ndarray], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Input/target windows for causal training. Long sequences are cut into several windows."""
    xs, ys = [], []
    for s in seqs:
        end = len(s)
        while end > 1:
            start = max(0, end - max_len - 1)
            w = s[start:end]
            xs.append(w[:-1])
            ys.append(w[1:])
            end = start + 1 if start > 0 else 0
    return pad_left(xs, max_len), pad_left(ys, max_len)
