"""Item text embeddings (sentence-transformers) and a content-only recommender.

Item text (title, store, categories, features, description) is known the day an item is listed, so text
embeddings exist for cold items that no ID-based model has seen.
"""
from __future__ import annotations

import numpy as np
import torch

from . import config
from .data import Dataset, Fold
from .metrics import device


def item_text_embeddings(ds: Dataset, batch_size: int = 256) -> np.ndarray:
    """L2-normalised embeddings, shape [n_items + 1, dim]; row 0 (padding) is zero. Cached on disk."""
    path = config.ARTIFACT_DIR / "item_text_emb.npy"
    if path.exists():
        emb = np.load(path)
        if emb.shape[0] == ds.n_items + 1:
            return emb
    from sentence_transformers import SentenceTransformer

    config.ensure_dirs()
    model = SentenceTransformer(config.TEXT_MODEL, device=str(device()))
    texts = ds.items.sort_values("item_idx")["text"].tolist()
    vec = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True).astype(np.float32)
    emb = np.vstack([np.zeros((1, vec.shape[1]), dtype=np.float32), vec])
    np.save(path, emb)
    return emb


class TextKNN:
    """User profile = recency-weighted mean of history text embeddings; score = cosine to every item."""

    def __init__(self, emb: np.ndarray, decay: float = 0.8, last_n: int = 20):
        self.emb = torch.as_tensor(emb, device=device())
        self.decay, self.last_n = decay, last_n
        self.name = "Text similarity (MiniLM)"

    def fit(self, fold: Fold) -> "TextKNN":
        return self

    def score(self, histories, users, times=None) -> torch.Tensor:
        return self.profiles(histories) @ self.emb.T

    def profiles(self, histories) -> torch.Tensor:
        dev = self.emb.device
        prof = torch.zeros(len(histories), self.emb.shape[1], device=dev)
        for i, h in enumerate(histories):
            h = h[-self.last_n:]
            w = torch.as_tensor(self.decay ** np.arange(len(h) - 1, -1, -1), dtype=torch.float32, device=dev)
            prof[i] = (w[:, None] * self.emb[torch.as_tensor(h, device=dev)]).sum(0)
        return torch.nn.functional.normalize(prof, dim=1)


class NewArrivals(TextKNN):
    """Candidate source for cold items only: text similarity restricted to items with no training data."""

    def __init__(self, emb: np.ndarray, **kw):
        super().__init__(emb, **kw)
        self.name = "New arrivals (text, cold items only)"

    def fit(self, fold: Fold) -> "NewArrivals":
        cold = torch.as_tensor(~fold.item_seen, device=self.emb.device)
        cold[0] = False
        self.cold = cold
        return self

    def score(self, histories, users, times=None) -> torch.Tensor:
        return (self.profiles(histories) @ self.emb.T).masked_fill(~self.cold, -torch.inf)
