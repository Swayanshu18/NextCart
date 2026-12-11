import numpy as np
import pandas as pd
import pytest
import torch

from nextcart.baselines import EASE, ItemKNN
from nextcart.data import Fold, make_fold
from nextcart.metrics import mask_history, mask_unavailable, metrics_from_ranks, rank_targets
from nextcart.pipeline import paired_bootstrap
from nextcart.sasrec import SASRecNet
from nextcart.seq import pad_left, prefix_examples, sasrec_windows
from nextcart.text import NewArrivals

DAY = 86_400_000


def toy_inter():
    # user 0: items 1,2,3 before cut-off, item 4 after; user 1: items 2,3 before, 5 after (5 is cold)
    # user 2: only after the cut-off (no history -> not evaluated)
    rows = [(0, 1, 1), (0, 2, 2), (0, 3, 3), (0, 4, 11), (0, 1, 12),
            (1, 2, 1), (1, 3, 2), (1, 5, 12), (2, 3, 13)]
    df = pd.DataFrame(rows, columns=["user_idx", "item_idx", "day"])
    df["ts"] = df["day"] * DAY
    df["rating"] = 5.0
    return df.drop(columns="day").sort_values(["user_idx", "ts"]).reset_index(drop=True)


class FixedScores:
    name = "fixed"

    def __init__(self, s):
        self.s = torch.as_tensor(s, dtype=torch.float32)

    def score(self, histories, users, times=None):
        return self.s.expand(len(histories), -1).clone()


def test_make_fold_is_temporal_and_marks_cold_items():
    f = make_fold(toy_inter(), "t", cutoff=10 * DAY, end=10**15, n_items=5)
    assert (f.train["ts"] < 10 * DAY).all()
    assert list(f.users) == [0, 1]                    # user 2 has no history before the cut-off
    assert list(f.targets) == [4, 5]                  # first interaction after the cut-off
    assert [list(h) for h in f.histories] == [[1, 2, 3], [2, 3]]
    assert list(f.cold_target) == [True, True]        # neither 4 nor 5 was seen before the cut-off


def test_metrics_from_ranks():
    m = metrics_from_ranks(np.array([0.0, 9.0, 10.0, 49.0, 100.0]), ks=(10, 50))
    assert m["recall@10"] == pytest.approx(0.4)
    assert m["recall@50"] == pytest.approx(0.8)
    assert m["ndcg@10"] == pytest.approx((1.0 + 1 / np.log2(11)) / 5)


def test_rank_targets_masks_history_and_counts_ties():
    f = make_fold(toy_inter(), "t", cutoff=10 * DAY, end=10**15, n_items=5)
    # items: pad, 1..5. History items get the highest scores but must be masked.
    model = FixedScores([0, 9, 9, 9, 5, 5])
    ranks, tops = rank_targets(model, f, topn=2)
    # user 0: history {1,2,3} masked, item 4 ties with item 5 -> rank 0.5
    assert ranks[0] == pytest.approx(0.5)
    # user 1: history {2,3} masked; item 1 (9) is above the target 5 (tie with 4) -> 1 + 0.5
    assert ranks[1] == pytest.approx(1.5)


def test_mask_unavailable_blocks_future_items():
    s = torch.zeros(2, 4)
    avail = np.array([0, 5, 10, 20])
    out = mask_unavailable(s, np.array([10, 30]), avail)
    assert torch.isinf(out[0, 3]) and not torch.isinf(out[0, 2])
    assert not torch.isinf(out[1]).any()


def test_mask_history():
    s = mask_history(torch.zeros(2, 5), [np.array([1, 2]), np.array([4])])
    assert torch.isinf(s[:, 0]).all() and torch.isinf(s[0, 1]) and torch.isinf(s[1, 4]) and not torch.isinf(s[1, 1])


def test_sequence_helpers():
    assert pad_left([np.array([1, 2, 3])], 5).tolist() == [[0, 0, 1, 2, 3]]
    H, y = prefix_examples([np.array([1, 2, 3])], 2)
    assert H.tolist() == [[0, 1], [1, 2]] and y.tolist() == [2, 3]


def test_sasrec_windows_cover_every_target_once():
    s = np.arange(1, 13)  # 12 items, window 5 -> several windows
    X, Y = sasrec_windows([s], 5)
    targets = Y[Y > 0]
    assert sorted(targets.tolist()) == list(range(2, 13))
    for x, y in zip(X, Y):  # each target is the next item after its input
        valid = y > 0
        assert (y[valid] == x[valid] + 1).all()


def test_sasrec_is_causal():
    torch.manual_seed(0)
    net = SASRecNet(n_items=20, text_emb=None, dim=16, n_layers=2, n_heads=2, dropout=0.0, max_len=6).eval()
    table = net.item_table()
    a = torch.tensor([[0, 0, 3, 4, 5, 6]])
    b = torch.tensor([[0, 0, 3, 4, 5, 9]])  # differs only in the last position
    with torch.no_grad():
        ha, hb = net(a, table), net(b, table)
    assert torch.allclose(ha[:, :5], hb[:, :5], atol=1e-5)  # earlier positions cannot see the future
    assert not torch.isnan(ha).any()


def _fold_from(inter, cutoff=10 * DAY, n_items=5):
    return make_fold(inter, "t", cutoff=cutoff, end=10**15, n_items=n_items)


def test_itemknn_prefers_co_occurring_items():
    rows = [(u, i, 1) for u in range(5) for i in (1, 2)] + [(5, 3, 1), (6, 4, 1), (0, 4, 11)]
    df = pd.DataFrame(rows, columns=["user_idx", "item_idx", "ts"]).assign(rating=5.0)
    df["ts"] *= DAY
    f = _fold_from(df.sort_values(["user_idx", "ts"]).reset_index(drop=True))
    m = ItemKNN(k=10).fit(f)
    s = m.score([np.array([1])], None).cpu().numpy()[0]
    assert s[2] > s[3] and s[2] > s[4]


def test_ease_runs_with_zero_diagonal():
    df = toy_inter()
    f = _fold_from(df)
    m = EASE(lam=1.0, max_items=10).fit(f)
    assert torch.allclose(torch.diag(m.B), torch.zeros(len(m.keep), device=m.B.device))
    assert m.score([np.array([1, 2])], None).shape == (1, 6)


def test_new_arrivals_only_scores_cold_items():
    emb = np.eye(6, dtype=np.float32)
    f = _fold_from(toy_inter())
    s = NewArrivals(emb).fit(f).score([np.array([1, 2])], None).cpu().numpy()[0]
    seen = f.item_seen
    assert np.isinf(s[seen]).all() and np.isfinite(s[1:][~seen[1:]]).all()


def test_paired_bootstrap_zero_for_identical_models():
    r = np.array([0.0, 5.0, 20.0, 100.0])
    out = paired_bootstrap(r, r, 10, n=200)
    assert out["recall@10_diff"] == 0 and out["recall@10_ci"] == [0.0, 0.0]


def test_diversity_rerank_caps_items_per_store():
    from nextcart.ranker import MultiStageRanker

    class F:
        store = np.array([0, 1, 1, 1, 2, 2])

    r = MultiStageRanker({}, {}, F(), max_per_store=2)
    cand = np.array([1, 2, 3, 4, 5])
    p = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    new = r._diversify(cand, p, top=4)
    top4 = cand[np.argsort(-new)][:4]
    stores = F.store[top4]
    assert (stores == 1).sum() <= 2 and 3 not in top4.tolist()
