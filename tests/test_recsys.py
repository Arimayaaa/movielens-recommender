import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from recsys import metrics
from recsys.candidates import EASE, ItemKNN, Popularity, top_k
from recsys.diversity import mmr
from recsys.matrix import build, decayed, gram

DAY = 86_400


class FakeCon:
    """Minimal stand-in for the DuckDB connection: build() only needs history passed in."""


def toy_history():
    # 4 users, 5 movies; user 4 rates only after the cutoff
    rows = [(1, 10, 5, 1), (1, 20, 4, 2), (1, 30, 3, 3),
            (2, 10, 4, 1), (2, 20, 5, 5),
            (3, 20, 4, 2), (3, 30, 5, 4), (3, 40, 2, 6),
            (4, 50, 5, 100)]
    return pd.DataFrame(rows, columns=["u", "i", "y", "ts"]).assign(ts=lambda d: d["ts"] * DAY)


def test_build_uses_only_ratings_before_cutoff():
    hist = toy_history()
    cutoff = 10 * DAY
    inter = build(FakeCon(), cutoff, n_items=10, history=hist[hist["ts"] < cutoff])
    assert 4 not in inter.user_index and 50 not in inter.item_index
    assert inter.seen.sum() == 8


def test_history_cap_keeps_most_recent():
    hist = toy_history()
    inter = build(FakeCon(), 10 * DAY, n_items=10, cap=1, history=hist[hist["ts"] < 10 * DAY])
    row = inter.X[inter.user_index[3]].toarray().ravel()
    assert row.sum() == 1 and row[inter.item_index[40]] == 1  # movie 40 was rated last


def test_decay_halves_weight_per_half_life():
    hist = toy_history()
    cutoff = 10 * DAY
    inter = build(FakeCon(), cutoff, n_items=10, history=hist[hist["ts"] < cutoff])
    r = np.array([inter.user_index[2]])
    w = decayed(inter, r, half_life=5.0).toarray().ravel()
    # movie 20 rated at day 5 -> age 6 days; movie 10 at day 1 -> age 10 days
    assert w[inter.item_index[20]] == pytest.approx(0.5 ** (6 / 5))
    assert w[inter.item_index[10]] == pytest.approx(0.5 ** (10 / 5))


def test_gram_matches_dense_product():
    X = sp.random(50, 8, density=0.3, format="csr", random_state=0, dtype=np.float32)
    X.data[:] = 1
    np.testing.assert_allclose(gram(X, chunk=7), (X.T @ X).toarray(), rtol=1e-6)


def test_ease_matches_closed_form():
    hist = toy_history()
    inter = build(FakeCon(), 10 * DAY, n_items=10, history=hist[hist["ts"] < 10 * DAY])
    lam = 2.0
    m = EASE(lam).fit(inter)
    G = (inter.X.T @ inter.X).toarray().astype(float) + lam * np.eye(inter.X.shape[1])
    P = np.linalg.inv(G)
    B = -P / np.diag(P)
    np.fill_diagonal(B, 0)
    np.testing.assert_allclose(m.B, B, atol=1e-5)


def test_top_k_excludes_seen_and_sorts():
    scores = np.array([[0.9, 0.8, 0.1, 0.5]], np.float32)
    seen = sp.csr_matrix(np.array([[1, 0, 0, 0]], np.float32))
    idx, val = top_k(scores, seen, 2)
    assert idx.tolist() == [[1, 3]] and val[0, 0] >= val[0, 1]


def test_itemknn_has_no_self_similarity():
    hist = toy_history()
    inter = build(FakeCon(), 10 * DAY, n_items=10, history=hist[hist["ts"] < 10 * DAY])
    m = ItemKNN(k=2, shrink=0).fit(inter)
    assert np.all(m.S.diagonal() == 0)


def test_popularity_window():
    hist = toy_history()
    inter = build(FakeCon(), 10 * DAY, n_items=10, history=hist[hist["ts"] < 10 * DAY])
    p = Popularity(days=6).fit(inter)  # ratings from day 4 onward
    assert p.scores[inter.item_index[30]] == 1 and p.scores[inter.item_index[10]] == 0


def test_ranking_metrics():
    recs = [np.array([1, 2, 3, 4])]
    truth = [{2, 9}]
    assert metrics.recall_at_k(recs, truth, 2)[0] == pytest.approx(0.5)
    assert metrics.hit_rate_at_k(recs, truth, 1)[0] == 0
    expected = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
    assert metrics.ndcg_at_k(recs, truth, 2)[0] == pytest.approx(expected)
    assert metrics.ndcg_at_k([np.array([2, 9])], truth, 2)[0] == pytest.approx(1.0)


def test_diversity_and_coverage():
    genres = {1: frozenset({"A"}), 2: frozenset({"A"}), 3: frozenset({"B"})}
    assert metrics.intra_list_diversity([np.array([1, 2])], 2, genres) == 0
    assert metrics.intra_list_diversity([np.array([1, 3])], 2, genres) == 1
    assert metrics.catalog_coverage([np.array([1, 2]), np.array([2, 3])], 2, 10) == pytest.approx(0.3)


def test_mmr_lambda_one_keeps_order_and_low_lambda_diversifies():
    E = np.array([[1, 0], [1, 0], [0, 1]], float)  # items 0 and 1 identical
    cands = np.array([0, 1, 2])
    rel = np.array([1.0, 0.9, 0.5])
    assert mmr(cands, rel, E, 1.0, k=2).tolist() == [0, 1]
    assert mmr(cands, rel, E, 0.3, k=2).tolist() == [0, 2]
