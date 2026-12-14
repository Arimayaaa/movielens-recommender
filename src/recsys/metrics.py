"""Ranking and beyond-accuracy metrics. Recommendations are arrays of movie ids per user."""
from __future__ import annotations

import numpy as np


def recall_at_k(recs: list[np.ndarray], truth: list[set], k: int) -> np.ndarray:
    """Hits in the top k divided by min(k, |relevant|), per user."""
    return np.array([len(set(r[:k].tolist()) & t) / min(k, len(t)) for r, t in zip(recs, truth)])


def ndcg_at_k(recs: list[np.ndarray], truth: list[set], k: int) -> np.ndarray:
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    out = np.empty(len(recs))
    for n, (r, t) in enumerate(zip(recs, truth)):
        gains = np.array([m in t for m in r[:k]], float)
        ideal = discounts[: min(k, len(t))].sum()
        out[n] = (gains * discounts[: len(gains)]).sum() / ideal
    return out


def hit_rate_at_k(recs: list[np.ndarray], truth: list[set], k: int) -> np.ndarray:
    return np.array([float(bool(set(r[:k].tolist()) & t)) for r, t in zip(recs, truth)])


def catalog_coverage(recs: list[np.ndarray], k: int, catalog_size: int) -> float:
    """Share of the catalogue that appears in at least one top-k list."""
    return len(set(np.concatenate([r[:k] for r in recs]).tolist())) / catalog_size


def popularity_share(recs: list[np.ndarray], k: int, head: set) -> float:
    """Share of recommended slots filled by `head` items (e.g. the 1% most popular)."""
    flat = np.concatenate([r[:k] for r in recs])
    return float(np.isin(flat, list(head)).mean())


def intra_list_diversity(recs: list[np.ndarray], k: int, genres: dict[int, frozenset]) -> float:
    """Mean pairwise genre distance (1 - Jaccard) inside each top-k list."""
    vals = []
    for r in recs:
        g = [genres.get(int(m), frozenset()) for m in r[:k]]
        d, n = 0.0, 0
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                union = len(g[a] | g[b])
                d += 1.0 - (len(g[a] & g[b]) / union if union else 0.0)
                n += 1
        vals.append(d / n if n else 0.0)
    return float(np.mean(vals))


def summarise(recs, truth, catalog_size, head, genres, k_recall=20, k_ndcg=10) -> dict:
    return {
        "users": len(recs),
        f"recall@{k_recall}": float(recall_at_k(recs, truth, k_recall).mean()),
        f"ndcg@{k_ndcg}": float(ndcg_at_k(recs, truth, k_ndcg).mean()),
        f"hit@{k_ndcg}": float(hit_rate_at_k(recs, truth, k_ndcg).mean()),
        f"coverage@{k_ndcg}": catalog_coverage(recs, k_ndcg, catalog_size),
        f"head_share@{k_ndcg}": popularity_share(recs, k_ndcg, head),
        f"diversity@{k_ndcg}": intra_list_diversity(recs, k_ndcg, genres),
    }
