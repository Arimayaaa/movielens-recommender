"""Maximal Marginal Relevance re-ranking (Carbonell & Goldstein, 1998)."""
from __future__ import annotations

import numpy as np


def mmr(candidates: np.ndarray, relevance: np.ndarray, embeddings: np.ndarray,
        lam: float, k: int = 10) -> np.ndarray:
    """Greedy pick: lam * relevance - (1 - lam) * max cosine similarity to items already picked.

    `candidates` are row indices into `embeddings` (unit-norm), best-first by relevance.
    Relevance is min-max scaled per list so lam weighs comparable quantities.
    """
    if lam >= 1.0 or len(candidates) <= 1:
        return candidates[:k]
    r = relevance.astype(float)
    span = r.max() - r.min()
    r = (r - r.min()) / span if span > 0 else np.zeros_like(r)
    E = embeddings[candidates]
    sim = E @ E.T
    picked = [0]
    max_sim = sim[0].copy()
    available = np.ones(len(candidates), bool)
    available[0] = False
    while len(picked) < min(k, len(candidates)):
        score = lam * r - (1 - lam) * max_sim
        score[~available] = -np.inf
        nxt = int(np.argmax(score))
        picked.append(nxt)
        available[nxt] = False
        max_sim = np.maximum(max_sim, sim[nxt])
    return candidates[picked]
