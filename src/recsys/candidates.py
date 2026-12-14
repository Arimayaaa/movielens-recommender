"""Stage-one candidate generators. Each scores every vocabulary item for a batch of users."""
from __future__ import annotations

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from .matrix import Interactions, gram

DAY = 86_400


class Popularity:
    """Most-rated items in the last `days` before the cutoff (days=None: all time)."""

    name = "popularity"

    def __init__(self, days: int | None = 90):
        self.days = days

    def fit(self, inter: Interactions) -> "Popularity":
        h = inter.history
        if self.days is not None:
            h = h[h["ts"] >= inter.cutoff - self.days * DAY]
        counts = h["i"].value_counts()
        self.scores = np.array([counts.get(m, 0) for m in inter.items], np.float32)
        return self

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        return np.broadcast_to(self.scores, (X.shape[0], len(self.scores))).copy()


class ItemKNN:
    """Item-based CF: cosine similarity on co-occurrence, top-`k` neighbours per item."""

    name = "itemknn"

    def __init__(self, k: int = 200, shrink: float = 10.0):
        self.k, self.shrink = k, shrink

    def fit(self, inter: Interactions, G: np.ndarray | None = None) -> "ItemKNN":
        G = gram(inter.X) if G is None else G
        norms = np.sqrt(np.diag(G)).astype(np.float32)
        S = G / (np.outer(norms, norms) + self.shrink)
        np.fill_diagonal(S, 0.0)
        idx = np.argpartition(-S, self.k, axis=1)[:, : self.k]
        rows = np.repeat(np.arange(S.shape[0]), self.k)
        vals = np.take_along_axis(S, idx, axis=1).ravel()
        self.S = sp.csr_matrix((vals, (rows, idx.ravel())), shape=S.shape)
        return self

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        return np.asarray((X @ self.S).todense(), dtype=np.float32)


class EASE:
    """Embarrassingly Shallow Autoencoder (Steck, 2019): closed-form item-item weights."""

    name = "ease"

    def __init__(self, lam: float = 500.0):
        self.lam = lam

    def fit(self, inter: Interactions, G: np.ndarray | None = None) -> "EASE":
        G = (gram(inter.X) if G is None else G).copy()
        G[np.diag_indices_from(G)] += self.lam
        c, _ = sl.lapack.spotrf(G, lower=1, overwrite_a=1)
        P, info = sl.lapack.spotri(c, lower=1, overwrite_c=1)
        if info != 0:
            raise RuntimeError(f"spotri failed: {info}")
        P = np.tril(P) + np.tril(P, -1).T
        B = P / (-np.diag(P))
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)
        return self

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        return np.asarray(X @ self.B, dtype=np.float32)


class PureSVD:
    """Matrix factorisation by truncated SVD of the interaction matrix (Cremonesi et al., 2010)."""

    name = "puresvd"

    def __init__(self, factors: int = 128, seed: int = 42):
        self.factors, self.seed = factors, seed

    def fit(self, inter: Interactions) -> "PureSVD":
        rng = np.random.default_rng(self.seed)
        v0 = rng.random(min(inter.X.shape)).astype(np.float32)
        _, s, vt = svds(inter.X.astype(np.float32), k=self.factors, v0=v0)
        self.V = vt.T.astype(np.float32)            # items x factors
        self.singular = s.astype(np.float32)
        return self

    def score(self, X: sp.csr_matrix) -> np.ndarray:
        return np.asarray((X @ self.V) @ self.V.T, dtype=np.float32)

    def item_embeddings(self) -> np.ndarray:
        E = self.V * np.sqrt(self.singular)
        return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def top_k(scores: np.ndarray, seen: sp.csr_matrix, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k unseen items per row, best first. Returns (indices, scores)."""
    s = scores.copy()
    r, c = seen.nonzero()
    s[r, c] = -np.inf
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    part = np.take_along_axis(s, idx, axis=1)
    order = np.argsort(-part, axis=1, kind="stable")
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(part, order, axis=1)
