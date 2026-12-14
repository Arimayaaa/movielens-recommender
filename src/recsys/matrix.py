"""User-item interaction matrices built strictly from data before a cutoff."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

N_ITEMS = 15_000   # most-rated movies before the cutoff (~99% of all ratings)
HISTORY_CAP = 300  # each user's most recent ratings used to fit item-item models


@dataclass
class Interactions:
    cutoff: int
    items: np.ndarray            # movie id per column
    item_index: dict[int, int]   # movie id -> column
    users: np.ndarray            # user id per row
    user_index: dict[int, int]   # user id -> row
    X: sp.csr_matrix             # binary, capped history (model input)
    age: sp.csr_matrix           # same pattern as X: days between rating and cutoff (+1)
    seen: sp.csr_matrix          # binary, full history (exclusion mask)
    history: pd.DataFrame        # all ratings before the cutoff (u, i, y, ts)


def load_history(con, cutoff: int) -> pd.DataFrame:
    return con.execute(f"SELECT u, i, y, ts FROM ratings WHERE ts < {cutoff}").df()


def build(con, cutoff: int, n_items: int = N_ITEMS, cap: int = HISTORY_CAP,
          history: pd.DataFrame | None = None) -> Interactions:
    hist = load_history(con, cutoff) if history is None else history
    counts = hist["i"].value_counts()
    items = np.sort(counts.index[:n_items].to_numpy())
    item_index = {int(m): k for k, m in enumerate(items)}
    users = np.sort(hist["u"].unique())
    user_index = {int(u): k for k, u in enumerate(users)}

    in_vocab = hist[np.isin(hist["i"].to_numpy(), items)]
    rows = np.searchsorted(users, in_vocab["u"].to_numpy())
    cols = np.searchsorted(items, in_vocab["i"].to_numpy())
    shape = (len(users), len(items))
    seen = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=shape)

    # rank each user's ratings from newest to oldest and keep the newest `cap`
    order = np.lexsort((-in_vocab["ts"].to_numpy(), rows))
    r_sorted = rows[order]
    first = np.searchsorted(r_sorted, r_sorted, side="left")
    keep = order[(np.arange(len(order)) - first) < cap]
    X = sp.csr_matrix((np.ones(len(keep), np.float32), (rows[keep], cols[keep])), shape=shape)
    days = (cutoff - in_vocab["ts"].to_numpy()[keep]) / 86_400 + 1.0
    age = sp.csr_matrix((days.astype(np.float32), (rows[keep], cols[keep])), shape=shape)
    return Interactions(cutoff, items, item_index, users, user_index, X, age, seen, hist)


def decayed(inter: Interactions, rows: np.ndarray, half_life: float | None) -> sp.csr_matrix:
    """User input rows with each rating weighted 0.5 ** (age / half_life)."""
    if half_life is None:
        return inter.X[rows]
    A = inter.age[rows].copy()
    A.data = np.power(0.5, A.data / half_life).astype(np.float32)
    return A


def gram(X: sp.csr_matrix, chunk: int = 20_000) -> np.ndarray:
    """Dense item-item co-occurrence counts X^T X, accumulated over user chunks."""
    n = X.shape[1]
    G = np.zeros((n, n), np.float32)
    Xc = X.tocsr()
    for start in range(0, X.shape[0], chunk):
        part = Xc[start:start + chunk]
        G += (part.T @ part).toarray()
    return G
