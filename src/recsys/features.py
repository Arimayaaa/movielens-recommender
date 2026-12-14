"""Ranker features. Every table is computed from ratings strictly before the cutoff."""
from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86_400
GENRES = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
          "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX", "Musical", "Mystery", "Romance",
          "Sci-Fi", "Thriller", "War", "Western"]


def movie_genres(con) -> pd.DataFrame:
    """One row per movie, one 0/1 column per genre, plus release year."""
    m = con.execute("SELECT i, genres, year FROM movies").df()
    for g in GENRES:
        m[g] = m["genres"].str.split("|").apply(lambda xs, g=g: float(g in xs))
    return m.drop(columns="genres").set_index("i")


def item_table(con, cutoff: int) -> pd.DataFrame:
    return con.execute(f"""
        SELECT i,
               ln(1 + count(*))                                              AS item_log_pop,
               ln(1 + count(*) FILTER (WHERE ts >= {cutoff - 30 * DAY}))     AS item_log_pop_30d,
               ln(1 + count(*) FILTER (WHERE ts >= {cutoff - 90 * DAY}))     AS item_log_pop_90d,
               ln(1 + count(*) FILTER (WHERE ts >= {cutoff - 365 * DAY}))    AS item_log_pop_365d,
               avg(y)                                                        AS item_mean_rating,
               avg((y >= 4)::INT)                                            AS item_like_rate,
               ({cutoff} - min(ts)) / {DAY}                                  AS item_age_days
        FROM ratings WHERE ts < {cutoff} GROUP BY i
    """).df().set_index("i")


def user_table(con, cutoff: int, users: np.ndarray, genres: pd.DataFrame,
               items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """User activity features and a per-user genre-share profile."""
    con.register("eval_users", pd.DataFrame({"u": users}))
    hist = con.execute(f"""
        SELECT r.u, r.i, r.y, r.ts FROM ratings r JOIN eval_users e USING (u)
        WHERE r.ts < {cutoff}
    """).df()
    con.unregister("eval_users")
    hist = hist.join(genres, on="i").join(items[["item_log_pop"]], on="i")
    g = hist.groupby("u")
    ut = pd.DataFrame({
        "user_log_n": np.log1p(g.size()),
        "user_days_since_last": (cutoff - g["ts"].max()) / DAY,
        "user_days_active": (g["ts"].max() - g["ts"].min()) / DAY,
        "user_log_n_90d": np.log1p(hist[hist["ts"] >= cutoff - 90 * DAY].groupby("u").size()),
        "user_mean_rating": g["y"].mean(),
        "user_mean_year": g["year"].mean(),
        "user_mean_item_pop": g["item_log_pop"].mean(),
    }).fillna({"user_log_n_90d": 0.0})
    likes = hist[hist["y"] >= 4]
    profile = likes.groupby("u")[GENRES].mean().reindex(ut.index).fillna(0.0)
    return ut, profile


def pair_features(cand: pd.DataFrame, genres: pd.DataFrame, items: pd.DataFrame,
                  users: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Join item and user features onto (u, i) candidates and add user-item interactions."""
    out = cand.join(items, on="i").join(users, on="u").join(genres[["year"]], on="i")
    G = genres.reindex(out["i"])[GENRES].to_numpy()
    P = profile.reindex(out["u"]).to_numpy()
    n_genres = G.sum(axis=1)
    affinity = (G * P).sum(axis=1)
    out["genre_affinity_mean"] = np.where(n_genres > 0, affinity / np.maximum(n_genres, 1), 0.0)
    out["genre_affinity_max"] = np.where(n_genres > 0, (G * P).max(axis=1), 0.0)
    out["year_gap"] = (out["year"] - out["user_mean_year"]).abs()
    out["pop_gap"] = out["item_log_pop"] - out["user_mean_item_pop"]
    out["item_trend"] = out["item_log_pop_30d"] - (out["item_log_pop_365d"] - np.log(12.0))
    return out


RANKER_FEATURES = [
    "ease_score", "ease_rank", "itemknn_score", "itemknn_rank", "puresvd_score", "puresvd_rank",
    "popularity_rank",
    "item_log_pop", "item_log_pop_30d", "item_log_pop_90d", "item_log_pop_365d",
    "item_mean_rating", "item_like_rate", "item_age_days", "year", "item_trend",
    "user_log_n", "user_days_since_last", "user_days_active", "user_log_n_90d",
    "user_mean_rating", "user_mean_year",
    "genre_affinity_mean", "genre_affinity_max", "year_gap", "pop_gap",
]
