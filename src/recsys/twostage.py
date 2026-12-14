"""Stage one (candidate generation) and stage two (LightGBM LambdaRank re-ranking)."""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import features as F
from .candidates import EASE, ItemKNN, Popularity, PureSVD
from .matrix import Interactions, build, decayed, gram

DEPTH = {"ease": 100, "itemknn": 100, "puresvd": 100, "popularity": 50}
MODELS = ["popularity", "itemknn", "puresvd", "ease"]
SEED = 42
RANKER_PARAMS = dict(objective="lambdarank", n_estimators=2000, learning_rate=0.03,
                     num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
                     colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)


@dataclass
class StageOne:
    inter: Interactions
    models: dict
    params: dict = field(default_factory=dict)


DEFAULT_CONFIG = {
    "popularity": {"days": 90, "half_life": None},
    "itemknn": {"k": 200, "half_life": None},
    "puresvd": {"factors": 128, "half_life": None},
    "ease": {"lam": 500.0, "half_life": None},
}


def make_model(name: str, cfg: dict):
    p = {k: v for k, v in cfg.items() if k != "half_life"}
    return {"popularity": Popularity, "itemknn": ItemKNN, "puresvd": PureSVD, "ease": EASE}[name](**p)


def fit_stage_one(con, cutoff: int, config: dict = DEFAULT_CONFIG,
                  history: pd.DataFrame | None = None) -> StageOne:
    inter = build(con, cutoff, history=history)
    G = gram(inter.X)
    models = {}
    for name in MODELS:
        m = make_model(name, config[name])
        models[name] = m.fit(inter, G) if name in ("itemknn", "ease") else m.fit(inter)
    del G
    return StageOne(inter, models, config)


def _masked(scores: np.ndarray, seen: sp.csr_matrix) -> np.ndarray:
    r, c = seen.nonzero()
    scores[r, c] = -np.inf
    return scores


def score_users(stage: StageOne, users: np.ndarray, batch: int = 1000,
                with_candidates: bool = True) -> tuple[dict, pd.DataFrame | None]:
    """Top-100 lists per model, plus the union of candidates with every model's score and rank."""
    inter = stage.inter
    rows = np.array([inter.user_index[int(u)] for u in users])
    tops = {m: [] for m in MODELS}
    frames = []
    for start in range(0, len(rows), batch):
        r = rows[start:start + batch]
        seen = inter.seen[r]
        union = np.zeros((len(r), len(inter.items)), bool)
        scored, ranks = {}, {}
        for name in MODELS:
            Xb = decayed(inter, r, stage.params[name].get("half_life"))
            s = _masked(stage.models[name].score(Xb), seen)
            order = np.argsort(-s, axis=1, kind="stable")
            tops[name].extend(inter.items[order[:, :100]])
            union[np.arange(len(r))[:, None], order[:, :DEPTH[name]]] = True
            if with_candidates:
                rk = np.empty_like(order)
                np.put_along_axis(rk, order, np.arange(order.shape[1])[None, :], axis=1)
                scored[name], ranks[name] = s, rk
        if with_candidates:
            sr, sc = seen.nonzero()
            union[sr, sc] = False
            ri, ci = np.nonzero(union)
            f = pd.DataFrame({"u": users[start:start + batch][ri], "i": inter.items[ci]})
            for name in MODELS:
                if name != "popularity":
                    f[f"{name}_score"] = scored[name][ri, ci]
                f[f"{name}_rank"] = ranks[name][ri, ci].astype(np.int32)
            frames.append(f)
    cands = pd.concat(frames, ignore_index=True) if with_candidates else None
    return {m: np.array(v) for m, v in tops.items()}, cands


def featurise(con, cutoff: int, cands: pd.DataFrame, genres: pd.DataFrame) -> pd.DataFrame:
    items = F.item_table(con, cutoff)
    users, profile = F.user_table(con, cutoff, cands["u"].unique(), genres, items)
    return F.pair_features(cands, genres, items, users, profile)


def label(cands: pd.DataFrame, truth: dict[int, set]) -> np.ndarray:
    return np.array([i in truth.get(u, ()) for u, i in zip(cands["u"], cands["i"])], np.int8)


def fit_ranker(frame: pd.DataFrame, y: np.ndarray, valid_users: set) -> lgb.LGBMRanker:
    frame = frame.assign(_y=y).sort_values(["u", "i"])
    has_pos = frame.groupby("u")["_y"].transform("max") > 0
    frame = frame[has_pos]
    is_valid = frame["u"].isin(valid_users)
    tr, va = frame[~is_valid], frame[is_valid]
    ranker = lgb.LGBMRanker(**RANKER_PARAMS)
    ranker.fit(tr[F.RANKER_FEATURES], tr["_y"], group=tr.groupby("u", sort=True).size().to_numpy(),
               eval_X=(va[F.RANKER_FEATURES],), eval_y=(va["_y"],),
               eval_group=[va.groupby("u", sort=True).size().to_numpy()], eval_at=[10],
               callbacks=[lgb.early_stopping(100, verbose=False)])
    return ranker


def rerank(ranker: lgb.LGBMRanker, frame: pd.DataFrame, k: int = 100) -> dict[int, tuple]:
    """Ranker top-k per user: {user: (movie ids, ranker scores)}."""
    s = ranker.predict(frame[F.RANKER_FEATURES])
    f = frame[["u", "i"]].assign(s=s).sort_values(["u", "s"], ascending=[True, False])
    f = f[f.groupby("u").cumcount() < k]
    return {u: (g["i"].to_numpy(), g["s"].to_numpy()) for u, g in f.groupby("u", sort=False)}
