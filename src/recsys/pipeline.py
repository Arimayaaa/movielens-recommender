"""End-to-end run: EDA, tuning, two-stage training, test evaluation, figures.

    python -m recsys.pipeline                # full run (~12 minutes on a 12-core, 16 GB laptop)
    python -m recsys.pipeline --figures-only # redraw figures from saved reports
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, metrics  # noqa: E402
from . import features as F  # noqa: E402
from .candidates import Popularity  # noqa: E402
from .diversity import mmr  # noqa: E402
from .matrix import N_ITEMS, build, decayed, gram  # noqa: E402
from .twostage import (MODELS, SEED, StageOne, fit_ranker, fit_stage_one, featurise,  # noqa: E402
                       label, make_model, rerank, score_users, _masked)

REPORTS, FIGURES = data.REPORTS, data.FIGURES
TUNING_GRID = {
    "popularity": [{"days": d, "half_life": None} for d in (30, 90, 365, None)],
    "itemknn": [{"k": k, "half_life": h} for k in (100, 400) for h in (None, 365, 90, 30)],
    "puresvd": [{"factors": f, "half_life": h} for f in (64, 128, 256) for h in (None, 365, 90)],
    "ease": [{"lam": l, "half_life": h} for l in (200.0, 500.0, 2000.0) for h in (None, 365, 90)],
}
SEGMENTS = [(0, 0, "New (0)"), (1, 49, "1-49"), (50, 199, "50-199"),
            (200, 999, "200-999"), (1000, 10**9, "1000+")]
MMR_LAMBDAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
LABELS = {"popularity": "Popularity (30 days)", "itemknn": "ItemKNN", "puresvd": "PureSVD",
          "ease": "EASE", "ranker": "Two-stage ranker"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {"popularity": "#9c9c9c", "itemknn": "#f2a600", "puresvd": "#6a4ce2",
          "ease": "#00b894", "ranker": "#257de0"}


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


def _style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
        "axes.grid": True, "grid.color": GRID, "axes.titleweight": "bold", "axes.titlesize": 11,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "axes.axisbelow": True})


def window_truth(con, start: int, end: int) -> dict[int, set]:
    w = con.execute(f"SELECT u, i FROM ratings WHERE ts >= {start} AND ts < {end} "
                    f"AND y >= {data.POSITIVE}").df()
    return w.groupby("u")["i"].apply(set).to_dict()


def evaluate(lists: dict, users, truth, head, genres_sets) -> dict:
    tr = [truth[u] for u in users]
    return {m: metrics.summarise([lists[m][u] for u in users], tr, N_ITEMS, head, genres_sets)
            for m in lists}


# ------------------------------------------------------------------------- EDA
def eda(con) -> dict:
    q = lambda s: con.execute(s).df()
    o = q("SELECT count(*) n, count(DISTINCT u) users, count(DISTINCT i) items, avg(y) mean_rating, "
          "avg((y >= 4)::INT) positive_share, min(ts) first_ts, max(ts) last_ts FROM ratings").iloc[0]
    by_year = q("SELECT year(to_timestamp(ts)) AS yr, count(*) n, count(DISTINCT u) users "
                "FROM ratings GROUP BY 1 ORDER BY 1")
    by_month = q("SELECT strftime(to_timestamp(ts), '%Y-%m') AS month, count(*) n, count(DISTINCT u) users "
                 f"FROM ratings WHERE ts >= {data.epoch('2022-01-01')} GROUP BY 1 ORDER BY 1")
    item_n = q("SELECT count(*) n FROM ratings GROUP BY i ORDER BY n DESC")["n"].to_numpy()
    user_n = q("SELECT count(*) n FROM ratings GROUP BY u")["n"].to_numpy()
    cum = np.cumsum(item_n) / item_n.sum()
    stats = {
        "ratings": int(o["n"]), "users": int(o["users"]), "items": int(o["items"]),
        "mean_rating": float(o["mean_rating"]), "positive_share": float(o["positive_share"]),
        "first_day": str(pd.to_datetime(o["first_ts"], unit="s").date()),
        "last_day": str(pd.to_datetime(o["last_ts"], unit="s").date()),
        "top1pct_items_share": float(cum[int(len(item_n) * 0.01) - 1]),
        "top_15000_items_share": float(cum[N_ITEMS - 1]),
        "items_lt_10_ratings": float((item_n < 10).mean()),
        "user_ratings_median": float(np.median(user_n)),
        "user_ratings_p99": float(np.quantile(user_n, 0.99)),
        "user_ratings_max": int(user_n.max()),
    }
    by_year.to_csv(REPORTS / "ratings_by_year.csv", index=False)
    by_month.to_csv(REPORTS / "ratings_by_month.csv", index=False)
    pd.DataFrame({"item_share": np.arange(1, len(cum) + 1) / len(cum), "rating_share": cum}) \
        .iloc[np.unique(np.geomspace(1, len(cum), 400).astype(int)) - 1] \
        .to_csv(REPORTS / "long_tail.csv", index=False)
    return stats


# ---------------------------------------------------------------------- tuning
def tune(inter, G, truth) -> tuple[pd.DataFrame, dict, dict]:
    """Grid-search each candidate model on the validation window; keep the best by recall@20."""
    users = np.array(sorted(u for u in truth if u in inter.user_index))
    rows = np.array([inter.user_index[int(u)] for u in users])
    tr = [truth[u] for u in users]
    seen = inter.seen[rows]
    out, best = [], {}
    for name, grid in TUNING_GRID.items():
        keys = []
        for cfg in grid:
            key = {k: v for k, v in cfg.items() if k != "half_life"}
            if key not in keys:
                keys.append(key)
        for key in keys:   # fit once per structural setting, then try every half-life
            model = make_model(name, key)
            model = model.fit(inter, G) if name in ("itemknn", "ease") else model.fit(inter)
            for cfg in [c for c in grid if {k: v for k, v in c.items() if k != "half_life"} == key]:
                s = _masked(model.score(decayed(inter, rows, cfg["half_life"])), seen)
                top = inter.items[np.argsort(-s, axis=1)[:, :20]]
                rec = float(metrics.recall_at_k(list(top), tr, 20).mean())
                ndcg = float(metrics.ndcg_at_k(list(top), tr, 10).mean())
                out.append({"model": name, "config": json.dumps(cfg), "recall@20": rec, "ndcg@10": ndcg})
                if name not in best or rec > best[name][0]:
                    best[name] = (rec, cfg, model)
                print(f"    {name} {cfg} recall@20={rec:.4f}", flush=True)
            del model
    config = {k: v[1] for k, v in best.items()}
    fitted = {k: v[2] for k, v in best.items()}
    return pd.DataFrame(out), config, fitted


# ------------------------------------------------------------- random vs time
def random_split(con, users: np.ndarray, config: dict, head, genres_sets, seed=SEED) -> dict:
    """The usual shortcut: hide a random 20% of each user's ratings from the whole timeline."""
    allr = con.execute("SELECT u, i, y, ts FROM ratings").df()
    rng = np.random.default_rng(seed)
    is_eval = allr["u"].isin(set(users.tolist())).to_numpy()
    hide = is_eval & (rng.random(len(allr)) < 0.2)
    held = allr[hide & (allr["y"] >= data.POSITIVE).to_numpy()]
    truth = held.groupby("u")["i"].apply(set).to_dict()
    history = allr[~hide].reset_index(drop=True)
    del allr
    stage = fit_stage_one_nodecay(con, history, config)
    ev = np.array(sorted(u for u in truth if u in stage.inter.user_index))
    lists = {}
    rows = np.array([stage.inter.user_index[int(u)] for u in ev])
    seen = stage.inter.seen[rows]
    for name, model in stage.models.items():
        s = _masked(model.score(stage.inter.X[rows]), seen)
        top = stage.inter.items[np.argsort(-s, axis=1)[:, :20]]
        lists[name] = dict(zip(ev.tolist(), top))
    return evaluate(lists, ev, truth, head, genres_sets)


def fit_stage_one_nodecay(con, history, config) -> StageOne:
    cutoff = int(history["ts"].max()) + 1
    inter = build(con, cutoff, history=history)
    models = {"popularity_alltime": Popularity(days=None).fit(inter),
              "popularity": Popularity(days=90).fit(inter)}
    G = gram(inter.X)
    models["ease"] = make_model("ease", config["ease"]).fit(inter, G)
    del G
    return StageOne(inter, models, {})


# ------------------------------------------------------------------------- run
def run() -> None:
    t0 = time.time()
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    con = data.connect()
    end = int(con.execute("SELECT max(ts) FROM ratings").fetchone()[0]) + 1
    genres = F.movie_genres(con)
    genre_sets = {int(i): frozenset(g for g in F.GENRES if row[g] > 0)
                  for i, row in genres[F.GENRES].iterrows()}
    titles = con.execute("SELECT i, title FROM movies").df().set_index("i")["title"].to_dict()

    log("EDA", t0)
    stats = eda(con)

    # ---------------------------------------------------------- validation stage
    log("validation stage: build matrices", t0)
    val_truth = window_truth(con, data.VAL_START, data.TEST_START)
    test_truth = window_truth(con, data.TEST_START, end)
    inter_v = build(con, data.VAL_START)
    G = gram(inter_v.X)
    log("tuning candidate models on the validation window", t0)
    tuning, config, fitted = tune(inter_v, G, val_truth)
    del G
    tuning.to_csv(REPORTS / "tuning.csv", index=False)
    log(f"best config {config}", t0)
    stage_v = StageOne(inter_v, fitted, config)
    val_users = np.array(sorted(u for u in val_truth if u in inter_v.user_index))
    _, cands_v = score_users(stage_v, val_users)
    del stage_v, fitted, inter_v
    frame_v = featurise(con, data.VAL_START, cands_v, genres)
    y_v = label(frame_v, val_truth)
    rng = np.random.default_rng(SEED)
    es_users = set(rng.choice(val_users, size=len(val_users) // 5, replace=False).tolist())
    log(f"ranker training: {len(frame_v):,} rows, {y_v.sum():,} positives", t0)
    ranker = fit_ranker(frame_v, y_v, es_users)
    log(f"ranker best iteration {ranker.best_iteration_}", t0)
    importance = pd.Series(ranker.booster_.feature_importance("gain"), index=F.RANKER_FEATURES)
    importance = (importance / importance.sum()).sort_values(ascending=False)
    importance.rename("gain_share").to_csv(REPORTS / "feature_importance.csv")
    val_info = {"users": int(len(val_users)), "rows": int(len(frame_v)), "positives": int(y_v.sum()),
                "best_iteration": int(ranker.best_iteration_)}
    del frame_v, cands_v

    # ---------------------------------------------------------------- test stage
    log("test stage: refit candidate models on everything before the test window", t0)
    stage_t = fit_stage_one(con, data.TEST_START, config)
    inter_t = stage_t.inter
    all_users = np.array(sorted(test_truth))
    warm = np.array([u for u in all_users if u in inter_t.user_index])
    cold = np.array([u for u in all_users if u not in inter_t.user_index])
    tops, cands_t = score_users(stage_t, warm)
    frame_t = featurise(con, data.TEST_START, cands_t, genres)
    y_t = label(frame_t, test_truth)
    ranked = rerank(ranker, frame_t, k=100)
    log(f"test: {len(warm):,} returning users, {len(cold):,} new users, {len(frame_t):,} candidate rows", t0)

    lists = {m: dict(zip(warm.tolist(), tops[m])) for m in MODELS}
    lists["ranker"] = {u: ranked[u][0] if u in ranked else tops["ease"][k]
                       for k, u in enumerate(warm.tolist())}
    pop_list = Popularity(days=config["popularity"]["days"]).fit(inter_t)
    pop_top = inter_t.items[np.argsort(-pop_list.scores)[:100]]

    counts_before = inter_t.history["i"].value_counts()
    head = set(counts_before.index[: N_ITEMS // 100].tolist())
    overall = evaluate(lists, warm, test_truth, head, genre_sets)
    log("overall: " + ", ".join(f"{m} ndcg={v['ndcg@10']:.4f}" for m, v in overall.items()), t0)

    # paired bootstrap of the ranker against every single model
    tr = [test_truth[u] for u in warm]
    per_user = {m: {"ndcg@10": metrics.ndcg_at_k([lists[m][u] for u in warm], tr, 10),
                    "recall@20": metrics.recall_at_k([lists[m][u] for u in warm], tr, 20)}
                for m in lists}
    boot_idx = rng.integers(0, len(warm), size=(1000, len(warm)))
    bootstrap = {}
    for m in MODELS:
        for metric in ("ndcg@10", "recall@20"):
            d = per_user["ranker"][metric] - per_user[m][metric]
            means = d[boot_idx].mean(axis=1)
            bootstrap[f"{m}|{metric}"] = {"diff": float(d.mean()), "lo": float(np.quantile(means, 0.025)),
                                          "hi": float(np.quantile(means, 0.975)),
                                          "rel": float(d.mean() / per_user[m][metric].mean())}

    # how much of what users liked can stage one even reach?
    cand_sets = cands_t.groupby("u")["i"].apply(set)
    vocab = set(inter_t.items.tolist())
    pos_total = sum(len(test_truth[u]) for u in warm)
    reach = {
        "candidates_per_user": float(len(cands_t) / len(warm)),
        "candidate_recall": float(sum(len(cand_sets.get(u, set()) & test_truth[u]) for u in warm) / pos_total),
        "positives_in_vocab": float(sum(len(test_truth[u] & vocab) for u in warm) / pos_total),
        "positives_new_items": float(sum(len({i for i in test_truth[u] if i not in counts_before.index})
                                         for u in warm) / pos_total),
        "test_label_rate": float(y_t.mean()),
    }

    # segments by history length; new users get the popularity list
    hist_n = inter_t.history.groupby("u").size()
    seg_rows = []
    for lo, hi, name in SEGMENTS:
        if lo == 0:
            us = cold
            seg_lists = {"popularity": {u: pop_top for u in cold}}
        else:
            us = np.array([u for u in warm if lo <= hist_n.get(u, 0) <= hi])
            seg_lists = lists
        if len(us) == 0:
            continue
        for m, res in evaluate(seg_lists, us, test_truth, head, genre_sets).items():
            seg_rows.append({"segment": name, "model": m, **res})
    segments = pd.DataFrame(seg_rows)
    segments.to_csv(REPORTS / "segments.csv", index=False)
    all_lists = {u: lists["ranker"][u] for u in warm} | {u: pop_top for u in cold}
    all_users_metrics = metrics.summarise([all_lists[u] for u in all_users],
                                          [test_truth[u] for u in all_users], N_ITEMS, head, genre_sets)

    # accuracy vs diversity: MMR on the ranker's top 100, similarity = genre overlap (cosine)
    gv = genres.reindex(inter_t.items)[F.GENRES].fillna(0.0).to_numpy()
    emb = gv / np.maximum(np.linalg.norm(gv, axis=1, keepdims=True), 1e-9)
    col = {int(m): k for k, m in enumerate(inter_t.items)}
    mmr_rows = []
    for lam in MMR_LAMBDAS:
        recs = []
        for u in warm:
            ids, sc = ranked[u] if u in ranked else (lists["ranker"][u], np.zeros(100))
            idx = np.array([col[int(i)] for i in ids])
            recs.append(inter_t.items[mmr(idx, sc, emb, lam, k=10)])
        res = metrics.summarise(recs, tr, N_ITEMS, head, genre_sets, k_recall=10)
        mmr_rows.append({"lambda": lam, **res})
    mmr_curve = pd.DataFrame(mmr_rows)
    mmr_curve.to_csv(REPORTS / "mmr_tradeoff.csv", index=False)
    log("MMR done", t0)

    # example users for the README and dashboard
    ex_rng = np.random.default_rng(7)
    eligible = [u for u in warm if 50 <= hist_n.get(u, 0) <= 1000 and len(test_truth[u]) >= 5]
    examples = []
    hist = inter_t.history
    for u in sorted(ex_rng.choice(eligible, size=min(24, len(eligible)), replace=False).tolist()):
        h = hist[(hist["u"] == u) & (hist["y"] >= data.POSITIVE)].sort_values("ts").tail(8)
        examples.append({
            "user": int(u), "history_ratings": int(hist_n[u]), "liked_in_test": len(test_truth[u]),
            "recent_likes": [titles.get(int(i), str(i)) for i in h["i"][::-1]],
            "recs": {m: [{"title": titles.get(int(i), str(i)), "hit": int(i) in test_truth[u]}
                         for i in lists[m][u][:10]] for m in lists},
        })

    # same models without time decay, for the random-vs-temporal comparison
    rows = np.array([inter_t.user_index[int(u)] for u in warm])
    seen = inter_t.seen[rows]
    nodecay = {"popularity_alltime": Popularity(days=None).fit(inter_t),
               "popularity": Popularity(days=90).fit(inter_t), "ease": stage_t.models["ease"]}
    temporal_nodecay = {}
    for name, model in nodecay.items():
        s = _masked(model.score(inter_t.X[rows]), seen)
        top = inter_t.items[np.argsort(-s, axis=1)[:, :20]]
        temporal_nodecay[name] = metrics.summarise(list(top), tr, N_ITEMS, head, genre_sets)
    del stage_t, frame_t, cands_t, nodecay, inter_t

    # ------------------------------------------------------- random vs temporal
    log("random-split comparison", t0)
    rand = random_split(con, warm, config, head, genre_sets)
    split_cmp = pd.DataFrame(
        [{"split": "Random 20% holdout", "model": m, **v} for m, v in rand.items()]
        + [{"split": "Time-based (future window)", "model": m, **v} for m, v in temporal_nodecay.items()])
    split_cmp.to_csv(REPORTS / "split_comparison.csv", index=False)

    results = {
        "eda": stats, "config": config, "validation": val_info,
        "windows": {"val_start": "2023-04-01", "test_start": "2023-07-01",
                    "test_end": str(pd.to_datetime(end, unit="s").date())},
        "test": {"returning_users": int(len(warm)), "new_users": int(len(cold)),
                 "positives": int(pos_total)},
        "overall": overall, "all_users_ranker_plus_popularity": all_users_metrics,
        "bootstrap": bootstrap, "reach": reach,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    (REPORTS / "examples.json").write_text(json.dumps(examples, indent=2))
    log("reports written", t0)
    figures()
    log("done", t0)


# --------------------------------------------------------------------- figures
def figures() -> None:
    _style()
    res = json.loads((REPORTS / "metrics.json").read_text())

    # 01 data over time + long tail
    by_year = pd.read_csv(REPORTS / "ratings_by_year.csv")
    tail = pd.read_csv(REPORTS / "long_tail.csv")
    by_month = pd.read_csv(REPORTS / "ratings_by_month.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    axes[0].bar(by_year["yr"], by_year["n"] / 1e6, color="#c2c2c2", width=0.8)
    axes[0].set_title("Ratings per year (millions)")
    colors = ["#257de0" if m >= "2023-07" else "#f2a600" if m >= "2023-04" else "#c2c2c2"
              for m in by_month["month"]]
    axes[1].bar(range(len(by_month)), by_month["n"] / 1e3, color=colors, width=0.8)
    axes[1].set_xticks(range(0, len(by_month), 3), by_month["month"][::3], rotation=45, ha="right")
    axes[1].set_title("Ratings per month, 2022-2023 (thousands)")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color="#f2a600", label="Ranker labels (Apr-Jun)"),
                            Patch(color="#257de0", label="Test (Jul-Oct)")], loc="upper right", ncols=2)
    axes[1].set_ylim(0, by_month["n"].max() / 1e3 * 1.25)
    axes[2].plot(100 * tail["item_share"], 100 * tail["rating_share"], color="#257de0", lw=2)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Most-rated movies (% of catalogue, log)")
    axes[2].set_ylabel("% of all ratings")
    axes[2].set_title("Long tail: few movies get most ratings")
    share = 100 * res["eda"]["top1pct_items_share"]
    axes[2].annotate(f"top 1% of movies = {share:.0f}% of ratings", (1, share), (1.5, share - 30),
                     color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=MUTED))
    fig.savefig(FIGURES / "01_data_overview.png")
    plt.close(fig)

    # 02 random vs temporal split
    sc = pd.read_csv(REPORTS / "split_comparison.csv")
    names = {"popularity_alltime": "Popularity (all time)", "popularity": "Popularity (90 days)", "ease": "EASE"}
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    order = ["popularity_alltime", "popularity", "ease"]
    w = 0.38
    for k, (split, color) in enumerate([("Random 20% holdout", "#c2c2c2"), ("Time-based (future window)", "#257de0")]):
        d = sc[sc["split"] == split].set_index("model").loc[order]
        bars = ax.bar(np.arange(3) + (k - 0.5) * w, d["recall@20"], width=w - 0.03, color=color, label=split)
        for b, v in zip(bars, d["recall@20"]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(3), [names[m] for m in order])
    ax.set_ylabel("Recall@20")
    ax.set_title("A random split crowns the wrong model")
    ax.legend(loc="upper left")
    fig.savefig(FIGURES / "02_random_vs_temporal.png")
    plt.close(fig)

    # 03 model comparison on the test window
    ov = res["overall"]
    order = ["popularity", "itemknn", "puresvd", "ease", "ranker"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, metric in zip(axes, ["ndcg@10", "recall@20"]):
        vals = [ov[m][metric] for m in order]
        ax.barh([LABELS[m] for m in order], vals, color=[COLORS[m] for m in order], height=0.6)
        for y, v in enumerate(vals):
            ax.text(v + max(vals) * 0.01, y, f"{v:.4f}", va="center", fontsize=9)
        ax.set_xlim(0, max(vals) * 1.18)
        ax.set_title(metric.upper())
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Test window (Jul-Oct 2023), {res['test']['returning_users']:,} returning users",
                 fontsize=11, fontweight="bold", y=1.03)
    fig.savefig(FIGURES / "03_model_comparison.png")
    plt.close(fig)

    # 04 segments
    seg = pd.read_csv(REPORTS / "segments.csv")
    seg_order = [s[2] for s in SEGMENTS]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for m in ["popularity", "ease", "ranker"]:
        d = seg[seg["model"] == m].set_index("segment").reindex(seg_order)
        ax.plot(range(len(seg_order)), d["ndcg@10"], marker="o", ms=6, lw=2, color=COLORS[m], label=LABELS[m])
    counts = seg[seg["model"] == "popularity"].set_index("segment").reindex(seg_order)["users"]
    ax.set_xticks(range(len(seg_order)), [f"{s}\n(n={int(c):,})" for s, c in zip(seg_order, counts)])
    ax.set_xlabel("Ratings before the test window")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Personalisation pays off once a user has history")
    ax.annotate("new users get the popularity list; right after\nsign-up people mostly rate well-known titles,\nso this point is easy to score",
                (0, seg[(seg["model"] == "popularity") & (seg["segment"] == "New (0)")]["ndcg@10"].iloc[0]),
                (0.35, 0.3), textcoords="data", fontsize=8.5, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=MUTED))
    ax.legend()
    fig.savefig(FIGURES / "04_segments.png")
    plt.close(fig)

    # 05 accuracy vs diversity
    mc = pd.read_csv(REPORTS / "mmr_tradeoff.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(mc["diversity@10"], mc["ndcg@10"], marker="o", ms=6, lw=2, color="#257de0")
    for _, r in mc.iterrows():
        if r["lambda"] in (1.0, 0.7, 0.5, 0.3):
            axes[0].annotate(f"λ={r['lambda']:.1f}", (r["diversity@10"], r["ndcg@10"]),
                             (6, 4), textcoords="offset points", fontsize=9, color=MUTED)
    axes[0].set_xlabel("Intra-list genre diversity")
    axes[0].set_ylabel("NDCG@10")
    axes[0].set_title("MMR on genres: diversity costs accuracy")
    axes[1].plot(mc["lambda"], 100 * mc["coverage@10"], marker="o", ms=6, lw=2, color="#257de0", label="Catalogue coverage")
    axes[1].plot(mc["lambda"], 100 * mc["head_share@10"], marker="o", ms=6, lw=2, color="#f2a600", label="Slots from top-1% movies")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("λ (1 = pure relevance)")
    axes[1].set_ylabel("%")
    axes[1].set_title("…and pulls in more blockbusters, not more of the catalogue")
    axes[1].legend()
    fig.savefig(FIGURES / "05_diversity_tradeoff.png")
    plt.close(fig)

    # 06 feature importance
    imp = pd.read_csv(REPORTS / "feature_importance.csv", index_col=0)["gain_share"].head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(imp.index, 100 * imp.values, color="#257de0", height=0.6)
    ax.set_xlabel("% of total gain")
    ax.set_title("What the ranker relies on")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "06_feature_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()
    figures() if args.figures_only else run()
