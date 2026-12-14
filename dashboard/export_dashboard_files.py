"""Write the dashboard's data files from reports/ (run after recsys.pipeline).

Each file is JSON {rows, meta}; meta carries this script's own code so readers can audit it.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REP = ROOT / "reports"
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)
own_code = Path(__file__).read_text(encoding="utf-8")
r4 = lambda v: round(float(v), 4)  # noqa: E731
M = json.loads((REP / "metrics.json").read_text())
SRC = ("recsys/pipeline.py: MovieLens 32M; models fit on ratings before 2023-07-01, scored on movies "
       "rated 4+ from 2023-07-01 to 2023-10-13")
LABEL = {"popularity": "Popularity (30 days)", "itemknn": "ItemKNN", "puresvd": "PureSVD",
         "ease": "EASE", "ranker": "Two-stage ranker"}


def write(name, rows, source):
    meta = [{"label": "export_dashboard_files.py", "value": own_code, "type": "code", "lang": "python"},
            {"label": "Input", "value": source}]
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, separators=(",", ":"),
                                                 ensure_ascii=False), encoding="utf-8")
    print(name, len(rows))


def metric_row(segment, model, m):
    return {"segment": segment, "model": LABEL[model], "users": int(m["users"]),
            "ndcg10": r4(m["ndcg@10"]), "recall20": r4(m["recall@20"]), "hit10": r4(m["hit@10"]),
            "coverage10": r4(m["coverage@10"]), "head_share10": r4(m["head_share@10"]),
            "diversity10": r4(m["diversity@10"])}


# 1. Accuracy and beyond-accuracy metrics by user segment (and all returning users)
rows = [metric_row("All returning users", m, v) for m, v in M["overall"].items()]
seg = pd.read_csv(REP / "segments.csv")
rows += [metric_row(r["segment"], r["model"], r) for _, r in seg.iterrows()]
write("segments", rows, "reports/metrics.json overall + reports/segments.csv (" + SRC + ")")

# 2. Random 20% holdout vs time split, same users, no recency weighting
names = {"popularity_alltime": "Popularity (all time)", "popularity": "Popularity (90 days)", "ease": "EASE"}
sc = pd.read_csv(REP / "split_comparison.csv")
write("splits", [{"split": r["split"], "model": names[r["model"]], "recall20": r4(r["recall@20"]),
                  "ndcg10": r4(r["ndcg@10"])} for _, r in sc.iterrows()],
      "reports/split_comparison.csv (random holdout of 20% of each returning test user's ratings, whole timeline)")

# 3. MMR accuracy vs diversity sweep
mc = pd.read_csv(REP / "mmr_tradeoff.csv")
write("mmr", [{"lambda": float(r["lambda"]), "ndcg10": r4(r["ndcg@10"]), "recall10": r4(r["recall@10"]),
               "hit10": r4(r["hit@10"]), "coverage10": r4(r["coverage@10"]),
               "head_share10": r4(r["head_share@10"]), "diversity10": r4(r["diversity@10"])}
              for _, r in mc.iterrows()], "reports/mmr_tradeoff.csv (" + SRC + ")")

# 4. Ranker feature importance (share of total gain)
imp = pd.read_csv(REP / "feature_importance.csv", index_col=0)["gain_share"]
write("importance", [{"feature": f, "share": r4(v)} for f, v in imp.items()],
      "reports/feature_importance.csv (LightGBM LambdaRank trained on April-June 2023 labels)")

# 5. Example users: recent likes and top-10 lists
ex = json.loads((REP / "examples.json").read_text())
rows = []
for u in ex:
    base = {"user": u["user"], "history_ratings": u["history_ratings"], "liked_in_test": u["liked_in_test"]}
    rows += [{**base, "list": "Recent 4-5 star ratings", "rank": k + 1, "title": t, "hit": False}
             for k, t in enumerate(u["recent_likes"])]
    for m in ["popularity", "ease", "ranker"]:
        rows += [{**base, "list": LABEL[m], "rank": k + 1, "title": r["title"], "hit": r["hit"]}
                 for k, r in enumerate(u["recs"][m])]
write("examples", rows, "reports/examples.json (24 random returning users with 50-1000 past ratings and 5+ liked test movies)")

# 6. Headline facts
e, t, ov, b, rc = M["eda"], M["test"], M["overall"], M["bootstrap"], M["reach"]
rand = sc.set_index(["split", "model"])["recall@20"]
write("facts", [{
    "ratings": e["ratings"], "users": e["users"], "movies": e["items"],
    "top1pct_share_pct": round(100 * e["top1pct_items_share"], 1),
    "test_users": t["returning_users"] + t["new_users"], "returning_users": t["returning_users"],
    "new_users": t["new_users"],
    "ranker_ndcg": r4(ov["ranker"]["ndcg@10"]), "popularity_ndcg": r4(ov["popularity"]["ndcg@10"]),
    "ease_ndcg": r4(ov["ease"]["ndcg@10"]),
    "lift_vs_popularity_pct": round(100 * b["popularity|ndcg@10"]["rel"], 1),
    "lift_vs_ease_pct": round(100 * b["ease|ndcg@10"]["rel"], 1),
    "lift_ci_lo": r4(b["popularity|ndcg@10"]["lo"]), "lift_ci_hi": r4(b["popularity|ndcg@10"]["hi"]),
    "random_ease_recall": r4(rand[("Random 20% holdout", "ease")]),
    "time_ease_recall": r4(rand[("Time-based (future window)", "ease")]),
    "inflation_x": round(rand[("Random 20% holdout", "ease")] / rand[("Time-based (future window)", "ease")], 1),
    "candidate_recall_pct": round(100 * rc["candidate_recall"], 1),
    "new_item_share_pct": round(100 * rc["positives_new_items"], 1),
}], "reports/metrics.json (" + SRC + ")")
