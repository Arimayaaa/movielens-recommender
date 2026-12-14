"""Builds notebooks/recommender_analysis.ipynb. Run `python -m recsys.pipeline` (with src/ on the path)
first; the notebook queries the Parquet files with DuckDB and reads the saved results."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# MovieLens 32M: a two-stage recommender, evaluated on the future

**Data:** MovieLens 32M (GroupLens): 32,000,204 ratings by 200,948 users on 84,432 movies, January 1995 to October 2023.

**Task:** on 1 July 2023, recommend each user 10-20 movies. Score the lists against the movies that user went on to rate 4 stars or more between 1 July and 13 October 2023.

**Questions**
1. How much does the usual random train/test split flatter a recommender, and does it pick the right model?
2. How far do classic collaborative-filtering models get when they must predict the future?
3. Does a two-stage system (candidate generation, then a learned ranker) beat the best single model, and for whom?
4. What does it cost in accuracy to make lists more varied?

Model training on 32M ratings runs in `src/recsys/pipeline.py` (about 12 minutes). This notebook explores the data with DuckDB and interprets the saved results."""),
    code("""import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from recsys.data import connect
con = connect()
M = json.loads((ROOT / "reports/metrics.json").read_text())
fig = lambda name: display(Image(filename=str(ROOT / "reports/figures" / name), width=900))
pd.set_option("display.float_format", "{:.4f}".format)
q = lambda s: con.execute(s).df()"""),
    md("## 1. The data (DuckDB over a 126 MB Parquet file)"),
    code("""q('''
SELECT count(*) AS ratings, count(DISTINCT u) AS users, count(DISTINCT i) AS movies,
       avg(y) AS mean_rating, avg((y >= 4)::INT) AS share_4_plus,
       to_timestamp(min(ts))::DATE AS first_day, to_timestamp(max(ts))::DATE AS last_day
FROM ratings''')"""),
    code("""# how concentrated is attention? share of ratings captured by the most-rated movies
q('''
WITH c AS (SELECT i, count(*) n FROM ratings GROUP BY i),
     r AS (SELECT n, row_number() OVER (ORDER BY n DESC) rk, count(*) OVER () total_items,
                  sum(n) OVER () total FROM c)
SELECT 'top ' || pct || '% of movies' AS slice, sum(n) / any_value(total) AS share_of_ratings
FROM r, (VALUES (0.1), (1), (10)) t(pct)
WHERE rk <= total_items * pct / 100 GROUP BY pct ORDER BY pct''')"""),
    code('fig("01_data_overview.png")'),
    md("""- Activity comes in waves (1996, 2000, 2015-2017), and the newest months are thinner. The last ~6 months are split into a window that trains the ranker (April-June 2023) and a test window (July-13 October 2023).
- Attention is extremely concentrated: the top 1% of movies collect 55% of all ratings, and 62% of movies have fewer than 10. The models use the 15,000 most-rated movies before each cutoff, which cover 98% of ratings.
- MovieLens timestamps are when a rating was *entered*, not when the film was watched. New members rate dozens of films they saw years ago in their first session, so "predict what they rate next" mixes catching up on the past with new viewing."""),
    md("## 2. The evaluation trap: random holdout vs the future"),
    code("""sc = pd.read_csv(ROOT / "reports/split_comparison.csv")
sc.pivot(index="model", columns="split", values=["recall@20", "ndcg@10"])"""),
    code('fig("02_random_vs_temporal.png")'),
    md("""The same 3,408 returning users and the same models (no time weighting here):
- A **random 20% holdout** of each user's ratings, trained on everything else including other people's future ratings, reports EASE at recall@20 0.332, 43% ahead of popularity.
- **Predicting July-October 2023 from data up to 30 June** gives EASE 0.096, 3.5x lower, and NDCG falls 6x. EASE now *loses* to a plain "most rated in the last 90 days" list (0.111).

A random split leaks the future: the model sees films released after the test ratings and how everyone else reacted to them. It also asks an easier question (fill in gaps in a user's past) than the business one (what will they watch next). Every result below uses the time split."""),
    md("## 3. Stage one: candidate generators, tuned on April-June 2023"),
    code("""t = pd.read_csv(ROOT / "reports/tuning.csv")
best = t.loc[t.groupby("model")["recall@20"].idxmax()].sort_values("recall@20", ascending=False)
print("Best setting per model, chosen on the validation window (never on test):")
best"""),
    code("""ease = t[t.model == "ease"].copy()
ease["config"] = ease["config"].str.replace('"', "")
ease.sort_values("recall@20", ascending=False).head(9)"""),
    md("""Four generators, each fit on ratings strictly before the cutoff:
- **Popularity**: most-rated in the last N days. A 30-day window beats 90 days, 1 year and all time.
- **ItemKNN**: cosine similarity between movies, 400 neighbours.
- **PureSVD**: truncated SVD with 128 factors.
- **EASE** (Steck 2019): a closed-form item-item model, solved here with a Cholesky inverse of a 15,000 x 15,000 matrix.

The biggest lift came from **weighting each user's history by recency** (half-life 365 days for EASE): validation recall@20 rose from 0.095 to 0.116, +22%. Taste drifts, and last month's ratings predict next month better than ratings from 2005."""),
    md("## 4. Stage two: LightGBM LambdaRank on the union of candidates"),
    code("""ov = pd.DataFrame(M["overall"]).T.drop(columns="users")
ov.index = ov.index.map({"popularity": "Popularity (30 days)", "itemknn": "ItemKNN", "puresvd": "PureSVD",
                         "ease": "EASE", "ranker": "Two-stage ranker"})
ov.sort_values("ndcg@10", ascending=False)"""),
    code('fig("03_model_comparison.png")'),
    code("""b = pd.DataFrame(M["bootstrap"]).T
b.index.name = "ranker minus"
print("Paired bootstrap over users (1,000 resamples): difference and 95% interval")
b"""),
    code("""r = M["reach"]
print(f"Candidates per user: {r['candidates_per_user']:.0f} (top 100 from EASE, ItemKNN, PureSVD; top 50 popular)")
print(f"Liked test movies inside the candidate pool: {r['candidate_recall']:.1%}  <- ceiling for the ranker")
print(f"Liked test movies inside the 15,000-movie vocabulary: {r['positives_in_vocab']:.1%}")
print(f"Liked test movies with no rating at all before 1 July: {r['positives_new_items']:.1%}")"""),
    md("""How the ranker works:
- **Training:** each user active in April-June gets about 220 candidates from the generators (fit on data before 1 April), with 26 features:
  - every generator's score and rank;
  - movie popularity over 30, 90 and 365 days, trend, mean rating and age;
  - user activity and recency;
  - user-movie fit: genre affinity, release-year gap, popularity gap.
- **Labels:** 1 if the user rated that movie 4+ in April-June. LambdaRank optimises NDCG@10, with early stopping on 20% of users.
- **Test:** the generators are refit on everything before 1 July and the trained ranker re-orders the new candidates.

**Result on the test window:**
- NDCG@10 0.116 vs 0.091 for the best single model (popularity), **+28%** (bootstrap 95% interval for the gain: +0.021 to +0.030).
- vs EASE: **+57%**.
- Recall@20: +35%.
- At least one liked movie in the top 10 for 42% of users, vs 33% for popularity.
- Only 20% of the ranker's slots go to the 150 most popular movies, vs 45% for the popularity list.

The pool limits everything: only 36% of the movies users went on to like are in it at all, and 5.6% had never been rated before 1 July (new releases). Better recall at stage one is the main lever for a next version, for example a content-based generator for new titles."""),
    code("""imp = pd.read_csv(ROOT / "reports/feature_importance.csv", index_col=0)
imp.head(10)"""),
    code('fig("06_feature_importance.png")'),
    md("""The ranker leans on EASE's rank first, then recent popularity, then signals no single generator has: movie quality (mean rating), age (fresh releases), and genre fit with the user's past likes."""),
    md("## 5. Who benefits: users by history length"),
    code("""seg = pd.read_csv(ROOT / "reports/segments.csv")
seg.pivot(index="segment", columns="model", values="ndcg@10").reindex(["New (0)", "1-49", "50-199", "200-999", "1000+"])"""),
    code('fig("04_segments.png")'),
    md("""- **New users (1,322, no ratings before 1 July)** can only get the popularity list. It scores *high* (NDCG@10 0.39) because new members spend their first session rating well-known films. This reflects how MovieLens sign-up works and does not mean cold-start is solved.
- **Returning users:** the ranker beats popularity in every segment, by +31% to +36% for users with 1-999 ratings and +9% for the heaviest raters.
- **EASE alone drops below popularity for heavy raters** (1000+ ratings: 0.053 vs 0.090). Their lists fill with "more of the same" and miss what is new. The ranker fixes this with the popularity, trend and age features.
- Across all 4,730 test users (ranker for returning users, popularity for new users): NDCG@10 0.192, and 56% get at least one liked movie in the top 10."""),
    md("## 6. Accuracy vs variety: MMR re-ranking"),
    code("""mc = pd.read_csv(ROOT / "reports/mmr_tradeoff.csv")
base = mc.iloc[0]
mc.assign(ndcg_change=mc["ndcg@10"] / base["ndcg@10"] - 1,
          diversity_change=mc["diversity@10"] / base["diversity@10"] - 1)[
    ["lambda", "ndcg@10", "ndcg_change", "diversity@10", "diversity_change", "coverage@10", "head_share@10"]]"""),
    code('fig("05_diversity_tradeoff.png")'),
    md("""MMR (Maximal Marginal Relevance) re-picks the top 10 from the ranker's top 100. Each pick trades relevance against genre overlap with the movies already chosen; λ = 1 is the plain ranker.

| λ | genre diversity | NDCG@10 |
|---|---|---|
| 0.7 | +9% | -2.8% |
| 0.5 | +17% | -9% |

λ around 0.7 is a cheap setting for a homepage. One side effect to know before shipping: genre variety pulls in *more* blockbusters (top-1% share 20% → 26%) without widening catalogue coverage. A team that wants long-tail exposure needs a different objective (for example a popularity penalty), not only genre MMR."""),
    md("## 7. What it looks like for one user"),
    code("""ex = json.loads((ROOT / "reports/examples.json").read_text())
u = ex[3]
print(f"User {u['user']}: {u['history_ratings']} ratings before 1 July, liked {u['liked_in_test']} movies in the test window")
print("Most recent 4-5 star ratings:", "; ".join(u["recent_likes"][:6]))
pd.DataFrame({m: [("✔ " if r["hit"] else "") + r["title"] for r in u["recs"][m]]
              for m in ["popularity", "ease", "ranker"]}, index=range(1, 11))"""),
    md("""A fan of recent dramedies (*Asteroid City*, *A Man Called Otto*) gets the generic blockbuster list from popularity (*Lord of the Rings*, *Pulp Fiction*). EASE and the ranker shift to *Parasite*, *Jojo Rabbit*, *The Menu* and *Hunt for the Wilderpeople*: the same neighbourhood of taste. A ✔ marks a movie this user went on to rate 4+ between July and October. Across the 24 sample users in `examples.json`, the ranker's top 10 contains a hit for 15."""),
    md("""## 8. Limitations
- **Rating ≠ watching.** Timestamps record when a rating was entered, and new members back-fill years of viewing. The test asks "what will they rate 4+ next", which is close to, but not the same as, "what will they watch".
- **One test window** (July-October 2023) and one ranker-training window. Results for a different season, or with rolling retraining, may differ.
- **The pool caps recall** at 36% of liked movies. The ranker can only re-order what stage one finds.
- **The vocabulary** is the 15,000 most-rated movies before each cutoff. New releases with no ratings yet (5.6% of liked test movies) cannot be recommended by any model here.
- **No online test.** Offline NDCG gains do not translate one-to-one into clicks or watch time.

*Data: F. Maxwell Harper and Joseph A. Konstan (2015), The MovieLens Datasets: History and Context, ACM TiiS 5(4). Used under the GroupLens research licence; not redistributed.*"""),
]
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, Path(__file__).with_name("recommender_analysis.ipynb"))
