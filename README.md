# MovieLens 32M: a two-stage recommender, evaluated on the future

Candidate generation plus a LightGBM LambdaRank ranker on **32 million** MovieLens ratings. Every model is trained only on data before 1 July 2023 and scored on what users went on to rate 4+ stars between July and October 2023.

Most recommender projects hold out a random 20% of ratings. Here that shortcut makes EASE look **3.5x better** than it is, and it also picks the wrong winner. This project measures the gap, tunes the models on a separate earlier window, and then shows where a learned ranker helps, for whom, and at what cost in variety.

**Interactive dashboard:** compare models by user segment, slide the accuracy-vs-variety knob, and browse real recommendation lists (link in the repo description).

## Key findings

| | Result |
|---|---|
| Random 20% holdout vs predicting the future (same users, same EASE model) | recall@20 **0.332 vs 0.096** (3.5x inflation); NDCG@10 inflated 6x |
| Which model wins? | random split: EASE beats popularity by **43%**. Time split: a "most rated in the last 90 days" list beats EASE |
| Weighting each user's history by recency (half-life 365 days) | EASE validation recall@20 **0.095 → 0.116 (+22%)** |
| Two-stage ranker vs best single model, test window, 3,408 returning users | NDCG@10 **0.116 vs 0.091 (+28%**, bootstrap 95% interval +0.021 to +0.030); recall@20 +35%; **+57%** vs EASE |
| Users with at least one liked movie in their top 10 | **42%** (ranker) vs 33% (popularity) |
| Popularity bias | only **20%** of the ranker's slots go to the 150 most popular movies, vs 45% for the popularity list |
| Heavy raters (1,000+ ratings) | EASE alone falls **below** popularity (NDCG 0.053 vs 0.090); the ranker recovers it (0.098) |
| Genre-diversity re-ranking (MMR, λ = 0.7) | **+9% genre diversity for -2.8% NDCG**; λ = 0.5: +17% for -9% |
| Ceiling | only **36%** of liked test movies are in the candidate pool; 5.6% had no ratings before 1 July |

![Random split vs time split](reports/figures/02_random_vs_temporal.png)

## What was done

1. **Data pipeline (DuckDB + Parquet).** 32M ratings are converted to a typed, ZSTD-compressed Parquet file (126 MB). EDA runs as SQL directly on the file. Attention is extreme: the top 1% of movies get 55% of ratings.
2. **Global time split.**
   - Candidate models are fit on ratings before 1 April 2023.
   - The ranker learns from April-June labels.
   - Everything is refit on ratings before 1 July and tested on 1 July - 13 October 2023: 4,730 users who liked at least one movie, 3,408 of them returning.
   - No test data is used for tuning.
3. **Random-split comparison.** The same users get a random 20% holdout from their whole timeline, which leaks the future, to show how much it inflates scores and changes the model ranking.
4. **Four candidate generators**, built with numpy/scipy only:
   - Recent popularity.
   - ItemKNN (cosine, 400 neighbours).
   - PureSVD (128 factors).
   - **EASE**, solved with a Cholesky inverse of a 15,000 x 15,000 Gram matrix.

   Each user's input history is weighted by recency with a tuned half-life.
5. **Hyperparameter search on the validation window.** The search covers window length, neighbours, factors, the L2 penalty and the recency half-life (30 settings).
6. **Stage two: LightGBM LambdaRank.** It re-orders about 220 candidates per user using 26 features:
   - every generator's score and rank;
   - movie popularity over 30/90/365 days, trend, mean rating and age;
   - user activity and recency;
   - user-movie fit (genre affinity from past likes, release-year gap, popularity gap).

   Early stopping uses NDCG@10 on held-out users.
7. **Evaluation:**
   - Accuracy: recall@20, NDCG@10 and hit@10.
   - Beyond accuracy: catalogue coverage, share of slots taken by the top-1% movies, and intra-list genre diversity.
   - Paired bootstrap confidence intervals.
   - Results by user history length, including brand-new users.
   - The candidate-pool ceiling.
8. **Accuracy vs variety.** Maximal Marginal Relevance re-ranking over the ranker's top 100, swept from λ = 1 (pure relevance) to 0.2.

## Results (test window, July-October 2023, 3,408 returning users)

| Model | NDCG@10 | Recall@20 | Hit@10 | Coverage@10 | Top-1% share | Genre diversity |
|---|---|---|---|---|---|---|
| Popularity (30 days) | 0.091 | 0.122 | 32.8% | 1.2% | 45.3% | 0.768 |
| ItemKNN | 0.060 | 0.082 | 25.1% | 14.7% | 34.7% | 0.740 |
| PureSVD | 0.058 | 0.082 | 24.7% | 8.1% | 20.8% | 0.764 |
| EASE | 0.074 | 0.106 | 31.3% | 15.5% | 20.8% | 0.775 |
| **Two-stage ranker** | **0.116** | **0.165** | **42.4%** | 8.9% | 20.2% | 0.754 |

![Model comparison](reports/figures/03_model_comparison.png)

### By history length (NDCG@10)

| Ratings before 1 July | Users | Popularity | EASE | Ranker |
|---|---|---|---|---|
| 0 (new) | 1,322 | 0.387 | - | - |
| 1-49 | 199 | 0.131 | 0.161 | **0.171** |
| 50-199 | 751 | 0.091 | 0.096 | **0.124** |
| 200-999 | 1,724 | 0.087 | 0.063 | **0.115** |
| 1000+ | 734 | 0.090 | 0.053 | **0.098** |

New users can only get the popularity list. Their high score reflects how MovieLens works: right after sign-up, people rate well-known films they saw long ago. It does not mean cold start is solved.

![Segments](reports/figures/04_segments.png)

### Accuracy vs variety

![Diversity trade-off](reports/figures/05_diversity_tradeoff.png)

Genre MMR buys variety cheaply at first (λ = 0.7: +9% diversity for -2.8% NDCG). It also pulls in *more* blockbusters (top-1% share 20% → 26%) without widening catalogue coverage, so long-tail exposure needs a different objective.

## Example (user 22808, 337 past ratings)

The user's recent 4-5 star ratings include *Asteroid City*, *Everything Everywhere All at Once*, *A Man Called Otto* and *The Fundamentals of Caring*.

| # | Popularity (30 days) | Two-stage ranker |
|---|---|---|
| 1 | Spider-Man: Across the Spider-Verse | Parasite |
| 2 | The Matrix | Eternal Sunshine of the Spotless Mind |
| 3 | The Shawshank Redemption | Jojo Rabbit |
| 4 | Spider-Man: Into the Spider-Verse | Puss in Boots: The Last Wish |
| 5 | The Lord of the Rings: The Fellowship of the Ring | Hunt for the Wilderpeople |

## Limitations

- **Rating ≠ watching.** Timestamps record when a rating was entered; new members back-fill years of viewing.
- **One test window and one ranker-training window.** A rolling evaluation would show seasonal variance.
- **The candidate pool caps recall at 36%.** A content-based generator for new releases is the obvious next step.
- **Offline only.** NDCG gains do not translate one-to-one into clicks or watch time.

## Run it

```bash
pip install -r requirements.txt
python data/download.py                      # ~440 MB from the Hugging Face Parquet mirror
PYTHONPATH=src python -m recsys.data         # typed Parquet (126 MB)
PYTHONPATH=src python -m recsys.pipeline     # ~12 min on a 12-core, 16 GB laptop; writes reports/ and figures
python -m pytest                             # 11 tests
python notebooks/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/recommender_analysis.ipynb
```

## Repository

```
data/download.py              fetch MovieLens 32M (not committed)
src/recsys/data.py            Parquet build, DuckDB views, split dates
src/recsys/matrix.py          user-item matrices before a cutoff, recency weights, Gram matrix
src/recsys/candidates.py      Popularity, ItemKNN, EASE, PureSVD
src/recsys/features.py        ranker features (all from data before the cutoff)
src/recsys/twostage.py        candidate union, LambdaRank training and re-ranking
src/recsys/diversity.py       MMR re-ranking
src/recsys/metrics.py         recall, NDCG, hit rate, coverage, popularity share, diversity
src/recsys/pipeline.py        end-to-end run and figures
notebooks/                    executed analysis notebook
reports/                      metrics, tables, figures
dashboard/                    interactive dashboard source
```

## Data and licence

MovieLens 32M by GroupLens Research, used under its research licence and not redistributed here. Source: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5(4): 19. https://doi.org/10.1145/2827872. This project is not endorsed by GroupLens. Code: MIT.
