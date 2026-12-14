# CV bullets: Two-stage movie recommender (MovieLens 32M)

**Project title for the CV:** Two-Stage Recommender with Time-Based Evaluation | Python, DuckDB, LightGBM LambdaRank, SciPy

- Built a two-stage recommender on **32M ratings / 200K users**:
  - Stage one: four candidate generators (recent popularity, ItemKNN, PureSVD, EASE via Cholesky inversion of a 15K x 15K Gram matrix).
  - Stage two: a **LightGBM LambdaRank** re-ranker with 26 user, item and user-item features.
- Showed that the standard random 20% holdout **inflates recall 3.5x and picks the wrong model**: EASE beats popularity by 43% on a random split but loses to it when predicting the next 3 months. All tuning used a separate earlier window.
- The ranker lifted **NDCG@10 by 28%** over the best single model (bootstrap 95% CI excludes zero) and by 57% over EASE. Users with a liked movie in their top 10 rose from 33% to 42%, while popular-title slots fell from 45% to 20%.
- Found that recency-weighting user histories raised EASE recall by 22%, and that EASE alone underperforms popularity for heavy raters; the ranker fixes this with trend and freshness features.
- Quantified the accuracy-vs-variety trade-off with MMR: **+9% genre diversity for -2.8% NDCG**. Also flagged that genre diversification increases blockbuster share. 11 unit tests, executed notebook, interactive dashboard.

**One-line version:** Built a two-stage movie recommender on 32M ratings that beats the best single model by 28% NDCG when predicting future behaviour, after showing that the usual random split inflates scores 3.5x and crowns the wrong model.

## Interview talking points

1. **Why a time split?**
   - A random holdout lets the model see the future: films released after the test ratings, and everyone else's reaction to them.
   - It also asks an easier question: filling gaps in the past rather than predicting what comes next.
   - On the same users, EASE's recall fell from 0.33 to 0.10, and the model ranking flipped.
2. **Why two stages?**
   - Scoring every movie with a rich model is expensive, so cheap generators narrow 15,000 movies to about 220 per user.
   - The ranker then combines signals no single generator has: freshness, quality and genre fit.
   - The ceiling is the pool's recall (36%), and that is where I would invest next.
3. **How the ranker was trained without leakage.**
   - Generators were fit on data before April, and labels come from April-June.
   - For testing, everything was refit on data before July.
   - The ranker never sees a test label, and features use only ratings before each cutoff.
4. **Popularity is a strong baseline.** In temporal evaluation, "what is hot right now" is hard to beat. CF models need recency weighting to compete; the ranker beats popularity in every returning-user segment.
5. **Beyond accuracy.**
   - Coverage, popularity share and diversity matter for a catalogue business.
   - MMR is a tunable knob, and λ = 0.7 is nearly free.
   - Genre diversity is not the same as long-tail exposure: it actually raises blockbuster share.
6. **Honest caveats.**
   - New users look easy because sign-up rating is biased toward famous films.
   - MovieLens timestamps are rating time, not viewing time.
   - The test covers one window only.
