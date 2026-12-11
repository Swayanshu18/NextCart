# NextCart: multi-stage recommender with leakage-free evaluation

Predicts a shopper's next purchase from about 25,600 products, using **real** Amazon purchase data
(Amazon Reviews 2023, Video Games: 95k users, 815k purchases). The system has three stages:

1. Six candidate sources: SASRec (ID + text), SASRec (ID only), two-tower (ID + text), ItemKNN, recent popularity
   and a text-based new-arrivals source. Plain text similarity is used as a ranker feature only. EASE, all-time
   popularity and the single-input two-tower variants are benchmarked but not used in the final system.
2. A LightGBM LambdaRank ranker.
3. An optional diversity re-ranker (tested; it did not help, see the report).

FAISS HNSW serves the two-tower vectors for the similar-items endpoint and the latency benchmark. Inside the
pipeline, scores are computed exactly, because 25.6k items is small enough.

Every result comes from a time-based split that cannot see the future, with bootstrap confidence intervals.

**Results:** [reports/REPORT.md](reports/REPORT.md) · **Method:** [docs/METHOD.md](docs/METHOD.md) ·
**Dashboard:** `streamlit run app/dashboard.py` · **API:** `uvicorn app.api:app`

## Key results (test window: 11,592 users, next purchase after 2022-08-05)

| Model | Recall@10 | NDCG@10 | Recall@50 | Recall@50 on new products |
|---|---|---|---|---|
| Popularity (last 30 days) | 2.6% | 0.0136 | 6.7% | 0% |
| EASE | 1.3% | 0.0066 | 3.6% | 0% |
| Two-tower (ID + text) | 2.9% | 0.0145 | 7.9% | 1.1% |
| SASRec (ID + text), best single model | 3.2% | 0.0177 | 8.9% | 0.2% |
| **Multi-stage ranker** | **4.9%** | **0.0259** | **12.8%** | **9.7%** |

* **The ranker beats the best single model by 47% NDCG@10 and 54% Recall@10.** 95% CI of the Recall@10 gain:
  +1.3 to +2.1 points (paired bootstrap over users).
* **Cold start is the real problem.** 25% of next purchases are products no ID model has seen. Adding text
  embeddings to SASRec did not fix it, and the difference is not significant. A dedicated new-arrivals retriever plus
  the ranker reaches 9.7% Recall@50 on them.
* **Models go stale.** Ranker Recall@50 drops from 15.7% in the first month after training to 11.0% after six months,
  as the share of new products in purchases rises from 11% to 28%.
* **The evaluation protocol changes conclusions.** Leave-last-out, the most common protocol in papers, inflates
  NDCG@10 4-7x and swaps the top two models. It also cannot express recent popularity, which under the time-based
  split beats ItemKNN and EASE.
* **I caught a leak in my own pipeline.** Dating products by their first review let the new-arrivals model "see"
  the purchase and inflated its Recall@10 by 68% (1.8% → 3.0%). Fixed by using listing dates from product metadata.
* **Serving:** FAISS HNSW returns 99% of the exact top-100 in 0.19 ms. The full multi-stage request takes 36 ms
  (p50) / 42 ms (p95) on a laptop GPU.

![Model comparison](reports/figures/model_comparison.png)
![Staleness](reports/figures/staleness.png)

## How it works

```
purchase history ─┬─► SASRec (transformer, ID + text) ─────┐
                  ├─► Two-tower (ID + text) ─► FAISS HNSW ─┤
                  ├─► ItemKNN / recent popularity ─────────┼─► ~230 candidates ─► LightGBM LambdaRank ─► top 10
                  └─► New arrivals (MiniLM text, new only) ┘        (31 features)       (+ optional store cap)
```

| Part | Detail | Module |
|---|---|---|
| Data and split | Global time cut-offs, target = next purchase, full-catalogue ranking, listing-date availability | `data.py` |
| Baselines | Popularity (all time / 30 days), ItemKNN, EASE (closed form on GPU) | `baselines.py` |
| Two-tower | Recency-pooled user tower; item tower = ID + MLP(text) with ID dropout; full-softmax loss | `two_tower.py` |
| SASRec | Causal transformer, full-softmax cross-entropy, hybrid ID + text item table | `sasrec.py` |
| Text | MiniLM sentence embeddings of title, store, categories and features; new-arrivals retriever | `text.py` |
| Ranker | LambdaRank on retriever scores and ranks, popularity, listing age, text similarity, store/category affinity | `ranker.py` |
| Evaluation | Exact ranks, Recall/NDCG/MRR, cold vs. warm, staleness buckets, coverage, paired bootstrap | `metrics.py`, `pipeline.py` |
| Experiments | Leave-last-out vs. temporal; availability leak | `experiments.py` |
| Serving | FAISS HNSW benchmark, FastAPI, Streamlit live demo | `serving.py`, `app/` |

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate         # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or the CPU build
pip install -r requirements.txt && pip install -e .

# data (~116 MB) from the Amazon Reviews 2023 site (McAuley Lab, UCSD) into data/raw/:
#   benchmark/5core/rating_only/Video_Games.csv.gz and raw/meta_categories/meta_Video_Games.jsonl.gz

python -m nextcart.pipeline      # train + evaluate everything (~32 min on an RTX 3050 Ti)
python -m nextcart.experiments   # protocol comparison and leak check (~6 min)
python -m nextcart.serving       # FAISS and latency benchmark
python -m nextcart.report        # figures + reports/REPORT.md
pytest -q                        # 13 tests, including SASRec causality
streamlit run app/dashboard.py
```

`python -m nextcart.pipeline --quick` runs a 6-minute smoke test.

The dashboard's **Inside the model (live)** tab runs one request through the trained system and shows every
stage:
- the funnel from 25.6k products to ~200 candidates to 10, with per-stage latency;
- each retriever's own top list;
- how the ranker re-ordered the candidates;
- LightGBM SHAP contributions explaining each recommendation.

Pick a real test user, or build your own cart from the catalogue and choose a shopping date.

## Limitations

* Reviews stand in for purchases, and the dataset's 5-core filter was computed over all years.
* Price and text come from a 2023 crawl.
* One product category and one time split.
* Candidate recall (22%) caps what the ranker can reach. More or better candidates are the clearest next gain.
