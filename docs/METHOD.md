# NextCart: method

## Problem

Given a customer's purchase history, rank the whole catalogue so that the product they buy next is near the top.
The data is Amazon Reviews 2023, Video_Games 5-core: about 95k users, 25.6k products and 815k purchases with
reviews (a review is used as evidence of a purchase).

## Evaluation protocol

Most recommender papers use leave-last-out: each user's last item is the test item, and everything else is
training data. That lets a model train on other users' behaviour from *after* the moment it is asked to predict,
and it has no notion of "now". NextCart uses a global temporal protocol instead:

| Choice | What it does |
|---|---|
| Two cut-offs, T_val < T_test | Every training interaction happened before every evaluated purchase. |
| Target = first purchase after the cut-off | The "next purchase" question a live system answers. |
| Full ranking over all 25.6k products | No sampled negatives; sampled metrics can reorder models (Krichene & Rendle, 2020). |
| Catalogue availability | At prediction time only products already listed can be recommended. Listing dates come from product metadata, not from reviews (see the leak below). |
| Ranker trained on the validation window only | Retrievers are re-fit before the test window and the ranker is applied unchanged. |
| Paired bootstrap over users | Every model comparison on the test window has a 95% interval. |

About a quarter of next purchases are products with no interactions before the cut-off (cold products), and the
share grows the longer a model serves without retraining.

## Stage 1: candidate retrieval

| Retriever | Idea |
|---|---|
| Popularity, last 30 days | Strong baseline under a temporal split; trends dominate games. |
| ItemKNN | Cosine item-item similarity with recency-decayed history. |
| EASE (Steck, 2019) | Closed-form item-item linear model (top 12k items, inverted on the GPU). |
| Two-tower | User tower = learned recency pooling + MLP; item tower = ID embedding + MLP(MiniLM text embedding), trained with ID dropout so text alone gives usable vectors for new products. Full-softmax loss over the catalogue. Served with FAISS HNSW. |
| SASRec (Kang & McAuley, 2018) | Causal transformer over the purchase sequence, trained with full-softmax cross-entropy (Klenitskiy & Vasilev, 2023), with optional ID + text item embeddings. |
| New arrivals | Text similarity between the user's recent purchases and products that have no training interactions. |

## Stage 2: LightGBM LambdaRank

About 300 candidates per user (union of the retrievers' top lists). Features:

* each retriever's score and full-catalogue rank;
* popularity over 7 days, 30 days and all time, mean rating, price;
* days since listing at request time; model age;
* text similarity to the last purchase and to the recent-history profile;
* same store or category as the last purchase; share of history from the same store or category.

Item statistics use only interactions before the cut-off. Aggregates in the metadata (average rating, rating
count) are not used, because they include future reviews.

## Stage 3: re-ranking

An optional greedy constraint caps any one store at two of the top-10 slots and reports the accuracy cost.

## Pitfalls checked

* **Availability leak.** The first version dated each product by its first review. For users who wrote a
  product's very first review, the product "appeared" exactly when they bought it, which pointed the
  new-arrivals retriever at the answer and inflated its score. Listing dates from metadata fix this.
* **SASRec causality.** A unit test checks that changing a later item never changes earlier outputs.
* **Protocol sensitivity.** The same models are evaluated under leave-last-out, and their ranking changes.
