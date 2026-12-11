"""NextCart dashboard.

    streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from nextcart import config  # noqa: E402
from nextcart.report import SHORT  # noqa: E402

st.set_page_config(page_title="NextCart", layout="wide")
A, F = config.ARTIFACT_DIR, config.FIGURE_DIR


@st.cache_data
def load(mtime: float):
    res = json.loads((A / "results.json").read_text())
    exp = json.loads((A / "experiments.json").read_text()) if (A / "experiments.json").exists() else None
    srv = json.loads((A / "serving_benchmark.json").read_text()) if (A / "serving_benchmark.json").exists() else None
    ranks = pd.read_parquet(A / "test_ranks.parquet")
    return res, exp, srv, ranks


@st.cache_resource
def service():
    from nextcart.serving import RecService

    return RecService()


if not (A / "results.json").exists():
    st.error("Run `python -m nextcart.pipeline` first.")
    st.stop()
res, exp, srv, ranks = load((A / "results.json").stat().st_mtime)
df = pd.DataFrame(res["test"]["models"]).set_index("key")
data = res["data"]

st.title("NextCart")
st.caption("Multi-stage recommender on real Amazon purchases (Video Games, Amazon Reviews 2023) with a leakage-free, "
           "time-based evaluation.")
tabs = st.tabs(["Overview", "Live demo", "Inside the model (live)", "Cold start & staleness", "Ranker",
                "Evaluation pitfalls", "Method"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    best = res["bootstrap"]["baseline"]
    rb = res["bootstrap"]["ranker_vs_best_single"]
    c = st.columns(4)
    c[0].metric("Ranker NDCG@10", f"{df.loc['ranker', 'ndcg@10']:.4f}", f"{rb['ndcg@10_rel_pct']:+.0f}% vs best single model")
    c[1].metric("Ranker Recall@50", f"{df.loc['ranker', 'recall@50']:.1%}", f"{rb['recall@50_rel_pct']:+.0f}% vs best single model")
    c[2].metric("New products in next purchases", f"{data['test']['cold_target_share']:.0%}")
    c[3].metric("Cold-product Recall@50 (ranker)", f"{df.loc['ranker', 'cold_recall@50']:.1%}")
    st.caption(f"Test window: {data['test']['eval_users']:,} users whose next purchase came after {data['t_test']}; "
               f"full ranking over {data['n_items']:,} products. Best single model: {SHORT[best]}.")
    st.image(str(F / "model_comparison.png"))
    t = df[df.index.isin(SHORT)].copy()
    t.index = t.index.map(SHORT)
    cols = ["recall@10", "ndcg@10", "recall@50", "warm_recall@50", "cold_recall@50", "coverage@10", "top1pct_share@10"]
    st.dataframe(t[cols].sort_values("ndcg@10", ascending=False).style.format("{:.4f}"), use_container_width=True)

# ------------------------------------------------------------------ live demo
with tabs[1]:
    st.write("Pick a test user. Each model sees only purchases made before the model's training cut-off and is asked, "
             "at the moment of the user's next purchase, for its top 10. The real next purchase is marked.")
    try:
        svc = service()
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load the serving bundle: {e}")
        st.stop()
    only = st.radio("Show users", ["any", "ranker found it in the top 10", "next purchase is a new product"], horizontal=True)
    pool = ranks
    if only.startswith("ranker"):
        pool = ranks[ranks["rank_ranker"] < 10]
    elif only.startswith("next"):
        pool = ranks[ranks["cold"]]
    pool = pool[pool["history_len"].between(3, 30)].head(400)
    labels = {int(r.user_idx): f"user {int(r.user_idx)} · {int(r.history_len)} past purchases" for r in pool.itertuples()}
    u = st.selectbox("User", list(labels), format_func=labels.get)
    row = ranks[ranks["user_idx"] == u].iloc[0]
    hist = svc.history[u]
    left, mid = st.columns([3, 2])
    with left:
        st.subheader("Purchase history")
        ts = svc.inter[(svc.inter["user_idx"] == u) & (svc.inter["ts"] < svc.cutoff)].set_index("item_idx")["ts"]
        h = pd.DataFrame([svc.item_info(i) for i in hist[::-1][:15]])
        h["date"] = pd.to_datetime(ts.reindex(h["item_idx"]).values, unit="ms").date
        st.dataframe(h[["date", "title", "store"]], hide_index=True, use_container_width=True)
    with mid:
        tgt = svc.item_info(int(row.target))
        st.subheader("Actual next purchase")
        st.markdown(f"**{tgt['title']}**  \n{tgt['store']} · "
                    f"{pd.to_datetime(row.target_ts, unit='ms').date()}" + (" · :orange[new product]" if tgt["new_item"] else ""))
        st.caption("Rank of this product per model: " + ", ".join(
            f"{SHORT[k]} #{int(row[f'rank_{k}']) + 1:,}" for k in ("ranker", "sas_text", "pop30")))
    st.divider()
    with st.container():
        cols = st.columns(3)
        for col, model in zip(cols, ["ranker", "sas_text", "pop30"]):
            out = svc.recommend(hist.tolist(), k=10, at_ms=int(row.target_ts), model=model, user_idx=int(u))
            col.markdown(f"**{SHORT[model]}**  \n<span style='color:gray;font-size:0.8em'>{out['latency_ms']:.0f} ms</span>",
                         unsafe_allow_html=True)
            for i, it in enumerate(out["items"], 1):
                mark = "✅ " if it["item_idx"] == int(row.target) else ""
                new = " 🆕" if it["new_item"] else ""
                col.markdown(f"{i}. {mark}{it['title'][:70]}{new}")
        st.caption("✅ = the product the user actually bought next · 🆕 = no training interactions (cold product)")

# ------------------------------------------------------------------ inside the model
with tabs[2]:
    from internals import render

    try:
        render(service(), ranks)
    except Exception as e:  # noqa: BLE001
        st.exception(e)

# ------------------------------------------------------------------ cold start & staleness
with tabs[3]:
    st.image(str(F / "cold_start.png"))
    st.write("ID-based models (SASRec, two-tower, EASE) cannot rank products they never saw in training. A dedicated "
             "new-arrivals retriever over text embeddings supplies them, and the ranker decides when to trust it.")
    st.image(str(F / "staleness.png"))
    st.write("The model is frozen at the training cut-off. The longer it serves, the more purchases go to products launched "
             "after training, and accuracy drops.")

# ------------------------------------------------------------------ ranker
with tabs[4]:
    st.write(f"LightGBM LambdaRank over ~{res['val']['candidates_per_user']:.0f} candidates per user from "
             f"{len(res['config']['ranker_sources'])} retrievers; trained on the validation window only. Candidate recall "
             f"on test: {res['test']['candidate_recall']:.1%}.")
    st.image(str(F / "ranker_features.png"))
    imp = pd.Series(res["ranker"]["feature_importance_gain"]).rename("share of gain").to_frame()
    st.dataframe(imp.style.format("{:.1%}"), use_container_width=True)

# ------------------------------------------------------------------ pitfalls
with tabs[5]:
    if exp:
        st.subheader("Leave-last-out vs. temporal split")
        st.image(str(F / "protocol.png"))
        st.dataframe(pd.DataFrame(exp["protocol_comparison"]), use_container_width=True)
        al = exp["availability_leak"]
        st.subheader("Availability leak caught during development")
        st.write(f"New-arrivals Recall@10 with availability from first review: **{al['first_review']['recall@10']:.2%}**; "
                 f"with listing dates: **{al['listing_date']['recall@10']:.2%}**. The first version leaked the target "
                 "for users who wrote a product's very first review.")
    else:
        st.info("Run `python -m nextcart.experiments`.")
    if srv:
        st.subheader("Serving")
        st.dataframe(pd.DataFrame(srv["faiss"]["hnsw"]), use_container_width=True)
        st.json(srv["latency_single_request"])

# ------------------------------------------------------------------ method
with tabs[6]:
    st.markdown((ROOT / "docs" / "METHOD.md").read_text(encoding="utf-8") if (ROOT / "docs" / "METHOD.md").exists()
                else "See README.md.")
