"""'Inside the model' dashboard tab: one live request through every stage of NextCart."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nextcart.report import SHORT

BLUE, RED, TEXT_2 = "#257de0", "#ec4647", "#59636e"
SIMPLE = {
    "pop_all": "Popularity", "pop_7": "Popularity", "pop_30": "Popularity",
    "age_days": "Freshness (launch date)", "is_cold": "Freshness (launch date)",
    "days_since_listed": "Freshness (launch date)",
    "mean_rating": "Average rating", "price": "Price",
    "hist_len": "User activity", "days_since_last": "User activity",
    "text_sim_last": "Text similarity", "text_sim_profile": "Text similarity",
    "same_store_last": "Same store / category as history", "same_cat_last": "Same store / category as history",
    "hist_store_share": "Same store / category as history", "hist_cat_share": "Same store / category as history",
    "model_age_days": "Model age",
}


def group_of(feature: str) -> str:
    for p in ("score_", "rank_"):
        if feature.startswith(p):
            key = feature[len(p):]
            return "Text similarity" if key == "text" else f"{SHORT.get(key, key)} says"
    return SIMPLE.get(feature, feature)


def _mark(item: dict, target: int | None, n: int = 60) -> str:
    t = item["title"] if len(item["title"]) <= n else item["title"][: n - 1].rstrip() + "…"
    return ("✅ " if target is not None and item["item_idx"] == target else "") + t + (
        " 🆕" if item["new_item"] else "")


def _contrib_chart(contrib: dict) -> go.Figure:
    s = pd.Series({k: v for k, v in contrib.items() if k != "(baseline)"})
    g = s.groupby(s.index.map(group_of)).sum()
    g = g[g.abs() > 1e-4].sort_values()
    fig = go.Figure(go.Bar(x=g.values, y=g.index, orientation="h",
                           marker_color=[BLUE if v > 0 else RED for v in g.values],
                           text=[f"{v:+.2f}" for v in g.values], textposition="outside", cliponaxis=False))
    fig.update_layout(height=40 + 32 * len(g), margin=dict(l=10, r=40, t=10, b=30), template="plotly_white",
                      xaxis_title="push on the ranking score (blue = up, red = down)", font=dict(size=12),
                      xaxis=dict(zeroline=True, zerolinecolor="#a7b0b9"))
    return fig


def _pick_input(svc, ranks):
    mode = st.radio("Input", ["A real test user", "Build your own cart"], horizontal=True, key="ins_mode")
    if mode == "A real test user":
        pool = ranks[ranks["history_len"].between(3, 30)]
        pool = pd.concat([pool[pool["rank_ranker"] < 10].head(150), pool[pool["rank_ranker"] >= 10].head(150)])
        labels = {int(r.user_idx): f"user {int(r.user_idx)} · {int(r.history_len)} past purchases · real next purchase "
                                   f"ranked #{int(r.rank_ranker) + 1:,} by the ranker" for r in pool.itertuples()}
        u = st.selectbox("Test user", list(labels), format_func=labels.get, key="ins_user")
        row = ranks[ranks["user_idx"] == u].iloc[0]
        return svc.history[u].tolist(), int(row.target_ts), int(u), int(row.target)

    st.caption("Search the catalogue, add a few products to a cart and pick a date. The model treats the cart as your "
               "purchase history, newest last.")
    if "cart" not in st.session_state:
        st.session_state.cart = []
    items = svc.items
    c1, c2 = st.columns([3, 1])
    q = c1.text_input("Search products", value="", placeholder="e.g. zelda, ps5, racing wheel", key="ins_q")
    if q.strip():
        hit = items[items["title"].str.contains(q.strip(), case=False, regex=False, na=False)]
        hit = hit.iloc[svc.ranker.feats.pop_all[hit.index.to_numpy()].argsort()[::-1][:40]] if len(hit) else hit
        if len(hit):
            pick = c1.selectbox("Matches (most bought first)", list(hit.index),
                                format_func=lambda i: f"{items.at[i, 'title'][:90]} · {items.at[i, 'store']}",
                                key="ins_pick")
            if c2.button("Add to cart", use_container_width=True) and pick not in st.session_state.cart:
                st.session_state.cart.append(int(pick))
        else:
            c1.info("No product matches.")
    if c2.button("Clear cart", use_container_width=True):
        st.session_state.cart = []
    cutoff = pd.to_datetime(svc.cutoff, unit="ms").date()
    day = c2.date_input("Shopping date", value=cutoff + dt.timedelta(days=30), min_value=cutoff,
                        max_value=dt.date(2023, 9, 30), key="ins_day")
    if not st.session_state.cart:
        st.info("Cart is empty: add at least one product.")
        return None
    st.markdown("**Cart (history):** " + " → ".join(f"{items.at[i, 'title'][:40]}" for i in st.session_state.cart))
    at = int(pd.Timestamp(day).value // 1_000_000)
    return list(st.session_state.cart), at, -1, None


def render(svc, ranks):
    st.write("One request, every stage. The same trained models that produced the test results run live here: six "
             "retrievers propose candidates, the LightGBM ranker scores them, and the ranker's own feature "
             "contributions show why each product ended up where it did.")
    got = _pick_input(svc, ranks)
    if got is None:
        return
    history, at, user_idx, target = got
    e = svc.explain(history, at_ms=at, user_idx=user_idx, k=10)
    when = pd.to_datetime(at, unit="ms").date()

    # ① funnel
    st.subheader("① The funnel")
    f, lat = e["funnel"], e["latency_ms"]
    c = st.columns(4)
    c[0].metric("Catalogue", f"{f['catalogue']:,}")
    c[1].metric("Allowed", f"{f['allowed']:,}", help="Not already bought by this user and already listed on "
                f"{when} (listing date from product metadata).")
    c[2].metric("Candidates", f"{f['candidates']:,}", help="Union of the retrievers' top lists, duplicates removed.")
    c[3].metric("Shown", f"{f['final']}")
    st.caption(f"Request time: retrieval {lat['retrieval']:.0f} ms · features {lat['features']:.0f} ms · LightGBM "
               f"{lat['ranking']:.0f} ms · total {lat['total']:.0f} ms. Model trained on data up to "
               f"{pd.to_datetime(svc.cutoff, unit='ms').date()}, asked on {when}.")
    if target is not None:
        r = e["candidate_rank"].get(target)
        tgt = svc.item_info(target)
        if r is None:
            st.warning(f"Real next purchase: **{tgt['title'][:80]}**. No retriever proposed it, so the ranker never saw "
                       "it (a retrieval miss, which happens for 78% of test users).")
        else:
            st.success(f"Real next purchase: **{tgt['title'][:80]}**. It was a candidate, and the ranker put it at "
                       f"**#{r}** of {f['candidates']}.")

    # ② retrievers
    st.subheader("② Stage 1: what each retriever proposes")
    src = {k: v for k, v in e["sources"].items() if v["n_candidates"] > 0}
    keys = list(src)
    for start in range(0, len(keys), 3):
        cols = st.columns(3, border=True)
        for col, key in zip(cols, keys[start:start + 3]):
            v = src[key]
            col.markdown(f"**{SHORT.get(key, key)}**")
            col.caption(f"sends its top {v['n_candidates']} · {v['unique']} only it found · {v['latency_ms']:.0f} ms")
            col.markdown("\n".join(f"{i}. {_mark(it, target, 48)}" for i, it in enumerate(v["top"][:5], 1)))
    st.caption("Text similarity (MiniLM) proposes nothing itself; its score is a ranker feature. "
               "✅ = real next purchase · 🆕 = product with no training purchases.")

    # ③ ranker
    st.subheader(f"③ Stage 2: the ranker re-orders {f['candidates']} candidates")
    rows = []
    for it in e["final"]:
        best = min(it["found_by"], key=lambda x: x[1]) if it["found_by"] else None
        rows.append({
            "#": it["final_rank"], "product": _mark(it, target), "ranker score": round(it["score"], 3),
            "best position in a retriever": f"#{best[1] + 1} in {SHORT.get(best[0], best[0])}" if best else "-",
            "proposed by": len(it["found_by"]),
            "biggest reason": group_of(max((kv for kv in it["contributions"].items() if kv[0] != "(baseline)"),
                                           key=lambda kv: kv[1])[0]),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("'Best position in a retriever' vs. '#' shows how far the ranker moved a product: an item that no "
               "retriever had in its top 10 can still come first when several weaker signals agree.")

    # ④ why
    st.subheader("④ Why is this product here?")
    opts = {it["final_rank"]: it for it in e["final"]}
    k = st.selectbox("Product", list(opts), format_func=lambda i: f"#{i} {opts[i]['title'][:80]}", key="ins_why")
    it = opts[k]
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(_contrib_chart(it["contributions"]), use_container_width=True)
        st.caption(f"LightGBM feature contributions (SHAP values), grouped. They add up to the ranker score "
                   f"{it['score']:.3f} together with the baseline {it['contributions']['(baseline)']:.3f}.")
    with right:
        cdf = pd.DataFrame({"feature": list(it["features"]), "value": list(it["features"].values()),
                            "push": [it["contributions"][f] for f in it["features"]]})
        cdf = cdf.reindex(cdf["push"].abs().sort_values(ascending=False).index).head(12)
        cdf["value"] = cdf["value"].map(lambda v: "missing" if np.isnan(v) else f"{v:,.3g}")
        cdf["push"] = cdf["push"].map(lambda v: f"{v:+.3f}")
        st.dataframe(cdf, hide_index=True, use_container_width=True)
        st.caption("rank_* = position in that retriever's list (0 = first) · age_days = days since first purchase "
                   "· hist_store_share = share of the user's history from the same store.")
