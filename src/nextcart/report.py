"""Figures and reports/REPORT.md from the pipeline, experiment and serving outputs.

    python -m nextcart.report
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, NEUTRAL = "#1f2328", "#59636e", "#e3e6ea", "#a7b0b9"
COLOR = {"ranker": SERIES[0], "sas_text": SERIES[1], "pop30": SERIES[2], "new": SERIES[3]}
SHORT = {
    "pop_all": "Popularity (all time)", "pop30": "Popularity (last 30 days)", "itemknn": "ItemKNN", "ease": "EASE",
    "text": "Text similarity", "new": "New arrivals (text)", "tt_id": "Two-tower, ID only",
    "tt_text": "Two-tower, text only", "tt": "Two-tower, ID + text", "sas": "SASRec",
    "sas_text": "SASRec, ID + text", "ranker": "Multi-stage ranker", "ranker_div": "Ranker + diversity",
}
BUCKETS = [(0, 30), (30, 90), (90, 180), (180, 10_000)]
BUCKET_LABEL = ["0-30", "30-90", "90-180", "180+"]


def _style(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, title, subtitle=None):
    fig.text(0.02, 0.97, title, fontsize=11.5, fontweight="bold", color=TEXT, va="top")
    if subtitle:
        fig.text(0.02, 0.91, subtitle, fontsize=8.5, color=TEXT_2, va="top")


def ci(ranks: np.ndarray, k: int, metric: str, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = (ranks < k).astype(float) if metric == "recall" else np.where(ranks < k, 1 / np.log2(ranks + 2), 0.0)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    m = v[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------------------------------- figures
def fig_models(df: pd.DataFrame, ranks: pd.DataFrame, path):
    d = df[df["key"].isin(SHORT)].sort_values("ndcg@10")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.11, wspace=0.08)
    y = np.arange(len(d))
    for ax, (metric, k, label) in zip(axes, [("ndcg", 10, "NDCG@10"), ("recall", 50, "Recall@50")]):
        vals = d[f"{metric}@{k}"].to_numpy()
        lo_hi = np.array([ci(ranks[f"rank_{key}"].to_numpy(), k, metric) for key in d["key"]])
        colors = [COLOR.get(key, NEUTRAL) if key in ("ranker",) else NEUTRAL for key in d["key"]]
        ax.barh(y, vals, color=colors, height=0.62)
        ax.errorbar(vals, y, xerr=[vals - lo_hi[:, 0], lo_hi[:, 1] - vals], fmt="none", ecolor=TEXT_2, lw=0.9, capsize=1.5)
        for yi, v, hi in zip(y, vals, lo_hi[:, 1]):
            ax.text(hi + vals.max() * 0.025, yi, f"{v * 100:.1f}%" if metric == "recall" else f"{v:.3f}",
                    va="center", fontsize=7.5, color=TEXT)
        ax.set_title(label, fontsize=9, color=TEXT, loc="left")
        ax.set_xlim(0, lo_hi[:, 1].max() * 1.2)
        _style(ax)
    axes[0].set_yticks(y, [SHORT[k] for k in d["key"]], fontsize=8, color=TEXT)
    _title(fig, "Test window: every model vs. the multi-stage ranker",
           f"{len(ranks):,} users, full ranking over {df.attrs.get('n_items', 25612):,} items, 95% bootstrap intervals")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_cold(df: pd.DataFrame, path):
    keys = ["pop30", "ease", "sas", "tt_id", "tt_text", "tt", "sas_text", "new", "ranker"]
    d = df.set_index("key").loc[[k for k in keys if k in set(df["key"])]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.subplots_adjust(left=0.22, right=0.96, top=0.78, bottom=0.12)
    y = np.arange(len(d))[::-1]
    for yi, (key, r) in zip(y, d.iterrows()):
        ax.plot([r["cold_recall@50"], r["warm_recall@50"]], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(d["warm_recall@50"], y, color=SERIES[0], s=36, zorder=2, label="Products seen in training (warm)")
    ax.scatter(d["cold_recall@50"], y, color=SERIES[1], s=36, zorder=2, label="New products (cold)")
    ax.set_yticks(y, [SHORT[k] for k in d.index], fontsize=8, color=TEXT)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Recall@50", fontsize=8, color=TEXT_2)
    _style(ax)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.3, 1.0))
    share = df["cold_share"].iloc[0]
    _title(fig, f"Cold start: {share:.0%} of next purchases are products no ID model has seen")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_staleness(ranks: pd.DataFrame, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.15, wspace=0.28)
    d = ranks["delay_days"].to_numpy()
    x = np.arange(len(BUCKETS))
    for key in ("ranker", "sas_text", "pop30"):
        vals = [(ranks.loc[(d >= lo) & (d < hi), f"rank_{key}"] < 50).mean() for lo, hi in BUCKETS]
        a1.plot(x, vals, marker="o", color=COLOR[key], lw=2, ms=5, label=SHORT[key])
    a1.set_xticks(x, BUCKET_LABEL)
    a1.set_xlabel("Days since the model was trained", fontsize=8, color=TEXT_2)
    a1.set_ylabel("Recall@50", fontsize=8, color=TEXT_2)
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.set_ylim(0, None)
    a1.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    _style(a1, "y")
    cold = [ranks.loc[(d >= lo) & (d < hi), "cold"].mean() for lo, hi in BUCKETS]
    a2.bar(x, cold, color=SERIES[1], width=0.6)
    for xi, v in zip(x, cold):
        a2.text(xi, v + 0.01, f"{v:.0%}", ha="center", fontsize=7.5, color=TEXT)
    a2.set_xticks(x, BUCKET_LABEL)
    a2.set_xlabel("Days since the model was trained", fontsize=8, color=TEXT_2)
    a2.set_title("Next purchases that are new products", fontsize=8.5, color=TEXT, loc="left")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _style(a2, "y")
    _title(fig, "Models go stale: accuracy falls as new products arrive")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_features(imp: dict, path, top: int = 15):
    s = pd.Series(imp).sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    fig.subplots_adjust(left=0.3, right=0.95, top=0.86, bottom=0.1)
    ax.barh(np.arange(len(s)), s.values, color=SERIES[0], height=0.62)
    ax.set_yticks(np.arange(len(s)), s.index, fontsize=8, color=TEXT)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Share of total split gain", fontsize=8, color=TEXT_2)
    _style(ax)
    _title(fig, f"LightGBM ranker: top {top} features by gain")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_protocol(pc: pd.DataFrame, path):
    d = pc.dropna(subset=["rank_loo", "rank_temporal"])
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    fig.subplots_adjust(left=0.3, right=0.68, top=0.76, bottom=0.12)
    for _, r in pc[pc["rank_loo"].isna()].iterrows():  # models that leave-last-out cannot express
        ax.plot([1], [r["rank_temporal"]], color=SERIES[2], marker="o", ms=5)
        ax.text(1.05, r["rank_temporal"], f"#{int(r['rank_temporal'])}  {SHORT.get(r['key'], r['key'])}", ha="left",
                va="center", fontsize=8, color=TEXT)
        fig.text(0.02, 0.02, f"{SHORT.get(r['key'], r['key'])} has no meaning under leave-last-out (no shared 'now'),\n"
                 "yet it beats ItemKNN and EASE under the temporal split.", fontsize=7.5, color=TEXT_2)
    for _, r in d.iterrows():
        col = SERIES[2] if r["key"].startswith("pop") else (SERIES[1] if r["key"] == "sas" else NEUTRAL)
        ax.plot([0, 1], [r["rank_loo"], r["rank_temporal"]], color=col, lw=2, marker="o", ms=5)
        ax.text(-0.05, r["rank_loo"], f"{SHORT.get(r['key'], r['key'])}  #{int(r['rank_loo'])}", ha="right",
                va="center", fontsize=8, color=TEXT)
        ax.text(1.05, r["rank_temporal"], f"#{int(r['rank_temporal'])}  {SHORT.get(r['key'], r['key'])}", ha="left",
                va="center", fontsize=8, color=TEXT)
    ax.set_xlim(-0.05, 1.05)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_ylim(max(pc["rank_temporal"].max(), d["rank_loo"].max()) + 0.4, 0.2)
    ax.text(0, 0.35, "Leave-last-out", ha="center", fontsize=8.5, color=TEXT_2, fontweight="bold")
    ax.text(1, 0.35, "Temporal (ours)", ha="center", fontsize=8.5, color=TEXT_2, fontweight="bold")
    _title(fig, "The evaluation protocol changes which model wins", "Rank by NDCG@10 (1 = best)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- report
def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(out)


def pct(v, d=1):
    return "" if pd.isna(v) else f"{100 * v:.{d}f}%"


def write_report() -> None:
    A = config.ARTIFACT_DIR
    res = json.loads((A / "results.json").read_text())
    exp = json.loads((A / "experiments.json").read_text()) if (A / "experiments.json").exists() else None
    srv = json.loads((A / "serving_benchmark.json").read_text()) if (A / "serving_benchmark.json").exists() else None
    ranks = pd.read_parquet(A / "test_ranks.parquet")
    df = pd.DataFrame(res["test"]["models"])
    df.attrs["n_items"] = res["data"]["n_items"]
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    F = config.FIGURE_DIR
    fig_models(df, ranks, F / "model_comparison.png")
    fig_cold(df, F / "cold_start.png")
    fig_staleness(ranks, F / "staleness.png")
    fig_features(res["ranker"]["feature_importance_gain"], F / "ranker_features.png")
    if exp:
        fig_protocol(pd.DataFrame(exp["protocol_comparison"]), F / "protocol.png")

    data, bs = res["data"], res["bootstrap"]
    r = df.set_index("key")
    best = bs["baseline"]
    rb = bs["ranker_vs_best_single"]
    table = df[df["key"].isin(SHORT)].copy()
    table["Model"] = table["key"].map(SHORT)
    table = table.sort_values("ndcg@10", ascending=False)
    t = pd.DataFrame({
        "Model": table["Model"],
        "Recall@10": table["recall@10"].map(pct), "NDCG@10": table["ndcg@10"].map(lambda v: f"{v:.4f}"),
        "Recall@50": table["recall@50"].map(pct), "Warm R@50": table["warm_recall@50"].map(pct),
        "Cold R@50": table["cold_recall@50"].map(pct), "Coverage@10": table["coverage@10"].map(pct),
        "Top-1% share@10": table["top1pct_share@10"].map(pct, d=0),
    })
    lines = [
        "# NextCart: results",
        "",
        "_Generated by `python -m nextcart.report` from `artifacts/`. Data: Amazon Reviews 2023, Video_Games 5-core "
        "(real purchases with reviews)._",
        "",
        "## Setup",
        "",
        f"* {data['n_users']:,} users, {data['n_items']:,} products, {data['n_interactions']:,} interactions.",
        f"* Global temporal split: training data before **{data['t_val']}** (validation) / **{data['t_test']}** (test). "
        "Target = each user's next purchase after the cut-off; full ranking over the whole catalogue (no sampled negatives); "
        "only products already listed at prediction time can be recommended.",
        f"* Test: {data['test']['eval_users']:,} users; **{data['test']['cold_target_share']:.0%} of their next purchases are "
        "products with no training interactions** (cold).",
        "* The ranker is trained on the validation window only; retrievers are re-fit before the test window.",
        "",
        "## Headline",
        "",
        f"* **Multi-stage ranker: Recall@10 {pct(r.loc['ranker', 'recall@10'])}, NDCG@10 {r.loc['ranker', 'ndcg@10']:.4f}, "
        f"Recall@50 {pct(r.loc['ranker', 'recall@50'])}.**",
        f"* Best single model ({SHORT[best]}): Recall@10 {pct(r.loc[best, 'recall@10'])}, NDCG@10 {r.loc[best, 'ndcg@10']:.4f}. "
        f"Ranker gain: NDCG@10 {rb['ndcg@10_rel_pct']:+.0f}% (95% CI of the difference "
        f"{rb['ndcg@10_ci'][0]:+.4f} to {rb['ndcg@10_ci'][1]:+.4f}), Recall@50 {rb['recall@50_rel_pct']:+.0f}% "
        f"(CI {rb['recall@50_ci'][0] * 100:+.1f} to {rb['recall@50_ci'][1] * 100:+.1f} points). Paired bootstrap over users.",
        f"* Cold products: the ranker reaches Recall@50 {pct(r.loc['ranker', 'cold_recall@50'])} on new products, where "
        "every ID-based model is near zero.",
        f"* Candidate generation covers the true next purchase for {res['test']['candidate_recall']:.1%} of test users "
        f"(~{res['val']['candidates_per_user']:.0f} candidates per user).",
        "",
        "![models](figures/model_comparison.png)",
        "",
        "## All models (test window)",
        "",
        md_table(t),
        "",
        "Coverage@10 = share of the catalogue that appears in anyone's top 10. Top-1% share = how many recommendations "
        "come from the 1% most popular products.",
        "",
        "## Cold start",
        "",
        "![cold](figures/cold_start.png)",
        "",
        f"* Hybrid item embeddings (ID + MiniLM text, with ID dropout) barely help ID models on cold products "
        f"(SASRec + text: {pct(r.loc['sas_text', 'cold_recall@50'])}). Their scores for new products have no popularity "
        "signal, so new products never reach the top.",
        f"* Adding text to SASRec does not significantly help overall either: NDCG@10 "
        f"{bs['sas_text_vs_sas']['ndcg@10_diff']:+.4f} (95% CI {bs['sas_text_vs_sas']['ndcg@10_ci'][0]:+.4f} to "
        f"{bs['sas_text_vs_sas']['ndcg@10_ci'][1]:+.4f}).",
        f"* A dedicated **new-arrivals** retriever (text similarity, cold products only) gets {pct(r.loc['new', 'cold_recall@50'])} "
        "cold Recall@50. The ranker learns when to trust it from features such as days since listing.",
        "",
        "## Model staleness",
        "",
        "![staleness](figures/staleness.png)",
        "",
        "The model is frozen at the cut-off and serves until the purchase. Accuracy falls with model age while the share "
        "of new products in purchases rises (other drift, such as changing trends, adds to it). This argues for frequent "
        "retraining, or at least a daily refresh of the new-arrivals and popularity sources.",
        "",
        "## Ranker",
        "",
        f"LightGBM LambdaRank, {res['ranker']['n_features']} features, best iteration {res['ranker']['best_iteration']} "
        "(early stopping on 20% of validation users).",
        "",
        "![features](figures/ranker_features.png)",
        "",
        "### Diversity re-ranking (negative result)",
        "",
        f"Capping any store at two of the top-10 slots costs Recall@10 ({pct(r.loc['ranker', 'recall@10'])} to "
        f"{pct(r.loc['ranker_div', 'recall@10'])}) and does not raise catalogue coverage ({pct(r.loc['ranker', 'coverage@10'])} "
        f"to {pct(r.loc['ranker_div', 'coverage@10'])}); the share of recommendations from the top 1% of products is unchanged. A store "
        "cap is the wrong lever here; an explicit popularity penalty or exposure constraint would be the next thing to test.",
        "",
    ]
    if exp:
        al = exp["availability_leak"]
        pc = pd.DataFrame(exp["protocol_comparison"])
        pct_tab = pd.DataFrame({
            "Model": pc["key"].map(SHORT),
            "NDCG@10, leave-last-out": pc["ndcg@10_loo"].map(lambda v: "" if pd.isna(v) else f"{v:.4f}"),
            "Rank (LOO)": pc["rank_loo"].map(lambda v: "" if pd.isna(v) else int(v)),
            "NDCG@10, temporal": pc["ndcg@10_temporal"].map(lambda v: f"{v:.4f}"),
            "Rank (temporal)": pc["rank_temporal"].map(lambda v: int(v)),
        })
        lines += [
            "## Evaluation pitfalls measured",
            "",
            "### 1. Leave-last-out vs. temporal split",
            "",
            md_table(pct_tab),
            "",
            "![protocol](figures/protocol.png)",
            "",
            "Leave-last-out trains on other users' future interactions. It inflates every NDCG@10 by 4-7x, swaps the top two "
            "models, and cannot express recent popularity at all, although under the temporal split recent popularity "
            "beats ItemKNN and EASE.",
            "",
            "### 2. Availability leak (caught during development)",
            "",
            f"* If product availability is taken from the first review, the new-arrivals retriever scores Recall@10 "
            f"{pct(al['first_review']['recall@10'])}; with listing dates from product metadata it scores "
            f"{pct(al['listing_date']['recall@10'])}.",
            f"* Cause: for {al['first_review']['target_available_at_its_own_review']:.1%} of test users the target product "
            "'appears' at the moment of their own review, which tells the model which new product they bought. With "
            f"listing dates this drops to {al['listing_date']['target_available_at_its_own_review']:.1%}.",
            "",
        ]
    if srv:
        h = pd.DataFrame(srv["faiss"]["hnsw"])
        lat = srv["latency_single_request"]
        lines += [
            "## Serving",
            "",
            f"* FAISS over {srv['faiss']['n_items']:,} two-tower item vectors: exact search "
            f"{srv['faiss']['exact_ms_per_query']:.2f} ms/query; HNSW:",
            "",
            md_table(pd.DataFrame({"efSearch": h["efSearch"], "ms/query": h["ms_per_query"].map(lambda v: f"{v:.3f}"),
                                   "Recall of exact top-100": h["recall_vs_exact"].map(pct)})),
            "",
            "* End-to-end latency for one request (laptop, RTX 3050 Ti): "
            + ", ".join(f"{SHORT.get(k, k)} p50 {v['p50_ms']:.0f} ms / p95 {v['p95_ms']:.0f} ms" for k, v in lat.items()) + ".",
            "",
        ]
    lines += [
        "## Limitations",
        "",
        "* 5-core filtering was applied by the dataset authors over the full time range, so it uses future information "
        "about which users and products stay active. This affects all models equally.",
        "* Reviews are a proxy for purchases: only purchases that were reviewed are observed.",
        "* Product price and text come from a 2023 crawl, not from the time of each prediction.",
        "* One category and one time split; results on other categories may differ.",
    ]
    (config.REPORT_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", config.REPORT_DIR / "REPORT.md")


if __name__ == "__main__":
    write_report()
