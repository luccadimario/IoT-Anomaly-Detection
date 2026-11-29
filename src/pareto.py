"""Phase 5: join metrics + costs, Pareto fronts, figures and headline tables.

python -m src.pareto     (also: make figures)
Everything is regenerated from results/*.csv; no hand-edited numbers.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import CATEGORIES, FIGURES, RESULTS, load_config  # noqa: E402
from src.models import registry  # noqa: E402

# Core families get validated categorical slots 1-3; baselines are neutral (reference only).
# Marker shape is a secondary encoding so identity is never color-alone.
STYLE = {
    "tree":    {"color": "#2a78d6", "marker": "o", "label": "Decision tree"},
    "iforest": {"color": "#eb6834", "marker": "s", "label": "Isolation Forest"},
    "ae":      {"color": "#1baf7a", "marker": "D", "label": "Autoencoder"},
    "rf":      {"color": "#8a8a85", "marker": "^", "label": "Random forest (baseline)"},
    "logreg":  {"color": "#5c5c58", "marker": "v", "label": "Logistic reg. (baseline)"},
}
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e6e5e0"
COSTS = {
    "size_kb": "Model size on disk (KB, log)",
    "lat_median_ms": "Inference latency, batch 1, median (ms/sample, log)",
    "rss_delta_mb": "Peak RAM above import baseline (MB, log)",
}
LEVELS = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85]  # best observed: A ~0.88, B ~0.63


def joined():
    m = pd.read_csv(RESULTS / "metrics.csv")
    c = pd.read_csv(RESULTS / "costs.csv").drop(columns=["family"])
    df = m.merge(c, on="model_id", how="left").merge(registry()[["model_id", "runtime"]], on="model_id", how="left")
    missing = df[df["lat_median_ms"].isna()]["model_id"].unique()
    if len(missing):
        print(f"WARNING: no cost rows for {len(missing)} models: {list(missing)[:8]} ...")
    df = df.dropna(subset=["lat_median_ms"])
    # RAM delta can be ~0 for tiny models (page granularity); floor for the log axis.
    df["rss_delta_mb"] = df["rss_delta_mb"].clip(lower=0.25)
    return df


def pareto_front(d, cost, metric):
    """Points not dominated: no other point has <= cost and >= metric with one strict."""
    d = d.sort_values([cost, metric], ascending=[True, False])
    best, keep = -np.inf, []
    for i, r in d.iterrows():
        if r[metric] > best:
            keep.append(i)
            best = r[metric]
    return d.loc[keep]


def label_points(front, metric):
    """Cheapest front point, best front point, and the cheapest front point of each family."""
    idx = [front.index[0], front[metric].idxmax()]
    idx += [f.index[0] for _, f in front.groupby("family", sort=False)]
    return front.loc[list(dict.fromkeys(idx))]


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_split(df, split, metric, metric_label, suffix=""):
    d = df[df.split == split]
    fig, axes = plt.subplots(1, len(COSTS), figsize=(16, 5), sharey=True)
    for ax, (cost, xlabel) in zip(axes, COSTS.items()):
        style_axes(ax)
        front = pareto_front(d, cost, metric)
        xs = list(front[cost]) + [d[cost].max() * 1.5]
        ax.step(xs, list(front[metric]) + [front[metric].iloc[-1]], where="post", color=INK, lw=2,
                zorder=2, label="Pareto front")
        for fam, st in STYLE.items():
            f = d[d.family == fam]
            if len(f):
                ax.scatter(f[cost], f[metric], s=46, color=st["color"], marker=st["marker"], label=st["label"],
                           edgecolors="white", linewidths=1.5, zorder=3, alpha=0.95)
        placed = []  # selective direct labels: a few front points, skipping ones that would collide
        for _, r in label_points(front, metric).iterrows():
            lx, ly = np.log10(r[cost]), r[metric]
            if any(abs(lx - px) < 0.6 and abs(ly - py) < 0.05 for px, py in placed):
                continue
            placed.append((lx, ly))
            name = r.model_id.replace(f"_{split}_", "_").removesuffix("_onnx")
            ax.annotate(name, (r[cost], r[metric]), textcoords="offset points", xytext=(4, 6), fontsize=7.5,
                        color=INK)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel, color=INK, fontsize=10)
        ax.set_ylim(min(0.0, d[metric].min()) - 0.02, 1.02)
    axes[0].set_ylabel(metric_label, color=INK, fontsize=10)
    title = {"A": "Split A: known attacks", "B": "Split B: unseen attacks (Recon, Spoofing, Mirai, Web)"}[split]
    fig.suptitle(f"{title} - {metric_label} vs. cost", color=INK, fontsize=12, x=0.01, ha="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"pareto_split{split}{suffix}.{ext}", dpi=160)
    plt.close(fig)


def headline(df, metric="recall_fpr5"):
    rows = []
    for split in ("A", "B"):
        d = df[df.split == split]
        for lvl in LEVELS:
            ok = d[d[metric] >= lvl]
            for fam in [*STYLE, "overall"]:
                f = ok if fam == "overall" else ok[ok.family == fam]
                r = {"split": split, "metric": metric, "level": lvl, "family": fam, "n_meeting": len(f)}
                for cost in COSTS:
                    if len(f):
                        b = f.sort_values([cost, metric], ascending=[True, False]).iloc[0]
                        r[f"best_by_{cost}"] = b.model_id
                        r[f"{cost}"] = round(float(b[cost]), 4)
                        r[f"{metric}@best_by_{cost}"] = round(float(b[metric]), 4)
                    else:
                        r[f"best_by_{cost}"] = "none"
                rows.append(r)
    return pd.DataFrame(rows)


def per_category_table(df):
    """Split B per-category recall at FPR 5% for the best (by B recall) model of each family,
    plus the smallest model of each family meeting recall >= 0.90 on split A."""
    pc = pd.read_csv(RESULTS / "per_category.csv")
    pc = pc[(pc.split == "B") & (np.isclose(pc.fpr_target, 0.05))]
    b = df[df.split == "B"]
    pick = []
    for fam in STYLE:
        f = b[b.family == fam]
        if len(f):
            pick.append((fam, "best recall on B", f.sort_values("recall_fpr5", ascending=False).iloc[0].model_id))
            a = df[(df.split == "A") & (df.family == fam) & (df.recall_fpr5 >= 0.90)]
            if len(a):
                mid = a.sort_values("size_kb").iloc[0].model_id
                mid_b = mid.replace("_A_", "_B_") if fam in ("tree", "rf", "logreg") else mid
                pick.append((fam, "smallest >=0.90 on A", mid_b))
    out = []
    for fam, why, mid in pick:
        r = {"family": fam, "selection": why, "model_id": mid}
        sub = pc[pc.model_id == mid].set_index("category")["recall"]
        for c in CATEGORIES:
            if c in sub:
                r[c] = round(float(sub[c]), 4)
        bb = b[b.model_id == mid]
        r["overall_recall_fpr5"] = round(float(bb.recall_fpr5.iloc[0]), 4) if len(bb) else None
        out.append(r)
    return pd.DataFrame(out)


RAM_BUDGETS_MB = [4, 10, 16]   # model-attributable RAM (peak RSS above import baseline)
LAT_BUDGET_MS = 1.0            # per-flow latency budget at the capped clock


def budget_table(df, metric="recall_fpr5"):
    """Simulated constrained device: latency re-measured at a 1.5 GHz clock cap (costs_budget.csv);
    RAM budgets applied to measured peak RSS (cgroup caps are not enforceable for user sessions here)."""
    p = RESULTS / "costs_budget.csv"
    if not p.exists():
        return pd.DataFrame()
    b = pd.read_csv(p)[["model_id", "status", "lat_median_ms", "rss_delta_mb"]].rename(
        columns={"lat_median_ms": "lat_budget_ms", "rss_delta_mb": "rss_delta_budget_mb"})
    d = df.merge(b, on="model_id", how="inner")
    d = d[d.status == "ok"]
    rows = []
    for split in ("A", "B"):
        for ram in RAM_BUDGETS_MB:
            ok = d[(d.split == split) & (d.rss_delta_budget_mb <= ram) & (d.lat_budget_ms <= LAT_BUDGET_MS)]
            for fam in [*STYLE, "overall"]:
                f = ok if fam == "overall" else ok[ok.family == fam]
                r = {"split": split, "ram_budget_mb": ram, "lat_budget_ms": LAT_BUDGET_MS, "family": fam,
                     "n_fitting": len(f)}
                if len(f):
                    t = f.sort_values(metric, ascending=False).iloc[0]
                    r.update({"best_model": t.model_id, metric: round(float(t[metric]), 4),
                              "lat_budget_ms_model": round(float(t.lat_budget_ms), 4),
                              "rss_delta_budget_mb": round(float(t.rss_delta_budget_mb), 2),
                              "size_kb": round(float(t.size_kb), 2)})
                rows.append(r)
    d["slowdown_vs_2400mhz"] = d.lat_budget_ms / d.lat_median_ms
    d.groupby("family").slowdown_vs_2400mhz.median().round(3).to_csv(RESULTS / "budget_slowdown.csv")
    return pd.DataFrame(rows)


def main():
    full = joined()
    full.to_csv(RESULTS / "joined.csv", index=False)
    # Primary view: everything as deployed in onnxruntime. Secondary: native scikit-learn (+ AE, ONNX-only).
    df = full[full.runtime == "onnx"]
    native = full[(full.runtime == "sklearn") | (full.family == "ae")]
    for split in ("A", "B"):
        if (df.split == split).any():
            plot_split(df, split, "recall_fpr5", "Detection rate @ FPR 5%")
            plot_split(df, split, "recall_fpr1", "Detection rate @ FPR 1%", suffix="_fpr1")
            plot_split(native, split, "recall_fpr5", "Detection rate @ FPR 5% (native scikit-learn)",
                       suffix="_sklearn")
    headline(native).to_csv(RESULTS / "headline_sklearn.csv", index=False)
    h = headline(df)
    h.to_csv(RESULTS / "headline.csv", index=False)
    h1 = headline(df, "recall_fpr1")
    h1.to_csv(RESULTS / "headline_fpr1.csv", index=False)
    bt = budget_table(full)
    if len(bt):
        bt.to_csv(RESULTS / "budget_summary.csv", index=False)
        print("Simulated budget (1.5 GHz, latency <= 1 ms), best fitting model:")
        print(bt[bt.family == "overall"].to_string(index=False))
    pct = per_category_table(df)
    pct.to_csv(RESULTS / "splitB_per_category.csv", index=False)
    show = h[h.family == "overall"].reindex(columns=["split", "level", "n_meeting", "best_by_size_kb", "size_kb",
                                     "best_by_lat_median_ms", "lat_median_ms"])
    print("Smallest/fastest configuration meeting detection rate @ FPR5 >= level (overall):")
    print(show.to_string(index=False))
    print("\nSplit B per-category recall @ FPR 5%:")
    print(pct.to_string(index=False))
    print(f"\nfigures -> {FIGURES}")


if __name__ == "__main__":
    main()
