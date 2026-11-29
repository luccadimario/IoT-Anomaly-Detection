"""Presentation diagrams: the window-size artefact and the split A/B layout.

python -m src.diagrams     (also run by: make figures)
Numbers are read from data/processed/*.parquet and results/*.csv, not hard-coded.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from src.common import FIGURES, PROCESSED, RESULTS  # noqa: E402
from src.pareto import GRID, INK, MUTED, style_axes  # noqa: E402

BLUE, ORANGE, NEUTRAL = "#2a78d6", "#eb6834", "#b9b8b1"
SEEN, UNSEEN = ["DDoS", "DoS", "BruteForce"], ["Recon", "Spoofing", "Mirai", "Web"]
ORDER = ["Benign", *SEEN, *UNSEEN]


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=170)
    plt.close(fig)


def box(ax, x, y, w, h, text, face, edge, color=INK, size=10, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015", facecolor=face,
                                edgecolor=edge, linewidth=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight)


def artifact_diagram():
    df = pd.concat([pd.read_parquet(PROCESSED / f"splitA_{p}.parquet", columns=["Number", "category"])
                    for p in ("train", "val", "test")])
    abl = pd.read_csv(RESULTS / "ablation_artifacts.csv")
    imp = abl[abl.features == "with_artifacts"].groupby("split").artifact_importance.agg(["min", "max"])

    fig = plt.figure(figsize=(14, 5.6))
    fig.suptitle("A trap in the data: the extraction window size gives away the attack type",
                 x=0.01, ha="left", color=INK, fontsize=13)

    # Left: modal Number per category, with the share of rows that have it.
    ax = fig.add_axes((0.07, 0.14, 0.36, 0.70))
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    cats = ["DDoS", "DoS", "Mirai", "Benign", "BruteForce", "Recon", "Spoofing", "Web"][::-1]
    for i, c in enumerate(cats):
        s = df.loc[df.category == c, "Number"]
        mode = s.mode().iloc[0]
        share = (s == mode).mean()
        color = ORANGE if mode == 100 else NEUTRAL
        ax.barh(i, mode, height=0.62, color=color, edgecolor="white", linewidth=2)
        ax.text(mode + 2, i, f"{mode:.0f}  ({int(share * 1000) / 10:.1f}% of rows)", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(cats)), cats, color=INK, fontsize=10)
    ax.set_xlim(0, 150)
    ax.set_xlabel("Value of the Number feature (most common value)", color=INK, fontsize=10)
    ax.set_title("Number = packets per extraction window", loc="left", color=INK, fontsize=11)
    ax.text(0.98, 0.04, "flood attacks: window 100\neverything else: window 10", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color=MUTED)

    # Right: what is derived from Number, and what we did about it.
    ax = fig.add_axes((0.50, 0.10, 0.49, 0.76))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1)
    ax.axis("off")
    ax.text(0.0, 0.97, "Six more columns are built from it (exact on every row)", color=INK, fontsize=11,
            va="top")
    box(ax, 0.02, 0.50, 0.20, 0.16, "Number", "#fbe3d8", ORANGE, weight="bold", size=11)
    derived = ["ack_count = ack_flag_number x Number", "syn_count = syn_flag_number x Number",
               "fin_count = fin_flag_number x Number", "rst_count = rst_flag_number x Number",
               "Tot sum = AVG x Number", "Tot size = AVG  (exact copy)"]
    ys = [0.82, 0.71, 0.60, 0.49, 0.38, 0.27]
    for y, t in zip(ys, derived):
        copy = "copy" in t
        box(ax, 0.36, y - 0.045, 0.62, 0.09, t, "white", MUTED if copy else ORANGE, size=9.5)
        if not copy:
            ax.annotate("", xy=(0.36, y), xytext=(0.22, 0.58),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, shrinkA=0, shrinkB=2))
    a, b = imp.loc["A"], imp.loc["B"]
    ax.text(0.0, 0.13,
            f"Left in, these 7 columns carry {a['min']:.0%}-{a['max']:.0%} of a decision tree's feature importance "
            f"on split A\nand {b['min']:.0%}-{b['max']:.0%} on split B, with Number the top feature at every depth.\n"
            "A real gateway uses one fixed window, so this signal would not exist.", fontsize=9.5, color=INK, va="center")
    box(ax, 0.0, -0.02, 0.98, 0.08, "Decision: all 7 columns removed  ->  32 model features",
        "#e8f0fb", BLUE, size=10.5, weight="bold")
    save(fig, "diagram_artifact")


def splits_diagram():
    s = pd.read_csv(RESULTS / "data_summary.csv")
    color = {c: NEUTRAL if c == "Benign" else BLUE if c in SEEN else ORANGE for c in ORDER}
    rows = [("A", "train"), ("A", "val"), ("A", "test"), ("B", "train"), ("B", "val"), ("B", "test")]
    ypos = [7, 6, 5, 2.4, 1.4, 0.4]

    fig, ax = plt.subplots(figsize=(14, 6.2))
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    gap = 900  # surface gap between segments, in rows
    for (sp, part), y in zip(rows, ypos):
        d = s[(s.split == sp) & (s.part == part)].set_index("category")["count"]
        x = 0
        for c in ORDER:
            n = int(d.get(c, 0))
            if not n:
                continue
            ax.barh(y, n - gap, left=x, height=0.7, color=color[c])
            if n > 11000:
                txt_color = INK if c == "Benign" else "white"
                ax.text(x + (n - gap) / 2, y, f"{c if n > 16000 or len(c) < 7 else c[:5] + '.'}\n{n / 1000:.0f}k", ha="center", va="center",
                        fontsize=8 if n > 16000 else 6.5,
                        color=txt_color, linespacing=1.1)
            x += n
        ax.text(x + 2500, y, f"{d.sum():,} rows", va="center", fontsize=9, color=MUTED)

    ax.set_yticks(ypos, ["train (60%)", "validation (20%)", "test (20%)", "train", "validation", "test"],
                  color=INK, fontsize=10)
    ax.set_xlim(0, 330000)
    ax.set_ylim(-0.4, 8.6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_xlabel("Rows (after sampling, cleaning and deduplication)", color=INK, fontsize=10)
    ax.text(-0.17, 6.0, "Split A\nknown\nattacks", transform=ax.get_yaxis_transform(), ha="center",
            va="center", fontsize=11, color=INK, weight="bold")
    ax.text(-0.17, 1.4, "Split B\nunseen\nattacks", transform=ax.get_yaxis_transform(), ha="center",
            va="center", fontsize=11, color=INK, weight="bold")
    ax.axhline(3.7, color=GRID, lw=1.2)
    ax.text(185000, 0.4, "<- Recon, Spoofing, Mirai and Web are never in split B's\n"
            "    training or validation data; all their sampled rows are test rows", fontsize=9, color=INK,
            va="center")
    ax.text(330000, 7.95, "Stratified by raw label. Benign rows are the same in both splits,\n"
            "so the benign-only models are trained once and tested on both.", fontsize=9, color=MUTED,
            ha="right", va="center")

    handles = [plt.Rectangle((0, 0), 1, 1, color=color[c]) for c in ("Benign", "DDoS", "Recon")]
    labels = ["Benign", "Attacks used for training in both splits (DDoS, DoS, BruteForce)",
              "Attacks held out from split B training (Recon, Spoofing, Mirai, Web)"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle("Two questions, two splits: known attacks (A) vs. attack categories never seen in training (B)",
                 x=0.01, ha="left", color=INK, fontsize=13)
    fig.tight_layout(rect=(0.07, 0.06, 1, 0.95))
    save(fig, "diagram_splits")


def main():
    artifact_diagram()
    splits_diagram()
    print(f"diagrams -> {FIGURES}")


if __name__ == "__main__":
    main()
