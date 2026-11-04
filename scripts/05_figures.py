"""Manuscript figures: 300 dpi PNG + vector PDF.

Figure 1: corpus-level style and content similarity to human orthopaedics.
Figure 2: UMAP of semantic embeddings, one panel per species.
Figure 3: reading grade level and hedging rate across all corpora.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from config import FIG, PRIMARY, RES, SEED, label, load

# Validated pair (dataviz skill palette) + neutral grey for de-emphasised corpora.
VET, HUMAN, VET_GEN = "#2a78d6", "#eb6834", "#8f8e89"
INK, INK2, GRID, BG_PTS = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3"
NAMES = {"human": "Human", "cattle": "Cattle", "horse": "Horse",
         "dog": "Dog", "cat": "Cat", "poultry": "Poultry"}
KINDS = (  # (predicate on group, colour, marker, legend label)
    (lambda g: g.endswith("_ortho") and not g.startswith("human"), VET, "o", "Veterinary orthopaedics"),
    (lambda g: g.startswith("human") and g != "human_ortho", HUMAN, "s", "Human, other specialty"),
    (lambda g: g.endswith("_general") and not g.startswith("human"), VET_GEN, "^", "Veterinary general medicine"),
    (lambda g: g == "human_ortho", INK, "D", "Orthopaedics"),
)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def name(g):
    return "Orthopaedics (held-out half)" if g == "human_ortho" else label(g)


def dots(ax, df, col, lo, hi, kinds=KINDS):
    for pred, color, marker, lab in kinds:
        sub = df[df.group.map(pred)]
        if sub.empty:
            continue
        xerr = None if lo is None else [sub[col] - sub[lo], sub[hi] - sub[col]]
        ax.errorbar(sub[col], sub.index, xerr=xerr, fmt=marker, color=color, ms=5.5,
                    mec="white", mew=0.8, elinewidth=1.1, label=lab)
    ax.set_yticks(df.index, [name(g) for g in df.group])
    ax.set_ylim(len(df) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)


def fig1(cl):
    df = cl[cl.group != "human_ortho"].sort_values("profile_delta").reset_index(drop=True)
    base = cl.set_index("group").loc["human_ortho"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.0), sharey=True, layout="constrained")
    dots(axes[0], df, "profile_delta", "profile_delta_lo", "profile_delta_hi")
    dots(axes[1], df, "profile_cos_mpnet", "profile_cos_mpnet_lo", "profile_cos_mpnet_hi")
    axes[0].axvline(base.profile_delta, color=INK, lw=1, ls="--")
    axes[0].set_xlabel("Stylometric distance to human orthopaedics\n(Burrows' Delta; lower = writes more alike)")
    axes[1].set_xlabel("Semantic similarity to human orthopaedics\n(cosine; higher = more alike in content)")
    axes[0].annotate("Human orthopaedics,\nheld-out half", (base.profile_delta, len(df) - 1.5),
                     xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=7.5)
    for ax, tag in zip(axes, "AB"):
        ax.set_title(tag, loc="left", fontweight="bold", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, handletextpad=0.3)
    save(fig, "figure1_similarity")


def fig2(index):
    import umap
    E = np.load(RES / "embeddings_pubmedbert.npz")["E"]
    cache = RES / "umap_pubmedbert.npy"
    if cache.exists() and len(np.load(cache)) == len(E):
        U = np.load(cache)
    else:
        U = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine",
                      random_state=SEED).fit_transform(E)
        np.save(cache, U)
    human = U[(index.group == "human_ortho").to_numpy()]
    kde = gaussian_kde(human[np.random.default_rng(SEED).choice(len(human), 1500, replace=False)].T)
    xs = np.linspace(U[:, 0].min(), U[:, 0].max(), 150)
    ys = np.linspace(U[:, 1].min(), U[:, 1].max(), 150)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    levels = np.quantile(ZZ[ZZ > ZZ.max() * 0.02], [0.5, 0.8, 0.95])

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), sharex=True, sharey=True)
    for ax, sp in zip(axes.ravel(), NAMES):
        ax.scatter(U[:, 0], U[:, 1], s=1, c=BG_PTS, lw=0, rasterized=True)
        is_sp = (index.species == sp).to_numpy()
        ortho = is_sp & (index.topic == "ortho").to_numpy()
        for m, color in ((is_sp & ~ortho, HUMAN if sp == "human" else VET_GEN), (ortho, VET)):
            ax.scatter(U[m, 0], U[m, 1], s=2.5, c=color, lw=0, alpha=0.8, rasterized=True)
        if sp != "human":
            ax.contour(XX, YY, ZZ, levels=levels, colors=INK, linewidths=0.6)
        ax.set_title(NAMES[sp], color=INK, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], ls="", marker="o", color=VET, ms=5, label="Orthopaedic corpus"),
               plt.Line2D([], [], ls="", marker="o", color=VET_GEN, ms=5, label="Veterinary general medicine"),
               plt.Line2D([], [], ls="", marker="o", color=HUMAN, ms=5, label="Human, other specialties"),
               plt.Line2D([], [], color=INK, lw=0.8, label="Human orthopaedic density")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "figure2_umap")


def fig3(summary):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 5.0), layout="constrained")
    for ax, col, xlabel, tag in (
            (axes[0], "fk_grade", "Flesch-Kincaid grade level\n(lower = simpler prose)", "A"),
            (axes[1], "hedges_per_1000", "Hedges per 1,000 words\n(lower = more certain)", "B")):
        df = summary.sort_values(col).reset_index(drop=True)
        dots(ax, df, col, f"{col}_lo", f"{col}_hi")
        ax.set_xlabel(xlabel)
        ax.set_title(tag, loc="left", fontweight="bold", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(l) for l in ("Orthopaedics", "Human, other specialty",
                                       "Veterinary orthopaedics", "Veterinary general medicine")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside upper center", ncol=4, handletextpad=0.3)
    save(fig, "figure3_readability_hedging")


def main():
    FIG.mkdir(exist_ok=True)
    fig1(pd.read_csv(RES / "corpus_similarity.csv"))
    fig2(load(PRIMARY)[["group", "species", "topic"]])
    fig3(pd.read_csv(RES / "summary.csv"))
    print("figures written:", sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
