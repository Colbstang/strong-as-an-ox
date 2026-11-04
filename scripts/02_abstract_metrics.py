"""Per-abstract measures: sentence embeddings (cached for 03), Flesch-Kincaid
grade, hedging rate. Writes per-corpus summaries, Table 1, and the
"twice as clever" grade-level ratios.

Outputs: results/summary.csv, results/table1.csv, results/readability_ratios.csv,
         results/embeddings_<model>.npz (cache, not tracked)
"""
import zlib

import numpy as np
import pandas as pd
import textstat

from config import DATA, PRIMARY, RES, SEED, load
from lexicons import HEDGE_PHRASES, HEDGE_WORDS

MODELS = {"pubmedbert": "pritamdeka/S-PubMedBert-MS-MARCO",
          "mpnet": "sentence-transformers/all-mpnet-base-v2"}
N_BOOT = 2000


def embed(df, key):
    """L2-normalised title+abstract embeddings, cached against the exact PMID order."""
    cache = RES / f"embeddings_{key}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["pmids"], df.pmid.to_numpy(str)):
            return z["E"]
    from sentence_transformers import SentenceTransformer
    import torch
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    E = SentenceTransformer(MODELS[key], device=device).encode(
        (df.title + " " + df.abstract).tolist(), batch_size=64,
        normalize_embeddings=True, show_progress_bar=True)
    np.savez(cache, E=E, pmids=df.pmid.to_numpy(str))
    return E


def hedge_rate(tokens):
    if not tokens:
        return np.nan
    n = sum(t in HEDGE_WORDS for t in tokens)
    text = " " + " ".join(tokens) + " "
    for p in HEDGE_PHRASES:  # phrases made of single-word hedges would double count
        if not any(w in HEDGE_WORDS for w in p.split()):
            n += text.count(f" {p} ")
    return 1000 * n / len(tokens)


def rng_for(*key):
    return np.random.default_rng([SEED, zlib.crc32("|".join(key).encode())])


def boot_means(x, *key):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x[rng_for(*key).integers(0, len(x), (N_BOOT, len(x)))].mean(1)


def main():
    RES.mkdir(exist_ok=True)
    df = load(PRIMARY)
    for key in MODELS:
        embed(df, key)
    df["fk_grade"] = df.abstract.map(textstat.flesch_kincaid_grade)
    df["hedges_per_1000"] = df.tokens.map(hedge_rate)
    scored = df[~df.is_ref]  # reference half is used only to define the orthopaedic profile

    rows, boots = [], {}
    for g, sub in scored.groupby("group", sort=False):
        row = {"group": g, "n": len(sub)}
        for m in ("fk_grade", "hedges_per_1000"):
            b = boots[(g, m)] = boot_means(sub[m], g, m)
            row[m] = sub[m].mean()
            row[f"{m}_lo"], row[f"{m}_hi"] = np.percentile(b, [2.5, 97.5])
        rows.append(row)
    pd.DataFrame(rows).to_csv(RES / "summary.csv", index=False)

    # "Twice as clever": orthopaedic grade level / comparator grade level (hypothesis: 2.0).
    ortho = boots[("human_ortho", "fk_grade")]
    means = scored.groupby("group").fk_grade.mean()
    ratios = []
    for g in PRIMARY[1:]:
        r = ortho / boots[(g, "fk_grade")]
        ratios.append({"comparator": g, "ratio": means["human_ortho"] / means[g],
                       "lo": np.percentile(r, 2.5), "hi": np.percentile(r, 97.5)})
    pd.DataFrame(ratios).to_csv(RES / "readability_ratios.csv", index=False)

    eligible = pd.read_csv(DATA / "eligible_counts.csv").set_index("group").n_eligible
    t1 = [{"group": g, "eligible": int(eligible[g]), "analysed": len(sub),
           "median_words": int(sub.n_words.median()),
           "iqr_words": f"{int(sub.n_words.quantile(.25))}-{int(sub.n_words.quantile(.75))}",
           "n_journals": sub.journal.nunique(),
           "top_journal": f"{sub.journal.value_counts().index[0]} ({sub.journal.value_counts().iloc[0]})"}
          for g, sub in df.groupby("group", sort=False)]
    pd.DataFrame(t1).to_csv(RES / "table1.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
