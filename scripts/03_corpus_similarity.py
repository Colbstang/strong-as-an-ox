"""Primary analysis: corpus-level similarity of every corpus to the orthopaedic
reference profile, at equal sample size (n = 238).

  profile Delta   Burrows' Delta between mean function-word z-profiles (style)
  style AUC       5-fold CV AUC of a logistic regression separating orthopaedics
                  from the corpus on the same features (0.5 = indistinguishable)
  profile cosine  cosine between mean sentence embeddings (content; 2 models)

Per-abstract distances are not used: they conflate distance from the reference
with a corpus's internal uniformity.

Outputs: results/corpus_similarity.csv, results/corpus_similarity_draws.npz,
         results/head_to_head.csv, results/within_species.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from config import (HUMAN_COMPARATORS, N_EQUAL, PRIMARY, RES, SEED, VET_SPECIES,
                    fit_function_word_scaler, load)

REPS, CLF_REPS = 1000, 20


def main():
    df = load(PRIMARY)
    Z = fit_function_word_scaler(df)(df)
    E = {k: np.load(RES / f"embeddings_{k}.npz")["E"] for k in ("pubmedbert", "mpnet")}
    rng = np.random.default_rng(SEED)

    ref = df.is_ref.to_numpy()
    ref_idx = np.flatnonzero(ref)
    ref_z = Z[ref].mean(0)
    ref_e = {k: v[ref].mean(0) / np.linalg.norm(v[ref].mean(0)) for k, v in E.items()}
    idx = {g: np.flatnonzero(((df.group == g) & ~df.is_ref).to_numpy()) for g in PRIMARY}
    n = min(len(v) for v in idx.values())
    assert n == N_EQUAL, n

    rows, draws = [], {}
    for g in PRIMARY:
        d, c = [], {k: [] for k in E}
        for _ in range(REPS):  # bootstrap at equal n: same small-sample noise for every corpus
            s = rng.choice(idx[g], n, replace=True)
            d.append(np.abs(Z[s].mean(0) - ref_z).mean())
            for k, v in E.items():
                m = v[s].mean(0)
                c[k].append(float(m @ ref_e[k] / np.linalg.norm(m)))
        draws[f"{g}|delta"] = np.asarray(d)
        for k in E:
            draws[f"{g}|cos_{k}"] = np.asarray(c[k])
        aucs = []
        for _ in range(CLF_REPS):  # without replacement: duplicates would leak across folds
            s = rng.choice(idx[g], n, replace=False)
            r = rng.choice(ref_idx, n, replace=False)
            X, y = np.vstack([Z[r], Z[s]]), np.r_[np.ones(n), np.zeros(n)]
            aucs.append(cross_val_score(LogisticRegression(C=0.1, max_iter=2000), X, y,
                                        cv=5, scoring="roc_auc").mean())
        row = {"group": g}
        for name, vals in [("profile_delta", d), ("profile_cos_pubmedbert", c["pubmedbert"]),
                           ("profile_cos_mpnet", c["mpnet"]), ("style_auc", aucs)]:
            vals = np.asarray(vals)
            row[name] = vals.mean()
            row[f"{name}_lo"], row[f"{name}_hi"] = np.percentile(vals, [2.5, 97.5])
        rows.append(row)
        print(f"{g:18s} delta={row['profile_delta']:.3f} auc={row['style_auc']:.2f} "
              f"cos_mpnet={row['profile_cos_mpnet']:.3f}", flush=True)

    pd.DataFrame(rows).sort_values("profile_delta").to_csv(RES / "corpus_similarity.csv", index=False)
    np.savez(RES / "corpus_similarity_draws.npz", **draws)

    # Head-to-head: P(veterinary orthopaedic corpus closer to orthopaedics than a human comparator).
    vets = [f"{s}_ortho" for s in VET_SPECIES]
    h2h = [{"vet": v, "human": h,
            "p_closer_style": float((draws[f"{v}|delta"] < draws[f"{h}|delta"]).mean()),
            "p_closer_content_mpnet": float((draws[f"{v}|cos_mpnet"] > draws[f"{h}|cos_mpnet"]).mean())}
           for v in vets for h in HUMAN_COMPARATORS]
    pd.DataFrame(h2h).to_csv(RES / "head_to_head.csv", index=False)

    # Within species: orthopaedic minus general-medicine Delta; and P(rank 1) among veterinary corpora.
    within = []
    for s in VET_SPECIES:
        diff = draws[f"{s}_ortho|delta"] - draws[f"{s}_general|delta"]
        within.append({"species": s, "diff": diff.mean(), "lo": np.percentile(diff, 2.5),
                       "hi": np.percentile(diff, 97.5)})
    best = np.column_stack([draws[f"{v}|delta"] for v in vets]).argmin(1)
    for i, row in enumerate(within):
        row["p_rank1_among_vets"] = float((best == i).mean())
    pd.DataFrame(within).to_csv(RES / "within_species.csv", index=False)


if __name__ == "__main__":
    main()
