"""Robustness of the primary style comparison, corpus precision correction,
journal house-style check, and nearest-veterinary-literature ("spirit animal").

Scenarios (profile Delta to the orthopaedic reference, equal n, 1,000 bootstraps):
  main      primary specification, resampled independently
  majr      veterinary orthopaedics restricted to MeSH major topic
  drop_top  each corpus (and the reference) minus its most frequent journal
  pre_llm   publication years 2015-2022 only
  mesh_ref  reference = MeSH-defined orthopaedics from non-core journals

Outputs: results/robustness.csv, results/robustness_summary.csv,
         results/journal_vs_rest.csv, results/precision_correction.csv,
         results/spirit_animal.csv
"""
import numpy as np
import pandas as pd

from config import (DATA, HUMAN_COMPARATORS, N_EQUAL, PRIMARY, RES, ROBUSTNESS, SEED,
                    VET_SPECIES, fit_function_word_scaler, load)

REPS = 1000
VETS = list(VET_SPECIES)


def boot_profiles(rng, Z, idx, n, reps=REPS):
    """reps x features matrix of bootstrap mean profiles at sample size n."""
    return Z[rng.choice(idx, (reps, n), replace=True)].mean(1)


def main():
    base = load(PRIMARY)
    scale = fit_function_word_scaler(base)  # same scale as the primary analysis
    df = pd.concat([base, load(ROBUSTNESS)], ignore_index=True)
    Z = scale(df)
    g, ref, year = df.group, df.is_ref.to_numpy(), pd.to_numeric(df.year, errors="coerce")
    rng = np.random.default_rng(SEED + 1)

    def mask(group, cond=None):
        m = ((g == group) & ~df.is_ref).to_numpy()
        return m if cond is None else m & cond

    comparators = ["human_ortho"] + HUMAN_COMPARATORS + [f"{s}_{t}" for s in VETS for t in ("ortho", "general")]
    results, summary = [], []

    def run(name, groups, ref_mask, held_out="human_ortho"):
        n = min(N_EQUAL, min(int(m.sum()) for m in groups.values()))
        ref_profile = Z[ref_mask].mean(0)
        draws = {k: np.abs(boot_profiles(rng, Z, np.flatnonzero(m), n) - ref_profile).mean(1)
                 for k, m in groups.items()}
        out = pd.DataFrame([{"scenario": name, "group": k, "n": n, "delta": d.mean(),
                             "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)}
                            for k, d in draws.items()]).sort_values("delta")
        ranked = [k for k in out.group if k != held_out]
        out["rank"] = out.group.map({k: i + 1 for i, k in enumerate(ranked)})
        results.append(out)
        pick = lambda sp: f"{sp}_orthomajr" if f"{sp}_orthomajr" in groups else f"{sp}_ortho"
        row = {"scenario": name, "n": n, "held_out_delta": draws[held_out].mean(),
               "n_comparators": len(ranked)}
        for sp in ("dog", "horse", "cattle"):
            row[f"{sp}_rank"] = ranked.index(pick(sp)) + 1
        for sp in ("dog", "horse"):
            for h, tag in (("human_general", "IM"), ("human_psych", "psych")):
                row[f"p_{sp}_closer_than_{tag}"] = float((draws[pick(sp)] < draws[h]).mean())
        summary.append(row)

    run("main", {c: mask(c) for c in comparators}, ref)
    run("majr", {**{c: mask(c) for c in ["human_ortho"] + HUMAN_COMPARATORS},
                 **{f"{s}_orthomajr": mask(f"{s}_orthomajr") for s in VETS},
                 **{f"{s}_general": mask(f"{s}_general") for s in VETS}}, ref)
    top = df[g.isin(comparators)].groupby("group").journal.agg(lambda j: j.value_counts().index[0])
    not_top = lambda c: (df.journal != top[c]).to_numpy()
    run("drop_top", {c: mask(c, not_top(c)) for c in comparators}, ref & not_top("human_ortho"))
    early = (year <= 2022).to_numpy()
    run("pre_llm", {c: mask(c, early) for c in comparators}, ref & early)
    mi = rng.permutation(np.flatnonzero((g == "humanmesh_ortho").to_numpy()))
    mref, mheld = np.zeros(len(df), bool), np.zeros(len(df), bool)
    mref[mi[: len(mi) // 2]], mheld[mi[len(mi) // 2:]] = True, True
    run("mesh_ref", {"humanmesh_ortho": mheld, **{c: mask(c) for c in comparators}}, mref,
        held_out="humanmesh_ortho")
    pd.concat(results).to_csv(RES / "robustness.csv", index=False)
    pd.DataFrame(summary).to_csv(RES / "robustness_summary.csv", index=False)

    # Journal house style: each core orthopaedic journal vs the rest of orthopaedics,
    # alongside selected corpora vs all of orthopaedics, at equal n.
    jr = np.random.default_rng([SEED, 2])
    ortho = np.flatnonzero((g == "human_ortho").to_numpy())
    journals = df.loc[ortho, "journal"]
    nj = int(journals.value_counts().min())
    gap = lambda a, b: np.abs(boot_profiles(jr, Z, a, nj) - boot_profiles(jr, Z, b, nj)).mean(1)
    rows = []
    for j in journals.value_counts().index:
        jm = (journals == j).to_numpy()
        d = gap(ortho[jm], ortho[~jm])
        rows.append({"comparison": f"{j} vs rest of orthopaedics", "delta": d.mean(),
                     "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    for c in ["dog_ortho", "horse_ortho", "human_general", "human_gensurg"]:
        d = gap(ortho, np.flatnonzero(mask(c)))
        rows.append({"comparison": f"{c} vs orthopaedics", "delta": d.mean(),
                     "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    pd.DataFrame(rows).assign(n=nj).to_csv(RES / "journal_vs_rest.csv", index=False)

    # Precision correction (full-sample profiles): non-musculoskeletal records are assumed
    # to resemble the species' general corpus; corrected = (obs - (1 - p) * general) / p.
    ref_z = Z[ref].mean(0)
    profile = lambda c: Z[mask(c)].mean(0)
    dist = lambda prof: float(np.abs(prof - ref_z).mean())
    audit = pd.read_csv(DATA / "precision_audit.csv")
    corr = []
    for sp, a in audit.groupby("species"):
        yes, no = (a.musculoskeletal == "yes").sum(), (a.musculoskeletal == "no").sum()
        p = yes / (yes + no)
        obs, gen = profile(f"{sp}_ortho"), profile(f"{sp}_general")
        corr.append({"corpus": f"{sp}_ortho", "precision": p, "delta_observed": dist(obs),
                     "delta_corrected": dist((obs - (1 - p) * gen) / p)})
    for h in HUMAN_COMPARATORS:
        corr.append({"corpus": h, "precision": np.nan, "delta_observed": dist(profile(h)),
                     "delta_corrected": np.nan})
    pd.DataFrame(corr).to_csv(RES / "precision_correction.csv", index=False)

    # Nearest veterinary literature for each human corpus (both sides bootstrapped).
    sr = np.random.default_rng([SEED, 3])
    humans = ["human_ortho"] + HUMAN_COMPARATORS
    vets = [f"{s}_{t}" for s in VETS for t in ("ortho", "general")]
    P = {c: boot_profiles(sr, Z, np.flatnonzero(mask(c)), N_EQUAL) for c in humans + vets}
    sa = []
    for h in humans:
        d = np.column_stack([np.abs(P[h] - P[v]).mean(1) for v in vets])
        order = np.argsort(d.mean(0))
        sa.append({"human": h, "nearest_vet": vets[order[0]], "delta": d.mean(0)[order[0]],
                   "p_nearest": float((d.argmin(1) == order[0]).mean()),
                   "runner_up": vets[order[1]]})
    for v in vets:  # and the reverse: nearest human specialty for each veterinary corpus
        d = np.column_stack([np.abs(P[v] - P[h]).mean(1) for h in humans])
        order = np.argsort(d.mean(0))
        sa.append({"human": None, "vet": v, "nearest_human": humans[order[0]],
                   "delta": d.mean(0)[order[0]], "p_nearest": float((d.argmin(1) == order[0]).mean())})
    pd.DataFrame(sa).to_csv(RES / "spirit_animal.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
