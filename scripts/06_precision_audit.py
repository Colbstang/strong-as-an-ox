"""Corpus precision audit for the veterinary orthopaedic corpora.

  sample   draw the 50-title-per-species audit sample -> results/audit_sample.csv
  agree A.csv B.csv
           two reviewers' labels (columns: pmid, label in yes/no/unclear) ->
           Cohen's kappa, consensus precision by species, and
           data/precision_audit.csv (used by 04_robustness.py)

data/precision_audit.csv ships with the initial LLM-assisted labels.
"""
import random
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from config import DATA, RES, SEED, VET_SPECIES, load


def sample():
    df = load([f"{s}_ortho" for s in VET_SPECIES])
    rows = []
    for sp in VET_SPECIES:
        recs = df[df.group == f"{sp}_ortho"][["pmid", "title"]].to_dict("records")
        rows += [{"species": sp, **r} for r in random.Random(f"{SEED}-audit-{sp}").sample(recs, 50)]
    pd.DataFrame(rows).to_csv(RES / "audit_sample.csv", index=False)
    print(f"{len(rows)} titles -> results/audit_sample.csv")


def agree(path_a, path_b):
    s = pd.read_csv(RES / "audit_sample.csv", dtype={"pmid": str})
    a = pd.read_csv(path_a, dtype={"pmid": str}).set_index("pmid")["label"].str.lower().str.strip()
    b = pd.read_csv(path_b, dtype={"pmid": str}).set_index("pmid")["label"].str.lower().str.strip()
    s["A"], s["B"] = s.pmid.map(a), s.pmid.map(b)
    print(f"Cohen's kappa: {cohen_kappa_score(s.A, s.B):.2f}")
    s["musculoskeletal"] = s.A.where(s.A == s.B, "unclear")  # disagreements -> unclear
    for sp, grp in s.groupby("species"):
        yes, no = (grp.musculoskeletal == "yes").sum(), (grp.musculoskeletal == "no").sum()
        print(f"{sp:8s} yes={yes} no={no} unclear={len(grp) - yes - no} precision={yes / (yes + no):.1%}")
    s[["species", "pmid", "title", "musculoskeletal"]].to_csv(DATA / "precision_audit.csv", index=False)


if __name__ == "__main__":
    {"sample": lambda: sample(), "agree": lambda: agree(*sys.argv[2:4])}[sys.argv[1]]()
