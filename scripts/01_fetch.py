"""Download abstracts from PubMed (NCBI E-utilities).

Default: re-fetch exactly the records in data/pmids.csv (reproduces the study).
--resample: rerun the original sampling procedure against today's PubMed and
            overwrite data/pmids.csv (results will differ as PubMed grows).
--counts:   print eligible-record counts per corpus, including excluded species.
"""
import argparse
import json
import random
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from config import (ABSTRACTS, COMMON, DATA, DATE_FROM, DATE_TO, EXCLUDED_SPECIES,
                    NO_MODELS, ORTHO_TERMS, QUERIES, SEED)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DELAY = 0.4  # stay under 3 requests/s without an API key


def get(endpoint, **params):
    params.setdefault("tool", "strong_as_an_ox")
    for attempt in range(5):
        try:
            r = requests.get(f"{EUTILS}/{endpoint}", params=params, timeout=60)
            r.raise_for_status()
            time.sleep(DELAY)
            return r
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"E-utilities request failed: {endpoint}")


def search(query, mindate, maxdate):
    res = get("esearch.fcgi", db="pubmed", term=query, retmode="json", retmax=9999,
              datetype="pdat", mindate=mindate, maxdate=maxdate).json()["esearchresult"]
    return int(res["count"]), res["idlist"]


def eligible_pmids(query):
    """All PMIDs, queried per year (per month if a year exceeds the 9,999 cap)."""
    ids = []
    for year in range(DATE_FROM, DATE_TO + 1):
        count, found = search(query, year, year)
        if count > 9999:
            found = []
            for m in range(1, 13):
                count, chunk = search(query, f"{year}/{m:02d}", f"{year}/{m:02d}")
                if count > 9999:
                    raise RuntimeError(f"{year}/{m} exceeds 9,999 records")
                found += chunk
        ids += found
    return sorted(set(ids))


def text_of(el):
    return "".join(el.itertext()).strip() if el is not None else ""


def fetch(pmids):
    records = {}
    for i in range(0, len(pmids), 200):
        xml = get("efetch.fcgi", db="pubmed", id=",".join(pmids[i:i + 200]), retmode="xml").text
        for art in ET.fromstring(xml).iter("PubmedArticle"):
            cit, a = art.find("MedlineCitation"), art.find("MedlineCitation/Article")
            # Join structured-abstract sections without their labels.
            year = text_of(a.find("Journal/JournalIssue/PubDate/Year")) or \
                text_of(a.find("Journal/JournalIssue/PubDate/MedlineDate"))[:4]
            pmid = text_of(cit.find("PMID"))
            records[pmid] = {
                "pmid": pmid, "title": text_of(a.find("ArticleTitle")),
                "abstract": " ".join(text_of(t) for t in a.findall("Abstract/AbstractText")),
                "journal": text_of(a.find("Journal/ISOAbbreviation")), "year": year,
            }
    return records


def write(group, recs):
    ABSTRACTS.mkdir(parents=True, exist_ok=True)
    (ABSTRACTS / f"{group}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def refetch():
    ids = pd.read_csv(DATA / "pmids.csv", dtype={"pmid": str}, keep_default_na=False)
    for group, sub in ids.groupby("group", sort=False):
        recs = fetch(sub.pmid.tolist())
        missing = [p for p in sub.pmid if p not in recs]
        if missing:
            print(f"  warning: {len(missing)} PMIDs not returned for {group}")
        write(group, [recs[p] for p in sub.pmid if p in recs])
        print(f"{group:18s} {len(recs):5d}", flush=True)


def target_n(group):
    return 2000 if group == "human_ortho" else 1000


def resample():
    rows, counts = [], []
    for group, query in QUERIES.items():
        ids = eligible_pmids(query)
        n = target_n(group)
        sample = random.Random(f"{SEED}-{group}").sample(ids, min(len(ids), int(n * 1.1)))
        recs = fetch(sample)
        kept = [recs[p] for p in sample if p in recs and len(recs[p]["abstract"].split()) >= 100][:n]
        write(group, kept)
        role = [""] * len(kept)
        if group == "human_ortho":  # random half defines the reference profile
            ref = set(np.random.default_rng(SEED).permutation(len(kept))[: len(kept) // 2])
            role = ["reference" if i in ref else "held_out" for i in range(len(kept))]
        rows += [{"group": group, "pmid": r["pmid"], "role": x} for r, x in zip(kept, role)]
        counts.append({"group": group, "n_eligible": len(ids)})
        print(f"{group:18s} eligible {len(ids):7d}  kept {len(kept)}", flush=True)
    pd.DataFrame(rows).to_csv(DATA / "pmids.csv", index=False)
    pd.DataFrame(counts).to_csv(DATA / "eligible_counts.csv", index=False)


def counts():
    extra = {f"{sp}_ortho": f'{h} AND {ORTHO_TERMS} {NO_MODELS} AND {COMMON}'
             for sp, h in EXCLUDED_SPECIES.items()}
    for group, query in {**QUERIES, **extra}.items():
        print(f"{group:18s} {len(eligible_pmids(query)):7d}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--resample", action="store_true")
    mode.add_argument("--counts", action="store_true")
    args = ap.parse_args()
    resample() if args.resample else counts() if args.counts else refetch()
