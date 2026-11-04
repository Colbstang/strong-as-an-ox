"""Corpus definitions, constants, and shared loading/feature helpers."""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from lexicons import FUNCTION_WORDS

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
ABSTRACTS = DATA / "abstracts"
SEED = 20261104
N_FEATURES = 150          # function words used for Burrows' Delta
N_EQUAL = 238             # equal sample size = smallest primary corpus
TOKEN = re.compile(r"[a-z]+")

DATE_FROM, DATE_TO = 2015, 2024
COMMON = (
    'hasabstract AND english[lang] '
    'NOT (Review[pt] OR "Systematic Review"[pt] OR "Meta-Analysis"[pt] '
    'OR "Case Reports"[pt] OR Editorial[pt] OR Comment[pt] OR Letter[pt] '
    'OR News[pt] OR "Practice Guideline"[pt])'
)
ORTHO_TERMS = (
    '("Bone Diseases"[MeSH] OR "Joint Diseases"[MeSH] OR "Fractures, Bone"[MeSH] '
    'OR "Lameness, Animal"[MeSH] OR "Hoof and Claw"[MeSH] OR "Foot Diseases"[MeSH] '
    'OR "Orthopedic Procedures"[MeSH] OR "Tendon Injuries"[MeSH] '
    'OR "Ligaments, Articular"[MeSH] OR lameness[tiab])'
)
ORTHO_MAJR = (
    '("Bone Diseases"[MAJR] OR "Joint Diseases"[MAJR] OR "Fractures, Bone"[MAJR] '
    'OR "Lameness, Animal"[MAJR] OR "Hoof and Claw"[MAJR] OR "Foot Diseases"[MAJR] '
    'OR "Orthopedic Procedures"[MAJR] OR "Tendon Injuries"[MAJR] '
    'OR "Ligaments, Articular"[MAJR])'
)
NO_MODELS = 'NOT "Disease Models, Animal"[MeSH]'

ORTHO_JOURNALS = ('("J Bone Joint Surg Am"[ta] OR "Bone Joint J"[ta] OR "Clin Orthop Relat Res"[ta] '
                  'OR "J Arthroplasty"[ta] OR "Am J Sports Med"[ta])')
HUMAN_SPECIALTIES = {  # key -> (label, flagship journals)
    "general": ("Internal medicine", '("Ann Intern Med"[ta] OR "JAMA Intern Med"[ta] OR "J Gen Intern Med"[ta] OR "Am J Med"[ta])'),
    "gensurg": ("General surgery", '("Ann Surg"[ta] OR "JAMA Surg"[ta] OR "Surgery"[ta] OR "J Am Coll Surg"[ta])'),
    "neurosurg": ("Neurosurgery", '("J Neurosurg"[ta] OR "Neurosurgery"[ta])'),
    "plastics": ("Plastic surgery", '("Plast Reconstr Surg"[ta] OR "Ann Plast Surg"[ta] OR "Aesthet Surg J"[ta])'),
    "urology": ("Urology", '("J Urol"[ta] OR "Eur Urol"[ta] OR "Urology"[ta])'),
    "anesthesia": ("Anaesthesiology", '("Anesthesiology"[ta] OR "Br J Anaesth"[ta] OR "Anesth Analg"[ta])'),
    "cardiology": ("Cardiology", '("Circulation"[ta] OR "J Am Coll Cardiol"[ta] OR "Eur Heart J"[ta] OR "JAMA Cardiol"[ta])'),
    "derm": ("Dermatology", '("JAMA Dermatol"[ta] OR "J Am Acad Dermatol"[ta] OR "Br J Dermatol"[ta])'),
    "psych": ("Psychiatry", '("Am J Psychiatry"[ta] OR "JAMA Psychiatry"[ta] OR "Biol Psychiatry"[ta])'),
}
# Veterinary disease headings index naturally occurring disease in that species.
VET_SPECIES = {
    "cattle": '"Cattle Diseases"[MeSH]', "horse": '"Horse Diseases"[MeSH]',
    "dog": '"Dog Diseases"[MeSH]', "cat": '"Cat Diseases"[MeSH]',
    "poultry": '"Poultry Diseases"[MeSH]',
}
# Screened at the count step but below the 200-record threshold (sheep 108, pig 93, goat 27).
EXCLUDED_SPECIES = {"sheep": '"Sheep Diseases"[MeSH]', "pig": '"Swine Diseases"[MeSH]',
                    "goat": '"Goat Diseases"[MeSH]'}

# Primary corpora, in analysis order (row order matters for seeded resampling).
QUERIES = {"human_ortho": f'{ORTHO_JOURNALS} AND humans[MeSH] AND {COMMON}',
           "human_general": f'{HUMAN_SPECIALTIES["general"][1]} AND humans[MeSH] NOT {ORTHO_TERMS} AND {COMMON}'}
for sp, heading in VET_SPECIES.items():
    QUERIES[f"{sp}_ortho"] = f'{heading} AND {ORTHO_TERMS} {NO_MODELS} AND {COMMON}'
    QUERIES[f"{sp}_general"] = f'{heading} NOT {ORTHO_TERMS} {NO_MODELS} AND {COMMON}'
for key, (_, journals) in list(HUMAN_SPECIALTIES.items())[1:]:
    QUERIES[f"human_{key}"] = f'{journals} AND humans[MeSH] NOT {ORTHO_TERMS} AND {COMMON}'
PRIMARY = list(QUERIES)
# Robustness corpora: major-topic veterinary orthopaedics; MeSH-defined human
# orthopaedics from any journal except the five core ones.
QUERIES["humanmesh_ortho"] = f'{ORTHO_MAJR} AND humans[MeSH] NOT {ORTHO_JOURNALS} AND {COMMON}'
for sp, heading in VET_SPECIES.items():
    QUERIES[f"{sp}_orthomajr"] = f'{heading} AND {ORTHO_MAJR} {NO_MODELS} AND {COMMON}'
ROBUSTNESS = [g for g in QUERIES if g not in PRIMARY]
HUMAN_COMPARATORS = [f"human_{k}" for k in HUMAN_SPECIALTIES]


def label(group):
    if group == "human_ortho":
        return "Orthopaedics"
    if group == "humanmesh_ortho":
        return "Orthopaedics (MeSH-defined)"
    species, topic = group.rsplit("_", 1)
    if species == "human":
        return f"Human {HUMAN_SPECIALTIES[topic][0].lower()}"
    topic = {"ortho": "orthopaedics", "orthomajr": "orthopaedics (major topic)",
             "general": "general medicine"}[topic]
    return f"{species.capitalize()} {topic}"


def load(groups=PRIMARY):
    """Abstracts for `groups`, in data/pmids.csv order, with tokens and the
    reference / held-out split of the orthopaedic corpus."""
    ids = pd.read_csv(DATA / "pmids.csv", dtype={"pmid": str}, keep_default_na=False)
    frames = []
    for g in groups:
        recs = pd.read_json(ABSTRACTS / f"{g}.jsonl", lines=True, dtype={"pmid": str}).set_index("pmid")
        order = ids[ids.group == g]
        df = recs.loc[order.pmid].reset_index()
        df["group"], df["role"] = g, order.role.to_numpy()
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["species"] = df.group.str.split("_").str[0].replace({"humanmesh": "human"})
    df["topic"] = df.group.str.split("_").str[1]
    df["is_ref"] = df.role.eq("reference")
    df["tokens"] = df.abstract.str.lower().map(TOKEN.findall)
    df["n_words"] = df.tokens.map(len)
    return df


def fit_function_word_scaler(base):
    """Top-N function words in `base`; returns f(df) -> z-scored relative frequencies,
    standardised with `base`'s mean and SD so every analysis shares one scale."""
    pooled = Counter(t for toks in base.tokens for t in toks if t in FUNCTION_WORDS)
    feats = [w for w, _ in pooled.most_common(N_FEATURES)]
    col = {w: i for i, w in enumerate(feats)}

    def freqs(df):
        X = np.zeros((len(df), len(feats)))
        for r, toks in enumerate(df.tokens):
            for t in toks:
                if t in col:
                    X[r, col[t]] += 1
            X[r] /= max(len(toks), 1)
        return X

    Xb = freqs(base)
    mu, sd = Xb.mean(0), Xb.std(0)
    transform = lambda df: (freqs(df) - mu) / sd
    transform.features = feats
    return transform
