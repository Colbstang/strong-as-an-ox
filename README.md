# Strong as an Ox, Writes Like a Vet

Code and data for *Strong as an Ox, Writes Like a Vet: A Stylometric and Semantic Comparison of Orthopaedic, Medical, and Veterinary Literature* (manuscript in preparation).

The study compares the writing style and content of orthopaedic abstracts with eight other human specialties and with orthopaedic and general-medicine abstracts for five veterinary species, using 18,923 PubMed abstracts (2015–2024).

## Method in brief

| Measure | What it captures | How |
|---|---|---|
| **Burrows' Delta** (primary) | Writing style | Mean absolute difference between a corpus's mean z-scored frequencies of 150 function words and the orthopaedic reference profile. Corpus-level, at equal n = 238, 1,000 bootstrap resamples. |
| **Classifier AUC** | Style (confusability) | Logistic regression, orthopaedics vs corpus, on the same features; 5-fold CV. 0.5 = indistinguishable. |
| **Semantic similarity** | Content | Cosine between mean sentence embeddings (S-PubMedBert-MS-MARCO; all-mpnet-base-v2). |
| **Flesch-Kincaid grade** | Readability | Per abstract (`textstat`). |
| **Hedging rate** | Epistemic hedges per 1,000 words | Fixed lexicon adapted from Hyland (1998). |

The orthopaedic sample (n = 2,000) is split into a **reference** half, which defines the profile, and a **held-out** half, which is scored like every other corpus and shows the distance between two samples of the same literature.

## Repository layout

```
data/
  pmids.csv              every analysed record: corpus, PMID, reference/held-out role (in analysis order)
  eligible_counts.csv    eligible records per corpus at retrieval (Table 1)
  precision_audit.csv    musculoskeletal labels for 50 titles per veterinary corpus
scripts/
  config.py              corpus queries, constants, loading and feature helpers
  lexicons.py            function-word list and hedging lexicon
  01_fetch.py            download abstracts from PubMed
  02_abstract_metrics.py embeddings, grade level, hedging; Table 1
  03_corpus_similarity.py  primary analysis (Delta, AUC, semantic similarity)
  04_robustness.py       robustness scenarios, journal check, precision correction
  05_figures.py          Figures 1–3
  06_precision_audit.py  draw the audit sample; score two-reviewer agreement
results/                 output tables (CSV)
figures/                 Figures 1–3 (PNG, PDF)
```

## Reproduce

Requires Python 3.11+. Embeddings run on Apple MPS, CUDA, or CPU. On an M4 Pro the full pipeline takes about 20 minutes, most of it embedding and PubMed download.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd scripts
python 01_fetch.py              # re-downloads exactly the PMIDs in data/pmids.csv (~3 min)
python 02_abstract_metrics.py   # embeddings are cached in results/*.npz
python 03_corpus_similarity.py
python 04_robustness.py
python 05_figures.py
```

`01_fetch.py --counts` reprints eligible-record counts, including the species excluded for having under 200 orthopaedic records (sheep, pig, goat). `01_fetch.py --resample` reruns the original sampling procedure against current PubMed. That overwrites `data/pmids.csv` and does not reproduce the published numbers.

All resampling is seeded (base seed 20261104).

## Outputs → manuscript

| Output | Manuscript |
|---|---|
| `results/table1.csv` | Table 1 |
| `results/corpus_similarity.csv` | Table 2, Figure 1 |
| `results/head_to_head.csv`, `results/within_species.csv` | Pairwise probabilities and within-species differences (text) |
| `results/robustness_summary.csv`, `results/robustness.csv` | Table 3 (except Primary row, which restates Table 2) |
| `results/journal_vs_rest.csv` | Journal house-style comparison (text) |
| `results/precision_correction.csv` | Table 4 |
| `results/summary.csv`, `results/readability_ratios.csv` | Readability and hedging, Figure 3 |
| `results/spirit_animal.csv` | Nearest veterinary literature per specialty (text) |

## Notes

- **Abstracts are not redistributed.** PubMed abstract text is under publisher copyright, so the repository ships PMIDs only and `01_fetch.py` rebuilds the corpora.
- **Precision audit.** `data/precision_audit.csv` currently holds the initial labels, which were assigned by a large language model against a written rubric. These labels are pending blinded verification by two authors. When that's done, run `06_precision_audit.py agree A.csv B.csv` to replace the file, then rerun `04_robustness.py`.
- **Small numerical differences.** Embeddings can differ in the last decimal places across hardware, which can shift semantic-similarity values at the third decimal.
