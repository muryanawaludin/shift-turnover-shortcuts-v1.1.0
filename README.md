# Shortcut-aware evaluation of former-employee detection from online employee reviews (SHIFT)

Code and results for the article:

> Awaludin, Muryan., Prihandoko, Fitrianingsih. *Telling Us Why They Left, or Just That They Left? A Shortcut-Aware Evaluation of Explainable Former-Employee Detection from Online Employee Reviews.* Submitted to the Journal of Universal Computer Science.

The study shows that reviews by former employees can be recognised from tense and departure phrases alone, measures how much of the text signal this shortcut explains, and evaluates SHIFT, an explainable model that fuses structured ratings with hierarchical themes from sentence embeddings.

## Data

The datasets are **not** included. Download them from Kaggle and place them in `data/`:

| File | Source | Licence |
|---|---|---|
| `data/glassdoor_reviews.csv` | [Glassdoor Job Reviews](https://www.kaggle.com/datasets/davidgauthier/glassdoor-job-reviews) | CC BY-SA 4.0 |
| `data/employee_reviews.csv` | [Employee Reviews Dataset from Indonesia](https://www.kaggle.com/datasets/maudiana/employee-reviews-dataset-from-indonesia) | CC BY-SA 4.0 |

`data/sample_row_ids.csv` lists the 200,000 reviews used in all experiments. `csv_row` is the 0-based row number in `glassdoor_reviews.csv`, and `fold_seed0` to `fold_seed4` are the firm-grouped fold assignments. `src/prep.py` recreates the same sample and folds.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.13 on a 4-core CPU with 15 GB RAM and no GPU. The sentence encoder is `sentence-transformers/all-MiniLM-L6-v2`. To use a local copy, set `SHIFT_MODEL=/path/to/model`. Intermediate files go to `work/`; set `SHIFT_WORK` and `SHIFT_DATA` to change the folders.

## Running

```bash
./run_all.sh
```

The full pipeline takes about seven hours on 4 CPU cores. The steps and their order are listed in `run_all.sh`.

## Code

| File | Purpose |
|---|---|
| `src/clean.py` | Keeps reviews with a current/former status and removes duplicates (803,628 reviews) |
| `src/neutral.py` | Neutralisation operator N, tense-flip operator F, shortcut probe features |
| `src/prep.py`, `src/folds.py` | 200k sample (seed 0), neutralised and flipped text, firm-grouped folds (5 seeds) |
| `src/embed.py`, `src/embed_flip.py` | Sentence embeddings of pros and cons |
| `src/shift.py`, `src/run_shift.py` | SHIFT: theme hierarchy, soft memberships, level selection, NPMI, LightGBM, SHAP, CPS, ablations, B6 |
| `src/run_shift_T.py` | SHIFT on the temporal split with unseen firms |
| `src/base_tab.py`, `src/base_text.py`, `src/base_lda.py`, `src/base_bertopic.py` | Baselines B0-B5 and B8 |
| `src/alt_splits.py`, `src/transfer.py` | Random and temporal splits; Glassdoor to Indonesia transfer |
| `src/analyse.py`, `src/nb_figs.py` | Aggregation, Wilcoxon + Holm, Nadeau-Bengio tests, explanation stability, figures |
| `src/rating_sheet.py` | Theme rating sheet for the human validation |

## Results

| File | Content | In the article |
|---|---|---|
| `results/summary_rev.csv` | Mean and SD of PR-AUC, ROC-AUC, Brier, ECE per model, B4/B5 on both text conditions (v1.1.0) | Table 4, Figure 2 |
| `results/summary.csv` | Same, v1.0.0 (B4 and B5 on original text only; superseded) | |
| `results/all_runs_rev.csv` | Metrics for every model, seed and fold (v1.1.0) | Tables 4-6 |
| `results/all_runs.csv` | Same, v1.0.0 (superseded) | |
| `results/tests_rev.csv` | 15 planned tests: Wilcoxon and Nadeau-Bengio, both Holm-adjusted (v1.1.0) | Table 5 |
| `results/tests.csv`, `results/tests_nadeau_bengio.csv` | Same, v1.0.0 (superseded) | |
| `results/base_lda_*.csv`, `results/base_bertopic_*.csv` | B4 and B5 per run, original and neutralised text | Table 4 |
| `results/placebo_tfidf.csv`, `results/placebo_shift.csv` | Placebo task for the neutraliser | Table 6, Section 6.3 |
| `results/finetune.csv` | B7 fine-tuned MiniLM and matched TF-IDF, seed 0 | Table 6, Section 6.3 |
| `results/firm_robustness.csv` | Firm-weighted, large-firm and within-firm metrics | Section 6.4 |
| `results/levels.csv` | Selected k*, k_coh, tau, NPMI and inner-validation scores per run | Section 6.2, Figure 3 |
| `results/alt_splits.csv`, `results/shift_temporal.csv` | Random and temporal splits | Table 7 |
| `results/transfer.csv` | Transfer to Indonesian reviews | Table 8 |
| `results/stability.csv` | Spearman and top-10 Jaccard between runs | Section 6.5 |
| `results/theme_ratings/` | Blank rating sheet, both raters' sheets, key and merged ratings | Section 6.6, Table 10 |
| `results/figures/` | Figures 2 and 3 (300 dpi) | |

## Licence

Code: MIT (see `LICENSE`). Files derived from the CC BY-SA 4.0 datasets (`data/sample_row_ids.csv` and the review excerpts in `results/theme_ratings/`) are shared under CC BY-SA 4.0.

## Citation

See `CITATION.cff`. Please also cite the two Kaggle datasets.

## Changes in v1.1.0

- B4 (LDA) and B5 (BERTopic-style) are now run on original and on neutralised text, 25 runs each. In v1.0.0 both were run on original text only, and B5 on one seed.
- New: placebo task for the neutraliser (`placebo.py`, `placebo_shift.py`), fine-tuned transformer B7 (`finetune.py`), firm-level robustness (`firm_robustness.py`), recomputed planned tests (`tests_v11.py`) and revised Figure 2 (`fig2.py`).
- `finetune.py` needs the Hugging Face `transformers` package and the same encoder as `SHIFT_MODEL`.
