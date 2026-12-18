#!/usr/bin/env bash
# Full pipeline. About 7 hours on a 4-core CPU for steps 1-15 and about 3 hours for steps 16-21 (embedding about 1.5 h, one SHIFT run 3-5 min).
# Put glassdoor_reviews.csv and employee_reviews.csv in data/ (or set SHIFT_DATA).
set -euo pipefail
cd "$(dirname "$0")/src"
python clean.py                      # 1. clean Glassdoor reviews -> work/clean.pkl
python prep.py                       # 2. 200k sample, neutralisation, tense flip, probe features, folds
python embed.py pros cons pros_n cons_n   # 3. sentence embeddings (original and neutralised)
python embed_flip.py                 # 4. embeddings of tense-flipped text (first 20k reviews, for CPS)
python base_tab.py                   # 5. B0, B1, B2, B8
python base_text.py                  # 6. B3 TF-IDF (original and neutralised) + CPS
for c in orig neut; do python base_lda.py $c; done            # 7. B4 LDA on original and neutralised text
for c in orig neut; do for s in 0 1 2 3 4; do python base_bertopic.py $c $s; done; done   # 8. B5 BERTopic-style
for s in 0 1 2 3 4; do for c in neut orig; do python run_shift.py $c $s; done; done   # 9. SHIFT, ablations, B6
for c in neut orig; do python run_shift_T.py $c 0; done                               # 10. SHIFT on temporal split
python alt_splits.py                 # 11. random and temporal splits for B2, B3, B8
python transfer.py                   # 12. Glassdoor -> Indonesia transfer
python analyse.py                    # 13. aggregation, Wilcoxon + Holm, stability
python nb_figs.py                    # 14. Nadeau-Bengio tests, Figures 2 and 3
python rating_sheet.py               # 15. theme rating sheet for the human validation
# v1.1.0 additions (revision after review)
python tests_v11.py                  # 16. B4/B5 on both text conditions, 15 planned tests recomputed (Table 4, Table 5)
python fig2.py                       # 17. Figure 2 (revised)
python placebo.py                    # 18. placebo task for the neutraliser, TF-IDF, 25 runs (Table 6)
python placebo_shift.py              # 19. placebo task for SHIFT theme features, seed 0 (Table 6)
for f in 0 1 2 3 4; do for c in orig neut; do python finetune.py $c $f; done; done   # 20. B7 fine-tuned MiniLM, seed 0 (Table 6)
python firm_robustness.py            # 21. firm-weighted and within-firm metrics (Section 6.4)
