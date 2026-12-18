"""Paths. Override with environment variables SHIFT_DATA, SHIFT_WORK, SHIFT_MODEL."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('SHIFT_DATA', os.path.join(HERE, '..', 'data'))      # glassdoor_reviews.csv, employee_reviews.csv
WORK = os.environ.get('SHIFT_WORK', os.path.join(HERE, '..', 'work'))      # intermediate files, embeddings, results
MODEL = os.environ.get('SHIFT_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
for sub in ['', 'res', 'emb', 'pred', 'figures']: os.makedirs(os.path.join(WORK, sub), exist_ok=True)
