"""Step 1: clean the Glassdoor Job Reviews CSV (Kaggle, davidgauthier). Keeps the original row index."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA, WORK
import pandas as pd
d = pd.read_csv(os.path.join(DATA, 'glassdoor_reviews.csv'))
d['date'] = pd.to_datetime(d.date_review, errors='coerce'); d['year'] = d.date.dt.year
c = d.current.fillna('').str.strip()
d['former'] = c.str.startswith('Former').astype(int); d = d[c.str.match(r'^(Former|Current)')]
d['tenure'] = c.str.extract(r'(less than 1|more than 1|more than 3|more than 5|more than 8|more than 10) year')[0].fillna('unspecified')
d = d[~d.duplicated(['firm', 'date_review', 'job_title', 'headline', 'pros', 'cons'])]
d['period'] = pd.cut(d.year, [2007, 2015, 2019, 2021], labels=['2008-15', '2016-19', '2020-21'])
print('rows after cleaning', len(d))   # 803,628
d.to_pickle(os.path.join(WORK, 'clean.pkl'))
