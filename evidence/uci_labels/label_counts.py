"""Show observed continuation counts using the same UCI split. No training."""
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from scripts import pilot_uci as u

data, _ = u.load_data(u.download_data())
data, _ = u.exclude_cross_month_sessions(data)
next_cat = u.next_category(data)
out = {}
for name,months in u.MONTHS.items():
    m = data.month.isin(months) & (next_cat!=0)
    cur = data.category[m]
    y = next_cat[m]
    out[name] = dict(continuations=int(m.sum()),same_category=int((cur==y).sum()),
                     original=np.bincount(y,minlength=5)[1:].tolist(),
                     cyclic=np.bincount(1+(y-cur)%4,minlength=5)[1:].tolist())
print(json.dumps(out,indent=2))

