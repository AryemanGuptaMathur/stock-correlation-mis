"""
exact_combined.py
-----------------
All exact values so far in one table: the 43 from paper/results/exact_alpha.csv
and the 14 from results/undetermined_exact.csv, with the greedy and
clique-partition gaps against the exact value.

Outputs: results/exact_combined.csv, results/exact_combined_summary.json
"""
import os, json
import pandas as pd
from common import PAPER_RES, RES, K

a=pd.read_csv(os.path.join(PAPER_RES,"exact_alpha.csv")); a=a[a.status=="exact"]
a=a.rename(columns=dict(alpha_low_paper="alpha_low",alpha_up_paper="alpha_up"))[["date","n","density","complement_edges","alpha_low","alpha_up","alpha_exact","seconds"]]
a["source"]="paper/results/exact_alpha.csv"
b=pd.read_csv(os.path.join(RES,"undetermined_exact.csv"))[["date","n","density","complement_edges","alpha_low","alpha_up","alpha_exact","seconds"]]
b["source"]="or_note/results/undetermined_exact.csv"
d=pd.concat([a,b]).sort_values("date").reset_index(drop=True)
assert d.date.is_unique
d["greedy_gap"]=(d.alpha_exact-d.alpha_low).astype(int); d["cover_gap"]=(d.alpha_up-d.alpha_exact).astype(int)
d.to_csv(os.path.join(RES,"exact_combined.csv"),index=False)
lo=d[d.alpha_exact<K]
out=dict(n_exact=len(d),n_below_30=len(lo),alpha_range_below_30=[int(lo.alpha_exact.min()),int(lo.alpha_exact.max())],
  greedy_gap=dict(counts={int(k):int(v) for k,v in d.greedy_gap.value_counts().sort_index().items()},max=int(d.greedy_gap.max())),
  cover_gap=dict(counts={int(k):int(v) for k,v in d.cover_gap.value_counts().sort_index().items()},max=int(d.cover_gap.max())),
  max_seconds=float(d.seconds.max()),complement_edges_range=[int(d.complement_edges.min()),int(d.complement_edges.max())],
  density_range=[round(float(d.density.min()),3),round(float(d.density.max()),3)])
json.dump(out,open(os.path.join(RES,"exact_combined_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))
