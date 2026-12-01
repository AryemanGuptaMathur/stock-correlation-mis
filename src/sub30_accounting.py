"""
sub30_accounting.py
-------------------
Final split of the 2,054 CRSP windows at k = 30, combining the certificates
(paper/results/crsp_part_a_windows.csv) with the exact values for the 14
undetermined windows (results/undetermined_exact.csv), and the maximal
contiguous runs of sub-30 windows on the 5-day grid.

Basis per window: 'certificate_lower' (alpha_low >= 30, constructed set),
'certificate_upper' (alpha_up < 30, clique partition), 'exact' (solver).

Output: results/sub30_accounting.json
"""
import os, json
import pandas as pd
from common import PAPER_RES, RES, K

w=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv"))
u=pd.read_csv(os.path.join(RES,"undetermined_exact.csv")).set_index("date")
assert (u.status=="exact").all()
below=[]; basis=[]
for _,r in w.iterrows():
    if r.alpha_up<K: below.append(True); basis.append("certificate_upper")
    elif r.alpha_low>=K: below.append(False); basis.append("certificate_lower")
    else: below.append(bool(u.loc[r.date,"alpha_exact"]<K)); basis.append("exact")
w["below"]=below; w["basis"]=basis
runs=[]
for i in w.index[w.below]:
    if runs and i==runs[-1][-1]+1: runs[-1].append(i)
    else: runs.append([i])
out=dict(n_windows=len(w),n_below_30=int(w.below.sum()),n_at_least_30=int((~w.below).sum()),
    undetermined_remaining=0,
    by_basis={f"{b}_{'below' if v else 'atleast'}":int(c) for (b,v),c in w.groupby(["basis","below"]).size().items()},
    runs=[dict(start=w.date[r[0]],end=w.date[r[-1]],windows=len(r),
               n_exact_basis=int((w.basis[r]=="exact").sum())) for r in runs])
json.dump(out,open(os.path.join(RES,"sub30_accounting.json"),"w"),indent=2)
print(json.dumps(out,indent=1))
