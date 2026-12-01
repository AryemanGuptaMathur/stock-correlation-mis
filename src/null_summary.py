"""null_summary.py: merge benchmark_null_extra_{vcs,kamis}.csv with the CP-SAT/PMC null rows of
benchmark.csv; per kind, windows solved by each solver and by any; value agreement; invalid sets.
Output: results/null_summary.json"""
import os, json, glob
import numpy as np, pandas as pd
from common import RES
b=pd.read_csv(os.path.join(RES,"benchmark.csv")); b=b[b.kind!="real"]
x=pd.concat([b]+[pd.read_csv(f) for f in glob.glob(os.path.join(RES,"benchmark_null_extra_*.csv"))])
sw=pd.read_csv(os.path.join(RES,"sweep.csv")); edges=np.quantile(sw.density,np.linspace(0,1,11))
x["dec"]=np.clip(np.searchsorted(edges,x.density,side="right"),1,10); S={}
for kind,g in x.groupby("kind"):
    anys=g.groupby("date").solved.any(); vals=g[g.solved].groupby("date").value.nunique()
    S[kind]=dict(windows=int(g.date.nunique()),runs_per_solver={s:int(len(h)) for s,h in g.groupby("solver")},
        solved_by={s:int(h.solved.sum()) for s,h in g.groupby("solver")},solved_by_any=int(anys.sum()),
        solved_by_none_deciles=sorted(set(int(v) for v in g[g.date.isin(anys[~anys].index)].dec)),
        solved_by_none=int((~anys).sum()),values_disagree=int((vals>1).sum()),invalid_sets=int((g.valid==False).sum()))
json.dump(S,open(os.path.join(RES,"null_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))
