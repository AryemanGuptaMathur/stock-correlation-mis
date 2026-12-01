"""
ablation2.py
------------
Expanded linearization ablation (Referee 2, items 1-2). On the fixed sample of
every tenth window (206), CP-SAT solves model (1) with the same clique family,
no starting solution, one worker and a 120 s limit, at linearization level 1
(default) and 2, with random seeds 0, 1, 2. Recorded: status, value, bound,
wall time, branches and conflicts. Separately, at each level, a root-only run
(max_number_of_conflicts = 0) records the bound CP-SAT proves before any
search, which includes presolve, the linear relaxation and its cuts; comparing
it with alpha shows how much of each window is closed at the root.

Outputs: results/ablation2.csv, results/ablation2_summary.json
"""
import os, json, csv, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from ortools.sat.python import cp_model
from common import load_panel, window_graph, RES
import cpsat_exact as cp
from rerun import clique_partition

LIMIT=120.0; SEEDS=(0,1,2); OUT=os.path.join(RES,"ablation2.csv")
COLS=["date","level","seed","mode","status","value","bound","seconds","branches","conflicts"]

def build(A,cl):
    m=cp_model.CpModel(); x=[m.NewBoolVar(f"x{i}") for i in range(A.shape[0])]
    for Q in cl: m.AddAtMostOne(x[i] for i in Q)
    m.Maximize(sum(x)); return m,x

def solve(m,x,level,seed,root):
    s=cp_model.CpSolver(); p=s.parameters; p.num_workers=1; p.max_time_in_seconds=LIMIT; p.linearization_level=level; p.random_seed=seed
    if root: p.max_number_of_conflicts=0
    st=s.Solve(m); ok=st in (cp_model.OPTIMAL,cp_model.FEASIBLE)
    return dict(status=s.StatusName(st),value=int(s.ObjectiveValue()) if ok else None,bound=int(np.floor(s.BestObjectiveBound()+1e-6)),
                seconds=round(s.WallTime(),3),branches=s.NumBranches(),conflicts=s.NumConflicts())

_P=None
def _init():
    global _P; _P=load_panel()

def run(d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]; rows=[]
    for level in (1,2):
        m,x=build(A,cl); rows.append(dict(date=d,level=level,seed=0,mode="root",**solve(m,x,level,0,True)))
        for seed in SEEDS:
            m,x=build(A,cl); rows.append(dict(date=d,level=level,seed=seed,mode="full",**solve(m,x,level,seed,False)))
    return rows

def main():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date"); sample=sw.date.iloc[::10].tolist()
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set(); todo=[d for d in sample if d not in done]
    new=not os.path.exists(OUT); t0=time.time()
    with open(OUT,"a",newline="") as fo, Pool(int(os.environ.get("PROCS","4")),initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rows in enumerate(pool.imap_unordered(run,todo,chunksize=1)):
            for r in rows: wr.writerow(r)
            fo.flush()
            if (i+1)%20==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
    summarize()

def summarize():
    d=pd.read_csv(OUT); a=pd.read_csv(os.path.join(RES,"sweep.csv"))[["date","value"]].rename(columns={"value":"alpha"}); d=d.merge(a,on="date")
    full=d[d["mode"]=="full"]; root=d[d["mode"]=="root"]
    S=dict(windows=int(d.date.nunique()),seeds=list(SEEDS),limit_s=LIMIT,levels={})
    for lev in (1,2):
        f=full[full.level==lev]; r=root[root.level==lev]
        S["levels"][lev]=dict(runs=int(len(f)),optimal_runs=int((f.status=="OPTIMAL").sum()),
            windows_optimal_all_seeds=int(f.groupby("date").status.apply(lambda s:(s=="OPTIMAL").all()).sum()),
            median_s=float(f.seconds.median()),sgm_s=float(np.exp(np.log(f.seconds+1).mean())-1),median_branches=float(f.branches.median()),
            root_closed=int((r.bound==r.alpha).sum()),root_gap_median=float((r.bound-r.alpha).median()),root_gap_max=int((r.bound-r.alpha).max()))
    json.dump(S,open(os.path.join(RES,"ablation2_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
