"""
sweep.py
--------
Full sweep of the 2,054 CRSP windows with CP-SAT, single worker, LIMIT
seconds, hinted with the min-degree greedy. Formulation: at-most-one
constraints over an edge clique cover of G plus the classes of a greedy clique
partition of G (rerun.clique_partition), with CP-SAT linearization level 2 so
the LP relaxation of those constraints is used. The earlier run without the
partition and at the default linearization level is kept as results/sweep_v1.*.
One row per window with status, value, proven bound, time, an independence
check of the returned set, and a bracket check (found set <= ceiling, proven
bound >= constructed set, and for OPTIMAL rows the value inside the bracket) against the certificates in
paper/results/crsp_part_a_windows.csv. The returned set is written as vertex
numbers (see common.py) to results/sweep_sets.jsonl so it can be re-checked without this code.

Rows are appended as windows finish, and windows already in the output are
skipped, so the run can be stopped and resumed.

Outputs: results/sweep.csv, results/sweep_sets.jsonl
"""
import os, json, time, csv
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, is_independent, PAPER_RES, RES
import cpsat_exact as cp
from rerun import clique_partition
from threshold_deletion import min_degree_greedy

LIMIT=float(os.environ.get("LIMIT","120")); PROCS=int(os.environ.get("PROCS","4"))
OUT=os.path.join(RES,"sweep.csv"); SETS=os.path.join(RES,"sweep_sets.jsonl")
COLS=["date","n","edges","density","alpha_low","alpha_up","greedy_ours","status","value","bound","seconds",
      "n_cliques","independent","in_bracket","best_upper","exact"]

_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P; A,perm=window_graph(R,Rv,dates,r["date"]); n=A.shape[0]
    g=min_degree_greedy(A)
    cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
    s=cp.solve(A,hint=g,seconds=LIMIT,cliques=cl)
    ind=bool(is_independent(A,s["solution"])) if s["solution"] is not None else None
    v=s["value"]; bu=min(int(r["alpha_up"]),s["bound"])
    rec=dict(date=r["date"],n=n,edges=int(A.sum()//2),density=round(float(A.sum()/(n*(n-1))),6),
             alpha_low=int(r["alpha_low"]),alpha_up=int(r["alpha_up"]),greedy_ours=len(g),status=s["status"],
             value=v,bound=s["bound"],seconds=s["seconds"],n_cliques=s["n_cliques"],independent=ind,
             in_bracket=bool(v is not None and v<=r["alpha_up"] and s["bound"]>=r["alpha_low"]
                             and (s["status"]!="OPTIMAL" or r["alpha_low"]<=v)),
             best_upper=bu,exact=bool(s["status"]=="OPTIMAL"))
    sol=[int(i) for i in s["solution"]] if s["solution"] is not None else None
    return rec,sol

def main():
    w=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv"))[["date","alpha_low","alpha_up"]]
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set()
    todo=[r for r in w.to_dict(orient="records") if r["date"] not in done]
    print(f"{len(todo)} windows to run, {len(done)} already done, limit {LIMIT}s, {PROCS} processes",flush=True)
    new=not os.path.exists(OUT); t0=time.time()
    with open(OUT,"a",newline="") as fo, open(SETS,"a") as fs, Pool(PROCS,initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,(rec,sol) in enumerate(pool.imap_unordered(run,todo,chunksize=1)):
            wr.writerow(rec); fo.flush()
            fs.write(json.dumps(dict(date=rec["date"],status=rec["status"],vertices=sol))+"\n"); fs.flush()
            if (i+1)%25==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)

if __name__=="__main__": main()
