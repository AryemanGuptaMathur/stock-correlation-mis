"""
deletion_lower_bound.py
-----------------------
Certified lower bound on the threshold vertex-deletion number. Every induced
2K2, P4 or C4 must lose a vertex, so a family of vertex-disjoint induced copies
gives a lower bound equal to its size. A nestedness violation (u,v) with
a in N(u)\\N[v] and b in N(v)\\N[u] yields one: ua and vb are edges, ub and va
are not, so {u,v,a,b} induces 2K2, P4 or C4 according to uv and ab. Copies are
packed greedily, each verified on the induced subgraph.

Outputs: results/deletion_lower_bound.csv, results/deletion_lower_bound_summary.json
"""
import os, json
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, RES
# Runs on every window in results/results_table.csv (all 2,054 are exact).

FORBIDDEN={(2,(1,1,1,1)),(3,(1,1,2,2)),(4,(2,2,2,2))}   # 2K2, P4, C4 as (edges, degree sequence)

def is_forbidden(A,S):
    sub=A[np.ix_(S,S)]; return (int(sub.sum()//2),tuple(sorted(sub.sum(1).tolist()))) in FORBIDDEN

def pack(A,seed=0):
    n=A.shape[0]; B=A.astype(bool); free=np.ones(n,bool); out=[]
    rng=np.random.default_rng(seed)
    for u in rng.permutation(n):
        if not free[u]: continue
        for v in np.flatnonzero(free):
            if v==u or not free[u]: continue
            a=np.flatnonzero(B[u]&~B[v]&free); a=a[a!=v]
            b=np.flatnonzero(B[v]&~B[u]&free); b=b[b!=u]
            if len(a) and len(b):
                S=[int(u),int(v),int(a[0]),int(b[0])]
                if a[0]==b[0]: continue
                assert is_forbidden(A,S); out.append(S); free[S]=False; break
    return out

_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,r["end_date"])
    lb=max(len(pack(A,s)) for s in range(5))
    return dict(date=r["end_date"],n=int(r["n"]),density=r["density"],deletion_lb=lb,
                greedy_gap=int(r["exact_alpha"]-r["greedy_lb"]),cover_gap=int(r["cliquecover_ub"]-r["exact_alpha"]))

def main():
    t=pd.read_csv(os.path.join(RES,"results_table.csv"))
    with Pool(int(os.environ.get("PROCS","3")),initializer=_init) as pool: rows=pool.map(run,t.to_dict(orient="records"),chunksize=8)
    df=pd.DataFrame(rows).sort_values("date"); df.to_csv(os.path.join(RES,"deletion_lower_bound.csv"),index=False)
    out=dict(n_windows=len(df),deletion_lb=dict(min=int(df.deletion_lb.min()),median=float(df.deletion_lb.median()),max=int(df.deletion_lb.max())),
             deletion_lb_min_date=df.loc[df.deletion_lb.idxmin(),"date"],windows_lb_at_least_10=int((df.deletion_lb>=10).sum()),
             greedy_gap_max=int(df.greedy_gap.max()),cover_gap_max=int(df.cover_gap.max()),
             max_gap=int(max(df.greedy_gap.max(),df.cover_gap.max())),
             windows_lb_exceeds_both_gaps=int(((df.deletion_lb>df.greedy_gap)&(df.deletion_lb>df.cover_gap)).sum()))
    json.dump(out,open(os.path.join(RES,"deletion_lower_bound_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
