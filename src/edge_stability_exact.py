"""
edge_stability_exact.py
-----------------------
Exact alpha on the graph of sampling-stable edges. Same procedure as
paper/src/21_frontier_robustness.py part F: for eight key windows, resample the
60 daily return rows i.i.d. with replacement B = 200 times, record how often
each edge (correlation >= 0.5) appears, and keep the edges of the estimated
graph that appear in at least a fraction q of resamples. The long paper reports
only bounds on these graphs (from a fast clique cover); here alpha is solved
exactly for q in {0.5, 0.75, 0.9}. The random stream is this script's own
(seed below), so stable-edge counts can differ slightly from the long paper's.

Outputs: results/edge_stability_exact.csv, results/edge_stability_exact_summary.json
"""
import os, json
import numpy as np, pandas as pd
from common import load_panel, RES, W, TAU, K
import cpsat_exact as cp
from rerun import clique_partition
from threshold_deletion import min_degree_greedy

SEED=20260706; B=200; QS=(0.5,0.75,0.9)
KEYS=["2020-03-18","2008-12-10","2011-10-19","1987-10-29","2017-12-08","1993-01-05","2002-10-15","2015-10-05"]

def cmat(X): return np.nan_to_num(np.corrcoef(X,rowvar=False),nan=0.0)

def solve(A):
    cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
    return cp.solve(A,hint=min_degree_greedy(A),seconds=600,cliques=cl)

def main():
    R,Rv,dates=load_panel(); rng=np.random.default_rng(SEED); rows=[]
    for d in KEYS:
        e=dates.get_loc(pd.Timestamp(d))+1; blk=Rv[e-W:e]; X=blk[:,~np.isnan(blk).any(axis=0)]; n=X.shape[1]
        A=(cmat(X)>=TAU).astype(np.int8); np.fill_diagonal(A,0)
        cnt=np.zeros((n,n))
        for _ in range(B): cnt+=(cmat(X[rng.integers(0,W,size=W)])>=TAU)
        p=cnt/B; base=solve(A)
        for q in QS:
            Aq=((p>=q)&(A>0)).astype(np.int8); np.fill_diagonal(Aq,0); s=solve(Aq)
            rows.append(dict(date=d,n=n,edges=int(A.sum()//2),q=q,edges_stable=int(Aq.sum()//2),alpha=base["value"],
                             alpha_status=base["status"],alpha_stable=s["value"],stable_status=s["status"],seconds=s["seconds"]))
            print(rows[-1],flush=True)
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"edge_stability_exact.csv"),index=False)
    out=dict(B=B,seed=SEED,all_optimal=bool(((df.alpha_status=="OPTIMAL")&(df.stable_status=="OPTIMAL")).all()),
             windows={d:{str(r.q):dict(edges_stable=int(r.edges_stable),alpha=int(r.alpha),alpha_stable=int(r.alpha_stable),
                     crosses_30=bool(r.alpha<K<=r.alpha_stable)) for r in g.itertuples()} for d,g in df.groupby("date")})
    json.dump(out,open(os.path.join(RES,"edge_stability_exact_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
