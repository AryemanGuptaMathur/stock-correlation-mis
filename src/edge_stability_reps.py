"""
edge_stability_reps.py
----------------------
Replicated stable-edge experiment (Referee 2, item 6). Same windows as
edge_stability_exact.py, but with the stationary bootstrap used in
sensitivity.py (mean block length 7, wrap-around), B = 1000 resamples per
replication, and 20 independent replications per window. For q in {0.75, 0.9}
the edges of the estimated graph present in at least a fraction q of the
resamples are kept and alpha is solved exactly. Reports the distribution of
alpha_stable over replications.

Outputs: results/edge_stability_reps.csv, results/edge_stability_reps_summary.json
"""
import os, json, csv, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, RES, W, TAU, K
import cpsat_exact as cp
from rerun import clique_partition
from threshold_deletion import min_degree_greedy
from sensitivity import stationary_rows

SEED=20261022; B=1000; REPS=20; QS=(0.75,0.9)
KEYS=["2020-03-18","2008-12-10","2011-10-19","1987-10-29","2017-12-08","1993-01-05","2002-10-15","2015-10-05"]
OUT=os.path.join(RES,"edge_stability_reps.csv")
COLS=["date","rep","q","edges","edges_stable","alpha","alpha_stable","status"]

def cmat(X): return np.nan_to_num(np.corrcoef(X,rowvar=False),nan=0.0)
def solve(A):
    cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
    return cp.solve(A,hint=min_degree_greedy(A),seconds=600,cliques=cl)

_P=None
def _init():
    global _P; _P=load_panel()

def run(task):
    d,rep=task; R,Rv,dates=_P; e=dates.get_loc(pd.Timestamp(d))+1; blk=Rv[e-W:e]; X=blk[:,~np.isnan(blk).any(axis=0)]
    A=(cmat(X)>=TAU).astype(np.int8); np.fill_diagonal(A,0); rng=np.random.default_rng([SEED,int(e),rep]); cnt=np.zeros(A.shape)
    for _ in range(B): cnt+=(cmat(X[stationary_rows(W,rng)])>=TAU)
    p=cnt/B; base=solve(A)["value"]; out=[]
    for q in QS:
        Aq=((p>=q)&(A>0)).astype(np.int8); np.fill_diagonal(Aq,0); s=solve(Aq)
        out.append(dict(date=d,rep=rep,q=q,edges=int(A.sum()//2),edges_stable=int(Aq.sum()//2),alpha=base,alpha_stable=s["value"],status=s["status"]))
    return out

def main():
    done=set(map(tuple,pd.read_csv(OUT)[["date","rep"]].drop_duplicates().values)) if os.path.exists(OUT) else set()
    todo=[(d,r) for d in KEYS for r in range(REPS) if (d,r) not in done]; new=not os.path.exists(OUT); t0=time.time()
    with open(OUT,"a",newline="") as fo, Pool(4,initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rows in enumerate(pool.imap_unordered(run,todo,chunksize=1)):
            for r in rows: wr.writerow(r)
            fo.flush()
            if (i+1)%20==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
    d=pd.read_csv(OUT)
    S=dict(B=B,reps=REPS,scheme="stationary bootstrap, mean block 7",all_optimal=bool((d.status=="OPTIMAL").all()),
           windows={dt:{str(q):dict(alpha=int(g.alpha.iloc[0]),min=int(g.alpha_stable.min()),median=float(g.alpha_stable.median()),max=int(g.alpha_stable.max()),
                     reps_below_30=int((g.alpha_stable<K).sum()),edges_stable_min=int(g.edges_stable.min()),edges_stable_max=int(g.edges_stable.max()))
                     for q,g in gg.groupby("q")} for dt,gg in d.groupby("date")})
    json.dump(S,open(os.path.join(RES,"edge_stability_reps_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
