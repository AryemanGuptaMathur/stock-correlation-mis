"""
null_extra.py
-------------
Adds VCSolver and KaMIS to the null controls of benchmark.py (the 30 frontier
windows, G(n,m) and degree-preserving rewiring, same seeds, 300 s limit), so
that the contrast between real, rewired and uniform random graphs does not rest
on CP-SAT and PMC alone. These runs shared the machine with the theta re-solve,
so only solved-within-limit status and values are used, not times.
SOLVER env picks vcs or kamis; rows go to results/benchmark_null_extra_<solver>.csv.
"""
import os, csv, time
import numpy as np, pandas as pd
import benchmark as B
from common import load_panel, window_graph, is_independent, RES

def main():
    s=os.environ["SOLVER"]; out=os.path.join(RES,f"benchmark_null_extra_{s}.csv")
    done=set(map(tuple,pd.read_csv(out)[["kind","date"]].values)) if os.path.exists(out) else set()
    R,Rv,dates=load_panel(); fr=pd.read_csv(os.path.join(RES,"frontier.csv")).date.tolist(); new=not os.path.exists(out)
    with open(out,"a",newline="") as fo:
        wr=csv.DictWriter(fo,fieldnames=B.COLS)
        if new: wr.writeheader()
        for d in fr:
            for kind in ("gnp","rewire"):
                if (kind,d) in done: continue
                A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d))
                A=B.gnp(A.shape[0],int(A.sum()//2),np.random.default_rng([B.SEED,e])) if kind=="gnp" else B.rewire(A,B.SEED+e)
                n=A.shape[0]; ok,val,sec,S=B.SOLVERS[s](A,300)
                valid=None if S is None else bool(is_independent(A,S)) and val==len(S)
                wr.writerow(dict(instance=f"{kind}:{d}",kind=kind,date=d,n=n,edges=int(A.sum()//2),density=round(float(A.sum()/(n*(n-1))),6),
                                 solver=s,solved=bool(ok),value=val,seconds=round(sec,3),valid=valid)); fo.flush(); print(kind,d,ok,val,flush=True)

if __name__=="__main__": main()
