"""
odd_holes.py
------------
Exact witnesses that a window's graph is not perfect: an induced 5-cycle
(C5 is self-complementary, so it is at once an odd hole and an odd antihole;
by the strong perfect graph theorem one induced C5 shows G is not perfect).
Replaces the inference from numerical Lovasz numbers (theta.py), which shows
theta(G) > alpha(G) only up to solver accuracy.

Search: for each edge bc, a in N(b)\\N[c], d in N(c)\\N[b] with a,d
non-adjacent, and e adjacent to a and d outside N[b] u N[c]; then a-b-c-d-e
is an induced C5. Every witness found is re-checked pair by pair. A window
with no C5 is reported as such (it may still contain a longer odd hole or
antihole; no claim of perfection is made).

Outputs: results/odd_holes.csv, results/odd_holes_summary.json
"""
import os, json, csv, time, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, RES

OUT=os.path.join(RES,"odd_holes.csv")

def find_c5(A):
    A=A.astype(bool); n=A.shape[0]; I,J=np.nonzero(np.triu(A,1))
    for b,c in zip(I,J):
        for (b,c) in ((b,c),(c,b)):
            Nb,Nc=A[b].copy(),A[c].copy(); clo=Nb|Nc; clo[b]=clo[c]=True
            Ac=np.flatnonzero(Nb&~Nc); Ac=Ac[Ac!=c]; Dc=np.flatnonzero(Nc&~Nb); Dc=Dc[Dc!=b]
            if len(Ac)==0 or len(Dc)==0: continue
            free=~clo
            AD=A[np.ix_(Ac,Dc)]                       # a-d adjacency
            common=(A[Ac][:,free].astype(np.uint8) @ A[Dc][:,free].T.astype(np.uint8))>0   # some e adjacent to both
            ok=common & ~AD
            if ok.any():
                i,j=np.argwhere(ok)[0]; a,d=int(Ac[i]),int(Dc[j])
                e=int(np.flatnonzero(free & A[a] & A[d])[0]); return [a,int(b),int(c),d,e]
    return None

def is_induced_c5(A,C):
    for x,y in itertools.combinations(range(5),2):
        adj=bool(A[C[x],C[y]]); want=(y-x) in (1,4)
        if adj!=want: return False
    return len(set(C))==5

_P=None
def _init():
    global _P; _P=load_panel()
def run(d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); t=time.time(); C=find_c5(A)
    return dict(date=d,n=A.shape[0],edges=int(A.sum()//2),c5_found=C is not None,c5=" ".join(map(str,C)) if C else "",
                verified=(is_induced_c5(A,C) if C else None),seconds=round(time.time()-t,3))

def main():
    which=os.environ.get("WINDOWS","theta")
    dates=pd.read_csv(os.path.join(RES,"theta.csv")).date.tolist() if which=="theta" else pd.read_csv(os.path.join(RES,"sweep.csv")).date.tolist()
    rows=[]
    with Pool(int(os.environ.get("PROCS","6")),initializer=_init) as pool:
        for r in pool.imap_unordered(run,dates): rows.append(r); print(r["date"],r["c5_found"],r["verified"],r["seconds"],flush=True)
    x=pd.DataFrame(rows).sort_values("date"); out=OUT if which=="all" else OUT.replace(".csv","_theta.csv"); x.to_csv(out,index=False)
    th=pd.read_csv(os.path.join(RES,"theta.csv")).set_index("date"); S=dict(windows=int(len(x)),c5_found=int(x.c5_found.sum()),all_verified=bool(x[x.c5_found].verified.all()))
    if which=="theta":
        th["excess"]=th.theta-th.alpha; big=th[th.excess>0.5].index; xs=x.set_index("date")
        S.update(theta_excess_gt_half=int(len(big)),theta_excess_gt_half_with_c5=int(xs.loc[big].c5_found.sum()),
                 no_c5_dates=xs[~xs.c5_found].index.tolist(),no_c5_theta_excess=[round(float(th.excess[d]),4) for d in xs[~xs.c5_found].index])
    else:
        sw=pd.read_csv(os.path.join(RES,"sweep.csv")).set_index("date"); xs=x.set_index("date")
        S.update(no_c5_density_max=float(sw.density[xs[~xs.c5_found].index].max()) if (~xs.c5_found).any() else None,
                 c5_density_min=float(sw.density[xs[xs.c5_found].index].min()))
    json.dump(S,open(out.replace(".csv","_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
