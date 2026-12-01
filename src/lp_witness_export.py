"""
lp_witness_export.py
--------------------
Exports the fractional clique cover behind each LP-certified window, so that
the certificate can be checked without our solver code (verify_lp_witness.py).

For every window that lp_certificate.py reports as LP-certified, the
certificate is rebuilt exactly as there (same cliques, same HiGHS LP, weights
rounded up to integers over D = 10^6, deficits topped up through singleton
cliques), and every clique with a positive integer weight is written out with
its vertex numbers (ascending PERMNO order within the window, as in
sweep_sets.jsonl). No returns, prices or CRSP identifiers are written.

A window's record: date, n, edges, denominator D, the integer weights Y_Q and
clique memberships, sum(Y), and the value it certifies, floor(sum(Y)/D).

Outputs: results/lp_witnesses.jsonl.gz, results/lp_witnesses_summary.json
"""
import os, json, gzip, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from common import load_panel, window_graph, RES
import cpsat_exact as cp
from rerun import clique_partition

PROCS=int(os.environ.get("PROCS","5")); D=10**6
OUT=os.path.join(RES,"lp_witnesses.jsonl.gz")

_P=None
def _init():
    global _P; _P=load_panel()

def run(d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); n=A.shape[0]
    cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]; n_single_start=len(cl); cl+=[[v] for v in range(n)]
    rows=np.concatenate([np.asarray(Q) for Q in cl]); cols=np.concatenate([np.full(len(Q),j) for j,Q in enumerate(cl)])
    M=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,len(cl)))
    res=linprog(np.ones(len(cl)),A_ub=-M,b_ub=-np.ones(n),bounds=(0,None),method="highs")
    y=np.clip(res.x,0,None); Y=np.ceil(y*D-1e-12).astype(np.int64); Y[Y<0]=0
    cov=np.asarray(M.astype(np.int64)@Y).ravel()
    for v_ in np.flatnonzero(cov<D): Y[n_single_start+v_]+=D-cov[v_]
    sup=[(int(Y[j]),sorted(int(v) for v in cl[j])) for j in np.flatnonzero(Y>0)]
    total=sum(w for w,_ in sup)
    return dict(date=d,n=int(n),edges=int(A.sum()//2),denominator=D,sum_weights=int(total),certified_value=int(total//D),
                cliques=[dict(weight=w,vertices=Q) for w,Q in sup])

def main():
    t0=time.time(); lc=pd.read_csv(os.path.join(RES,"lp_certificate.csv")); tight=lc[lc.lp_tight].date.tolist()
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).set_index("date").value
    with Pool(PROCS,initializer=_init) as pool: recs=pool.map(run,tight,chunksize=4)
    recs.sort(key=lambda r:r["date"])
    with gzip.open(OUT,"wt") as fo:
        for r in recs: fo.write(json.dumps(r,separators=(",",":"))+"\n")
    match=sum(r["certified_value"]==int(sw[r["date"]]) for r in recs)
    S=dict(windows=len(recs),certified_value_equals_alpha=int(match),denominator=D,
           cliques_total=int(sum(len(r["cliques"]) for r in recs)),cliques_per_window_median=float(np.median([len(r["cliques"]) for r in recs])),
           largest_clique=int(max(len(c["vertices"]) for r in recs for c in r["cliques"])),
           file_bytes=os.path.getsize(OUT),runtime_s=round(time.time()-t0,1))
    json.dump(S,open(os.path.join(RES,"lp_witnesses_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
