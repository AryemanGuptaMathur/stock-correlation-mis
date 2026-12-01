"""
rfactor_matched.py
------------------
Matched-density version of rfactor_fit.py (round-2 Devil's Advocate C2, EIC 3):
fitted correlations h_i.h_j are shrunk towards zero, so at the same cutoff the
fitted graph loses most edges and its alpha is mechanically larger. Here, for
each window and r = 1..5, the fitted graph keeps the m pairs with the largest
h_i.h_j, where m is the edge count of the estimated graph, i.e. the cutoff
tau_r is chosen per window so that both graphs have the same number of edges.
alpha of the fitted graph is solved exactly as in rfactor_fit.py.
Same 411 windows (every 5th). The fitted graph is still a positive-threshold
dot-product graph of dimension r when tau_r > 0, which is recorded.

Outputs: results/rfactor_matched.csv, results/rfactor_matched_summary.json
"""
import os, json, csv, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, W, TAU, RES
import cpsat_exact as cp
from rerun import clique_partition
from threshold_deletion import min_degree_greedy
from rfactor_fit import loadings, RS

LIMIT=float(os.environ.get("LIMIT","300")); PROCS=int(os.environ.get("PROCS","4"))
OUT=os.path.join(RES,"rfactor_matched.csv")
COLS=["date","r","n","edges","edges_fit","tau_r","jaccard","alpha","alpha_fit","status","bound","seconds"]

_P=None
def _init():
    global _P; _P=load_panel()

def run(task):
    d,alpha=task; R,Rv,dates=_P
    e=dates.get_loc(pd.Timestamp(d))+1; blk=Rv[e-W:e]; blk=blk[:,~np.isnan(blk).any(axis=0)]
    C=np.nan_to_num(np.corrcoef(blk,rowvar=False),nan=0.0); A=(C>=TAU).astype(np.int8); np.fill_diagonal(A,0)
    n=A.shape[0]; iu=np.triu_indices(n,1); a=A[iu].astype(bool); m=int(a.sum()); rows=[]
    for r in RS:
        H=loadings(blk,r); v=(H@H.T)[iu]; f=np.zeros(len(v),bool)
        if m>0: idx=np.argsort(-v,kind="stable")[:m]; f[idx]=True; tau_r=float(v[idx[-1]])
        else: tau_r=float("nan")
        F=np.zeros((n,n),np.int8); F[iu[0][f],iu[1][f]]=1; F=F|F.T
        cl=cp.edge_clique_cover(F)+[Q for Q in clique_partition(F) if len(Q)>1]
        s=cp.solve(F,hint=min_degree_greedy(F),seconds=LIMIT,cliques=cl); un=int((a|f).sum())
        rows.append(dict(date=d,r=r,n=n,edges=m,edges_fit=int(f.sum()),tau_r=round(tau_r,6),jaccard=round(float((a&f).sum()/un),4) if un else 1.0,
                         alpha=int(alpha),alpha_fit=s["value"] if s["status"]=="OPTIMAL" else None,status=s["status"],bound=s["bound"],seconds=s["seconds"]))
    return rows

def main():
    t=pd.read_csv(os.path.join(RES,"results_table.csv")).sort_values("end_date").iloc[::5]; todo=list(zip(t.end_date,t.exact_alpha))
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set(); todo=[x for x in todo if x[0] not in done]
    print(f"{len(todo)} windows",flush=True); new=not os.path.exists(OUT); t0=time.time()
    with open(OUT,"a",newline="") as fo, Pool(PROCS,initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rows in enumerate(pool.imap_unordered(run,todo,chunksize=1)):
            for r in rows: wr.writerow(r)
            fo.flush()
            if (i+1)%25==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
    summarize()

def summarize():
    d=pd.read_csv(OUT); d["diff"]=d.alpha_fit-d.alpha; d["ratio"]=d.alpha_fit/d.alpha
    S=dict(windows=int(d.date.nunique()),by_r={})
    for r,g in d.groupby("r"):
        S["by_r"][int(r)]=dict(optimal=int((g.status=="OPTIMAL").sum()),tau_r_positive=int((g.tau_r>0).sum()),edges_equal=int((g.edges==g.edges_fit).sum()),
            diff_median=float(g["diff"].median()),diff_min=float(g["diff"].min()),diff_max=float(g["diff"].max()),ratio_median=round(float(g.ratio.median()),3),
            above_alpha=int((g["diff"]>0).sum()),equal_alpha=int((g["diff"]==0).sum()),below_alpha=int((g["diff"]<0).sum()),jaccard_median=float(g.jaccard.median()),
            seconds_median=float(g.seconds.median()),seconds_max=float(g.seconds.max()))
    json.dump(S,open(os.path.join(RES,"rfactor_matched_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
