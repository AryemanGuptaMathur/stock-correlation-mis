"""
rfactor_fit.py
--------------
Fitted r-factor graphs, r = 1..5, solved exactly (Referee 3, item 4). For each
window: standardize the 60 x n block, take the first r principal component
scores (orthogonal), and set h_i in R^r with h_ik = corr(r_i, score_k) (sign of
each component chosen so that most entries are positive). The fitted graph
joins i != j when h_i . h_j >= tau. Its independence number is solved with the
note's exact model (cpsat_exact with the clique family of sweep.py). For r = 1
it must equal alpha_fit from one_factor_fit.csv (closed form, Proposition 1).

Per window and r: alpha_fit(r), status, fitted edge count, and edge Jaccard
with the estimated graph; alpha(G) from results/results_table.csv.
Window set: every 5th window in date order (411 windows), fixed in advance.

Outputs: results/rfactor_fit.csv, results/rfactor_fit_summary.json
"""
import os, json, csv, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, W, TAU, RES
import cpsat_exact as cp
from rerun import clique_partition
from threshold_deletion import min_degree_greedy

RS=(1,2,3,4,5); LIMIT=float(os.environ.get("LIMIT","300")); PROCS=int(os.environ.get("PROCS","4"))
OUT=os.path.join(RES,"rfactor_fit.csv")
COLS=["date","r","n","edges","edges_fit","jaccard","alpha","alpha_fit","status","bound","seconds"]

def loadings(blk,r):
    Z=(blk-blk.mean(0))/blk.std(0,ddof=1)
    U,S,Vt=np.linalg.svd(Z,full_matrices=False); H=np.zeros((Z.shape[1],r))
    for k in range(r):
        sc=Z@Vt[k]; sc=(sc-sc.mean())/sc.std(ddof=1); h=(Z*sc[:,None]).sum(0)/(len(sc)-1)
        if (h>0).sum()<(h<0).sum(): h=-h
        H[:,k]=h
    return H

_P=None
def _init():
    global _P; _P=load_panel()

def run(task):
    d,alpha=task; R,Rv,dates=_P
    e=dates.get_loc(pd.Timestamp(d))+1; blk=Rv[e-W:e]; blk=blk[:,~np.isnan(blk).any(axis=0)]
    C=np.nan_to_num(np.corrcoef(blk,rowvar=False),nan=0.0); A=(C>=TAU).astype(np.int8); np.fill_diagonal(A,0)
    iu=np.triu_indices(A.shape[0],1); a=A[iu].astype(bool); rows=[]
    for r in RS:
        H=loadings(blk,r); F=(H@H.T>=TAU).astype(np.int8); np.fill_diagonal(F,0); f=F[iu].astype(bool)
        cl=cp.edge_clique_cover(F)+[Q for Q in clique_partition(F) if len(Q)>1]
        s=cp.solve(F,hint=min_degree_greedy(F),seconds=LIMIT,cliques=cl)
        un=int((a|f).sum())
        rows.append(dict(date=d,r=r,n=A.shape[0],edges=int(a.sum()),edges_fit=int(f.sum()),jaccard=round(float((a&f).sum()/un),4) if un else 1.0,
                         alpha=int(alpha),alpha_fit=s["value"] if s["status"]=="OPTIMAL" else None,status=s["status"],bound=s["bound"],seconds=s["seconds"]))
    return rows

def main():
    t=pd.read_csv(os.path.join(RES,"results_table.csv")).sort_values("end_date")
    t=t.iloc[::5]; todo=list(zip(t.end_date,t.exact_alpha))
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
    d=pd.read_csv(OUT); of=pd.read_csv(os.path.join(RES,"one_factor_fit.csv"))[["date","alpha_fit"]].rename(columns={"alpha_fit":"closed_form"})
    r1=d[d.r==1].merge(of,on="date"); S=dict(windows=int(d.date.nunique()),r1_matches_closed_form=int((r1.alpha_fit==r1.closed_form).sum()),r1_compared=int(len(r1)))
    d["diff"]=d.alpha_fit-d.alpha; d["ratio"]=d.alpha_fit/d.alpha
    S["by_r"]={int(r):dict(optimal=int((g.status=="OPTIMAL").sum()),diff_median=float(g["diff"].median()),diff_min=float(g["diff"].min()),diff_max=float(g["diff"].max()),
               ratio_median=round(float(g.ratio.median()),3),jaccard_median=float(g.jaccard.median()),above_alpha=int((g["diff"]>0).sum()),below_alpha=int((g["diff"]<0).sum()))
               for r,g in d.groupby("r")}
    json.dump(S,open(os.path.join(RES,"rfactor_fit_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
