"""
highs_exact.py
--------------
Second exact method on all 2,054 windows: the HiGHS MIP solver (scipy.optimize.milp),
a branch-and-cut code independent of CP-SAT, on the clique formulation
max sum x  s.t.  sum_{i in Q} x_i <= 1 for every Q in the edge clique cover and
the clique-partition classes, x binary. Every edge lies in some Q, so feasible
points are independent sets. The returned set is checked for independence and
the value is compared with the CP-SAT sweep (results/sweep.csv).

Rows are appended as windows finish and finished windows are skipped, so the
run can be stopped and resumed.

Outputs: results/highs_exact.csv, results/highs_exact_summary.json
"""
import os, json, time, csv
import numpy as np, pandas as pd, scipy
from multiprocessing import Pool
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
from common import load_panel, window_graph, is_independent, RES
import cpsat_exact as cp
from rerun import clique_partition

LIMIT=float(os.environ.get("LIMIT","600")); PROCS=int(os.environ.get("PROCS","4"))

_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,r["date"]); n=A.shape[0]
    cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
    if not cl:
        return dict(date=r["date"],status_highs="OPTIMAL",value_highs=n,bound_highs=n,time_highs=0.0,independent=True,value_cpsat=int(r["value"]),agree=bool(n==r["value"]))
    rows=np.concatenate([np.asarray(Q) for Q in cl]); cols=np.concatenate([np.full(len(Q),j) for j,Q in enumerate(cl)])
    M=csr_matrix((np.ones(len(rows)),(cols,rows)),shape=(len(cl),n))
    st=time.time()
    res=milp(-np.ones(n),constraints=LinearConstraint(M,-np.inf,1),integrality=np.ones(n),bounds=Bounds(0,1),
             options=dict(time_limit=LIMIT,disp=False,mip_rel_gap=0.0))
    t=round(time.time()-st,2)
    status={0:"OPTIMAL",1:"TIME_LIMIT"}.get(res.status,f"STATUS_{res.status}")
    x=None if res.x is None else np.flatnonzero(res.x>0.5)
    val=None if x is None else len(x)
    bound=int(np.floor(-res.mip_dual_bound+1e-6)) if getattr(res,"mip_dual_bound",None) is not None else None
    ind=bool(is_independent(A,x)) if x is not None else None
    return dict(date=r["date"],status_highs=status,value_highs=val,bound_highs=bound,time_highs=t,independent=ind,
                value_cpsat=int(r["value"]),agree=bool(status=="OPTIMAL" and val==int(r["value"])) if status=="OPTIMAL" else None)

COLS=["date","status_highs","value_highs","bound_highs","time_highs","independent","value_cpsat","agree"]

def main():
    t0=time.time(); sw=pd.read_csv(os.path.join(RES,"sweep.csv")); out_csv=os.path.join(RES,"highs_exact.csv")
    done=set(pd.read_csv(out_csv).date) if os.path.exists(out_csv) else set()
    todo=[r for r in sw.to_dict(orient="records") if r["date"] not in done]
    print(f"{len(todo)} to run, {len(done)} done",flush=True); new=not os.path.exists(out_csv)
    with open(out_csv,"a",newline="") as fo, Pool(PROCS,initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rec in enumerate(pool.imap_unordered(run,todo,chunksize=1)):
            wr.writerow(rec); fo.flush()
            if (i+1)%25==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
    df=pd.read_csv(out_csv).sort_values("date")
    opt=df[df.status_highs=="OPTIMAL"]
    out=dict(n_windows=len(df),statuses=df.status_highs.value_counts().to_dict(),n_agree=int(opt.agree.sum()),
             n_disagree=int((~opt.agree.astype(bool)).sum()),all_sets_independent=bool(df.independent.dropna().all()),
             median_seconds=float(df.time_highs.median()),max_seconds=float(df.time_highs.max()),limit_s=LIMIT,
             scipy=scipy.__version__,runtime_s=round(time.time()-t0,1))
    json.dump(out,open(os.path.join(RES,"highs_exact_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
