"""
theta.py
--------
Lovasz theta number on the fixed 30-window frontier sample (three per density
decile, results/frontier.csv), to place the gap of the simple bounds:
alpha(G) <= theta(G) <= chi-bar(G) <= computed clique partition.

theta(G) = max <J, X>  s.t.  X PSD, tr X = 1, X_ij = 0 for every edge ij of G,
solved with SCS through cvxpy (run with .venv/bin/python). Solver status,
primal objective, and the residual of the edge constraints and of the PSD
constraint (smallest eigenvalue of X) are recorded. A computed theta below the
exact alpha is treated as a numerical failure, never as a counterexample.

Outputs: results/theta.csv, results/theta_summary.json
"""
import os, json, time, csv
import numpy as np, pandas as pd, cvxpy as cp
from common import load_panel, window_graph, RES

EPS=float(os.environ.get("EPS","1e-5")); MAXIT=int(os.environ.get("MAXIT","10000"))
SHARD=int(os.environ.get("SHARD","0")); NSHARD=int(os.environ.get("NSHARD","1"))
OUT=os.path.join(RES,f"theta_part{SHARD}.csv" if NSHARD>1 else "theta.csv")
COLS=["date","n","edges","density","alpha","partition","theta","status","edge_resid","min_eig","seconds","scs_iters","valid"]

def theta(A):
    n=A.shape[0]; X=cp.Variable((n,n),symmetric=True); I,J=np.nonzero(np.triu(A,1))
    cons=[X>>0,cp.trace(X)==1]
    if len(I): cons.append(X[I,J]==0)
    pr=cp.Problem(cp.Maximize(cp.sum(X)),cons); st=time.time()
    pr.solve(solver=cp.SCS,eps_abs=EPS,eps_rel=EPS,max_iters=MAXIT,verbose=False)
    Xv=X.value; res=float(np.abs(Xv[I,J]).max()) if len(I) else 0.0
    return pr.status,float(pr.value),res,float(np.linalg.eigvalsh((Xv+Xv.T)/2).min()),time.time()-st,pr.solver_stats.num_iters

def main():
    f=pd.read_csv(os.path.join(RES,"frontier.csv"))[["date"]]
    t=pd.read_csv(os.path.join(RES,"results_table.csv")).set_index("end_date")
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set()
    R,Rv,dates=load_panel(); new=not os.path.exists(OUT)
    with open(OUT,"a",newline="") as fo:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for k,d in enumerate(f.date):
            if d in done or k%NSHARD!=SHARD: continue
            A,_=window_graph(R,Rv,dates,d); st,val,res,me,sec,it=theta(A); a=int(t.loc[d,"exact_alpha"]); p=int(t.loc[d,"cliquecover_ub"])
            rec=dict(date=d,n=A.shape[0],edges=int(A.sum()//2),density=float(t.loc[d,"density"]),alpha=a,partition=p,theta=round(val,4),status=st,
                     edge_resid=res,min_eig=me,seconds=round(sec,1),scs_iters=it,valid=bool(st=="optimal" and val>=a-1e-3))
            wr.writerow(rec); fo.flush(); print(rec,flush=True)
    if NSHARD>1: return
    summarize()

def summarize():
    import glob
    parts=[pd.read_csv(p) for p in glob.glob(os.path.join(RES,"theta_part*.csv"))]+([pd.read_csv(os.path.join(RES,"theta.csv"))] if os.path.exists(os.path.join(RES,"theta.csv")) else [])
    d=pd.concat(parts).drop_duplicates("date"); d.to_csv(os.path.join(RES,"theta.csv"),index=False); v=d[d.valid]
    v=v.assign(up=v.partition-v.alpha,th=v.theta-v.alpha)
    S=dict(windows=len(d),valid=int(len(v)),invalid=d.loc[~d.valid,"date"].tolist(),
           theta_minus_alpha=dict(median=float(v.th.median()),max=float(v.th.max())),
           share_of_partition_gap_closed_by_theta=round(float(((v.partition-v.theta).sum())/max(v.up.sum(),1e-9)),3),
           floor_theta_equals_alpha=int((np.floor(v.theta+1e-4)==v.alpha).sum()),eps=EPS)
    json.dump(S,open(os.path.join(RES,"theta_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
