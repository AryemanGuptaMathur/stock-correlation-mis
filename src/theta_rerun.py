"""
theta_rerun.py
--------------
Re-solve the theta SDP for the frontier windows whose first run (theta.py,
MAXIT 10000) ended 'optimal_inaccurate', with a larger iteration cap
(MAXIT env, default 60000) at the same tolerance. Run with .venv/bin/python,
SHARD/NSHARD as in theta.py. Rows go to results/theta_rerun_part{SHARD}.csv;
merge_rerun() replaces the inaccurate rows of theta.csv and re-summarizes.
"""
import os, csv
os.environ.setdefault("MAXIT","60000")
import pandas as pd
import theta as T
from common import load_panel, window_graph, RES

def main():
    th=pd.read_csv(os.path.join(RES,"theta.csv")); todo=th[th.status!="optimal"].sort_values("date")
    out=os.path.join(RES,f"theta_rerun_part{T.SHARD}.csv"); done=set(pd.read_csv(out).date) if os.path.exists(out) else set()
    R,Rv,dates=load_panel(); new=not os.path.exists(out)
    with open(out,"a",newline="") as fo:
        wr=csv.DictWriter(fo,fieldnames=T.COLS)
        if new: wr.writeheader()
        for k,(_,r) in enumerate(todo.iterrows()):
            if r.date in done or k%T.NSHARD!=T.SHARD: continue
            A,_=window_graph(R,Rv,dates,r.date); st,val,res,me,sec,it=T.theta(A)
            rec=dict(date=r.date,n=r.n,edges=r.edges,density=r.density,alpha=r.alpha,partition=r.partition,theta=round(val,4),status=st,
                     edge_resid=res,min_eig=me,seconds=round(sec,1),scs_iters=it,valid=bool(st=="optimal" and val>=r.alpha-1e-3))
            wr.writerow(rec); fo.flush(); print(rec,flush=True)

def merge_rerun():
    import glob
    th=pd.read_csv(os.path.join(RES,"theta.csv")); th.to_csv(os.path.join(RES,"theta_first_run.csv"),index=False)
    rr=pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(RES,"theta_rerun_part*.csv"))])
    th=pd.concat([th[~th.date.isin(rr.date)],rr]).sort_values("date"); th.to_csv(os.path.join(RES,"theta.csv"),index=False)
    for p in glob.glob(os.path.join(RES,"theta_part*.csv")): os.rename(p,p.replace("theta_part","theta_first_part"))
    T.summarize()

if __name__=="__main__": main()
