"""
second_pass.py
--------------
Second pass on the frontier windows that neither method closed in the first
pass (results/frontier.csv): CP-SAT, single worker, 1,800 s, hinted with the
min-degree greedy set. Three windows run concurrently, one process each.
For every frontier window it also records the best certified bracket:
  lower = largest independent set found by any method (verified independent)
  upper = min(clique-partition ceiling from paper, CP-SAT proven bound), or the
          exact value where either method proved optimality

Outputs: results/second_pass.csv, results/frontier_brackets.csv,
         results/frontier_brackets_summary.json
"""
import os, json, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import load_panel, window_graph, is_independent, RES
import cpsat_exact as cp
from threshold_deletion import min_degree_greedy

LIMIT=float(os.environ.get("LIMIT","1800"))

_P=None
def _init():
    global _P; _P=load_panel()

def run(d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); s=cp.solve(A,hint=min_degree_greedy(A),seconds=LIMIT)
    rec=dict(date=d,status=s["status"],value=s["value"],bound=s["bound"],seconds=s["seconds"],
             independent=bool(is_independent(A,s["solution"])) if s["solution"] is not None else None)
    print(rec,flush=True); return rec

def main():
    f=pd.read_csv(os.path.join(RES,"frontier.csv"))
    f["solved1"]=(f.status_clique=="OPTIMAL")|(f.status_cpsat=="OPTIMAL")
    spf=os.path.join(RES,"second_pass.csv")
    if os.path.exists(spf) and os.environ.get("RESOLVE")!="1":      # solves already done; rebuild brackets only
        sp=pd.read_csv(spf)
    else:
        with Pool(3,initializer=_init) as pool: rows=pool.map(run,f.loc[~f.solved1,"date"].tolist(),chunksize=1)
        sp=pd.DataFrame(rows,columns=["date","status","value","bound","seconds","independent"]); sp.to_csv(spf,index=False)
    b=f.merge(sp.add_suffix("_2").rename(columns={"date_2":"date"}),on="date",how="left")
    lows=b[["alpha_low","value_clique","value_cpsat","value_2"]].max(axis=1)
    ups=b[["alpha_up","bound_cpsat","bound_2"]].min(axis=1)
    exact=np.where(b.status_clique=="OPTIMAL",b.value_clique,np.where(b.status_cpsat=="OPTIMAL",b.value_cpsat,np.where(b.status_2=="OPTIMAL",b.value_2,np.nan)))
    out=pd.DataFrame(dict(date=b.date,decile=b.decile,density=b.density_t50,best_lower=lows.astype(int),best_upper=ups.astype(int),alpha_exact=exact))
    assert ((out.alpha_exact.isna())|((out.best_lower<=out.alpha_exact)&(out.alpha_exact<=out.best_upper))).all()
    out.loc[out.alpha_exact.notna(),"best_upper"]=out.alpha_exact      # an OPTIMAL proof is the upper bound
    assert ((out.alpha_exact.isna())|(out.best_lower==out.alpha_exact)).all()
    out["gap"]=out.best_upper-out.best_lower
    out.to_csv(os.path.join(RES,"frontier_brackets.csv"),index=False)
    op=out[out.alpha_exact.isna()]
    summ=dict(n_windows=len(out),solved_first_pass=int(f.solved1.sum()),solved_after_second_pass=int(out.alpha_exact.notna().sum()),
              open_windows=op.date.tolist(),open_gap_range=[int(op.gap.min()),int(op.gap.max())] if len(op) else None,
              open_density_range=[round(float(op.density.min()),3),round(float(op.density.max()),3)] if len(op) else None,
              first_pass_open_density_range=[round(float(f[~f.solved1].density_t50.min()),3),round(float(f[~f.solved1].density_t50.max()),3)],
              second_pass_limit_s=LIMIT)
    json.dump(summ,open(os.path.join(RES,"frontier_brackets_summary.json"),"w"),indent=2); print(json.dumps(summ,indent=1))

if __name__=="__main__": main()
