"""
frontier.py
-----------
Where exact computation stops (handoff next action 5). Deterministic sample:
the 2,054 CRSP windows are split into ten density deciles (density_t50), and
from each decile the windows at the 1/6, 1/2 and 5/6 positions of its sorted
density are taken, 30 windows in all.

Each window is attempted by both exact methods with the same wall-clock limit:
  clique  : max clique on the complement (common.exact_alpha_clique), SIGALRM guard
  cpsat   : CP-SAT, edge-clique-cover formulation (cpsat_exact.solve), single
            worker, hinted with the min-degree greedy set
Both are recorded with status, value, proven bound (CP-SAT) and time. Returned
sets are checked for independence. Where both are OPTIMAL they must agree.
Three windows run concurrently, one process each.

Outputs: results/frontier.csv, results/frontier_summary.json
"""
import os, json, time, signal
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, exact_alpha_clique, is_independent, PAPER_RES, RES
import cpsat_exact as cp
from threshold_deletion import min_degree_greedy

LIMIT=int(os.environ.get("LIMIT","120")); PROCS=int(os.environ.get("PROCS","3"))
class TO(Exception): pass
def _h(s,f): raise TO()

def sample():
    w=pd.read_csv(os.path.join(PAPER_RES,"crsp_part_a_windows.csv")).sort_values("density_t50").reset_index(drop=True)
    w["decile"]=pd.qcut(w.density_t50,10,labels=False); pick=[]
    for dcl,g in w.groupby("decile"):
        g=g.reset_index(drop=True)
        for q in (1/6,1/2,5/6): pick.append(dict(g.iloc[min(len(g)-1,int(q*len(g)))][["date","n","density_t50","alpha_low","alpha_up"]])|dict(decile=int(dcl)))
    return pick

_P=None
def _init():
    global _P; _P=load_panel(); signal.signal(signal.SIGALRM,_h)

def run(p):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,p["date"]); n=A.shape[0]
    rec=dict(p); rec["edges"]=int(A.sum()//2); rec["complement_edges"]=n*(n-1)//2-rec["edges"]
    st=time.time(); signal.alarm(LIMIT)
    try:
        S=exact_alpha_clique(A); signal.alarm(0)
        rec.update(status_clique="OPTIMAL",value_clique=len(S),time_clique=round(time.time()-st,2),clique_set_independent=bool(is_independent(A,S)))
    except TO:
        signal.alarm(0); rec.update(status_clique="TIMEOUT",value_clique=None,time_clique=float(LIMIT),clique_set_independent=None)
    hint=min_degree_greedy(A)
    s=cp.solve(A,hint=hint,seconds=LIMIT)
    rec.update(greedy_ours=len(hint),status_cpsat=s["status"],value_cpsat=s["value"],bound_cpsat=s["bound"],
               time_cpsat=s["seconds"],n_cliques=s["n_cliques"],
               cpsat_set_independent=bool(is_independent(A,s["solution"])) if s["solution"] is not None else None)
    both=rec["status_clique"]=="OPTIMAL" and s["status"]=="OPTIMAL"
    rec["agree"]=bool(rec["value_clique"]==s["value"]==s["bound"]) if both else None
    print({k:rec[k] for k in ("date","decile","density_t50","status_clique","time_clique","status_cpsat","value_cpsat","bound_cpsat","time_cpsat")},flush=True)
    return rec

def main():
    t0=time.time(); picks=sample()
    with Pool(PROCS,initializer=_init) as pool: rows=pool.map(run,picks,chunksize=1)
    df=pd.DataFrame(rows).sort_values("density_t50"); df.to_csv(os.path.join(RES,"frontier.csv"),index=False)
    both=df[df.agree.notna()]
    out=dict(n_windows=len(df),limit_s=LIMIT,concurrent=PROCS,
        clique_optimal=int((df.status_clique=="OPTIMAL").sum()),cpsat_optimal=int((df.status_cpsat=="OPTIMAL").sum()),
        either_optimal=int(((df.status_clique=="OPTIMAL")|(df.status_cpsat=="OPTIMAL")).sum()),
        both_optimal=int(len(both)),disagreements=int((~both.agree.astype(bool)).sum()),
        by_decile=df.groupby("decile").agg(density_min=("density_t50","min"),density_max=("density_t50","max"),
            clique_opt=("status_clique",lambda s:int((s=="OPTIMAL").sum())),cpsat_opt=("status_cpsat",lambda s:int((s=="OPTIMAL").sum())),
            cpsat_time_max=("time_cpsat","max")).reset_index().to_dict(orient="records"),
        runtime_s=round(time.time()-t0,1))
    json.dump(out,open(os.path.join(RES,"frontier_summary.json"),"w"),indent=2,default=float); print(json.dumps(out,indent=1,default=float))

if __name__=="__main__": main()
