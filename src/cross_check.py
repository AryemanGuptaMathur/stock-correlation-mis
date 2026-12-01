"""
cross_check.py
--------------
Second-method cross-check of every exact value so far (results/exact_combined.csv):
CP-SAT on the edge-clique-cover formulation (cpsat_exact.py), single worker,
600 s per window. For each window: status, value, proven bound, runtime, an
independence check of the CP-SAT set in G, and agreement with the max-clique
value. Agreement is asserted only when CP-SAT returns OPTIMAL.

Outputs: results/cross_check.csv, results/cross_check_summary.json
"""
import os, json, time, platform
import pandas as pd
import ortools
from common import load_panel, window_graph, is_independent, RES
import cpsat_exact as cp

SECONDS=float(os.environ.get("CPSAT_SECONDS","600"))

def main():
    t0=time.time(); R,Rv,dates=load_panel()
    ex=pd.read_csv(os.path.join(RES,"exact_combined.csv")); rows=[]
    for _,r in ex.iterrows():
        A,_=window_graph(R,Rv,dates,r.date)
        s=cp.solve(A,seconds=SECONDS)
        rec=dict(date=r.date,n=A.shape[0],alpha_clique=int(r.alpha_exact),status_cpsat=s["status"],
                 value_cpsat=s["value"],bound_cpsat=s["bound"],time_cpsat=s["seconds"],n_cliques=s["n_cliques"],
                 cpsat_set_independent=bool(is_independent(A,s["solution"])) if s["solution"] is not None else None)
        rec["agree"]=bool(s["status"]=="OPTIMAL" and s["value"]==s["bound"]==int(r.alpha_exact)) if s["status"]=="OPTIMAL" else None
        rows.append(rec); print(rec,flush=True)
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"cross_check.csv"),index=False)
    opt=df[df.status_cpsat=="OPTIMAL"]
    out=dict(n_windows=len(df),n_optimal=int(len(opt)),statuses=df.status_cpsat.value_counts().to_dict(),
             n_agree=int(opt.agree.sum()),n_disagree=int((~opt.agree.astype(bool)).sum()),
             all_sets_independent=bool(df.cpsat_set_independent.dropna().all()),
             median_seconds=float(df.time_cpsat.median()),max_seconds=float(df.time_cpsat.max()),
             time_limit_s=SECONDS,workers=1,ortools=ortools.__version__,python=platform.python_version(),
             runtime_s=round(time.time()-t0,1))
    json.dump(out,open(os.path.join(RES,"cross_check_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
