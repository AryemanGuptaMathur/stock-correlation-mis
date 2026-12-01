"""
ablation_linearization.py
-------------------------
Clean ablation of one CP-SAT setting. Same model (edge clique cover plus the
clique-partition classes), same greedy hint, same single worker, same 120 s
limit, same windows; only linearization_level changes (1 = CP-SAT default,
2 = full LP relaxation of the at-most-one constraints). Windows: the fixed
frontier sample of results/frontier.csv (three per density decile, 30 in all).
Run on an otherwise idle machine, one solve at a time, so times are comparable.

Outputs: results/ablation_linearization.csv, results/ablation_linearization_summary.json
"""
import os, json
import pandas as pd
from common import load_panel, window_graph, RES
import cpsat_exact as cp
from rerun import clique_partition
from threshold_deletion import min_degree_greedy

LIMIT=float(os.environ.get("LIMIT","120"))

def main():
    f=pd.read_csv(os.path.join(RES,"frontier.csv"))[["date","decile","density_t50"]]
    R,Rv,dates=load_panel(); rows=[]
    for _,r in f.iterrows():
        A,_=window_graph(R,Rv,dates,r.date); g=min_degree_greedy(A)
        cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
        for lev in (1,2):
            s=cp.solve(A,hint=g,seconds=LIMIT,cliques=cl,linearization=lev)
            rows.append(dict(date=r.date,decile=r.decile,density=r.density_t50,level=lev,status=s["status"],
                             value=s["value"],bound=s["bound"],seconds=s["seconds"]))
            print(rows[-1],flush=True)
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"ablation_linearization.csv"),index=False)
    out={f"level{l}":dict(optimal=int((x.status=="OPTIMAL").sum()),windows=int(len(x)),median_seconds=float(x.seconds.median()),
                          max_gap=int((x.bound-x.value).max())) for l,x in df.groupby("level")}
    out["limit_s"]=LIMIT
    json.dump(out,open(os.path.join(RES,"ablation_linearization_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
