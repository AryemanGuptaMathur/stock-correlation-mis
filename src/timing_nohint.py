"""
timing_nohint.py
----------------
Fairness check for results/timing_check.csv: KaMIS gets no starting solution, so
CP-SAT is re-timed on the same 20 ninth-decile windows WITHOUT the greedy hint
(same model, linearization 2, one worker, 600 s), one solve at a time.

Outputs: results/timing_nohint.csv, results/timing_nohint_summary.json
"""
import os, json
import pandas as pd
from common import load_panel, window_graph, RES
import cpsat_exact as cp
from rerun import clique_partition

def main():
    tc=pd.read_csv(os.path.join(RES,"timing_check.csv")); R,Rv,dates=load_panel(); rows=[]
    for dt in tc.date:
        A,_=window_graph(R,Rv,dates,dt); cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
        s=cp.solve(A,hint=None,seconds=600,cliques=cl)
        rows.append(dict(date=dt,status=s["status"],value=s["value"],seconds=s["seconds"])); print(rows[-1],flush=True)
    d=pd.DataFrame(rows).merge(tc[["date","kamis_s","kamis_value","cpsat_s"]],on="date"); d.to_csv(os.path.join(RES,"timing_nohint.csv"),index=False)
    out=dict(windows=len(d),optimal=int((d.status=="OPTIMAL").sum()),agree_kamis=int((d.value==d.kamis_value).sum()),
             nohint_median=float(d.seconds.median()),nohint_max=float(d.seconds.max()),hint_median=float(d.cpsat_s.median()),
             kamis_median=float(d.kamis_s.median()),faster_than_kamis=int((d.seconds<d.kamis_s).sum()),
             ratio_of_medians=round(float(d.kamis_s.median()/d.seconds.median()),1))
    json.dump(out,open(os.path.join(RES,"timing_nohint_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
