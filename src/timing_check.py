"""
timing_check.py
---------------
Clean head-to-head timing on an otherwise idle machine, one solve at a time:
CP-SAT on model (1) (cpsat_exact.solve with the sweep's clique family,
linearization 2, greedy hint) against KaMIS exact branch-and-reduce
(kamis_exact.kamis), both single-threaded with a 600 s limit, on the KaMIS
sample windows in the ninth density decile (the hardest band in Table 1).

Outputs: results/timing_check.csv, results/timing_check_summary.json
"""
import os, json
import pandas as pd
from common import load_panel, window_graph, RES
import cpsat_exact as cp
from rerun import clique_partition
from threshold_deletion import min_degree_greedy
from kamis_exact import kamis

LIMIT=600.0

def main():
    d=pd.read_csv(os.path.join(RES,"solver_comparison.csv")).dropna(subset=["k_solved"])
    d=d[d.decile==9]; R,Rv,dates=load_panel(); rows=[]
    for dt in d.date:
        A,_=window_graph(R,Rv,dates,dt)
        cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
        s=cp.solve(A,hint=min_degree_greedy(A),seconds=LIMIT,cliques=cl); k=kamis(A,LIMIT)
        rows.append(dict(date=dt,cpsat_status=s["status"],cpsat_value=s["value"],cpsat_s=s["seconds"],
                         kamis_solved=k["solved"],kamis_value=k["value"],kamis_s=k["seconds"]))
        print(rows[-1],flush=True)
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"timing_check.csv"),index=False)
    out=dict(windows=len(df),decile=9,limit_s=LIMIT,agree=int((df.cpsat_value==df.kamis_value).sum()),
             cpsat_median=float(df.cpsat_s.median()),cpsat_max=float(df.cpsat_s.max()),
             kamis_median=float(df.kamis_s.median()),kamis_max=float(df.kamis_s.max()),
             cpsat_faster=int((df.cpsat_s<df.kamis_s).sum()),ratio_of_medians=round(float(df.kamis_s.median()/df.cpsat_s.median()),1))
    json.dump(out,open(os.path.join(RES,"timing_check_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
