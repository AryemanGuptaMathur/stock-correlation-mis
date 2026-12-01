"""
dense_clique_check.py
---------------------
Second exact method on every window with density at least 0.5: alpha(G) as the
clique number of the complement (common.exact_alpha_clique, NetworkX exact
branch-and-bound), compared with the CP-SAT sweep. The complement is sparse in
these windows, so the search is fast. Replaces the earlier ad hoc set of 57
windows with a set defined by a density rule.

Outputs: results/dense_clique_check.csv, results/dense_clique_check_summary.json
"""
import os, json, time
import pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, exact_alpha_clique, is_independent, RES

DMIN=0.5
_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,r["date"]); st=time.time(); S=exact_alpha_clique(A)
    return dict(date=r["date"],density=r["density"],alpha_clique=len(S),alpha_cpsat=int(r["value"]),
                seconds=round(time.time()-st,2),independent=bool(is_independent(A,S)),agree=bool(len(S)==r["value"]))

def main():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")); sw=sw[sw.density>=DMIN]
    with Pool(3,initializer=_init) as pool: rows=pool.map(run,sw.to_dict(orient="records"),chunksize=2)
    df=pd.DataFrame(rows).sort_values("date"); df.to_csv(os.path.join(RES,"dense_clique_check.csv"),index=False)
    out=dict(density_min=DMIN,n_windows=len(df),n_agree=int(df.agree.sum()),all_independent=bool(df.independent.all()),
             max_seconds=float(df.seconds.max()),median_seconds=float(df.seconds.median()))
    json.dump(out,open(os.path.join(RES,"dense_clique_check_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
