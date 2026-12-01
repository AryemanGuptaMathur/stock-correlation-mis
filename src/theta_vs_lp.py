"""
theta_vs_lp.py
--------------
Compares the Lovász number with the linear relaxation of model (1) on the 30
control windows (results/theta.csv), and counts windows where theta exceeds
alpha by more than 0.5, far beyond the solver tolerance, so that the graph
cannot be perfect (on a perfect graph theta = alpha). Theta values are
numerical (SCS, tolerance 1e-5), not certified. The LP is lp_relax.lp.

Outputs: results/theta_vs_lp.csv, results/theta_vs_lp_summary.json
"""
import os, json
import numpy as np, pandas as pd
from common import load_panel, window_graph, RES
import lp_relax as L

def main():
    th=pd.read_csv(os.path.join(RES,"theta.csv")); R,Rv,dates=load_panel(); rows=[]
    for d,a,p,t in zip(th.date,th.alpha,th.partition,th.theta):
        A,_=window_graph(R,Rv,dates,d); v,pp,m=L.lp(A); rows.append(dict(date=d,alpha=a,partition=p,partition_model=pp,lp=v,theta=t))
    x=pd.DataFrame(rows); x.to_csv(os.path.join(RES,"theta_vs_lp.csv"),index=False); summarize(x)

def summarize(x=None):
    if x is None: x=pd.read_csv(os.path.join(RES,"theta_vs_lp.csv"))
    up=(x.partition-x.alpha).sum()
    S=dict(windows=len(x),share_closed_by_lp=round(float((x.partition-x.lp).sum()/up),3),share_closed_by_theta=round(float((x.partition-x.theta).sum()/up),3),
           lp_floor_equals_alpha=int((np.floor(x.lp+1e-6)==x.alpha).sum()),theta_floor_equals_alpha=int((np.floor(x.theta+1e-4)==x.alpha).sum()),
           theta_minus_lp_max=round(float((x.theta-x.lp).max()),4),theta_exceeds_alpha_by_more_than_0_5=int((x.theta-x.alpha>0.5).sum()),
           partition_matches_theta_csv=int((x.partition==x.partition_model).sum()))
    json.dump(S,open(os.path.join(RES,"theta_vs_lp_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
