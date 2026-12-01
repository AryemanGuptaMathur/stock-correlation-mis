"""
lp_relax.py
-----------
Linear relaxation of model (1) (edge clique cover + partition classes, the same
clique family CP-SAT receives) on the fixed sample of every tenth window (206),
solved with HiGHS through scipy.optimize.linprog. Replaces the root-only CP-SAT
runs of ablation2.py, whose bound with max_number_of_conflicts=0 exceeded the
partition count in about half the windows (the root LP had not been solved), so
it is not a valid measure of the relaxation.

Outputs: results/lp_relax.csv, results/lp_relax_summary.json
"""
import os, json, time
import numpy as np, pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from common import load_panel, window_graph, RES
import cpsat_exact as cp
from rerun import clique_partition

def lp(A):
    n=A.shape[0]; part=[Q for Q in clique_partition(A)]; cl=cp.edge_clique_cover(A)+[Q for Q in part if len(Q)>1]
    if not cl: return float(n),len(part),0
    rows=np.concatenate([np.asarray(Q) for Q in cl]); cols=np.concatenate([np.full(len(Q),j) for j,Q in enumerate(cl)])
    M=csr_matrix((np.ones(len(rows)),(cols,rows)),shape=(len(cl),n))
    r=linprog(-np.ones(n),A_ub=M,b_ub=np.ones(len(cl)),bounds=(0,1),method="highs")
    assert r.status==0; return -r.fun,len(part),len(cl)

def main():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date"); s=sw.iloc[::10]
    R,Rv,dates=load_panel(); rows=[]
    for d,a,den in zip(s.date,s.value,s.density):
        A,_=window_graph(R,Rv,dates,d); t=time.time(); v,p,m=lp(A)
        rows.append(dict(date=d,density=den,alpha=int(a),lp=round(v,6),lp_floor=int(np.floor(v+1e-6)),partition=p,cliques=m,seconds=round(time.time()-t,3)))
    d=pd.DataFrame(rows); d.to_csv(os.path.join(RES,"lp_relax.csv"),index=False)
    g=d.lp_floor-d.alpha; up=d.partition-d.alpha
    S=dict(windows=len(d),lp_floor_equals_alpha=int((g==0).sum()),gap_median=float(g.median()),gap_max=int(g.max()),
           gap_le_2=int((g<=2).sum()),partition_gap_median=float(up.median()),
           share_of_partition_gap_closed_by_lp=round(float((d.partition-d.lp).sum()/max(up.sum(),1e-9)),3))
    json.dump(S,open(os.path.join(RES,"lp_relax_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
