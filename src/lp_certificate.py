"""
lp_certificate.py
-----------------
Solver-independent optimality certificates by fractional clique covers.

If cliques Q_1..Q_m of G carry weights y >= 0 with sum_{Q containing v} y_Q >= 1
for every vertex v, then every independent set S satisfies
|S| <= sum_v sum_{Q contains v} y_Q [v in S] = sum_Q y_Q |Q cap S| <= sum_Q y_Q,
because an independent set meets each clique at most once. So floor(sum y) is
an upper bound on alpha(G). When it equals the size of an independent set we
hold, that set is optimal, and checking it needs only arithmetic.

For each window: the cliques are the edge clique cover and the clique-partition
classes used by the sweep, plus a singleton for every vertex. The weights come
from the LP  min sum y  s.t. coverage >= 1, y >= 0  (scipy HiGHS). The
certificate is then checked independently of the LP solver: every Q is
verified to be a clique of G, the weights are rounded up to integers Y over a
common denominator D = 10^6, any vertex whose integer coverage falls short of D
is topped up through its singleton clique, and the bound floor(sum Y / D) is
computed in exact integer arithmetic and compared with the sweep value, whose
set was verified by verify.py. No floating-point tolerance enters the check.

Windows where the LP bound is not tight are listed; their optimality then
rests on CP-SAT's branch-and-bound proof (and, for the 57 dense windows, on the
second exact method).

Also compares the sweep with the first sweep run (results/sweep_v1.csv,
default linearization, no partition) wherever that run returned OPTIMAL.

Outputs: results/lp_certificate.csv, results/lp_certificate_summary.json
"""
import os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from common import load_panel, window_graph, RES
import cpsat_exact as cp
from rerun import clique_partition

PROCS=int(os.environ.get("PROCS","4"))

_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,r["date"]); n=A.shape[0]
    cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]; n_single_start=len(cl); cl+=[[v] for v in range(n)]
    rows=np.concatenate([np.asarray(Q) for Q in cl]); cols=np.concatenate([np.full(len(Q),j) for j,Q in enumerate(cl)])
    M=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,len(cl)))
    res=linprog(np.ones(len(cl)),A_ub=-M,b_ub=-np.ones(n),bounds=(0,None),method="highs")
    y=np.clip(res.x,0,None)
    for Q,yq in zip(cl,y):                                   # independent re-check of the certificate
        if yq>0 and len(Q)>1:
            sub=A[np.ix_(Q,Q)]; assert sub.sum()==len(Q)*(len(Q)-1), "weighted set is not a clique"
    # Exact check in integer arithmetic: weights become integers Y_Q = ceil(y_Q * D); every vertex must be
    # covered by at least D in total; then alpha <= sum(Y)/D exactly, so alpha <= floor(sum(Y)/D).
    D=10**6; Y=np.ceil(y*D-1e-12).astype(np.int64); Y[Y<0]=0
    cov=np.asarray(M.astype(np.int64)@Y).ravel()
    deficit=np.flatnonzero(cov<D)
    for v_ in deficit: Y[n_single_start+v_]+=D-cov[v_]               # top up with the vertex's singleton clique
    cov=np.asarray(M.astype(np.int64)@Y).ravel(); assert (cov>=D).all()
    total=int(Y.sum()); ub=total//D; v=int(r["value"])
    return dict(date=r["date"],n=n,value=v,lp_value=round(float(res.fun),6),cert_numerator=total,cert_denominator=D,
                cert_floor=ub,margin=round((v+1)-total/D,6),lp_tight=bool(ub==v),bound_valid=bool(ub>=v),
                n_cliques=len(cl),n_support=int((Y>0).sum()))

def main():
    t0=time.time(); sw=pd.read_csv(os.path.join(RES,"sweep.csv"))
    with Pool(PROCS,initializer=_init) as pool: rows=pool.map(run,sw.to_dict(orient="records"),chunksize=8)
    df=pd.DataFrame(rows).sort_values("date"); df=df.merge(sw[["date","density","alpha_up"]],on="date")
    df.to_csv(os.path.join(RES,"lp_certificate.csv"),index=False)
    v1=pd.read_csv(os.path.join(RES,"sweep_v1.csv")); v1=v1[v1.status=="OPTIMAL"][["date","value"]].merge(sw[["date","value"]],on="date",suffixes=("_v1",""))
    nt=df[~df.lp_tight]
    out=dict(n_windows=len(df),invalid_bounds=int((~df.bound_valid).sum()),lp_tight=int(df.lp_tight.sum()),
        not_tight=int(len(nt)),not_tight_gap=dict(max=int((nt.cert_floor-nt.value).max()) if len(nt) else 0,
            density_range=[round(float(nt.density.min()),3),round(float(nt.density.max()),3)] if len(nt) else None),
        not_tight_dates=nt.date.tolist()[:50],
        sweep_v1_optimal_compared=int(len(v1)),sweep_v1_disagreements=int((v1.value_v1!=v1.value).sum()),
        runtime_s=round(time.time()-t0,1))
    json.dump(out,open(os.path.join(RES,"lp_certificate_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
