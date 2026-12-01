"""
threshold_deletion.py
---------------------
Heuristic threshold-deletion set B_t (handoff section 5.4, flag 3).

A pair (u,v) is a nestedness violation when neither N(u)\\{v} is contained in
N(v)\\{u} nor the reverse. A graph is a threshold graph exactly when it has no
violation. Repeatedly delete the vertex in the most violations (ties to the
lowest index), recomputing after each deletion, until none remain. |B_t| is an
upper bound on the threshold vertex-deletion number.

With D[u,v] = |N(u) \\ N[v]| (computed as A(1-A)^T - A on the current vertex
set), (u,v) is a violation iff D[u,v] > 0 and D[v,u] > 0.

Run on every window with an exact value, it records |B_t|, the initial
violation fraction, and checks the Lemma 2 consequences that apply to computed
quantities: alpha(G - B_t) >= alpha(G) - |B_t| (alpha(G - B_t) is computed by the
min-degree greedy on the threshold graph G - B_t, which Lemma 1 makes optimal).

Outputs: results/threshold_deletion.csv, results/threshold_deletion_summary.json
"""
import os, json, time
import numpy as np, pandas as pd
from common import load_panel, window_graph, is_independent, RES

def violations(A):
    Af=A.astype(np.float32); D=Af@(1-Af).T-Af
    V=(D>0.5)&(D.T>0.5); np.fill_diagonal(V,False); return V

def deletion_set(A):
    alive=np.arange(A.shape[0]); B=[]; V=violations(A); frac0=V.sum()/(A.shape[0]*(A.shape[0]-1))
    while V.any():
        c=V.sum(1); k=int(np.argmax(c)); B.append(int(alive[k]))
        alive=np.delete(alive,k); V=violations(A[np.ix_(alive,alive)])
    return B,alive,float(frac0)

def min_degree_greedy(A):
    """Minimum-degree greedy, ties to the lowest index; returns indices into A."""
    alive=np.ones(A.shape[0],bool); S=[]
    while alive.any():
        deg=np.where(alive,(A[:,alive]).sum(1),np.iinfo(np.int64).max)
        u=int(np.argmin(deg)); S.append(u); alive[u]=False; alive[A[u].astype(bool)]=False
    return S

def main():
    t0=time.time(); R,Rv,dates=load_panel()
    ex=pd.read_csv(os.path.join(RES,"exact_combined.csv")); rows=[]
    for _,r in ex.iterrows():
        A,_=window_graph(R,Rv,dates,r.date); st=time.time()
        B,alive,frac0=deletion_set(A); H=A[np.ix_(alive,alive)]
        assert not violations(H).any()
        S=min_degree_greedy(H); assert is_independent(H,S)
        a=int(r.alpha_exact); b=len(B)
        rows.append(dict(date=r.date,n=A.shape[0],density=r.density,violation_frac=round(frac0,5),B_t=b,
            alpha_exact=a,alpha_G_minus_B=len(S),lemma2a_holds=bool(a-b<=len(S)<=a),
            greedy_gap=int(r.greedy_gap),cover_gap=int(r.cover_gap),seconds=round(time.time()-st,2)))
        print(rows[-1],flush=True)
    df=pd.DataFrame(rows); df.to_csv(os.path.join(RES,"threshold_deletion.csv"),index=False)
    out=dict(n_windows=len(df),lemma2a_violations=int((~df.lemma2a_holds).sum()),
        B_t=dict(min=int(df.B_t.min()),median=float(df.B_t.median()),max=int(df.B_t.max())),
        B_t_share_of_n=dict(min=round(float((df.B_t/df.n).min()),3),max=round(float((df.B_t/df.n).max()),3)),
        greedy_gap_max=int(df.greedy_gap.max()),cover_gap_max=int(df.cover_gap.max()),runtime_s=round(time.time()-t0,1))
    json.dump(out,open(os.path.join(RES,"threshold_deletion_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
