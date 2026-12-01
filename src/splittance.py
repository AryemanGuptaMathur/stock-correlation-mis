"""
splittance.py
-------------
Distance of each graph from the class of split graphs (Referee 3, item 2).
Split graphs are perfect, and the splittance, the minimum number of edge
additions and deletions that make G a split graph, is computable exactly from
the degree sequence (Hammer and Simeone 1981): with d_1 >= ... >= d_n and
m = max{ i : d_i >= i - 1 },
    sigma(G) = ( m(m-1) - sum_{i<=m} d_i + sum_{i>m} d_i ) / 2.
Checked against brute force over all edge-edit sets on small random graphs.
Reported per window next to n(n-1)/2 and the bound gaps.

Outputs: results/splittance.csv, results/splittance_summary.json
"""
import os, json, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, RES

def splittance(deg):
    d=np.sort(np.asarray(deg))[::-1]; i=np.arange(1,len(d)+1); m=int(np.max(np.where(d>=i-1)[0])+1) if len(d) else 0
    return int((m*(m-1)-d[:m].sum()+d[m:].sum())//2)

def is_split(A):
    n=A.shape[0]                                            # brute force: some K with K clique, V\K independent
    for k in range(n+1):
        for K in itertools.combinations(range(n),k):
            K=list(K); I=[v for v in range(n) if v not in K]
            if A[np.ix_(K,K)].sum()==k*(k-1) and A[np.ix_(I,I)].sum()==0: return True
    return False

def brute_splittance(A):
    n=A.shape[0]; pairs=list(itertools.combinations(range(n),2))
    for e in range(len(pairs)+1):
        for S in itertools.combinations(pairs,e):
            B=A.copy()
            for i,j in S: B[i,j]=B[j,i]=1-B[i,j]
            if is_split(B): return e

def selftest():
    rng=np.random.default_rng(5); bad=0
    for t in range(60):
        n=int(rng.integers(2,7)); U=np.triu(rng.random((n,n))<rng.uniform(.2,.8),1); A=(U|U.T).astype(np.int8)
        bad+=splittance(A.sum(1))!=brute_splittance(A)
    return bad

_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,r["end_date"]); n=A.shape[0]
    return dict(date=r["end_date"],n=n,edges=int(A.sum()//2),splittance=splittance(A.sum(1)),pairs=n*(n-1)//2,
                greedy_gap=int(r["exact_alpha"]-r["greedy_lb"]),cover_gap=int(r["cliquecover_ub"]-r["exact_alpha"]))

def main():
    bad=selftest(); print("self-test failures",bad); assert bad==0
    t=pd.read_csv(os.path.join(RES,"results_table.csv"))
    with Pool(4,initializer=_init) as pool: rows=pool.map(run,t.to_dict(orient="records"),chunksize=16)
    d=pd.DataFrame(rows).sort_values("date"); d.to_csv(os.path.join(RES,"splittance.csv"),index=False)
    d["rel"]=d.splittance/d.edges.clip(lower=1)
    S=dict(selftest_graphs=60,selftest_failures=bad,windows=len(d),splittance=dict(min=int(d.splittance.min()),median=float(d.splittance.median()),max=int(d.splittance.max())),
           splittance_over_edges_median=round(float(d.rel.median()),3),min_splittance_vs_max_cover_gap=[int(d.splittance.min()),int(d.cover_gap.max())],
           spearman_splittance_cover_gap=round(float(d[["splittance","cover_gap"]].corr("spearman").iloc[0,1]),3))
    json.dump(S,open(os.path.join(RES,"splittance_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
