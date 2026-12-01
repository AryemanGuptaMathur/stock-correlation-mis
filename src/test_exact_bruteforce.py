"""
test_exact_bruteforce.py
------------------------
Unit test of both exact methods (common.exact_alpha_clique and
cpsat_exact.solve) against brute force (handoff
section 3.4 and Gate 0). 200 random graphs on 1 to 14 vertices with edge
probabilities spread over (0,1), plus fixed cases: the empty graph, the
complete graph, and the path a-b-c-d (the case the original CP-SAT model got
wrong). For every graph the returned set must be independent and its size
must equal the brute-force independence number.

Output: results/test_exact_bruteforce.json
"""
import os, json, itertools, platform
import numpy as np, networkx as nx
from common import exact_alpha_clique, is_independent, RES
import cpsat_exact
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
from rerun import clique_partition
from threshold_deletion import min_degree_greedy

def highs_alpha(A):
    n=A.shape[0]; cl=cpsat_exact.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
    if not cl: return n
    rows=np.concatenate([np.asarray(Q) for Q in cl]); cols=np.concatenate([np.full(len(Q),j) for j,Q in enumerate(cl)])
    M=csr_matrix((np.ones(len(rows)),(cols,rows)),shape=(len(cl),n))
    r=milp(-np.ones(n),constraints=LinearConstraint(M,-np.inf,1),integrality=np.ones(n),bounds=Bounds(0,1)); return int(round(-r.fun))

SEED=20260706; N_RANDOM=200

def brute_alpha(A):
    n=A.shape[0]
    for k in range(n,0,-1):
        for S in itertools.combinations(range(n),k):
            if A[np.ix_(S,S)].sum()==0: return k
    return 0

def adj(n,edges):
    A=np.zeros((n,n),np.int8)
    for i,j in edges: A[i,j]=A[j,i]=1
    return A

def main():
    rng=np.random.default_rng(SEED); cases=[]
    cases.append(("path_abcd",adj(4,[(0,1),(1,2),(2,3)])))
    cases.append(("empty_7",adj(7,[])))
    cases.append(("complete_7",adj(7,list(itertools.combinations(range(7),2)))))
    for t in range(N_RANDOM):
        n=int(rng.integers(1,15)); p=float(rng.uniform(0.02,0.98))
        U=np.triu(rng.random((n,n))<p,1); A=(U|U.T).astype(np.int8)
        cases.append((f"random_{t}_n{n}_p{p:.2f}",A))
    fails=[]
    for name,A in cases:
        b=brute_alpha(A)
        S=exact_alpha_clique(A)
        if not (is_independent(A,S) and len(S)==b):
            fails.append(dict(method="clique_complement",case=name,brute=b,returned=len(S),independent=bool(is_independent(A,S))))
        if highs_alpha(A)!=b: fails.append(dict(method="highs",case=name,brute=b))
        part=clique_partition(A); cl=cpsat_exact.edge_clique_cover(A)+[Q for Q in part if len(Q)>1]
        r=cpsat_exact.solve(A,seconds=30,workers=1,cliques=cl)
        ok=r["status"]=="OPTIMAL" and r["value"]==b and r["bound"]==b and is_independent(A,r["solution"])
        if not ok:
            fails.append(dict(method="cpsat_edge_clique_cover",case=name,brute=b,status=r["status"],returned=r["value"],bound=r["bound"]))
    # Lemma 1 check: min-degree greedy is optimal on random threshold graphs (weights w, edge iff w_i+w_j>=0)
    lem_fail=0
    for k in range(300):
        n=int(rng.integers(2,13)); w=rng.normal(size=n); A=((w[:,None]+w[None,:])>=0).astype(np.int8); np.fill_diagonal(A,0)
        if len(min_degree_greedy(A))!=brute_alpha(A): lem_fail+=1
    out=dict(lemma1_threshold_graphs=300,lemma1_failures=lem_fail,n_cases=len(cases),n_random=N_RANDOM,seed=SEED,max_n=14,failures=len(fails),fail_detail=fails,
             path_abcd_alpha=brute_alpha(cases[0][1]),networkx=nx.__version__,methods=['clique_complement','cpsat_edge_clique_cover_plus_partition','highs_same_model'],python=platform.python_version())
    os.makedirs(RES,exist_ok=True)
    json.dump(out,open(os.path.join(RES,"test_exact_bruteforce.json"),"w"),indent=2)
    print(json.dumps(out,indent=1))
    assert not fails and not lem_fail, "a method disagrees with brute force"

if __name__=="__main__": main()
