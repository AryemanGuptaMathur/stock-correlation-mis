"""
cpsat_exact.py
--------------
Second exact method: CP-SAT on an edge-clique-cover formulation.

    max sum_i x_i   s.t.  sum_{i in Q} x_i <= 1  for every Q in a family of
                          cliques of G that together cover every edge of G.

Every edge lies in some Q, so a feasible x is independent; every independent
set is feasible because it meets each clique at most once. This differs from the
plan's model (one constraint per cross-clique edge), whose construction was too
slow at n near 500: here a few hundred to a few thousand at-most-one
constraints replace about 10^5 pairwise ones in dense windows.

The cover is checked before solving (every Q a clique, every edge covered).
Statuses are recorded as returned; values are read only after OPTIMAL or
FEASIBLE.
"""
import numpy as np
from ortools.sat.python import cp_model

def edge_clique_cover(A,seed=0):
    """Cover of the edges of A by cliques of A. Vertices are taken in order of
    increasing degree; for vertex u, its edges to not-yet-processed neighbours
    are covered by greedily partitioning those neighbours into cliques of A
    (first-fit), each extended by u. Returns a list of index lists."""
    n=A.shape[0]; B=A.astype(bool); order=np.argsort(B.sum(1),kind="stable")
    done=np.zeros(n,bool); cliques=[]
    for u in order:
        nb=np.flatnonzero(B[u]&~done); done[u]=True
        if len(nb)==0: continue
        compat=[]; members=[]                            # compat[c] = vertices adjacent to all of class c
        for v in nb:
            for c in range(len(members)):
                if compat[c][v]:
                    members[c].append(int(v)); compat[c]=compat[c]&B[v]; break
            else:
                members.append([int(v)]); compat.append(B[v].copy())
        cliques.extend(sorted([int(u)]+m) for m in members)
    return cliques

def check_cover(A,cliques):
    n=A.shape[0]; Cov=np.zeros((n,n),bool)
    for Q in cliques:
        Qa=np.array(Q); sub=A[np.ix_(Qa,Qa)]
        if len(Q)>1 and sub.sum()!=len(Q)*(len(Q)-1): return False
        Cov[np.ix_(Qa,Qa)]=True
    return bool(np.all(Cov[A.astype(bool)]))

def solve(A,hint=None,seconds=600.0,workers=1,cliques=None,linearization=2):
    # workers>1 hangs at 0% CPU with ortools 9.15.6755 on Python 3.14.4 (macOS 15.1.1); keep 1.
    n=A.shape[0]
    if cliques is None: cliques=edge_clique_cover(A)
    assert check_cover(A,cliques), "edge clique cover invalid"
    m=cp_model.CpModel(); x=[m.NewBoolVar(f"x{i}") for i in range(n)]
    for Q in cliques:
        if len(Q)>1: m.AddAtMostOne(x[i] for i in Q)
    if hint is not None:
        hs=set(int(i) for i in hint)
        for i in range(n): m.AddHint(x[i],1 if i in hs else 0)
    m.Maximize(sum(x))
    s=cp_model.CpSolver(); s.parameters.max_time_in_seconds=seconds; s.parameters.num_workers=workers
    s.parameters.linearization_level=linearization   # 2: full LP relaxation of the at-most-one constraints; the default (1) left bounds loose
    st=s.Solve(m); name=s.StatusName(st)
    sol=[i for i in range(n) if s.Value(x[i])] if st in (cp_model.OPTIMAL,cp_model.FEASIBLE) else None
    return dict(status=name,value=len(sol) if sol is not None else None,bound=int(round(s.BestObjectiveBound())),
                seconds=round(s.WallTime(),2),n_cliques=len(cliques),solution=sol,linearization=linearization)
