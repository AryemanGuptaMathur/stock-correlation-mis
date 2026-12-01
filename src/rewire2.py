"""
rewire2.py
----------
Stronger degree-preserving control (round-2 reviewers): for each of the 30
control windows, three independent rewirings with nswap = 10 m double-edge
swaps (max_tries 100 m), recording the share of the real graph's edges that
were moved. Each rewired graph is reduced (kernel_size.kernelize) and solved
by CP-SAT (model (1), no starting solution) and VCSolver with a 300 s limit.
Run while other jobs were running: solved status, values and kernel sizes are
used, times only as indicative.

Outputs: results/rewire2.csv, results/rewire2_summary.json
"""
import os, csv, json
import numpy as np, pandas as pd, networkx as nx
from multiprocessing import Pool
from common import load_panel, window_graph, is_independent, RES
import benchmark as B
from kernel_size import kernelize

OUT=os.path.join(RES,"rewire2.csv"); SEED=20261023; DRAWS=3
COLS=["date","draw","n","edges","density","moved_share","swaps_done","kernel_n","alpha_real","solver","solved","value","seconds","valid"]

def rewire(A,seed):
    G=nx.from_numpy_array(A); m=G.number_of_edges(); done=None
    try: nx.double_edge_swap(G,nswap=10*m,max_tries=100*m,seed=seed); done=10*m
    except nx.NetworkXAlgorithmError: done=-1   # limit reached; G keeps the swaps made
    return nx.to_numpy_array(G,dtype=np.int8,nodelist=range(A.shape[0])),done

_P=None
def _init():
    global _P; _P=load_panel()

def run(task):
    d,k,a_real=task; R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d)); n=A.shape[0]
    M,done=rewire(A,SEED*100+e*10+k); moved=float(((A==1)&(M==0)).sum()/max(A.sum(),1)); off,K=kernelize(M); rows=[]
    for s in ("cpsat","vcs"):
        ok,val,sec,S=B.SOLVERS[s](M,300); valid=None if S is None else bool(is_independent(M,S)) and val==len(S)
        rows.append(dict(date=d,draw=k,n=n,edges=int(M.sum()//2),density=round(float(M.sum()/(n*(n-1))),6),moved_share=round(moved,4),swaps_done=done,
                         kernel_n=K.number_of_nodes(),alpha_real=int(a_real),solver=s,solved=bool(ok),value=val,seconds=round(sec,3),valid=valid))
    return rows

def main():
    fr=pd.read_csv(os.path.join(RES,"frontier.csv")); a=pd.read_csv(os.path.join(RES,"sweep.csv")).set_index("date").value
    done=set(map(tuple,pd.read_csv(OUT)[["date","draw"]].values)) if os.path.exists(OUT) else set()
    todo=[(d,k,a[d]) for d in fr.date for k in range(DRAWS) if (d,k) not in done]; new=not os.path.exists(OUT)
    with open(OUT,"a",newline="") as fo, Pool(int(os.environ.get("PROCS","3")),initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for rows in pool.imap_unordered(run,todo,chunksize=1):
            for r in rows: wr.writerow(r)
            fo.flush(); print(rows[0]["date"],rows[0]["draw"],rows[0]["moved_share"],[(r["solver"],r["solved"],r["seconds"]) for r in rows],flush=True)
    summarize()

def summarize():
    x=pd.read_csv(OUT); g=x.groupby(["date","draw"]).first()
    S=dict(graphs=int(len(g)),windows=int(x.date.nunique()),moved_share=dict(min=float(g.moved_share.min()),median=float(g.moved_share.median())),
       low_move_graphs=int((g.moved_share<0.5).sum()),
       solved={s:int(h.solved.sum()) for s,h in x.groupby("solver")},runs={s:int(len(h)) for s,h in x.groupby("solver")},
       solved_by_any=int(x.groupby(["date","draw"]).solved.any().sum()),invalid=int((x.valid==False).sum()),
       values_disagree=int((x[x.solved].groupby(["date","draw"]).value.nunique()>1).sum()),
       kernel_empty=int((g.kernel_n==0).sum()),kernel_n_median=float(g.kernel_n.median()),
       vcs_max_s=float(x[(x.solver=="vcs")&x.solved].seconds.max()),cpsat_max_s=float(x[(x.solver=="cpsat")&x.solved].seconds.max()),
       alpha_minus_real=dict(min=int((g.value-g.alpha_real).min()),max=int((g.value-g.alpha_real).max())))
    hi=g[g.moved_share>=0.5]; S["moved_at_least_half"]=dict(graphs=int(len(hi)),windows=int(hi.reset_index().date.nunique()),max_density=float(hi.density.max()))
    xs=x.merge(hi.reset_index()[["date","draw"]],on=["date","draw"]); S["moved_at_least_half"]["solved_by_both"]=int(xs.groupby(["date","draw"]).solved.all().sum())
    S["moved_at_least_half"]["vcs_max_s"]=float(xs[xs.solver=="vcs"].seconds.max())
    json.dump(S,open(os.path.join(RES,"rewire2_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
