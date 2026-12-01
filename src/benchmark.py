"""
benchmark.py
------------
Final solver benchmark, to be run on an otherwise idle machine, one solve at a
time (Referees 2 and 4). End-to-end wall-clock time is measured around each
solver call, including building the model or writing the input file, so no
solver gets free preprocessing.

Part A, real instances: the fixed sample of every tenth window (206), solved by
  cpsat   CP-SAT on model (1): edge clique cover + partition classes,
          linearization 2, one worker, NO starting solution
  highs   HiGHS MIP on the same model (scipy.optimize.milp)
  kamis   KaMIS exact branch-and-reduce, unit weights (kamis_exact.kamis)
  vcs     Akiba-Iwata vertex-cover branch-and-reduce (external/vertex_cover),
          alpha = n - minimum vertex cover; run killed at the limit
  pmc     PMC exact maximum clique on the complement, one thread
Part B, null controls on the 30 frontier windows (three per density decile):
  gnp     G(n,p) with the window's n and edge count
  rewire  degree-preserving double-edge swaps of the window's graph (nswap = edges)
  solved by cpsat and pmc only, 300 s limit.
Every returned set is checked for independence (pmc: clique in the complement).
Rows are appended and finished (instance, solver) pairs skipped.

Outputs: results/benchmark.csv, results/benchmark_summary.json
"""
import os, json, time, csv, subprocess, tempfile
import numpy as np, pandas as pd, networkx as nx
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix
from common import load_panel, window_graph, is_independent, RES, HERE
import cpsat_exact as cp
from rerun import clique_partition
from kamis_exact import kamis

EXT=os.path.join(HERE,"..","external"); PMC=os.path.join(EXT,"pmc","pmc"); VCS=os.path.join(EXT,"vertex_cover","bin")
OUT=os.path.join(RES,"benchmark.csv"); SEED=20261022
COLS=["instance","kind","date","n","edges","density","solver","solved","value","seconds","valid"]

def run_cpsat(A,lim):
    st=time.time(); cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
    s=cp.solve(A,hint=None,seconds=lim,cliques=cl); sec=time.time()-st
    return s["status"]=="OPTIMAL",s["value"],sec,s["solution"]

def run_highs(A,lim):
    st=time.time(); n=A.shape[0]; cl=cp.edge_clique_cover(A)+[Q for Q in clique_partition(A) if len(Q)>1]
    if not cl: return True,n,time.time()-st,list(range(n))
    rows=np.concatenate([np.asarray(Q) for Q in cl]); cols=np.concatenate([np.full(len(Q),j) for j,Q in enumerate(cl)])
    M=csr_matrix((np.ones(len(rows)),(cols,rows)),shape=(len(cl),n))
    r=milp(-np.ones(n),constraints=LinearConstraint(M,-np.inf,1),integrality=np.ones(n),bounds=Bounds(0,1),options=dict(time_limit=lim,disp=False,mip_rel_gap=0.0))
    sec=time.time()-st; x=None if r.x is None else np.flatnonzero(r.x>0.5).tolist()
    return r.status==0,(len(x) if x is not None else None),sec,x

def run_kamis(A,lim):
    st=time.time(); k=kamis(A,lim); return k["solved"],k["value"],time.time()-st,k["set"].tolist()

def run_vcs(A,lim):
    n=A.shape[0]; st=time.time()
    with tempfile.TemporaryDirectory() as d:
        f=os.path.join(d,"g.txt"); I,J=np.nonzero(np.triu(A,1))
        with open(f,"w") as fh: fh.write("".join(f"{i} {j}\n" for i,j in zip(I,J)))
        if len(I)==0: return True,n,time.time()-st,list(range(n))
        try: r=subprocess.run(["java","-cp",VCS,"Main","-p",f],capture_output=True,text=True,timeout=lim)
        except subprocess.TimeoutExpired: return False,None,float(lim),None
    sec=time.time()-st; lines=r.stdout.split()
    cover=set(int(x) for x in lines[1:1+int(lines[0])]) if lines else None
    if cover is None: return False,None,sec,None
    S=[v for v in range(n) if v not in cover]; return True,len(S),sec,S

def run_pmc(A,lim):
    n=A.shape[0]; st=time.time(); Ac=1-A; np.fill_diagonal(Ac,0); I,J=np.nonzero(np.triu(Ac,1))
    if len(I)==0: return True,1,time.time()-st,[0]
    with tempfile.TemporaryDirectory() as d:
        f=os.path.join(d,"g.mtx")
        with open(f,"w") as fh:
            fh.write(f"%%MatrixMarket matrix coordinate pattern symmetric\n{n} {n} {len(I)}\n"); fh.write("".join(f"{j+1} {i+1}\n" for i,j in zip(I,J)))
        try: r=subprocess.run([PMC,"-f",f,"-a","0","-t","1","-w",str(lim)],capture_output=True,text=True,timeout=lim+60)
        except subprocess.TimeoutExpired: return False,None,time.time()-st,None   # PMC checks its -w limit only between top-level branches and can overrun it
    sec=time.time()-st; out=r.stdout
    expired="Time limit expired" in out
    mc=[l for l in out.splitlines() if "Maximum clique:" in l]   # final search line, or the heuristic line when it proves optimality
    S=[int(x)-1 for x in mc[-1].split("Maximum clique:")[1].split()] if mc else None
    return (not expired) and S is not None,(len(S) if S is not None else None),sec,S

SOLVERS=dict(cpsat=run_cpsat,highs=run_highs,kamis=run_kamis,vcs=run_vcs,pmc=run_pmc)

def gnp(n,m,rng):
    A=np.zeros((n,n),np.int8); iu=np.triu_indices(n,1); pick=rng.choice(len(iu[0]),size=m,replace=False)
    A[iu[0][pick],iu[1][pick]]=1; return (A|A.T).astype(np.int8)

def rewire(A,seed):
    G=nx.from_numpy_array(A); m=G.number_of_edges()
    try: nx.double_edge_swap(G,nswap=m,max_tries=20*m,seed=seed)
    except nx.NetworkXAlgorithmError: pass   # near-complete graphs admit few swaps; G keeps the swaps made (it is changed in place)
    return nx.to_numpy_array(G,dtype=np.int8,nodelist=range(A.shape[0]))

def tasks():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date"); sample=sw.date.iloc[::10].tolist()
    T=[("real",d,s,600) for d in sample for s in SOLVERS]
    fr=pd.read_csv(os.path.join(RES,"frontier.csv")).date.tolist()
    T+=[(k,d,s,300) for d in fr for k in ("gnp","rewire") for s in ("cpsat","pmc")]
    return T

def main():
    done=set(map(tuple,pd.read_csv(OUT)[["kind","date","solver"]].values)) if os.path.exists(OUT) else set()
    R,Rv,dates=load_panel(); new=not os.path.exists(OUT); cache={}; t0=time.time()
    todo=[t for t in tasks() if (t[0],t[1],t[2]) not in done]; print(f"{len(todo)} solves to run",flush=True)
    with open(OUT,"a",newline="") as fo:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,(kind,d,s,lim) in enumerate(todo):
            key=(kind,d)
            if key not in cache:
                A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d))
                if kind=="gnp": A=gnp(A.shape[0],int(A.sum()//2),np.random.default_rng([SEED,e]))
                elif kind=="rewire": A=rewire(A,SEED+e)
                cache={key:A}
            A=cache[key]; n=A.shape[0]
            ok,val,sec,S=SOLVERS[s](A,lim)
            valid=None
            if S is not None: valid=bool(is_independent(A,S)) and (val==len(S))
            wr.writerow(dict(instance=f"{kind}:{d}",kind=kind,date=d,n=n,edges=int(A.sum()//2),density=round(float(A.sum()/(n*(n-1))),6),
                             solver=s,solved=bool(ok),value=val,seconds=round(sec,3),valid=valid)); fo.flush()
            if (i+1)%25==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
    summarize()

def summarize():
    d=pd.read_csv(OUT); S={}
    for kind,g in d.groupby("kind"):
        piv=g.pivot_table(index="date",columns="solver",values="value",aggfunc="first")
        sol=g.pivot_table(index="date",columns="solver",values="solved",aggfunc="first")
        agree=int(sum(len(set(piv.loc[x][sol.loc[x]==True].dropna()))<=1 for x in piv.index))
        S[kind]=dict(instances=int(g.date.nunique()),agree_among_solved=agree,invalid_sets=int((g.valid==False).sum()),
            solvers={s:dict(solved=int(h.solved.sum()),run=int(len(h)),median_s=float(h.seconds.median()),
                            sgm_s=float(np.exp(np.log(h.seconds.clip(upper=600)+1).mean())-1),max_s=float(h.seconds.max()))
                     for s,h in g.groupby("solver")})
    json.dump(S,open(os.path.join(RES,"benchmark_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
