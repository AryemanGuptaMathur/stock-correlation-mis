"""
factor_sim.py
-------------
Simulated factor models: do population factor graphs, and the 60-day sample
graphs estimated from the same models, behave like the real graphs for an
exact branch-and-reduce solver?

Design: n = 500 stocks; r in {1, 3, 5, 10} factors; loadings all positive
("pos", u_i uniform on the positive orthant of the unit sphere) or "market"
(a dominant positive first coordinate |z|+1, the others N(0,1), normalised;
fitted loadings of the real data look like this); three strengths, with
squared loading norm R2_i ~ U(0.1,0.5), U(0.2,0.7) or U(0.4,0.9);
10 replications. Loadings h_i = sqrt(R2_i) u_i. Population graph: i ~ j when
h_i.h_j >= 0.5. Sample graph: 60 days of returns F_t h_i + e_it with
F_t ~ N(0, I_r) and e_it ~ N(0, 1 - R2_i), Pearson correlation >= 0.5.
Each graph is profiled and solved by VCS+ (all reductions, clique and LP
lower bounds; branches) and by the original VCSolver (value check), 300 s.
Purely synthetic: no CRSP data are used.

Outputs: results/factor_sim.csv, results/factor_sim_summary.json
"""
import os, csv, json, itertools, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import RES
import rewire10 as RW

OUT=os.path.join(RES,"factor_sim.csv"); N=500; T=60; TAU=0.5; REPS=10; SEED=20261129
LEVELS={1:(0.1,0.5),2:(0.2,0.7),3:(0.4,0.9)}
DESIGN=[(r,sign,c,k) for r in (1,3,5,10) for sign in (("pos",) if r==1 else ("pos","market")) for c in (1,2,3) for k in range(REPS)]

def loadings(r,sign,c,rng):
    u=rng.standard_normal((N,r))
    if sign=="pos": u=np.abs(u)
    else: u[:,0]=np.abs(u[:,0])+1.0          # "market": a dominant positive first factor, the rest of either sign
    u/=np.linalg.norm(u,axis=1,keepdims=True); lo,hi=LEVELS[c]
    R2=rng.uniform(lo,hi,N); return u*np.sqrt(R2)[:,None],R2

def task(t):
    r,sign,c,k=t; rng=np.random.default_rng([SEED,r,int(sign=="pos"),c,k]); h,R2=loadings(r,sign,c,rng)
    P=(h@h.T>=TAU).astype(np.int8); np.fill_diagonal(P,0)
    F=rng.standard_normal((T,r)); E=rng.standard_normal((T,N))*np.sqrt(1-R2)[None,:]; X=F@h.T+E
    C=np.corrcoef(X.T); S=(C>=TAU).astype(np.int8); np.fill_diagonal(S,0)
    off=C[np.triu_indices(N,1)]; margin=float(np.abs(off-TAU).min())
    rows=[]
    for kind,A in (("population",P),("sample",S)):
        rows.append(dict(r=r,sign=sign,c=c,rep=k,graph=kind,**RW.profile(A),**RW.solve(A),margin=(margin if kind=="sample" else None)))
    return rows

COLS=["r","sign","c","rep","graph","n","edges","density","deg_cv","transitivity","assortativity","vcsp_finished","alpha_vcsp","branches","vcsp_runtime",
      "root_removed_share","vcs_finished","alpha_vcs","vcs_seconds","agree","margin"]

def main():
    done=set(map(tuple,pd.read_csv(OUT)[["r","sign","c","rep"]].drop_duplicates().values.tolist())) if os.path.exists(OUT) else set()
    todo=[t for t in DESIGN if t not in done]; new=not os.path.exists(OUT); t0=time.time(); print(len(todo),"designs",flush=True)
    with open(OUT,"a",newline="") as fo, Pool(int(os.environ.get("PROCS","4"))) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rows in enumerate(pool.imap_unordered(task,todo,chunksize=1)):
            for x in rows: wr.writerow({k:x.get(k) for k in COLS})
            fo.flush(); print(i+1,rows[0]["r"],rows[0]["sign"],rows[0]["c"],[(x["graph"][0],x["density"],x["branches"],x["agree"]) for x in rows],f"({time.time()-t0:.0f}s)",flush=True)
    summarize()

def summarize():
    x=pd.read_csv(OUT); S=dict(graphs=int(len(x)),disagree=int((x.agree==False).sum()),vcsp_unfinished=int((x.vcsp_finished==False).sum()))
    g=x.groupby(["graph","r","sign"]).agg(density_med=("density","median"),branches_med=("branches","median"),branches_max=("branches","max"),
        zero_branch=("branches",lambda v:int((v==0).sum())),n=("branches","size"),transitivity_med=("transitivity","median")).reset_index()
    p=x[x.graph=="population"]; q=x[x.graph=="sample"]
    S.update(population_graphs=int(len(p)),population_zero_branch=int((p.branches==0).sum()),population_density_max=float(p.density.max()),
             sample_graphs=int(len(q)),sample_zero_branch=int((q.branches==0).sum()),sample_branches_max=float(q.branches.max()),sample_branches_median=float(q.branches.median()),
             sample_density_max=float(q.density.max()),sample_margin_median=float(q.margin.median()),sample_margin_max=float(q.margin.max()))
    S["by_cell"]=g.to_dict(orient="records"); json.dump(S,open(os.path.join(RES,"factor_sim_summary.json"),"w"),indent=2,default=float); print(json.dumps(S,indent=1,default=float)[:3000])

if __name__=="__main__": main()
