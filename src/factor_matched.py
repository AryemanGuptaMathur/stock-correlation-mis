"""
factor_matched.py
-----------------
Density control for factor_sim.py. The sample graphs are denser than the
population graphs, so "branching appears only in the sample graphs" could be a
density effect. For each of the 210 designs, regenerate the population loadings
h (same seeds as factor_sim.py), lower the cutoff on h_i.h_j until the
population graph has exactly as many edges as that design's sample graph (as
done for the principal-component fits), and solve it with VCS+ (branches) and
VCSolver (value check), 300 s.

Outputs: results/factor_matched.csv, results/factor_matched_summary.json
"""
import os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import RES
import factor_sim as FS
import rewire10 as RW

OUT=os.path.join(RES,"factor_matched.csv")

def task(args):
    (r,sign,c,k),m=args
    rng=np.random.default_rng([FS.SEED,r,int(sign=="pos"),c,k]); h,R2=FS.loadings(r,sign,c,rng)
    G=h@h.T; iu=np.triu_indices(FS.N,1); v=np.sort(G[iu])[::-1]
    cut=float(v[m-1]) if m>0 else float(v[0])+1
    gap=float(v[m-1]-v[m]) if 0<m<len(v) else None
    A=(G>=cut).astype(np.int8); np.fill_diagonal(A,0)
    return dict(r=r,sign=sign,c=c,rep=k,target_edges=int(m),cutoff=cut,tie_gap=gap,**RW.profile(A),**RW.solve(A))

def main():
    s=pd.read_csv(os.path.join(RES,"factor_sim.csv")); s=s[s.graph=="sample"]
    T=[((int(x.r),x.sign,int(x.c),int(x.rep)),int(x.edges)) for x in s.itertuples()]; t0=time.time(); rows=[]
    with Pool(int(os.environ.get("PROCS","5"))) as pool:
        for i,row in enumerate(pool.imap_unordered(task,T,chunksize=1)):
            rows.append(row); print(i+1,row["r"],row["sign"],row["c"],row["edges"],row["target_edges"],row["branches"],row["agree"],f"({time.time()-t0:.0f}s)",flush=True)
    x=pd.DataFrame(rows).sort_values(["r","sign","c","rep"]); x.to_csv(OUT,index=False); summarize()

def summarize():
    x=pd.read_csv(OUT); s=pd.read_csv(os.path.join(RES,"factor_sim.csv")); s=s[s.graph=="sample"]
    S=dict(graphs=int(len(x)),edges_equal=int((x.edges==x.target_edges).sum()),disagree=int((x.agree==False).sum()),vcsp_unfinished=int((x.vcsp_finished==False).sum()),
           zero_branch=int((x.branches==0).sum()),branches_max=float(x.branches.max()),branches_median=float(x.branches.median()),
           density_max=float(x.density.max()),cutoff_min=float(x.cutoff.min()),cutoff_max=float(x.cutoff.max()),tie_gap_min=float(x.tie_gap.min()),
           sample_zero_branch=int((s.branches==0).sum()),sample_branches_max=float(s.branches.max()))
    S["by_cell"]=x.groupby(["r","sign"]).agg(density_med=("density","median"),zero_branch=("branches",lambda v:int((v==0).sum())),branches_max=("branches","max"),n=("branches","size")).reset_index().to_dict(orient="records")
    json.dump(S,open(os.path.join(RES,"factor_matched_summary.json"),"w"),indent=2,default=float); print(json.dumps(S,indent=1,default=float))

if __name__=="__main__": main()
