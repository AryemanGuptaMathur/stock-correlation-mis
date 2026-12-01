"""
rerun.py
--------
Second pass on every sweep window that CP-SAT did not close, plus any window
whose recorded time is not a valid runtime (the laptop slept during four
1991 solves; their wall times exceed the limit by hours).

Formulation: the sweep's edge-clique-cover constraints together with one
at-most-one constraint per class of a clique partition of G (greedy colouring
of the complement on the adjacency matrix, two vertex orders, fewer classes
kept). With the partition included, the LP bound can be no worse than the
partition size, which is the clique-partition ceiling. Hinted with the set the
sweep found. Rows are appended and finished windows skipped, so the run can be
stopped and resumed. verify.py reads rerun.csv in place of sweep rows.

Outputs: results/rerun.csv, results/rerun_sets.jsonl
"""
import os, json, time, csv
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, is_independent, RES
import cpsat_exact as cp

LIMIT=float(os.environ.get("LIMIT","300")); PROCS=int(os.environ.get("PROCS","4"))
OUT=os.path.join(RES,"rerun.csv"); SETS=os.path.join(RES,"rerun_sets.jsonl")
COLS=["date","status","value","bound","seconds","n_cliques","partition_size","independent","limit_s"]

def clique_partition(A):
    """Greedy colouring of the complement, done on A; colour classes are cliques of A."""
    n=A.shape[0]; deg=A.sum(1); best=None
    for order in (np.argsort(deg,kind="stable"),np.argsort(-deg,kind="stable")):
        color=-np.ones(n,int); ncol=0
        for v in order:
            nonadj=np.flatnonzero((color>=0)&(A[v]==0)); nonadj=nonadj[nonadj!=v]
            used=np.zeros(ncol+1,bool); used[color[nonadj]]=True; c=int(np.argmin(used))
            color[v]=c; ncol=max(ncol,c+1)
        if best is None or ncol<best[1]: best=(color.copy(),ncol)
    classes=[np.flatnonzero(best[0]==c).tolist() for c in range(best[1])]
    for Q in classes:
        sub=A[np.ix_(Q,Q)]; assert sub.sum()==len(Q)*(len(Q)-1), "class is not a clique"
    return classes

_P=None
def _init():
    global _P; _P=load_panel()

def run(t):
    d,hint=t; R,Rv,dates=_P; A,perm=window_graph(R,Rv,dates,d)
    part=clique_partition(A); cl=cp.edge_clique_cover(A)+[Q for Q in part if len(Q)>1]
    s=cp.solve(A,hint=hint,seconds=LIMIT,cliques=cl)
    ind=bool(is_independent(A,s["solution"])) if s["solution"] is not None else None
    rec=dict(date=d,status=s["status"],value=s["value"],bound=s["bound"],seconds=s["seconds"],n_cliques=s["n_cliques"],
             partition_size=len(part),independent=ind,limit_s=LIMIT)
    return rec,([int(i) for i in s["solution"]] if s["solution"] is not None else None)

def main():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv"))
    sets={}
    for line in open(os.path.join(RES,"sweep_sets.jsonl")):
        r=json.loads(line); sets[r["date"]]=r["vertices"]
    target=sw[(sw.status!="OPTIMAL")|(sw.seconds>130)].date.tolist()   # 130 s: sweep limit 120 plus slack
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set()
    todo=[(d,sets.get(d)) for d in target if d not in done]
    print(f"{len(todo)} windows to rerun ({len(done)} done), limit {LIMIT}s, {PROCS} processes",flush=True)
    new=not os.path.exists(OUT); t0=time.time()
    with open(OUT,"a",newline="") as fo, open(SETS,"a") as fs, Pool(PROCS,initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,(rec,sol) in enumerate(pool.imap_unordered(run,todo,chunksize=1)):
            wr.writerow(rec); fo.flush()
            fs.write(json.dumps(dict(date=rec["date"],status=rec["status"],vertices=sol))+"\n"); fs.flush()
            if (i+1)%10==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)

if __name__=="__main__": main()
