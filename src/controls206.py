"""
controls206.py
--------------
Degree-preserving control and reduction-rule kernel on the full fixed sample
of every tenth window (206 windows, the sample of Table 1), extending
rewire2.py and kernel_size.py, which used 30 windows.

For each sample window: the real graph's kernel under the reductions of
kernel_size.kernelize; then three independent rewirings with 10 m double-edge
swaps (max_tries 100 m, seeds as in rewire2.py), each recorded with the share
of the real graph's edges moved, its kernel size, and a VCSolver and a CP-SAT
(model (1), no starting solution) solve with a 300 s limit. Every returned set
is checked for independence. Runs are in parallel (PROCS workers), so
solved/unsolved status, values and kernel sizes are the results; times are
indicative only. Uniformly random G(n,m) controls are not repeated here
(most of them hit the limit; see benchmark.py / null_extra.py).

Outputs: results/controls206.csv, results/controls206_summary.json
"""
import os, csv, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, is_independent, RES
import benchmark as B
from kernel_size import kernelize
from rewire2 import rewire, SEED, DRAWS

OUT=os.path.join(RES,"controls206.csv"); LIM=300
COLS=["date","graph","n","edges","density","moved_share","swaps_done","kernel_n","kernel_m","offset","alpha_real",
      "solver","solved","value","seconds","valid"]

_P=None
def _init():
    global _P; _P=load_panel()

def solve_rows(base,M):
    rows=[]
    for s in ("vcs","cpsat"):
        ok,val,sec,S=B.SOLVERS[s](M,LIM); valid=None if S is None else bool(is_independent(M,S)) and val==len(S)
        rows.append(dict(base,solver=s,solved=bool(ok),value=val,seconds=round(sec,3),valid=valid))
    return rows

def run(task):
    d,a_real=task; R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d)); n=A.shape[0]; rows=[]
    off,K=kernelize(A)
    rows.append(dict(date=d,graph="real",n=n,edges=int(A.sum()//2),density=round(float(A.sum()/(n*(n-1))),6),moved_share=None,swaps_done=None,
                     kernel_n=K.number_of_nodes(),kernel_m=K.number_of_edges(),offset=off,alpha_real=int(a_real),solver="none",solved=None,value=None,seconds=None,valid=None))
    for k in range(DRAWS):
        M,done=rewire(A,SEED*100+e*10+k); moved=float(((A==1)&(M==0)).sum()/max(A.sum(),1)); off,K=kernelize(M)
        base=dict(date=d,graph=f"rewire{k}",n=n,edges=int(M.sum()//2),density=round(float(M.sum()/(n*(n-1))),6),moved_share=round(moved,4),swaps_done=done,
                  kernel_n=K.number_of_nodes(),kernel_m=K.number_of_edges(),offset=off,alpha_real=int(a_real))
        rows+=solve_rows(base,M)
    return rows

def main():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date"); sample=sw.date.iloc[::10].tolist(); a=sw.set_index("date").value
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set()
    todo=[(d,a[d]) for d in sample if d not in done]; new=not os.path.exists(OUT); t0=time.time()
    print(f"{len(todo)} of {len(sample)} windows to run",flush=True)
    with open(OUT,"a",newline="") as fo, Pool(int(os.environ.get("PROCS","5")),initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rows in enumerate(pool.imap_unordered(run,todo,chunksize=1)):
            for r in rows: wr.writerow(r)
            fo.flush()
            rw=[r for r in rows if r["graph"]!="real"]
            print(f"{i+1}/{len(todo)} {rows[0]['date']} dens={rows[0]['density']} kreal={rows[0]['kernel_n']} "
                  f"moved={[r['moved_share'] for r in rw[::2]]} krew={[r['kernel_n'] for r in rw[::2]]} "
                  f"solved={[(r['solver'][0],r['solved'],r['seconds']) for r in rw]} ({time.time()-t0:.0f}s)",flush=True)
    summarize()

def summarize():
    x=pd.read_csv(OUT); real=x[x.graph=="real"].set_index("date"); rw=x[x.graph!="real"]; g=rw.groupby(["date","graph"]).first().reset_index()
    g["kernel_real"]=g.date.map(real.kernel_n); g["dec"]=pd.qcut(g.date.map(real.density),10,labels=False)+1 if len(real)>=10 else 0
    S=dict(windows=int(len(real)),rewired_graphs=int(len(g)),
        real_kernel=dict(empty=int((real.kernel_n==0).sum()),median=float(real.kernel_n.median()),max=int(real.kernel_n.max()),
                         share_removed_median=round(float((1-real.kernel_n/real.n).median()),3),share_removed_min=round(float((1-real.kernel_n/real.n).min()),3),
                         offset_check_failures=int((real.kernel_n.eq(0)&(real.offset!=real.alpha_real)).sum())),
        rewired_kernel=dict(empty=int((g.kernel_n==0).sum()),median=float(g.kernel_n.median()),max=int(g.kernel_n.max()),
                            larger_than_real=int((g.kernel_n>g.kernel_real).sum())),
        moved_share=dict(min=float(g.moved_share.min()),median=float(g.moved_share.median()),below_half=int((g.moved_share<0.5).sum()),
                         swap_limit_hit=int((g.swaps_done==-1).sum())),
        solved={s:int(h.solved.sum()) for s,h in rw.groupby("solver")},runs={s:int(len(h)) for s,h in rw.groupby("solver")},
        invalid=int((rw.valid==False).sum()),values_disagree=int((rw[rw.solved==True].groupby(["date","graph"]).value.nunique()>1).sum()),
        vcs_max_s=float(rw[(rw.solver=="vcs")&(rw.solved==True)].seconds.max()),cpsat_max_s=float(rw[(rw.solver=="cpsat")&(rw.solved==True)].seconds.max()))
    v=rw[rw.solved==True].groupby(["date","graph"]).value.first(); gg=g.set_index(["date","graph"])
    S["alpha_rewired_minus_real"]=dict(min=int((v-gg.alpha_real.reindex(v.index)).min()),median=float((v-gg.alpha_real.reindex(v.index)).median()),
                                       max=int((v-gg.alpha_real.reindex(v.index)).max()))
    hi=g[g.moved_share>=0.5]; xs=rw.merge(hi[["date","graph"]],on=["date","graph"])
    S["moved_at_least_half"]=dict(graphs=int(len(hi)),windows=int(hi.date.nunique()),max_density=float(hi.density.max()) if len(hi) else None,
                                  solved_by_vcs=int(xs[xs.solver=="vcs"].solved.sum()),solved_by_cpsat=int(xs[xs.solver=="cpsat"].solved.sum()))
    # detail for the note: graphs where at least half of the real edges moved, against the real graph
    gv=g.drop(columns=["value","seconds"]).merge(rw[rw.solver=="vcs"][["date","graph","value","seconds"]],on=["date","graph"]); gv["dens_real"]=gv.date.map(real.density)
    H=gv[gv.moved_share>=0.5]; L=gv[gv.moved_share<0.5]; cs=rw[rw.solver=="cpsat"].merge(H[["date","graph"]],on=["date","graph"])
    bm=pd.read_csv(os.path.join(RES,"benchmark.csv")); bc=bm[(bm.kind=="real")&(bm.solver=="cpsat")].set_index("date").seconds
    un=cs[cs.solved==False]; r2=real.assign(avgdeg=2*real.edges/real.n)
    S["detail"]=dict(moved_below_half=dict(graphs=int(len(L)),windows=int(L.date.nunique()),min_real_density=float(L.dens_real.min())),
        moved_at_least_half=dict(graphs=int(len(H)),windows=int(H.date.nunique()),real_density_min=float(H.dens_real.min()),real_density_max=float(H.dens_real.max()),
            alpha_minus_real_min=int((H.value-H.alpha_real).min()),alpha_minus_real_max=int((H.value-H.alpha_real).max()),
            vcs_solved=int(len(H)),vcs_max_s=float(H.seconds.max()),kernel_empty=int((H.kernel_n==0).sum()),kernel_larger_than_real=int((H.kernel_n>H.kernel_real).sum()),
            cpsat_solved=int(cs.solved.sum()),cpsat_unsolved=int(len(un)),cpsat_unsolved_windows=sorted(un.date.unique().tolist()),
            cpsat_unsolved_density=[float(d) for d in un.density],cpsat_real_seconds_those_windows=[float(bc[d]) for d in sorted(un.date.unique())]),
        real_kernel_empty_max_avg_degree=float(r2[r2.kernel_n==0].avgdeg.max()))
    json.dump(S,open(os.path.join(RES,"controls206_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
