"""
sensitivity.py
--------------
Sensitivity of the EXACT independence number to the graph construction
(handoff H5; plan Phase 5). All solves use model (1) of the note via
cpsat_exact.solve with the sweep's clique family, 600 s, one worker.

(a) Cutoff: tau in {0.40, 0.45, 0.50, 0.55, 0.60}, W = 60, window ends
    range(W, T, 20) (the 20-day grid of paper/src/21_frontier_robustness.py).
(b) Window length: W in {40, 60, 90, 120}, tau = 0.5, window ends
    range(W, T, 20), so the step is fixed while the length moves.
(c) Stationary bootstrap (Politis and Romano 1994) of the W = 60 rows within a
    window, mean block length 7, wrap-around, 100 draws, on the four episode
    minima of the long paper (1987-10-29, 2008-12-10, 2011-10-19, 2020-03-18)
    and four calm windows chosen by rule: the window with the largest exact
    alpha in each of 1993, 1995, 2006 and 2017 (results/results_table.csv).
    The vertex set is the window's own; the correlation is recomputed on the
    resampled rows.

Per-window vertex rule as in the main construction: stocks with a return on
every day of the window; windows with fewer than 300 such stocks are skipped.
Cutoff and window sweeps use a SWEEP_LIMIT cap; a window whose certified bracket
[max(greedy, CP-SAT value), min(partition, CP-SAT bound)] still straddles 30 is
re-solved with LIMIT in a second pass, so the count of windows below 30 is exact.
Rows are appended as tasks finish and finished tasks skipped.

Outputs: results/sensitivity.csv, results/sensitivity_summary.json
"""
import os, json, time, csv
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, RES, K, is_independent
import cpsat_exact as cp
from rerun import clique_partition
from threshold_deletion import min_degree_greedy

PROCS=int(os.environ.get("PROCS","4")); LIMIT=float(os.environ.get("LIMIT","600"))
SWEEP_LIMIT=float(os.environ.get("SWEEP_LIMIT","30"))   # cutoff and window sweeps; undecided-at-30 windows get LIMIT in a second pass
SEED=20260706; STEP=20; B=100; MEANBLOCK=7
OUT=os.path.join(RES,"sensitivity.csv")
COLS=["kind","param","date","draw","n","density","greedy","partition","status","alpha","bound","lower","upper","seconds","independent","limit_s"]

def solve_block(blk,tau,limit):
    ok=~np.isnan(blk).any(axis=0); X=blk[:,ok]
    C=np.nan_to_num(np.corrcoef(X,rowvar=False),nan=0.0); A=(C>=tau).astype(np.int8); np.fill_diagonal(A,0)
    n=A.shape[0]; part=clique_partition(A); g=min_degree_greedy(A)
    cl=cp.edge_clique_cover(A)+[Q for Q in part if len(Q)>1]
    s=cp.solve(A,hint=g,seconds=limit,cliques=cl)
    ind=bool(is_independent(A,s["solution"])) if s["solution"] is not None else None
    return n,float(A.sum()/(n*(n-1))),s,ind,len(g),len(part)

def stationary_rows(T,rng):
    idx=[]; i=int(rng.integers(T))
    while len(idx)<T:
        idx.append(i)
        i=int(rng.integers(T)) if rng.random()<1/MEANBLOCK else (i+1)%T
    return np.array(idx)

_P=None
def _init():
    global _P; _P=load_panel()

def run(task):
    kind,param,e,draw=task[:4]; limit=task[4] if len(task)>4 else (LIMIT if kind=="bootstrap" else SWEEP_LIMIT); R,Rv,dates=_P
    if kind=="tau": W,tau=60,param
    elif kind=="window": W,tau=int(param),0.5
    else: W,tau=60,0.5
    blk=Rv[e-W:e]
    if kind=="bootstrap":
        ok=~np.isnan(blk).any(axis=0); blk=blk[:,ok]
        blk=blk[stationary_rows(W,np.random.default_rng([SEED,int(e),int(draw)]))]
    elif (~np.isnan(blk).any(axis=0)).sum()<300:
        return None
    n,dens,s,ind,g,p=solve_block(blk,tau,limit)
    lo=max(g,s["value"] or 0); up=min(p,s["bound"])
    return dict(kind=kind,param=param,date=str(dates[e-1].date()),draw=draw,n=n,density=round(dens,6),greedy=g,partition=p,
                status=s["status"],alpha=s["value"] if s["status"]=="OPTIMAL" else None,bound=s["bound"],lower=lo,upper=up,
                seconds=s["seconds"],independent=ind,limit_s=limit)

def tasks(dates):
    T=len(dates); out=[]
    for tau in (0.40,0.45,0.50,0.55,0.60): out+= [("tau",tau,e,-1) for e in range(60,T,STEP)]
    for W in (40,60,90,120): out+= [("window",W,e,-1) for e in range(W,T,STEP)]
    t=pd.read_csv(os.path.join(RES,"results_table.csv")); t["y"]=t.end_date.str[:4]
    calm=[t[t.y==y].sort_values("exact_alpha").end_date.iloc[-1] for y in ("1993","1995","2006","2017")]
    for d in ["1987-10-29","2008-12-10","2011-10-19","2020-03-18"]+calm:
        e=dates.get_loc(pd.Timestamp(d))+1; out+=[("bootstrap",0.5,e,b) for b in range(B)]
    return out

def main():
    t0=time.time(); R,Rv,dates=load_panel(); todo=tasks(dates)
    done=set()
    if os.path.exists(OUT):
        d=pd.read_csv(OUT); done={(k,float(p),dt,int(dr)) for k,p,dt,dr in zip(d.kind,d.param,d.date,d.draw)}
    todo=[x for x in todo if (x[0],float(x[1]),str(dates[x[2]-1].date()),x[3]) not in done]
    print(f"{len(todo)} tasks to run, {len(done)} done",flush=True); new=not os.path.exists(OUT)
    with open(OUT,"a",newline="") as fo, Pool(PROCS,initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rec in enumerate(pool.imap_unordered(run,todo,chunksize=2)):
            if rec is not None: wr.writerow(rec); fo.flush()
            if (i+1)%100==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
    second_pass(dates)
    summarize()

def second_pass(dates):
    """Windows whose bracket straddles 30 after the capped sweep get a LIMIT solve; the row is replaced."""
    d=pd.read_csv(OUT); und=d[(d.kind!="bootstrap")&(d.lower<K)&(d.upper>=K)]
    print(f"second pass on {len(und)} windows undecided at {K}",flush=True)
    if not len(und): return
    tk=[(k,float(p),dates.get_loc(pd.Timestamp(dt))+1,int(dr),LIMIT) for k,p,dt,dr in zip(und.kind,und.param,und.date,und.draw)]
    with Pool(PROCS,initializer=_init) as pool: new=[r for r in pool.map(run,tk,chunksize=1) if r is not None]
    nd=pd.DataFrame(new,columns=COLS); key=["kind","param","date","draw"]
    d=pd.concat([d.merge(nd[key],on=key,how="left",indicator=True).query("_merge=='left_only'").drop(columns="_merge"),nd])
    d.to_csv(OUT,index=False)

def summarize():
    d=pd.read_csv(OUT); S={}
    S["all_optimal"]=bool((d.status=="OPTIMAL").all()); S["statuses"]=d.status.value_counts().to_dict()
    S["all_sets_independent"]=bool(d.independent.dropna().all())
    for kind in ("tau","window"):
        g=d[d.kind==kind]
        S[kind]={str(p):dict(windows=int(len(x)),exact=int(x.alpha.notna().sum()),below_30=int((x.upper<K).sum()),
                 at_least_30=int((x.lower>=K).sum()),undecided=int(((x.lower<K)&(x.upper>=K)).sum()),
                 min_upper=int(x.upper.min()),min_date=x.loc[x.upper.idxmin(),"date"],
                 years_below_30=sorted(set(x.loc[x.upper<K,"date"].str[:4]))) for p,x in g.groupby("param")}
    bs=d[d.kind=="bootstrap"]
    S["bootstrap"]={dt:dict(draws=int(len(x)),exact=int(x.alpha.notna().sum()),
                    p5=float(x.alpha.quantile(.05)),median=float(x.alpha.median()),p95=float(x.alpha.quantile(.95)),
                    below_30=int((x.upper<K).sum()),at_least_30=int((x.lower>=K).sum()),undecided=int(((x.lower<K)&(x.upper>=K)).sum()),
                    share_below_30=round(float((x.upper<K).mean()),3)) for dt,x in bs.groupby("date")}
    # percentiles are over draws solved exactly ("exact"); counts at 30 use certified brackets for every draw
    json.dump(S,open(os.path.join(RES,"sensitivity_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
