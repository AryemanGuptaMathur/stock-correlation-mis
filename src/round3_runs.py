"""
round3_runs.py
--------------
Runs requested by the round-3 review, one solve at a time on an otherwise quiet
machine (results/round3_runs.log records start and end):

PART=rewire  The 30 control windows: the real graph and the three degree-preserving
             rewirings of rewire2.py (same seeds), each solved by CP-SAT (model (1),
             no starting solution, one worker) and VCSolver, 300 s limit. Replaces the
             shared-machine times of rewire2.py.          -> results/rewire_timing.csv
PART=vcsall  VCSolver on all 2,054 windows, 600 s limit; the set is checked for
             independence and its size compared with the exact value. This is a
             proof of optimality independent of model (1).  -> results/vcs_all.csv
PART=grid    VCSolver on the cutoff and window-length grids of sensitivity.py
             (20-day grid; tau in {0.40,0.45,0.55,0.60} at W=60 and W in {40,90,120}
             at tau=0.5), 300 s limit, compared with the CP-SAT runs there, which had a
             30 s cap.                                      -> results/vcs_grid.csv
"""
import os, sys, csv, time, json
import numpy as np, pandas as pd
from common import load_panel, window_graph, is_independent, RES
import benchmark as B
import rewire2 as RW
from kernel_size import kernelize

def appender(path,cols):
    done=pd.read_csv(path) if os.path.exists(path) else None; new=done is None
    fo=open(path,"a",newline=""); wr=csv.DictWriter(fo,fieldnames=cols)
    if new: wr.writeheader()
    return done,fo,wr

def part_rewire(P):
    R,Rv,dates=P; out=os.path.join(RES,"rewire_timing.csv"); cols=["date","graph","edges","kernel_n","solver","solved","value","seconds","valid"]
    done,fo,wr=appender(out,cols); seen=set() if done is None else set(map(tuple,done[["date","graph","solver"]].values))
    for d in pd.read_csv(os.path.join(RES,"frontier.csv")).date:
        A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d))
        graphs=[("real",A)]+[(f"rewire{k}",RW.rewire(A,RW.SEED*100+e*10+k)[0]) for k in range(RW.DRAWS)]
        for name,M in graphs:
            off,K=kernelize(M)
            for s in ("cpsat","vcs"):
                if (d,name,s) in seen: continue
                ok,val,sec,S=B.SOLVERS[s](M,300); valid=None if S is None else bool(is_independent(M,S)) and val==len(S)
                wr.writerow(dict(date=d,graph=name,edges=int(M.sum()//2),kernel_n=K.number_of_nodes(),solver=s,solved=bool(ok),value=val,seconds=round(sec,3),valid=valid)); fo.flush()
        print("rewire",d,flush=True)

def part_vcsall(P):
    R,Rv,dates=P; out=os.path.join(RES,"vcs_all.csv"); cols=["date","n","solved","value","exact_alpha","seconds","valid"]
    done,fo,wr=appender(out,cols); seen=set() if done is None else set(done.date)
    t=pd.read_csv(os.path.join(RES,"results_table.csv"))
    for d,a in zip(t.end_date,t.exact_alpha):
        if d in seen: continue
        A,_=window_graph(R,Rv,dates,d); ok,val,sec,S=B.run_vcs(A,600); valid=None if S is None else bool(is_independent(A,S)) and val==len(S)
        wr.writerow(dict(date=d,n=A.shape[0],solved=bool(ok),value=val,exact_alpha=int(a),seconds=round(sec,3),valid=valid)); fo.flush()
    print("vcsall done",flush=True)

def part_grid(P):
    R,Rv,dates=P; out=os.path.join(RES,"vcs_grid.csv"); cols=["kind","param","date","n","density","solved","value","seconds","valid"]
    done,fo,wr=appender(out,cols); seen=set() if done is None else set(map(tuple,done[["kind","param","date"]].astype(str).values))
    T=len(dates); tasks=[("tau",tau,e) for tau in (0.40,0.45,0.55,0.60) for e in range(60,T,20)]+[("window",W,e) for W in (40,90,120) for e in range(W,T,20)]
    for kind,param,e in tasks:
        W,tau=(60,param) if kind=="tau" else (int(param),0.5); d=str(dates[e-1].date())
        if (kind,str(param),d) in seen: continue
        blk=Rv[e-W:e]; ok_=~np.isnan(blk).any(axis=0)
        if ok_.sum()<300: continue
        C=np.nan_to_num(np.corrcoef(blk[:,ok_],rowvar=False),nan=0.0); A=(C>=tau).astype(np.int8); np.fill_diagonal(A,0); n=A.shape[0]
        ok,val,sec,S=B.run_vcs(A,300); valid=None if S is None else bool(is_independent(A,S)) and val==len(S)
        wr.writerow(dict(kind=kind,param=param,date=d,n=n,density=round(float(A.sum()/(n*(n-1))),6),solved=bool(ok),value=val,seconds=round(sec,3),valid=valid)); fo.flush()
    print("grid done",flush=True)

if __name__=="__main__":
    P=load_panel()
    for part in sys.argv[1:]:
        t0=time.time(); print("start",part,time.strftime("%H:%M:%S"),flush=True)
        dict(rewire=part_rewire,vcsall=part_vcsall,grid=part_grid)[part](P)
        print("end",part,round(time.time()-t0),"s",flush=True)
