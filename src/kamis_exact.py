"""
kamis_exact.py
--------------
Baseline: the exact branch-and-reduce solver of KaMIS (weighted_branch_reduce,
Lamm et al.) with unit vertex weights, on a fixed sample: every 10th CRSP
window in date order (206 windows). Windows outside the sample that were run
earlier stay in the CSV but are excluded from the summary. KaMIS is cloned from
github.com/KarlsruheMIS/KaMIS at the commit in src/kamis_commit.txt and built
locally (Release, Apple clang, Homebrew libomp) with one local change,
src/kamis_print_status.patch: the program prints the boolean that
run_branch_reduce() already returns, so a run counts as optimal only when
KaMIS itself reports that it finished, not when it stopped at the time limit.

Each window is written in METIS format with unit weights, solved with one
OpenMP thread and a LIMIT-second limit, and the returned set is checked for
independence and compared with the CP-SAT sweep. A brute-force check on small
random graphs runs first. Rows are appended and finished windows skipped.

Outputs: results/kamis_exact.csv, results/kamis_exact_summary.json
"""
import os, json, time, csv, subprocess, tempfile, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, is_independent, RES, HERE

BIN=os.path.join(HERE,"..","external","KaMIS","build","wmis","branch_reduce")
LIMIT=float(os.environ.get("LIMIT","600")); PROCS=int(os.environ.get("PROCS","3"))
OUT=os.path.join(RES,"kamis_exact.csv")
COLS=["date","n","density","solved","value","seconds","independent","value_cpsat","agree"]

def kamis(A,limit):
    n=A.shape[0]
    with tempfile.TemporaryDirectory() as d:
        g=os.path.join(d,"g.graph"); o=os.path.join(d,"g.out")
        with open(g,"w") as f:
            f.write(f"{n} {int(A.sum()//2)} 10\n")
            for i in range(n): f.write("1"+"".join(" "+str(j+1) for j in np.flatnonzero(A[i]))+"\n")
        st=time.time()
        r=subprocess.run([BIN,g,f"--output={o}",f"--time_limit={limit}","--console_log"],capture_output=True,text=True,
                         env={**os.environ,"OMP_NUM_THREADS":"1"})
        wall=time.time()-st
        kv={l.split(" ",1)[0]:l.split(" ",1)[1] for l in r.stdout.splitlines() if " " in l}
        x=np.loadtxt(o,dtype=int).reshape(-1) if os.path.exists(o) and n>0 else np.zeros(0,int)
    S=np.flatnonzero(x==1)
    return dict(solved=kv.get("solved_to_optimality")=="1",value=len(S),set=S,seconds=round(float(kv.get("time",wall)),3))

def brute_alpha(A):
    n=A.shape[0]
    for k in range(n,0,-1):
        for S in itertools.combinations(range(n),k):
            if A[np.ix_(S,S)].sum()==0: return k
    return 0

def selftest():
    rng=np.random.default_rng(20260706); bad=0; cases=0
    for t in range(200):
        n=int(rng.integers(2,15)); U=np.triu(rng.random((n,n))<rng.uniform(.02,.98),1); A=(U|U.T).astype(np.int8)
        if A.sum()==0: continue
        r=kamis(A,30); cases+=1
        if not (r["solved"] and r["value"]==brute_alpha(A) and is_independent(A,r["set"])): bad+=1
    return cases,bad

_P=None
def _init():
    global _P; _P=load_panel()

def run(r):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,r["date"]); k=kamis(A,LIMIT)
    return dict(date=r["date"],n=A.shape[0],density=r["density"],solved=k["solved"],value=k["value"],seconds=k["seconds"],
                independent=bool(is_independent(A,k["set"])),value_cpsat=int(r["value"]),
                agree=bool(k["value"]==r["value"]) if k["solved"] else None)

def main():
    cases,bad=selftest(); print(f"self-test: {cases} graphs, {bad} failures",flush=True)
    assert bad==0
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date").reset_index(drop=True)
    sample=set(sw.date.iloc[::10])                       # fixed sample: every 10th window in date order (206 windows)
    sw=sw[sw.date.isin(sample)]
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set()
    todo=[r for r in sw.to_dict(orient="records") if r["date"] not in done]
    print(f"{len(todo)} to run, {len(done)} done",flush=True); new=not os.path.exists(OUT); t0=time.time()
    with open(OUT,"a",newline="") as fo, Pool(PROCS,initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rec in enumerate(pool.imap_unordered(run,todo,chunksize=1)):
            wr.writerow(rec); fo.flush()
            if (i+1)%50==0: print(f"  {i+1}/{len(todo)} ({time.time()-t0:.0f}s)",flush=True)
    df=pd.read_csv(OUT); df=df[df.date.isin(sample)]; sv=df[df.solved]
    out=dict(sample="every 10th window in date order",selftest_graphs=cases,selftest_failures=bad,n_windows=len(df),solved=int(df.solved.sum()),
             agree=int(sv.agree.astype(bool).sum()),disagree=int((~sv.agree.astype(bool)).sum()),
             all_independent=bool(df.independent.all()),median_seconds=float(df.seconds.median()),max_seconds=float(df.seconds.max()),
             limit_s=LIMIT,kamis_commit=open(os.path.join(HERE,"kamis_commit.txt")).read().strip())
    json.dump(out,open(os.path.join(RES,"kamis_exact_summary.json"),"w"),indent=2); print(json.dumps(out,indent=1))

if __name__=="__main__": main()
