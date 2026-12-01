"""
ablation.py
-----------
Reduction-rule ablation with VCS+ (Stallmann, Ho and Goodrich's extension of
the Akiba-Iwata solver, github.com/mfms-ncsu/VC-BR, MIT licence), which lets
each reduction rule and lower bound be switched on or off and reports the
number of branches and the vertices removed by each rule.

Graphs:
  real   - the 206 windows of the fixed sample (every tenth window)
  rewire - draw 0 of controls206.py for the 143 sample windows where at least
           half of the real edges moved (same seed, regenerated)
  rw10   - chain 0 of rewire10.py (switch chain, 100m attempted switches) for all 206
           sample windows, regenerated from the same seed; only_deg1 not run
  gnp    - the 30 control windows' uniformly random graphs (benchmark.py seeds)

Configurations (lower bounds = clique and LP bounds; packing reduction off,
as in VCS+ --all_red):
  full        all reductions + lower bounds
  noLB        all reductions, no lower bounds
  only_deg1   degree-one reduction only, + lower bounds (minimal baseline)
  minus_<r>   all reductions except r, + lower bounds   (8 rules)
  root        full, root node only (vertices removed by each rule before branching)
gnp graphs get only full, noLB, none and root.

Every run that finishes is checked: alpha = n - (vertex cover value) must equal
the known alpha (real: sweep.csv; rewire: controls206.csv; gnp: benchmark.csv
where some solver finished). VCS+ ignores isolated vertices, so n is the
number of vertices of the graph, and the cover is checked inside VCS+.

Outputs: results/ablation.csv, results/ablation_summary.json
"""
import os, csv, json, subprocess, tempfile, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, RES, HERE
import benchmark as B
from rewire2 import rewire, SEED as RSEED

VCSP=os.path.join(HERE,"..","external","vc-br","VCS-plus","bin")
OUT=os.path.join(RES,"ablation.csv"); LIM=int(os.environ.get("LIM","60"))
RULES=["deg1","dom","fold2","LP","unconfined","twin","funnel","desk"]
LB=["--clique_lb","--lp_lb"]
CONF={"full":[f"--{r}" for r in RULES]+LB,"noLB":[f"--{r}" for r in RULES],"only_deg1":["--deg1"]+LB,
      "root":[f"--{r}" for r in RULES]+LB+["--root"]}
for r in RULES:
    CONF[f"minus_{r}"]=[f"--{x}" for x in RULES if x!=r]+LB
# Single-rule configurations (only_<r>, and deg1 + <r>) were tried and dropped: on test windows
# VCS+ returned wrong values with only dom, only fold2, only unconfined, and deg1+dom, so rules
# are only removed from the full set, and every value is checked against the known alpha.
GNP_CONF=["full","noLB","only_deg1","root"]
# "none" (lower bounds only, no reductions) was dropped after it returned wrong values on 4 of the first 31 windows
# (and hit the limit on the other 27); rows already written with it are kept in the CSV but excluded from the summary.
COLS=["kind","date","n","edges","config","status","finished","alpha","alpha_known","correct","runtime","wall","branches","root_lb"]+[f"cnt_{r}" for r in RULES]

def parse(out):
    d={}
    for line in out.splitlines():
        p=line.split()
        if len(p)>=2:
            try: d[p[0]]=float(p[-1])
            except ValueError: d[p[0]]=p[-1]
    return d

def run_vcsp(A,args):
    n=A.shape[0]; I,J=np.nonzero(np.triu(A,1))
    with tempfile.TemporaryDirectory() as td:
        f=os.path.join(td,"g.txt")
        with open(f,"w") as fh: fh.write("# graph\n"+"".join(f"{i} {j}\n" for i,j in zip(I,J)))
        t=time.time()
        try: r=subprocess.run(["java","-cp",VCSP,"Main","--quiet","-t",str(LIM)]+args+[f],capture_output=True,text=True,timeout=LIM+60)
        except subprocess.TimeoutExpired: return dict(status="killed",wall=time.time()-t)
    d=parse(r.stdout); d["wall"]=time.time()-t
    if "status" not in d: d["status"]="error:"+r.stderr[-200:].replace("\n"," ")
    return d

_P=None
def _init():
    global _P; _P=load_panel()

def graph(kind,d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d))
    if kind=="rewire": A,_=rewire(A,RSEED*100+e*10+0)
    elif kind=="rw10":
        import rewire10 as RW; A,_=RW.chain(A,RW.SEED*1000+e*10+0)
    elif kind=="gnp": A=B.gnp(A.shape[0],int(A.sum()//2),np.random.default_rng([B.SEED,e]))
    return A

def task(t):
    kind,d,known,confs=t; A=graph(kind,d); n=A.shape[0]; rows=[]
    if not confs: return rows
    for c in confs:
        o=run_vcsp(A,CONF[c]); fin=(o.get("status")=="Normal") and c!="root"
        al=int(n-o["value"]) if fin and isinstance(o.get("value"),float) else None
        rows.append(dict(kind=kind,date=d,n=n,edges=int(A.sum()//2),config=c,status=o.get("status"),finished=fin,alpha=al,
            alpha_known=known,correct=(None if (al is None or known is None or (isinstance(known,float) and np.isnan(known))) else al==int(known)),
            runtime=o.get("runtime"),wall=round(o["wall"],3),branches=o.get("num_branches"),root_lb=o.get("root_lb"),
            **{f"cnt_{r}":o.get(f"{r}Count") for r in RULES}))
    return rows

def tasks():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date"); a=sw.set_index("date").value; sample=sw.date.iloc[::10].tolist()
    T=[("real",d,int(a[d]),list(CONF)) for d in sample]
    c=pd.read_csv(os.path.join(RES,"controls206.csv")); v=c[(c.graph=="rewire0")&(c.solver=="vcs")&(c.moved_share>=0.5)]
    T+=[("rewire",r.date,int(r.value),list(CONF)) for r in v.itertuples()]
    w=pd.read_csv(os.path.join(RES,"rewire10.csv")); w=w[w.graph=="chain0"]
    T+=[("rw10",r.date,int(r.alpha_vcs),[c for c in CONF if c!="only_deg1"]) for r in w.itertuples()]
    bm=pd.read_csv(os.path.join(RES,"benchmark.csv")); kv=bm[(bm.kind=="gnp")&(bm.solved)].groupby("date").value.first()
    fr=pd.read_csv(os.path.join(RES,"frontier.csv")).date.tolist()
    T+=[("gnp",d,(int(kv[d]) if d in kv.index else None),GNP_CONF) for d in fr]
    return T

def main():
    done=set(map(tuple,pd.read_csv(OUT)[["kind","date","config"]].values)) if os.path.exists(OUT) else set()
    T=[(k,d,kn,[c for c in cs if (k,d,c) not in done]) for k,d,kn,cs in tasks()]; T=[t for t in T if t[3]]; new=not os.path.exists(OUT); t0=time.time()
    print(f"{len(T)} graphs to run",flush=True)
    with open(OUT,"a",newline="") as fo, Pool(int(os.environ.get("PROCS","5")),initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rows in enumerate(pool.imap_unordered(task,T,chunksize=1)):
            for r in rows: wr.writerow(r)
            fo.flush(); f={r["config"]:(r["finished"],r["branches"]) for r in rows}
            print(f"{i+1}/{len(T)} {rows[0]['kind']} {rows[0]['date']} full={f.get('full')} deg1={f.get('only_deg1')} wrong={sum(r['correct'] is False for r in rows)} ({time.time()-t0:.0f}s)",flush=True)
    summarize()

def summarize():
    x=pd.read_csv(OUT); S=dict(limit_s=LIM,runs=int(len(x)),wrong=int((x.correct==False).sum()),errors=int(x.status.astype(str).str.startswith("error").sum()))
    S["none_dropped"]=dict(runs=int((x.config=="none").sum()),wrong=int(((x.config=="none")&(x.correct==False)).sum()),finished=int(((x.config=="none")&x.finished).sum()))
    h=x[x.config=="only_deg1"]; S["only_deg1_runs"]=dict(runs=int(len(h)),finished=int(h.finished.sum()),wrong=int((h.correct==False).sum()))
    S["wrong_by_config"]={c:int(v) for c,v in x[x.correct==False].groupby("config").size().items()}
    for k,g in x[(x.config!="root")&(x.config!="none")].groupby("kind"):
        T={}
        for c,h in g.groupby("config"):
            T[c]=dict(graphs=int(len(h)),finished=int(h.finished.sum()),branches_median=float(h[h.finished].branches.median()) if h.finished.any() else None,
                      unfinished_branches_min=float(h[~h.finished].branches.min()) if (~h.finished).any() else None,unfinished_branches_max=float(h[~h.finished].branches.max()) if (~h.finished).any() else None,
                      branches_p90=float(h[h.finished].branches.quantile(0.9)) if h.finished.any() else None,branches_max=float(h[h.finished].branches.max()) if h.finished.any() else None,runtime_max=float(h[h.finished].runtime.max()) if h.finished.any() else None)
        S[k]=T
    t=x[(x.config=="full")|x.config.str.startswith("minus_")]; S["full_and_leave_one_out"]=dict(runs=int(len(t)),finished=int(t.finished.sum()),correct=int((t.correct==True).sum()),wrong=int((t.correct==False).sum()))
    r=x[x.config=="root"].copy(); r["removed"]=r[[f"cnt_{q}" for q in RULES]].sum(axis=1)
    S["root"]={k:dict(removed_share_median=float((g.removed/g.n).median()),**{f"share_{q}":float(g[f"cnt_{q}"].sum()/max(g.removed.sum(),1)) for q in RULES}) for k,g in r.groupby("kind")}
    json.dump(S,open(os.path.join(RES,"ablation_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
