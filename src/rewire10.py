"""
rewire10.py
-----------
Redesigned degree-preserving control on all 206 windows of the fixed sample.

For each window, 10 independent runs of the switch chain (switch_chain.c) with
a fixed number of ATTEMPTED switches, 100 m, so rejected steps count and the
uniform distribution on simple graphs with the real degree sequence is
stationary. Recorded per chain: accepted switches, the share of real edges
kept, edge turnover and non-edge turnover, and a plateau diagnostic (the share
of real edges kept, averaged over the last half of the run, against its value
at a quarter of the run). No graph is excluded.

Each real and rewired graph is profiled (density, degree coefficient of
variation, transitivity, degree assortativity) and solved twice: by VCS+ with
all reductions and the clique and LP lower bounds (number of branches, the
main measure of search effort, and vertices removed at the root), and by the
original VCSolver as an independent check of the value. Limits 300 s.

Outputs: results/rewire10.csv, results/rewire10_summary.json
"""
import os, csv, json, subprocess, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from common import load_panel, window_graph, RES, HERE
import benchmark as B
import ablation as Ab

SC=os.path.join(HERE,"..","external","switch_chain"); OUT=os.path.join(RES,"rewire10.csv")
CHAINS=10; MULT=100; SEED=20261128; LIM=300
Ab.LIM=LIM

def chain(A,seed):
    n=A.shape[0]; I,J=np.nonzero(np.triu(A,1)); m=len(I)
    inp=f"{n} {m} {seed} {MULT*m}\n"+"".join(f"{i} {j}\n" for i,j in zip(I,J))
    out=subprocess.run([SC],input=inp,capture_output=True,text=True,check=True).stdout.split("\n")
    tr=[(int(l.split()[1]),int(l.split()[2])) for l in out if l.startswith("trace")]
    st=[l for l in out if l.startswith("stats")][0].split(); acc=int(st[2])
    k=out.index([l for l in out if l.startswith("stats")][0]); E=np.array([list(map(int,l.split())) for l in out[k+1:] if l.strip()],dtype=int)
    M=np.zeros_like(A);
    if len(E): M[E[:,0],E[:,1]]=1; M[E[:,1],E[:,0]]=1
    sh=np.array([t[1] for t in tr])/max(m,1); q=len(sh)//4
    return M,dict(attempts=MULT*m,accepted=acc,kept_share=float(sh[-1]),kept_q1=float(sh[q]),kept_last_half_mean=float(sh[len(sh)//2:].mean()))

def profile(A):
    n=A.shape[0]; d=A.sum(1).astype(float); m=d.sum()/2; Af=A.astype(np.float32)
    tri=float(np.einsum('ij,ji->',Af@Af,Af))/6; wedges=float((d*(d-1)).sum())/2
    I,J=np.nonzero(np.triu(A,1)); x=np.concatenate([d[I],d[J]]); y=np.concatenate([d[J],d[I]])
    assort=float(np.corrcoef(x,y)[0,1]) if len(I)>1 and x.std()>0 else float("nan")
    return dict(n=n,edges=int(m),density=round(m/(n*(n-1)/2),6),deg_cv=round(float(d.std()/d.mean()),4) if d.mean()>0 else None,
                transitivity=round(3*tri/wedges,4) if wedges>0 else None,assortativity=round(assort,4))

def solve(A):
    o=Ab.run_vcsp(A,Ab.CONF["full"]); r=Ab.run_vcsp(A,Ab.CONF["root"]); n=A.shape[0]
    ok,val,sec,S=B.run_vcs(A,LIM)
    fin=o.get("status")=="Normal"; a1=int(n-o["value"]) if fin else None
    rem=sum(float(r.get(f"{q}Count",0) or 0) for q in Ab.RULES)
    return dict(vcsp_finished=fin,alpha_vcsp=a1,branches=o.get("num_branches"),vcsp_runtime=o.get("runtime"),root_removed_share=round(rem/n,4),
                vcs_finished=bool(ok),alpha_vcs=val,vcs_seconds=round(sec,3),agree=(a1==val) if (fin and ok) else None)

_P=None
def _init():
    global _P; _P=load_panel()

def task(d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d)); n=A.shape[0]; m=int(A.sum()//2); Mall=n*(n-1)//2
    rows=[dict(date=d,graph="real",**profile(A),**solve(A))]
    for c in range(CHAINS):
        M,info=chain(A,SEED*1000+e*10+c); moved=m-int(round(info["kept_share"]*m))
        rows.append(dict(date=d,graph=f"chain{c}",**profile(M),**solve(M),**info,edge_turnover=round(moved/max(m,1),4),nonedge_turnover=round(moved/max(Mall-m,1),4),
                         degrees_equal=bool((M.sum(1)==A.sum(1)).all())))
    return rows

COLS=["date","graph","n","edges","density","deg_cv","transitivity","assortativity","vcsp_finished","alpha_vcsp","branches","vcsp_runtime","root_removed_share",
      "vcs_finished","alpha_vcs","vcs_seconds","agree","attempts","accepted","kept_share","kept_q1","kept_last_half_mean","edge_turnover","nonedge_turnover","degrees_equal"]

def main():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date"); a=sw.set_index("date").value; sample=sw.date.iloc[::10].tolist()
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set(); todo=[d for d in sample if d not in done]; new=not os.path.exists(OUT); t0=time.time()
    print(f"{len(todo)} windows",flush=True)
    with open(OUT,"a",newline="") as fo, Pool(int(os.environ.get("PROCS","4")),initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rows in enumerate(pool.imap_unordered(task,todo,chunksize=1)):
            for r in rows: wr.writerow({k:r.get(k) for k in COLS})
            fo.flush(); real=rows[0]; ch=rows[1:]
            bad=sum(1 for r in rows if r["agree"] is False)+(real["alpha_vcsp"]!=a[real["date"]])
            print(f"{i+1}/{len(todo)} {real['date']} dens={real['density']} real_br={real['branches']} chain_br={sorted(r['branches'] for r in ch)[::3]} "
                  f"turn={min(r['edge_turnover'] for r in ch):.2f}/{min(r['nonedge_turnover'] for r in ch):.3f} bad={bad} ({time.time()-t0:.0f}s)",flush=True)
    summarize()

def summarize():
    x=pd.read_csv(OUT); a=pd.read_csv(os.path.join(RES,"sweep.csv")).set_index("date").value
    real=x[x.graph=="real"].set_index("date"); ch=x[x.graph!="real"].copy()
    ch["real_branches"]=ch.date.map(real.branches); ch["real_density"]=ch.date.map(real.density)
    S=dict(windows=int(len(real)),chains=int(len(ch)),real_alpha_wrong=int((real.alpha_vcsp!=a.reindex(real.index)).sum()),
           disagree=int((x.agree==False).sum()),degrees_not_equal=int((ch.degrees_equal==False).sum()),
           vcsp_unfinished=int((~x.vcsp_finished.astype(bool)).sum()),vcs_unfinished=int((~x.vcs_finished.astype(bool)).sum()),
           plateau_max_abs_change=float((ch.kept_last_half_mean-ch.kept_q1).abs().max()),
           edge_turnover=dict(min=float(ch.edge_turnover.min()),median=float(ch.edge_turnover.median())),
           nonedge_turnover=dict(min=float(ch.nonedge_turnover.min()),median=float(ch.nonedge_turnover.median())),
           real_branches=dict(median=float(real.branches.median()),max=float(real.branches.max()),zero=int((real.branches==0).sum())),
           chain_branches=dict(median=float(ch.branches.median()),max=float(ch.branches.max()),zero=int((ch.branches==0).sum())),
           chains_more_branches_than_real=int((ch.branches>ch.real_branches).sum()),
           transitivity_real_median=float(real.transitivity.median()),transitivity_chain_median=float(ch.transitivity.median()),
           root_removed_real_median=float(real.root_removed_share.median()),root_removed_chain_median=float(ch.root_removed_share.median()))
    M=ch.n*(ch.n-1)/2; moved=(ch.edge_turnover*ch.edges).round(); side=moved/np.minimum(ch.edges,M-ch.edges)
    S["sparser_side_turnover"]=dict(min=float(side.min()),median=float(side.median()))
    S["accept_rate_median"]=float((ch.accepted/ch.attempts).median())
    S["real_zero_branch_windows"]=int((real.branches==0).sum()); S["windows_with_a_chain_above_real"]=int(ch[ch.branches>ch.real_branches].date.nunique())
    S["vcsp_runtime_max"]=float(x.vcsp_runtime.max()); S["vcs_seconds_max"]=float(x.vcs_seconds.max())
    ch["dec"]=pd.qcut(ch.real_density.rank(method="first"),5,labels=False)+1
    S["by_density_quintile"]={int(k):dict(windows=int(g.date.nunique()),density_max=float(g.real_density.max()),real_branches_median=float(real.branches.reindex(g.date.unique()).median()),
        chain_branches_median=float(g.branches.median()),chain_branches_max=float(g.branches.max()),edge_turnover_median=float(g.edge_turnover.median()),
        nonedge_turnover_median=float(g.nonedge_turnover.median())) for k,g in ch.groupby("dec")}
    json.dump(S,open(os.path.join(RES,"rewire10_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
