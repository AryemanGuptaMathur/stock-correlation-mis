"""
mixing_check.py
---------------
Does the switch chain of rewire10.py run long enough? A check on 30 of the 206
sample windows, three per density decile of the sample.

For each window, six chains with the real degree sequence:
  real start  - 3 chains started at the real graph, as in rewire10.py;
  far start   - 3 chains started at the Havel-Hakimi graph with the same
                degrees (networkx), a deterministic realisation very unlike
                the real graph.
Each chain runs 1,000m attempted switches, ten times the length used in
rewire10.py, in ten segments of 100m. After every segment the graph is
recorded by
  - the share of the real graph's edges it contains,
  - the size of the residual graph left by exhaustive isolated-vertex,
    degree-one, degree-two folding and domination reductions
    (kernel_size.kernelize), a statistic that bears on solving, and
  - the branches VCS+ needs with every rule and both lower bounds.
If 100m switches are enough, the statistics after the first segment should
already look like those after the tenth, and the two starts should agree.
Every VCS+ value is checked against the original VCSolver on the same graph.

Seeds: SEED*1000 + 10*e + c (c = 0..5), with SEED distinct from rewire10.py.
Outputs: results/mixing_check.csv, results/mixing_check_summary.json
"""
import os, csv, json, subprocess, time
import numpy as np, pandas as pd, networkx as nx
from multiprocessing import Pool
from common import load_panel, window_graph, RES, HERE
import ablation as Ab, benchmark as B
from kernel_size import kernelize

SC=os.path.join(HERE,"..","external","switch_chain"); OUT=os.path.join(RES,"mixing_check.csv")
SEED=20261130; SEG=10; MULT=100; LIM=300; Ab.LIM=LIM

def chain_seg(M,seed):
    n=M.shape[0]; I,J=np.nonzero(np.triu(M,1)); m=len(I)
    inp=f"{n} {m} {seed} {MULT*m}\n"+"".join(f"{i} {j}\n" for i,j in zip(I,J))
    out=subprocess.run([SC],input=inp,capture_output=True,text=True,check=True).stdout.split("\n")
    k=[i for i,l in enumerate(out) if l.startswith("stats")][0]; acc=int(out[k].split()[2])
    E=np.array([list(map(int,l.split())) for l in out[k+1:] if l.strip()],dtype=int); N=np.zeros_like(M)
    if len(E): N[E[:,0],E[:,1]]=1; N[E[:,1],E[:,0]]=1
    return N,acc/max(MULT*m,1)

def havel_hakimi(A):
    """Havel-Hakimi realisation of A's degree sequence, vertex i keeping degree d_i:
    repeatedly join the vertex of largest residual degree to the next d vertices of largest residual degree."""
    n=A.shape[0]; res=A.sum(1).astype(int).copy(); H=np.zeros_like(A)
    while True:
        order=sorted(range(n),key=lambda v:(-res[v],v)); v=order[0]; d=res[v]
        if d==0: break
        for u in order[1:d+1]: H[v,u]=H[u,v]=1; res[u]-=1
        res[v]=0
    assert (H.sum(1)==A.sum(1)).all() and H.trace()==0
    return H

def stats(M,A):
    m=int(M.sum()//2); kept=float(((M==1)&(A==1)).sum()/2/max(m,1))
    off,K=kernelize(M); o=Ab.run_vcsp(M,Ab.CONF["full"]); ok,val,sec,_=B.run_vcs(M,LIM); n=M.shape[0]
    fin=o.get("status")=="Normal"; a=int(n-o["value"]) if fin else None
    return dict(kept_share=round(kept,4),kernel_n=K.number_of_nodes(),kernel_m=K.number_of_edges(),branches=o.get("num_branches"),
                vcsp_finished=fin,alpha_vcsp=a,alpha_vcs=val,agree=(a==val) if (fin and ok) else None,degrees_equal=bool((M.sum(1)==A.sum(1)).all()))

_P=None
def _init():
    global _P; _P=load_panel()

def task(d):
    R,Rv,dates=_P; A,_=window_graph(R,Rv,dates,d); e=dates.get_loc(pd.Timestamp(d)); rows=[]
    H=havel_hakimi(A); assert (H.sum(1)==A.sum(1)).all()
    for c in range(6):
        start="real" if c<3 else "far"; M=A.copy() if c<3 else H.copy()
        rows.append(dict(date=d,start=start,chain=c,segment=0,attempts_per_m=0,accept=None,**stats(M,A)))
        for s in range(1,SEG+1):
            M,acc=chain_seg(M,SEED*1000000+e*1000+c*100+s)
            rows.append(dict(date=d,start=start,chain=c,segment=s,attempts_per_m=MULT*s,accept=round(acc,4),**stats(M,A)))
    return rows

COLS=["date","start","chain","segment","attempts_per_m","accept","kept_share","kernel_n","kernel_m","branches","vcsp_finished","alpha_vcsp","alpha_vcs","agree","degrees_equal"]

def windows():
    sw=pd.read_csv(os.path.join(RES,"sweep.csv")).sort_values("date"); s=sw.iloc[::10][["date","density"]].copy()
    s["dec"]=pd.qcut(s.density.rank(method="first"),10,labels=False)
    return [g.sort_values("density").date.iloc[[0,len(g)//2,len(g)-1]].tolist() for _,g in s.groupby("dec")]

def main():
    W=[d for t in windows() for d in t]
    done=set(pd.read_csv(OUT).date) if os.path.exists(OUT) else set(); todo=[d for d in W if d not in done]; new=not os.path.exists(OUT); t0=time.time()
    print(len(todo),"windows",flush=True)
    with open(OUT,"a",newline="") as fo, Pool(int(os.environ.get("PROCS","5")),initializer=_init) as pool:
        wr=csv.DictWriter(fo,fieldnames=COLS)
        if new: wr.writeheader()
        for i,rows in enumerate(pool.imap_unordered(task,todo,chunksize=1)):
            for r in rows: wr.writerow({k:r.get(k) for k in COLS})
            fo.flush(); print(i+1,rows[0]["date"],[(r["start"][0],r["segment"],r["kernel_n"],r["branches"]) for r in rows if r["segment"] in (1,10)],f"({time.time()-t0:.0f}s)",flush=True)
    summarize()

def summarize():
    x=pd.read_csv(OUT); r=pd.read_csv(os.path.join(RES,"rewire10.csv")); ref=r[(r.graph!="real")&r.date.isin(x.date)]
    S=dict(windows=int(x.date.nunique()),graphs=int((x.segment>0).sum()),disagree=int((x.agree==False).sum()),
           unfinished=int((x[x.segment>0].vcsp_finished==False).sum()),degrees_not_equal=int((x.degrees_equal==False).sum()))
    y=x[x.segment>0].copy(); y["log_br"]=np.log1p(y.branches); y["kn"]=y.kernel_n
    # per window: median over chains of each statistic, at segment 1 (100m) and segment 10 (1,000m), by start
    def cell(s,seg,col): return y[(y.start==s)&(y.segment==seg)].groupby("date")[col].median()
    for col,name in (("kn","kernel_n"),("branches","branches"),("kept_share","kept_share")):
        a1,a10,f1,f10=cell("real",1,col),cell("real",10,col),cell("far",1,col),cell("far",10,col)
        S[name]=dict(real_100m_median=float(a1.median()),real_1000m_median=float(a10.median()),far_100m_median=float(f1.median()),far_1000m_median=float(f10.median()),
                     max_abs_window_diff_real_100m_vs_1000m=float((a1-a10).abs().max()),max_abs_window_diff_real_vs_far_1000m=float((a10-f10).abs().max()),
                     max_abs_window_diff_real_vs_far_100m=float((a1-f1).abs().max()))
    # share-of-real-edges plateau: far start should reach the real-start level
    S["kept_share_far_minus_real_at_100m_max_abs"]=float((cell("far",1,"kept_share")-cell("real",1,"kept_share")).abs().max())
    S["branches_max"]=dict(real_100m=float(y[(y.start=="real")&(y.segment==1)].branches.max()),all=float(y.branches.max()),
                           rewire10_same_windows=float(ref.branches.max()))
    S["kernel_n_max"]=dict(all=int(y.kernel_n.max()))
    # rank test of segment-1 vs segment-10 kernel sizes over all chains (descriptive)
    from scipy.stats import mannwhitneyu
    for s in ("real","far"):
        u=mannwhitneyu(y[(y.start==s)&(y.segment==1)].kernel_n,y[(y.start==s)&(y.segment==10)].kernel_n); S[f"mw_kernel_seg1_vs_seg10_{s}_p"]=float(u.pvalue)
    # The residual size is bimodal (about half the graphs reduce to nothing), so medians over three chains are
    # unstable; compare means and the share of empty residual graphs instead.
    g=y.groupby(["start","segment"])
    S["by_start_segment"]={f"{s}_{k}":dict(kernel_mean=round(float(h.kernel_n.mean()),1),kernel_empty_share=round(float((h.kernel_n==0).mean()),3),
        branches_mean=round(float(h.branches.mean()),2),branches_max=float(h.branches.max()),kept_share_mean=round(float(h.kept_share.mean()),4)) for (s,k),h in g}
    km=g.kernel_n.mean(); S["kernel_mean_range_over_segments"]={s:[round(float(km[s].min()),1),round(float(km[s].max()),1)] for s in ("real","far")}
    st=x[x.segment==0].groupby("start"); S["start_graphs"]={s:dict(kernel_mean=round(float(h.kernel_n.mean()),1),branches_mean=round(float(h.branches.mean()),1),kept_share_mean=round(float(h.kept_share.mean()),3)) for s,h in st}
    w=y.groupby(["date","start"]).kernel_n.mean().unstack(); sd=y.groupby("date").kernel_n.std()
    S["window_mean_kernel_far_minus_real"]=dict(max_abs=round(float((w.far-w.real).abs().max()),1),median_abs=round(float((w.far-w.real).abs().median()),1),
        within_window_sd_median=round(float(sd.median()),1))
    from scipy.stats import wilcoxon
    S["wilcoxon_window_means_far_vs_real_p"]=round(float(wilcoxon(w.far,w.real,zero_method="zsplit").pvalue),3)
    json.dump(S,open(os.path.join(RES,"mixing_check_summary.json"),"w"),indent=2); print(json.dumps(S,indent=1))

if __name__=="__main__": main()
