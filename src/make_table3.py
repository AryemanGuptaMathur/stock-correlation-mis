"""
make_table3.py
--------------
Table 3 from results/benchmark.csv (idle-machine benchmark, real instances):
median wall-clock seconds by density decile for the five exact solvers, with
decile edges from the full sample of 2,054 windows (as Table 2), plus the
number solved, the maximum, and the shifted geometric mean (shift 1 s, an
unsolved run counted at the 600 s limit) over all 206 windows. Also writes
results/benchmark_tables.json with the numbers quoted in the text, including
the null-control counts.
"""
import os, json
import numpy as np, pandas as pd
from common import RES, HERE

S=["cpsat","highs","kamis","vcs","pmc"]; NAMES=dict(cpsat="CP-SAT",highs="HiGHS",kamis="KaMIS",vcs="VCSolver",pmc="PMC")
def f(x): return "$<$0.01" if x<0.005 else f"{x:.2f}"

def main():
    d=pd.read_csv(os.path.join(RES,"benchmark.csv")); sw=pd.read_csv(os.path.join(RES,"sweep.csv"))
    edges=np.quantile(sw.density,np.linspace(0,1,11))
    r=d[d.kind=="real"].copy(); r["dec"]=np.clip(np.searchsorted(edges,r.density,side="right"),1,10)
    r.loc[~r.solved,"seconds"]=600.0
    t=r.pivot_table(index=["date","dec"],columns="solver",values="seconds").reset_index()
    med=t.groupby("dec")[S].median(); cnt=t.groupby("dec").size()
    tt=t.set_index("date")[S]; sol=r.pivot_table(index="date",columns="solver",values="solved").astype(bool)
    sgm={s:float(np.exp(np.log(tt[s]+1).mean())-1) for s in S}
    lines=[r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
     r"\caption{Five exact solvers on the fixed sample of every tenth window, run one at a time on an otherwise quiet machine with a 600-second limit. Median wall-clock seconds by density decile, with the decile cut points of all 2,054 windows (Table~\ref{tab:runtime} lists the range within each decile); below, the number of windows solved within the limit, the slowest solve, and the shifted geometric mean $\exp(\overline{\log(t+1)})-1$ with an unsolved run counted at 600 seconds. VCSolver times include starting the Java virtual machine.}\label{tab:solvers}",
     r"\begin{tabular}{rcrrrrrr}\toprule",
     r"Decile & Density & $N$ & "+" & ".join(NAMES[s] for s in S)+r"\\\midrule"]
    for k in range(1,11):
        lines.append(f"{k} & {edges[k-1]:.4f}--{edges[k]:.4f} & {cnt[k]} & "+" & ".join(f(med.loc[k,s]) for s in S)+r" \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{3}{l}{Solved} & "+" & ".join(str(int(sol[s].sum())) for s in S)+r" \\")
    lines.append(r"\multicolumn{3}{l}{Slowest (s)} & "+" & ".join(f"{tt[s].max():.1f}" if sol[s].all() else "$>$600" for s in S)+r" \\")
    lines.append(r"\multicolumn{3}{l}{Shifted geometric mean (s)} & "+" & ".join(f"{sgm[s]:.2f}" for s in S)+r" \\")
    lines+= [r"\bottomrule\end{tabular}",r"\end{table}"]
    open(os.path.join(HERE,"..","paper","table3.tex"),"w").write("\n".join(lines)+"\n")
    best=tt.min(axis=1)
    nl=d[d.kind!="real"].copy(); nl["dec"]=np.clip(np.searchsorted(edges,nl.density,side="right"),1,10)
    J=dict(decile_edges=[round(float(x),4) for x in edges],decile_counts={int(k):int(v) for k,v in cnt.items()},
       median_by_decile={s:{int(k):round(float(med.loc[k,s]),3) for k in med.index} for s in S},median_by_decile_as_printed={s:{int(k):f(med.loc[k,s]) for k in med.index} for s in S},
       solved={s:int(sol[s].sum()) for s in S},slowest={s:round(float(tt[s].max()),1) for s in S},sgm={s:round(sgm[s],2) for s in S},
       total_seconds={s:round(float(tt[s].sum()),1) for s in S},fastest_count=tt.idxmin(axis=1).value_counts().to_dict(),kamis_fastest_all_but_pmc_under_0_1s=int((tt[tt.idxmin(axis=1)=='kamis'].drop(columns='pmc').max(axis=1)<0.1).sum()),
       pmc_unsolved=r[(r.solver=="pmc")&~r.solved].date.tolist(),
       vcs_within_1s=int((tt.vcs<=1.0).sum()),vcs_ratio_to_best_max=round(float((tt.vcs/best).max()),1),vcs_minus_best_max=round(float((tt.vcs-best).max()),2),
       kamis_over_cpsat_median_decile9=round(float(med.loc[9,"kamis"]/med.loc[9,"cpsat"]),1))
    for kind in ("gnp","rewire"):
        g=nl[nl.kind==kind]; anys=g.groupby("date").solved.any()
        J[kind]=dict(windows=int(g.date.nunique()),solved_by={s:int(h.solved.sum()) for s,h in g.groupby("solver")},solved_by_any=int(anys.sum()),
                     unsolved_deciles=sorted(set(int(x) for x in g[g.date.isin(anys[~anys].index)].dec)))
    rw=nl[(nl.kind=="rewire")].groupby("date").value.first(); a=sw.set_index("date").value.reindex(rw.index)
    for kind in ("gnp","rewire"): J[kind]["max_s_solved"]={s:round(float(h[h.solved].seconds.max()),1) for s,h in nl[nl.kind==kind].groupby("solver") if h.solved.any()}
    J["rewire"]["alpha_minus_real"]=dict(min=int((rw-a).min()),max=int((rw-a).max()),median=float((rw-a).median()))
    json.dump(J,open(os.path.join(RES,"benchmark_tables.json"),"w"),indent=2); print(json.dumps(J,indent=1))

if __name__=="__main__": main()
